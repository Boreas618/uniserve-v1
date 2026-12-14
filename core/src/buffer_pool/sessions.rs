//! Sessions, regions and epochs: what `Open` and `Close` on the Storage
//! Server's socket, the loss of an engine and the end of an update's trial
//! do to the buffer pool.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_le, lemma_seq_sum_push,
    lemma_seq_sum_update, seq_sum,
};
use crate::key::Key;
use crate::storage::{GROUPS, GroupId, Location, Medium, Open, OwnerId, Segment, Segments};

use super::region::Region;
#[cfg(verus_keep_ghost)]
use super::region::{lemma_full_outside_covers_span, runs_wf};
use super::topology::SPACES;
#[cfg(verus_keep_ghost)]
use super::util::ranges_wf;
use super::util::{
    checked_add_u32, clone_class, contains_u8, div_ceil_u64, insert_range, medium_eq,
    memory_desc_eq, push_u64, remove_range, sat_add_u32, sat_sub_u32, sat_sub_usize, segment_eq,
    sort_task_keys, str_eq, versions_agree,
};
use super::{
    BlockId, BufferPool, Class, ClientId, Group, LEDGER_MUTABLE, LEDGER_SHARED,
    MUTABLE_LEDGER_FIRST_ID, Memories, Validity,
};
#[cfg(verus_keep_ghost)]
use super::{
    LedgerId, QueueId, bid_seq_count, block_refs_ok_fields, block_roles_ok_fields,
    cache_entries_wf, entry_refs, f_bid_count, f_deferred_pair_commit_refs, f_deferred_pair_refs,
    f_device_refs, f_entry_device_refs, f_entry_host_refs, f_entry_refs, f_placing_block_refs,
    fill_copies_cache_wf, group_refs, held_at, held_eq, lemma_bid_seq_count_suffix_step,
    lemma_deferred_commit_refs_reverse, lemma_deferred_refs_reverse,
    lemma_placing_blocks_suffix_step, placing_refs, roles_ok_fields,
};

verus! {

/// What [`BufferPool::reserve_host`] answers a reservation of host region units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reserved {
    /// The reservation stands under this number.
    Granted(u64),
    /// The region's free units no reservation holds, fewer than asked: nothing was reserved.
    Short(u32),
}

/// A change of a region's reservations ([`BufferPool::change_reservations`]).
enum ReservationChange {
    Reserve { id: u64, session: ClientId, units: u32 },
    End { id: u64, session: ClientId },
    EndSession { session: ClientId },
}

/// The most regions a pool numbers at once: a run names its region by a byte (§11), and a
/// region's number is reused once the region is closed (every session that named it ended).
const REGIONS: usize = 255;

/// How a region numbers the units of its memory space: the space, the
/// bytes of a unit, and the first unit it may allocate with the limit of
/// its numbering.
type Numbering = (u8, u64, (u32, u32));

/// The memories a layout states, each a bit of a block's validity.
fn stated_memories(open: &Open) -> Vec<(String, Option<u32>)> {
    let mut stated: Vec<(String, Option<u32>)> = Vec::new();
    let mut gi: usize = 0;
    while gi < open.groups.len()
        invariant
            0 <= gi <= open.groups@.len(),
        decreases open.groups@.len() - gi,
    {
        let item = (open.groups[gi].memory.as_str().to_owned(), None);
        if !contains_memory_desc(stated.as_slice(), &item) {
            stated.push(item);
        }
        gi = gi + 1;
    }
    let mut ri: usize = 0;
    while ri < open.regions.len()
        invariant
            0 <= ri <= open.regions@.len(),
        decreases open.regions@.len() - ri,
    {
        if open.regions[ri].memory.as_str().len() > 0 {
            let item = (open.regions[ri].memory.as_str().to_owned(), None);
            if !contains_memory_desc(stated.as_slice(), &item) {
                stated.push(item);
            }
        }
        ri = ri + 1;
    }
    let mut gj: usize = 0;
    while gj < open.groups.len()
        invariant
            0 <= gj <= open.groups@.len(),
        decreases open.groups@.len() - gj,
    {
        let parts = &open.groups[gj].parts;
        let mut pi: usize = 0;
        while pi < parts.len()
            invariant
                0 <= pi <= parts@.len(),
            decreases parts@.len() - pi,
        {
            let plist = &parts[pi];
            let mut pj: usize = 0;
            while pj < plist.len()
                invariant
                    0 <= pj <= plist@.len(),
                decreases plist@.len() - pj,
            {
                let item = (plist[pj].0.as_str().to_owned(), Some(plist[pj].1));
                if !contains_memory_desc(stated.as_slice(), &item) {
                    stated.push(item);
                }
                pj = pj + 1;
            }
            pi = pi + 1;
        }
        gj = gj + 1;
    }
    stated
}

fn contains_memory_desc(list: &[(String, Option<u32>)], target: &(String, Option<u32>)) -> bool {
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
        decreases list@.len() - i,
    {
        if memory_desc_eq(&list[i], target) {
            return true;
        }
        i = i + 1;
    }
    false
}

fn contains_str(list: &[String], target: &str) -> bool {
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
        decreases list@.len() - i,
    {
        if str_eq(list[i].as_str(), target) {
            return true;
        }
        i = i + 1;
    }
    false
}

fn format_segment_name(segment: Segment) -> String {
    let mut name = "segment ".to_owned();
    push_u64(&mut name, segment.epoch);
    name.push('/');
    push_u64(&mut name, segment.ordinal as u64);
    name
}

impl BufferPool {
    /// Adds a range of a memory space to its free ranges.
    pub(crate) fn grant(&mut self, space: u8, offset: u64, bytes: u64)
        requires
            old(self).inv(),
        ensures
            final(self).sessions_spec() == old(self).sessions_spec(),
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if bytes > u64::MAX - offset {
            return;
        }
        self.ensure_space(space);
        self.grant_in_space(space as usize, offset, bytes);
    }

    /// Ensures `space` is a number of the pool's space tables, preserving `inv()`: numbers past the
    /// tables' end enter them with no name, no free quota and no segment, so the name, quota and
    /// segment tables keep one entry per number. Entries already present are unchanged.
    pub(crate) fn ensure_space(&mut self, space: u8)
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            (space as usize) < final(self).topology.spaces@.len(),
            (space as usize) < final(self).topology.quota@.len(),
            (space as usize) < final(self).topology.segments@.len(),
            final(self).topology.spaces@.len() >= old(self).topology.spaces@.len(),
            final(self).topology.spaces@.subrange(0, old(self).topology.spaces@.len() as int)
                == old(self).topology.spaces@,
            final(self).topology.quota@.subrange(0, old(self).topology.quota@.len() as int)
                == old(self).topology.quota@,
            final(self).topology.segments@.subrange(0, old(self).topology.segments@.len() as int)
                == old(self).topology.segments@,
            (space as usize) < old(self).topology.spaces@.len() ==> {
                &&& final(self).topology.spaces@ == old(self).topology.spaces@
                &&& final(self).topology.quota@ == old(self).topology.quota@
                &&& final(self).topology.segments@ == old(self).topology.segments@
            },
            final(self).topology.dual_borrowed@ == old(self).topology.dual_borrowed@,
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).topology.memories@ == old(self).topology.memories@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
    {
        proof {
            reveal(super::topology::spaces_numbered);
        }
        while self.topology.spaces.len() <= space as usize
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.workload.owners == old(self).workload.owners,
                self.topology.memories@ == old(self).topology.memories@,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.topology.dual_borrowed@ == old(self).topology.dual_borrowed@,
                old(self).topology.quota@.len() == old(self).topology.spaces@.len(),
                old(self).topology.segments@.len() == old(self).topology.spaces@.len(),
                self.topology.spaces@.len() >= old(self).topology.spaces@.len(),
                self.topology.spaces@.subrange(0, old(self).topology.spaces@.len() as int)
                    == old(self).topology.spaces@,
                self.topology.quota@.subrange(0, old(self).topology.quota@.len() as int)
                    == old(self).topology.quota@,
                self.topology.segments@.subrange(0, old(self).topology.segments@.len() as int)
                    == old(self).topology.segments@,
                (space as usize) < old(self).topology.spaces@.len() ==> {
                    &&& self.topology.spaces@ == old(self).topology.spaces@
                    &&& self.topology.quota@ == old(self).topology.quota@
                    &&& self.topology.segments@ == old(self).topology.segments@
                },
            decreases (space as int) + 1 - self.topology.spaces@.len(),
        {
            reveal(super::topology::spaces_numbered);
            // `inv()` bounds the tables' length by `SPACES` = 256 and `space` is a byte, so a
            // number past the end is below 256 and the pushed tables stay within the bound.
            let ghost spaces_before = self.topology.spaces@;
            let ghost quota_before = self.topology.quota@;
            let ghost segments_before = self.topology.segments@;
            proof {
                // The tables are equally long now and were at the start, so each prefix the
                // invariant keeps lies within its table.
                assert(quota_before.len() == spaces_before.len());
                assert(segments_before.len() == spaces_before.len());
            }
            self.topology.spaces.push(String::new());
            self.topology.quota.push(Vec::new());
            self.topology.segments.push(Vec::new());
            proof {
                let n = old(self).topology.spaces@.len() as int;
                assert(self.topology.spaces@.subrange(0, n) =~= spaces_before.subrange(0, n));
                assert(self.topology.quota@.subrange(0, n) =~= quota_before.subrange(0, n));
                assert(self.topology.segments@.subrange(0, n) =~= segments_before.subrange(0, n));
                assert(ranges_wf(self.topology.quota@[self.topology.quota@.len() - 1]@));
            }
        }
    }

    /// Inserts `[offset, offset + bytes)` into `self.topology.quota[idx]`, preserving `inv()`.
    pub(crate) fn grant_in_space(&mut self, idx: usize, offset: u64, bytes: u64)
        requires
            old(self).inv(),
            idx < old(self).topology.quota@.len(),
            offset as int + bytes as int <= u64::MAX as int,
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).topology.memories@ == old(self).topology.memories@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).topology.quota@.len() == old(self).topology.quota@.len(),
    {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        self.topology.quota.set_and_swap(idx, &mut ranges);
        insert_range(&mut ranges, offset, bytes);
        self.topology.quota.set_and_swap(idx, &mut ranges);
    }

    pub closed spec fn keeps_segment_tables(&self, after: &Self) -> bool {
        self.topology.segments@ == after.topology.segments@
    }

    /// Takes a range out of a memory space's free ranges.
    pub(crate) fn withdraw(&mut self, space: u8, offset: u64, bytes: u64) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).keeps_segment_tables(final(self)),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if bytes > u64::MAX - offset {
            return false;
        }
        let idx = space as usize;
        if idx >= self.topology.quota.len() {
            return false;
        }
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        self.topology.quota.set_and_swap(idx, &mut ranges);
        let ok = remove_range(&mut ranges, offset, bytes);
        self.topology.quota.set_and_swap(idx, &mut ranges);
        ok
    }

    /// The bytes of the units of a segment that a region numbered as `numbering` allocates from.
    fn segment_bytes(numbering: Numbering, first: u32, units: u32) -> (res: Option<(u64, u64)>)
        ensures
            match res {
                Some((off, len)) => off as int + len as int <= u64::MAX as int,
                None => true,
            },
    {
        let (_, unit_bytes, (reserved, limit)) = numbering;
        let from = if first > reserved { first } else { reserved };
        let sum = sat_add_u32(first, units);
        let to = if sum < limit { sum } else { limit };
        if from >= to {
            return None;
        }
        if unit_bytes == 0 {
            return Some((0, 0));
        }
        let offset = match super::util::checked_mul_u64(from as u64, unit_bytes) {
            Some(v) => v,
            None => return None,
        };
        let bytes = match super::util::checked_mul_u64((to - from) as u64, unit_bytes) {
            Some(v) => v,
            None => return None,
        };
        if bytes > u64::MAX - offset {
            return None;
        }
        Some((offset, bytes))
    }

    /// Why the run of consecutive segments `run`, from unit `first`, cannot join its memory
    /// space's table and free ranges, if it cannot: it states no segment, a segment's units lie
    /// past the numbering, a segment is named twice, an entry of the table names one of its
    /// segments or holds one of its units, or one of its units is free or in a region already.
    ///
    /// The run is read once (its names into a hash map), and the table, the free ranges and the
    /// regions once each against the whole run's units, so the check costs `O(n + k + q + r)` for
    /// a table of `n` entries, a run of `k`, `q` free ranges and `r` regions.
    fn ungrantable(
        &self,
        numbering: Numbering,
        first: u32,
        run: &[(Segment, u32)],
    ) -> Option<String>
        requires
            self.inv(),
    {
        let (space, _, (_, limit)) = numbering;
        if run.len() == 0 {
            return Some("a run of no segment".to_owned());
        }

        // Each segment lies within the numbering from the unit after the one before it, and no
        // segment is named twice.
        let mut names: DenseMap<(u64, u32), ()> = DenseMap::new();
        let mut end: u32 = first;
        let mut i: usize = 0;
        while i < run.len()
            invariant
                0 <= i <= run@.len(),
                first <= end,
                names.wf(),
            decreases run@.len() - i,
        {
            let (segment, units) = run[i];
            end = match checked_add_u32(end, units) {
                Some(e) if units > 0 && e <= limit => e,
                _ => {
                    let mut msg = format_segment_name(segment);
                    msg.push_str(" of ");
                    push_u64(&mut msg, units as u64);
                    msg.push_str(" units from ");
                    push_u64(&mut msg, end as u64);
                    msg.push_str(" lies past a numbering of ");
                    push_u64(&mut msg, limit as u64);
                    return Some(msg);
                },
            };
            if names.insert((segment.epoch, segment.ordinal), ()).is_some() {
                let mut msg = format_segment_name(segment);
                msg.push_str(" is named twice in the run");
                return Some(msg);
            }
            i = i + 1;
        }

        if (space as usize) < self.topology.segments.len() {
            let table = &self.topology.segments[space as usize];
            let mut i: usize = 0;
            while i < table.len()
                invariant
                    0 <= i <= table@.len(),
                    names.wf(),
                decreases table@.len() - i,
            {
                let (other, from, count) = table[i];
                let other_end = sat_add_u32(from, count);
                if names.contains_key(&(other.epoch, other.ordinal)) || (from < end && first
                    < other_end) {
                    let mut msg = format_segment_name(other);
                    msg.push_str(" in the table is a segment of the run or holds one of its units");
                    return Some(msg);
                }
                i = i + 1;
            }
        }

        let (offset, bytes) = match Self::segment_bytes(numbering, first, end - first) {
            Some(pair) => pair,
            None => return None,
        };
        let seg_end = offset + bytes;
        let mut free = false;
        if (space as usize) < self.topology.quota.len() {
            let quota = &self.topology.quota[space as usize];
            let mut qi: usize = 0;
            while qi < quota.len()
                invariant
                    self.inv(),
                    (space as usize) < self.topology.quota@.len(),
                    0 <= qi <= quota@.len(),
                decreases quota@.len() - qi,
            {
                let (start, length) = quota[qi];
                if start < seg_end && offset < super::util::sat_add_u64(start, length) {
                    free = true;
                    break;
                }
                qi = qi + 1;
            }
        }
        let mut held = false;
        let mut ri: usize = 0;
        while ri < self.topology.regions.len() && !held
            invariant
                self.inv(),
                0 <= ri <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - ri,
        {
            if self.topology.regions[ri].space == space {
                let ub = self.topology.regions[ri].unit_bytes;
                if ub > 0 {
                    let from_u = offset / ub;
                    let to_u = div_ceil_u64(seg_end, ub);
                    let from_u32 = if from_u > u32::MAX as u64 {
                        u32::MAX
                    } else {
                        from_u as u32
                    };
                    let to_u32 = if to_u > u32::MAX as u64 {
                        u32::MAX
                    } else {
                        to_u as u32
                    };
                    if !self.topology.regions[ri].outside_holds(from_u32, to_u32) {
                        held = true;
                    }
                }
            }
            ri = ri + 1;
        }
        if free || held {
            let mut msg = "a unit of the run from ".to_owned();
            msg.push_str(format_segment_name(run[0].0).as_str());
            msg.push_str(" is free or in a region");
            Some(msg)
        } else {
            None
        }
    }

    /// Enters the run of consecutive segments `run`, from unit `first`, into its memory space's
    /// table and free ranges: the whole run's units join the free ranges as one range, and the
    /// table is built once with the run between the entries before its first unit and those
    /// after, so entering costs `O(n + k)` for a table of `n` entries and a run of `k`.
    fn enter_segments(&mut self, numbering: Numbering, first: u32, run: &[(Segment, u32)])
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let (space, _, _) = numbering;
        let mut units: u32 = 0;
        let mut i: usize = 0;
        while i < run.len()
            invariant
                0 <= i <= run@.len(),
            decreases run@.len() - i,
        {
            units = sat_add_u32(units, run[i].1);
            i = i + 1;
        }
        if let Some((offset, bytes)) = Self::segment_bytes(numbering, first, units) {
            self.grant(space, offset, bytes);
        }
        self.ensure_space(space);

        // The table in the order of first units: the entries before the run's first unit, the
        // run, then the entries after it.
        let mut table: Segments = Vec::new();
        self.topology.segments.set_and_swap(space as usize, &mut table);
        let mut entered: Segments = Vec::new();
        let mut at: usize = 0;
        while at < table.len() && table[at].1 < first
            invariant
                0 <= at <= table@.len(),
            decreases table@.len() - at,
        {
            entered.push(table[at]);
            at = at + 1;
        }
        let mut from = first;
        let mut i: usize = 0;
        while i < run.len()
            invariant
                0 <= i <= run@.len(),
            decreases run@.len() - i,
        {
            let (segment, count) = run[i];
            entered.push((segment, from, count));
            from = sat_add_u32(from, count);
            i = i + 1;
        }
        while at < table.len()
            invariant
                0 <= at <= table@.len(),
            decreases table@.len() - at,
        {
            entered.push(table[at]);
            at = at + 1;
        }
        self.topology.segments.set_and_swap(space as usize, &mut entered);
    }

    /// How a region numbers its units.
    fn numbering(&self, region: u8) -> (res: Option<Numbering>)
        requires
            self.inv(),
        ensures
            res.is_some() ==> (region as usize) < self.topology.regions@.len(),
    {
        if (region as usize) >= self.topology.regions.len() {
            return None;
        }
        let found = &self.topology.regions[region as usize];
        Some((found.space, found.unit_bytes, found.span()))
    }

    /// Core implementation of [`Self::grant_segments`] without updating `self.topology.mapped`.
    fn grant_segments_raw(
        &mut self,
        region: u8,
        first: u32,
        run: &[(Segment, u32)],
    ) -> (res: Result<(), String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let numbering = match self.numbering(region) {
            Some(n) if medium_eq(self.topology.regions[region as usize].tier, Medium::Device) => n,
            _ => {
                let mut msg = "region ".to_owned();
                push_u64(&mut msg, region as u64);
                msg.push_str(" is no device region");
                return Err(msg);
            },
        };
        if let Some(refusal) = self.ungrantable(numbering, first, run) {
            return Err(refusal);
        }
        self.enter_segments(numbering, first, run);
        Ok(())
    }

    /// Whether `region`'s space has at least one segment in its segment table.
    pub open(crate) spec fn region_segmented_spec(&self, region: u8) -> bool {
        &&& (region as int) < self.topology.regions@.len()
        &&& (self.topology.regions@[region as int].space as int) < self.topology.segments@.len()
        &&& self.topology.segments@[self.topology.regions@[region as int].space as int]@.len() > 0
    }

    /// Maximum `first + units` (saturating at `u32::MAX`) across the first `n` entries of `table`.
    pub open(crate) spec fn table_max_end_spec(table: Seq<(Segment, u32, u32)>, n: int) -> u32
        decreases n,
    {
        if n <= 0 || n > table.len() {
            0
        } else {
            let prev = Self::table_max_end_spec(table, n - 1);
            let entry = table[n - 1];
            let end = if entry.1 as int + entry.2 as int > u32::MAX as int {
                u32::MAX
            } else {
                (entry.1 + entry.2) as u32
            };
            if end > prev { end } else { prev }
        }
    }

    /// Units past `reserved` covered by `region`'s segment table.
    pub open(crate) spec fn table_mapped_units_spec(&self, region: u8) -> u32 {
        if (region as int) < self.topology.regions@.len() {
            let space = self.topology.regions@[region as int].space as int;
            let reserved = self.topology.regions@[region as int].span_spec().0;
            let max_end = if space < self.topology.segments@.len() {
                Self::table_max_end_spec(self.topology.segments@[space]@, self.topology.segments@[space]@.len() as int)
            } else {
                0
            };
            if max_end > reserved { (max_end - reserved) as u32 } else { 0 }
        } else {
            0
        }
    }

    /// Units past `reserved` currently covered by `region`'s segment table.
    pub(crate) fn table_mapped_units(&self, region: u8) -> (res: u32)
        requires
            self.inv(),
        ensures
            res == self.table_mapped_units_spec(region),
    {
        if (region as usize) >= self.topology.regions.len() {
            return 0;
        }
        let space = self.topology.regions[region as usize].space as usize;
        let reserved = self.topology.regions[region as usize].span().0;
        if space >= self.topology.segments.len() {
            return 0;
        }
        let table = &self.topology.segments[space];
        let mut max_end: u32 = 0;
        let mut i: usize = 0;
        while i < table.len()
            invariant
                0 <= i <= table@.len(),
                max_end == Self::table_max_end_spec(table@, i as int),
            decreases table@.len() - i,
        {
            let (_, first, units) = table[i];
            let end = sat_add_u32(first, units);
            if end > max_end {
                max_end = end;
            }
            i = i + 1;
        }
        sat_sub_u32(max_end, reserved)
    }

    /// Whether session `client` closed its admission (`Request::Admission`): it attaches no owner
    /// until it opens it again.
    pub open(crate) spec fn admission_closed_spec(&self, client: ClientId) -> bool {
        self.topology.admission_closed@.contains(client)
    }

    /// Whether session `client` holds at least one live owner in `self.workload.owners` that is not lent.
    pub open(crate) spec fn session_has_unlent_owner_spec(&self, client: ClientId) -> bool {
        exists|o: OwnerId|
            #[trigger] self.workload.owners.dom_spec().contains((client, o))
            && !self.handoffs.lends.dom_spec().contains((client, o))
    }

    /// Whether session `peer` runs no step: its admission is closed (`admission_closed_spec`), so
    /// it attaches no owner, and every owner it holds is lent (`!session_has_unlent_owner_spec`),
    /// so none of its owners grows. A session's steps are placed by the lessee's allocator, which
    /// knows only the lessee's mapped units, so a session that may still step must not see the
    /// region grow past its own mapped units.
    pub open(crate) spec fn session_passive_spec(&self, peer: ClientId) -> bool {
        &&& self.admission_closed_spec(peer)
        &&& !self.session_has_unlent_owner_spec(peer)
    }

    /// Whether open peer session `peer` is an active writer relative to `caller`: an older
    /// predecessor (`epoch(peer) < epoch(caller)`) that runs no step (`session_passive_spec`)
    /// does not cap `caller`; every other open peer (same epoch, a newer epoch, or a predecessor
    /// that may still step: one whose admission is open, or that holds an owner it has not lent)
    /// is an active writer (`ActiveWriterCapExact`).
    pub open(crate) spec fn peer_active_writer_spec(&self, caller: ClientId, peer: ClientId) -> bool {
        &&& peer != caller
        &&& self.topology.sessions.dom_spec().contains(caller)
        &&& self.topology.sessions.dom_spec().contains(peer)
        &&& !(
            self.topology.sessions.map_view()[peer] < self.topology.sessions.map_view()[caller]
            && self.session_passive_spec(peer)
        )
    }

    /// Effective capped mapped units contributed by `peer` on `region`.
    pub open(crate) spec fn peer_effective_mapped_spec(&self, peer: ClientId, region: u8) -> u32 {
        let u = self.topology.mapped.map_view()[(peer, region)];
        let t = self.table_mapped_units_spec(region);
        if u < t { u } else { t }
    }

    /// Relational specification of [`Self::active_peer_cap`]: `cap` is the exact minimum effective
    /// mapped units across every active-writer peer of `caller` mapping segmented `region` (and
    /// `None` when `region` is not segment-backed or no active-writer peer maps it).
    pub open(crate) spec fn is_active_peer_cap_spec(
        &self,
        caller: ClientId,
        region: u8,
        cap: Option<u32>,
    ) -> bool {
        if !self.region_segmented_spec(region) {
            cap is None
        } else {
            match cap {
                None => forall|peer: ClientId|
                    !(#[trigger] self.topology.mapped.dom_spec().contains((peer, region))
                        && self.peer_active_writer_spec(caller, peer)),
                Some(c) => {
                    &&& exists|peer: ClientId|
                        #[trigger] self.topology.mapped.dom_spec().contains((peer, region))
                        && self.peer_active_writer_spec(caller, peer)
                        && self.peer_effective_mapped_spec(peer, region) == c
                    &&& forall|peer: ClientId|
                        #[trigger] self.topology.mapped.dom_spec().contains((peer, region))
                        && self.peer_active_writer_spec(caller, peer)
                        ==> c <= self.peer_effective_mapped_spec(peer, region)
                }
            }
        }
    }

    /// Whether session `client` runs no step ([`Self::session_passive_spec`]).
    pub(crate) fn session_passive(&self, client: ClientId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res == self.session_passive_spec(client),
    {
        self.topology.admission_closed_contains(client) && !self.session_has_unlent_owner(client)
    }

    /// Whether session `client` holds at least one live owner that is not lent.
    pub(crate) fn session_has_unlent_owner(&self, client: ClientId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res == self.session_has_unlent_owner_spec(client),
    {
        let mut i: usize = 0;
        while i < self.workload.owners.len()
            invariant
                self.inv(),
                0 <= i <= self.workload.owners.keys_spec().len(),
                forall|j: int| 0 <= j < i && (#[trigger] self.workload.owners.keys_spec()[j]).0 == client
                    ==> self.handoffs.lends.dom_spec().contains(self.workload.owners.keys_spec()[j]),
            decreases self.workload.owners.keys_spec().len() - i,
        {
            let key = *self.workload.owners.key_at(i);
            if key.0 == client && !self.handoffs.lends.contains_key(&key) {
                proof {
                    assert(self.workload.owners.dom_spec().contains((client, key.1)));
                    assert(!self.handoffs.lends.dom_spec().contains((client, key.1)));
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            assert forall|o: OwnerId|
                #[trigger] self.workload.owners.dom_spec().contains((client, o))
                implies self.handoffs.lends.dom_spec().contains((client, o))
            by {
                let j = choose|j: int|
                    0 <= j < self.workload.owners.keys_spec().len()
                        && self.workload.owners.keys_spec()[j] == (client, o);
                assert(self.workload.owners.keys_spec()[j].0 == client);
            };
        }
        false
    }

    /// Whether open peer session `peer` is an active writer relative to `caller`.
    pub(crate) fn peer_active_writer(&self, caller: ClientId, peer: ClientId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res == self.peer_active_writer_spec(caller, peer),
    {
        if peer == caller {
            return false;
        }
        let caller_idx = match self.topology.sessions_find(caller) {
            Some(i) => i,
            None => return false,
        };
        let peer_idx = match self.topology.sessions_find(peer) {
            Some(i) => i,
            None => return false,
        };
        proof {
            self.topology.sessions.lemma_map_view_at(caller_idx as int);
            self.topology.sessions.lemma_map_view_at(peer_idx as int);
        }
        let caller_epoch = *self.topology.sessions.val_at(caller_idx);
        let peer_epoch = *self.topology.sessions.val_at(peer_idx);
        if peer_epoch < caller_epoch && self.session_passive(peer) {
            return false;
        }
        true
    }

    /// Minimum mapped units across all open active-writer peers of `caller` sharing segmented
    /// device region `region`, or `None` when `region` is unsegmented or no active-writer peer
    /// maps it.
    pub(crate) fn active_peer_cap(&self, caller: ClientId, region: u8) -> (res: Option<u32>)
        requires
            self.inv(),
        ensures
            self.is_active_peer_cap_spec(caller, region, res),
    {
        if (region as usize) >= self.topology.regions.len() {
            return None;
        }
        let space = self.topology.regions[region as usize].space as usize;
        if space >= self.topology.segments.len() || self.topology.segments[space].len() == 0 {
            return None;
        }
        let table_mapped = self.table_mapped_units(region);
        let mut cap: Option<u32> = None;
        let mut i: usize = 0;
        while i < self.topology.mapped.len()
            invariant
                self.inv(),
                self.region_segmented_spec(region),
                table_mapped == self.table_mapped_units_spec(region),
                0 <= i <= self.topology.mapped.keys_spec().len(),
                match cap {
                    None => forall|j: int|
                        0 <= j < i
                            && (#[trigger] self.topology.mapped.keys_spec()[j]).1 == region
                            ==> !self.peer_active_writer_spec(caller, self.topology.mapped.keys_spec()[j].0),
                    Some(c) => {
                        &&& exists|j: int|
                            0 <= j < i
                            && (#[trigger] self.topology.mapped.keys_spec()[j]).1 == region
                            && self.peer_active_writer_spec(caller, self.topology.mapped.keys_spec()[j].0)
                            && self.peer_effective_mapped_spec(self.topology.mapped.keys_spec()[j].0, region) == c
                        &&& forall|j: int|
                            0 <= j < i
                            && (#[trigger] self.topology.mapped.keys_spec()[j]).1 == region
                            && self.peer_active_writer_spec(caller, self.topology.mapped.keys_spec()[j].0)
                            ==> c <= self.peer_effective_mapped_spec(self.topology.mapped.keys_spec()[j].0, region)
                    }
                },
            decreases self.topology.mapped.keys_spec().len() - i,
        {
            let (peer, reg) = *self.topology.mapped.key_at(i);
            let raw_units = *self.topology.mapped.val_at(i);
            proof {
                self.topology.mapped.lemma_map_view_at(i as int);
            }
            if reg == region && self.peer_active_writer(caller, peer) {
                let eff = if raw_units < table_mapped { raw_units } else { table_mapped };
                cap = match cap {
                    Some(cur) => Some(if eff < cur { eff } else { cur }),
                    None => Some(eff),
                };
            }
            i = i + 1;
        }
        proof {
            match cap {
                None => {
                    assert forall|peer: ClientId|
                        !(#[trigger] self.topology.mapped.dom_spec().contains((peer, region))
                            && self.peer_active_writer_spec(caller, peer))
                    by {
                        if self.topology.mapped.dom_spec().contains((peer, region))
                            && self.peer_active_writer_spec(caller, peer)
                        {
                            let j = choose|j: int|
                                0 <= j < self.topology.mapped.keys_spec().len()
                                    && self.topology.mapped.keys_spec()[j] == (peer, region);
                            assert(self.topology.mapped.keys_spec()[j].1 == region);
                        }
                    };
                }
                Some(c) => {
                    let j0 = choose|j: int|
                        0 <= j < self.topology.mapped.keys_spec().len()
                            && (#[trigger] self.topology.mapped.keys_spec()[j]).1 == region
                            && self.peer_active_writer_spec(caller, self.topology.mapped.keys_spec()[j].0)
                            && self.peer_effective_mapped_spec(self.topology.mapped.keys_spec()[j].0, region) == c;
                    let p0 = self.topology.mapped.keys_spec()[j0].0;
                    assert(self.topology.mapped.dom_spec().contains((p0, region)));
                    assert forall|peer: ClientId|
                        #[trigger] self.topology.mapped.dom_spec().contains((peer, region))
                        && self.peer_active_writer_spec(caller, peer)
                        implies c <= self.peer_effective_mapped_spec(peer, region)
                    by {
                        let j = choose|j: int|
                            0 <= j < self.topology.mapped.keys_spec().len()
                                && self.topology.mapped.keys_spec()[j] == (peer, region);
                        assert(self.topology.mapped.keys_spec()[j].1 == region);
                    };
                }
            }
        }
        cap
    }

    /// Spec predicate for [`Self::block_within_client_mapped`]: `bid` is a live block whose every
    /// run and page on a segmented device region lies within `client`'s mapped range.
    pub(crate) open spec fn block_within_client_mapped_spec(
        &self,
        client: ClientId,
        bid: BlockId,
    ) -> bool {
        &&& (bid as int) < self.store.blocks@.len()
        &&& self.store.blocks@[bid as int].is_some()
        &&& {
            let block = self.store.blocks@[bid as int].unwrap();
            &&& (forall|ri: int|
                0 <= ri < block.runs@.len() ==> {
                    let run = #[trigger] block.runs@[ri];
                    let r = run.region;
                    ((r as int) < self.topology.regions@.len()
                        && self.topology.regions@[r as int].tier == Medium::Device
                        && (self.topology.regions@[r as int].space as int)
                            < self.topology.segments@.len()
                        && self.topology.segments@[self.topology.regions@[r as int].space as int]@.len()
                            > 0) ==> {
                        &&& self.topology.mapped.dom_spec().contains((client, r))
                        &&& {
                            let mapped = self.topology.mapped.map_view()[(client, r)];
                            let cap_raw = self.topology.regions@[r as int].span_spec().0 as int
                                + mapped as int;
                            let cap_end = if cap_raw > u32::MAX as int {
                                u32::MAX as int
                            } else {
                                cap_raw
                            };
                            let run_raw = run.first as int + run.count as int;
                            let run_end = if run_raw > u32::MAX as int {
                                u32::MAX as int
                            } else {
                                run_raw
                            };
                            run_end <= cap_end
                        }
                    }
                })
            &&& match block.paged {
                Some(paged) => forall|pi: int|
                    0 <= pi < paged.pages@.len() ==> match #[trigger] paged.pages@[pi] {
                        Location::Page(p) => (p.arena <= 255
                            && (p.arena as int) < self.topology.regions@.len()
                            && self.topology.regions@[p.arena as int].tier == Medium::Device
                            && (self.topology.regions@[p.arena as int].space as int)
                                < self.topology.segments@.len()
                            && self.topology.segments@[self.topology.regions@[p.arena as int].space as int]@.len()
                                > 0) ==> {
                            let r = p.arena as u8;
                            &&& self.topology.mapped.dom_spec().contains((client, r))
                            &&& {
                                let mapped = self.topology.mapped.map_view()[(client, r)];
                                let cu_raw = self.topology.regions@[r as int].span_spec().0 as int
                                    + mapped as int;
                                let cap_units = if cu_raw > u32::MAX as int {
                                    u32::MAX as int
                                } else {
                                    cu_raw
                                };
                                let part = self.topology.regions@[r as int].part_bytes as int;
                                let cb_raw = cap_units * part;
                                let cap_bytes = if cb_raw > u64::MAX as int {
                                    u64::MAX as int
                                } else {
                                    cb_raw
                                };
                                let pe_raw = p.offset as int + p.bytes as int;
                                let pe_end = if pe_raw > u64::MAX as int {
                                    u64::MAX as int
                                } else {
                                    pe_raw
                                };
                                pe_end <= cap_bytes
                            }
                        },
                        _ => true,
                    },
                None => true,
            }
        }
    }

    /// Whether `bid` lies completely inside `client`'s mapped range for every segmented device
    /// region holding its runs or pages. Unsegmented regions are unrestricted.
    pub(crate) fn block_within_client_mapped(&self, client: ClientId, bid: BlockId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.block_within_client_mapped_spec(client, bid),
    {
        if bid >= self.store.blocks.len() {
            return false;
        }
        let block = match &self.store.blocks[bid] {
            Some(b) => b,
            None => return false,
        };
        let mut ri: usize = 0;
        while ri < block.runs.len()
            invariant
                self.inv(),
                (bid as int) < self.store.blocks@.len(),
                self.store.blocks@[bid as int] == Some(*block),
                0 <= ri <= block.runs@.len(),
                forall|k: int|
                    0 <= k < ri ==> {
                        let run = #[trigger] block.runs@[k];
                        let r = run.region;
                        ((r as int) < self.topology.regions@.len()
                            && self.topology.regions@[r as int].tier == Medium::Device
                            && (self.topology.regions@[r as int].space as int)
                                < self.topology.segments@.len()
                            && self.topology.segments@[self.topology.regions@[r as int].space as int]@.len()
                                > 0) ==> {
                            &&& self.topology.mapped.dom_spec().contains((client, r))
                            &&& {
                                let mapped = self.topology.mapped.map_view()[(client, r)];
                                let cap_raw = self.topology.regions@[r as int].span_spec().0 as int
                                    + mapped as int;
                                let cap_end = if cap_raw > u32::MAX as int {
                                    u32::MAX as int
                                } else {
                                    cap_raw
                                };
                                let run_raw = run.first as int + run.count as int;
                                let run_end = if run_raw > u32::MAX as int {
                                    u32::MAX as int
                                } else {
                                    run_raw
                                };
                                run_end <= cap_end
                            }
                        }
                    },
            decreases block.runs@.len() - ri,
        {
            let run = block.runs[ri];
            let r = run.region;
            if (r as usize) < self.topology.regions.len()
                && medium_eq(self.topology.regions[r as usize].tier, Medium::Device)
            {
                let sp = self.topology.regions[r as usize].space as usize;
                if sp < self.topology.segments.len() && self.topology.segments[sp].len() > 0 {
                    let mapped = match self.topology.mapped.get(&(client, r)) {
                        Some(m) => *m,
                        None => {
                            proof {
                                assert(block.runs@[ri as int] == run);
                            }
                            return false;
                        }
                    };
                    let cap_end = sat_add_u32(self.topology.regions[r as usize].span().0, mapped);
                    if sat_add_u32(run.first, run.count) > cap_end {
                        proof {
                            assert(block.runs@[ri as int] == run);
                        }
                        return false;
                    }
                }
            }
            ri = ri + 1;
        }
        if let Some(paged) = &block.paged {
            let mut pi: usize = 0;
            while pi < paged.pages.len()
                invariant
                    self.inv(),
                    (bid as int) < self.store.blocks@.len(),
                    self.store.blocks@[bid as int] == Some(*block),
                    block.paged == Some(*paged),
                    0 <= pi <= paged.pages@.len(),
                    forall|k: int|
                        0 <= k < pi ==> match #[trigger] paged.pages@[k] {
                            Location::Page(p) => (p.arena <= 255
                                && (p.arena as int) < self.topology.regions@.len()
                                && self.topology.regions@[p.arena as int].tier == Medium::Device
                                && (self.topology.regions@[p.arena as int].space as int)
                                    < self.topology.segments@.len()
                                && self.topology.segments@[self.topology.regions@[p.arena as int].space as int]@.len()
                                    > 0) ==> {
                                let r = p.arena as u8;
                                &&& self.topology.mapped.dom_spec().contains((client, r))
                                &&& {
                                    let mapped = self.topology.mapped.map_view()[(client, r)];
                                    let cu_raw = self.topology.regions@[r as int].span_spec().0 as int
                                        + mapped as int;
                                    let cap_units = if cu_raw > u32::MAX as int {
                                        u32::MAX as int
                                    } else {
                                        cu_raw
                                    };
                                    let part = self.topology.regions@[r as int].part_bytes as int;
                                    let cb_raw = cap_units * part;
                                    let cap_bytes = if cb_raw > u64::MAX as int {
                                        u64::MAX as int
                                    } else {
                                        cb_raw
                                    };
                                    let pe_raw = p.offset as int + p.bytes as int;
                                    let pe_end = if pe_raw > u64::MAX as int {
                                        u64::MAX as int
                                    } else {
                                        pe_raw
                                    };
                                    pe_end <= cap_bytes
                                }
                            },
                            _ => true,
                        },
                decreases paged.pages@.len() - pi,
            {
                if let Location::Page(p) = paged.pages[pi] {
                    if p.arena <= 255
                        && (p.arena as usize) < self.topology.regions.len()
                        && medium_eq(self.topology.regions[p.arena as usize].tier, Medium::Device)
                    {
                        let r = p.arena as u8;
                        let sp = self.topology.regions[r as usize].space as usize;
                        if sp < self.topology.segments.len() && self.topology.segments[sp].len() > 0 {
                            let mapped = match self.topology.mapped.get(&(client, r)) {
                                Some(m) => *m,
                                None => {
                                    proof {
                                        assert(paged.pages@[pi as int] == Location::Page(p));
                                    }
                                    return false;
                                }
                            };
                            let cap_units = sat_add_u32(self.topology.regions[r as usize].span().0, mapped);
                            let part = self.topology.regions[r as usize].part_bytes;
                            let cap_bytes = match super::util::checked_mul_u64(cap_units as u64, part) {
                                Some(v) => v,
                                None => u64::MAX,
                            };
                            if super::util::sat_add_u64(p.offset, p.bytes) > cap_bytes {
                                proof {
                                    assert(paged.pages@[pi as int] == Location::Page(p));
                                }
                                return false;
                            }
                        }
                    }
                }
                pi = pi + 1;
            }
        }
        true
    }

    /// Whether a peer cap transitioned from a tighter bound `old_cap` to a looser/absent `new_cap`.
    fn cap_lifted(old_cap: Option<u32>, new_cap: Option<u32>) -> bool {
        match (old_cap, new_cap) {
            (Some(_), None) => true,
            (Some(a), Some(b)) => b > a,
            (None, _) => false,
        }
    }

    /// Snapshots `(other_client, region, active_peer_cap)` for every open session `other_client != peer`
    /// that shares a mapped device region with `peer`.
    pub(crate) fn snapshot_region_caps_for_peer(
        &self,
        peer: ClientId,
    ) -> Vec<(ClientId, u8, Option<u32>)>
        requires
            self.inv(),
    {
        let mut out: Vec<(ClientId, u8, Option<u32>)> = Vec::new();
        let mut i: usize = 0;
        while i < self.topology.mapped.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.mapped.keys_spec().len(),
            decreases self.topology.mapped.keys_spec().len() - i,
        {
            let (other, r) = *self.topology.mapped.key_at(i);
            if other != peer && self.topology.mapped.contains_key(&(peer, r)) {
                let cap = self.active_peer_cap(other, r);
                out.push((other, r, cap));
            }
            i = i + 1;
        }
        out
    }

    /// Snapshots `(client, region, active_peer_cap)` for every open session mapping `region`.
    fn snapshot_region_caps_for_region(&self, region: u8) -> Vec<(ClientId, u8, Option<u32>)>
        requires
            self.inv(),
    {
        let mut out: Vec<(ClientId, u8, Option<u32>)> = Vec::new();
        let mut i: usize = 0;
        while i < self.topology.mapped.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.mapped.keys_spec().len(),
            decreases self.topology.mapped.keys_spec().len() - i,
        {
            let (client, r) = *self.topology.mapped.key_at(i);
            if r == region {
                let cap = self.active_peer_cap(client, region);
                out.push((client, region, cap));
            }
            i = i + 1;
        }
        out
    }

    /// Emits `Output::RegionCapLifted` into `self.outbox.asked` for every open session whose active peer
    /// cap strictly rose or disappeared relative to `before`.
    pub(crate) fn notify_cap_lifted(&mut self, before: &Vec<(ClientId, u8, Option<u32>)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let mut i: usize = 0;
        while i < before.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_pending_commits(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= i <= before@.len(),
            decreases before@.len() - i,
        {
            let (client, region, old_cap) = before[i];
            if self.topology.sessions_find(client).is_some() {
                let new_cap = self.active_peer_cap(client, region);
                if Self::cap_lifted(old_cap, new_cap) {
                    let ghost pre_asked = self.outbox.asked.view();
                    self.outbox.asked.push_back(super::machine::Output::RegionCapLifted {
                        client,
                        region,
                        cap_units: new_cap,
                    });
                    proof {
                        assert(super::seq_extends(pre_asked, self.outbox.asked.view()));
                    }
                }
            }
            i = i + 1;
        }
    }

    /// Removes every mapped-region record belonging to closed session `client`.
    fn mapped_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imports == old(self).handoffs.imports,
            forall|r: u8| !final(self).topology.mapped.dom_spec().contains((client, r)),
    {
        let mut keys: Vec<(ClientId, u8)> = Vec::new();
        let mut i: usize = 0;
        while i < self.topology.mapped.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.mapped.keys_spec().len(),
                forall|a: int| 0 <= a < i && (#[trigger] self.topology.mapped.keys_spec()[a]).0 == client
                    ==> keys@.contains(self.topology.mapped.keys_spec()[a]),
            decreases self.topology.mapped.keys_spec().len() - i,
        {
            let k = *self.topology.mapped.key_at(i);
            if k.0 == client {
                proof {
                    crate::collections::lemma_seq_push_contains(keys@, k);
                }
                keys.push(k);
            }
            i = i + 1;
        }
        proof {
            assert forall|r: u8| #[trigger] self.topology.mapped.dom_spec().contains((client, r))
                implies keys@.contains((client, r))
            by {
                let a = choose|a: int|
                    0 <= a < self.topology.mapped.keys_spec().len()
                        && self.topology.mapped.keys_spec()[a] == (client, r);
                assert(self.topology.mapped.keys_spec()[a].0 == client);
            };
        }
        let mut j: usize = 0;
        while j < keys.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.mapped.dom_spec().subset_of(old(self).topology.mapped.dom_spec()),
                forall|r: u8| #[trigger] old(self).topology.mapped.dom_spec().contains((client, r))
                    ==> keys@.contains((client, r)),
                forall|m: int| 0 <= m < j ==> !self.topology.mapped.dom_spec().contains(keys@[m]),
                0 <= j <= keys@.len(),
            decreases keys@.len() - j,
        {
            let _ = self.topology.mapped.remove(&keys[j]);
            j = j + 1;
        }
        proof {
            assert forall|r: u8| !self.topology.mapped.dom_spec().contains((client, r)) by {
                if self.topology.mapped.dom_spec().contains((client, r)) {
                    assert(old(self).topology.mapped.dom_spec().contains((client, r)));
                    assert(keys@.contains((client, r)));
                    let m = choose|m: int| 0 <= m < keys@.len() && keys@[m] == (client, r);
                    assert(!self.topology.mapped.dom_spec().contains(keys@[m]));
                }
            };
        }
    }

    /// Grants device region `region` the run of consecutive segments `run`, each with its units,
    /// the first from unit `first`: all of them, or none with the refusal. A grant on behalf of
    /// epoch `by_epoch` raises `self.topology.mapped` only for the open sessions of that epoch;
    /// a grant on behalf of no epoch (`None`) raises it for every open session. Peers whose cap
    /// rose are notified (`Output::RegionCapLifted`).
    pub(crate) fn grant_segments(
        &mut self,
        region: u8,
        first: u32,
        run: &[(Segment, u32)],
        by_epoch: Option<u64>,
    ) -> (res: Result<(), String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let caps_before = self.snapshot_region_caps_for_region(region);
        let granted = self.grant_segments_raw(region, first, run);
        if granted.is_ok() {
            if (region as usize) < self.topology.regions.len() {
                let mut end = first;
                let mut i: usize = 0;
                while i < run.len()
                    invariant
                        0 <= i <= run@.len(),
                    decreases run@.len() - i,
                {
                    end = sat_add_u32(end, run[i].1);
                    i = i + 1;
                }
                let reserved = self.topology.regions[region as usize].span().0;
                let new_mapped = sat_sub_u32(end, reserved);
                let mut updates: Vec<(ClientId, u32)> = Vec::new();
                let mut mi: usize = 0;
                while mi < self.topology.mapped.len()
                    invariant
                        self.inv(),
                        0 <= mi <= self.topology.mapped.keys_spec().len(),
                    decreases self.topology.mapped.keys_spec().len() - mi,
                {
                    let (c, r) = *self.topology.mapped.key_at(mi);
                    let cur = *self.topology.mapped.val_at(mi);
                    if r == region && new_mapped > cur {
                        let matches_epoch = match by_epoch {
                            Some(epoch) => match self.topology.sessions_find(c) {
                                Some(sidx) => *self.topology.sessions.val_at(sidx) == epoch,
                                None => false,
                            },
                            None => self.topology.sessions_find(c).is_some(),
                        };
                        if matches_epoch {
                            updates.push((c, new_mapped));
                        }
                    }
                    mi = mi + 1;
                }
                let mut ui: usize = 0;
                while ui < updates.len()
                    invariant
                        self.inv(),
                        super::keeps_held(*old(self), *self),
                        super::keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        0 <= ui <= updates@.len(),
                    decreases updates@.len() - ui,
                {
                    let (c, val) = updates[ui];
                    let _ = self.topology.mapped.insert((c, region), val);
                    ui = ui + 1;
                }
            }
            self.notify_cap_lifted(&caps_before);
        }
        granted
    }

    /// Withdraws `segment` from `region` on behalf of `by_epoch`, tightening `self.topology.mapped` for
    /// open sessions of `by_epoch` to at most the withdrawn segment's starting unit. A withdrawal on
    /// behalf of no epoch (`None`, the server reclaiming an entry nothing live holds) first shrinks a
    /// device region no session names to the withdrawn entry and closes it once it holds no unit.
    pub(crate) fn withdraw_segment(
        &mut self,
        region: u8,
        segment: Segment,
        by_epoch: Option<u64>,
    ) -> (res: Result<(), String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        // Check the tail before shrinking an idle region so a rejected middle segment leaves its capacity intact.
        let (_, first, _) = match self.segment_tail(region, segment) {
            Ok(tail) => tail,
            Err(msg) => return Err(msg),
        };
        if by_epoch.is_none() {
            let still = self.named_by_sessions();
            if !contains_u8(still.as_slice(), region)
                && (region as usize) < self.topology.regions.len()
                && medium_eq(self.topology.regions[region as usize].tier, Medium::Device)
                && self.topology.regions[region as usize].units() > 0
            {
                self.shrink_unnamed_for_withdraw(region, first);
                if (region as usize) < self.topology.regions.len()
                    && self.topology.regions[region as usize].units() == 0
                {
                    self.close_region(region);
                }
            }
        }
        let withdrawn = self.withdraw_tail(region, segment);
        if withdrawn.is_ok() {
            if by_epoch.is_none()
                && (region as usize) < self.topology.regions.len()
                && medium_eq(self.topology.regions[region as usize].tier, Medium::Device)
                && !self.topology.regions[region as usize].is_closed()
                && self.topology.regions[region as usize].units() == 0
                && !self.region_has_segments(region)
            {
                let still = self.named_by_sessions();
                if !contains_u8(still.as_slice(), region) {
                    self.close_region(region);
                }
            }
            if let Some(epoch) = by_epoch {
                if (region as usize) < self.topology.regions.len() {
                    let reserved = self.topology.regions[region as usize].span().0;
                    let kept = sat_sub_u32(first, reserved);
                    let mut updates: Vec<(ClientId, u32)> = Vec::new();
                    let mut mi: usize = 0;
                    while mi < self.topology.mapped.len()
                        invariant
                            self.inv(),
                            0 <= mi <= self.topology.mapped.keys_spec().len(),
                        decreases self.topology.mapped.keys_spec().len() - mi,
                    {
                        let (c, r) = *self.topology.mapped.key_at(mi);
                        let cur = *self.topology.mapped.val_at(mi);
                        if r == region {
                            if let Some(sidx) = self.topology.sessions_find(c) {
                                if *self.topology.sessions.val_at(sidx) == epoch && kept < cur {
                                    updates.push((c, kept));
                                }
                            }
                        }
                        mi = mi + 1;
                    }
                    let mut ui: usize = 0;
                    while ui < updates.len()
                        invariant
                            self.inv(),
                            super::keeps_held(*old(self), *self),
                            super::keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            0 <= ui <= updates@.len(),
                        decreases updates@.len() - ui,
                    {
                        let (c, val) = updates[ui];
                        let _ = self.topology.mapped.insert((c, region), val);
                        ui = ui + 1;
                    }
                }
            }
        }
        withdrawn
    }

    /// Authoritative segment table, active-writer peer mapped cap, and count of open sessions
    /// mapping `region`.
    pub fn region_peer_state(
        &self,
        caller: Option<ClientId>,
        caller_epoch: u64,
        region: u8,
    ) -> (Segments, Option<u32>, u32)
        requires
            self.inv(),
    {
        let table = self.segments_of(region);
        let peer_cap = match caller {
            Some(c) => self.active_peer_cap(c, region),
            None => {
                if (region as usize) >= self.topology.regions.len() {
                    None
                } else {
                    let sp = self.topology.regions[region as usize].space as usize;
                    if sp >= self.topology.segments.len() || self.topology.segments[sp].len() == 0 {
                        None
                    } else {
                        let table_mapped = self.table_mapped_units(region);
                        let mut cap: Option<u32> = None;
                        let mut i: usize = 0;
                        while i < self.topology.mapped.len()
                            invariant
                                self.inv(),
                                0 <= i <= self.topology.mapped.keys_spec().len(),
                            decreases self.topology.mapped.keys_spec().len() - i,
                        {
                            let (peer, r) = *self.topology.mapped.key_at(i);
                            let raw_units = *self.topology.mapped.val_at(i);
                            if r == region {
                                if let Some(sidx) = self.topology.sessions_find(peer) {
                                    let peer_epoch = *self.topology.sessions.val_at(sidx);
                                    let active = peer_epoch != caller_epoch
                                        && !(peer_epoch < caller_epoch
                                            && self.session_passive(peer));
                                    if active {
                                        let eff = if raw_units < table_mapped {
                                            raw_units
                                        } else {
                                            table_mapped
                                        };
                                        cap = match cap {
                                            Some(cur) => Some(if eff < cur { eff } else { cur }),
                                            None => Some(eff),
                                        };
                                    }
                                }
                            }
                            i = i + 1;
                        }
                        cap
                    }
                }
            }
        };
        let mut sessions: u32 = 0;
        let mut i: usize = 0;
        while i < self.topology.mapped.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.mapped.keys_spec().len(),
            decreases self.topology.mapped.keys_spec().len() - i,
        {
            if self.topology.mapped.key_at(i).1 == region {
                sessions = sat_add_u32(sessions, 1);
            }
            i = i + 1;
        }
        (table, peer_cap, sessions)
    }

    /// Only the last segment can leave. Already mapped units keep their addresses and numbers.
    fn segment_tail(&self, region: u8, segment: Segment) -> (res: Result<(Numbering, u32, u32), String>)
        requires
            self.inv(),
        ensures
            match res {
                Ok((numbering, first, units)) => {
                    let space = numbering.0 as int;
                    &&& space < self.topology.segments@.len()
                    &&& self.topology.segments@[space]@.len() > 0
                    &&& self.topology.segments@[space]@.last() == (segment, first, units)
                },
                Err(_) => true,
            },
    {
        let numbering = match self.numbering(region) {
            Some(n) => n,
            None => {
                let mut msg = "no region ".to_owned();
                push_u64(&mut msg, region as u64);
                return Err(msg);
            }
        };
        let space = numbering.0 as usize;
        if space < self.topology.segments.len() {
            let table = &self.topology.segments[space];
            if !table.is_empty() {
                let (tail, first, units) = table[table.len() - 1];
                if segment_eq(tail, segment) {
                    return Ok((numbering, first, units));
                }
            }
        }
        let mut msg = format_segment_name(segment);
        msg.push_str(" is not the last segment in the table");
        Err(msg)
    }

    /// Success removes one entry from the named table and preserves its prefix and every other table.
    pub closed spec fn removed_tail(&self, after: &Self, segment: Segment) -> bool {
        exists|i: int|
            0 <= i < self.topology.segments@.len()
            && self.topology.segments@[i]@.len() > 0
            && self.topology.segments@[i]@.last().0 == segment
            && after.topology.segments@.len() == self.topology.segments@.len()
            && #[trigger] after.topology.segments@[i]@ == self.topology.segments@[i]@.drop_last()
            && (forall|j: int| 0 <= j < self.topology.segments@.len() && j != i
                ==> after.topology.segments@[j] == self.topology.segments@[j])
    }

    /// Withdraw the tail in the region's address space. Preserve the table if any of its units are occupied.
    pub(crate) fn withdraw_tail(&mut self, region: u8, segment: Segment) -> (res: Result<(), String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            res.is_ok() ==> old(self).removed_tail(final(self), segment),
            res.is_err() ==> old(self).keeps_segment_tables(final(self)),
    {
        let (numbering, first, units) = match self.segment_tail(region, segment) {
            Ok(tail) => tail,
            Err(msg) => return Err(msg),
        };
        if let Some((offset, bytes)) = Self::segment_bytes(numbering, first, units) {
            if !self.withdraw(numbering.0, offset, bytes) {
                let mut msg = "a unit of ".to_owned();
                msg.push_str(format_segment_name(segment).as_str());
                msg.push_str(" is in a region");
                return Err(msg);
            }
        }
        let space = numbering.0 as usize;
        let mut segs: Segments = Vec::new();
        self.topology.segments.set_and_swap(space, &mut segs);
        let _ = segs.pop();
        self.topology.segments.set_and_swap(space, &mut segs);
        proof {
            assert(self.topology.segments@[space as int]@ ==
                old(self).topology.segments@[space as int]@.drop_last());
        }
        Ok(())
    }

    /// Once the tail's units have returned, the holder can recheck ownership of the segment.
    /// A withdrawal request ceases to apply when the tail is replaced.
    pub fn tail_free(&self, region: u8, segment: Segment) -> bool
        requires
            self.inv(),
    {
        let Ok((numbering, first, units)) = self.segment_tail(region, segment) else {
            return false;
        };
        let Some((offset, bytes)) = Self::segment_bytes(numbering, first, units) else {
            return true;
        };
        let idx = numbering.0 as usize;
        idx < self.topology.quota.len() && (bytes == 0
            || super::util::covering_range(&self.topology.quota[idx], offset, bytes).is_some())
    }

    /// On failed reclamation, count blocks with any physical page overlapping the tail by region.
    /// Include regions with units that have been granted but not yet assigned to blocks.
    pub fn tail_occupants(&self, region: u8, segment: Segment) -> Vec<(u8, usize)>
        requires
            self.inv(),
    {
        let mut owners = Vec::new();
        let Ok((numbering, first, units)) = self.segment_tail(region, segment) else {
            return owners;
        };
        let Some((start, bytes)) = Self::segment_bytes(numbering, first, units) else {
            return owners;
        };
        let end = start + bytes;
        let mut r: usize = 0;
        while r < self.topology.regions.len() && r <= u8::MAX as usize
            invariant
                self.inv(),
                0 <= r <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - r,
        {
            let owner = &self.topology.regions[r];
            if owner.space == numbering.0 && owner.unit_bytes > 0 {
                let from = start / owner.unit_bytes;
                let to = div_ceil_u64(end, owner.unit_bytes);
                if from < u32::MAX as u64 && !owner.outside_holds(
                    from as u32, if to > u32::MAX as u64 { u32::MAX } else { to as u32 },
                ) {
                    let lo = super::util::sat_mul_u64(from, owner.part_bytes);
                    let hi = super::util::sat_mul_u64(to, owner.part_bytes);
                    let mut count: usize = 0;
                    let mut id: usize = 0;
                    while id < self.store.blocks.len()
                        invariant
                            self.inv(),
                            count <= id <= self.store.blocks@.len(),
                        decreases self.store.blocks@.len() - id,
                    {
                        let pages = self.block_stated(id);
                        let mut p: usize = 0;
                        while p < pages.len()
                            invariant_except_break
                                count <= id,
                            invariant
                                id < self.store.blocks@.len(),
                                id < usize::MAX,
                                0 <= p <= pages@.len(),
                            ensures count <= id + 1,
                            decreases pages@.len() - p,
                        {
                            let page = pages[p];
                            if page.arena as usize == r && page.offset < hi
                                && lo < super::util::sat_add_u64(page.offset, page.bytes) {
                                count = count + 1;
                                break;
                            }
                            p = p + 1;
                        }
                        id = id + 1;
                    }
                    owners.push((r as u8, count));
                }
            }
            r = r + 1;
        }
        owners
    }

    /// The segment table of the memory space of a region.
    pub fn segments_of(&self, region: u8) -> Segments
        requires
            self.inv(),
    {
        match self.numbering(region) {
            Some((space, _, _)) if (space as usize) < self.topology.segments.len() => {
                crate::collections::copy_vec(&self.topology.segments[space as usize])
            }
            _ => Vec::new(),
        }
    }

    /// The limit of the numbering of a region.
    pub fn limit_of(&self, region: u8) -> u32
        requires
            self.inv(),
    {
        match self.numbering(region) {
            Some((_, _, (_, limit))) => limit,
            None => 0,
        }
    }

    /// The active units of region `region`, the prefix of its address range it holds; none for
    /// a number the pool does not hold.
    pub fn units_of(&self, region: u8) -> u32
        requires
            self.inv(),
    {
        if (region as usize) < self.topology.regions.len() {
            self.topology.regions[region as usize].units()
        } else {
            0
        }
    }

    /// The active unit count of host-tier region `region` while it is present and not retired;
    /// `None` for device regions, unknown region numbers, or retired host regions.
    pub fn host_units_of(&self, region: u8) -> Option<u32>
        requires
            self.inv(),
    {
        if (region as usize) < self.topology.regions.len()
            && medium_eq(self.topology.regions[region as usize].tier, Medium::Host)
            && !self.retired(region)
        {
            Some(self.topology.regions[region as usize].units())
        } else {
            None
        }
    }

    /// The limit of the numbering a layout's region `stated` is opened with.
    fn stated_limit(&self, stated: &crate::storage::Region) -> u32
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.topology.regions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - i,
        {
            if str_eq(self.topology.regions[i].name.as_str(), stated.name.as_str()) {
                return self.topology.regions[i].span().1;
            }
            i = i + 1;
        }
        stated.limit
    }

    /// The number of the region stated under `name`.
    pub fn region_number(&self, name: &str) -> (res: Option<u8>)
        requires
            self.inv(),
        ensures
            match res {
                Some(n) => (n as usize) < self.num_regions_spec(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.topology.regions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - i,
        {
            if str_eq(self.topology.regions[i].name.as_str(), name) {
                return Some(i as u8);
            }
            i = i + 1;
        }
        None
    }

    /// Opens a region named `name` of `limit` units over a memory space (`bounds = (reserved, units, limit)`).
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn open_region(
        &mut self,
        name: &str,
        tier: Medium,
        space: u8,
        bytes: (u64, u64),
        bounds: (u32, u32, u32),
    ) -> (id: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() >= old(self).num_regions_spec(),
    {
        self.open_region_with(name, tier, space, bytes, bounds, None)
    }

    fn open_region_with(
        &mut self,
        name: &str,
        tier: Medium,
        space: u8,
        (unit_bytes, part_bytes): (u64, u64),
        (reserved, units, limit): (u32, u32, u32),
        memory: Option<u8>,
    ) -> (id: u8)
        requires
            old(self).inv(),
            match memory { Some(m) => m < 64, None => true },
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() >= old(self).topology.regions@.len(),
    {
        // A closed region with zero held units, no live arena ledger, and no pending bounded
        // close eviction leaves its number to a new one.
        let mut reused: Option<usize> = None;
        let mut idx: usize = 0;
        while idx < self.topology.regions.len()
            invariant_except_break
                reused.is_none(),
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                0 <= idx <= self.topology.regions@.len(),
            ensures
                match reused {
                    Some(r) => r < self.topology.regions@.len()
                        && self.topology.regions@[r as int].closed_spec()
                        && self.topology.regions@[r as int].units_spec() == 0,
                    None => true,
                },
            decreases self.topology.regions@.len() - idx,
        {
            if self.region_reusable(idx) {
                reused = Some(idx);
                break;
            }
            idx = idx + 1;
        }
        let target_idx: usize = match reused {
            Some(r) => r,
            None => {
                if self.topology.regions.len() >= REGIONS {
                    return (REGIONS - 1) as u8;
                }
                self.topology.regions.len()
            }
        };
        let id = target_idx as u8;
        let safe_reserved = if reserved <= limit { reserved } else { limit };
        let mut region = Region::new(
            id,
            name,
            tier,
            space,
            (unit_bytes, part_bytes),
            (safe_reserved, 0, limit),
            memory,
        );
        if (space as usize) < self.topology.quota.len()
            && (unit_bytes == 0 || (limit as u64) <= u64::MAX / unit_bytes)
        {
            proof {
                if unit_bytes > 0 {
                    assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                        requires
                            unit_bytes > 0,
                            (limit as u64) <= u64::MAX / unit_bytes;
                }
            }
            let mut ranges: Vec<(u64, u64)> = Vec::new();
            self.topology.quota.set_and_swap(space as usize, &mut ranges);
            let _ = region.grow_from_quota(units, &mut ranges);
            self.topology.quota.set_and_swap(space as usize, &mut ranges);
        }

        let ghost old_regions = self.topology.regions@;
        proof {
            assert(region.free_set().union(region.outside_set()) =~= region.span_set()) by {
                assert forall|u: int| region.span_set().contains(u) implies
                    region.free_set().contains(u) || region.outside_set().contains(u)
                by {
                    assert(region.free_set().union(region.outside_set()).contains(u));
                };
            };
        }
        match reused {
            Some(r) => {
                proof {
                    // Since `old_regions[r].units == 0`, its `outside` covers its entire span,
                    // so NO live block in `self.store.blocks` holds any run in region `r`!
                    let old_reg = old_regions[r as int];
                    lemma_full_outside_covers_span(
                        old_reg.outside_seq(),
                        r as u8,
                        old_reg.span_spec().0,
                        old_reg.span_spec().1,
                    );
                    assert forall|bid: int, k: int|
                        0 <= bid < self.store.blocks@.len()
                            && self.store.blocks@[bid].is_some()
                            && 0 <= k < self.store.blocks@[bid].unwrap().runs@.len()
                        implies (#[trigger] self.store.blocks@[bid].unwrap().runs@[k]).region != r as u8
                    by {
                        let run = self.store.blocks@[bid].unwrap().runs@[k];
                        if run.region == r as u8 {
                            let u = run.first as int;
                            assert(run.unit_set().contains(u));
                            assert(old_reg.outside_set().contains(u));
                            assert(!old_reg.outside_set().disjoint(run.unit_set()));
                        }
                    };
                }
                let ghost pre_reuse = *self;
                self.topology.regions[r] = region;
                proof {
                    // No live block lies in the reused region: every block an owner names lies
                    // where it lay (P9).
                    super::swap::lemma_owner_entries_live(pre_reuse);
                    assert forall|o: (ClientId, OwnerId), c: int, p: u32|
                        self.workload.owners.map_view().dom().contains(o)
                            && #[trigger] super::owner_names_host(self.workload.owners.map_view()[o], c, p, self.store.blocks@, self.topology.regions@)
                        implies self.handoffs.lends.dom_spec().contains(o) || (
                            self.workload.owners.map_view().dom().contains(o)
                                && super::owner_names_host(self.workload.owners.map_view()[o], c, p, self.store.blocks@, pre_reuse.topology.regions@)
                                && (self.handoffs.lends.dom_spec().contains(o) ==> self.handoffs.lends.dom_spec().contains(o))
                        )
                    by {
                        let b = super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[c]@, p).unwrap().block_id_spec();
                        let run0 = self.store.blocks@[b as int].unwrap().runs@[0];
                        assert(run0.region != r as u8);
                        assert(self.topology.regions@[run0.region as int] == pre_reuse.topology.regions@[run0.region as int]);
                    };
                    super::lemma_host_blocks_lent(
                        self.workload.owners.map_view(),
                        self.handoffs.lends.dom_spec(),
                        self.store.blocks@,
                        pre_reuse.topology.regions@,
                        self.workload.owners.map_view(),
                        self.handoffs.lends.dom_spec(),
                        self.store.blocks@,
                        self.topology.regions@,
                    );
                }
                proof {
                    assert(super::regions_covered(self.topology.regions@, self.store.blocks@)) by {
                        assert forall|ri: int, u: int|
                            0 <= ri < self.topology.regions@.len()
                                && (#[trigger] self.topology.regions@[ri].member_set().contains(u))
                                && !self.topology.regions@[ri].free_set().contains(u)
                            implies (
                                super::runs_hold_unit(Seq::empty(), ri as u8, u)
                                || exists|bid: int|
                                    0 <= bid < self.store.blocks@.len()
                                        && (#[trigger] self.store.blocks@[bid]).is_some()
                                        && super::runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, ri as u8, u)
                            )
                        by {
                            if ri == r as int {
                                assert(self.topology.regions@[ri].span_set().contains(u));
                                assert(!self.topology.regions@[ri].outside_set().contains(u));
                                assert(self.topology.regions@[ri].free_set().contains(u));
                            } else {
                                assert(old_regions[ri] == self.topology.regions@[ri]);
                                assert(old_regions[ri].member_set().contains(u));
                                assert(!old_regions[ri].free_set().contains(u));
                            }
                        };
                    };
                    assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                        match #[trigger] self.store.blocks@[bid] {
                            None => true,
                            Some(b) => b.wf(self.topology.regions@),
                        }
                    by {
                        if let Some(b) = self.store.blocks@[bid] {
                            assert forall|k: int| 0 <= k < b.runs@.len() implies {
                                let run = #[trigger] b.runs@[k];
                                &&& (run.region as int) < self.topology.regions@.len()
                                &&& run.wf(
                                    run.region,
                                    self.topology.regions@[run.region as int].span_spec().0,
                                    self.topology.regions@[run.region as int].span_spec().1,
                                )
                                &&& self.topology.regions@[run.region as int].free_set().disjoint(run.unit_set())
                                &&& self.topology.regions@[run.region as int].outside_set().disjoint(run.unit_set())
                            } by {
                                let run = b.runs@[k];
                                assert(run.region != r as u8);
                                assert(self.topology.regions@[run.region as int] == old_regions[run.region as int]);
                            };
                        }
                    };
                }
            }
            None => {
                let ghost pre_push = *self;
                self.topology.regions.push(region);
                proof { super::swap::lemma_host_lent_meta(pre_push, *self); }
                proof {
                    assert(super::regions_covered(self.topology.regions@, self.store.blocks@)) by {
                        assert forall|ri: int, u: int|
                            0 <= ri < self.topology.regions@.len()
                                && (#[trigger] self.topology.regions@[ri].member_set().contains(u))
                                && !self.topology.regions@[ri].free_set().contains(u)
                            implies (
                                super::runs_hold_unit(Seq::empty(), ri as u8, u)
                                || exists|bid: int|
                                    0 <= bid < self.store.blocks@.len()
                                        && (#[trigger] self.store.blocks@[bid]).is_some()
                                        && super::runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, ri as u8, u)
                            )
                        by {
                            if ri == old_regions.len() {
                                assert(self.topology.regions@[ri].span_set().contains(u));
                                assert(!self.topology.regions@[ri].outside_set().contains(u));
                                assert(self.topology.regions@[ri].free_set().contains(u));
                            } else {
                                assert(old_regions[ri] == self.topology.regions@[ri]);
                                assert(old_regions[ri].member_set().contains(u));
                                assert(!old_regions[ri].free_set().contains(u));
                            }
                        };
                    };
                    assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                        match #[trigger] self.store.blocks@[bid] {
                            None => true,
                            Some(b) => b.wf(self.topology.regions@),
                        }
                    by {
                        if let Some(b) = self.store.blocks@[bid] {
                            assert forall|k: int| 0 <= k < b.runs@.len() implies {
                                let run = #[trigger] b.runs@[k];
                                &&& (run.region as int) < self.topology.regions@.len()
                                &&& run.wf(
                                    run.region,
                                    self.topology.regions@[run.region as int].span_spec().0,
                                    self.topology.regions@[run.region as int].span_spec().1,
                                )
                                &&& self.topology.regions@[run.region as int].free_set().disjoint(run.unit_set())
                                &&& self.topology.regions@[run.region as int].outside_set().disjoint(run.unit_set())
                            } by {
                                let run = b.runs@[k];
                                assert((run.region as int) < old_regions.len());
                                assert(self.topology.regions@[run.region as int] == old_regions[run.region as int]);
                            };
                        }
                    };
                }
            }
        }
        let ghost pre_sync = self.topology.regions@;
        let ghost pre_sync_pool = *self;
        super::sync_immutable_partners(&mut self.topology.regions, &self.workload.groups);
        proof {
            super::lemma_regions_partner_only_preserves(
                pre_sync,
                self.topology.regions@,
                self.store.blocks@,
                self.workload.groups.vals_spec(),
            );
            // The partner sync changes no region's tier and no block, so every block an owner
            // names lies where it lay (P9). Every live block's runs lie in regions of `pre_sync`.
            assert forall|b: int|
                0 <= b < self.store.blocks@.len()
                    && (#[trigger] self.store.blocks@[b]).is_some()
                    && self.store.blocks@[b].unwrap().runs@.len() > 0
                implies (self.store.blocks@[b].unwrap().runs@[0].region as int) < pre_sync.len()
            by {
                assert(match self.store.blocks@[b] {
                    None => true,
                    Some(blk) => blk.wf(pre_sync),
                });
            };
            super::lemma_host_blocks_lent_runs_kept(
                pre_sync_pool.workload.owners.map_view(),
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                pre_sync,
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        id
    }

    /// Whether region slot `idx` is closed, holds zero units, has no pending bounded close
    /// eviction, and is no longer referenced by any arena ledger, so its region number may be
    /// safely reassigned to a newly opened region.
    /// Whether any live block in `self.store.blocks` currently reports `region` as its owning
    /// region (`block.region() == region`). Prevents reusing a closed region index while a live
    /// block published elsewhere still carries that index as its `region()`.
    fn has_live_block_in_region(&self, region: u8) -> bool
        requires
            self.inv(),
    {
        let mut bi: usize = 0;
        while bi < self.store.blocks.len()
            invariant
                self.inv(),
                0 <= bi <= self.store.blocks@.len(),
            decreases self.store.blocks@.len() - bi,
        {
            if let Some(b) = &self.store.blocks[bi] {
                if b.region() == region {
                    return true;
                }
            }
            bi = bi + 1;
        }
        false
    }

    pub(crate) fn region_reusable(&self, idx: usize) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> idx < self.topology.regions@.len()
                && self.topology.regions@[idx as int].closed_spec()
                && self.topology.regions@[idx as int].units_spec() == 0,
    {
        idx < self.topology.regions.len()
            && self.topology.regions[idx].is_closed()
            && self.topology.regions[idx].units() == 0
            && !self.has_pending_close_region(idx as u8)
            && self.arena_ledger(idx as u8).is_none()
            && !self.has_live_block_in_region(idx as u8)
    }

    /// Closes a region that no session names any more: its copies leave
    /// their entries and its memory returns to the quota.
    pub(crate) fn close_region(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        if (region as usize) >= self.topology.regions.len() {
            return;
        }
        self.close_region_and_return_quota(region);
        let mut next_offset: u64 = 0;
        let mut paged_done = false;
        let mut np_cursor: usize = 0;
        let mut done = false;
        while !done
            invariant
                self.inv(),
                super::keeps_held(*old(self), *self),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                super::reclaim_frame(*old(self), *self),
            decreases if done { 0nat } else { 1nat },
        {
            let (d, o, pd, nc, _) = self.close_region_slice(
                region,
                next_offset,
                paged_done,
                np_cursor,
                usize::MAX,
            );
            done = d;
            next_offset = o;
            paged_done = pd;
            np_cursor = nc;
            if !done {
                break;
            }
        }
    }

    /// Retires the host region `region` when no open session names it: closes it as a session's
    /// end closes a device region ([`Self::close_region`]), so the copies only the cache holds
    /// leave it and its free units leave it, and the copies other holders still hold (a task
    /// that copies to or from it, a hold) leave the cache as those holders let go
    /// ([`Self::reclaim`]). A region a session names, a device region, or a number the pool gives
    /// no region is left as it is. Asked again of a closed region, it lets go of what became
    /// free since. Returns whether the region is retired ([`Self::retired`]).
    ///
    /// The Storage Server asks it of the host regions no session names, oldest first, when new
    /// host storage does not fit what the host admits, and releases a retired region's memory. A session that names a region before it is retired reopens it ([`Self::admit`]).
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn retire_region(&mut self, region: u8) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.retire_region_budgeted(region, usize::MAX)
    }

    /// Bounded variant of [`Self::retire_region`]: marks the unnamed host region closed
    /// immediately (so its copies become invisible to foreground lookups and its free units
    /// return to quota), advances eviction by up to `budget` entries inline (`usize::MAX` runs
    /// synchronously; smaller budgets drain the remainder through [`Self::step_maintenance`]),
    /// and returns whether the region is already fully retired ([`Self::retired`]).
    pub(crate) fn retire_region_budgeted(&mut self, region: u8, budget: usize) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if (region as usize) >= self.topology.regions.len()
            || !medium_eq(self.topology.regions[region as usize].tier, Medium::Host)
        {
            return false;
        }
        let named = self.named_by_sessions();
        if contains_u8(named.as_slice(), region) {
            return false;
        }
        let _ = self.close_region_budgeted(region, budget);
        self.retired(region)
    }

    /// Attaches a host region to an open session `client`, binding the stated classes' host tier
    /// and per-group host parts so the session may `Store` and `Load` blocks through it without
    /// altering steady-state sessions that already bind a different host region.
    #[verifier::spinoff_prover]
    pub(crate) fn attach_host(
        &mut self,
        client: ClientId,
        attach: &crate::storage::HostAttachment,
    ) -> (res: Result<(u8, u32), String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() >= old(self).num_regions_spec(),
    {
        if self.topology.sessions_find(client).is_none() {
            let mut msg = "session ".to_owned();
            push_u64(&mut msg, client as u64);
            msg.push_str(" is not open");
            return Err(msg);
        }
        let Some(cidx) = self.topology.classes_find(client) else {
            return Err("session states no classes".to_owned());
        };
        let region = &attach.region;
        if !medium_eq(region.tier, Medium::Host) {
            return Err("attached region must have host tier".to_owned());
        }
        if region.part_bytes == 0
            || region.unit_bytes == 0
            || region.unit_bytes % region.part_bytes != 0
            || (region.unit_bytes / region.part_bytes) > u32::MAX as u64
        {
            return Err("attached host region states invalid unit or part bytes".to_owned());
        }
        let end_ok = match checked_add_u32(region.reserved, region.units) {
            Some(e) => e <= region.limit,
            None => false,
        };
        if !end_ok || region.memory.as_str().len() > 0 || region.segments.len() > 0 {
            return Err("attached host region states invalid bounds or device fields".to_owned());
        }
        if attach.bindings.len() == 0 {
            return Err("attached host region states no class binding".to_owned());
        }

        let known = self.region_number(region.name.as_str());
        if let Some(num) = known {
            let found = &self.topology.regions[num as usize];
            let space_matches = (found.space as usize) < self.topology.spaces.len()
                && str_eq(self.topology.spaces[found.space as usize].as_str(), region.space.as_str());
            let same = medium_eq(found.tier, Medium::Host)
                && space_matches
                && found.unit_bytes == region.unit_bytes
                && found.part_bytes == region.part_bytes
                && found.span().0 == region.reserved
                && found.memory().is_none();
            if !same {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" is stated with another layout than before");
                return Err(msg);
            }
        } else {
            let mut reusable: usize = 0;
            let mut rk: usize = 0;
            while rk < self.topology.regions.len()
                invariant
                    self.inv(),
                    0 <= rk <= self.topology.regions@.len(),
                    reusable <= rk,
                decreases self.topology.regions@.len() - rk,
            {
                if self.region_reusable(rk) {
                    reusable = reusable + 1;
                }
                rk = rk + 1;
            }
            if reusable == 0 && self.topology.regions.len() >= REGIONS {
                let mut msg = "a deployment's buffer pool numbers at most ".to_owned();
                push_u64(&mut msg, REGIONS as u64);
                msg.push_str(" regions");
                return Err(msg);
            }
        }

        let class_count = self.topology.classes.val_at(cidx).0.len();
        let mut bi: usize = 0;
        while bi < attach.bindings.len()
            invariant
                self.inv(),
                cidx < self.topology.classes.keys_spec().len(),
                class_count == self.topology.classes.vals_spec()[cidx as int].0@.len(),
                0 <= bi <= attach.bindings@.len(),
            decreases attach.bindings@.len() - bi,
        {
            let cls = attach.bindings[bi].0 as usize;
            if cls >= class_count {
                let mut msg = "class ".to_owned();
                push_u64(&mut msg, cls as u64);
                msg.push_str(" names no class of session");
                return Err(msg);
            }
            if let Some((existing, _)) = self.topology.classes.val_at(cidx).0[cls].host {
                let same_target = match known {
                    Some(num) => existing == num,
                    None => false,
                };
                if !same_target {
                    let mut msg = "class ".to_owned();
                    push_u64(&mut msg, cls as u64);
                    msg.push_str(" already names another host region");
                    return Err(msg);
                }
            }
            bi = bi + 1;
        }

        // Validate group part bindings and memory bit budget before mutating state.
        let mut stated_mems: Vec<(String, Option<u32>)> = Vec::new();
        let mut gi: usize = 0;
        while gi < attach.parts.len()
            invariant
                self.inv(),
                0 <= gi <= attach.parts@.len(),
            decreases attach.parts@.len() - gi,
        {
            let (gid, ref class_parts) = attach.parts[gi];
            if self.workload.groups_find(client, gid).is_none() {
                let mut msg = "group ".to_owned();
                push_u64(&mut msg, gid.0 as u64);
                msg.push_str(" is not open in session");
                return Err(msg);
            }
            let mut cpi: usize = 0;
            while cpi < class_parts.len()
                invariant
                    self.inv(),
                    0 <= cpi <= class_parts@.len(),
                decreases class_parts@.len() - cpi,
            {
                let (cls, ref plist) = class_parts[cpi];
                if (cls as usize) >= class_count {
                    return Err("group host part names no class of session".to_owned());
                }
                let mut pi: usize = 0;
                while pi < plist.len()
                    invariant
                        self.inv(),
                        0 <= pi <= plist@.len(),
                    decreases plist@.len() - pi,
                {
                    let desc = (plist[pi].0.as_str().to_owned(), Some(plist[pi].1));
                    let mut dup = false;
                    let mut si: usize = 0;
                    while si < stated_mems.len()
                        invariant
                            0 <= si <= stated_mems@.len(),
                        decreases stated_mems@.len() - si,
                    {
                        if memory_desc_eq(&stated_mems[si], &desc) {
                            dup = true;
                        }
                        si = si + 1;
                    }
                    if !dup {
                        stated_mems.push(desc);
                    }
                    pi = pi + 1;
                }
                cpi = cpi + 1;
            }
            gi = gi + 1;
        }

        let in_use = self.memories_in_use();
        let mut needed: u64 = in_use.count() as u64;
        let mut mi: usize = 0;
        while mi < stated_mems.len()
            invariant
                self.inv(),
                0 <= mi <= stated_mems@.len(),
            decreases stated_mems@.len() - mi,
        {
            let mut known_in_use = false;
            let mut mk: usize = 0;
            while mk < self.topology.memories.len()
                invariant
                    self.inv(),
                    mi < stated_mems@.len(),
                    0 <= mk <= self.topology.memories@.len(),
                decreases self.topology.memories@.len() - mk,
            {
                if memory_desc_eq(&self.topology.memories[mk], &stated_mems[mi])
                    && in_use.meets(Memories::one(mk as u8))
                {
                    known_in_use = true;
                }
                mk = mk + 1;
            }
            if !known_in_use && needed < u64::MAX {
                needed = needed + 1;
            }
            mi = mi + 1;
        }
        if needed > Memories::CAPACITY as u64 {
            return Err("attaching host region exceeds the pool's memory-bit capacity".to_owned());
        }

        // Open or reopen the host region.
        let num = match known {
            Some(found_num) => {
                if self.topology.regions[found_num as usize].is_closed() {
                    self.drain_close_region_for(found_num);
                }
                self.region_reopen(found_num as usize);
                let cur = self.topology.regions[found_num as usize].units();
                let missing = sat_sub_u32(region.units, cur);
                let _ = self.grow_region_from_quota(found_num, missing);
                found_num
            }
            None => {
                // A number with no name holds no space, so the region must name its space.
                if region.space.as_str().len() == 0 {
                    let mut msg = "region ".to_owned();
                    msg.push_str(region.name.as_str());
                    msg.push_str(" names no memory space");
                    return Err(msg);
                }
                let space = match self.space_number(region.space.as_str()) {
                    Some(space) => space,
                    None => match self.enter_space(region.space.as_str()) {
                        Some(space) => {
                            self.grant_fresh_space(space, region, false, region.limit);
                            space
                        },
                        None => {
                            let mut msg = "a deployment's buffer pool numbers at most ".to_owned();
                            push_u64(&mut msg, SPACES as u64);
                            msg.push_str(" memory spaces at once");
                            return Err(msg);
                        },
                    },
                };
                self.open_region_with(
                    region.name.as_str(),
                    Medium::Host,
                    space,
                    (region.unit_bytes, region.part_bytes),
                    (region.reserved, region.units, region.limit),
                    None,
                )
            }
        };

        // Bind classes on this session to `num`.
        let mut updated_classes: Vec<Class> = Vec::new();
        if let Some(cidx2) = self.topology.classes_find(client) {
            let trajectory = self.topology.classes.val_at(cidx2).1;
            let existing = &self.topology.classes.val_at(cidx2).0;
            let mut ci: usize = 0;
            while ci < existing.len()
                invariant
                    self.inv(),
                    cidx2 < self.topology.classes.keys_spec().len(),
                    0 <= ci <= existing@.len(),
                    updated_classes@.len() == ci,
                decreases existing@.len() - ci,
            {
                let mut c = clone_class(&existing[ci]);
                let mut b_scan: usize = 0;
                while b_scan < attach.bindings.len()
                    invariant
                        0 <= b_scan <= attach.bindings@.len(),
                    decreases attach.bindings@.len() - b_scan,
                {
                    if (attach.bindings[b_scan].0 as usize) == ci {
                        c.host = Some((num, attach.bindings[b_scan].1));
                    }
                    b_scan = b_scan + 1;
                }
                updated_classes.push(c);
                ci = ci + 1;
            }
            self.classes_insert(client, updated_classes, trajectory);
        }

        // Register per-group host parts for the attached classes.
        let mut reserved = self.memories_in_use();
        let mut g2: usize = 0;
        while g2 < attach.parts.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() >= old(self).topology.regions@.len(),
                0 <= g2 <= attach.parts@.len(),
            decreases attach.parts@.len() - g2,
        {
            let (gid, ref class_parts) = attach.parts[g2];
            let mut cp2: usize = 0;
            while cp2 < class_parts.len()
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                    held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() >= old(self).topology.regions@.len(),
                    0 <= cp2 <= class_parts@.len(),
                decreases class_parts@.len() - cp2,
            {
                let (cls, ref plist) = class_parts[cp2];
                let mut set = Memories::NONE;
                let mut p2: usize = 0;
                while p2 < plist.len()
                    invariant
                        self.inv(),
                        held_eq(self._ghost_held@, old(self)._ghost_held@),
                        held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                        held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                        super::keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() >= old(self).topology.regions@.len(),
                        0 <= p2 <= plist@.len(),
                    decreases plist@.len() - p2,
                {
                    let bit = self.number_memory(
                        (plist[p2].0.as_str().to_owned(), Some(plist[p2].1)),
                        &mut reserved,
                    );
                    set = set.union(Memories::one(bit));
                    p2 = p2 + 1;
                }
                self.groups_set_class_part(client, gid, cls as usize, set);
                cp2 = cp2 + 1;
            }
            g2 = g2 + 1;
        }

        let units = if (num as usize) < self.topology.regions.len() {
            self.topology.regions[num as usize].units()
        } else {
            0
        };
        Ok((num, units))
    }

    /// Changes the reservations of region `r_idx` as `change` states ([`Region::reserve`],
    /// [`Region::end_reservation`], [`Region::end_reservations_of`]) without touching its units,
    /// runs or anything else of the pool: every block, quota and partner invariant stands as it
    /// was. Returns whether a reservation was granted or ended, and the units an ended one held.
    fn change_reservations(&mut self, r_idx: usize, change: ReservationChange) -> (res: Option<u32>)
        requires
            old(self).inv(),
            r_idx < old(self).topology.regions@.len(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            final(self).outbox == old(self).outbox,
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).topology.classes == old(self).topology.classes,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
    {
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        let res = match change {
            ReservationChange::Reserve { id, session, units } => {
                if self.topology.regions[r_idx].reserve(id, session, units) {
                    Some(units)
                } else {
                    None
                }
            }
            ReservationChange::End { id, session } => {
                self.topology.regions[r_idx].end_reservation(id, session)
            }
            ReservationChange::EndSession { session } => {
                self.topology.regions[r_idx].end_reservations_of(session);
                None
            }
        };
        proof {
            // A reservation changes no region's tier and no block: lent host blocks stay as they
            // were.
            super::swap::lemma_host_lent_meta(pre_host, *self);
            super::lemma_immutable_partners_wf_frame(
                old_regions,
                self.topology.regions@,
                self.workload.groups.vals_spec(),
                self.workload.groups.vals_spec(),
            );
            super::lemma_regions_covered_same_nonfree(
                old_regions,
                self.topology.regions@,
                self.store.blocks@,
                r_idx as int,
            );
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.topology.regions@[r_idx as int].free@ == old_regions[r_idx as int].free@);
                            assert(self.topology.regions@[r_idx as int].outside@ == old_regions[r_idx as int].outside@);
                        }
                    };
                }
            };
        }
        res
    }

    /// Reserves `units` free units of host region `region` for the stores of one operation of
    /// open session `client` ([`Region::reserve`]): what the pool answers is the exact free units
    /// no reservation holds, so a reservation is whole or refused. The region must be one a class
    /// of the session binds as its host tier at one unit a block, where a count of units holds
    /// any block whatever the free runs' fragmentation.
    ///
    /// Returns [`Reserved::Granted`] with the reservation's number, or [`Reserved::Short`] with
    /// the free units no reservation holds when they are fewer than `units`; an error when the
    /// session, the region or its binding does not allow a reservation.
    pub(crate) fn reserve_host(&mut self, client: ClientId, region: u8, units: u32) -> (res: Result<Reserved, String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if self.topology.sessions_find(client).is_none() {
            let mut msg = "session ".to_owned();
            push_u64(&mut msg, client as u64);
            msg.push_str(" is not open");
            return Err(msg);
        }
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len()
            || !medium_eq(self.topology.regions[r_idx].tier, Medium::Host)
            || self.topology.regions[r_idx].is_closed()
        {
            return Err("a reservation names no open host region".to_owned());
        }
        if units == 0 {
            return Err("a reservation holds at least one unit".to_owned());
        }
        let Some(cidx) = self.topology.classes_find(client) else {
            return Err("session states no classes".to_owned());
        };
        let classes = &self.topology.classes.val_at(cidx).0;
        let mut bound = false;
        let mut ci: usize = 0;
        while ci < classes.len()
            invariant
                0 <= ci <= classes@.len(),
            decreases classes@.len() - ci,
        {
            if let Some((host, per_block)) = classes[ci].host {
                if host == region && per_block == 1 {
                    bound = true;
                }
            }
            ci = ci + 1;
        }
        if !bound {
            return Err("no class of the session keeps one unit a block in the reserved region".to_owned());
        }
        if self.topology.issued == u64::MAX {
            return Err("the pool issued every reservation number".to_owned());
        }
        let id = self.topology.issued + 1;
        match self.change_reservations(r_idx, ReservationChange::Reserve { id, session: client, units }) {
            Some(_) => {
                self.topology.issued = id;
                Ok(Reserved::Granted(id))
            }
            None => Ok(Reserved::Short(self.topology.regions[r_idx].unreserved())),
        }
    }

    /// Grows host region `region` of open session `client` by `units` units of its address range
    /// past its active prefix: the Storage Server grows a region by the exact units a reservation
    /// lacks ([`Self::reserve_host`]) once it admitted their host memory. Returns the units the
    /// region grew by, fewer than `units` when its address range ends first; none for a region
    /// that is not an open host region the session's classes bind.
    pub(crate) fn grow_host(&mut self, client: ClientId, region: u8, units: u32) -> (res: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let r_idx = region as usize;
        if self.topology.sessions_find(client).is_none()
            || r_idx >= self.topology.regions.len()
            || !medium_eq(self.topology.regions[r_idx].tier, Medium::Host)
            || self.topology.regions[r_idx].is_closed()
            || !contains_u8(self.named(client).as_slice(), region)
        {
            return 0;
        }
        self.grow_region_from_quota(region, units)
    }

    /// Ends reservation `reservation` of session `client` ([`Region::end_reservation`]): the
    /// units it still holds return to the free units no reservation holds. Returns them, `None`
    /// when no region holds such a reservation (it ended already, with its session or region).
    pub(crate) fn end_reservation(&mut self, client: ClientId, reservation: u64) -> (res: Option<u32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut r_idx: usize = 0;
        while r_idx < self.topology.regions.len()
            invariant
                self.inv(),
                *self == *old(self),
                0 <= r_idx <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - r_idx,
        {
            if self.topology.regions[r_idx].holds_reservation(reservation, client) {
                return self.change_reservations(r_idx, ReservationChange::End { id: reservation, session: client });
            }
            r_idx = r_idx + 1;
        }
        None
    }

    /// Ends every reservation of session `client` in region `region`, or in every region when
    /// `region` is `None`, as the session lets go of the region or closes.
    pub(crate) fn end_reservations_of(&mut self, client: ClientId, region: Option<u8>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            final(self).outbox == old(self).outbox,
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).topology.classes == old(self).topology.classes,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
    {
        let mut r_idx: usize = 0;
        while r_idx < self.topology.regions.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                self.outbox == old(self).outbox,
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                self.topology.classes == old(self).topology.classes,
                self.paging.placing == old(self).paging.placing,
                self.workload.copies == old(self).workload.copies,
                0 <= r_idx <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - r_idx,
        {
            let named = match region {
                Some(only) => only as usize == r_idx,
                None => true,
            };
            if named && self.topology.regions[r_idx].reserved_units() > 0 {
                let _ = self.change_reservations(r_idx, ReservationChange::EndSession { session: client });
            }
            r_idx = r_idx + 1;
        }
    }

    /// Detaches host region `region` from open session `client`: clears every class binding on
    /// `client` pointing to `region` along with the corresponding per-group host parts, and if no
    /// open session still names `region`, immediately retires it ([`Self::retire_region`]).
    ///
    /// Returns `(retired, unnamed)`: `unnamed` is `true` when no open session names `region` any
    /// longer; `retired` is `true` when the region is closed with zero live blocks so its host
    /// parts can be released at once.
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn detach_host(&mut self, client: ClientId, region: u8) -> (res: (bool, bool))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.detach_host_budgeted(client, region, usize::MAX)
    }

    /// Bounded variant of [`Self::detach_host`]: if `region` becomes unnamed, retires it with
    /// inline eviction budget `budget` ([`Self::retire_region_budgeted`]).
    #[verifier::spinoff_prover]
    pub(crate) fn detach_host_budgeted(
        &mut self,
        client: ClientId,
        region: u8,
        budget: usize,
    ) -> (res: (bool, bool))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if (region as usize) >= self.topology.regions.len()
            || !medium_eq(self.topology.regions[region as usize].tier, Medium::Host)
        {
            return (false, false);
        }
        // A session that lets go of the region ends its reservations of it.
        self.end_reservations_of(client, Some(region));

        let mut cleared: Vec<usize> = Vec::new();
        if let Some(cidx) = self.topology.classes_find(client) {
            let trajectory = self.topology.classes.val_at(cidx).1;
            let existing = &self.topology.classes.val_at(cidx).0;
            let mut updated: Vec<Class> = Vec::with_capacity(existing.len());
            let mut ci: usize = 0;
            while ci < existing.len()
                invariant
                    self.inv(),
                    cidx < self.topology.classes.keys_spec().len(),
                    0 <= ci <= existing@.len(),
                decreases existing@.len() - ci,
            {
                let mut c = clone_class(&existing[ci]);
                if let Some((reg, _)) = c.host {
                    if reg == region {
                        c.host = None;
                        cleared.push(ci);
                    }
                }
                updated.push(c);
                ci = ci + 1;
            }
            if cleared.len() > 0 {
                self.classes_insert(client, updated, trajectory);
            }
        }

        if cleared.len() > 0 {
            let mut gids: Vec<GroupId> = Vec::new();
            let mut gi: usize = 0;
            while gi < self.workload.groups.len()
                invariant
                    self.inv(),
                    0 <= gi <= self.workload.groups.keys_spec().len(),
                decreases self.workload.groups.keys_spec().len() - gi,
            {
                if self.workload.groups.key_at(gi).0 == client {
                    gids.push(self.workload.groups.key_at(gi).1);
                }
                gi = gi + 1;
            }
            let mut g_idx: usize = 0;
            while g_idx < gids.len()
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                    held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    0 <= g_idx <= gids@.len(),
                decreases gids@.len() - g_idx,
            {
                let mut k: usize = 0;
                while k < cleared.len()
                    invariant
                        self.inv(),
                        held_eq(self._ghost_held@, old(self)._ghost_held@),
                        held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                        held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                        super::keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        0 <= g_idx < gids@.len(),
                        0 <= k <= cleared@.len(),
                    decreases cleared@.len() - k,
                {
                    self.groups_set_class_part(client, gids[g_idx], cleared[k], Memories::NONE);
                    k = k + 1;
                }
                g_idx = g_idx + 1;
            }
        }

        // The session's host copies of swapped-out shared blocks (`Request::SwapOut`) that no
        // owner pins any more are held by its import index alone: they leave with the region.
        self.evict_client_imported_in_region(client, region);

        let named = self.named_by_sessions();
        if contains_u8(named.as_slice(), region) {
            return (false, false);
        }
        let retired = self.retire_region_budgeted(region, budget);
        (retired, true)
    }

    /// Whether region `region` is retired: closed, no live block holds a unit of it, and no
    /// bounded close eviction remains queued for it, so nothing reads or writes its memory and
    /// the pool may give its number to another region.
    pub fn retired(&self, region: u8) -> bool
        requires
            self.inv(),
    {
        (region as usize) < self.topology.regions.len()
            && self.topology.regions[region as usize].is_closed()
            && self.topology.regions[region as usize].units() == 0
            && !self.has_pending_close_region(region)
    }

    /// Admits session `client` with layout `open`.
    pub(crate) fn admit(&mut self, client: ClientId, open: &Open) -> (res: Result<Vec<(u8, u32)>, String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() >= old(self).num_regions_spec(),
            match res {
                Ok(opened) => {
                    &&& opened@.len() == open.regions@.len()
                    &&& forall|i: int|
                        0 <= i < opened@.len() ==> {
                            let num = (#[trigger] opened@[i]).0;
                            ((num as int) < final(self).topology.regions@.len()
                                && final(self).topology.regions@[num as int].tier == Medium::Device)
                                ==> final(self).topology.mapped.dom_spec().contains((client, num))
                        }
                    &&& forall|i: int|
                        0 <= i < opened@.len() ==> {
                            let num = (#[trigger] opened@[i]).0;
                            ((num as int) < final(self).topology.regions@.len()
                                && final(self).topology.regions@[num as int].tier == Medium::Device
                                && forall|k: int|
                                    i < k < opened@.len() ==> (#[trigger] opened@[k]).0 != num)
                                ==> final(self).topology.mapped.map_view()[(client, num)]
                                    == if final(self).table_mapped_units_spec(num) > 0 {
                                        final(self).table_mapped_units_spec(num)
                                    } else {
                                        let ru = final(self).topology.regions@[num as int].units_spec();
                                        let su = open.regions@[i].units;
                                        if su < ru { su } else { ru }
                                    }
                        }
                }
                Err(_) => true,
            },
    {
        if self.topology.sessions_find(client).is_some() {
            let mut msg = "session ".to_owned();
            push_u64(&mut msg, client as u64);
            msg.push_str(" is open");
            return Err(msg);
        }
        // Drain any pending bounded close eviction for closed regions explicitly named again by
        // `open` before validating `fits(open)`, so a reopened region's draining ledger and stale
        // blocks retire before admission checks slot capacity and dual-arena ledger privacy.
        let mut dr: usize = 0;
        while dr < open.regions.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() >= old(self).topology.regions@.len(),
                0 <= dr <= open.regions@.len(),
            decreases open.regions@.len() - dr,
        {
            if let Some(num) = self.region_number(open.regions[dr].name.as_str()) {
                if self.topology.regions[num as usize].is_closed() {
                    self.drain_close_region_for(num);
                }
            }
            dr = dr + 1;
        }
        if let Err(msg) = self.fits(open) {
            return Err(msg);
        }

        // Give the numbers of the spaces nothing names any more to the spaces this layout states
        // for the first time, before any region of the layout is reopened or opened. `fits` counted
        // the numbers this takes, so numbering refuses nothing it admitted.
        self.retire_spaces(open);
        let spaces = match self.number_spaces(open) {
            Ok(spaces) => spaces,
            Err(msg) => return Err(msg),
        };

        // Reopen any closed region named again by this layout before allocating fresh numbers.
        let mut ri: usize = 0;
        while ri < open.regions.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() >= old(self).topology.regions@.len(),
                0 <= ri <= open.regions@.len(),
            decreases open.regions@.len() - ri,
        {
            if let Some(num) = self.region_number(open.regions[ri].name.as_str()) {
                self.region_reopen(num as usize);
            }
            ri = ri + 1;
        }

        let mut reserved = self.memories_in_use();
        let named = self.named_by_sessions();
        let mut numbers: Vec<u8> = Vec::with_capacity(open.regions.len());
        let mut rj: usize = 0;
        while rj < open.regions.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() >= old(self).topology.regions@.len(),
                0 <= rj <= open.regions@.len(),
                numbers@.len() == rj,
                spaces@.len() == open.regions@.len(),
            decreases open.regions@.len() - rj,
        {
            let stated = &open.regions[rj];
            let known = self.region_number(stated.name.as_str());
            let grant_full = Self::is_open_dual_mutable(open, rj);
            let eff_limit = if grant_full && known.is_none() {
                match self.open_dual_mutable_limit(open, rj) {
                    Some(lim) if lim >= stated.reserved => lim,
                    _ => stated.limit,
                }
            } else {
                stated.limit
            };
            let (space, fresh) = spaces[rj];
            if fresh {
                self.grant_fresh_space(space, stated, grant_full, eff_limit);
            }
            let limit = if grant_full && known.is_none() {
                eff_limit
            } else {
                self.stated_limit(stated)
            };
            let numbering = (space, stated.unit_bytes, (stated.reserved, limit));
            let ghost r_len = self.topology.regions@.len();
            let mut si: usize = 0;
            while si < stated.segments.len()
                invariant
                    self.topology.sessions == old(self).topology.sessions,
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                    held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() >= r_len,
                    r_len >= old(self).topology.regions@.len(),
                    0 <= si <= stated.segments@.len(),
                decreases stated.segments@.len() - si,
            {
                let seg = stated.segments[si];
                if !self.tabled(space, &seg) {
                    let mut one: Vec<(Segment, u32)> = Vec::new();
                    one.push((seg.0, seg.2));
                    self.enter_segments(numbering, seg.1, one.as_slice());
                }
                si = si + 1;
            }

            if let Some(found_num) = known {
                if !contains_u8(named.as_slice(), found_num) {
                    let cur = self.topology.regions[found_num as usize].units();
                    let missing = sat_sub_u32(stated.units, cur);
                    let _ = self.grow_region_from_quota(found_num, missing);
                }
                numbers.push(found_num);
                rj = rj + 1;
                continue;
            }
            let memory = if stated.memory.as_str().len() > 0 {
                Some(self.number_memory((stated.memory.as_str().to_owned(), None), &mut reserved))
            } else {
                None
            };
            let number = self.open_region_with(
                stated.name.as_str(),
                stated.tier,
                space,
                (stated.unit_bytes, stated.part_bytes),
                (stated.reserved, stated.units, eff_limit),
                memory,
            );
            numbers.push(number);
            rj = rj + 1;
        }

        let mut classes: Vec<Class> = Vec::with_capacity(open.classes.len());
        let mut ci: usize = 0;
        while ci < open.classes.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                0 <= ci <= open.classes@.len(),
            decreases open.classes@.len() - ci,
        {
            let mut c = clone_class(&open.classes[ci]);
            c.host = match c.host {
                Some((reg_idx, u)) if (reg_idx as usize) < numbers.len() => {
                    Some((numbers[reg_idx as usize], u))
                }
                other => other,
            };
            classes.push(c);
            ci = ci + 1;
        }

        let mut groups: Vec<(GroupId, Group)> = Vec::with_capacity(open.groups.len());
        let mut gi: usize = 0;
        while gi < open.groups.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() >= old(self).topology.regions@.len(),
                0 <= gi <= open.groups@.len(),
                forall|k: int| 0 <= k < groups@.len() ==> (#[trigger] groups@[k]).1.deferred@.len() == 0
                    && groups@[k].1.memory < 64,
            decreases open.groups@.len() - gi,
        {
            let group = &open.groups[gi];
            let memory =
                self.number_memory((group.memory.as_str().to_owned(), None), &mut reserved);
            let mut parts: Vec<Memories> = Vec::with_capacity(group.parts.len());
            let mut pi: usize = 0;
            while pi < group.parts.len()
                invariant
                    self.topology.sessions == old(self).topology.sessions,
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                    held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() >= old(self).topology.regions@.len(),
                    0 <= pi <= group.parts@.len(),
                decreases group.parts@.len() - pi,
            {
                let mut set = Memories::NONE;
                let plist = &group.parts[pi];
                let mut pj: usize = 0;
                while pj < plist.len()
                    invariant
                        self.topology.sessions == old(self).topology.sessions,
                        self.inv(),
                        held_eq(self._ghost_held@, old(self)._ghost_held@),
                        held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                        held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                        super::keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() >= old(self).topology.regions@.len(),
                        0 <= pj <= plist@.len(),
                    decreases plist@.len() - pj,
                {
                    let bit = self.number_memory(
                        (plist[pj].0.as_str().to_owned(), Some(plist[pj].1)),
                        &mut reserved,
                    );
                    set = set.union(Memories::one(bit));
                    pj = pj + 1;
                }
                parts.push(set);
                pi = pi + 1;
            }
            let slots_num = if (group.slots as usize) < numbers.len() {
                numbers[group.slots as usize]
            } else {
                0
            };
            let reg_lists = Self::remap_region_lists(&group.regions, numbers.as_slice());
            let rec_lists = Self::remap_region_lists(&group.receives, numbers.as_slice());
            let found = Group::new(memory, slots_num, reg_lists)
                .with_receives(rec_lists)
                .with_parts(parts);
            groups.push((group.id, found));
            gi = gi + 1;
        }
        self.open(client, open.epoch, open.trial, (classes, open.trajectory), groups);
        let peer_newest = match open.newest {
            Some(n) => n,
            None => open.oldest,
        };
        if open.oldest <= peer_newest && peer_newest >= crate::storage::REPOINT {
            self.topology.enable_repoint(client);
        }
        if open.oldest <= peer_newest && peer_newest >= crate::storage::UNDONE {
            self.topology.enable_undone(client);
        }
        self.open_ledgers(client, open, numbers.as_slice());

        let ghost pre_mapped_regions = self.topology.regions@;
        let ghost pre_mapped_segments = self.topology.segments@;
        let mut mi: usize = 0;
        while mi < numbers.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == pre_mapped_regions,
                self.topology.segments@ == pre_mapped_segments,
                self.topology.regions@.len() >= old(self).topology.regions@.len(),
                numbers@.len() == open.regions@.len(),
                0 <= mi <= numbers@.len(),
                forall|i: int|
                    0 <= i < mi ==> {
                        let num = #[trigger] numbers@[i];
                        ((num as int) < self.topology.regions@.len()
                            && self.topology.regions@[num as int].tier == Medium::Device)
                            ==> self.topology.mapped.dom_spec().contains((client, num))
                    },
                forall|i: int|
                    0 <= i < mi ==> {
                        let num = #[trigger] numbers@[i];
                        ((num as int) < self.topology.regions@.len()
                            && self.topology.regions@[num as int].tier == Medium::Device
                            && forall|k: int|
                                i < k < mi ==> (#[trigger] numbers@[k]) != num)
                            ==> self.topology.mapped.map_view()[(client, num)]
                                == if self.table_mapped_units_spec(num) > 0 {
                                    self.table_mapped_units_spec(num)
                                } else {
                                    let ru = self.topology.regions@[num as int].units_spec();
                                    let su = open.regions@[i].units;
                                    if su < ru { su } else { ru }
                                }
                    },
            decreases numbers@.len() - mi,
        {
            let num = numbers[mi];
            if (num as usize) < self.topology.regions.len()
                && medium_eq(self.topology.regions[num as usize].tier, Medium::Device)
            {
                let table_mapped = self.table_mapped_units(num);
                // A region that opens unsegmented (`segments` empty, `table_mapped == 0`) with
                // backed units still gives this session a mapped extent of those units; if a
                // later epoch grants tail segments above them, `mapped` must retain the initial
                // extent rather than collapsing to 0.
                let mapped = if table_mapped > 0 {
                    table_mapped
                } else {
                    let region_units = self.topology.regions[num as usize].units();
                    let stated_units = open.regions[mi].units;
                    if stated_units < region_units {
                        stated_units
                    } else {
                        region_units
                    }
                };
                let _ = self.topology.mapped.insert((client, num), mapped);
            }
            mi = mi + 1;
        }

        let mut out: Vec<(u8, u32)> = Vec::with_capacity(numbers.len());
        let mut oi: usize = 0;
        while oi < numbers.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                0 <= oi <= numbers@.len(),
                out@.len() == oi,
                forall|i: int| 0 <= i < oi ==> (#[trigger] out@[i]).0 == numbers@[i],
            decreases numbers@.len() - oi,
        {
            let num = numbers[oi];
            let u = if (num as usize) < self.topology.regions.len() {
                self.topology.regions[num as usize].units()
            } else {
                0
            };
            out.push((num, u));
            oi = oi + 1;
        }
        proof {
            assert forall|i: int|
                0 <= i < out@.len() implies {
                    let num = (#[trigger] out@[i]).0;
                    ((num as int) < self.topology.regions@.len()
                        && self.topology.regions@[num as int].tier == Medium::Device)
                        ==> self.topology.mapped.dom_spec().contains((client, num))
                } by {
                assert(out@[i].0 == numbers@[i]);
            };
            assert forall|i: int|
                0 <= i < out@.len() implies {
                    let num = (#[trigger] out@[i]).0;
                    ((num as int) < self.topology.regions@.len()
                        && self.topology.regions@[num as int].tier == Medium::Device
                        && forall|k: int|
                            i < k < out@.len() ==> (#[trigger] out@[k]).0 != num)
                        ==> self.topology.mapped.map_view()[(client, num)]
                            == if self.table_mapped_units_spec(num) > 0 {
                                self.table_mapped_units_spec(num)
                            } else {
                                let ru = self.topology.regions@[num as int].units_spec();
                                let su = open.regions@[i].units;
                                if su < ru { su } else { ru }
                            }
                } by {
                let num = out@[i].0;
                assert(num == numbers@[i]);
                if (num as int) < self.topology.regions@.len()
                    && self.topology.regions@[num as int].tier == Medium::Device
                    && forall|k: int| i < k < out@.len() ==> (#[trigger] out@[k]).0 != num
                {
                    assert forall|k: int| i < k < numbers@.len() implies (#[trigger] numbers@[k]) != num by {
                        assert(out@[k].0 == numbers@[k]);
                    };
                }
            };
        }
        Ok(out)
    }

    fn remap_region_lists(lists: &Vec<Vec<u8>>, numbers: &[u8]) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(lists.len());
        let mut i: usize = 0;
        while i < lists.len()
            invariant
                0 <= i <= lists@.len(),
            decreases lists@.len() - i,
        {
            let inner = &lists[i];
            let mut row: Vec<u8> = Vec::with_capacity(inner.len());
            let mut j: usize = 0;
            while j < inner.len()
                invariant
                    0 <= j <= inner@.len(),
                decreases inner@.len() - j,
            {
                let idx = inner[j] as usize;
                let num = if idx < numbers.len() { numbers[idx] } else { 0 };
                row.push(num);
                j = j + 1;
            }
            out.push(row);
            i = i + 1;
        }
        out
    }

    /// Whether `open.regions[region_idx]` is the epoch-private mutable arena (`kv_rw`, index 0) of
    /// a dual-arena context class `[kv_rw, kv_ro]`. Its physical segments are private to each
    /// engine epoch (never entered into `self.topology.segments`), while its space quota covers its full
    /// numbering so `Resize` tracks each epoch's mapped `MutableArena` without cross-epoch
    /// segment-table collisions.
    fn is_open_dual_mutable(open: &Open, region_idx: usize) -> bool {
        if region_idx >= open.regions.len()
            || !medium_eq(open.regions[region_idx].tier, Medium::Device)
        {
            return false;
        }
        let mut g: usize = 0;
        while g < open.groups.len()
            invariant
                0 <= g <= open.groups@.len(),
            decreases open.groups@.len() - g,
        {
            let group = &open.groups[g];
            let mut c: usize = 0;
            while c < open.classes.len() && c < group.regions.len()
                invariant
                    0 <= c,
                decreases open.classes@.len() - c,
            {
                if open.classes[c].context.is_some()
                    && group.regions[c].len() == 2
                    && (group.regions[c][0] as usize) == region_idx
                    && (group.regions[c][1] as usize) != region_idx
                {
                    return true;
                }
                c = c + 1;
            }
            g = g + 1;
        }
        false
    }

    /// When `open.regions[region_idx]` is a fresh epoch-private dual mutable arena (`kv_rw`),
    /// returns the authoritative `span().1` limit of its already-existing paired immutable arena
    /// (`kv_ro`) if that immutable region already exists in `self.topology.regions`. This keeps `kv_rw`'s
    /// numbering span aligned with the shared `kv_ro` even when a new epoch's initial device
    /// memory measurement differs slightly from the serving epoch's.
    fn open_dual_mutable_limit(&self, open: &Open, region_idx: usize) -> Option<u32>
        requires
            self.inv(),
    {
        if region_idx >= open.regions.len() {
            return None;
        }
        let mut g: usize = 0;
        while g < open.groups.len()
            invariant
                self.inv(),
                0 <= g <= open.groups@.len(),
            decreases open.groups@.len() - g,
        {
            let group = &open.groups[g];
            let mut c: usize = 0;
            while c < open.classes.len() && c < group.regions.len()
                invariant
                    self.inv(),
                    0 <= c,
                decreases open.classes@.len() - c,
            {
                if open.classes[c].context.is_some()
                    && group.regions[c].len() == 2
                    && (group.regions[c][0] as usize) == region_idx
                    && (group.regions[c][1] as usize) != region_idx
                {
                    let ro_idx = group.regions[c][1] as usize;
                    if ro_idx < open.regions.len() {
                        if let Some(ro_num) =
                            self.region_number(open.regions[ro_idx].name.as_str())
                        {
                            if (ro_num as usize) < self.topology.regions.len() {
                                return Some(self.topology.regions[ro_num as usize].span().1);
                            }
                        }
                    }
                }
                c = c + 1;
            }
            g = g + 1;
        }
        None
    }

    /// Whether a region of the pool (open or closed) or a dual-arena borrow names space number
    /// `space`: a region's units and the bytes it maps lie in its space, and a borrow returns its
    /// bytes to its lender space ([`Self::close_region_and_return_quota`]).
    fn space_referenced(&self, space: usize) -> (res: bool)
        requires
            self.inv(),
        ensures
            !res ==> (forall|r: int| 0 <= r < self.topology.regions@.len()
                ==> (#[trigger] self.topology.regions@[r]).space as int != space as int),
            !res ==> (forall|k: int| 0 <= k < self.topology.dual_borrowed@.len()
                ==> (#[trigger] self.topology.dual_borrowed@[k]).1 as int != space as int),
    {
        let mut r: usize = 0;
        while r < self.topology.regions.len()
            invariant
                self.inv(),
                0 <= r <= self.topology.regions@.len(),
                forall|q: int| 0 <= q < r
                    ==> (#[trigger] self.topology.regions@[q]).space as int != space as int,
            decreases self.topology.regions@.len() - r,
        {
            if self.topology.regions[r].space as usize == space {
                return true;
            }
            r = r + 1;
        }
        let mut k: usize = 0;
        while k < self.topology.dual_borrowed.len()
            invariant
                self.inv(),
                0 <= k <= self.topology.dual_borrowed@.len(),
                forall|q: int| 0 <= q < self.topology.regions@.len()
                    ==> (#[trigger] self.topology.regions@[q]).space as int != space as int,
                forall|q: int| 0 <= q < k
                    ==> (#[trigger] self.topology.dual_borrowed@[q]).1 as int != space as int,
            decreases self.topology.dual_borrowed@.len() - k,
        {
            if self.topology.dual_borrowed[k].1 as usize == space {
                return true;
            }
            k = k + 1;
        }
        false
    }

    /// Whether number `space` holds no space and may be given to a new one: it has no name, no
    /// free quota and no segment, and no region or borrow names it.
    fn space_free(&self, space: usize) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> space < self.topology.spaces@.len(),
    {
        proof {
            reveal(super::topology::spaces_numbered);
        }
        space < self.topology.spaces.len()
            && self.topology.spaces[space].as_str().len() == 0
            && self.topology.quota[space].len() == 0
            && self.topology.segments[space].len() == 0
            && !self.space_referenced(space)
    }

    /// The number of the space named `name`. A number with no name holds no space, so an empty
    /// name names none.
    fn space_number(&self, name: &str) -> (res: Option<u8>)
        requires
            self.inv(),
        ensures
            match res {
                Some(s) => (s as int) < self.topology.spaces@.len(),
                None => true,
            },
    {
        if name.len() == 0 {
            return None;
        }
        proof {
            reveal(super::topology::spaces_numbered);
        }
        let mut i: usize = 0;
        while i < self.topology.spaces.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.spaces@.len(),
            decreases self.topology.spaces@.len() - i,
        {
            if str_eq(self.topology.spaces[i].as_str(), name) {
                // `inv()` bounds the tables by `SPACES` = 256, so the number fits its byte.
                return Some(i as u8);
            }
            i = i + 1;
        }
        None
    }

    /// Whether `open` states a region of the space named `name`.
    fn states_space(open: &Open, name: &str) -> bool {
        let mut k: usize = 0;
        while k < open.regions.len()
            invariant
                0 <= k <= open.regions@.len(),
            decreases open.regions@.len() - k,
        {
            if str_eq(open.regions[k].space.as_str(), name) {
                return true;
            }
            k = k + 1;
        }
        false
    }

    /// Whether the space numbered `space` can be retired before `open` is admitted: it has a
    /// name `open` does not state, an empty segment table, and no region or borrow names it.
    /// Such a space holds no unit of any region, no byte a region maps and no byte a borrow
    /// returns, and no segment states memory in it.
    fn space_retirable(&self, space: usize, open: &Open) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> space < self.topology.spaces@.len()
                && self.topology.segments@[space as int]@.len() == 0,
            res ==> (forall|r: int| 0 <= r < self.topology.regions@.len()
                ==> (#[trigger] self.topology.regions@[r]).space as int != space as int),
            res ==> (forall|k: int| 0 <= k < self.topology.dual_borrowed@.len()
                ==> (#[trigger] self.topology.dual_borrowed@[k]).1 as int != space as int),
    {
        proof {
            reveal(super::topology::spaces_numbered);
        }
        space < self.topology.spaces.len()
            && self.topology.spaces[space].as_str().len() > 0
            && self.topology.segments[space].len() == 0
            && !Self::states_space(open, self.topology.spaces[space].as_str())
            && !self.space_referenced(space)
    }

    /// Retires every space no region, borrow or segment holds and `open` does not state: its
    /// name and its free quota leave the pool and its number is free for a new space
    /// ([`Self::space_free`]). A region's space is retired only once the region's number is
    /// given to another region, so a closed region that a later layout reopens finds its space.
    ///
    /// Nothing a region, a mapping or a borrow holds is dropped: a retired space had no region
    /// and no borrow naming it and an empty segment table, and the region and borrow tables are
    /// unchanged.
    pub(crate) fn retire_spaces(&mut self, open: &Open)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).topology.sessions == old(self).topology.sessions,
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.dual_borrowed@ == old(self).topology.dual_borrowed@,
            final(self).topology.segments@ == old(self).topology.segments@,
            final(self).topology.spaces@.len() == old(self).topology.spaces@.len(),
            forall|s: int| 0 <= s < old(self).topology.spaces@.len()
                && #[trigger] final(self).topology.spaces@[s] != old(self).topology.spaces@[s]
                ==> {
                    &&& old(self).topology.segments@[s]@.len() == 0
                    &&& final(self).topology.quota@[s]@.len() == 0
                    &&& (forall|r: int| 0 <= r < old(self).topology.regions@.len()
                        ==> (#[trigger] old(self).topology.regions@[r]).space as int != s)
                    &&& (forall|k: int| 0 <= k < old(self).topology.dual_borrowed@.len()
                        ==> (#[trigger] old(self).topology.dual_borrowed@[k]).1 as int != s)
                },
    {
        let mut s: usize = 0;
        while s < self.topology.spaces.len()
            invariant
                self.inv(),
                self.topology.sessions == old(self).topology.sessions,
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.topology.dual_borrowed@ == old(self).topology.dual_borrowed@,
                self.topology.segments@ == old(self).topology.segments@,
                self.topology.spaces@.len() == old(self).topology.spaces@.len(),
                0 <= s <= self.topology.spaces@.len(),
                forall|t: int| 0 <= t < old(self).topology.spaces@.len()
                    && #[trigger] self.topology.spaces@[t] != old(self).topology.spaces@[t]
                    ==> {
                        &&& t < s
                        &&& old(self).topology.segments@[t]@.len() == 0
                        &&& self.topology.quota@[t]@.len() == 0
                        &&& (forall|r: int| 0 <= r < old(self).topology.regions@.len()
                            ==> (#[trigger] old(self).topology.regions@[r]).space as int != t)
                        &&& (forall|k: int| 0 <= k < old(self).topology.dual_borrowed@.len()
                            ==> (#[trigger] old(self).topology.dual_borrowed@[k]).1 as int != t)
                    },
                forall|t: int| s <= t < self.topology.spaces@.len()
                    ==> #[trigger] self.topology.quota@[t] == old(self).topology.quota@[t],
            decreases self.topology.spaces@.len() - s,
        {
            if self.space_retirable(s, open) {
                proof {
                    reveal(super::topology::spaces_numbered);
                }
                self.topology.spaces.set(s, String::new());
                let mut emptied: Vec<(u64, u64)> = Vec::new();
                self.topology.quota.set_and_swap(s, &mut emptied);
                proof {
                    assert(self.topology.quota@[s as int]@.len() == 0);
                }
            }
            s = s + 1;
        }
    }

    /// The number of spaces `open` states for the first time: the distinct space names of its
    /// regions the pool holds no region of and no space of.
    fn new_spaces(&self, open: &Open) -> (res: usize)
        requires
            self.inv(),
        ensures
            res <= open.regions@.len(),
    {
        let mut count: usize = 0;
        let mut k: usize = 0;
        while k < open.regions.len()
            invariant
                self.inv(),
                0 <= k <= open.regions@.len(),
                count <= k,
            decreases open.regions@.len() - k,
        {
            let stated = &open.regions[k];
            let mut earlier = false;
            let mut j: usize = 0;
            while j < k
                invariant
                    self.inv(),
                    0 <= j <= k,
                    k < open.regions@.len(),
                decreases k - j,
            {
                if self.region_number(open.regions[j].name.as_str()).is_none()
                    && str_eq(open.regions[j].space.as_str(), stated.space.as_str())
                {
                    earlier = true;
                }
                j = j + 1;
            }
            if !earlier
                && self.region_number(stated.name.as_str()).is_none()
                && self.space_number(stated.space.as_str()).is_none()
            {
                count = count + 1;
            }
            k = k + 1;
        }
        count
    }

    /// The numbers a new space can take once `open`'s retirements are made: the numbers that
    /// hold no space, the retirable spaces ([`Self::space_retirable`]) and the numbers past the
    /// tables' end.
    fn space_numbers_left(&self, open: &Open) -> (res: usize)
        requires
            self.inv(),
    {
        proof {
            reveal(super::topology::spaces_numbered);
        }
        let mut left: usize = SPACES - self.topology.spaces.len();
        let mut s: usize = 0;
        while s < self.topology.spaces.len()
            invariant
                self.inv(),
                0 <= s <= self.topology.spaces@.len(),
                left <= SPACES - self.topology.spaces@.len() + s,
            decreases self.topology.spaces@.len() - s,
        {
            if self.space_free(s) || self.space_retirable(s, open) {
                left = left + 1;
            }
            s = s + 1;
        }
        left
    }

    /// Numbers the memory space of each region of `open`, index for index: a region the pool
    /// holds keeps its space; any other region takes the space of its stated name, which a
    /// space new to the pool enters at a free number (the lowest number holding no space, else
    /// the number past the tables' end). Each pair is `(space, fresh)`, `fresh` for the first
    /// region of a space that entered here, whose initial quota the admission grants
    /// ([`Self::grant_fresh_space`]).
    ///
    /// # Errors
    ///
    /// No number is left for a new space; [`Self::fits`] refuses such a layout before this runs.
    fn number_spaces(&mut self, open: &Open) -> (res: Result<Vec<(u8, bool)>, String>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).topology.sessions == old(self).topology.sessions,
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            match res {
                Ok(spaces) => spaces@.len() == open.regions@.len(),
                Err(_) => true,
            },
    {
        let mut spaces: Vec<(u8, bool)> = Vec::with_capacity(open.regions.len());
        let mut k: usize = 0;
        while k < open.regions.len()
            invariant
                self.inv(),
                self.topology.sessions == old(self).topology.sessions,
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                0 <= k <= open.regions@.len(),
                spaces@.len() == k,
            decreases open.regions@.len() - k,
        {
            let stated = &open.regions[k];
            let numbered = match self.region_number(stated.name.as_str()) {
                Some(num) => (self.topology.regions[num as usize].space, false),
                None => match self.space_number(stated.space.as_str()) {
                    Some(space) => (space, false),
                    None => match self.enter_space(stated.space.as_str()) {
                        Some(space) => (space, true),
                        None => {
                            let mut msg = "a deployment's buffer pool numbers at most ".to_owned();
                            push_u64(&mut msg, SPACES as u64);
                            msg.push_str(" memory spaces at once");
                            return Err(msg);
                        },
                    },
                },
            };
            spaces.push(numbered);
            k = k + 1;
        }
        Ok(spaces)
    }

    /// Enters a space named `name` at the lowest number holding no space, else at the number past
    /// the tables' end; `None` when every number holds a space.
    fn enter_space(&mut self, name: &str) -> (res: Option<u8>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).topology.sessions == old(self).topology.sessions,
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            match res {
                Some(s) => (s as int) < final(self).topology.spaces@.len(),
                None => true,
            },
    {
        proof {
            reveal(super::topology::spaces_numbered);
        }
        let mut s: usize = 0;
        while s < self.topology.spaces.len()
            invariant
                self.inv(),
                0 <= s <= self.topology.spaces@.len(),
                self.topology.regions@ == old(self).topology.regions@,
                self.topology.sessions == old(self).topology.sessions,
                *self == *old(self),
            decreases self.topology.spaces@.len() - s,
        {
            if self.space_free(s) {
                self.topology.spaces.set(s, name.to_owned());
                return Some(s as u8);
            }
            s = s + 1;
        }
        if self.topology.spaces.len() >= SPACES {
            return None;
        }
        let space = self.topology.spaces.len() as u8;
        self.ensure_space(space);
        self.topology.spaces.set(space as usize, name.to_owned());
        Some(space)
    }

    /// Grants a space that entered the pool for `stated` ([`Self::number_spaces`]) its initial
    /// free quota: none for a region that states segments, whose grants add their memory; else
    /// `[reserved, end)` of its units, `end` being the whole numbering of a host region or of an
    /// epoch-private dual mutable arena (`grant_full`, up to `eff_limit`), and `reserved +
    /// units` of any other device region.
    fn grant_fresh_space(
        &mut self,
        space: u8,
        stated: &crate::storage::Region,
        grant_full: bool,
        eff_limit: u32,
    )
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        if stated.segments.len() > 0 {
            return;
        }
        let end = if medium_eq(stated.tier, Medium::Host) || grant_full {
            eff_limit
        } else {
            sat_add_u32(stated.reserved, stated.units)
        };
        if end > stated.reserved {
            if let (Some(first), Some(bytes)) = (
                super::util::checked_mul_u64(stated.reserved as u64, stated.unit_bytes),
                super::util::checked_mul_u64((end - stated.reserved) as u64, stated.unit_bytes),
            ) {
                if bytes > 0 {
                    self.grant(space, first, bytes);
                }
            }
        }
    }

    /// Numbers a memory name into `self.topology.memories`, reusing an unused bit when possible.
    pub(crate) fn number_memory(
        &mut self,
        memory: (String, Option<u32>),
        reserved: &mut Memories,
    ) -> (bit: u8)
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            bit < 64,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.topology.memories.len()
            invariant_except_break
                found.is_none(),
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                0 <= i <= self.topology.memories@.len(),
            ensures
                match found {
                    Some(n) => n < self.topology.memories@.len(),
                    None => true,
                },
            decreases self.topology.memories@.len() - i,
        {
            if memory_desc_eq(&self.topology.memories[i], &memory) {
                found = Some(i);
                break;
            }
            i = i + 1;
        }
        let number: usize = match found {
            Some(n) => n,
            None => {
                let mut free_idx: Option<usize> = None;
                let mut j: usize = 0;
                while j < self.topology.memories.len()
                    invariant_except_break
                        free_idx.is_none(),
                    invariant
                        self.inv(),
                        self._ghost_held@ == old(self)._ghost_held@,
                        self._ghost_priv@ == old(self)._ghost_priv@,
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        super::keeps_outputs(*old(self), *self),
                        0 <= j <= self.topology.memories@.len(),
                    ensures
                        match free_idx {
                            Some(n) => n < self.topology.memories@.len(),
                            None => true,
                        },
                    decreases self.topology.memories@.len() - j,
                {
                    if !reserved.meets(Memories::one(j as u8)) {
                        free_idx = Some(j);
                        break;
                    }
                    j = j + 1;
                }
                match free_idx {
                    Some(n) => {
                        self.topology.memories.set(n, memory);
                        n
                    }
                    None => {
                        if self.topology.memories.len() < Memories::CAPACITY {
                            self.topology.memories.push(memory);
                            self.topology.memories.len() - 1
                        } else {
                            Memories::CAPACITY - 1
                        }
                    }
                }
            }
        };
        let bit = number as u8;
        *reserved = reserved.union(Memories::one(bit));
        bit
    }

    /// The memories currently in use across groups, regions, live blocks, and copies.
    pub(crate) fn memories_in_use(&self) -> Memories
        requires
            self.inv(),
    {
        let mut acc = Memories::NONE;
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let grp = self.workload.groups.val_at(gi);
            acc = acc.union(Memories::one(grp.memory));
            let mut pi: usize = 0;
            while pi < grp.parts.len()
                invariant
                    0 <= pi <= grp.parts@.len(),
                decreases grp.parts@.len() - pi,
            {
                acc = acc.union(grp.parts[pi]);
                pi = pi + 1;
            }
            gi = gi + 1;
        }
        let mut ri: usize = 0;
        while ri < self.topology.regions.len()
            invariant
                self.inv(),
                0 <= ri <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - ri,
        {
            if let Some(m) = self.topology.regions[ri].memory() {
                acc = acc.union(Memories::one(m));
            }
            ri = ri + 1;
        }
        let mut bi: usize = 0;
        while bi < self.store.blocks.len()
            invariant
                self.inv(),
                0 <= bi <= self.store.blocks@.len(),
            decreases self.store.blocks@.len() - bi,
        {
            if let Some(ref b) = self.store.blocks[bi] {
                if let Some(m) = b.valid.memories() {
                    acc = acc.union(m);
                }
            }
            bi = bi + 1;
        }
        let mut ci: usize = 0;
        while ci < self.workload.copies.len()
            invariant
                self.inv(),
                0 <= ci <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            let list = self.workload.copies.val_at(ci);
            let mut cj: usize = 0;
            while cj < list.len()
                invariant
                    0 <= cj <= list@.len(),
                decreases list@.len() - cj,
            {
                acc = acc.union(list[cj].memory);
                cj = cj + 1;
            }
            ci = ci + 1;
        }
        acc
    }

    /// Whether a memory space's table holds a segment as stated.
    fn tabled(&self, space: u8, stated: &(Segment, u32, u32)) -> bool {
        if (space as usize) >= self.topology.segments.len() {
            return false;
        }
        let table = &self.topology.segments[space as usize];
        let mut i: usize = 0;
        while i < table.len()
            invariant
                0 <= i <= table@.len(),
            decreases table@.len() - i,
        {
            if segment_eq(table[i].0, stated.0)
                && table[i].1 == stated.1
                && table[i].2 == stated.2
            {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Validates all segments stated in `open`.
    fn segments_fit(&self, open: &Open) -> Result<(), String>
        requires
            self.inv(),
    {
        let mut stated: Vec<(String, (Segment, u32, u32))> = Vec::new();
        let mut ri: usize = 0;
        while ri < open.regions.len()
            invariant
                self.inv(),
                0 <= ri <= open.regions@.len(),
            decreases open.regions@.len() - ri,
        {
            let region = &open.regions[ri];
            if region.segments.len() > 0 && !medium_eq(region.tier, Medium::Device) {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" states segments off the device");
                return Err(msg);
            }
            let mut space_opt: Option<u8> = None;
            let mut si: usize = 0;
            while si < self.topology.spaces.len()
                invariant
                    0 <= si <= self.topology.spaces@.len(),
                decreases self.topology.spaces@.len() - si,
            {
                if str_eq(self.topology.spaces[si].as_str(), region.space.as_str()) {
                    space_opt = Some(si as u8);
                    break;
                }
                si = si + 1;
            }
            let limit = self.stated_limit(region);
            let mut sj: usize = 0;
            while sj < region.segments.len()
                invariant
                    self.inv(),
                    0 <= sj <= region.segments@.len(),
                decreases region.segments@.len() - sj,
            {
                let seg = region.segments[sj];
                let (identity, first, units) = seg;
                let end = match checked_add_u32(first, units) {
                    Some(e) if units > 0 && e <= limit => e,
                    _ => {
                        let mut msg = "region ".to_owned();
                        msg.push_str(region.name.as_str());
                        msg.push_str(" states segment ");
                        push_u64(&mut msg, identity.epoch);
                        msg.push('/');
                        push_u64(&mut msg, identity.ordinal as u64);
                        msg.push_str(" past its numbering");
                        return Err(msg);
                    }
                };
                let mut clash = false;
                let mut ti: usize = 0;
                while ti < stated.len()
                    invariant
                        0 <= ti <= stated@.len(),
                    decreases stated@.len() - ti,
                {
                    let (ref of_space, (other, from, count)) = stated[ti];
                    let same_seg = segment_eq(other, identity) && from == first && count == units;
                    let from_end = sat_add_u32(from, count);
                    if str_eq(of_space.as_str(), region.space.as_str())
                        && (segment_eq(other, identity) || (from < end && first < from_end))
                        && !same_seg
                    {
                        clash = true;
                        break;
                    }
                    ti = ti + 1;
                }
                if clash {
                    let mut msg = "segment ".to_owned();
                    push_u64(&mut msg, identity.epoch);
                    msg.push('/');
                    push_u64(&mut msg, identity.ordinal as u64);
                    msg.push_str(" of ");
                    msg.push_str(region.space.as_str());
                    msg.push_str(" is stated twice, or shares a unit with another");
                    return Err(msg);
                }
                stated.push((region.space.as_str().to_owned(), seg));

                if let Some(sp) = space_opt {
                    if !self.tabled(sp, &seg) {
                        let numbering = (sp, region.unit_bytes, (region.reserved, limit));
                        let mut one: Vec<(Segment, u32)> = Vec::new();
                        one.push((seg.0, seg.2));
                        if let Some(refusal) = self.ungrantable(numbering, seg.1, one.as_slice()) {
                            let mut msg = "region ".to_owned();
                            msg.push_str(region.name.as_str());
                            msg.push_str(": ");
                            msg.push_str(refusal.as_str());
                            return Err(msg);
                        }
                    }
                }
                sj = sj + 1;
            }
            ri = ri + 1;
        }
        Ok(())
    }

    /// Validates whether layout `open` fits the pool.
    /// The arena regions of the layout's context classes, each with the scheduler whose
    /// allocator answers for it: every group a scheduler lists holds each context class in one
    /// region, which no other scheduler's group names for a context class.
    fn arenas_of(open: &Open) -> (res: Result<Vec<(u8, u16)>, String>) {
        let mut arenas: Vec<(u8, u16)> = Vec::new();
        let mut s: usize = 0;
        while s < open.schedulers.len() && s < 65536
            invariant
                0 <= s,
            decreases open.schedulers@.len() - s,
        {
            let listed = &open.schedulers[s];
            let mut l: usize = 0;
            while l < listed.len()
                invariant
                    0 <= l <= listed@.len(),
                decreases listed@.len() - l,
            {
                let mut g: usize = 0;
                while g < open.groups.len()
                    invariant
                        0 <= g <= open.groups@.len(),
                        l < listed@.len(),
                    decreases open.groups@.len() - g,
                {
                    let group = &open.groups[g];
                    if group.id.0 == listed[l].0 {
                        let mut c: usize = 0;
                        while c < open.classes.len()
                            invariant
                                0 <= c <= open.classes@.len(),
                            decreases open.classes@.len() - c,
                        {
                            if open.classes[c].context.is_some() {
                                if c >= group.regions.len()
                                    || group.regions[c].len() == 0
                                    || group.regions[c].len() > 2
                                {
                                    let mut msg = "a context class has no single or dual region on group ".to_owned();
                                    push_u64(&mut msg, group.id.0 as u64);
                                    return Err(msg);
                                }
                                let regs = &group.regions[c];
                                let mut r: usize = 0;
                                while r < regs.len()
                                    invariant
                                        0 <= r <= regs@.len(),
                                    decreases regs@.len() - r,
                                {
                                    let region = regs[r];
                                    let mut known = false;
                                    let mut a: usize = 0;
                                    while a < arenas.len()
                                        invariant
                                            0 <= a <= arenas@.len(),
                                        decreases arenas@.len() - a,
                                    {
                                        if arenas[a].0 == region {
                                            if arenas[a].1 != s as u16 {
                                                let mut msg = "arena region ".to_owned();
                                                push_u64(&mut msg, region as u64);
                                                msg.push_str(" is named by two schedulers");
                                                return Err(msg);
                                            }
                                            known = true;
                                        }
                                        a = a + 1;
                                    }
                                    if !known {
                                        arenas.push((region, s as u16));
                                    }
                                    r = r + 1;
                                }
                            }
                            c = c + 1;
                        }
                    }
                    g = g + 1;
                }
                l = l + 1;
            }
            s = s + 1;
        }
        Ok(arenas)
    }

    /// The ledger that holds the arenas of scheduler `s` of `open` (`arenas`, from
    /// Checks that scheduler `s`'s arenas fit the ledger partition rules:
    /// - Every dual-arena mutable (`kv_rw`) region of scheduler `s` is epoch-private and must not
    ///   already belong to a live ledger (each epoch opens its own private [`LEDGER_MUTABLE`]
    ///   ledger so its mutable extent accounting never collides with an earlier epoch's `kv_rw`).
    /// - All remaining (shared / single-arena / `kv_ro`) arenas of scheduler `s` are either all
    ///   fresh or all held by one [`LEDGER_SHARED`] ledger and no other arena.
    fn ledger_of(
        &self,
        open: &Open,
        arenas: &Vec<(u8, u16)>,
        s: u16,
    ) -> (res: Result<Option<usize>, String>)
        requires
            self.inv(),
    {
        let mut found: Option<usize> = None;
        let mut fresh = false;
        let mut shared_count: usize = 0;
        let mut a: usize = 0;
        while a < arenas.len()
            invariant
                self.inv(),
                0 <= a <= arenas@.len(),
                match found {
                    Some(idx) => idx < self.paging.ledgers.keys_spec().len(),
                    None => true,
                },
            decreases arenas@.len() - a,
        {
            if arenas[a].1 == s {
                let stated = arenas[a].0 as usize;
                let held = if stated < open.regions.len() {
                    match self.region_number(open.regions[stated].name.as_str()) {
                        Some(num) => self.arena_ledger(num),
                        None => None,
                    }
                } else {
                    None
                };
                if Self::is_open_dual_mutable(open, stated) {
                    if held.is_some() {
                        return Err(
                            "a dual-arena mutable region must be private to its session".to_owned()
                        );
                    }
                } else {
                    shared_count =
                        if shared_count < usize::MAX { shared_count + 1 } else { shared_count };
                    match held {
                        None => fresh = true,
                        Some(lidx) => {
                            if self.paging.ledgers.key_at(lidx).1 != LEDGER_SHARED {
                                return Err(
                                    "a shared arena cannot join a private dual-mutable ledger"
                                        .to_owned(),
                                );
                            }
                            match found {
                                None => found = Some(lidx),
                                Some(known) => {
                                    if known != lidx {
                                        return Err(
                                            "the arenas of a scheduler are held by two ledgers"
                                                .to_owned(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            a = a + 1;
        }
        match found {
            None => Ok(None),
            Some(lidx) => {
                // A lease covers a shared ledger whole: the scheduler names every arena of the
                // ledger and no shared arena beside them.
                if fresh || self.paging.ledgers.val_at(lidx).arenas().len() != shared_count {
                    return Err(
                        "the arenas of a scheduler are not the arenas of one ledger".to_owned()
                    );
                }
                Ok(Some(lidx))
            }
        }
    }

    /// The layout's context classes state their pages: a class appended to grows by a positive
    /// number of positions a block, every page has bytes and an alignment, and the arena regions
    /// are memory of a device or a host that no class of a region takes units of, each
    /// scheduler's held by no ledger or all by one ledger and no other arena ([`Self::ledger_of`]).
    fn contexts_fit(&self, open: &Open) -> (res: Result<(), String>)
        requires
            self.inv(),
    {
        let mut c: usize = 0;
        while c < open.classes.len()
            invariant
                0 <= c <= open.classes@.len(),
            decreases open.classes@.len() - c,
        {
            let class = &open.classes[c];
            if let Some(context) = class.context {
                let grows = match context {
                    crate::storage::Context::Appended { positions } => positions > 0,
                    crate::storage::Context::Overwritten => true,
                };
                let mut shaped = class.pages.len() > 0;
                let mut p: usize = 0;
                while p < class.pages.len()
                    invariant
                        0 <= p <= class.pages@.len(),
                    decreases class.pages@.len() - p,
                {
                    if class.pages[p].0 == 0 || class.pages[p].1 == 0 {
                        shaped = false;
                    }
                    p = p + 1;
                }
                if !grows || !shaped {
                    let mut msg = "context class ".to_owned();
                    push_u64(&mut msg, c as u64);
                    msg.push_str(" states no page shape");
                    return Err(msg);
                }
            }
            c = c + 1;
        }
        let arenas = match Self::arenas_of(open) {
            Ok(a) => a,
            Err(msg) => return Err(msg),
        };
        let mut a: usize = 0;
        while a < arenas.len()
            invariant
                self.inv(),
                0 <= a <= arenas@.len(),
            decreases arenas@.len() - a,
        {
            let stated = arenas[a].0 as usize;
            if stated >= open.regions.len() || medium_eq(open.regions[stated].tier, Medium::Remote) {
                return Err("an arena region is no memory of a device or a host".to_owned());
            }
            // A page's offset is its place from the arena region's first byte: unit `u` of the
            // region holds the offsets of `u` times its part bytes, so no unit is reserved.
            if open.regions[stated].reserved != 0 {
                return Err("an arena region reserves no units".to_owned());
            }
            let mut g: usize = 0;
            while g < open.groups.len()
                invariant
                    0 <= g <= open.groups@.len(),
                    a < arenas@.len(),
                decreases open.groups@.len() - g,
            {
                let group = &open.groups[g];
                let mut k: usize = 0;
                while k < group.regions.len() && k < open.classes.len()
                    invariant
                        0 <= k,
                        a < arenas@.len(),
                    decreases group.regions@.len() - k,
                {
                    if open.classes[k].context.is_none() && contains_u8(group.regions[k].as_slice(), arenas[a].0) {
                        return Err("a class of a region takes units of an arena region".to_owned());
                    }
                    k = k + 1;
                }
                g = g + 1;
            }
            a = a + 1;
        }
        let mut s: usize = 0;
        while s < open.schedulers.len() && s < 65536
            invariant
                self.inv(),
                0 <= s,
            decreases open.schedulers@.len() - s,
        {
            if let Err(msg) = self.ledger_of(open, &arenas, s as u16) {
                return Err(msg);
            }
            s = s + 1;
        }
        Ok(())
    }

    /// The ledger of each scheduler's arenas: the regions of its groups' context classes, of the
    /// bytes of their units, which its allocator answers for.
    fn open_ledgers(&mut self, client: ClientId, open: &Open, numbers: &[u8])
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let arenas = match Self::arenas_of(open) {
            Ok(a) => a,
            Err(_) => return,
        };
        let mut s: usize = 0;
        while s < open.schedulers.len() && s < 65536
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
            decreases open.schedulers@.len() - s,
        {
            let mut shared: Vec<(u32, Medium, u64)> = Vec::new();
            let mut private_rw: Vec<(u32, Medium, u64)> = Vec::new();
            let mut a: usize = 0;
            while a < arenas.len()
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    0 <= a <= arenas@.len(),
                decreases arenas@.len() - a,
            {
                if arenas[a].1 == s as u16 && (arenas[a].0 as usize) < numbers.len() {
                    let stated_idx = arenas[a].0 as usize;
                    let region = numbers[stated_idx];
                    let medium = if (region as usize) < self.topology.regions.len() {
                        self.topology.regions[region as usize].tier
                    } else {
                        Medium::Device
                    };
                    let entry = (region as u32, medium, self.arena_bytes(region));
                    if Self::is_open_dual_mutable(open, stated_idx) {
                        private_rw.push(entry);
                    } else {
                        shared.push(entry);
                    }
                }
                a = a + 1;
            }
            let queue = (client, s as u16);
            // 1. Shared / single-arena / `kv_ro` ledger (`LEDGER_SHARED`, IDs starting at 0).
            let held = if shared.len() > 0 && shared[0].0 <= 255 {
                self.arena_ledger(shared[0].0 as u8)
            } else {
                None
            };
            if let Some(lidx) = held {
                // The shared arenas are another ledger's: the queue pair maps them. It is granted
                // the lease when the lessee's session closed; otherwise it takes the lease when
                // promoted (`Lease`).
                let name = *self.paging.ledgers.key_at(lidx);
                let lessee = self.paging.ledgers.val_at(lidx).lessee();
                if lessee.0 == client || self.topology.sessions_find(lessee.0).is_none() {
                    let prev_client = lessee.0;
                    let ledger_arenas = self.paging.ledgers.val_at(lidx).arenas();
                    let mut arena_ids: Vec<u32> = Vec::with_capacity(ledger_arenas.len());
                    let mut ai: usize = 0;
                    while ai < ledger_arenas.len()
                        invariant
                            0 <= ai <= ledger_arenas@.len(),
                        decreases ledger_arenas@.len() - ai,
                    {
                        arena_ids.push(ledger_arenas[ai].index());
                        ai = ai + 1;
                    }
                    let effects =
                        self.ledger_take(name, super::arena::Input::Lease { lessee: queue });
                    self.apply(effects);
                    let mut ci: usize = 0;
                    while ci < arena_ids.len()
                        invariant
                            self.inv(),
                            held_eq(self._ghost_held@, old(self)._ghost_held@),
                            held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                            held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                            super::keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            0 <= ci <= arena_ids@.len(),
                        decreases arena_ids@.len() - ci,
                    {
                        let aid = arena_ids[ci];
                        if aid <= 255 {
                            self.set_region_target_units(aid as u8, None);
                        }
                        ci = ci + 1;
                    }
                    if prev_client != client {
                        self.purge_dual_mutable_on_takeover(name, arena_ids.as_slice());
                    }
                    let mut oa: usize = 0;
                    while oa < shared.len()
                        invariant
                            self.inv(),
                            held_eq(self._ghost_held@, old(self)._ghost_held@),
                            held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                            held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                            super::keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            0 <= oa <= shared@.len(),
                        decreases shared@.len() - oa,
                    {
                        let aid = shared[oa].0;
                        let cur_bytes = shared[oa].2;
                        let ledger_bytes = match self.paging.ledger_find(name) {
                            Some(li) => self.paging.ledgers.val_at(li).arena_bytes(aid),
                            None => None,
                        };
                        if let Some(lb) = ledger_bytes {
                            if cur_bytes > lb {
                                let eff = self.ledger_take(
                                    name,
                                    super::arena::Input::Resize {
                                        arena: aid,
                                        bytes: cur_bytes,
                                    },
                                );
                                self.apply(eff);
                            }
                        }
                        oa = oa + 1;
                    }
                }
            } else if shared.len() > 0 {
                if let Some(ledger) =
                    super::arena::Arenas::new_with_tag(queue, LEDGER_SHARED, &shared, 0)
                {
                    let key = (queue, LEDGER_SHARED);
                    let ghost before = self.paging.ledgers.map_view();
                    let _ = self.paging.ledgers.insert(key, ledger);
                    proof {
                        assert forall|q: LedgerId| #[trigger] self.paging.ledgers.dom_spec().contains(q) implies {
                            &&& self.paging.ledgers.map_view()[q].wf()
                            &&& self.paging.ledgers.map_view()[q].spec_ledger() == q
                        } by {
                            if q != key {
                                assert(before.dom().contains(q));
                            }
                        };
                        super::lemma_extents_unheld_sound_monotone_ledgers(
                            before,
                            self.paging.ledgers.map_view(),
                            self.paging.places.map_view(),
                            self.store.blocks@,
                            self.store.cache.vals_spec(),
                            self.handoffs.imported_by_block.dom_spec(),
                        );
                    }
                    if self.paging.held_ends.len() > 0 {
                        self.read_sets.held_ends_recheck = true;
                    }
                    proof {
                        reveal(super::read_sets_inv_fields);
                        reveal(super::held_ends_sound);
                    }
                    let mut ci: usize = 0;
                    while ci < shared.len()
                        invariant
                            self.inv(),
                            held_eq(self._ghost_held@, old(self)._ghost_held@),
                            held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                            held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                            super::keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            0 <= ci <= shared@.len(),
                        decreases shared@.len() - ci,
                    {
                        let aid = shared[ci].0;
                        if aid <= 255 {
                            self.set_region_target_units(aid as u8, None);
                        }
                        ci = ci + 1;
                    }
                }
            }
            // 2. Epoch-private dual-mutable (`kv_rw`) ledger (`LEDGER_MUTABLE`, IDs starting at
            //    `MUTABLE_LEDGER_FIRST_ID` so they never collide with `LEDGER_SHARED` IDs).
            if private_rw.len() > 0 {
                if let Some(ledger) = super::arena::Arenas::new_with_tag(
                    queue,
                    LEDGER_MUTABLE,
                    &private_rw,
                    MUTABLE_LEDGER_FIRST_ID,
                ) {
                    let key = (queue, LEDGER_MUTABLE);
                    let ghost before = self.paging.ledgers.map_view();
                    let _ = self.paging.ledgers.insert(key, ledger);
                    proof {
                        assert forall|q: LedgerId| #[trigger] self.paging.ledgers.dom_spec().contains(q) implies {
                            &&& self.paging.ledgers.map_view()[q].wf()
                            &&& self.paging.ledgers.map_view()[q].spec_ledger() == q
                        } by {
                            if q != key {
                                assert(before.dom().contains(q));
                            }
                        };
                        super::lemma_extents_unheld_sound_monotone_ledgers(
                            before,
                            self.paging.ledgers.map_view(),
                            self.paging.places.map_view(),
                            self.store.blocks@,
                            self.store.cache.vals_spec(),
                            self.handoffs.imported_by_block.dom_spec(),
                        );
                    }
                    if self.paging.held_ends.len() > 0 {
                        self.read_sets.held_ends_recheck = true;
                    }
                    proof {
                        reveal(super::read_sets_inv_fields);
                        reveal(super::held_ends_sound);
                    }
                    let mut ci: usize = 0;
                    while ci < private_rw.len()
                        invariant
                            self.inv(),
                            held_eq(self._ghost_held@, old(self)._ghost_held@),
                            held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                            held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                            super::keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            0 <= ci <= private_rw@.len(),
                        decreases private_rw@.len() - ci,
                    {
                        let aid = private_rw[ci].0;
                        if aid <= 255 {
                            self.set_region_target_units(aid as u8, None);
                        }
                        ci = ci + 1;
                    }
                }
            }
            s = s + 1;
        }
    }

    /// The session's ledgers go: the page sets it asked for and has not placed are given up, every
    /// ledger learns that the session's batches all ended, and its own ledgers leave once they
    /// hold nothing ([`Self::retire_ledgers`]).
    fn close_ledgers(&mut self, client: ClientId, groups: &Vec<GroupId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            !super::client_is_placing(final(self).paging.placing, client),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            forall|t: (QueueId, crate::storage::RequestId)| #[trigger] final(self).workload.copies.dom_spec().contains(t) ==> (
                old(self).workload.copies.dom_spec().contains(t)
                && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            ),
    {
        let mut sets: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.paging.placing.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.topology.sessions == old(self).topology.sessions,
                self.paging.placing == old(self).paging.placing,
                0 <= i <= self.paging.placing.keys_spec().len(),
                forall|a: int|
                    0 <= a < i && (#[trigger] self.paging.placing.vals_spec()[a]).queue.0 == client
                        ==> sets@.contains(self.paging.placing.keys_spec()[a]),
            decreases self.paging.placing.keys_spec().len() - i,
        {
            if self.paging.placing.val_at(i).queue.0 == client {
                proof {
                    crate::collections::lemma_seq_push_contains(
                        sets@,
                        self.paging.placing.keys_spec()[i as int],
                    );
                }
                sets.push(*self.paging.placing.key_at(i));
            }
            i = i + 1;
        }
        proof {
            assert forall|p: u64|
                #[trigger] self.paging.placing.dom_spec().contains(p)
                    && self.paging.placing.map_view()[p].queue.0 == client
                implies sets@.contains(p)
            by {
                self.paging.placing.lemma_wf_facts();
                let a = choose|a: int|
                    0 <= a < self.paging.placing.keys_spec().len()
                        && self.paging.placing.keys_spec()[a] == p;
                self.paging.placing.lemma_map_view_at(a);
                assert(self.paging.placing.vals_spec()[a].queue.0 == client);
            };
        }
        let mut k: usize = 0;
        while k < sets.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                forall|p: u64| #[trigger] self.paging.placing.dom_spec().contains(p) ==> (
                    old(self).paging.placing.dom_spec().contains(p)
                    && self.paging.placing.map_view()[p] == old(self).paging.placing.map_view()[p]
                ),
                forall|p: u64|
                    #[trigger] old(self).paging.placing.dom_spec().contains(p)
                        && old(self).paging.placing.map_view()[p].queue.0 == client
                    ==> sets@.contains(p),
                forall|m: int|
                    0 <= m < k ==> !self.paging.placing.dom_spec().contains(#[trigger] sets@[m]),
                0 <= k <= sets@.len(),
            decreases sets@.len() - k,
        {
            let ghost pre_rm = *self;
            if let Some(placing) = self.placing_remove(sets[k]) {
                let ghost after_rm = self._ghost_held@;
                let ghost after_rm_placing = self.paging.placing;
                proof {
                    assert forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_priv@, bid)
                        <= held_at(old(self)._ghost_held@, bid)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            bid,
                        ));
                    };
                    assert forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid)
                        <= held_at(old(self)._ghost_held@, bid)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            bid,
                        ));
                    };
                }
                let mut b: usize = 0;
                while b < placing.blocks.len()
                    invariant
                        self.inv(),
                        self._ghost_priv@ == old(self)._ghost_priv@,
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        super::keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.groups == old(self).workload.groups,
                        self.workload.owners == old(self).workload.owners,
                        self.workload.copies == old(self).workload.copies,
                        self.topology.sessions == old(self).topology.sessions,
                        self.paging.placing == after_rm_placing,
                        0 <= b <= placing.blocks@.len(),
                        forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_priv@, bid)
                            <= held_at(old(self)._ghost_held@, bid),
                        forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid)
                            <= held_at(old(self)._ghost_held@, bid),
                        forall|bid: BlockId| #[trigger] held_at(after_rm, bid)
                            == held_at(old(self)._ghost_held@, bid) + placing_refs(placing, bid),
                        forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                            + seq_sum(placing.blocks@.subrange(0, b as int), f_placing_block_refs(bid))
                            == held_at(after_rm, bid),
                    decreases placing.blocks@.len() - b,
                {
                    let bid = placing.blocks[b].0;
                    proof {
                        assert(placing.blocks@ =~= placing.blocks@.subrange(0, b as int)
                            + placing.blocks@.subrange(b as int, placing.blocks@.len() as int));
                        lemma_seq_sum_concat(
                            placing.blocks@.subrange(0, b as int),
                            placing.blocks@.subrange(b as int, placing.blocks@.len() as int),
                            f_placing_block_refs(bid),
                        );
                        lemma_placing_blocks_suffix_step(placing.blocks@, b as int);
                        assert(held_at(self._ghost_held@, bid) >= 1);
                    }
                    self.reclaim(bid);
                    proof {
                        assert(placing.blocks@.subrange(0, b + 1).drop_last()
                            =~= placing.blocks@.subrange(0, b as int));
                        assert(placing.blocks@.subrange(0, b + 1).last() == placing.blocks@[b as int]);
                        assert forall|x: BlockId| #[trigger] held_at(self._ghost_held@, x)
                            + seq_sum(placing.blocks@.subrange(0, b + 1), f_placing_block_refs(x))
                            == held_at(after_rm, x)
                        by {
                            lemma_seq_sum_push(
                                placing.blocks@.subrange(0, b as int),
                                placing.blocks@[b as int],
                                f_placing_block_refs(x),
                            );
                        };
                    }
                    b = b + 1;
                }
                proof {
                    assert(placing.blocks@.subrange(0, placing.blocks@.len() as int) =~= placing.blocks@);
                }
            }
            k = k + 1;
        }
        proof {
            assert(!super::client_is_placing(self.paging.placing, client)) by {
                if super::client_is_placing(self.paging.placing, client) {
                    let idx = choose|idx: int|
                        0 <= idx < self.paging.placing.vals_spec().len()
                            && (#[trigger] self.paging.placing.vals_spec()[idx]).queue.0 == client;
                    self.paging.placing.lemma_wf_facts();
                    self.paging.placing.lemma_map_view_at(idx);
                    let p = self.paging.placing.keys_spec()[idx];
                    assert(self.paging.placing.dom_spec().contains(p));
                    assert(old(self).paging.placing.dom_spec().contains(p));
                    assert(old(self).paging.placing.map_view()[p].queue.0 == client);
                    assert(sets@.contains(p));
                    let m = choose|m: int| 0 <= m < sets@.len() && sets@[m] == p;
                    assert(!self.paging.placing.dom_spec().contains(sets@[m]));
                }
            };
        }
        let mut g: usize = 0;
        while g < groups.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                !super::client_is_placing(self.paging.placing, client),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                forall|t: (QueueId, crate::storage::RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                    old(self).workload.copies.dom_spec().contains(t)
                    && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                ),
                0 <= g <= groups@.len(),
            decreases groups@.len() - g,
        {
            let ghost pre_adv = *self;
            self.advance_ledgers(client, groups[g], u64::MAX);
            proof {
                super::lemma_client_not_placing_from_tasks(
                    pre_adv.paging.placing,
                    self.paging.placing,
                    client,
                );
            }
            g = g + 1;
        }
        self.retire_ledgers(Some(client));
    }

    fn fits(&self, open: &Open) -> Result<(), String>
        requires
            self.inv(),
    {
        if let Err(msg) = versions_agree(open.oldest, open.newest) {
            return Err(msg);
        }
        if let Err(msg) = self.contexts_fit(open) {
            return Err(msg);
        }
        if let Err(msg) = self.segments_fit(open) {
            return Err(msg);
        }
        let mut names: Vec<String> = Vec::new();
        let mut ri: usize = 0;
        while ri < open.regions.len()
            invariant
                self.inv(),
                0 <= ri <= open.regions@.len(),
            decreases open.regions@.len() - ri,
        {
            let region = &open.regions[ri];
            if contains_str(names.as_slice(), region.name.as_str()) {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" is stated twice");
                return Err(msg);
            }
            names.push(region.name.as_str().to_owned());

            // A number with no name holds no space, so every region names its space.
            if region.space.as_str().len() == 0 {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" names no memory space");
                return Err(msg);
            }

            if region.part_bytes == 0
                || region.unit_bytes % region.part_bytes != 0
                || (region.unit_bytes / region.part_bytes) > u32::MAX as u64
            {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" states parts of ");
                push_u64(&mut msg, region.part_bytes);
                msg.push_str(" bytes, which do not divide its units of ");
                push_u64(&mut msg, region.unit_bytes);
                msg.push_str(" bytes");
                return Err(msg);
            }
            let end_ok = match checked_add_u32(region.reserved, region.units) {
                Some(e) => e <= region.limit,
                None => false,
            };
            if region.unit_bytes == 0 || medium_eq(region.tier, Medium::Remote) || !end_ok {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" states ");
                push_u64(&mut msg, region.reserved as u64);
                msg.push_str(" reserved and ");
                push_u64(&mut msg, region.units as u64);
                msg.push_str(" units of ");
                push_u64(&mut msg, region.unit_bytes);
                msg.push_str(" bytes, parts of ");
                push_u64(&mut msg, region.part_bytes);
                msg.push_str(", in ");
                push_u64(&mut msg, region.limit as u64);
                return Err(msg);
            }
            if region.memory.as_str().len() > 0 && !medium_eq(region.tier, Medium::Device) {
                let mut msg = "region ".to_owned();
                msg.push_str(region.name.as_str());
                msg.push_str(" states a memory off the device");
                return Err(msg);
            }
            if let Some(num) = self.region_number(region.name.as_str()) {
                let found = &self.topology.regions[num as usize];
                let space_matches = (found.space as usize) < self.topology.spaces.len()
                    && str_eq(self.topology.spaces[found.space as usize].as_str(), region.space.as_str());
                let lies: &str = match found.memory() {
                    Some(bit) if (bit as usize) < self.topology.memories.len() => {
                        self.topology.memories[bit as usize].0.as_str()
                    }
                    _ => "",
                };
                let same = medium_eq(found.tier, region.tier)
                    && space_matches
                    && found.unit_bytes == region.unit_bytes
                    && found.part_bytes == region.part_bytes
                    && found.span().0 == region.reserved
                    && str_eq(lies, region.memory.as_str());
                if !same {
                    let mut msg = "region ".to_owned();
                    msg.push_str(region.name.as_str());
                    msg.push_str(" is stated with another layout than before");
                    return Err(msg);
                }
            }
            ri = ri + 1;
        }

        let mut new_count: usize = 0;
        let mut ni: usize = 0;
        while ni < names.len()
            invariant
                self.inv(),
                0 <= ni <= names@.len(),
                new_count <= ni,
            decreases names@.len() - ni,
        {
            if self.region_number(names[ni].as_str()).is_none() {
                new_count = new_count + 1;
            }
            ni = ni + 1;
        }
        let mut reusable: usize = 0;
        let mut rk: usize = 0;
        while rk < self.topology.regions.len()
            invariant
                self.inv(),
                0 <= rk <= self.topology.regions@.len(),
                reusable <= rk,
            decreases self.topology.regions@.len() - rk,
        {
            if self.region_reusable(rk)
                && !contains_str(names.as_slice(), self.topology.regions[rk].name.as_str())
            {
                reusable = reusable + 1;
            }
            rk = rk + 1;
        }
        if sat_sub_usize(new_count, reusable) > REGIONS - self.topology.regions.len() {
            let mut msg = "a deployment's buffer pool numbers at most ".to_owned();
            push_u64(&mut msg, REGIONS as u64);
            msg.push_str(" regions");
            return Err(msg);
        }
        // The spaces the layout states for the first time take the numbers that hold no space
        // once the spaces nothing names any more are retired (`admit`'s `retire_spaces` and
        // `number_spaces`); a number is a byte, so a pool holds at most `SPACES` spaces at once.
        if self.new_spaces(open) > self.space_numbers_left(open) {
            let mut msg = "a deployment's buffer pool numbers at most ".to_owned();
            push_u64(&mut msg, SPACES as u64);
            msg.push_str(" memory spaces at once, and the layout states more new ones than are left");
            return Err(msg);
        }

        if open.classes.len() > 256 {
            let mut msg = String::new();
            push_u64(&mut msg, open.classes.len() as u64);
            msg.push_str(" classes are too many");
            return Err(msg);
        }
        if open.classes.len() > 0 && (open.trajectory as usize) >= open.classes.len() {
            let mut msg = "class ".to_owned();
            push_u64(&mut msg, open.trajectory as u64);
            msg.push_str(" names no class");
            return Err(msg);
        }
        let mut ci: usize = 0;
        while ci < open.classes.len()
            invariant
                0 <= ci <= open.classes@.len(),
            decreases open.classes@.len() - ci,
        {
            if let Some((host, _)) = open.classes[ci].host {
                let ok_host = (host as usize) < open.regions.len()
                    && medium_eq(open.regions[host as usize].tier, Medium::Host);
                if !ok_host {
                    let mut msg = "class ".to_owned();
                    push_u64(&mut msg, ci as u64);
                    msg.push_str("'s host region ");
                    push_u64(&mut msg, host as u64);
                    msg.push_str(" is no host region");
                    return Err(msg);
                }
            }
            ci = ci + 1;
        }

        let mut ids: Vec<u8> = Vec::with_capacity(open.groups.len());
        let mut gi: usize = 0;
        while gi < open.groups.len()
            invariant
                0 <= gi <= open.groups@.len(),
            decreases open.groups@.len() - gi,
        {
            ids.push(open.groups[gi].id.0);
            gi = gi + 1;
        }
        if !crate::collections::items_unique(&ids) {
            let mut seen_ids: Vec<u8> = Vec::with_capacity(ids.len());
            let mut dj: usize = 0;
            while dj < ids.len()
                invariant
                    0 <= dj <= ids@.len(),
                decreases ids@.len() - dj,
            {
                if contains_u8(seen_ids.as_slice(), ids[dj]) {
                    let mut msg = "group ".to_owned();
                    push_u64(&mut msg, ids[dj] as u64);
                    msg.push_str(" is stated twice");
                    return Err(msg);
                }
                seen_ids.push(ids[dj]);
                dj = dj + 1;
            }
        }
        gi = 0;
        while gi < open.groups.len()
            invariant
                0 <= gi <= open.groups@.len(),
            decreases open.groups@.len() - gi,
        {
            let group = &open.groups[gi];
            if group.id.0 >= GROUPS {
                let mut msg = "group ".to_owned();
                push_u64(&mut msg, group.id.0 as u64);
                msg.push_str(" is numbered past the ");
                push_u64(&mut msg, GROUPS as u64);
                msg.push_str(" groups a session states");
                return Err(msg);
            }
            let mut bad_reg = group.regions.len() > open.classes.len()
                || group.receives.len() > open.classes.len()
                || group.parts.len() > open.classes.len()
                || (group.slots as usize) >= open.regions.len()
                || !medium_eq(open.regions[group.slots as usize].tier, Medium::Device);
            let mut li: usize = 0;
            while li < group.regions.len() && !bad_reg
                invariant
                    0 <= li <= group.regions@.len(),
                decreases group.regions@.len() - li,
            {
                let mut lj: usize = 0;
                while lj < group.regions[li].len()
                    invariant
                        li < group.regions@.len(),
                        0 <= lj <= group.regions@[li as int]@.len(),
                    decreases group.regions@[li as int]@.len() - lj,
                {
                    let r = group.regions[li][lj] as usize;
                    if r >= open.regions.len() || !medium_eq(open.regions[r].tier, Medium::Device) {
                        bad_reg = true;
                        break;
                    }
                    lj = lj + 1;
                }
                li = li + 1;
            }
            let mut li2: usize = 0;
            while li2 < group.receives.len() && !bad_reg
                invariant
                    0 <= li2 <= group.receives@.len(),
                decreases group.receives@.len() - li2,
            {
                let mut lj2: usize = 0;
                while lj2 < group.receives[li2].len()
                    invariant
                        li2 < group.receives@.len(),
                        0 <= lj2 <= group.receives@[li2 as int]@.len(),
                    decreases group.receives@[li2 as int]@.len() - lj2,
                {
                    let r = group.receives[li2][lj2] as usize;
                    if r >= open.regions.len() || !medium_eq(open.regions[r].tier, Medium::Device) {
                        bad_reg = true;
                        break;
                    }
                    lj2 = lj2 + 1;
                }
                li2 = li2 + 1;
            }
            if bad_reg {
                let mut msg = "group ".to_owned();
                push_u64(&mut msg, group.id.0 as u64);
                msg.push_str(" names a region that is not one of its device regions");
                return Err(msg);
            }
            gi = gi + 1;
        }

        let in_use = self.memories_in_use();
        let mut needed: u64 = in_use.count() as u64;
        let stated = stated_memories(open);
        let mut mi: usize = 0;
        while mi < stated.len()
            invariant
                self.inv(),
                0 <= mi <= stated@.len(),
            decreases stated@.len() - mi,
        {
            let mut known_in_use = false;
            let mut mk: usize = 0;
            while mk < self.topology.memories.len()
                invariant
                    self.inv(),
                    mi < stated@.len(),
                    0 <= mk <= self.topology.memories@.len(),
                decreases self.topology.memories@.len() - mk,
            {
                if memory_desc_eq(&self.topology.memories[mk], &stated[mi]) {
                    if in_use.meets(Memories::one(mk as u8)) {
                        known_in_use = true;
                    }
                    break;
                }
                mk = mk + 1;
            }
            if !known_in_use && needed < u64::MAX {
                needed = needed + 1;
            }
            mi = mi + 1;
        }
        if needed > Memories::CAPACITY as u64 {
            let mut msg = "the deployment's sessions would state ".to_owned();
            push_u64(&mut msg, needed);
            msg.push_str(" memories and host parts in use, more than ");
            push_u64(&mut msg, Memories::CAPACITY as u64);
            return Err(msg);
        }

        if open.schedulers.len() > u16::MAX as usize {
            let mut msg = String::new();
            push_u64(&mut msg, open.schedulers.len() as u64);
            msg.push_str(" schedulers are too many");
            return Err(msg);
        }
        let mut scheduled: Vec<u8> = Vec::new();
        let mut si: usize = 0;
        while si < open.schedulers.len()
            invariant
                0 <= si <= open.schedulers@.len(),
            decreases open.schedulers@.len() - si,
        {
            let slist = &open.schedulers[si];
            let mut sj: usize = 0;
            while sj < slist.len()
                invariant
                    0 <= sj <= slist@.len(),
                decreases slist@.len() - sj,
            {
                let g = slist[sj].0;
                if !contains_u8(ids.as_slice(), g) || contains_u8(scheduled.as_slice(), g) {
                    let mut msg = "group ".to_owned();
                    push_u64(&mut msg, g as u64);
                    msg.push_str(" is of no group of the layout, or of two schedulers");
                    return Err(msg);
                }
                scheduled.push(g);
                sj = sj + 1;
            }
            si = si + 1;
        }
        Ok(())
    }

    /// A session of an engine epoch, while one is open.
    pub fn session(&self, epoch: u64) -> (res: Option<ClientId>)
        requires
            self.inv(),
        ensures
            res.is_none() ==> self.epoch_unopened(epoch),
    {
        let mut i: usize = 0;
        while i < self.topology.sessions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.sessions.keys_spec().len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.topology.sessions.vals_spec()[j]) != epoch,
            decreases self.topology.sessions.keys_spec().len() - i,
        {
            if *self.topology.sessions.val_at(i) == epoch {
                return Some(*self.topology.sessions.key_at(i));
            }
            i = i + 1;
        }
        proof {
            self.topology.sessions.lemma_wf_lens();
            assert forall|c: ClientId| #[trigger] self.topology.sessions.dom_spec().contains(c)
                implies self.topology.sessions.map_view()[c] != epoch
            by {
                let idx = choose|idx: int|
                    0 <= idx < self.topology.sessions.keys_spec().len() && self.topology.sessions.keys_spec()[idx] == c;
                self.topology.sessions.lemma_map_view_at(idx);
            };
        }
        None
    }

    /// Every open session of an engine epoch.
    pub fn sessions_of_epoch(&self, epoch: u64) -> (res: Vec<ClientId>)
        requires
            self.inv(),
    {
        let mut sessions: Vec<ClientId> = Vec::new();
        let mut i: usize = 0;
        while i < self.topology.sessions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.sessions.keys_spec().len(),
            decreases self.topology.sessions.keys_spec().len() - i,
        {
            if *self.topology.sessions.val_at(i) == epoch {
                sessions.push(*self.topology.sessions.key_at(i));
            }
            i = i + 1;
        }
        sessions
    }

    /// The name of the device memory, or of the memory of a main process, numbered `memory`.
    fn memory_name(&self, memory: u8) -> Option<&str>
        requires
            self.inv(),
    {
        if (memory as usize) >= self.topology.memories.len() {
            return None;
        }
        match &self.topology.memories[memory as usize] {
            (name, None) => Some(name.as_str()),
            (_, Some(_)) => None,
        }
    }

    /// The memories and the host parts of `valid` by their names.
    pub fn memory_names(&self, valid: Validity) -> (Vec<&str>, Vec<(&str, u32)>)
        requires
            self.inv(),
    {
        let set = match valid.memories() {
            Some(m) => m,
            None => Memories::NONE,
        };
        let bits = set.to_vec();
        let mut names: Vec<&str> = Vec::new();
        let mut parts: Vec<(&str, u32)> = Vec::new();
        let mut i: usize = 0;
        while i < bits.len()
            invariant
                self.inv(),
                0 <= i <= bits@.len(),
            decreases bits@.len() - i,
        {
            if let Some(n) = self.memory_name(bits[i]) {
                names.push(n);
            }
            if let Some(p) = self.host_part(bits[i]) {
                parts.push(p);
            }
            i = i + 1;
        }
        (names, parts)
    }

    /// Whether `region` is named by open session `client` and by no other open session.
    pub(crate) fn named_only_by(&self, client: ClientId, region: u8) -> bool
        requires
            self.inv(),
    {
        if !contains_u8(self.named(client).as_slice(), region) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.topology.sessions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.sessions.keys_spec().len(),
            decreases self.topology.sessions.keys_spec().len() - i,
        {
            let other = *self.topology.sessions.key_at(i);
            if other != client && contains_u8(self.named(other).as_slice(), region) {
                return false;
            }
            i = i + 1;
        }
        true
    }

    /// Evicts the host copy of `key` when nothing but the cache holds it and its host region
    /// is named by session `client` alone ([`Request::EvictHost`]): its units return to the
    /// region. A copy of a region another session names stays, as that session may load it.
    /// Returns whether the copy left.
    ///
    /// [`Request::EvictHost`]: crate::storage::Request::EvictHost
    pub(crate) fn evict_host_one(&mut self, client: ClientId, key: &Key) -> bool
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let region = match self.store.cache_get(key) {
            Some(entry) => match entry.host {
                Some((hid, _, _)) => self.store.region(hid),
                None => return false,
            },
            None => return false,
        };
        if !self.named_only_by(client, region) {
            return false;
        }
        self.evict_in(key, region)
    }

    /// The regions a session names (deduplicated).
    fn named(&self, client: ClientId) -> Vec<u8>
        requires
            self.inv(),
    {
        let mut out: Vec<u8> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            if self.workload.groups.key_at(gi).0 == client {
                let grp = self.workload.groups.val_at(gi);
                if !contains_u8(out.as_slice(), grp.slots) {
                    out.push(grp.slots);
                }
                let mut ci: usize = 0;
                while ci < grp.regions.len()
                    invariant
                        0 <= ci <= grp.regions@.len(),
                    decreases grp.regions@.len() - ci,
                {
                    let list = &grp.regions[ci];
                    let mut rj: usize = 0;
                    while rj < list.len()
                        invariant
                            0 <= rj <= list@.len(),
                        decreases list@.len() - rj,
                    {
                        if !contains_u8(out.as_slice(), list[rj]) {
                            out.push(list[rj]);
                        }
                        rj = rj + 1;
                    }
                    ci = ci + 1;
                }
            }
            gi = gi + 1;
        }
        if let Some(cidx) = self.topology.classes_find(client) {
            let clist = &self.topology.classes.val_at(cidx).0;
            let mut k: usize = 0;
            while k < clist.len()
                invariant
                    0 <= k <= clist@.len(),
                decreases clist@.len() - k,
            {
                if let Some((reg, _)) = clist[k].host {
                    if !contains_u8(out.as_slice(), reg) {
                        out.push(reg);
                    }
                }
                k = k + 1;
            }
        }
        out
    }

    /// The regions named by any open session.
    fn named_by_sessions(&self) -> Vec<u8>
        requires
            self.inv(),
    {
        let mut out: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < self.topology.sessions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.sessions.keys_spec().len(),
            decreases self.topology.sessions.keys_spec().len() - i,
        {
            let client = *self.topology.sessions.key_at(i);
            let list = self.named(client);
            let mut j: usize = 0;
            while j < list.len()
                invariant
                    0 <= j <= list@.len(),
                decreases list@.len() - j,
            {
                if !contains_u8(out.as_slice(), list[j]) {
                    out.push(list[j]);
                }
                j = j + 1;
            }
            i = i + 1;
        }
        out
    }

    /// Opens a session directly.
    pub(crate) fn open(
        &mut self,
        client: ClientId,
        epoch: u64,
        trial: bool,
        classes: (Vec<Class>, u8),
        mut groups: Vec<(GroupId, Group)>,
    )
        requires
            old(self).inv(),
            !old(self).topology.sessions.dom_spec().contains(client),
            forall|k: int| 0 <= k < groups@.len() ==> (#[trigger] groups@[k]).1.deferred@.len() == 0
                && groups@[k].1.memory < 64,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        self.classes_insert(client, classes.0, classes.1);
        let ghost pre_trial = self.topology.trial.map_view();
        let found = self.topology.trial_find(epoch);
        match found {
            Some(_) => {
                proof {
                    let idx = found.unwrap();
                    assert(self.topology.trial.keys_spec()[idx as int] == epoch);
                    assert(self.topology.trial.dom_spec().contains(epoch));
                }
            }
            None => {
                let _ = self.topology.trial.insert(epoch, trial);
                proof {
                    // A new epoch only adds a trial flag: every open session's epoch keeps its
                    // flag, so `sessions_meta_wf` still holds.
                    assert(self.topology.trial.map_view().dom() =~= self.topology.trial.dom_spec());
                    assert(pre_trial.dom().subset_of(self.topology.trial.map_view().dom()));
                    assert(self.topology.trial.map_view().dom().contains(epoch));
                    assert(super::sessions_meta_wf(
                        self.topology.sessions.map_view(),
                        self.topology.trial.map_view(),
                        self.workload.groups.map_view(),
                        self.workload.owners.map_view(),
                        self.workload.copies.map_view(),
                        self.handoffs.imports.dom_spec(),
                        self._ghost_closing@,
                    ));
                }
            }
        }
        self.sessions_insert(client, epoch);
        let ghost orig_groups = groups@;
        super::util::vec_reverse(&mut groups);
        proof {
            assert forall|k: int| 0 <= k < groups@.len() implies (#[trigger] groups@[k]).1.deferred@.len() == 0
                && groups@[k].1.memory < 64
            by {
                let idx = orig_groups.len() - 1 - k;
                assert(groups@[k] == orig_groups[idx]);
            };
        }
        while groups.len() > 0
            invariant
                self.inv(),
                self.topology.sessions.dom_spec().contains(client),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                forall|k: int| 0 <= k < groups@.len() ==> (#[trigger] groups@[k]).1.deferred@.len() == 0
                    && groups@[k].1.memory < 64,
            decreases groups@.len(),
        {
            if let Some((group_id, found)) = groups.pop() {
                self.groups_insert(client, group_id, found);
            }
        }
    }

    /// Whether `region`'s memory space currently holds at least one tabled segment.
    fn region_has_segments(&self, region: u8) -> bool
        requires
            self.inv(),
    {
        if (region as usize) >= self.topology.regions.len() {
            return false;
        }
        let space = self.topology.regions[region as usize].space as usize;
        space < self.topology.segments.len() && self.topology.segments[space].len() > 0
    }

    /// Dual-arena `ImmutableArena` (`kv_ro`) device regions named by `client` whose space holds
    /// retained backing segments in `self.topology.segments` (and therefore survive a zero-session gap
    /// until either a relaunched engine re-admits them or `StorageServer` reclaim withdraws the
    /// segments).
    fn retained_dual_immutable_of(&self, client: ClientId) -> Vec<u8>
        requires
            self.inv(),
    {
        let mut retained_ro: Vec<u8> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            if self.workload.groups.key_at(gi).0 == client {
                let grp = self.workload.groups.val_at(gi);
                let mut ci: usize = 0;
                while ci < grp.regions.len()
                    invariant
                        self.inv(),
                        0 <= ci <= grp.regions@.len(),
                    decreases grp.regions@.len() - ci,
                {
                    let regs = &grp.regions[ci];
                    if regs.len() == 2 && regs[0] != regs[1] {
                        let rw = regs[0];
                        let ro = regs[1];
                        if (rw as usize) < self.topology.regions.len()
                            && (ro as usize) < self.topology.regions.len()
                            && medium_eq(self.topology.regions[rw as usize].tier, Medium::Device)
                            && medium_eq(self.topology.regions[ro as usize].tier, Medium::Device)
                            && self.region_has_segments(ro)
                            && !contains_u8(retained_ro.as_slice(), ro)
                        {
                            retained_ro.push(ro);
                        }
                    }
                    ci = ci + 1;
                }
            }
            gi = gi + 1;
        }
        retained_ro
    }

    /// Ends a session: closes it and closes every device region it named that no other open
    /// session names, except dual-arena `ImmutableArena` (`kv_ro`) regions backed by retained
    /// segments (preserving their published cached blocks across a sole-engine hard-fault
    /// relaunch; epoch-private `kv_rw` closes and retires immediately while `close_region`
    /// preserves blocks already published to `kv_ro`).
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn end(&mut self, client: ClientId)
        requires
            old(self).inv(),
            old(self).closing_idle(),
        ensures
            final(self).closing_idle(),
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs_of_others(*old(self), *final(self), client),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.end_budgeted(client, usize::MAX);
    }

    /// Bounded variant of [`Self::end`]: closes `client` and immediately marks every unshared
    /// non-retained device region (and private dual-arena `kv_rw`) closed so its blocks become
    /// invisible to foreground lookups and its free units return to quota at once, then evicts at
    /// most `budget` entries inline across all closing regions (`usize::MAX` runs synchronously;
    /// smaller budgets drain remaining blocks across [`Self::step_maintenance`] turns).
    pub(crate) fn end_budgeted(&mut self, client: ClientId, budget: usize)
        requires
            old(self).inv(),
            old(self).closing_idle(),
        ensures
            final(self).closing_idle(),
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs_of_others(*old(self), *final(self), client),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            !final(self).topology.sessions.dom_spec().contains(client),
            !super::client_is_placing(final(self).paging.placing, client),
    {
        let named = self.named(client);
        let retained_ro = self.retained_dual_immutable_of(client);
        let dual_rw = if budget < usize::MAX {
            self.dual_mutable_regions_for_client(client)
        } else {
            Vec::new()
        };
        // The session's reservations end with it: their units return to every other store.
        self.end_reservations_of(client, None);
        self.close_inner(client, budget == usize::MAX);
        let ghost closed = *self;
        let still = self.named_by_sessions();
        let mut rem_budget = budget;
        let mut i: usize = 0;
        while i < named.len()
            invariant
                self.inv(),
                super::keeps_held(*old(self), *self),
                super::keeps_outputs_of_others(*old(self), closed, client),
                super::keeps_outputs(closed, *self),
                closed.closing_idle(),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                !self.topology.sessions.dom_spec().contains(client),
                !super::client_is_placing(self.paging.placing, client),
                0 <= i <= named@.len(),
            decreases named@.len() - i,
        {
            let region = named[i];
            if !contains_u8(still.as_slice(), region)
                && (region as usize) < self.topology.regions.len()
                && medium_eq(self.topology.regions[region as usize].tier, Medium::Device)
            {
                if contains_u8(retained_ro.as_slice(), region) {
                    // Retain `kv_ro` open while its segments stay backed by `StorageServer`.
                } else {
                    let used = self.close_region_budgeted(region, rem_budget);
                    if rem_budget < usize::MAX {
                        rem_budget = rem_budget - used;
                    }
                }
            }
            i = i + 1;
        }
        let mut d: usize = 0;
        while d < dual_rw.len()
            invariant
                self.inv(),
                super::keeps_held(*old(self), *self),
                super::keeps_outputs_of_others(*old(self), closed, client),
                super::keeps_outputs(closed, *self),
                closed.closing_idle(),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                !self.topology.sessions.dom_spec().contains(client),
                !super::client_is_placing(self.paging.placing, client),
                0 <= d <= dual_rw@.len(),
            decreases dual_rw@.len() - d,
        {
            let region = dual_rw[d];
            if !contains_u8(named.as_slice(), region)
                && !contains_u8(still.as_slice(), region)
                && (region as usize) < self.topology.regions.len()
            {
                let used = self.close_region_budgeted(region, rem_budget);
                if rem_budget < usize::MAX {
                    rem_budget = rem_budget - used;
                }
            }
            d = d + 1;
        }
        let ghost pre_ret = *self;
        // The pages the session's end gave up that no step reads return with it.
        self.return_due();
        proof {
            super::lemma_reclaim_frame_closed_placing(pre_ret, *self);
        }
    }

    /// Closes a session (A7, R9).
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn close(&mut self, client: ClientId)
        requires
            old(self).inv(),
            old(self).closing_idle(),
        ensures
            final(self).closing_idle(),
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs_of_others(*old(self), *final(self), client),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            !final(self).topology.sessions.dom_spec().contains(client),
            !super::client_is_placing(final(self).paging.placing, client),
    {
        self.close_inner(client, true);
    }

    /// Shared session-close implementation: when `sync_evict` is `true`, evicts epoch-private
    /// `kv_rw` and trial copies synchronously; when `false` (called from [`Self::end_budgeted`]),
    /// leaves `kv_rw` eviction to bounded [`Self::close_region_budgeted`] and enqueues any trial
    /// sweep in bounded maintenance.
    fn close_inner(&mut self, client: ClientId, sync_evict: bool)
        requires
            old(self).inv(),
            old(self).closing_idle(),
        ensures
            final(self).closing_idle(),
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs_of_others(*old(self), *final(self), client),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            !final(self).topology.sessions.dom_spec().contains(client),
            !super::client_is_placing(final(self).paging.placing, client),
    {
        let mut mine: Vec<((u32, u16), u64)> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.workload.copies.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.copies == old(self).workload.copies,
                0 <= ci <= self.workload.copies.keys_spec().len(),
                forall|a: int| 0 <= a < ci && (#[trigger] self.workload.copies.keys_spec()[a]).0.0 == client
                    ==> mine@.contains((self.workload.copies.keys_spec()[a].0, self.workload.copies.keys_spec()[a].1.0)),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            let (q, rid) = *self.workload.copies.key_at(ci);
            if q.0 == client {
                proof {
                    crate::collections::lemma_seq_push_contains(mine@, (q, rid.0));
                }
                mine.push((q, rid.0));
            }
            ci = ci + 1;
        }
        proof {
            assert forall|task: (QueueId, crate::storage::RequestId)|
                #[trigger] self.workload.copies.dom_spec().contains(task) && task.0.0 == client
                implies mine@.contains((task.0, task.1.0))
            by {
                let a = choose|a: int|
                    0 <= a < self.workload.copies.keys_spec().len() && self.workload.copies.keys_spec()[a] == task;
                assert(self.workload.copies.keys_spec()[a].0.0 == client);
            };
        }
        sort_task_keys(&mut mine);
        let mut mi: usize = 0;
        while mi < mine.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.paging.placing == old(self).paging.placing,
                self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                forall|t: (QueueId, crate::storage::RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                    old(self).workload.copies.dom_spec().contains(t)
                    && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                ),
                forall|task: (QueueId, crate::storage::RequestId)|
                    #[trigger] old(self).workload.copies.dom_spec().contains(task) && task.0.0 == client
                    ==> mine@.contains((task.0, task.1.0)),
                0 <= mi <= mine@.len(),
                forall|m: int|
                    0 <= m < mi
                        && self.workload.copies.dom_spec().contains((#[trigger] mine@[m].0, crate::storage::RequestId(mine@[m].1)))
                    ==> !super::task_is_placing(
                        old(self).paging.placing,
                        (mine@[m].0, crate::storage::RequestId(mine@[m].1)),
                    ),
                forall|m: int, j: int|
                    #![trigger mine@[m], self.workload.copies.map_view()[(mine@[m].0, crate::storage::RequestId(mine@[m].1))]@[j]]
                    0 <= m < mi
                        && self.workload.copies.dom_spec().contains((mine@[m].0, crate::storage::RequestId(mine@[m].1)))
                        && 0 <= j < self.workload.copies.map_view()[(mine@[m].0, crate::storage::RequestId(mine@[m].1))]@.len()
                    ==> !super::is_worker_copy(
                        self.workload.copies.map_view()[(mine@[m].0, crate::storage::RequestId(mine@[m].1))]@[j],
                    ),
            decreases mine@.len() - mi,
        {
            let task = (mine[mi].0, crate::storage::RequestId(mine[mi].1));
            let is_import = self.handoffs.imports_find(task).is_some();
            // A task still waiting for allocator page placement in `paging.placing` has never
            // entered `outbox.started`, so no external executor knows about it or will report
            // `Ended`. Because `close_ledgers` drops all of `client`'s `placing` entries below,
            // leaving such a task in `workload.copies` would pin its blocks and block quiescence
            // forever. Settle it immediately alongside worker-run tasks.
            let unstarted_placing = self.waits_placing(task);
            let run_by_worker = if is_import {
                false
            } else {
                match self.workload.copies_find(task) {
                    Some(cidx) => {
                        proof {
                            self.workload.copies.lemma_map_view_at(cidx as int);
                        }
                        let list = self.workload.copies.val_at(cidx);
                        let mut all_none = true;
                        let mut k: usize = 0;
                        while k < list.len()
                            invariant
                                0 <= k <= list@.len(),
                                all_none ==> forall|z: int| 0 <= z < k ==> (#[trigger] list@[z]).deadline.is_none(),
                                !all_none ==> exists|z: int| 0 <= z < list@.len() && list@[z].deadline.is_some(),
                            decreases list@.len() - k,
                        {
                            if list[k].deadline.is_some() {
                                all_none = false;
                                break;
                            }
                            k = k + 1;
                        }
                        all_none
                    }
                    None => false,
                }
            };
            if run_by_worker || unstarted_placing {
                let ghost pre_fin = *self;
                let _ = self.finished(task.0, task.1, false);
                if unstarted_placing {
                    let ghost after_fin = *self;
                    let _ = self.imports_remove(task);
                    let ghost after_imp = *self;
                    let _ = self.responses_remove(task);
                    let ghost after_resp = *self;
                    let _ = self.traces_remove(task);
                    proof {
                        super::lemma_keeps_outputs_trans(pre_fin, after_fin, after_imp);
                        super::lemma_keeps_outputs_trans(pre_fin, after_imp, after_resp);
                        super::lemma_keeps_outputs_trans(pre_fin, after_resp, *self);
                    }
                }
            } else if self.responses_remove(task).is_some() {
                self.outbox.stopped.push_back(task);
            }
            proof {
                assert(self.workload.copies.dom_spec().contains(task)
                    ==> !super::task_is_placing(old(self).paging.placing, task));
                assert forall|j: int|
                    self.workload.copies.dom_spec().contains(task)
                        && 0 <= j < (#[trigger] self.workload.copies.map_view()[task])@.len()
                implies !super::is_worker_copy(self.workload.copies.map_view()[task]@[j]) by {
                    if super::is_worker_copy(self.workload.copies.map_view()[task]@[j]) {
                        assert(!run_by_worker);
                        assert(!self.handoffs.imports.dom_spec().contains(task));
                        assert(forall|z: int| 0 <= z < self.workload.copies.map_view()[task]@.len()
                            ==> (#[trigger] self.workload.copies.map_view()[task]@[z]).deadline.is_none());
                    }
                };
                assert((mine@[mi as int].0, crate::storage::RequestId(mine@[mi as int].1)) == task);
            }
            mi = mi + 1;
        }
        proof {
            assert forall|task: (QueueId, crate::storage::RequestId)|
                #[trigger] self.workload.copies.dom_spec().contains(task) && task.0.0 == client
            implies !super::task_is_placing(old(self).paging.placing, task) by {
                assert(old(self).workload.copies.dom_spec().contains(task));
                assert(mine@.contains((task.0, task.1.0)));
                let m = choose|m: int| 0 <= m < mine@.len() && mine@[m] == (task.0, task.1.0);
                assert((mine@[m].0, crate::storage::RequestId(mine@[m].1)) == task);
            };
            assert forall|task: (QueueId, crate::storage::RequestId), j: int|
                #![trigger self.workload.copies.map_view()[task]@[j]]
                self.workload.copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= j < self.workload.copies.map_view()[task]@.len()
            implies !super::is_worker_copy(self.workload.copies.map_view()[task]@[j]) by {
                assert(old(self).workload.copies.dom_spec().contains(task));
                assert(mine@.contains((task.0, task.1.0)));
                let m = choose|m: int| 0 <= m < mine@.len() && mine@[m] == (task.0, task.1.0);
                assert((mine@[m].0, crate::storage::RequestId(mine@[m].1)) == task);
                assert(!super::is_worker_copy(
                    self.workload.copies.map_view()[(mine@[m].0, crate::storage::RequestId(mine@[m].1))]@[j],
                ));
            };
        }

        let mut group_ids: Vec<GroupId> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                forall|a: int| 0 <= a < gi && (#[trigger] self.workload.groups.keys_spec()[a]).0 == client
                    ==> group_ids@.contains(self.workload.groups.keys_spec()[a].1),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            if self.workload.groups.key_at(gi).0 == client {
                proof {
                    crate::collections::lemma_seq_push_contains(group_ids@, self.workload.groups.keys_spec()[gi as int].1);
                }
                group_ids.push(self.workload.groups.key_at(gi).1);
            }
            gi = gi + 1;
        }
        let ghost pre_closing = *self;
        proof {
            assert forall|g: GroupId| #[trigger] self.workload.groups.dom_spec().contains((client, g))
                implies group_ids@.contains(g)
            by {
                let a = choose|a: int|
                    0 <= a < self.workload.groups.keys_spec().len() && self.workload.groups.keys_spec()[a] == (client, g);
                assert(self.workload.groups.keys_spec()[a].0 == client);
            };
            self._ghost_closing = Ghost(Some(client));
        }
        let ghost pre_gj = *self;
        let mut gj: usize = 0;
        while gj < group_ids.len()
            invariant
                self._ghost_closing@ == Some(client),
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(pre_gj, *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.copies == pre_gj.workload.copies,
                self.workload.groups.dom_spec().subset_of(pre_gj.workload.groups.dom_spec()),
                forall|g: GroupId| #[trigger] pre_gj.workload.groups.dom_spec().contains((client, g))
                    ==> group_ids@.contains(g),
                forall|m: int| 0 <= m < gj ==> !self.workload.groups.dom_spec().contains((client, group_ids@[m])),
                0 <= gj <= group_ids@.len(),
            decreases group_ids@.len() - gj,
        {
            let ghost pre_rm = *self;
            if let Some(mut found) = self.groups_remove(client, group_ids[gj]) {
                let ghost orig_def = found.deferred@;
                super::util::vec_reverse(&mut found.deferred);
                proof {
                    lemma_deferred_refs_reverse(orig_def, found.deferred@);
                    lemma_deferred_commit_refs_reverse(orig_def, found.deferred@);
                    assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                        <= held_at(old(self)._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b)
                        <= held_at(old(self)._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            b,
                        ));
                    };
                }
                while found.deferred.len() > 0
                    invariant
                        self.inv(),
                        held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                        super::keeps_outputs(pre_gj, *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.copies == pre_gj.workload.copies,
                        self.workload.groups.dom_spec() =~= pre_rm.workload.groups.dom_spec().remove((client, group_ids@[gj as int])),
                        forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                            <= held_at(old(self)._ghost_held@, b),
                        forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b)
                            <= held_at(old(self)._ghost_held@, b),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(old(self)._ghost_held@, b)
                                + seq_sum(found.deferred@, f_deferred_pair_refs(b)),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b)
                            == held_at(old(self)._ghost_commit@, b)
                                + seq_sum(found.deferred@, f_deferred_pair_commit_refs(b)),
                    decreases found.deferred@.len(),
                {
                    let ghost pre_def = found.deferred@;
                    if let Some((_, work)) = found.deferred.pop() {
                        proof {
                            assert(pre_def.drop_last() =~= found.deferred@);
                            assert(pre_def.last().1 == work);
                            assert forall|b: BlockId|
                                seq_sum(found.deferred@, f_deferred_pair_commit_refs(b))
                                    <= seq_sum(found.deferred@, f_deferred_pair_refs(b))
                            by {
                                lemma_seq_sum_le(
                                    found.deferred@,
                                    f_deferred_pair_commit_refs(b),
                                    f_deferred_pair_refs(b),
                                );
                            };
                        }
                        self.drop_deferred(work);
                    }
                }
            }
            gj = gj + 1;
        }
        proof {
            assert forall|g: GroupId| !self.workload.groups.dom_spec().contains((client, g)) by {
                if self.workload.groups.dom_spec().contains((client, g)) {
                    assert(pre_gj.workload.groups.dom_spec().contains((client, g)));
                    assert(group_ids@.contains(g));
                    let m = choose|m: int| 0 <= m < group_ids@.len() && group_ids@[m] == g;
                    assert(!self.workload.groups.dom_spec().contains((client, group_ids@[m])));
                }
            };
        }

        let mut owner_ids: Vec<crate::storage::OwnerId> = Vec::new();
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self._ghost_closing@ == Some(client),
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(pre_gj, *self),
                0 <= oi <= self.workload.owners.keys_spec().len(),
                forall|a: int| 0 <= a < oi && (#[trigger] self.workload.owners.keys_spec()[a]).0 == client
                    ==> owner_ids@.contains(self.workload.owners.keys_spec()[a].1),
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            if self.workload.owners.key_at(oi).0 == client {
                proof {
                    crate::collections::lemma_seq_push_contains(owner_ids@, self.workload.owners.keys_spec()[oi as int].1);
                }
                owner_ids.push(self.workload.owners.key_at(oi).1);
            }
            oi = oi + 1;
        }
        let ghost pre_oj = *self;
        proof {
            assert forall|o: crate::storage::OwnerId| #[trigger] self.workload.owners.dom_spec().contains((client, o))
                implies owner_ids@.contains(o)
            by {
                let a = choose|a: int|
                    0 <= a < self.workload.owners.keys_spec().len() && self.workload.owners.keys_spec()[a] == (client, o);
                assert(self.workload.owners.keys_spec()[a].0 == client);
            };
        }
        let mut oj: usize = 0;
        while oj < owner_ids.len()
            invariant
                self._ghost_closing@ == Some(client),
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(pre_gj, *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == pre_oj.workload.groups,
                self.workload.copies == pre_gj.workload.copies,
                self.workload.owners.dom_spec().subset_of(pre_oj.workload.owners.dom_spec()),
                forall|o: crate::storage::OwnerId| #[trigger] pre_oj.workload.owners.dom_spec().contains((client, o))
                    ==> owner_ids@.contains(o),
                forall|m: int| 0 <= m < oj ==> !self.workload.owners.dom_spec().contains((client, owner_ids@[m])),
                0 <= oj <= owner_ids@.len(),
            decreases owner_ids@.len() - oj,
        {
            let owner_id = owner_ids[oj];
            self.orphan(client, owner_id);
            let ghost pre_rm = *self;
            if let Some(found) = self.owners_remove(client, owner_id) {
                let blocks = self.disown_owner(found);
                let ghost after_rm = self._ghost_held@;
                proof {
                    assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                        <= held_at(old(self)._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b)
                        <= held_at(old(self)._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            b,
                        ));
                    };
                }
                let mut bi: usize = 0;
                while bi < blocks.len()
                    invariant
                        self.inv(),
                        held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                        held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                        super::keeps_outputs(pre_gj, *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.groups == pre_oj.workload.groups,
                        self.workload.copies == pre_gj.workload.copies,
                        self.workload.owners.dom_spec() =~= pre_rm.workload.owners.dom_spec().remove((client, owner_id)),
                        0 <= bi <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                            <= held_at(old(self)._ghost_held@, b),
                        forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b)
                            <= held_at(old(self)._ghost_held@, b),
                        forall|b: BlockId| #[trigger] held_at(after_rm, b)
                            == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi as int), b)
                            == held_at(after_rm, b),
                    decreases blocks@.len() - bi,
                {
                    proof {
                        assert(blocks@ =~= blocks@.subrange(0, bi as int) + blocks@.subrange(bi as int, blocks@.len() as int));
                        lemma_seq_sum_concat(
                            blocks@.subrange(0, bi as int),
                            blocks@.subrange(bi as int, blocks@.len() as int),
                            f_bid_count(blocks@[bi as int]),
                        );
                        lemma_bid_seq_count_suffix_step(blocks@, bi as int);
                        assert(held_at(self._ghost_held@, blocks@[bi as int]) >= 1);
                    }
                    self.reclaim(blocks[bi]);
                    proof {
                        assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                        assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                            == held_at(after_rm, b)
                        by {
                            lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                        };
                    }
                    bi = bi + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                }
            }
            oj = oj + 1;
        }
        proof {
            assert forall|o: crate::storage::OwnerId| !self.workload.owners.dom_spec().contains((client, o)) by {
                if self.workload.owners.dom_spec().contains((client, o)) {
                    assert(pre_oj.workload.owners.dom_spec().contains((client, o)));
                    assert(owner_ids@.contains(o));
                    let m = choose|m: int| 0 <= m < owner_ids@.len() && owner_ids@[m] == o;
                    assert(!self.workload.owners.dom_spec().contains((client, owner_ids@[m])));
                }
            };
            assert(super::keeps_outputs(pre_gj, *self));
            let ghost closed = *self;
            // The close is over: the pool is idle again, and its outputs extend the ones it had.
            self._ghost_closing = Ghost(None);
            assert(super::keeps_outputs(*old(self), *self)) by {
                assert(super::keeps_outputs(*old(self), pre_closing));
                assert(super::keeps_outputs(pre_gj, closed));
            };
        }

        // The session's lends end with its owners, all gone now.
        proof {
            assert forall|o: (ClientId, crate::storage::OwnerId)| #[trigger] self.workload.owners.dom_spec().contains(o)
                implies o.0 != client
            by {
                if o.0 == client {
                    assert(!self.workload.owners.dom_spec().contains((client, o.1)));
                }
            };
        }
        self.lends_remove_client(client);
        let caps_before = self.snapshot_region_caps_for_peer(client);
        self.clear_imported_for_client(client);
        // The lends transferred to the session end with it: their records and borrows leave in
        // direct steps before the session does, and their blocks are reclaimed after it.
        let ghost entry_held = self._ghost_held@;
        let ghost entry_commit = self._ghost_commit@;
        let taken = self.take_transfers_to(client);
        self.sessions_remove(client);
        self.reclaim_taken(&taken, Ghost(entry_held), Ghost(entry_commit));
        self.mapped_remove_client(client);
        self.topology.open_admission(client);
        self.topology.disable_repoint(client);
        self.topology.disable_undone(client);
        self.notify_cap_lifted(&caps_before);
        if sync_evict {
            self.evict_dual_mutable_for_client(client);
        }
        self.close_ledgers(client, &group_ids);
        self.numbers_remove_client(client);
        self.close_follows_for_client(client);
        self.maintenance_remove_client(client);
        let ghost before = *self;
        self.outbox.remove_client_completions(client);
        proof {
            super::lemma_others_extend(
                old(self).outbox.completions.view(),
                before.outbox.completions.view(),
                client,
            );
        }
        let ghost dropped = *self;
        self.classes_remove(client);
        let ghost pre_sweep = *self;
        if sync_evict {
            self.sweep();
            proof {
                super::lemma_reclaim_frame_closed_placing(pre_sweep, *self);
            }
        } else {
            self.enqueue_rollback_sweep(0);
        }
        let ghost pre_settle = *self;
        self.settle();
        proof {
            assert(super::keeps_outputs(dropped, *self));
            assert(!pre_settle.topology.sessions.dom_spec().contains(client));
            assert(!super::client_is_placing(pre_settle.paging.placing, client));
        }
    }

    /// Clears trial maker `Some(epoch)` on cache entry at index `i`, appending promoted device
    /// blocks to `promoted`. Shared by [`Self::commit_update`] and bounded
    /// [`Self::commit_update_slice`].
    #[verifier::spinoff_prover]
    pub(crate) fn commit_update_entry(
        &mut self,
        i: usize,
        epoch: u64,
        promoted: &mut Vec<(BlockId, u8)>,
    )
        requires
            old(self).inv(),
            i < old(self).store.cache.keys_spec().len(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.trial == old(self).topology.trial,
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).workload.copies == old(self).workload.copies,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache.keys_spec() == old(self).store.cache.keys_spec(),
            final(self).store.cache.vals_spec().len() == old(self).store.cache.vals_spec().len(),
            forall|c: int|
                0 <= c < final(self).store.cache.vals_spec().len() && c != i as int
                    ==> #[trigger] final(self).store.cache.vals_spec()[c] == old(self).store.cache.vals_spec()[c],
            {
                let e = final(self).store.cache.vals_spec()[i as int];
                &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                &&& match e.host {
                    Some((_, m, _)) => m != Some(epoch),
                    None => true,
                }
            },
    {
        let ghost pre_cache = self.store.cache.vals_spec();
        let ghost pre_map = self.store.cache.map_view();
        let ghost pre_entry = pre_cache[i as int];
        let ghost pre_tk = self.store.trial_keys;
        let key = *self.store.cache.key_at(i);
        let mut entry = super::Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.store.cache.swap_val(i, &mut entry);
        let ghost orig_dev = entry.device@;
        let dlen = entry.device.len();
        let mut d: usize = 0;
        while d < dlen
            invariant
                dlen == entry.device@.len(),
                dlen == orig_dev.len(),
                0 <= d <= dlen,
                forall|q: int| 0 <= q < dlen ==> (#[trigger] entry.device@[q]).0 == orig_dev[q].0,
                forall|q: int| 0 <= q < d ==> (#[trigger] entry.device@[q]).1 != Some(epoch),
                forall|q: int| 0 <= q < dlen
                    ==> #[trigger] entry.device@[q] == orig_dev[q] || entry.device@[q].1 is None,
            decreases dlen - d,
        {
            if entry.device[d].1 == Some(epoch) {
                let bid = entry.device[d].0;
                entry.device.set(d, (bid, None));
                promoted.push((bid, entry.class));
            }
            d = d + 1;
        }
        if let Some((hid, maker, enc)) = entry.host {
            if maker == Some(epoch) {
                entry.host = Some((hid, None, enc));
            }
        }
        let keep_trial = super::blocks::BlockStore::entry_has_trial_exec(&entry);
        let ghost new_entry = entry;
        self.store.cache.swap_val(i, &mut entry);
        if !keep_trial {
            proof {
                reveal(super::trial_keys_wf);
            }
            let _ = self.store.trial_keys.remove(&key);
        }
        proof {
            self.store.cache.lemma_wf_lens();
            self.store.cache.lemma_map_view_at(i as int);
            assert(pre_map.dom().contains(key));
            assert(pre_map[key] == pre_entry);
            assert(self.store.cache.map_view() =~= pre_map.insert(key, new_entry));
            reveal(super::trial_keys_wf);
            if keep_trial {
                if exists|q: int| 0 <= q < new_entry.device@.len() && (#[trigger] new_entry.device@[q]).1 is Some {
                    let q = choose|q: int| 0 <= q < new_entry.device@.len() && (#[trigger] new_entry.device@[q]).1 is Some;
                    assert(new_entry.device@[q] == orig_dev[q]);
                    assert(pre_entry.device@[q] == orig_dev[q]);
                } else {
                    assert(new_entry.host == pre_entry.host);
                }
                assert(super::entry_has_trial(pre_entry));
            }
            super::lemma_trial_keys_wf_update_key(
                pre_map,
                self.store.cache.map_view(),
                pre_tk,
                self.store.trial_keys,
                key,
                new_entry,
            );
            super::lemma_extents_unheld_sound_cache_update(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                i as int,
            );
            assert forall|q: int| 0 <= q < new_entry.device@.len()
            implies (exists|d2: int| 0 <= d2 < pre_map[key].device@.len()
                    && pre_map[key].device@[d2] == #[trigger] new_entry.device@[q])
                || super::device_pins_visible(
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                    new_entry.device@[q],
                )
            by {
                if new_entry.device@[q] == orig_dev[q] {
                    assert(pre_map[key].device@[q] == new_entry.device@[q]);
                }
            };
            super::lemma_pins_visible_entry(
                self.workload.owners.map_view(),
                pre_map,
                self.topology.sessions.map_view(),
                key,
                new_entry,
            );
            assert(pre_entry.device@ == orig_dev);
            super::lemma_cache_entry_kept(pre_map, key, new_entry, None);
            super::lemma_fills_visible_cache(
                self.workload.copies.map_view(),
                pre_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                None,
            );
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    self._ghost_held@,
                    pre_cache,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert forall|q: int| 0 <= q < orig_dev.len() implies
                    f_device_refs(b)(new_entry.device@[q]) == f_device_refs(b)(orig_dev[q])
                by {};
                crate::collections::lemma_seq_sum_eq(new_entry.device@, orig_dev, f_device_refs(b));
                assert(entry_refs(new_entry, b) == entry_refs(pre_entry, b));
                assert(self.store.cache.vals_spec() =~= pre_cache.update(i as int, new_entry));
                lemma_seq_sum_update(pre_cache, i as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                assert forall|q: int| 0 <= q < orig_dev.len() implies
                    f_device_refs(b)(new_entry.device@[q]) == f_device_refs(b)(orig_dev[q])
                by {};
                crate::collections::lemma_seq_sum_eq(new_entry.device@, orig_dev, f_device_refs(b));
                assert(self.store.cache.vals_spec() =~= pre_cache.update(i as int, new_entry));
                lemma_seq_sum_update(pre_cache, i as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, i as int, new_entry, f_entry_host_refs(b));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        pre_cache,
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.store.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.store.cache.vals_spec()[ci]).device@;
                    &&& forall|d2: int| 0 <= d2 < dev.len() ==> {
                        let b2 = (#[trigger] dev[d2]).0;
                        (b2 as int) < self.store.blocks@.len()
                            && self.store.blocks@[b2 as int].is_some()
                            && self.store.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.store.blocks@[b2 as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.store.blocks@[b1 as int].unwrap().region_spec()
                                != self.store.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    if ci == i as int {
                        let dev = self.store.cache.vals_spec()[ci].device@;
                        assert(pre_cache[ci].device@ =~= orig_dev);
                        assert forall|d2: int| 0 <= d2 < dev.len() implies {
                            let b2 = (#[trigger] dev[d2]).0;
                            (b2 as int) < self.store.blocks@.len()
                                && self.store.blocks@[b2 as int].is_some()
                                && self.store.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                                && self.store.blocks@[b2 as int].unwrap().has_storage_spec()
                        } by {
                            assert(dev[d2].0 == orig_dev[d2].0);
                        };
                        assert forall|d1: int, d2: int|
                            #![trigger dev[d1], dev[d2]]
                            0 <= d1 < d2 < dev.len() implies {
                                let b1 = dev[d1].0;
                                let b2 = dev[d2].0;
                                self.store.blocks@[b1 as int].unwrap().region_spec()
                                    != self.store.blocks@[b2 as int].unwrap().region_spec()
                            }
                        by {
                            assert(dev[d1].0 == orig_dev[d1].0);
                            assert(dev[d2].0 == orig_dev[d2].0);
                        };
                    } else {
                        assert(self.store.cache.vals_spec()[ci] == pre_cache[ci]);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.workload.copies.vals_spec(), self.store.cache.vals_spec()));
        }
    }

    /// The update of an epoch on trial is committed: what the epoch made is visible to every epoch.
    pub(crate) fn commit_update(&mut self, epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).trial_cleared_spec(epoch),
            final(self).cache_clears_epoch_spec(epoch),
    {
        if let Some(tidx) = self.topology.trial.find(&epoch) {
            self.topology.trial.set_val(tidx, false);
        }
        let ghost pre_tk = self.store.trial_keys;
        proof {
            reveal(super::trial_keys_wf);
            self.store.cache.lemma_wf_lens();
            self.store.trial_keys.lemma_wf_lens();
        }
        // Snapshot only the trial-indexed keys (O(|trial_keys|), O(1) when no trial entries exist).
        let tk_len = self.store.trial_keys.len();
        let mut keys: Vec<Key> = Vec::with_capacity(tk_len);
        let mut ti: usize = 0;
        while ti < tk_len
            invariant
                self.inv(),
                self.store.trial_keys == pre_tk,
                pre_tk.wf(),
                tk_len == pre_tk.keys_spec().len(),
                0 <= ti <= tk_len,
                keys@.len() == ti,
                forall|j: int| 0 <= j < ti ==> keys@[j] == pre_tk.keys_spec()[j],
            decreases tk_len - ti,
        {
            keys.push(*self.store.trial_keys.key_at(ti));
            ti = ti + 1;
        }
        proof {
            assert forall|k: Key| #[trigger] pre_tk.dom_spec().contains(k) implies keys@.contains(k) by {
                let j = choose|j: int| 0 <= j < pre_tk.keys_spec().len() && pre_tk.keys_spec()[j] == k;
                assert(keys@[j] == k);
            };
            assert forall|c: int|
                0 <= c < self.store.cache.keys_spec().len()
                    && !pre_tk.dom_spec().contains(self.store.cache.keys_spec()[c])
                implies {
                    let e = #[trigger] self.store.cache.vals_spec()[c];
                    &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                    &&& match e.host {
                        Some((_, m, _)) => m != Some(epoch),
                        None => true,
                    }
                }
            by {
                reveal(super::trial_keys_wf);
                self.store.cache.lemma_map_view_at(c);
                let k = self.store.cache.keys_spec()[c];
                assert(self.store.cache.dom_spec().contains(k));
                assert(!super::entry_has_trial(self.store.cache.map_view()[k]));
            };
        }
        let mut promoted: Vec<(BlockId, u8)> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.trial_cleared_spec(epoch),
                self.store.cache.keys_spec() == old(self).store.cache.keys_spec(),
                self.store.cache.keys_spec().len() == self.store.cache.vals_spec().len(),
                0 <= ki <= keys@.len(),
                forall|k: Key| #[trigger] pre_tk.dom_spec().contains(k) ==> keys@.contains(k),
                forall|c: int|
                    #![trigger self.store.cache.vals_spec()[c]]
                    0 <= c < self.store.cache.keys_spec().len()
                        && (!pre_tk.dom_spec().contains(self.store.cache.keys_spec()[c])
                            || keys@.subrange(0, ki as int).contains(self.store.cache.keys_spec()[c]))
                    ==> {
                        let e = self.store.cache.vals_spec()[c];
                        &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                        &&& match e.host {
                            Some((_, m, _)) => m != Some(epoch),
                            None => true,
                        }
                    },
            decreases keys@.len() - ki,
        {
            let key = keys[ki];
            let ghost pre_cache = self.store.cache.vals_spec();
            let cidx_opt = self.store.cache_find(&key);
            if let Some(cidx) = cidx_opt {
                self.commit_update_entry(cidx, epoch, &mut promoted);
            }
            proof {
                self.store.cache.lemma_wf_lens();
                self.store.cache.lemma_wf_facts();
                assert forall|c: int|
                    #![trigger self.store.cache.vals_spec()[c]]
                    0 <= c < self.store.cache.keys_spec().len()
                        && (!pre_tk.dom_spec().contains(self.store.cache.keys_spec()[c])
                            || keys@.subrange(0, (ki + 1) as int).contains(self.store.cache.keys_spec()[c]))
                    implies {
                        let e = self.store.cache.vals_spec()[c];
                        &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                        &&& match e.host {
                            Some((_, m, _)) => m != Some(epoch),
                            None => true,
                        }
                    }
                by {
                    let k_c = self.store.cache.keys_spec()[c];
                    if k_c == key {
                        assert(self.store.cache.dom_spec().contains(key));
                        assert(cidx_opt is Some);
                        let cidx = cidx_opt.unwrap();
                        assert(self.store.cache.keys_spec()[cidx as int] == key);
                        assert(cidx as int == c);
                    } else {
                        if keys@.subrange(0, (ki + 1) as int).contains(k_c) {
                            let m = choose|m: int| 0 <= m < (ki + 1) as int && keys@[m] == k_c;
                            assert(m < ki as int);
                            assert(keys@.subrange(0, ki as int)[m] == k_c);
                        }
                        assert(self.store.cache.vals_spec()[c] == pre_cache[c]);
                    }
                };
            }
            ki = ki + 1;
        }
        proof {
            assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
            assert forall|k: Key|
                #![trigger self.store.cache.map_view()[k]]
                self.store.cache.dom_spec().contains(k) implies {
                    let e = self.store.cache.map_view()[k];
                    &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                    &&& match e.host {
                        Some((_, m, _)) => m != Some(epoch),
                        None => true,
                    }
                }
            by {
                let idx = choose|idx: int|
                    0 <= idx < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[idx] == k;
                self.store.cache.lemma_map_view_at(idx);
                if pre_tk.dom_spec().contains(k) {
                    assert(keys@.contains(k));
                }
            };
        }
        let mut pi: usize = 0;
        while pi < promoted.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.trial_cleared_spec(epoch),
                self.cache_clears_epoch_spec(epoch),
                0 <= pi <= promoted@.len(),
            decreases promoted@.len() - pi,
        {
            let (bid, class) = promoted[pi];
            self.publish_block_if_dual(OwnerId(0), class, 0, bid);
            pi = pi + 1;
        }
    }

    /// The update of an epoch on trial is rolled back once its session is closed.
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn roll_back(&mut self, epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.roll_back_budgeted(epoch, usize::MAX);
    }
}

} // verus!

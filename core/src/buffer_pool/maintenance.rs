//! Unified bounded-step maintenance for [`super::BufferPool`].
//!
//! O(N) cache, imported-source, and batch-key operations (`Request::List`, shrinking
//! `Request::Resize`, batch `Request::Evict`, `commit_update`, `roll_back`, and region eviction)
//! all execute through one internal FIFO maintenance queue ([`BufferPool::active_maintenance`] +
//! [`BufferPool::pending_maintenance`]) with zero new public types.
//!
//! Every [`BufferPool::step_maintenance`] call processes at most `budget.max(1)` entries,
//! preserves `self.inv()` across every yield so high-priority online requests (`Take`, `Import`,
//! `Pin`, `Grow`, `Commit`, `Reply`, `Advance`) interleave freely, and emits completions and freed
//! pages through the standard output queues.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_at, seq_sum};
use crate::collections::FifoQueue;
use crate::key::Key;
use crate::storage::{Completion, GroupId, Groups, OwnerId, Request, RequestId};

use super::util::group_bit;
use super::{BlockId, BufferPool, ClientId, QueueId};
#[cfg(verus_keep_ghost)]
use super::{
    block_refs_ok_fields, f_bid_count, f_owner_shared_refs, held_eq, keeps_held, keeps_outputs,
    lemma_subcounts_from_principal_refs, regions_units_le,
};

verus! {

/// One queued or in-progress O(N) maintenance task held inside [`BufferPool`].
///
/// Holds no [`BlockId`] references (only IDs, keys, and scan indices), so it never participates
/// in reference-count balance or role exclusivity invariants.
pub(crate) enum Maintenance {
    /// Bounded eviction of tail cached/imported blocks before finishing a shrinking `Resize`.
    ShrinkResize {
        queue: QueueId,
        id: RequestId,
        arena: u32,
        bytes: u64,
        region: u8,
        imported: bool,
        index: usize,
    },
    /// Bounded `Request::List` scan across `self.cache`.
    List {
        queue: QueueId,
        id: RequestId,
        client: ClientId,
        groups: Vec<(GroupId, Groups)>,
        next_index: usize,
        listed: Vec<(Key, u8, u16, u8, Groups, Groups)>,
    },
    /// Bounded batch `Request::Evict { keys }`.
    Evict {
        queue: QueueId,
        id: RequestId,
        keys: Vec<Key>,
        next_index: usize,
        evicted: Vec<Key>,
    },
    /// Bounded cache/imported eviction for `region` (`whole_region` evicts both device and host
    /// copies in `region`; otherwise evicts paged blocks reaching past `(region, bytes)`).
    EvictRegion {
        region: u8,
        bytes: u64,
        whole_region: bool,
        imported: bool,
        index: usize,
    },
    /// Bounded sweep of unheld copies whose rolled-back trial epoch left `self.trial`.
    RollBackSweep { index: usize },
    /// Bounded promotion of trial epoch `epoch` cache entries plus dual-arena publish.
    CommitUpdate { epoch: u64, index: usize },
}

impl Maintenance {
    /// Whether this maintenance task belongs to closing session `client` and should be dropped
    /// when `client` closes.
    pub(crate) fn belongs_to_client(&self, client: ClientId) -> bool {
        match self {
            Maintenance::ShrinkResize { queue, .. } => queue.0 == client,
            Maintenance::List { queue, .. } => queue.0 == client,
            Maintenance::Evict { queue, .. } => queue.0 == client,
            Maintenance::EvictRegion { .. }
            | Maintenance::RollBackSweep { .. }
            | Maintenance::CommitUpdate { .. } => false,
        }
    }
}

impl BufferPool {
    /// Whether any bounded maintenance work is currently active or queued.
    pub fn has_pending_maintenance(&self) -> (res: bool)
        requires
            self.inv(),
    {
        proof {
            reveal(super::pending_maintenance_wf);
        }
        self.active_maintenance.is_some() || !self.pending_maintenance.is_empty()
    }

    /// Drops queued or active maintenance items belonging to closing session `client`.
    pub(crate) fn maintenance_remove_client(&mut self, client: ClientId)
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
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
    {
        if let Some(active) = self.active_maintenance.take() {
            if !active.belongs_to_client(client) {
                self.active_maintenance = Some(active);
            }
        }
        proof {
            reveal(super::pending_maintenance_wf);
        }
        let mut kept: FifoQueue<Maintenance> = FifoQueue::new();
        while !self.pending_maintenance.is_empty()
            invariant
                self.inv(),
                self.pending_maintenance.wf(),
                kept.wf(),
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
                self.sessions == old(self).sessions,
                self.imported_sources == old(self).imported_sources,
                self.imports == old(self).imports,
                self.blocks@ == old(self).blocks@,
            decreases self.pending_maintenance.view().len(),
        {
            if let Some(item) = self.pending_maintenance.pop_front() {
                if !item.belongs_to_client(client) {
                    kept.push_back(item);
                }
            }
            proof {
                reveal(super::pending_maintenance_wf);
            }
        }
        self.pending_maintenance = kept;
    }

    /// Collects `(group_id, group_bit)` for every group belonging to `client`.
    pub(crate) fn client_groups(&self, client: ClientId) -> Vec<(GroupId, Groups)>
        requires
            self.inv(),
    {
        let mut groups: Vec<(GroupId, Groups)> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            if self.groups.key_at(gi).0 == client {
                let g = self.groups.key_at(gi).1;
                groups.push((g, group_bit(g)));
            }
            gi = gi + 1;
        }
        groups
    }

    /// Evicts one key across every arena queue pair `queue` is authorized to evict from; returns
    /// whether at least one copy was evicted.
    pub(crate) fn evict_one(&mut self, queue: QueueId, key: &Key) -> bool
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let mut regions: Vec<u8> = Vec::new();
        if let Some(entry) = self.cache_get(key) {
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.inv(),
                    0 <= di <= entry.device@.len(),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                if self.evicts_block(queue, bid) {
                    regions.push(self.block_region(bid));
                }
                di = di + 1;
            }
        }
        let mut any = false;
        let mut ri: usize = 0;
        while ri < regions.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                0 <= ri <= regions@.len(),
            decreases regions@.len() - ri,
        {
            if self.evict_in(key, regions[ri]) {
                any = true;
            }
            ri = ri + 1;
        }
        any
    }

    /// Advances a `List` scan over `self.cache` by at most `budget` entries. Returns
    /// `(done, next_index, consumed)`.
    pub(crate) fn list_slice(
        &self,
        client: ClientId,
        groups: &Vec<(GroupId, Groups)>,
        start_index: usize,
        budget: usize,
        keys: &mut Vec<(Key, u8, u16, u8, Groups, Groups)>,
    ) -> (res: (bool, usize, usize))
        requires
            self.inv(),
        ensures
            res.2 <= budget,
    {
        let mut ci: usize = start_index;
        let mut consumed: usize = 0;
        while ci < self.cache.len() && consumed < budget
            invariant
                self.inv(),
                consumed <= budget,
            decreases budget - consumed,
        {
            let key = *self.cache.key_at(ci);
            let entry = self.cache.val_at(ci);
            let mut held: Groups = 0;
            let mut j: usize = 0;
            while j < groups.len()
                invariant
                    self.inv(),
                    0 <= j <= groups@.len(),
                decreases groups@.len() - j,
            {
                if self.usable(client, groups[j].0, entry.class, &key).is_some() {
                    held = held | groups[j].1;
                }
                j = j + 1;
            }
            let host_opt = match entry.host {
                Some((hid, maker, _)) if self.visible(maker, client) => Some(hid),
                _ => None,
            };
            let mut hosts: Groups = 0;
            if let Some(hid) = host_opt {
                let mut k: usize = 0;
                while k < groups.len()
                    invariant
                        self.inv(),
                        0 <= k <= groups@.len(),
                    decreases groups@.len() - k,
                {
                    if self.loadable(client, groups[k].0, entry.class, hid) {
                        hosts = hosts | groups[k].1;
                    }
                    k = k + 1;
                }
            }
            let t0: u8 = if held != 0 { 1 } else { 0 };
            let t1: u8 = if host_opt.is_some() { 2 } else { 0 };
            let t2: u8 = if entry.remote { 4 } else { 0 };
            let tiers: u8 = t0 | t1 | t2;
            if tiers != 0 {
                keys.push((key, entry.class, entry.tokens, tiers, held, hosts));
            }
            ci = ci + 1;
            consumed = consumed + 1;
        }
        (ci >= self.cache.len(), ci, consumed)
    }

    /// Bounded eviction slice over `self.cache` (then `self.imported_sources`) for `region`.
    ///
    /// - When `whole_region == true`: matches `close_region`'s exact host + device predicate on
    ///   `self.cache`, then evicts unheld `imported_sources` reaching past `(region, 0)`.
    /// - When `whole_region == false`: matches `evict_past(region, bytes)` on `self.cache` and
    ///   `self.imported_sources`.
    /// - Swap-remove safe: when evicting an entry shrinks the map, `index` stays put so the
    ///   swapped-in tail element is inspected on the very next step.
    /// - When `flush_due` is set and at least one entry was evicted, flushes `return_due()` while
    ///   shielding `unpublished` retries.
    ///
    /// Returns `(done, next_imported, next_index, consumed)`.
    #[verifier::spinoff_prover]
    pub(crate) fn evict_region_slice(
        &mut self,
        region: u8,
        bytes: u64,
        whole_region: bool,
        start_imported: bool,
        start_index: usize,
        budget: usize,
        flush_due: bool,
    ) -> (res: (bool, bool, usize, usize))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            !flush_due ==> final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            res.3 <= budget,
    {
        let mut imported = start_imported;
        let mut index = start_index;
        let mut consumed: usize = 0;
        let mut any_evicted = false;

        if !imported {
            while consumed < budget
                invariant
                    self.inv(),
                    held_eq(self.ghost_held@, old(self).ghost_held@),
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    regions_units_le(old(self).regions@, self.regions@),
                    consumed <= budget,
                decreases budget - consumed,
            {
                let len_before = self.cache.len();
                if index >= len_before {
                    imported = true;
                    index = 0;
                    break;
                }
                let key = *self.cache.key_at(index);
                let mut target_regions: Vec<u8> = Vec::new();
                {
                    let entry = self.cache.val_at(index);
                    if whole_region {
                        if let Some((hid, _, _)) = entry.host {
                            if self.block_region(hid) == region {
                                target_regions.push(region);
                            }
                        }
                    }
                    let mut d: usize = 0;
                    while d < entry.device.len()
                        invariant
                            self.inv(),
                            index < self.cache.keys_spec().len(),
                            entry == self.cache.vals_spec()[index as int],
                            0 <= d <= entry.device@.len(),
                        decreases entry.device@.len() - d,
                    {
                        let id = entry.device[d].0;
                        let blk_region = self.block_region(id);
                        let matched = if whole_region {
                            if self.block_paged(id) {
                                self.block_has_page_in(id, region as u32)
                                    || (blk_region == region
                                        && !self.block_published_elsewhere(id, region as u32))
                            } else {
                                blk_region == region
                            }
                        } else {
                            self.reaches_past(id, region as u32, bytes)
                        };
                        if matched {
                            target_regions.push(blk_region);
                        }
                        d = d + 1;
                    }
                }
                let mut r: usize = 0;
                while r < target_regions.len()
                    invariant
                        self.inv(),
                        held_eq(self.ghost_held@, old(self).ghost_held@),
                        self.ghost_priv@ == old(self).ghost_priv@,
                        self.ghost_commit@ == old(self).ghost_commit@,
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        regions_units_le(old(self).regions@, self.regions@),
                        0 <= r <= target_regions@.len(),
                    decreases target_regions@.len() - r,
                {
                    if self.evict_in(&key, target_regions[r]) {
                        any_evicted = true;
                    }
                    r = r + 1;
                }
                if self.cache.len() >= len_before {
                    index = index + 1;
                }
                consumed = consumed + 1;
            }
            if !imported && index >= self.cache.len() {
                imported = true;
                index = 0;
            }
        }

        if imported {
            while consumed < budget
                invariant
                    self.inv(),
                    held_eq(self.ghost_held@, old(self).ghost_held@),
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    regions_units_le(old(self).regions@, self.regions@),
                    consumed <= budget,
                decreases budget - consumed,
            {
                let len_before = self.imported_sources.len();
                if index >= len_before {
                    break;
                }
                let key = *self.imported_sources.key_at(index);
                let bid = *self.imported_sources.val_at(index);
                let imp_bytes = if whole_region { 0u64 } else { bytes };
                if self.block_refs(bid) == 1 && self.reaches_past(bid, region as u32, imp_bytes) {
                    proof {
                        self.imported_sources.lemma_wf_lens();
                        self.imported_sources.lemma_map_view_at(index as int);
                        lemma_seq_sum_at(
                            self.imported_sources.vals_spec(),
                            index as int,
                            f_bid_count(bid),
                        );
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        );
                        assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                        any_evicted = true;
                    }
                }
                if self.imported_sources.len() >= len_before {
                    index = index + 1;
                }
                consumed = consumed + 1;
            }
        }

        if flush_due && any_evicted {
            let saved = self.take_unpublished();
            self.return_due();
            self.restore_unpublished(saved);
        }

        let done = imported && index >= self.imported_sources.len();
        (done, imported, index, consumed)
    }

    /// Bounded sweep of unheld copies whose trial epoch was removed from `self.trial`.
    /// Returns `(done, next_index, consumed, any_evicted)`.
    pub(crate) fn sweep_slice(
        &mut self,
        start_index: usize,
        budget: usize,
    ) -> (res: (bool, usize, usize, bool))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            res.2 <= budget,
    {
        let mut index = start_index;
        let mut consumed: usize = 0;
        let mut any_evicted = false;
        while consumed < budget
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                consumed <= budget,
            decreases budget - consumed,
        {
            let len_before = self.cache.len();
            if index >= len_before {
                break;
            }
            let key = *self.cache.key_at(index);
            let mut regions: Vec<u8> = Vec::new();
            {
                let entry = self.cache.val_at(index);
                let mut di: usize = 0;
                while di < entry.device.len()
                    invariant
                        self.inv(),
                        index < self.cache.keys_spec().len(),
                        entry == self.cache.vals_spec()[index as int],
                        0 <= di <= entry.device@.len(),
                    decreases entry.device@.len() - di,
                {
                    let (bid, maker) = entry.device[di];
                    if let Some(ep) = maker {
                        if self.trial_find(ep).is_none() {
                            regions.push(self.block_region(bid));
                        }
                    }
                    di = di + 1;
                }
                if let Some((hid, Some(ep), _)) = entry.host {
                    if self.trial_find(ep).is_none() {
                        regions.push(self.block_region(hid));
                    }
                }
            }
            let mut r: usize = 0;
            while r < regions.len()
                invariant
                    self.inv(),
                    held_eq(self.ghost_held@, old(self).ghost_held@),
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    0 <= r <= regions@.len(),
                decreases regions@.len() - r,
            {
                if self.evict_in(&key, regions[r]) {
                    any_evicted = true;
                }
                r = r + 1;
            }
            if self.cache.len() >= len_before {
                index = index + 1;
            }
            consumed = consumed + 1;
        }
        (index >= self.cache.len(), index, consumed, any_evicted)
    }

    /// Bounded promotion of trial epoch `epoch` cache entries plus dual-arena publish.
    /// Returns `(done, next_index, consumed)`.
    pub(crate) fn commit_update_slice(
        &mut self,
        epoch: u64,
        start_index: usize,
        budget: usize,
    ) -> (res: (bool, usize, usize))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            res.2 <= budget,
    {
        let mut index = start_index;
        let mut consumed: usize = 0;
        let mut promoted: Vec<(BlockId, u8)> = Vec::new();
        while index < self.cache.len() && consumed < budget
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                consumed <= budget,
            decreases budget - consumed,
        {
            self.commit_update_entry(index, epoch, &mut promoted);
            index = index + 1;
            consumed = consumed + 1;
        }
        let mut pi: usize = 0;
        while pi < promoted.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= pi <= promoted@.len(),
            decreases promoted@.len() - pi,
        {
            let (bid, class) = promoted[pi];
            self.publish_block_if_dual(OwnerId(0), class, 0, bid);
            pi = pi + 1;
        }
        (index >= self.cache.len(), index, consumed)
    }

    /// O(1) check whether `Request::Resize { arena, bytes }` is a ledger-owned shrink owned by
    /// `queue` whose tail eviction should run through bounded maintenance.
    fn resize_shrink_region(&self, queue: QueueId, arena: u32, bytes: u64) -> Option<u8>
        requires
            self.inv(),
    {
        if arena > 255 || (arena as usize) >= self.regions.len() {
            return None;
        }
        let region = arena as u8;
        let part = self.regions[region as usize].part_bytes;
        if part == 0 || bytes % part != 0 || bytes / part > u32::MAX as u64 {
            return None;
        }
        let wanted = (bytes / part) as u32;
        let now = self.regions[region as usize].units();
        if wanted >= now {
            return None;
        }
        let lidx = match self.arena_ledger(region) {
            Some(i) => i,
            None => return None,
        };
        let lessee = self.ledgers.val_at(lidx).lessee();
        if lessee.0 != queue.0 || lessee.1 != queue.1 {
            return None;
        }
        Some(region)
    }

    /// Advances one [`Maintenance`] item by at most `budget` entries. Returns `(remaining_item,
    /// consumed)`.
    fn step_one_maintenance(
        &mut self,
        item: Maintenance,
        budget: usize,
    ) -> (res: (Option<Maintenance>, usize))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            res.1 <= budget,
    {
        match item {
            Maintenance::ShrinkResize {
                queue,
                id,
                arena,
                bytes,
                region,
                imported,
                index,
            } => {
                if self.sessions_find(queue.0).is_none() {
                    return (None, 0);
                }
                let (done, next_imported, next_index, consumed) =
                    self.evict_region_slice(region, bytes, false, imported, index, budget, true);
                if done {
                    let result = self.resize_inner(queue, id, arena, bytes, false);
                    match result {
                        Ok(Some(completion)) => self.complete(queue, id, completion),
                        Ok(None) => {}
                        Err(cause) => self.complete(queue, id, Completion::Refused { cause }),
                    }
                    self.settle();
                    (None, consumed)
                } else {
                    (
                        Some(Maintenance::ShrinkResize {
                            queue,
                            id,
                            arena,
                            bytes,
                            region,
                            imported: next_imported,
                            index: next_index,
                        }),
                        consumed,
                    )
                }
            }
            Maintenance::List {
                queue,
                id,
                client,
                groups,
                next_index,
                mut listed,
            } => {
                if self.sessions_find(queue.0).is_none() {
                    return (None, 0);
                }
                let (done, next_i, consumed) =
                    self.list_slice(client, &groups, next_index, budget, &mut listed);
                if done {
                    self.complete(queue, id, Completion::Listing { keys: listed });
                    self.settle();
                    (None, consumed)
                } else {
                    (
                        Some(Maintenance::List {
                            queue,
                            id,
                            client,
                            groups,
                            next_index: next_i,
                            listed,
                        }),
                        consumed,
                    )
                }
            }
            Maintenance::Evict {
                queue,
                id,
                keys,
                mut next_index,
                mut evicted,
            } => {
                if self.sessions_find(queue.0).is_none() {
                    return (None, 0);
                }
                let mut consumed: usize = 0;
                let mut any = false;
                while next_index < keys.len() && consumed < budget
                    invariant
                        self.inv(),
                        held_eq(self.ghost_held@, old(self).ghost_held@),
                        self.ghost_priv@ == old(self).ghost_priv@,
                        self.ghost_commit@ == old(self).ghost_commit@,
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let key = keys[next_index];
                    if self.evict_one(queue, &key) {
                        evicted.push(key);
                        any = true;
                    }
                    next_index = next_index + 1;
                    consumed = consumed + 1;
                }
                if next_index >= keys.len() {
                    self.complete(queue, id, Completion::Evicted { keys: evicted });
                    self.settle();
                    (None, consumed)
                } else {
                    if any {
                        self.settle();
                    }
                    (
                        Some(Maintenance::Evict {
                            queue,
                            id,
                            keys,
                            next_index,
                            evicted,
                        }),
                        consumed,
                    )
                }
            }
            Maintenance::EvictRegion {
                region,
                bytes,
                whole_region,
                imported,
                index,
            } => {
                let (done, next_imported, next_index, consumed) = self.evict_region_slice(
                    region,
                    bytes,
                    whole_region,
                    imported,
                    index,
                    budget,
                    true,
                );
                if done {
                    (None, consumed)
                } else {
                    (
                        Some(Maintenance::EvictRegion {
                            region,
                            bytes,
                            whole_region,
                            imported: next_imported,
                            index: next_index,
                        }),
                        consumed,
                    )
                }
            }
            Maintenance::RollBackSweep { index } => {
                let (done, next_index, consumed, any_evicted) = self.sweep_slice(index, budget);
                if done || any_evicted {
                    self.return_due();
                }
                if done {
                    (None, consumed)
                } else {
                    (Some(Maintenance::RollBackSweep { index: next_index }), consumed)
                }
            }
            Maintenance::CommitUpdate { epoch, index } => {
                let (done, next_index, consumed) = self.commit_update_slice(epoch, index, budget);
                if done {
                    (None, consumed)
                } else {
                    (
                        Some(Maintenance::CommitUpdate {
                            epoch,
                            index: next_index,
                        }),
                        consumed,
                    )
                }
            }
        }
    }

    /// Runs `item` inline up to `budget` entries (when `budget > 0`) and queues any remainder in
    /// `self.pending_maintenance`.
    fn run_or_enqueue_maintenance(&mut self, item: Maintenance, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        proof {
            reveal(super::pending_maintenance_wf);
        }
        if budget == 0 {
            self.pending_maintenance.push_back(item);
            return;
        }
        let (rem, _consumed) = self.step_one_maintenance(item, budget);
        if let Some(pending) = rem {
            self.pending_maintenance.push_back(pending);
        }
    }

    /// Advances queued internal maintenance work (`List`, shrinking `Resize`, batch `Evict`,
    /// `CommitUpdate`, `RollBack`, `EvictRegion`) by at most `budget.max(1)` entries.
    ///
    /// Preserves `self.inv()` across every call so high-priority online requests interleave
    /// freely; all completions and freed pages leave through `next_completion()` / `next_asked()`.
    /// Returns `true` iff more maintenance work remains queued.
    pub fn step_maintenance(&mut self, budget: usize) -> (more: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        // Hold the active slot and queue in locals while stepping so the termination measure
        // is directly visible without constraining every internal helper on queue identity.
        proof {
            reveal(super::pending_maintenance_wf);
        }
        let mut active = self.active_maintenance.take();
        let mut pending: FifoQueue<Maintenance> = FifoQueue::new();
        core::mem::swap(&mut self.pending_maintenance, &mut pending);

        let mut remaining: usize = if budget == 0 { 1 } else { budget };
        while remaining > 0
            invariant
                self.inv(),
                pending.wf(),
                keeps_held(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases
                remaining,
                (if active.is_some() { 1nat } else { 0nat }) + pending.view().len(),
        {
            let item = match active.take() {
                Some(a) => a,
                None => match pending.pop_front() {
                    Some(next) => next,
                    None => break,
                },
            };
            let (rem, consumed) = self.step_one_maintenance(item, remaining);
            match rem {
                Some(still) => {
                    active = Some(still);
                    break;
                }
                None => {
                    if consumed > 0 {
                        remaining = remaining - consumed;
                    }
                }
            }
        }
        // Append any items queued during stepping after the remaining previously-queued items.
        proof {
            reveal(super::pending_maintenance_wf);
        }
        while !self.pending_maintenance.is_empty()
            invariant
                self.inv(),
                self.pending_maintenance.wf(),
                pending.wf(),
                keeps_held(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases self.pending_maintenance.view().len(),
        {
            if let Some(extra) = self.pending_maintenance.pop_front() {
                pending.push_back(extra);
            }
            proof {
                reveal(super::pending_maintenance_wf);
            }
        }
        if let Some(new_active) = self.active_maintenance.take() {
            if active.is_none() {
                active = Some(new_active);
            } else {
                pending.push_back(new_active);
            }
        }
        self.active_maintenance = active;
        self.pending_maintenance = pending;
        self.has_pending_maintenance()
    }

    /// Submits a queue-pair request with bounded maintenance work `budget`.
    ///
    /// - Fast-path online requests always complete immediately in O(1).
    /// - O(N) maintenance requests (`Request::List`, ledger-owned shrinking `Request::Resize`,
    ///   batch `Request::Evict`) validate R1 request numbering in O(1) at call time, advance up
    ///   to `budget` entries inline (`0` = enqueue without scanning), and queue any remainder for
    ///   [`Self::step_maintenance`].
    pub fn take_budgeted(
        &mut self,
        queue: QueueId,
        id: RequestId,
        request: Request,
        budget: usize,
    )
        requires
            old(self).safe_inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Err(cause) = self.numbered(queue, id) {
            self.complete(queue, id, Completion::Refused { cause });
            self.settle();
            return;
        }
        match request {
            Request::List => {
                if self.cache.len() == 0 {
                    self.complete(queue, id, Completion::Listing { keys: Vec::new() });
                    self.settle();
                    return;
                }
                let groups = self.client_groups(queue.0);
                let item = Maintenance::List {
                    queue,
                    id,
                    client: queue.0,
                    groups,
                    next_index: 0,
                    listed: Vec::new(),
                };
                self.run_or_enqueue_maintenance(item, budget);
            }
            Request::Evict { keys } => {
                if keys.len() == 0 {
                    self.complete(queue, id, Completion::Evicted { keys: Vec::new() });
                    self.settle();
                    return;
                }
                let item = Maintenance::Evict {
                    queue,
                    id,
                    keys,
                    next_index: 0,
                    evicted: Vec::new(),
                };
                self.run_or_enqueue_maintenance(item, budget);
            }
            Request::Resize { arena, bytes } => {
                if let Some(region) = self.resize_shrink_region(queue, arena, bytes) {
                    let item = Maintenance::ShrinkResize {
                        queue,
                        id,
                        arena,
                        bytes,
                        region,
                        imported: false,
                        index: 0,
                    };
                    self.run_or_enqueue_maintenance(item, budget);
                } else {
                    let result = self.resize_inner(queue, id, arena, bytes, true);
                    match result {
                        Ok(Some(completion)) => self.complete(queue, id, completion),
                        Ok(None) => {}
                        Err(cause) => self.complete(queue, id, Completion::Refused { cause }),
                    }
                    self.settle();
                }
            }
            other => {
                let result = self.dispatch_online_request(queue, id, other);
                match result {
                    Ok(Some(completion)) => self.complete(queue, id, completion),
                    Ok(None) => {}
                    Err(cause) => self.complete(queue, id, Completion::Refused { cause }),
                }
                self.settle();
            }
        }
    }

    /// Commits trial epoch `epoch` in O(1) metadata time and advances cache promotion by up to
    /// `budget` entries (`0` = enqueue only; remainder finishes via [`Self::step_maintenance`]).
    pub fn commit_update_budgeted(&mut self, epoch: u64, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Some(tidx) = self.trial.find(&epoch) {
            self.trial.set_val(tidx, false);
        }
        if self.cache.len() == 0 {
            return;
        }
        let item = Maintenance::CommitUpdate { epoch, index: 0 };
        self.run_or_enqueue_maintenance(item, budget);
    }

    /// Rolls back trial epoch `epoch` in O(1) metadata time (when on trial with no open session)
    /// and advances its copy sweep by up to `budget` entries (`0` = enqueue only; remainder
    /// finishes via [`Self::step_maintenance`]).
    pub fn roll_back_budgeted(&mut self, epoch: u64, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let on_trial = match self.trial_find(epoch) {
            Some(idx) => *self.trial.val_at(idx),
            None => false,
        };
        if on_trial && self.session(epoch).is_none() {
            if let Some(idx) = self.trial_find(epoch) {
                proof {
                    self.trial.lemma_map_view_at(idx as int);
                }
                let ghost pre = *self;
                let _ = self.trial.remove_at(idx);
                proof {
                    assert forall|c: ClientId| #[trigger] self.sessions.map_view().dom().contains(c)
                        implies self.trial.map_view().dom().contains(self.sessions.map_view()[c])
                    by {
                        assert(pre.sessions.dom_spec().contains(c));
                        assert(pre.sessions.map_view()[c] != epoch);
                    };
                    assert(super::sessions_meta_wf(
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
            let item = Maintenance::RollBackSweep { index: 0 };
            self.run_or_enqueue_maintenance(item, budget);
        }
    }

    /// Evicts unheld cached/imported blocks in `region` past `bytes` (when `bytes == 0`, evicts
    /// both device and host copies in `region` for pre-drain before `retire_region`/`end`),
    /// advancing at most `budget` entries inline (`0` = enqueue only; remainder finishes via
    /// [`Self::step_maintenance`]).
    pub fn evict_region_budgeted(&mut self, region: u8, bytes: u64, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if (region as usize) >= self.regions.len() {
            return;
        }
        let whole_region = bytes == 0;
        let item = Maintenance::EvictRegion {
            region,
            bytes,
            whole_region,
            imported: false,
            index: 0,
        };
        self.run_or_enqueue_maintenance(item, budget);
    }
}

} // verus!

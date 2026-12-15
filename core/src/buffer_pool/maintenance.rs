//! Unified bounded-step maintenance for [`super::BufferPool`].
//!
//! O(N) cache, imported-source, and batch-key operations (`Request::List`, shrinking
//! `Request::SetTarget`, batch `Request::Evict`, `commit_update`, `roll_back`, and region eviction)
//! all execute through one internal FIFO maintenance queue ([`BufferPool::active_maintenance`] +
//! [`BufferPool::pending_maintenance`]) with zero new public types.
//!
//! Every [`BufferPool::step_maintenance`] call processes at most `budget.max(1)` entries,
//! preserves `self.inv()` across every yield so high-priority online requests (`Take`, `Import`,
//! `Pin`, `Grow`, `Commit`, `Reply`, `Advance`) interleave freely, and emits completions and freed
//! pages through the standard output queues.

use vstd::prelude::*;

use crate::collections::FifoQueue;
#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_at, seq_sum};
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
    /// Bounded reverse tail-leaf sweep for a shrinking `Request::SetTarget` (`queue: Some(_)`,
    /// `target_units: Some(_)`), an unnamed/closed-region background withdrawal (`queue: None`,
    /// `target_units: Some(_)`), or an eviction-only tail sweep (`queue: None`,
    /// `target_units: None`): walks arena leaves from tail to head via `upper_cursor` without
    /// pre-materializing candidate vectors and evicts unheld cached/imported blocks past
    /// `target_bytes`.
    ConvergeTarget {
        queue: Option<QueueId>,
        id: RequestId,
        arena: u32,
        region: u8,
        target_bytes: u64,
        target_units: Option<u32>,
        upper_cursor: Option<u64>,
    },
    /// Bounded `Request::List` scan across `self.store.cache`.
    List {
        queue: QueueId,
        id: RequestId,
        client: ClientId,
        groups: Vec<(GroupId, Groups)>,
        next_index: usize,
        listed: Vec<(Key, u8, u16, u8, Groups, Groups)>,
    },
    /// Bounded batch `Request::Evict { keys }`, or `Request::EvictHost { keys }` when `host`.
    Evict {
        queue: QueueId,
        id: RequestId,
        keys: Vec<Key>,
        host: bool,
        next_index: usize,
        evicted: Vec<Key>,
    },
    /// Bounded cursor-based eviction of a region without upfront candidate collection.
    ///
    /// Advances paged blocks directly through the arena extent tree via `next_offset` in
    /// `O(log N + budget)` and non-paged/host keys directly through `non_paged_keys[region]`,
    /// flushing due retirements and returning freed units as blocks drain.
    CloseRegion {
        region: u8,
        next_offset: u64,
        paged_done: bool,
        non_paged_cursor: usize,
        require_closed: bool,
    },
    /// Bounded sweep of unheld copies whose rolled-back trial epoch left `self.topology.trial`.
    RollBackSweep { index: usize },
    /// Bounded promotion of trial epoch `epoch` cache entries plus dual-arena publish.
    #[cfg_attr(not(any(verus_keep_ghost, test)), allow(dead_code))]
    CommitUpdate { epoch: u64, index: usize },
}

impl Maintenance {
    /// Whether this maintenance task belongs to closing session `client` and should be dropped
    /// when `client` closes.
    pub(crate) fn belongs_to_client(&self, client: ClientId) -> bool {
        match self {
            Maintenance::ConvergeTarget { queue: Some(q), .. } => q.0 == client,
            Maintenance::ConvergeTarget { queue: None, .. } => false,
            Maintenance::List { queue, .. } => queue.0 == client,
            Maintenance::Evict { queue, .. } => queue.0 == client,
            Maintenance::CloseRegion { .. }
            | Maintenance::RollBackSweep { .. }
            | Maintenance::CommitUpdate { .. } => false,
        }
    }

    /// Whether this maintenance item is a pending bounded close eviction for `region`.
    pub(crate) fn is_close_region(&self, target: u8) -> bool {
        match self {
            Maintenance::CloseRegion { region, require_closed: true, .. } => *region == target,
            _ => false,
        }
    }

    /// Whether this maintenance item is a client-submitted shrinking `Request::SetTarget`
    /// (`Lane::Hot`), behind which `PoolGate` defers subsequent hot-lane requests on that queue
    /// until `Completion::Resized` returns.
    pub(crate) fn is_urgent(&self) -> bool {
        match self {
            Maintenance::ConvergeTarget { queue: Some(_), .. } => true,
            _ => false,
        }
    }

    /// Discriminant tag identifying the maintenance work class so polling-thread adaptive quanta
    /// reset whenever maintenance transitions between distinct item kinds (including silent
    /// background items that emit no queue-pair completion).
    pub(crate) fn kind_tag(&self) -> u8 {
        match self {
            Maintenance::ConvergeTarget { queue: Some(_), .. } => 1,
            Maintenance::ConvergeTarget { queue: None, .. } => 2,
            Maintenance::List { .. } => 3,
            Maintenance::Evict { .. } => 4,
            Maintenance::CloseRegion { .. } => 5,
            Maintenance::RollBackSweep { .. } => 6,
            Maintenance::CommitUpdate { .. } => 7,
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
        self.workload.active_maintenance.is_some() || !self.workload.pending_maintenance.is_empty()
    }

    /// Whether any client-submitted shrinking `Request::SetTarget` (`Lane::Hot`) is currently
    /// active or queued in bounded maintenance.
    pub fn has_urgent_maintenance(&self) -> bool
        requires
            self.inv(),
    {
        if let Some(active) = &self.workload.active_maintenance {
            if active.is_urgent() {
                return true;
            }
        }
        proof {
            reveal(super::pending_maintenance_wf);
        }
        let n = self.workload.pending_maintenance.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                self.workload.pending_maintenance.wf(),
                n as nat == self.workload.pending_maintenance.view().len(),
                0 <= i <= n,
            decreases n - i,
        {
            if let Some(item) = self.workload.pending_maintenance.get(i) {
                if item.is_urgent() {
                    return true;
                }
            }
            i = i + 1;
        }
        false
    }

    /// Maintenance kind tag (`0` = none, `1..=7` = distinct [`Maintenance`] work classes) of the
    /// next item [`Self::step_maintenance`] will advance.
    pub fn active_maintenance_kind(&self) -> u8
        requires
            self.inv(),
    {
        if let Some(active) = &self.workload.active_maintenance {
            return active.kind_tag();
        }
        proof {
            reveal(super::pending_maintenance_wf);
        }
        match self.workload.pending_maintenance.peek_front() {
            Some(next) => next.kind_tag(),
            None => 0,
        }
    }

    /// Whether any active or queued [`Maintenance::CloseRegion`] item still targets `region`.
    pub(crate) fn has_pending_close_region(&self, region: u8) -> bool
        requires
            self.inv(),
    {
        if let Some(active) = &self.workload.active_maintenance {
            if active.is_close_region(region) {
                return true;
            }
        }
        proof {
            reveal(super::pending_maintenance_wf);
        }
        let n = self.workload.pending_maintenance.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                self.workload.pending_maintenance.wf(),
                n as nat == self.workload.pending_maintenance.view().len(),
                0 <= i <= n,
            decreases n - i,
        {
            if let Some(item) = self.workload.pending_maintenance.get(i) {
                if item.is_close_region(region) {
                    return true;
                }
            }
            i = i + 1;
        }
        false
    }

    /// Drains any pending [`Maintenance::CloseRegion`] eviction targeting `region` before reopening
    /// `region` by name, so stale blocks from an earlier closed lifecycle never resurrect.
    pub(crate) fn drain_close_region_for(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
    {
        if !self.has_pending_close_region(region) {
            return;
        }
        if let Some(active) = self.workload.active_maintenance.take() {
            if !active.is_close_region(region) {
                self.workload.active_maintenance = Some(active);
            }
        }
        proof {
            reveal(super::pending_maintenance_wf);
        }
        let mut kept: FifoQueue<Maintenance> = FifoQueue::new();
        while !self.workload.pending_maintenance.is_empty()
            invariant
                self.inv(),
                self.workload.pending_maintenance.wf(),
                kept.wf(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
            decreases self.workload.pending_maintenance.view().len(),
        {
            if let Some(item) = self.workload.pending_maintenance.pop_front() {
                if !item.is_close_region(region) {
                    kept.push_back(item);
                }
            }
            proof {
                reveal(super::pending_maintenance_wf);
            }
        }
        self.workload.pending_maintenance = kept;
        if (region as usize) < self.topology.regions.len() {
            self.close_region_and_return_quota(region);
            let _ = self.close_region_slice(region, 0, false, 0, usize::MAX);
        }
    }

    /// Drops queued or active maintenance items belonging to closing session `client`.
    pub(crate) fn maintenance_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if let Some(active) = self.workload.active_maintenance.take() {
            if !active.belongs_to_client(client) {
                self.workload.active_maintenance = Some(active);
            }
        }
        proof {
            reveal(super::pending_maintenance_wf);
        }
        let mut kept: FifoQueue<Maintenance> = FifoQueue::new();
        while !self.workload.pending_maintenance.is_empty()
            invariant
                self.inv(),
                self.workload.pending_maintenance.wf(),
                kept.wf(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.handoffs.imports == old(self).handoffs.imports,
                self.store.blocks@ == old(self).store.blocks@,
            decreases self.workload.pending_maintenance.view().len(),
        {
            if let Some(item) = self.workload.pending_maintenance.pop_front() {
                if !item.belongs_to_client(client) {
                    kept.push_back(item);
                }
            }
            proof {
                reveal(super::pending_maintenance_wf);
            }
        }
        self.workload.pending_maintenance = kept;
    }

    /// Collects `(group_id, group_bit)` for every group belonging to `client`.
    pub(crate) fn client_groups(&self, client: ClientId) -> Vec<(GroupId, Groups)>
        requires
            self.inv(),
    {
        let mut groups: Vec<(GroupId, Groups)> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            if self.workload.groups.key_at(gi).0 == client {
                let g = self.workload.groups.key_at(gi).1;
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
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let mut regions: Vec<u8> = Vec::new();
        if let Some(entry) = self.store.cache_get(key) {
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.inv(),
                    0 <= di <= entry.device@.len(),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                if self.evicts_block(queue, bid) {
                    regions.push(self.store.region(bid));
                }
                di = di + 1;
            }
        }
        let mut any = false;
        let mut ri: usize = 0;
        while ri < regions.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                super::reclaim_frame(*old(self), *self),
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

    /// Spec predicate for [`Self::list_slice`]: every group bit set in `held` is backed by a
    /// usable, session-visible device block that lies within `client`'s mapped range on every
    /// segmented device region holding its runs or pages.
    pub(crate) open spec fn held_mask_client_mapped_spec(
        &self,
        client: ClientId,
        groups: Seq<(GroupId, Groups)>,
        held: Groups,
    ) -> bool {
        forall|bit: u64|
            bit < 64 && ((held & (1u64 << bit)) != 0) ==> exists|j: int, bid: BlockId|
                0 <= j < groups.len()
                    && ((#[trigger] groups[j]).1 & (1u64 << bit)) != 0
                    && (bid as int) < self.store.blocks@.len()
                    && (#[trigger] self.store.blocks@[bid as int]).is_some()
                    && super::block_seen_map(
                        self.store.cache.map_view(),
                        self.topology.sessions.map_view(),
                        bid,
                        client,
                    )
                    && self.block_within_client_mapped_spec(client, bid)
    }

    proof fn lemma_u64_or_bit(a: u64, b: u64, bit: u64)
        requires
            bit < 64,
        ensures
            (((a | b) & (1u64 << bit)) != 0) <==> (((a & (1u64 << bit)) != 0)
                || ((b & (1u64 << bit)) != 0)),
    {
        assert((((a | b) & (1u64 << bit)) != 0) <==> (((a & (1u64 << bit)) != 0)
            || ((b & (1u64 << bit)) != 0))) by (bit_vector)
            requires
                bit < 64,
        ;
    }

    /// Advances a `List` scan over `self.store.cache` by at most `budget` entries. Returns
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
            final(keys)@.len() >= old(keys)@.len(),
            final(keys)@.subrange(0, old(keys)@.len() as int) == old(keys)@,
            forall|p: int|
                old(keys)@.len() <= p < final(keys)@.len() ==> self.held_mask_client_mapped_spec(
                    client,
                    groups@,
                    (#[trigger] final(keys)@[p]).4,
                ),
    {
        let ghost orig_keys = old(keys)@;
        let mut ci: usize = start_index;
        let mut consumed: usize = 0;
        while ci < self.store.cache.len() && consumed < budget
            invariant
                self.inv(),
                consumed <= budget,
                keys@.len() >= orig_keys.len(),
                keys@.subrange(0, orig_keys.len() as int) == orig_keys,
                forall|p: int|
                    orig_keys.len() <= p < keys@.len() ==> self.held_mask_client_mapped_spec(
                        client,
                        groups@,
                        (#[trigger] keys@[p]).4,
                    ),
            decreases budget - consumed,
        {
            let key = *self.store.cache.key_at(ci);
            let entry = self.store.cache.val_at(ci);
            let mut held: Groups = 0;
            proof {
                assert forall|bit: u64| bit < 64 implies ((0u64 & (1u64 << bit)) == 0) by {
                    assert((0u64 & (1u64 << bit)) == 0) by (bit_vector)
                        requires
                            bit < 64,
                    ;
                };
            }
            if !entry.device.is_empty() {
                let mut j: usize = 0;
                while j < groups.len()
                    invariant
                        self.inv(),
                        0 <= j <= groups@.len(),
                        self.held_mask_client_mapped_spec(client, groups@, held),
                    decreases groups@.len() - j,
                {
                    if let Some(bid) = self.usable(client, groups[j].0, entry.class, &key) {
                        if self.block_within_client_mapped(client, bid) {
                            let ghost prev_held = held;
                            let mask = groups[j].1;
                            held = held | mask;
                            proof {
                                assert forall|bit: u64|
                                    bit < 64 && ((held & (1u64 << bit)) != 0) implies exists|
                                        jj: int,
                                        bb: BlockId,
                                    |
                                        0 <= jj < groups@.len()
                                            && ((#[trigger] groups@[jj]).1 & (1u64 << bit)) != 0
                                            && (bb as int) < self.store.blocks@.len()
                                            && (#[trigger] self.store.blocks@[bb as int]).is_some()
                                            && super::block_seen_map(
                                                self.store.cache.map_view(),
                                                self.topology.sessions.map_view(),
                                                bb,
                                                client,
                                            )
                                            && self.block_within_client_mapped_spec(client, bb) by {
                                    Self::lemma_u64_or_bit(prev_held, mask, bit);
                                    if (mask & (1u64 << bit)) != 0 {
                                        assert(0 <= (j as int) < groups@.len());
                                        assert((groups@[j as int].1 & (1u64 << bit)) != 0);
                                        assert(self.block_within_client_mapped_spec(client, bid));
                                    }
                                };
                            }
                        }
                    }
                    j = j + 1;
                }
            }
            let host_opt = match entry.host {
                Some((hid, maker, _))
                    if self.topology.visible(maker, client) && !self.block_in_closed_region(hid) =>
                {
                    Some(hid)
                }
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
            let t1: u8 = if hosts != 0 { 2 } else { 0 };
            let t2: u8 = if entry.remote { 4 } else { 0 };
            let tiers: u8 = t0 | t1 | t2;
            if tiers != 0 {
                let ghost prev_keys = keys@;
                keys.push((key, entry.class, entry.tokens, tiers, held, hosts));
                proof {
                    assert(keys@.subrange(0, orig_keys.len() as int) =~= orig_keys);
                    assert forall|p: int|
                        orig_keys.len() <= p < keys@.len() implies self.held_mask_client_mapped_spec(
                            client,
                            groups@,
                            (#[trigger] keys@[p]).4,
                        ) by {
                        if p < prev_keys.len() {
                            assert(keys@[p] == prev_keys[p]);
                        }
                    };
                }
            }
            ci = ci + 1;
            consumed = consumed + 1;
        }
        (ci >= self.store.cache.len(), ci, consumed)
    }

    /// Reverse tail-leaf bounded eviction slice for declarative target convergence (`SetTarget`).
    ///
    /// Walks arena extent leaves strictly backwards from `upper_cursor` (tail leaf first) down to
    /// `target_bytes`, returning up to `budget` entries in `O(log N + budget)` with zero upfront
    /// candidate vector collection, evicting unheld cached and imported blocks and flushing due
    /// retirements while shielding `unpublished` retries.
    ///
    /// Returns `(done, next_upper_cursor, consumed)`.
    #[verifier::spinoff_prover]
    pub(crate) fn converge_target_slice(
        &mut self,
        region: u8,
        target_bytes: u64,
        upper_cursor: Option<u64>,
        budget: usize,
    ) -> (res: (bool, Option<u64>, usize))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            res.2 <= budget,
    {
        let mut batch: Vec<super::arena::Held> = Vec::new();
        let mut has_more = false;
        let mut next_upper: Option<u64> = None;
        if let Some(lidx) = self.arena_ledger(region) {
            proof {
                self.paging.ledgers.lemma_map_view_at(lidx as int);
            }
            if let Some(ext) = self.paging.ledgers.val_at(lidx).arena_extents(region as u32) {
                let (b, more, cursor) =
                    ext.tail_past_bounded(target_bytes, upper_cursor, budget, true);
                batch = b;
                has_more = more;
                next_upper = cursor;
            }
        }
        let mut any_evicted = false;
        let mut i: usize = 0;
        while i < batch.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                regions_units_le(old(self).topology.regions@, self.topology.regions@),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                batch@.len() <= budget,
                0 <= i <= batch@.len(),
            decreases batch@.len() - i,
        {
            let h = batch[i];
            if let super::arena::Hold::Live(_) = h.hold {
                let place = (region as u32, h.offset);
                let bid_opt: Option<BlockId> = match self.paging.places.get(&place) {
                    Some(bid_ref) => Some(*bid_ref as BlockId),
                    None => None,
                };
                if let Some(bid) = bid_opt {
                    if let Some(key) = self.store.cached(bid) {
                        let blk_region = self.store.region(bid);
                        if self.reaches_past(bid, region as u32, target_bytes)
                            && self.evict_in(&key, blk_region)
                        {
                            any_evicted = true;
                        }
                    }
                    if let Some(imp_key) = self.handoffs.imported_source_key(bid) {
                        if self.store.refs(bid) == 1
                            && self.reaches_past(bid, region as u32, target_bytes)
                        {
                            if let Some(imp_idx) = self.handoffs.imported_sources.find(&imp_key) {
                                if *self.handoffs.imported_sources.val_at(imp_idx) == bid {
                                    proof {
                                        self.handoffs.imported_sources.lemma_wf_lens();
                                        self.handoffs.imported_sources.lemma_map_view_at(imp_idx as int);
                                        lemma_seq_sum_at(
                                            self.handoffs.imported_sources.vals_spec(),
                                            imp_idx as int,
                                            f_bid_count(bid),
                                        );
                                        assert(block_refs_ok_fields(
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
                                            bid,
                                        ));
                                        lemma_subcounts_from_principal_refs(
                                            self.store.cache.vals_spec(),
                                            self.workload.owners.vals_spec(),
                                            self.workload.groups.vals_spec(),
                                            self.workload.copies.vals_spec(),
                                            bid,
                                        );
                                        assert(seq_sum(
                                            self.workload.owners.vals_spec(),
                                            f_owner_shared_refs(bid),
                                        ) == 0);
                                    }
                                    if let Some(rm) = self.imported_sources_remove(&imp_key) {
                                        self.reclaim(rm);
                                        any_evicted = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i = i + 1;
        }
        if any_evicted {
            let saved = self.take_unpublished();
            let _ = self.flush_dirty_ledgers(true);
            self.restore_unpublished(saved);
        }
        (!has_more, next_upper, batch.len())
    }

    /// Whether `region`'s arena extent tree currently contains any unheld extent reaching strictly
    /// past `target_bytes`, in `O(log N)`.
    pub(crate) fn region_has_unheld_past(&self, region: u8, target_bytes: u64) -> bool
        requires
            self.inv(),
    {
        match self.arena_ledger(region) {
            Some(lidx) => {
                proof {
                    self.paging.ledgers.lemma_map_view_at(lidx as int);
                }
                match self.paging.ledgers.val_at(lidx).arena_extents(region as u32) {
                    Some(ext) => ext.has_unheld_past(target_bytes),
                    None => false,
                }
            }
            None => false,
        }
    }

    /// Computes the higher (closer to the tail) of two exclusive upper scan cursors, treating
    /// `None` as the tail end (unbounded maximum).
    fn max_upper_cursor(a: Option<u64>, b: Option<u64>) -> Option<u64> {
        match (a, b) {
            (None, _) | (_, None) => None,
            (Some(x), Some(y)) => Some(if x >= y { x } else { y }),
        }
    }

    /// Merges two optional unit targets of the same kind (`None` with `None`, or `Some` with
    /// `Some` taking the stricter lower bound).
    fn min_target_units(a: Option<u32>, b: Option<u32>) -> Option<u32> {
        match (a, b) {
            (Some(x), Some(y)) => Some(if x < y { x } else { y }),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    /// Coalesces a system-level (`queue: None`) [`Maintenance::ConvergeTarget`] for `region` into
    /// `(active, pending)`:
    /// - Raises `upper_cursor` on any active or queued request-bound (`queue: Some(_)`)
    ///   `ConvergeTarget` for `region` so newly-unheld tail blocks above its cursor are never
    ///   skipped, without altering its request identity/target or letting it suppress system-level
    ///   convergence.
    /// - Merges `(target_bytes, target_units, upper_cursor)` into any existing active or queued
    ///   system-level (`queue: None`) `ConvergeTarget` of the same kind (`target_units.is_some()`)
    ///   for `region` via `min(target_bytes)`, `min(target_units)`, and
    ///   `max_upper_cursor(old_cursor, upper_cursor)`. Eviction-only sweeps (`target_units: None`)
    ///   and unnamed-region shrink sweeps (`target_units: Some(_)`) are never merged together.
    /// - Appends a new system-level `ConvergeTarget` when none of the same kind exists yet.
    fn coalesce_system_converge(
        active: &mut Option<Maintenance>,
        pending: &mut FifoQueue<Maintenance>,
        region: u8,
        target_bytes: u64,
        target_units: Option<u32>,
        upper_cursor: Option<u64>,
    )
        requires
            old(pending).wf(),
        ensures
            final(pending).wf(),
    {
        let want_shrink = target_units.is_some();
        let mut merged_bytes = target_bytes;
        let mut merged_units = target_units;
        let mut merged_cursor = upper_cursor;
        let mut merged_into_active = false;

        if let Some(cur_active) = active.take() {
            let updated = match cur_active {
                Maintenance::ConvergeTarget {
                    queue: None,
                    id,
                    arena,
                    region: r,
                    target_bytes: tb,
                    target_units: tu,
                    upper_cursor: cur,
                } if r == region && tu.is_some() == want_shrink => {
                    merged_into_active = true;
                    if tb < merged_bytes {
                        merged_bytes = tb;
                    }
                    merged_units = Self::min_target_units(tu, merged_units);
                    merged_cursor = Self::max_upper_cursor(cur, merged_cursor);
                    Maintenance::ConvergeTarget {
                        queue: None,
                        id,
                        arena,
                        region: r,
                        target_bytes: merged_bytes,
                        target_units: merged_units,
                        upper_cursor: merged_cursor,
                    }
                }
                Maintenance::ConvergeTarget {
                    queue: Some(q),
                    id,
                    arena,
                    region: r,
                    target_bytes: tb,
                    target_units: tu,
                    upper_cursor: cur,
                } if r == region => Maintenance::ConvergeTarget {
                    queue: Some(q),
                    id,
                    arena,
                    region: r,
                    target_bytes: tb,
                    target_units: tu,
                    upper_cursor: Self::max_upper_cursor(cur, upper_cursor),
                },
                other => other,
            };
            *active = Some(updated);
        }

        let mut coalesced = merged_into_active;
        let mut kept: FifoQueue<Maintenance> = FifoQueue::new();
        while !pending.is_empty()
            invariant
                pending.wf(),
                kept.wf(),
            decreases pending.view().len(),
        {
            if let Some(item) = pending.pop_front() {
                match item {
                    Maintenance::ConvergeTarget {
                        queue: None,
                        id,
                        arena,
                        region: r,
                        target_bytes: tb,
                        target_units: tu,
                        upper_cursor: cur,
                    } if r == region && tu.is_some() == want_shrink => {
                        if tb < merged_bytes {
                            merged_bytes = tb;
                        }
                        merged_units = Self::min_target_units(tu, merged_units);
                        merged_cursor = Self::max_upper_cursor(cur, merged_cursor);
                        if merged_into_active {
                            *active = Some(Maintenance::ConvergeTarget {
                                queue: None,
                                id: RequestId(0),
                                arena: region as u32,
                                region,
                                target_bytes: merged_bytes,
                                target_units: merged_units,
                                upper_cursor: merged_cursor,
                            });
                        } else if !coalesced {
                            coalesced = true;
                            kept.push_back(Maintenance::ConvergeTarget {
                                queue: None,
                                id,
                                arena,
                                region: r,
                                target_bytes: merged_bytes,
                                target_units: merged_units,
                                upper_cursor: merged_cursor,
                            });
                        }
                    }
                    Maintenance::ConvergeTarget {
                        queue: Some(q),
                        id,
                        arena,
                        region: r,
                        target_bytes: tb,
                        target_units: tu,
                        upper_cursor: cur,
                    } if r == region => {
                        kept.push_back(Maintenance::ConvergeTarget {
                            queue: Some(q),
                            id,
                            arena,
                            region: r,
                            target_bytes: tb,
                            target_units: tu,
                            upper_cursor: Self::max_upper_cursor(cur, upper_cursor),
                        });
                    }
                    other => {
                        kept.push_back(other);
                    }
                }
            }
        }
        if !coalesced {
            kept.push_back(Maintenance::ConvergeTarget {
                queue: None,
                id: RequestId(0),
                arena: region as u32,
                region,
                target_bytes: merged_bytes,
                target_units: merged_units,
                upper_cursor: merged_cursor,
            });
        }
        *pending = kept;
    }

    /// Enqueues `item` onto `(active, pending)`:
    /// - client-submitted shrinking `Request::SetTarget` (`queue: Some(_)`) preempts any active
    ///   cold/background maintenance item (preserving its exact scan cursor) and orders strictly
    ///   ahead of all non-urgent items in FIFO order so `PoolGate::deferred_hot` never stalls
    ///   behind cold-lane `List`/`Evict` sweeps;
    /// - system-level (`queue: None`) [`Maintenance::ConvergeTarget`] entries coalesce per region
    ///   so neither target tightening nor newly-unheld tail ranges are ever lost or duplicated;
    /// - other non-urgent maintenance items append in FIFO order.
    fn push_or_coalesce_maintenance(
        active: &mut Option<Maintenance>,
        pending: &mut FifoQueue<Maintenance>,
        item: Maintenance,
    )
        requires
            old(pending).wf(),
        ensures
            final(pending).wf(),
    {
        if item.is_urgent() {
            let mut urgent: FifoQueue<Maintenance> = FifoQueue::new();
            let mut deferred: FifoQueue<Maintenance> = FifoQueue::new();
            while !pending.is_empty()
                invariant
                    pending.wf(),
                    urgent.wf(),
                    deferred.wf(),
                decreases pending.view().len(),
            {
                if let Some(existing) = pending.pop_front() {
                    if existing.is_urgent() {
                        urgent.push_back(existing);
                    } else {
                        deferred.push_back(existing);
                    }
                }
            }
            let mut preempted_non_urgent: Option<Maintenance> = None;
            match active.take() {
                None => {
                    urgent.push_back(item);
                    *active = urgent.pop_front();
                }
                Some(cur) if cur.is_urgent() => {
                    *active = Some(cur);
                    urgent.push_back(item);
                }
                Some(cur) => {
                    urgent.push_back(item);
                    *active = urgent.pop_front();
                    preempted_non_urgent = Some(cur);
                }
            }
            if let Some(preempted) = preempted_non_urgent {
                urgent.push_back(preempted);
            }
            while !deferred.is_empty()
                invariant
                    urgent.wf(),
                    deferred.wf(),
                decreases deferred.view().len(),
            {
                if let Some(other) = deferred.pop_front() {
                    urgent.push_back(other);
                }
            }
            *pending = urgent;
            return;
        }
        match item {
            Maintenance::ConvergeTarget {
                queue: None,
                region,
                target_bytes,
                target_units,
                upper_cursor,
                ..
            } => {
                Self::coalesce_system_converge(
                    active,
                    pending,
                    region,
                    target_bytes,
                    target_units,
                    upper_cursor,
                );
            }
            other => {
                pending.push_back(other);
            }
        }
    }

    /// Round-robins an unfinished urgent maintenance item (`still`) behind any peer urgent items
    /// already queued in `pending`, while preserving all urgent items strictly ahead of non-urgent
    /// items.
    ///
    /// Prevents a large multi-segment urgent shrink (such as a handover `SetTarget` on a sibling
    /// GPU) from monopolizing `active_maintenance` until 100% completion while a small urgent
    /// `RoToRw` `SetTarget` on another GPU waits behind it.
    fn rotate_urgent_after_slice(
        active: &mut Option<Maintenance>,
        pending: &mut FifoQueue<Maintenance>,
        still: Maintenance,
    )
        requires
            old(pending).wf(),
        ensures
            final(pending).wf(),
    {
        if !still.is_urgent() {
            *active = Some(still);
            return;
        }
        let has_peer_urgent = match pending.peek_front() {
            Some(front) => front.is_urgent(),
            None => false,
        };
        if !has_peer_urgent {
            *active = Some(still);
            return;
        }
        let mut urgent: FifoQueue<Maintenance> = FifoQueue::new();
        let mut deferred: FifoQueue<Maintenance> = FifoQueue::new();
        while !pending.is_empty()
            invariant
                pending.wf(),
                urgent.wf(),
                deferred.wf(),
            decreases pending.view().len(),
        {
            if let Some(existing) = pending.pop_front() {
                if existing.is_urgent() {
                    urgent.push_back(existing);
                } else {
                    deferred.push_back(existing);
                }
            }
        }
        urgent.push_back(still);
        *active = urgent.pop_front();
        while !deferred.is_empty()
            invariant
                urgent.wf(),
                deferred.wf(),
            decreases deferred.view().len(),
        {
            if let Some(other) = deferred.pop_front() {
                urgent.push_back(other);
            }
        }
        *pending = urgent;
    }

    /// Runs up to `budget` reverse tail-leaf convergence entries for `region` toward
    /// `(target_bytes, target_units)` inline and coalesces any remainder into active/pending
    /// [`Maintenance::ConvergeTarget`] state without blocking on unbounded scans. Passing
    /// `target_units = None` runs an eviction-only sweep that never shrinks arena capacity.
    pub(crate) fn converge_target_budgeted(
        &mut self,
        region: u8,
        target_bytes: u64,
        target_units: Option<u32>,
        budget: usize,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        if (region as usize) >= self.topology.regions.len() {
            return;
        }
        let (done, next_upper, _) =
            self.converge_target_slice(region, target_bytes, None, budget);
        if !done {
            proof {
                reveal(super::pending_maintenance_wf);
            }
            Self::coalesce_system_converge(
                &mut self.workload.active_maintenance,
                &mut self.workload.pending_maintenance,
                region,
                target_bytes,
                target_units,
                next_upper,
            );
        }
    }

    /// Cursor-based bounded eviction slice for a closed region: scans at most `budget` entries
    /// directly from the arena extent tree (`O(log N + budget)`) and `non_paged_keys[region]`
    /// without pre-materializing candidate vectors, flushes due retirements when entries are
    /// evicted or finished, and returns freed units to quota on completion.
    ///
    /// Returns `(done, next_offset, next_paged_done, next_non_paged_cursor, consumed)`.
    #[verifier::spinoff_prover]
    pub(crate) fn close_region_slice(
        &mut self,
        region: u8,
        start_offset: u64,
        start_paged_done: bool,
        start_np_cursor: usize,
        budget: usize,
    ) -> (res: (bool, u64, bool, usize, usize))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            res.4 <= budget,
    {
        let mut cur_offset = start_offset;
        let mut cur_paged_done = start_paged_done;
        let mut cur_np_cursor = start_np_cursor;
        let mut consumed: usize = 0;
        let mut any_evicted = false;

        if !cur_paged_done {
            let mut batch: Vec<super::arena::Held> = Vec::new();
            let mut has_more = false;
            let mut next_cursor = cur_offset;
            if let Some(lidx) = self.arena_ledger(region) {
                proof {
                    self.paging.ledgers.lemma_map_view_at(lidx as int);
                }
                if let Some(ext) = self.paging.ledgers.val_at(lidx).arena_extents(region as u32) {
                    let (b, more, cursor) = ext.held_from_bounded(cur_offset, budget);
                    batch = b;
                    has_more = more;
                    next_cursor = cursor;
                }
            }
            let mut i: usize = 0;
            while i < batch.len()
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.topology.sessions == old(self).topology.sessions,
                    regions_units_le(old(self).topology.regions@, self.topology.regions@),
                    super::reclaim_frame(*old(self), *self),
                    batch@.len() <= budget,
                    0 <= i <= batch@.len(),
                    consumed == i,
                decreases batch@.len() - i,
            {
                let h = batch[i];
                if let super::arena::Hold::Live(_) = h.hold {
                    let place = (region as u32, h.offset);
                    let bid_opt: Option<BlockId> = match self.paging.places.get(&place) {
                        Some(bid_ref) => Some(*bid_ref as BlockId),
                        None => None,
                    };
                    if let Some(bid) = bid_opt {
                        if let Some(key) = self.store.cached(bid) {
                            let blk_region = self.store.region(bid);
                            let matched = if self.store.paged(bid) {
                                self.block_has_page_in(bid, region as u32)
                                    || (blk_region == region
                                        && !self.block_published_elsewhere(bid, region as u32))
                            } else {
                                blk_region == region
                            };
                            if matched && self.evict_in(&key, blk_region) {
                                any_evicted = true;
                            }
                        }
                        if let Some(imp_key) = self.handoffs.imported_source_key(bid) {
                            if self.store.refs(bid) == 1 && self.reaches_past(bid, region as u32, 0) {
                                if let Some(imp_idx) = self.handoffs.imported_sources.find(&imp_key) {
                                    if *self.handoffs.imported_sources.val_at(imp_idx) == bid {
                                        proof {
                                            self.handoffs.imported_sources.lemma_wf_lens();
                                            self.handoffs.imported_sources.lemma_map_view_at(imp_idx as int);
                                            lemma_seq_sum_at(
                                                self.handoffs.imported_sources.vals_spec(),
                                                imp_idx as int,
                                                f_bid_count(bid),
                                            );
                                            assert(block_refs_ok_fields(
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
                                                bid,
                                            ));
                                            lemma_subcounts_from_principal_refs(
                                                self.store.cache.vals_spec(),
                                                self.workload.owners.vals_spec(),
                                                self.workload.groups.vals_spec(),
                                                self.workload.copies.vals_spec(),
                                                bid,
                                            );
                                            assert(seq_sum(
                                                self.workload.owners.vals_spec(),
                                                f_owner_shared_refs(bid),
                                            ) == 0);
                                        }
                                        if let Some(rm) = self.imported_sources_remove(&imp_key) {
                                            self.reclaim(rm);
                                            any_evicted = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                i = i + 1;
                consumed = consumed + 1;
            }
            if has_more {
                cur_offset = next_cursor;
            } else {
                cur_paged_done = true;
            }
        }

        let mut np_done = false;
        if cur_paged_done {
            while consumed < budget
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.topology.sessions == old(self).topology.sessions,
                    regions_units_le(old(self).topology.regions@, self.topology.regions@),
                    super::reclaim_frame(*old(self), *self),
                    consumed <= budget,
                decreases budget - consumed,
            {
                let len_before = self.store.non_paged_region_len(region);
                let key = match self.store.non_paged_key_at(region, cur_np_cursor) {
                    Some(k) => k,
                    None => {
                        np_done = true;
                        break;
                    }
                };
                let mut matches: usize = 0;
                if let Some(cidx) = self.store.cache_find(&key) {
                    proof {
                        self.store.cache.lemma_wf_lens();
                    }
                    let entry = self.store.cache.val_at(cidx);
                    if let Some((hid, _, _)) = entry.host {
                        if self.store.region(hid) == region {
                            matches = matches + 1;
                        }
                    }
                    let mut d: usize = 0;
                    while d < entry.device.len()
                        invariant
                            self.inv(),
                            cidx < self.store.cache.vals_spec().len(),
                            entry == self.store.cache.vals_spec()[cidx as int],
                            0 <= d <= entry.device@.len(),
                        decreases entry.device@.len() - d,
                    {
                        let id = entry.device[d].0;
                        if !self.store.paged(id) && self.store.region(id) == region {
                            if matches < usize::MAX {
                                matches = matches + 1;
                            }
                        }
                        d = d + 1;
                    }
                }
                let mut m: usize = 0;
                while m < matches
                    invariant
                        self.inv(),
                        held_eq(self._ghost_held@, old(self)._ghost_held@),
                        self._ghost_priv@ == old(self)._ghost_priv@,
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.topology.sessions == old(self).topology.sessions,
                        regions_units_le(old(self).topology.regions@, self.topology.regions@),
                        super::reclaim_frame(*old(self), *self),
                        0 <= m <= matches,
                    decreases matches - m,
                {
                    if self.evict_in(&key, region) {
                        any_evicted = true;
                    }
                    m = m + 1;
                }
                if self.store.non_paged_region_len(region) >= len_before {
                    if cur_np_cursor < usize::MAX {
                        cur_np_cursor = cur_np_cursor + 1;
                    } else {
                        np_done = true;
                        break;
                    }
                }
                consumed = consumed + 1;
            }
            if !np_done && cur_np_cursor >= self.store.non_paged_region_len(region) {
                np_done = true;
            }
        }

        let done = cur_paged_done && np_done;
        if done || any_evicted {
            let saved = self.take_unpublished();
            self.return_due();
            self.restore_unpublished(saved);
        }
        if done {
            self.close_region_and_return_quota(region);
        }
        (done, cur_offset, cur_paged_done, cur_np_cursor, consumed)
    }

    /// Bounded sweep of unheld copies whose trial epoch was removed from `self.topology.trial`,
    /// scanning only `self.store.trial_keys` (O(1) no-op in non-trial steady state).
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
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners == old(self).workload.owners,
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
            res.2 <= budget,
    {
        proof {
            reveal(super::trial_keys_wf);
        }
        let mut index = start_index;
        let mut consumed: usize = 0;
        let mut any_evicted = false;
        while consumed < budget
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners == old(self).workload.owners,
                self.topology.sessions == old(self).topology.sessions,
                super::reclaim_frame(*old(self), *self),
                consumed <= budget,
            decreases budget - consumed,
        {
            proof {
                reveal(super::trial_keys_wf);
            }
            let len_before = self.store.trial_keys.len();
            if index >= len_before {
                break;
            }
            let key = *self.store.trial_keys.key_at(index);
            let mut regions: Vec<u8> = Vec::new();
            let cidx_opt = self.store.cache_find(&key);
            if let Some(cidx) = cidx_opt {
                let entry = self.store.cache.val_at(cidx);
                let mut di: usize = 0;
                while di < entry.device.len()
                    invariant
                        self.inv(),
                        cidx < self.store.cache.keys_spec().len(),
                        entry == self.store.cache.vals_spec()[cidx as int],
                        0 <= di <= entry.device@.len(),
                    decreases entry.device@.len() - di,
                {
                    let (bid, maker) = entry.device[di];
                    if let Some(ep) = maker {
                        if self.topology.trial_find(ep).is_none() {
                            regions.push(self.store.region(bid));
                        }
                    }
                    di = di + 1;
                }
                if let Some((hid, Some(ep), _)) = entry.host {
                    if self.topology.trial_find(ep).is_none() {
                        regions.push(self.store.region(hid));
                    }
                }
            }
            let mut r: usize = 0;
            while r < regions.len()
                invariant
                    self.inv(),
                    held_eq(self._ghost_held@, old(self)._ghost_held@),
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.workload.owners == old(self).workload.owners,
                    self.topology.sessions == old(self).topology.sessions,
                    super::reclaim_frame(*old(self), *self),
                    0 <= r <= regions@.len(),
                decreases regions@.len() - r,
            {
                if self.evict_in(&key, regions[r]) {
                    any_evicted = true;
                }
                r = r + 1;
            }
            proof {
                reveal(super::trial_keys_wf);
            }
            if self.store.trial_keys.len() >= len_before {
                index = index + 1;
            }
            consumed = consumed + 1;
        }
        proof {
            reveal(super::trial_keys_wf);
        }
        (index >= self.store.trial_keys.len(), index, consumed, any_evicted)
    }

    /// Bounded promotion of trial epoch `epoch` cache entries plus dual-arena publish,
    /// scanning only `self.store.trial_keys` (O(1) when no trial entries exist).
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
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).workload.copies == old(self).workload.copies,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            res.2 <= budget,
    {
        proof {
            reveal(super::trial_keys_wf);
        }
        let mut index = start_index;
        let mut consumed: usize = 0;
        let mut promoted: Vec<(BlockId, u8)> = Vec::new();
        while consumed < budget
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                consumed <= budget,
            decreases budget - consumed,
        {
            proof {
                reveal(super::trial_keys_wf);
            }
            let len_before = self.store.trial_keys.len();
            if index >= len_before {
                break;
            }
            let key = *self.store.trial_keys.key_at(index);
            if let Some(cidx) = self.store.cache_find(&key) {
                self.commit_update_entry(cidx, epoch, &mut promoted);
            }
            proof {
                reveal(super::trial_keys_wf);
            }
            if self.store.trial_keys.len() >= len_before {
                index = index + 1;
            }
            consumed = consumed + 1;
        }
        let mut pi: usize = 0;
        while pi < promoted.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= pi <= promoted@.len(),
            decreases promoted@.len() - pi,
        {
            let (bid, class) = promoted[pi];
            self.publish_block_if_dual(OwnerId(0), class, 0, bid);
            pi = pi + 1;
        }
        proof {
            reveal(super::trial_keys_wf);
        }
        (index >= self.store.trial_keys.len(), index, consumed)
    }

    /// O(1) check whether `Request::SetTarget { arena, bytes }` is a ledger-owned shrink owned by
    /// `queue` whose tail convergence should run through bounded reverse-leaf maintenance.
    fn set_target_shrink_region(&self, queue: QueueId, arena: u32, bytes: u64) -> Option<(u8, u32)>
        requires
            self.inv(),
    {
        if arena > 255 || (arena as usize) >= self.topology.regions.len() {
            return None;
        }
        let region = arena as u8;
        let part = self.topology.regions[region as usize].part_bytes;
        if part == 0 || bytes % part != 0 || bytes / part > u32::MAX as u64 {
            return None;
        }
        let wanted = (bytes / part) as u32;
        let now = self.topology.regions[region as usize].units();
        if wanted >= now {
            return None;
        }
        let lidx = match self.arena_ledger(region) {
            Some(i) => i,
            None => return None,
        };
        let lessee = self.paging.ledgers.val_at(lidx).lessee();
        if lessee.0 != queue.0 || lessee.1 != queue.1 {
            return None;
        }
        Some((region, wanted))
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
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
            res.1 <= budget,
    {
        match item {
            Maintenance::ConvergeTarget {
                queue,
                id,
                arena,
                region,
                target_bytes,
                target_units,
                upper_cursor,
            } => {
                match queue {
                    Some(q) => {
                        if self.topology.sessions_find(q.0).is_none() {
                            proof { super::lemma_preserved_refl(*self); super::lemma_closed_sessions_placing_clean_refl(*self); }
                            return (None, 0);
                        }
                    }
                    None => {
                        // A background withdrawal shrink (`target_units: Some(_)`) only applies to
                        // unnamed or closed-session regions; cancel immediately once an open
                        // session holds a lease on `region`.
                        if target_units.is_some() && self.has_active_lessee(region) {
                            proof { super::lemma_preserved_refl(*self); super::lemma_closed_sessions_placing_clean_refl(*self); }
                            return (None, 0);
                        }
                    }
                }
                let (done, next_upper, consumed) =
                    self.converge_target_slice(region, target_bytes, upper_cursor, budget);
                if done {
                    match queue {
                        Some(q) => {
                            if upper_cursor.is_some()
                                && self.region_has_unheld_past(region, target_bytes)
                            {
                                proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                return (
                                    Some(Maintenance::ConvergeTarget {
                                        queue: Some(q),
                                        id,
                                        arena,
                                        region,
                                        target_bytes,
                                        target_units,
                                        upper_cursor: None,
                                    }),
                                    consumed,
                                );
                            }
                            let requested_units = match target_units {
                                Some(tu) => tu,
                                None => 0,
                            };
                            let result = self.finish_set_target_shrink(
                                q,
                                arena,
                                region,
                                target_bytes,
                                requested_units,
                            );
                            match result {
                                Ok(Some(completion)) => self.complete(q, id, completion),
                                Ok(None) => {}
                                Err(cause) => self.complete(q, id, Completion::Refused { cause }),
                            }
                            let ghost before_settle = *self;
                            proof { super::lemma_reclaim_frame_preserves(*old(self), before_settle); super::lemma_reclaim_frame_closed_placing(*old(self), before_settle); }
                            self.settle();
                            proof {
                                super::lemma_closed_sessions_placing_clean_trans(*old(self), before_settle, *self);
                                super::lemma_borrows_preserved_trans(*old(self), before_settle, *self);
                                super::lemma_live_copies_preserved_trans(*old(self), before_settle, *self);
                            }
                            (None, consumed)
                        }
                        None => match target_units {
                            None => {
                                proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                (None, consumed)
                            }
                            Some(shrink_units) => {
                                if self.has_active_lessee(region) {
                                    proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                    return (None, consumed);
                                }
                                let r_idx = region as usize;
                                let mut eff_bytes = target_bytes;
                                let mut eff_units = shrink_units;
                                let mut part_bytes: u64 = 0;
                                if r_idx < self.topology.regions.len() {
                                    part_bytes = self.topology.regions[r_idx].part_bytes;
                                    if let Some(cur_tu) = self.topology.regions[r_idx].target_units() {
                                        let cur_tb =
                                            super::util::sat_mul_u64(cur_tu as u64, part_bytes);
                                        if cur_tu < eff_units {
                                            eff_units = cur_tu;
                                        }
                                        if cur_tb < eff_bytes {
                                            eff_bytes = cur_tb;
                                        }
                                    }
                                }
                                if eff_bytes < target_bytes {
                                    let cur_shrink_bytes =
                                        super::util::sat_mul_u64(shrink_units as u64, part_bytes);
                                    let _ = self.try_finish_target_shrink(
                                        region,
                                        cur_shrink_bytes,
                                        shrink_units,
                                    );
                                    if self.region_has_unheld_past(region, eff_bytes) {
                                        proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                        return (
                                            Some(Maintenance::ConvergeTarget {
                                                queue: None,
                                                id,
                                                arena,
                                                region,
                                                target_bytes: eff_bytes,
                                                target_units: Some(eff_units),
                                                upper_cursor: None,
                                            }),
                                            consumed,
                                        );
                                    }
                                    let eff_shrink_bytes =
                                        super::util::sat_mul_u64(eff_units as u64, part_bytes);
                                    let _ = self.try_finish_target_shrink(
                                        region,
                                        eff_shrink_bytes,
                                        eff_units,
                                    );
                                    proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                    (None, consumed)
                                } else {
                                    let eff_shrink_bytes =
                                        super::util::sat_mul_u64(eff_units as u64, part_bytes);
                                    let _ = self.try_finish_target_shrink(
                                        region,
                                        eff_shrink_bytes,
                                        eff_units,
                                    );
                                    if upper_cursor.is_some()
                                        && self.region_has_unheld_past(region, eff_bytes)
                                    {
                                        proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                        return (
                                            Some(Maintenance::ConvergeTarget {
                                                queue: None,
                                                id,
                                                arena,
                                                region,
                                                target_bytes: eff_bytes,
                                                target_units: Some(eff_units),
                                                upper_cursor: None,
                                            }),
                                            consumed,
                                        );
                                    }
                                    proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                                    (None, consumed)
                                }
                            }
                        },
                    }
                } else {
                    proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                    (
                        Some(Maintenance::ConvergeTarget {
                            queue,
                            id,
                            arena,
                            region,
                            target_bytes,
                            target_units,
                            upper_cursor: next_upper,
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
                if self.topology.sessions_find(queue.0).is_none() {
                    proof { super::lemma_preserved_refl(*self); super::lemma_closed_sessions_placing_clean_refl(*self); }
                    return (None, 0);
                }
                let (done, next_i, consumed) =
                    self.list_slice(client, &groups, next_index, budget, &mut listed);
                if done {
                    self.complete(queue, id, Completion::Listing { keys: listed });
                    let ghost before_settle = *self;
                    proof { super::lemma_reclaim_frame_preserves(*old(self), before_settle); super::lemma_reclaim_frame_closed_placing(*old(self), before_settle); }
                    self.settle();
                    proof {
                        super::lemma_closed_sessions_placing_clean_trans(*old(self), before_settle, *self);
                                super::lemma_borrows_preserved_trans(*old(self), before_settle, *self);
                        super::lemma_live_copies_preserved_trans(*old(self), before_settle, *self);
                    }
                    (None, consumed)
                } else {
                    proof { super::lemma_preserved_refl(*self); super::lemma_closed_sessions_placing_clean_refl(*self); }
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
                host,
                mut next_index,
                mut evicted,
            } => {
                if self.topology.sessions_find(queue.0).is_none() {
                    proof { super::lemma_preserved_refl(*self); super::lemma_closed_sessions_placing_clean_refl(*self); }
                    return (None, 0);
                }
                let mut consumed: usize = 0;
                let mut any = false;
                while next_index < keys.len() && consumed < budget
                    invariant
                        self.inv(),
                        held_eq(self._ghost_held@, old(self)._ghost_held@),
                        self._ghost_priv@ == old(self)._ghost_priv@,
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.topology.sessions == old(self).topology.sessions,
                        super::reclaim_frame(*old(self), *self),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let key = keys[next_index];
                    let left = if host {
                        self.evict_host_one(queue.0, &key)
                    } else {
                        self.evict_one(queue, &key)
                    };
                    if left {
                        evicted.push(key);
                        any = true;
                    }
                    next_index = next_index + 1;
                    consumed = consumed + 1;
                }
                if next_index >= keys.len() {
                    self.complete(queue, id, Completion::Evicted { keys: evicted });
                    let ghost before_settle = *self;
                    proof { super::lemma_reclaim_frame_preserves(*old(self), before_settle); super::lemma_reclaim_frame_closed_placing(*old(self), before_settle); }
                    self.settle();
                    proof {
                        super::lemma_closed_sessions_placing_clean_trans(*old(self), before_settle, *self);
                                super::lemma_borrows_preserved_trans(*old(self), before_settle, *self);
                        super::lemma_live_copies_preserved_trans(*old(self), before_settle, *self);
                    }
                    (None, consumed)
                } else {
                    let ghost before_settle = *self;
                    proof { super::lemma_reclaim_frame_preserves(*old(self), before_settle); super::lemma_reclaim_frame_closed_placing(*old(self), before_settle); }
                    if any {
                        self.settle();
                        proof {
                            super::lemma_closed_sessions_placing_clean_trans(*old(self), before_settle, *self);
                                super::lemma_borrows_preserved_trans(*old(self), before_settle, *self);
                            super::lemma_live_copies_preserved_trans(*old(self), before_settle, *self);
                        }
                    }
                    (
                        Some(Maintenance::Evict {
                            queue,
                            id,
                            keys,
                            host,
                            next_index,
                            evicted,
                        }),
                        consumed,
                    )
                }
            }
            Maintenance::CloseRegion {
                region,
                next_offset,
                paged_done,
                non_paged_cursor,
                require_closed,
            } => {
                if (region as usize) >= self.topology.regions.len()
                    || (require_closed && !self.topology.regions[region as usize].is_closed())
                {
                    proof { super::lemma_preserved_refl(*self); super::lemma_closed_sessions_placing_clean_refl(*self); }
                    return (None, 0);
                }
                let (done, cur_offset, cur_paged_done, cur_np_cursor, consumed) = self
                    .close_region_slice(region, next_offset, paged_done, non_paged_cursor, budget);
                proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                if done {
                    (None, consumed)
                } else {
                    (
                        Some(Maintenance::CloseRegion {
                            region,
                            next_offset: cur_offset,
                            paged_done: cur_paged_done,
                            non_paged_cursor: cur_np_cursor,
                            require_closed,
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
                proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
                if done {
                    (None, consumed)
                } else {
                    (Some(Maintenance::RollBackSweep { index: next_index }), consumed)
                }
            }
            Maintenance::CommitUpdate { epoch, index } => {
                let (done, next_index, consumed) = self.commit_update_slice(epoch, index, budget);
                proof { super::lemma_reclaim_frame_preserves(*old(self), *self); super::lemma_reclaim_frame_closed_placing(*old(self), *self); }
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
    /// `self.workload.pending_maintenance`. Returns the number of entries processed inline.
    fn run_or_enqueue_maintenance_consumed(
        &mut self,
        item: Maintenance,
        budget: usize,
    ) -> (consumed: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
            consumed <= budget,
    {
        proof {
            reveal(super::pending_maintenance_wf);
        }
        if budget == 0 {
            Self::push_or_coalesce_maintenance(
                &mut self.workload.active_maintenance,
                &mut self.workload.pending_maintenance,
                item,
            );
            return 0;
        }
        let (rem, consumed) = self.step_one_maintenance(item, budget);
        if let Some(pending) = rem {
            proof {
                reveal(super::pending_maintenance_wf);
            }
            Self::push_or_coalesce_maintenance(
                &mut self.workload.active_maintenance,
                &mut self.workload.pending_maintenance,
                pending,
            );
        }
        consumed
    }

    /// Runs `item` inline up to `budget` entries (when `budget > 0`) and queues any remainder in
    /// `self.workload.pending_maintenance`.
    fn run_or_enqueue_maintenance(&mut self, item: Maintenance, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        let _ = self.run_or_enqueue_maintenance_consumed(item, budget);
    }

    /// Closes `region` immediately (marking it closed and returning free units to quota so its
    /// blocks are immediately invisible to foreground reads) and advances eviction of its cached
    /// and imported blocks by up to `budget` entries inline (`usize::MAX` runs synchronously;
    /// smaller budgets enqueue a cursor-based [`Maintenance::CloseRegion`] for
    /// [`Self::step_maintenance`]). Returns the entries processed inline (`<= budget`).
    pub(crate) fn close_region_budgeted(&mut self, region: u8, budget: usize) -> (consumed: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
            consumed <= budget,
    {
        if (region as usize) >= self.topology.regions.len() {
            return 0;
        }
        if budget == usize::MAX {
            self.close_region(region);
            proof {
                super::lemma_reclaim_frame_closed_placing(*old(self), *self);
            }
            return 0;
        }
        // Mark the region closed and return free units immediately so no foreground Pin/Load/Take
        // or List can observe blocks of `region` while bounded maintenance drains them.
        self.close_region_and_return_quota(region);
        let ghost after_close = *self;
        let has_paged = match self.arena_ledger(region) {
            Some(lidx) => {
                proof {
                    self.paging.ledgers.lemma_map_view_at(lidx as int);
                }
                match self.paging.ledgers.val_at(lidx).arena_extents(region as u32) {
                    Some(ext) => !ext.is_empty(),
                    None => false,
                }
            }
            None => false,
        };
        let has_np = self.store.non_paged_region_len(region) > 0;
        if !has_paged && !has_np {
            return 0;
        }
        let item = Maintenance::CloseRegion {
            region,
            next_offset: 0,
            paged_done: !has_paged,
            non_paged_cursor: 0,
            require_closed: true,
        };
        let consumed = self.run_or_enqueue_maintenance_consumed(item, budget);
        proof {
            super::lemma_closed_sessions_placing_clean_trans(*old(self), after_close, *self);
        }
        consumed
    }

    /// Enqueues a bounded [`Maintenance::RollBackSweep`] when trial entries remain to sweep.
    pub(crate) fn enqueue_rollback_sweep(&mut self, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        proof {
            reveal(super::trial_keys_wf);
        }
        if self.store.trial_keys.len() == 0 {
            return;
        }
        self.run_or_enqueue_maintenance(Maintenance::RollBackSweep { index: 0 }, budget);
    }

    /// Advances queued internal maintenance work (`List`, shrinking `Resize`, batch `Evict`,
    /// `CommitUpdate`, `RollBack`, `EvictRegion`) by at most `budget.max(1)` entries.
    ///
    /// Preserves `self.inv()` across every call so high-priority online requests interleave
    /// freely; all completions and freed pages leave through `next_completion()` / `next_asked()`.
    /// Returns `true` iff more maintenance work remains queued.
    pub(crate) fn step_maintenance(&mut self, budget: usize) -> (more: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
    {
        // Hold the active slot and queue in locals while stepping so the termination measure
        // is directly visible without constraining every internal helper on queue identity.
        proof {
            reveal(super::pending_maintenance_wf);
            super::lemma_preserved_refl(*self);
        }
        let mut active = self.workload.active_maintenance.take();
        let mut pending: FifoQueue<Maintenance> = FifoQueue::new();
        core::mem::swap(&mut self.workload.pending_maintenance, &mut pending);

        let mut remaining: usize = if budget == 0 { 1 } else { budget };
        while remaining > 0
            invariant
                self.inv(),
                pending.wf(),
                keeps_held(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::borrows_preserved(*old(self), *self),
                super::live_copies_preserved(*old(self), *self),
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
            let ghost before_step = *self;
            let (rem, consumed) = self.step_one_maintenance(item, remaining);
            proof {
                super::lemma_borrows_preserved_trans(*old(self), before_step, *self);
                super::lemma_live_copies_preserved_trans(*old(self), before_step, *self);
            }
            match rem {
                Some(still) => {
                    Self::rotate_urgent_after_slice(&mut active, &mut pending, still);
                    break;
                }
                None => {
                    if consumed > 0 {
                        remaining = remaining - consumed;
                    }
                }
            }
        }
        // Append/coalesce any items queued during stepping into `(active, pending)`.
        proof {
            reveal(super::pending_maintenance_wf);
        }
        while !self.workload.pending_maintenance.is_empty()
            invariant
                self.inv(),
                self.workload.pending_maintenance.wf(),
                pending.wf(),
                keeps_held(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::borrows_preserved(*old(self), *self),
                super::live_copies_preserved(*old(self), *self),
            decreases self.workload.pending_maintenance.view().len(),
        {
            if let Some(extra) = self.workload.pending_maintenance.pop_front() {
                proof {
                    reveal(super::pending_maintenance_wf);
                }
                let skip = match &extra {
                    Maintenance::ConvergeTarget {
                        queue: None,
                        region,
                        target_bytes,
                        target_units,
                        ..
                    } => {
                        let r_idx = *region as usize;
                        if r_idx < self.topology.regions.len() {
                            match *target_units {
                                Some(tu) => {
                                    if self.has_active_lessee(*region) {
                                        true
                                    } else {
                                        let units = self.topology.regions[r_idx].units();
                                        let target_ok =
                                            match self.topology.regions[r_idx].target_units() {
                                                Some(cur) => units <= cur,
                                                None => true,
                                            };
                                        units <= tu
                                            && target_ok
                                            && !self.region_has_unheld_past(*region, *target_bytes)
                                    }
                                }
                                None => !self.region_has_unheld_past(*region, *target_bytes),
                            }
                        } else {
                            true
                        }
                    }
                    _ => false,
                };
                if !skip {
                    Self::push_or_coalesce_maintenance(&mut active, &mut pending, extra);
                }
            }
            proof {
                reveal(super::pending_maintenance_wf);
            }
        }
        if let Some(new_active) = self.workload.active_maintenance.take() {
            match new_active {
                Maintenance::ConvergeTarget {
                    queue: None,
                    region,
                    target_bytes,
                    target_units,
                    upper_cursor,
                    ..
                } => {
                    Self::coalesce_system_converge(
                        &mut active,
                        &mut pending,
                        region,
                        target_bytes,
                        target_units,
                        upper_cursor,
                    );
                }
                other => {
                    if active.is_none() {
                        active = Some(other);
                    } else {
                        pending.push_back(other);
                    }
                }
            }
        }
        self.workload.active_maintenance = active;
        self.workload.pending_maintenance = pending;
        self.has_pending_maintenance()
    }

    /// Submits a queue-pair request with bounded maintenance work `budget`.
    ///
    /// - Fast-path online requests always complete immediately in O(1).
    /// - O(N) maintenance requests (`Request::List`, ledger-owned shrinking `Request::SetTarget`,
    ///   batch `Request::Evict`) validate R1 request numbering in O(1) at call time, advance up
    ///   to `budget` entries inline (`0` = enqueue without scanning), and queue any remainder for
    ///   [`Self::step_maintenance`].
    pub(crate) fn take_budgeted(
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
        let host = match &request {
            Request::EvictHost { .. } => true,
            _ => false,
        };
        match request {
            Request::List => {
                if self.store.cache.len() == 0 {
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
            Request::Evict { keys } | Request::EvictHost { keys } => {
                if keys.len() == 0 {
                    self.complete(queue, id, Completion::Evicted { keys: Vec::new() });
                    self.settle();
                    return;
                }
                let item = Maintenance::Evict {
                    queue,
                    id,
                    keys,
                    host,
                    next_index: 0,
                    evicted: Vec::new(),
                };
                self.run_or_enqueue_maintenance(item, budget);
            }
            Request::SetTarget { arena, bytes } => {
                if let Some((region, target_units)) = self.set_target_shrink_region(queue, arena, bytes) {
                    self.set_region_target_units(region, None);
                    let item = Maintenance::ConvergeTarget {
                        queue: Some(queue),
                        id,
                        arena,
                        region,
                        target_bytes: bytes,
                        target_units: Some(target_units),
                        upper_cursor: None,
                    };
                    self.run_or_enqueue_maintenance(item, budget);
                } else {
                    let result = self.set_target_inner(queue, id, arena, bytes);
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
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn commit_update_budgeted(&mut self, epoch: u64, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Some(tidx) = self.topology.trial.find(&epoch) {
            self.topology.trial.set_val(tidx, false);
        }
        if self.store.cache.len() == 0 {
            return;
        }
        let item = Maintenance::CommitUpdate { epoch, index: 0 };
        self.run_or_enqueue_maintenance(item, budget);
    }

    /// Rolls back trial epoch `epoch` in O(1) metadata time (when on trial with no open session)
    /// and advances its copy sweep by up to `budget` entries (`0` = enqueue only; remainder
    /// finishes via [`Self::step_maintenance`]).
    pub(crate) fn roll_back_budgeted(&mut self, epoch: u64, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let on_trial = match self.topology.trial_find(epoch) {
            Some(idx) => *self.topology.trial.val_at(idx),
            None => false,
        };
        if on_trial && self.session(epoch).is_none() {
            if let Some(idx) = self.topology.trial_find(epoch) {
                proof {
                    self.topology.trial.lemma_map_view_at(idx as int);
                }
                let ghost pre = *self;
                let _ = self.topology.trial.remove_at(idx);
                proof {
                    assert forall|c: ClientId| #[trigger] self.topology.sessions.map_view().dom().contains(c)
                        implies self.topology.trial.map_view().dom().contains(self.topology.sessions.map_view()[c])
                    by {
                        assert(pre.topology.sessions.dom_spec().contains(c));
                        assert(pre.topology.sessions.map_view()[c] != epoch);
                    };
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
            let item = Maintenance::RollBackSweep { index: 0 };
            self.run_or_enqueue_maintenance(item, budget);
        }
    }

    /// Evicts unheld cached/imported blocks in `region` past `bytes` (when `bytes == 0`, evicts
    /// both device and host copies in `region` for pre-drain before `retire_region`/`end`),
    /// advancing at most `budget` entries inline (`0` = enqueue only; remainder finishes via
    /// [`Self::step_maintenance`]).
    #[cfg(any(verus_keep_ghost, test))]
    pub(crate) fn evict_region_budgeted(&mut self, region: u8, bytes: u64, budget: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if (region as usize) >= self.topology.regions.len() {
            return;
        }
        if bytes == 0 {
            let has_paged = match self.arena_ledger(region) {
                Some(lidx) => {
                    proof {
                        self.paging.ledgers.lemma_map_view_at(lidx as int);
                    }
                    match self.paging.ledgers.val_at(lidx).arena_extents(region as u32) {
                        Some(ext) => !ext.is_empty(),
                        None => false,
                    }
                }
                None => false,
            };
            let has_np = self.store.non_paged_region_len(region) > 0;
            if !has_paged && !has_np {
                return;
            }
            let item = Maintenance::CloseRegion {
                region,
                next_offset: 0,
                paged_done: !has_paged,
                non_paged_cursor: 0,
                require_closed: false,
            };
            self.run_or_enqueue_maintenance(item, budget);
        } else {
            let item = Maintenance::ConvergeTarget {
                queue: None,
                id: RequestId(0),
                arena: region as u32,
                region,
                target_bytes: bytes,
                target_units: None,
                upper_cursor: None,
            };
            self.run_or_enqueue_maintenance(item, budget);
        }
    }
}

} // verus!

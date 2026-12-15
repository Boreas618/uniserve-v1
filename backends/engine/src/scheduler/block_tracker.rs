//! Prefix-block publication, commit-waiting pins, eviction retry queues, and KV block events.
//!
//! Encapsulates three multi-index state machines whose secondary indices must stay synchronized:
//! - [`PublishTable`]: in-flight `Publish`es indexed by `(owner, class, at)`, `owner`, and
//!   committing [`Key`];
//! - [`PinTable`]: admission-map runs waiting for in-flight commits, indexed by blocking [`Key`];
//! - [`EvictionQueue`]: granted reclaims, kept retry sets, and vanished identities.

use std::collections::{HashMap, HashSet, VecDeque};

use hlse_core::serving::{Input, Publish};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::OwnerId;

use super::Scheduler;
use super::catalogue::{Blocks, FastBuildHasher};
use super::serving;

/// A block a `Publish` commits: its owner, class, position and key, the identity the pool's
/// answer gave it (`Some(None)`: not published; `None`: not answered yet), and whether it was
/// taken in place from a lent owner (already offered to the host tier on the lender).
pub(super) struct Committing {
    pub(super) owner: OwnerId,
    pub(super) class: u8,
    pub(super) at: u32,
    pub(super) key: Key,
    pub(super) identity: Option<Option<usize>>,
    pub(super) in_place: bool,
}

/// A `Publish` whose commits the pool has not all answered: its token, per block its owner,
/// class, index, key and the identity the pool's answer gave it (`Some(None)`: not published),
/// and the count of commits still unanswered.
pub(super) struct Publishing {
    pub(super) publish: Publish,
    pub(super) blocks: Vec<Committing>,
    pending: usize,
}

/// A run of shared blocks an admission's `Map` names for a request's owner, from position `at`
/// of `class`, waiting for the commits of its keys (`blocking`) when it cannot be pinned yet. A
/// tail an admission continues from is a run of one key that is cloned into the owner's own pages
/// there (`clone`) rather than pinned.
pub(super) struct Pinning {
    pub(super) request: RequestId,
    pub(super) owner: OwnerId,
    pub(super) class: u8,
    pub(super) at: u32,
    pub(super) keys: Vec<Key>,
    pub(super) clone: bool,
    pub(super) blocking: HashSet<Key>,
}

/// Multi-index table of in-flight `Publish` commits, keeping the `(owner, class, at)` FIFO,
/// per-owner pending count, and per-key committing reference count strictly synchronized.
pub(super) struct PublishTable {
    entries: HashMap<u64, Publishing>,
    next_id: u64,
    by_commit: HashMap<(OwnerId, u8, u32), VecDeque<(u64, usize)>>,
    by_owner: HashMap<OwnerId, usize>,
    committing_keys: HashMap<Key, usize>,
}

impl Default for PublishTable {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            next_id: 1,
            by_commit: HashMap::new(),
            by_owner: HashMap::new(),
            committing_keys: HashMap::new(),
        }
    }
}

/// Outcome of resolving one answered `Request::Commit` in [`PublishTable`].
pub(super) struct ResolvedCommit {
    pub(super) key: Key,
    /// `true` when the last in-flight commit for `key` just finished and waiting pins should wake.
    pub(super) key_cleared: bool,
    /// Completed `Publishing` entry when its last unanswered block just resolved.
    pub(super) completed: Option<Publishing>,
}

impl PublishTable {
    /// Registers a `Publish` whose `blocks` contain at least one unanswered (`None`) commit.
    pub(super) fn insert(&mut self, publish: Publish, blocks: Vec<Committing>) {
        let pub_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let mut pending = 0usize;
        for (block_idx, block) in blocks.iter().enumerate() {
            if block.identity.is_none() {
                pending += 1;
                self.by_commit
                    .entry((block.owner, block.class, block.at))
                    .or_default()
                    .push_back((pub_id, block_idx));
                *self.by_owner.entry(block.owner).or_insert(0) += 1;
                self.record_key(block.key);
            }
        }
        self.entries.insert(
            pub_id,
            Publishing {
                publish,
                blocks,
                pending,
            },
        );
    }

    /// Increments the O(1) in-flight commit count for `key` (also used by cross-group moves).
    pub(super) fn record_key(&mut self, key: Key) {
        *self.committing_keys.entry(key).or_insert(0) += 1;
    }

    /// Decrements the O(1) in-flight commit count for `key`; returns `true` when it reaches zero.
    pub(super) fn finish_key(&mut self, key: Key) -> bool {
        match self.committing_keys.get_mut(&key) {
            Some(count) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => {
                self.committing_keys.remove(&key);
                true
            }
            None => false,
        }
    }

    /// Whether any commit of `key` is currently in flight.
    pub(super) fn is_committing(&self, key: &Key) -> bool {
        self.committing_keys.contains_key(key)
    }

    /// Snapshot iterator over every key that currently has an unanswered `Commit` in flight.
    pub(super) fn committing_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.committing_keys.keys().copied()
    }

    /// Iterates over every `(owner, key)` belonging to an in-flight `Publish` batch (including
    /// commits already answered in the pool whose enclosing `Publish` batch has not yet completed
    /// `publish.learned()` into `entry.binding.shared`).
    pub(super) fn in_flight_owner_keys(&self) -> impl Iterator<Item = (OwnerId, Key)> + '_ {
        self.entries.values().flat_map(|publishing| {
            publishing
                .blocks
                .iter()
                .map(|block| (block.owner, block.key))
        })
    }

    /// Whether `owner` has any unanswered commits in flight.
    pub(super) fn owner_has_pending(&self, owner: OwnerId) -> bool {
        self.by_owner.contains_key(&owner)
    }

    /// Whether no `Publish` has unanswered commits in flight.
    pub(super) fn is_empty(&self) -> bool {
        self.by_owner.is_empty()
    }

    /// Next monotonic publish id to be assigned; every unanswered entry currently registered in
    /// this table has `pub_id < next_id()`.
    pub(super) fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Whether any unanswered `Publish` registered strictly before `watermark` (`pub_id <
    /// watermark`) is still in flight.
    pub(super) fn has_pending_before(&self, watermark: u64) -> bool {
        watermark > 0 && self.entries.keys().any(|&id| id < watermark)
    }

    /// Resolves the oldest unanswered commit for `(owner, class, at)` with `identity`, updating
    /// all secondary indices atomically.
    pub(super) fn complete_commit(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        identity: Option<usize>,
    ) -> Option<ResolvedCommit> {
        let next = match self.by_commit.entry((owner, class, at)) {
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let entry = slot.get_mut().pop_front();
                if slot.get().is_empty() {
                    slot.remove();
                }
                entry
            }
            std::collections::hash_map::Entry::Vacant(_) => None,
        };
        let (pub_id, block_idx) = next?;
        let (key, done) = {
            let waiting = self.entries.get_mut(&pub_id)?;
            let block = &mut waiting.blocks[block_idx];
            block.identity = Some(identity);
            waiting.pending = waiting.pending.saturating_sub(1);
            (block.key, waiting.pending == 0)
        };
        if let Some(count) = self.by_owner.get_mut(&owner) {
            if *count <= 1 {
                self.by_owner.remove(&owner);
            } else {
                *count -= 1;
            }
        }
        let key_cleared = self.finish_key(key);
        let completed = if done {
            self.entries.remove(&pub_id)
        } else {
            None
        };
        Some(ResolvedCommit {
            key,
            key_cleared,
            completed,
        })
    }
}

/// Multi-index table of admission-map pin/clone runs waiting for in-flight commits to settle.
pub(super) struct PinTable {
    runs: HashMap<u64, Pinning>,
    next_id: u64,
    waiters: HashMap<Key, Vec<u64>>,
}

impl Default for PinTable {
    fn default() -> Self {
        Self {
            runs: HashMap::new(),
            next_id: 1,
            waiters: HashMap::new(),
        }
    }
}

impl PinTable {
    /// Registers `run` as waiting on every key in `run.blocking`.
    pub(super) fn insert(&mut self, run: Pinning) {
        let pin_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        for &key in &run.blocking {
            self.waiters.entry(key).or_default().push(pin_id);
        }
        self.runs.insert(pin_id, run);
    }

    /// Clears `key` from all runs waiting on it and returns every run whose last blocker cleared.
    pub(super) fn wake_key(&mut self, key: Key) -> Vec<Pinning> {
        let Some(waiters) = self.waiters.remove(&key) else {
            return Vec::new();
        };
        let mut ready = Vec::new();
        for pin_id in waiters {
            if let Some(run) = self.runs.get_mut(&pin_id) {
                run.blocking.remove(&key);
                if run.blocking.is_empty()
                    && let Some(run) = self.runs.remove(&pin_id)
                {
                    ready.push(run);
                }
            }
        }
        ready
    }

    /// Whether `request` still has at least one commit-blocked pin/clone run waiting.
    pub(super) fn has_pending_for(&self, request: RequestId) -> bool {
        self.runs.values().any(|run| run.request == request)
    }

    /// Drops every waiting run belonging to `request` on preemption, returning their unpinned
    /// spans `(class, at, end)` and pruning stale waiter references.
    pub(super) fn cancel_request(&mut self, request: RequestId) -> Vec<(u8, u32, u32)> {
        let mut dropped_spans = Vec::new();
        let mut removed = Vec::new();
        self.runs.retain(|&pin_id, run| {
            if run.request != request {
                return true;
            }
            let len = u32::try_from(run.keys.len()).unwrap_or(u32::MAX);
            dropped_spans.push((run.class, run.at, run.at.saturating_add(len)));
            removed.push((pin_id, run.blocking.clone()));
            false
        });
        for (pin_id, keys) in removed {
            for key in keys {
                if let Some(ids) = self.waiters.get_mut(&key) {
                    ids.retain(|&id| id != pin_id);
                    if ids.is_empty() {
                        self.waiters.remove(&key);
                    }
                }
            }
        }
        dropped_spans
    }
}

/// FIFO key queue with O(1) membership checks, O(1) deduplicated insertion, and O(1)
/// single-key or set removal (avoiding O(N) `Vec::retain` scans on every `Completion::Committed`
/// and O(N) `HashSet` rebuilds on every `Completion::Evicted`).
#[derive(Default)]
pub(super) struct KeyQueue {
    order: Vec<Key>,
    live: HashSet<Key, FastBuildHasher>,
}

impl KeyQueue {
    pub(super) fn push(&mut self, key: Key) {
        if self.live.insert(key) {
            self.order.push(key);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    pub(super) fn contains(&self, key: &Key) -> bool {
        self.live.contains(key)
    }

    pub(super) fn remove(&mut self, key: &Key) {
        if self.live.remove(key) && self.live.is_empty() {
            self.order.clear();
        }
    }

    pub(super) fn remove_all<S: std::hash::BuildHasher>(&mut self, keys: &HashSet<Key, S>) {
        if self.live.is_empty() || keys.is_empty() {
            return;
        }
        if keys.len() <= self.live.len() {
            for key in keys {
                self.live.remove(key);
            }
        } else {
            self.live.retain(|key| !keys.contains(key));
        }
        if self.live.is_empty() {
            self.order.clear();
        }
    }

    pub(super) fn take(&mut self) -> Vec<Key> {
        if self.live.is_empty() {
            self.order.clear();
            return Vec::new();
        }
        let mut live = std::mem::take(&mut self.live);
        let order = std::mem::take(&mut self.order);
        let mut out = Vec::with_capacity(live.len());
        for key in order {
            if live.remove(&key) {
                out.push(key);
            }
        }
        out
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &Key> {
        self.live.iter()
    }
}

impl Extend<Key> for KeyQueue {
    fn extend<T: IntoIterator<Item = Key>>(&mut self, iter: T) {
        for key in iter {
            self.push(key);
        }
    }
}

/// Eviction batching, in-flight kept-key retries, and vanished-block tracking.
#[derive(Default)]
pub(super) struct EvictionQueue {
    /// The keys of granted reclaims waiting to be submitted together as ring-sized `Evict`
    /// batches.
    pub(super) pending_evicts: KeyQueue,
    /// The keys among `pending_evicts` that maintenance gave up (no online request waits for
    /// their pages), marked as their reclaim is taken and submitted on the cold lane by
    /// `Scheduler::flush_evicts`.
    pub(super) maintenance: HashSet<Key, FastBuildHasher>,
    /// Keys the buffer pool kept while an in-flight batch held their releasing stamp; re-submitted
    /// once a batch completes or pages are freed.
    pub(super) kept: KeyQueue,
    /// Subset of [`Self::kept`] that originated from cold-lane maintenance evictions so retries
    /// remain on [`storage::queue::Lane::Cold`] unless promoted by an online shortage eviction.
    pub(super) kept_maintenance: HashSet<Key, FastBuildHasher>,
    /// Per-key bitmask of worker group indices (`1u64 << group_idx`) whose device copy was
    /// forgotten by `Serving` and queued for eviction, so DP-group shortage checks only treat
    /// evictions belonging to their own group as returning room. Keys without an entry fall back
    /// conservatively to matching every group.
    key_groups: HashMap<Key, u64, FastBuildHasher>,
    /// Machine identities of blocks whose device copies the pool no longer holds (another session
    /// evicted them): their reclaim forgets them without an `Evict`.
    pub(super) vanished: HashSet<usize, FastBuildHasher>,
}

impl EvictionQueue {
    /// Records that a granted reclaim for `key` freed a device block in worker group `group_idx`.
    pub(super) fn record_group(&mut self, key: Key, group_idx: usize) {
        if group_idx < u64::BITS as usize {
            *self.key_groups.entry(key).or_insert(0) |= 1u64 << group_idx;
        } else {
            // More than 64 DP groups on one scheduler: fall back conservatively to all groups.
            self.key_groups.remove(&key);
        }
    }

    /// Whether an in-flight eviction or retry for `key` may free pages in worker group `group_idx`.
    pub(super) fn key_in_group(&self, key: &Key, group_idx: usize) -> bool {
        match self.key_groups.get(key) {
            Some(&mask) if group_idx < u64::BITS as usize => (mask & (1u64 << group_idx)) != 0,
            _ => true,
        }
    }

    /// Whether any queued eviction in `pending_evicts` may free pages in worker group `group_idx`.
    pub(super) fn pending_evicts_for_group(&self, group_idx: usize) -> bool {
        self.pending_evicts
            .iter()
            .any(|key| self.key_in_group(key, group_idx))
    }

    /// Whether any kept eviction retry in `kept` may free pages in worker group `group_idx`.
    pub(super) fn kept_for_group(&self, group_idx: usize) -> bool {
        self.kept
            .iter()
            .any(|key| self.key_in_group(key, group_idx))
    }

    /// Clears recorded group attribution for a key whose device eviction settled.
    pub(super) fn clear_evicted(&mut self, key: &Key) {
        self.key_groups.remove(key);
        self.kept_maintenance.remove(key);
    }

    /// Drops any pending or kept eviction entries for `keys` (for example after a catalogue
    /// listing or shrink confirms the pool already dropped or freshly holds them).
    pub(super) fn clear_retries<S: std::hash::BuildHasher>(&mut self, keys: &HashSet<Key, S>) {
        if keys.is_empty() {
            return;
        }
        self.pending_evicts.remove_all(keys);
        self.kept.remove_all(keys);
        for key in keys {
            self.key_groups.remove(key);
            self.kept_maintenance.remove(key);
        }
    }

    /// Single-key variant of [`Self::clear_retries`] for `Completion::Committed` and `Duplicate`.
    pub(super) fn clear_retry_key(&mut self, key: &Key) {
        self.pending_evicts.remove(key);
        self.kept.remove(key);
        self.key_groups.remove(key);
        self.kept_maintenance.remove(key);
    }
}

/// Owner of published block identities, page-reserve evictions, commit/pin coordination,
/// admission-map tracking, eviction retries, and KV block-event emission state.
pub(super) struct BlockTracker {
    /// The identities and LRU metadata of published blocks.
    pub(super) catalogue: Blocks,
    /// The page reserve's evictions on their way back (`serving::reserve`).
    pub(super) reserve: serving::Reserve,
    /// Commit-blocked admission-map runs and their blocking-key index.
    pub(super) pins: PinTable,
    /// In-flight `Publish` commits and their secondary lookup indices.
    pub(super) publishes: PublishTable,
    /// Eviction batching, kept retries, and vanished blocks.
    pub(super) evicts: EvictionQueue,
    /// Each tail's clone the pool is copying, by the number of its `Clone`.
    pub(super) cloning: HashMap<u64, (OwnerId, u8, u32, Key)>,
    /// Admission maps' pins and clones the pool has not answered whole, by `(owner, class, at)`.
    pub(super) mapping_pins: HashSet<(OwnerId, u8, u32)>,
    /// Positions, by owner, of `(class, first, end)` that an admission map's pin named and the
    /// pool did not pin: a release of the owner leaves them out.
    pub(super) unpinned: HashMap<OwnerId, Vec<(u8, u32, u32)>>,
    /// Owners whose admission map was a miss while their request could not be preempted.
    pub(super) deferred_misses: HashSet<OwnerId>,
    /// Whether active shared-prefix overwritten snapshot anchors may be missing and must be
    /// synchronized before evicting any overwritten class.
    pub(super) shared_snapshot_anchors_dirty: bool,
    /// The blocks of the first appended context a `Publish` named in this pass, whose events are
    /// stated once the pass's tokens are recorded.
    pub(super) offers: Vec<(RequestId, usize, usize, Key)>,
    /// Whether this pass stated a block's event, which a `flush` event then closes.
    pub(super) block_events: bool,
    /// The deployment's KV events endpoint configuration while enabled.
    pub(super) kv_events: Option<proto::config::KvEventsConfig>,
    /// Per-step coalesced cache-delta reporter feeding the leader daemon's `CacheView` when the
    /// deployment runs more than one scheduler.
    pub(super) cache_reporter: CacheReporter,
}

/// Tracks blocks whose device/host presence changed during the current scheduler step so
/// [`Scheduler::flush_cache_deltas`] emits at most one coalesced `Output::CacheDelta` per step
/// (and does zero work while `enabled == false`).
#[derive(Default)]
pub(super) struct CacheReporter {
    pub(super) enabled: bool,
    pub(super) reset_pending: bool,
    pub(super) touched: HashSet<hlse_core::key::Key>,
    pub(super) last_scope: Option<storage::key::CacheKeyScope>,
}

impl BlockTracker {
    pub(super) fn new(kv_events: Option<proto::config::KvEventsConfig>) -> Self {
        Self {
            catalogue: Blocks::default(),
            reserve: serving::Reserve::default(),
            pins: PinTable::default(),
            publishes: PublishTable::default(),
            evicts: EvictionQueue::default(),
            cloning: HashMap::new(),
            mapping_pins: HashSet::new(),
            unpinned: HashMap::new(),
            deferred_misses: HashSet::new(),
            shared_snapshot_anchors_dirty: false,
            offers: Vec::new(),
            // A scheduler that publishes flushes at its first pass, so the probes open its
            // sockets before its first event.
            block_events: kv_events.is_some(),
            kv_events,
            cache_reporter: CacheReporter::default(),
        }
    }
}

impl Scheduler {
    /// `Flush`: every block the scheduler published that no request holds is reclaimed (the
    /// machine grants each no request of its group holds) and evicted.
    pub(super) fn flush(&mut self) {
        let ids = self.blocks.catalogue.published();
        for block in ids {
            self.take(Input::Reclaim { block });
        }
        self.perform();
        self.flush_evicts();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_table_wakes_only_runs_whose_last_blocking_key_clears_and_prunes_cancels() {
        let mut pins = PinTable::default();
        let k1 = Key([1; 32]);
        let k2 = Key([2; 32]);

        pins.insert(Pinning {
            request: RequestId(1),
            owner: OwnerId(10),
            class: 0,
            at: 0,
            keys: vec![k1, k2],
            clone: false,
            blocking: [k1, k2].into_iter().collect(),
        });
        pins.insert(Pinning {
            request: RequestId(2),
            owner: OwnerId(20),
            class: 0,
            at: 4,
            keys: vec![k2],
            clone: false,
            blocking: [k2].into_iter().collect(),
        });

        assert!(pins.has_pending_for(RequestId(1)));
        assert!(pins.has_pending_for(RequestId(2)));

        // Clearing k1 leaves request 1 still waiting on k2.
        assert!(pins.wake_key(k1).is_empty());

        // Cancelling request 2 removes its waiter and returns its span.
        let spans = pins.cancel_request(RequestId(2));
        assert_eq!(spans, vec![(0, 4, 5)]);
        assert!(!pins.has_pending_for(RequestId(2)));

        // Clearing k2 now wakes only request 1.
        let woke = pins.wake_key(k2);
        assert_eq!(woke.len(), 1);
        assert_eq!(woke[0].request, RequestId(1));
        assert!(!pins.has_pending_for(RequestId(1)));
    }

    #[test]
    fn eviction_queue_clear_retries_removes_matching_keys() {
        let mut queue = EvictionQueue::default();
        let k1 = Key([1; 32]);
        let k2 = Key([2; 32]);
        let k3 = Key([3; 32]);
        queue.pending_evicts.extend([k1, k2, k2, k3]);
        queue.kept.extend([k1, k2]);

        queue.clear_retry_key(&k1);
        assert!(!queue.pending_evicts.contains(&k1));
        assert!(queue.pending_evicts.contains(&k2));
        assert!(!queue.kept.contains(&k1));
        assert!(queue.kept.contains(&k2));

        let set: HashSet<Key> = [k2].into_iter().collect();
        queue.clear_retries(&set);
        assert_eq!(queue.pending_evicts.take(), vec![k3]);
        assert!(queue.pending_evicts.is_empty());
        assert!(queue.kept.is_empty());
    }

    #[test]
    fn eviction_queue_handles_large_pending_and_kept_sets_in_linear_time() {
        let mut queue = EvictionQueue::default();
        let n = 10_000u32;
        for i in 0..n {
            let mut bytes = [0u8; 32];
            bytes[..4].copy_from_slice(&i.to_le_bytes());
            let key = Key(bytes);
            queue.pending_evicts.push(key);
            queue.kept.push(key);
            // Duplicate push is deduplicated in O(1).
            queue.kept.push(key);
        }
        // Clear every even key individually (simulating high-frequency commits).
        for i in (0..n).step_by(2) {
            let mut bytes = [0u8; 32];
            bytes[..4].copy_from_slice(&i.to_le_bytes());
            queue.clear_retry_key(&Key(bytes));
        }
        let pending = queue.pending_evicts.take();
        let kept = queue.kept.take();
        assert_eq!(pending.len(), (n / 2) as usize);
        assert_eq!(kept.len(), (n / 2) as usize);
        // FIFO order preserved across remaining odd keys.
        let mut expected_first = [0u8; 32];
        expected_first[..4].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(pending[0], Key(expected_first));
        assert_eq!(kept[0], Key(expected_first));
    }
}

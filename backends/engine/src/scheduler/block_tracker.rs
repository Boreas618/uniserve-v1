//! Prefix-block publication, commit-waiting pins, eviction retry queues, and KV block events.
//!
//! Encapsulates three multi-index state machines whose secondary indices must stay synchronized:
//! - [`PublishTable`]: in-flight `Publish`es indexed by `(owner, class, at)`, `owner`, and
//!   committing [`Key`];
//! - [`PinTable`]: admission-map runs waiting for in-flight commits, indexed by blocking [`Key`];
//! - [`EvictionQueue`]: granted reclaims, kept/aside retry sets, vanished identities, superseded
//!   decode checkpoints, and bounded-wave unlisted forgets.

use std::collections::{HashMap, HashSet, VecDeque};

use hlse_core::serving::{Input, Publish};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::OwnerId;

use super::Scheduler;
use super::catalogue::{Blocks, FastBuildHasher};
use super::serving;

/// Number of superseded decode checkpoints accumulated before automatically triggering one
/// batched `Input::Reclaim` -> `Request::Evict` pass on batch completion (`P0-5`).
pub(super) const SUPERSEDED_RECLAIM_BATCH: usize = 16;

/// Maximum unlisted blocks forgotten per scheduler tick by `Scheduler::forget_unlisted` (`P0-5`).
pub(super) const FORGET_WAVE_BLOCKS: usize = 128;

/// A block a `Publish` commits: its owner, class, position and key, and the identity the pool's
/// answer gave it (`Some(None)`: not published; `None`: not answered yet).
pub(super) type Committing = (OwnerId, u8, u32, Key, Option<Option<usize>>);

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
        for (block_idx, &(block_owner, class, at, key, identity)) in blocks.iter().enumerate() {
            if identity.is_none() {
                pending += 1;
                self.by_commit
                    .entry((block_owner, class, at))
                    .or_default()
                    .push_back((pub_id, block_idx));
                *self.by_owner.entry(block_owner).or_insert(0) += 1;
                self.record_key(key);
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

    /// Whether `owner` has any unanswered commits in flight.
    pub(super) fn owner_has_pending(&self, owner: OwnerId) -> bool {
        self.by_owner.contains_key(&owner)
    }

    /// Iterates `(class, key)` entries in still-unsettled `Publish`es that already obtained a
    /// `Blocks` identity (`Some(Some(_))`) before `publish.learned(ids)` ran.
    pub(super) fn unlearned_identities(&self) -> impl Iterator<Item = (u8, Key)> + '_ {
        self.entries.values().flat_map(|publishing| {
            publishing
                .blocks
                .iter()
                .filter_map(|&(_, class, _, key, id)| id.flatten().map(|_| (class, key)))
        })
    }

    /// Whether no `Publish` has unanswered commits in flight.
    pub(super) fn is_empty(&self) -> bool {
        self.by_owner.is_empty()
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
            block.4 = Some(identity);
            waiting.pending = waiting.pending.saturating_sub(1);
            (block.3, waiting.pending == 0)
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

/// Eviction batching, kept/aside retry queues, vanished-block tracking, superseded decode
/// checkpoints, and bounded-wave unlisted forgets.
#[derive(Default)]
pub(super) struct EvictionQueue {
    /// The keys of granted reclaims waiting to be submitted together as ring-sized `Evict`
    /// batches.
    pub(super) pending_evicts: Vec<Key>,
    /// The keys of granted reclaims the buffer pool kept while a release retired behind batches.
    pub(super) kept: Vec<Key>,
    /// Kept keys asked again while no batch was in flight since the last completed batch or freed
    /// places.
    pub(super) asked_idle: HashSet<Key>,
    /// Keys the pool kept after an idle eviction retry, waiting for a completed batch or freed
    /// places before asking again.
    pub(super) aside: Vec<Key>,
    /// Machine identities of blocks whose device copies the pool no longer holds (another session
    /// evicted them): their reclaim forgets them without an `Evict`.
    pub(super) vanished: HashSet<usize, FastBuildHasher>,
    /// Superseded decode checkpoint block IDs (`Blocks::supersede`) queued for batched
    /// `Input::Reclaim` -> `Request::Evict`.
    pub(super) pending_superseded_reclaims: Vec<usize>,
    /// Unlisted blocks `(block_id, is_tiered)` queued for bounded-wave forgetting
    /// (`FORGET_WAVE_BLOCKS`) after a large `Listing::Shrunk` / catalogue reconciliation.
    pub(super) pending_forgets: VecDeque<(usize, bool)>,
}

impl EvictionQueue {
    /// Drops any pending or retry eviction entries for `keys` (for example after a catalogue
    /// listing or shrink confirms the pool already dropped or freshly holds them).
    pub(super) fn clear_retries<S: std::hash::BuildHasher>(&mut self, keys: &HashSet<Key, S>) {
        if keys.is_empty()
            || (self.pending_evicts.is_empty()
                && self.kept.is_empty()
                && self.aside.is_empty()
                && self.asked_idle.is_empty())
        {
            return;
        }
        self.pending_evicts.retain(|key| !keys.contains(key));
        self.kept.retain(|key| !keys.contains(key));
        self.aside.retain(|key| !keys.contains(key));
        self.asked_idle.retain(|key| !keys.contains(key));
    }

    /// Single-key variant of [`Self::clear_retries`] for `Completion::Committed` and `Duplicate`.
    pub(super) fn clear_retry_key(&mut self, key: &Key) {
        if !self.pending_evicts.is_empty() {
            self.pending_evicts.retain(|k| k != key);
        }
        if !self.kept.is_empty() {
            self.kept.retain(|k| k != key);
        }
        if !self.aside.is_empty() {
            self.aside.retain(|k| k != key);
        }
        if !self.asked_idle.is_empty() {
            self.asked_idle.remove(key);
        }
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
    /// Eviction batching, kept/aside retries, vanished blocks, and wave forgets.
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
    /// synchronized before evicting any overwritten class or sorting pre-detach host reloads.
    pub(super) shared_snapshot_anchors_dirty: bool,
    /// The blocks of the first appended context a `Publish` named in this pass, whose events are
    /// stated once the pass's tokens are recorded.
    pub(super) offers: Vec<(RequestId, usize, usize, Key)>,
    /// Whether this pass stated a block's event, which a `flush` event then closes.
    pub(super) block_events: bool,
    /// The deployment's KV events endpoint configuration while enabled.
    pub(super) kv_events: Option<proto::config::KvEventsConfig>,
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
        }
    }
}

impl Scheduler {
    /// Reclaims queued superseded decode checkpoints (`pending_superseded_reclaims`) via batched
    /// `Input::Reclaim` -> `Request::Evict` once [`SUPERSEDED_RECLAIM_BATCH`] accumulate (or
    /// immediately when `force` is true before `InspectTail` / `DemoteUnheld` / `Drain`).
    /// Skips any block reused by another request (`!is_superseded`) or still actively held.
    pub(in crate::scheduler) fn flush_superseded_reclaims(&mut self, force: bool) {
        if self.blocks.evicts.pending_superseded_reclaims.is_empty()
            || (!force
                && self.blocks.evicts.pending_superseded_reclaims.len() < SUPERSEDED_RECLAIM_BATCH)
        {
            return;
        }
        let blocks = std::mem::take(&mut self.blocks.evicts.pending_superseded_reclaims);
        let mut reclaimed = false;
        for block in blocks {
            if !self.blocks.catalogue.is_superseded(block) {
                continue;
            }
            let Some(key) = self.blocks.catalogue.key_of(block) else {
                continue;
            };
            if (0..self.groups.len()).all(|group| self.effective_holder_count(group, &key) == 0) {
                self.take(Input::Reclaim { block });
                reclaimed = true;
            }
        }
        if reclaimed {
            self.perform();
            self.flush_evicts();
        }
    }

    /// Processes up to [`FORGET_WAVE_BLOCKS`] queued unlisted blocks from `pending_forgets`.
    pub(in crate::scheduler) fn advance_pending_forgets(&mut self) {
        self.drain_pending_forgets(FORGET_WAVE_BLOCKS);
    }

    /// Processes all remaining queued unlisted blocks in `pending_forgets` before a
    /// synchronization boundary (`admit` with waiting arrivals, `InspectTail`, or `DemoteUnheld`).
    pub(in crate::scheduler) fn flush_pending_forgets_all(&mut self) {
        let len = self.blocks.evicts.pending_forgets.len();
        if len > 0 {
            self.drain_pending_forgets(len);
        }
    }

    fn drain_pending_forgets(&mut self, limit: usize) {
        let mut processed = 0usize;
        while processed < limit {
            let Some((block, is_tiered)) = self.blocks.evicts.pending_forgets.pop_front() else {
                break;
            };
            if self.blocks.catalogue.key_of(block).is_none() {
                self.blocks.evicts.vanished.remove(&block);
                continue;
            }
            self.blocks.evicts.vanished.insert(block);
            if is_tiered {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
            processed += 1;
        }
        if processed > 0 {
            self.perform();
        }
    }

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
    fn eviction_queue_clear_retries_removes_matching_keys_across_all_queues() {
        let mut queue = EvictionQueue::default();
        let k1 = Key([1; 32]);
        let k2 = Key([2; 32]);
        queue.pending_evicts.extend([k1, k2]);
        queue.kept.extend([k1, k2]);
        queue.aside.extend([k1, k2]);
        queue.asked_idle.extend([k1, k2]);

        queue.clear_retry_key(&k1);
        assert_eq!(queue.pending_evicts, vec![k2]);
        assert_eq!(queue.kept, vec![k2]);
        assert_eq!(queue.aside, vec![k2]);
        assert!(!queue.asked_idle.contains(&k1));
        assert!(queue.asked_idle.contains(&k2));

        let set: HashSet<Key> = [k2].into_iter().collect();
        queue.clear_retries(&set);
        assert!(queue.pending_evicts.is_empty());
        assert!(queue.kept.is_empty());
        assert!(queue.aside.is_empty());
        assert!(queue.asked_idle.is_empty());
    }
}

//! Request execution registry and owner-index invariant.
//!
//! Owns the execution cache (`RequestId -> Entry`) together with its O(1) reverse owner index
//! (`OwnerId -> RequestId`) so the two tables cannot drift out of sync across admission, owner
//! rebinding during cross-group moves, removal, and fault cleanup. Also owns the associated
//! request-lifecycle queues and sets (`waiting`, `behind_warm_up`, `homes`, `preempted`, and
//! `passed_over`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Instant;

use proto::request::RequestId;
use storage::runtime::{GroupId, OwnerId};

use super::entry::Entry;

/// Tracks the home group index of each admitted request together with a compact change log so
/// incremental schedule-input synchronization can update or remove `(home, request)` hit entries
/// in O(changed) time without rescanning every live request on each step.
#[derive(Default)]
pub(super) struct HomeMap {
    map: HashMap<RequestId, usize>,
    changes: Vec<(RequestId, Option<usize>)>,
}

impl HomeMap {
    pub(super) fn get(&self, id: &RequestId) -> Option<&usize> {
        self.map.get(id)
    }

    pub(super) fn insert(&mut self, id: RequestId, home: usize) -> Option<usize> {
        let prev = self.map.insert(id, home);
        if prev != Some(home) {
            self.changes.push((id, prev));
        }
        prev
    }

    pub(super) fn remove(&mut self, id: &RequestId) -> Option<usize> {
        let prev = self.map.remove(id);
        if prev.is_some() {
            self.changes.push((*id, prev));
        }
        prev
    }

    pub(super) fn iter(&self) -> std::collections::hash_map::Iter<'_, RequestId, usize> {
        self.map.iter()
    }

    pub(super) fn keys(&self) -> std::collections::hash_map::Keys<'_, RequestId, usize> {
        self.map.keys()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.map.clear();
        self.changes.clear();
    }

    pub(super) fn take_changes(&mut self) -> Vec<(RequestId, Option<usize>)> {
        std::mem::take(&mut self.changes)
    }
}

impl<'a> IntoIterator for &'a HomeMap {
    type Item = (&'a RequestId, &'a usize);
    type IntoIter = std::collections::hash_map::Iter<'a, RequestId, usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.iter()
    }
}

/// Delta of request record mutations collected since the last incremental sync into [`super::package::Inputs`].
pub(super) struct RecordDelta {
    pub(super) full_resync: bool,
    pub(super) removed: Vec<RequestId>,
    pub(super) home_changes: Vec<(RequestId, Option<usize>)>,
    pub(super) dirty: HashSet<RequestId>,
}

/// Request-lifecycle tables owned by one [`super::Scheduler`], maintaining a strict bijection
/// between every live `Entry::owner` and the reverse `OwnerId -> RequestId` lookup index.
pub(super) struct RequestRegistry {
    /// The execution cache: each request's immutable inputs and domain bookkeeping, from arrival
    /// to `Forget`.
    cache: HashMap<RequestId, Entry>,
    /// O(1) reverse index mapping every live `Entry::owner` back to its `RequestId`.
    owner_to_request: HashMap<OwnerId, RequestId>,
    /// The requests that arrived and wait for a slot, in arrival order. A request's place here is
    /// the scheduler's record that the serving machine does not hold it yet: its admission takes
    /// the place and states its arrival to the machine, once.
    pub(super) waiting: VecDeque<RequestId>,
    /// Whether an admission of waiting requests is under way (`Scheduler::admit`,
    /// `Scheduler::enter_named`). A request's arrival runs the machine's outputs at once, and
    /// what they do (an import that finds no room gives a follower's slot up, an import that can
    /// never fit ends) asks for admission again: that admission is owed to the one under way.
    pub(super) admitting: bool,
    /// Whether an admission was asked for while one was under way: the one under way runs again
    /// once it ended, over the waiting queue as it then stands.
    pub(super) admission_owed: bool,
    /// Requests of the daemon that took the id of a warm-up request still held, with their event
    /// windows: each arrives once that warm-up request is forgotten.
    pub(super) behind_warm_up: Vec<(
        proto::request::Request,
        NonZeroU32,
        Vec<Arc<proto::MappedMedia>>,
    )>,
    /// The home group (its index in `groups`) of each request the machine holds.
    pub(super) homes: HomeMap,
    /// Since when each ready request has been passed over by every decision lent it while a group
    /// had room (`SchedulerConfig::starvation_timeout`).
    pub(super) passed_over: HashMap<RequestId, Instant>,
    /// Requests currently undergoing cross-group migration (`entry.handoff.moving == true`),
    /// maintained incrementally so steady-state `dispatch` avoids scanning every live request.
    pub(super) moving: HashSet<RequestId>,
    /// Requests whose [`super::package::Inputs`] fields changed since the last schedule sync.
    dirty_records: HashSet<RequestId>,
    /// Requests removed from `cache` since the last schedule sync.
    removed_records: Vec<RequestId>,
    /// Forces a one-time full rebuild of [`super::package::Inputs`] after global transitions
    /// (startup, `Replace`, `Drain`, `Withdraw`, `Invalidate`, `clear_on_fail`).
    records_full_resync: bool,
}

impl Default for RequestRegistry {
    fn default() -> Self {
        Self {
            cache: HashMap::new(),
            owner_to_request: HashMap::new(),
            waiting: VecDeque::new(),
            admitting: false,
            admission_owed: false,
            behind_warm_up: Vec::new(),
            homes: HomeMap::default(),
            passed_over: HashMap::new(),
            moving: HashSet::new(),
            dirty_records: HashSet::new(),
            removed_records: Vec::new(),
            records_full_resync: true,
        }
    }
}

impl RequestRegistry {
    /// Inserts `entry` for `id`, keeping the reverse `owner_to_request` index consistent if an
    /// existing entry is replaced or if `entry` already carries an owner.
    pub(super) fn insert(&mut self, id: RequestId, entry: Entry) -> Option<Entry> {
        let new_owner = entry.owner.map(|(owner, _)| owner);
        let replaced = self.cache.insert(id, entry);
        if let Some(previous) = replaced.as_ref().and_then(|e| e.owner).map(|(o, _)| o) {
            self.owner_to_request.remove(&previous);
        }
        if let Some(owner) = new_owner {
            self.owner_to_request.insert(owner, id);
        }
        self.dirty_records.insert(id);
        replaced
    }

    /// Updates request `id`'s buffer-pool owner, keeping the O(1) `owner_to_request` index synced.
    pub(super) fn set_owner(&mut self, id: RequestId, owner: OwnerId, group: GroupId) {
        if let Some(entry) = self.cache.get_mut(&id) {
            if let Some((previous, _)) = entry.owner.replace((owner, group))
                && previous != owner
            {
                self.owner_to_request.remove(&previous);
            }
            self.owner_to_request.insert(owner, id);
        }
    }

    /// Clears `owner` from request `id` if it is currently bound to `owner` (for example after an
    /// `Attach` refusal/shortage where the buffer pool never created the owner), keeping
    /// `owner_to_request` synced so `forget` never emits a doomed `Detach`.
    pub(super) fn clear_owner(&mut self, id: RequestId, owner: OwnerId) {
        if let Some(entry) = self.cache.get_mut(&id)
            && entry.owner.is_some_and(|(current, _)| current == owner)
        {
            entry.owner = None;
        }
        if self.owner_to_request.get(&owner) == Some(&id) {
            self.owner_to_request.remove(&owner);
        }
    }

    /// Removes request `id` from the execution cache, keeping `owner_to_request` in sync.
    pub(super) fn remove(&mut self, id: RequestId) -> Option<Entry> {
        let entry = self.cache.remove(&id)?;
        if let Some((owner, _)) = entry.owner {
            self.owner_to_request.remove(&owner);
        }
        self.moving.remove(&id);
        self.dirty_records.remove(&id);
        self.removed_records.push(id);
        Some(entry)
    }

    /// Marks `id` as needing an incremental field/hit refresh before the next schedule/allocator
    /// call.
    #[inline]
    pub(super) fn mark_record_dirty(&mut self, id: RequestId) {
        if !self.records_full_resync {
            self.dirty_records.insert(id);
        }
    }

    /// Requests a one-time full rebuild of schedule/allocator inputs on the next sync.
    #[inline]
    pub(super) fn mark_records_full_resync(&mut self) {
        self.records_full_resync = true;
        self.dirty_records.clear();
        self.removed_records.clear();
        let _ = self.homes.take_changes();
    }

    /// Drains all pending incremental schedule-input changes since the previous sync.
    pub(super) fn take_record_delta(&mut self) -> RecordDelta {
        let full_resync = std::mem::take(&mut self.records_full_resync);
        let removed = std::mem::take(&mut self.removed_records);
        let home_changes = self.homes.take_changes();
        let dirty = std::mem::take(&mut self.dirty_records);
        RecordDelta {
            full_resync,
            removed,
            home_changes,
            dirty,
        }
    }

    /// Prunes `self.moving` against live `entry.handoff.moving` flags in O(moving.len()) time
    /// (zero work in steady state when no cross-group moves are active).
    pub(super) fn prune_moving(&mut self) {
        if self.moving.is_empty() {
            return;
        }
        let cache = &self.cache;
        self.moving
            .retain(|id| cache.get(id).is_some_and(|e| e.handoff.moving));
    }

    /// Looks up the request currently bound to `owner` in O(1).
    pub(super) fn request_of(&self, owner: OwnerId) -> Option<RequestId> {
        self.owner_to_request.get(&owner).copied()
    }

    pub(super) fn get(&self, id: &RequestId) -> Option<&Entry> {
        self.cache.get(id)
    }

    pub(super) fn get_mut(&mut self, id: &RequestId) -> Option<&mut Entry> {
        self.cache.get_mut(id)
    }

    pub(super) fn contains_key(&self, id: &RequestId) -> bool {
        self.cache.contains_key(id)
    }

    pub(super) fn len(&self) -> usize {
        self.cache.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &RequestId> {
        self.cache.keys()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&RequestId, &Entry)> {
        self.cache.iter()
    }

    /// Whether no request is held in the execution cache, waiting for a slot, queued behind a
    /// warm-up request, or assigned a home group.
    pub(super) fn is_idle(&self) -> bool {
        self.cache.is_empty()
            && self.waiting.is_empty()
            && self.behind_warm_up.is_empty()
            && self.homes.is_empty()
    }

    /// Drops all per-request lifecycle tables after an unrecoverable fault so no stale home,
    /// preemption, starvation, warm-up, or migration state survives.
    pub(super) fn clear_on_fail(&mut self) {
        self.cache.clear();
        self.owner_to_request.clear();
        self.waiting.clear();
        self.behind_warm_up.clear();
        self.homes.clear();
        self.passed_over.clear();
        self.moving.clear();
        self.mark_records_full_resync();
    }
}

impl<'a> IntoIterator for &'a RequestRegistry {
    type Item = (&'a RequestId, &'a Entry);
    type IntoIter = std::collections::hash_map::Iter<'a, RequestId, Entry>;

    fn into_iter(self) -> Self::IntoIter {
        self.cache.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::request::GenerationRequest;

    fn sample_entry(id: u64) -> Entry {
        let req = GenerationRequest {
            request_id: RequestId(id),
            trace: 0,
            prompt_token_ids: vec![1; 4],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 4,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: std::collections::BTreeMap::new(),
        };
        Entry::new(req, 1, Instant::now(), 8, false)
    }

    #[test]
    fn owner_index_stays_synchronized_across_bind_rebind_and_remove() {
        let mut registry = RequestRegistry::default();
        assert!(registry.is_idle());

        let id = RequestId(42);
        registry.insert(id, sample_entry(42));
        assert!(!registry.is_idle());
        assert_eq!(registry.request_of(OwnerId(10)), None);

        registry.set_owner(id, OwnerId(10), GroupId(0));
        assert_eq!(registry.request_of(OwnerId(10)), Some(id));
        assert_eq!(
            registry.get(&id).and_then(|e| e.owner),
            Some((OwnerId(10), GroupId(0)))
        );

        // Rebinding to a new owner on cross-group move retires the old reverse entry.
        registry.set_owner(id, OwnerId(11), GroupId(1));
        assert_eq!(registry.request_of(OwnerId(10)), None);
        assert_eq!(registry.request_of(OwnerId(11)), Some(id));

        let removed = registry.remove(id);
        assert!(removed.is_some());
        assert_eq!(registry.request_of(OwnerId(11)), None);
        assert!(registry.is_idle());
    }

    #[test]
    fn clear_on_fail_purges_entries_owners_and_waiting_queue() {
        let mut registry = RequestRegistry::default();
        let id = RequestId(7);
        registry.insert(id, sample_entry(7));
        registry.set_owner(id, OwnerId(99), GroupId(0));
        registry.waiting.push_back(RequestId(8));

        registry.clear_on_fail();
        assert!(registry.is_empty());
        assert!(registry.waiting.is_empty());
        assert_eq!(registry.request_of(OwnerId(99)), None);
    }
}

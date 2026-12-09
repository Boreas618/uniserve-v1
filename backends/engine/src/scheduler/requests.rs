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

/// Request-lifecycle tables owned by one [`super::Scheduler`], maintaining a strict bijection
/// between every live `Entry::owner` and the reverse `OwnerId -> RequestId` lookup index.
#[derive(Default)]
pub(super) struct RequestRegistry {
    /// The execution cache: each request's immutable inputs and domain bookkeeping, from arrival
    /// to `Forget`.
    cache: HashMap<RequestId, Entry>,
    /// O(1) reverse index mapping every live `Entry::owner` back to its `RequestId`.
    owner_to_request: HashMap<OwnerId, RequestId>,
    /// The requests that arrived and wait for a slot, in arrival order.
    pub(super) waiting: VecDeque<RequestId>,
    /// Requests of the daemon that took the id of a warm-up request still held, with their event
    /// windows: each arrives once that warm-up request is forgotten.
    pub(super) behind_warm_up: Vec<(
        proto::request::Request,
        NonZeroU32,
        Vec<Arc<proto::MappedMedia>>,
    )>,
    /// The home group (its index in `groups`) of each request the machine holds.
    pub(super) homes: HashMap<RequestId, usize>,
    /// The requests the scheduler preempted, for room or by a replacement of the declarations,
    /// and has not admitted again.
    pub(super) preempted: HashSet<RequestId>,
    /// Since when each ready request has been passed over by every decision lent it while a group
    /// had room (`SchedulerConfig::starvation_timeout`).
    pub(super) passed_over: HashMap<RequestId, Instant>,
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

    /// Removes request `id` from the execution cache, keeping `owner_to_request` in sync.
    pub(super) fn remove(&mut self, id: RequestId) -> Option<Entry> {
        let entry = self.cache.remove(&id)?;
        if let Some((owner, _)) = entry.owner {
            self.owner_to_request.remove(&owner);
        }
        Some(entry)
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

    /// Drops cached entries, owner mappings, and waiting requests after an unrecoverable fault.
    pub(super) fn clear_on_fail(&mut self) {
        self.cache.clear();
        self.owner_to_request.clear();
        self.waiting.clear();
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

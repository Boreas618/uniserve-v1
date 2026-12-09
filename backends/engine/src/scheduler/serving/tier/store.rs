//! Host-tier prefix storing, copy-budget wave pacing, and demotion replies.

use std::collections::{HashSet, VecDeque};

use crossbeam_channel::Sender;
use hlse_core::serving::{Input, Store};
use storage::Key;
use storage::runtime::{self, Completion};

use super::{DEMOTE_UNHELD_WAVE_BLOCKS, DemoteUnheld};
use crate::scheduler::serving::StoreEnd;
use crate::scheduler::{Scheduler, types};

impl Scheduler {
    /// Follows the host tier's stores: the pool answers a `Store` with the copy its workers carry
    /// out with the next batch of the group (a batch of no rows when the group forms none: a
    /// stopping engine's last blocks are copied all the same), whose `Finish` is answered `Stored`
    /// once the host holds them; with `Stored` at once when it copies nothing (the host holds the
    /// block already, another store fills it, or the pool holds no device copy to store); or with
    /// a refusal, or `Shortage` when the host region has no room. Every answer ends the store of
    /// each key it names: a key the host then holds answers the machine's `Store` of it, one the
    /// pool copied nothing for answers none and is not offered again, and one refused, short of
    /// room or whose copy failed answers none and may be offered again.
    pub(in crate::scheduler::serving) fn store_copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        match (request, completion) {
            // A host-tier block's load into a waiting request's owner: copied by the group's
            // workers with their next batch, its `Finish` answered `Loaded` once the owner's
            // pages hold it.
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Copy { group, .. },
            ) => {
                self.tier
                    .load_copies
                    .insert(number.0, (*owner, *class, *at));
                self.exec.pending_carriers.insert(*group, true);
            }
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Loaded,
            ) => self.loaded(*owner, *class, *at, Some(false)),
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Shortage { .. },
            ) => self.load_short(*owner, *class, *at),
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Refused { .. } | Completion::Done,
            ) => self.loaded(*owner, *class, *at, None),
            (Some(runtime::Request::Evict { .. }), Completion::Evicted { keys })
                if !keys.is_empty() =>
            {
                self.load_room();
            }
            (Some(runtime::Request::Release { owner, .. }), completion) => {
                self.switch_host_detach_released(*owner);
                if matches!(completion, Completion::Done) {
                    self.load_room();
                }
            }
            (Some(runtime::Request::Detach { .. }), Completion::Done) => {
                self.load_room();
            }
            (Some(runtime::Request::Resize { .. }), Completion::Resized { .. }) => {
                self.load_room();
            }
            (Some(runtime::Request::Finish { copy, .. }), completion)
                if self.tier.load_copies.contains_key(&copy.0) =>
            {
                if let Some((owner, class, at)) = self.tier.load_copies.remove(&copy.0) {
                    let ok = matches!(completion, Completion::Loaded | Completion::Duplicate);
                    self.loaded(owner, class, at, ok.then_some(true));
                }
            }
            (
                Some(runtime::Request::Store { keys, .. }),
                Completion::Copy {
                    group,
                    keys: copied,
                    ..
                },
            ) => {
                if copied.len() < keys.len() {
                    let copied_set: HashSet<Key> = copied.iter().copied().collect();
                    let skipped: Vec<(Key, StoreEnd)> = keys
                        .iter()
                        .filter(|key| !copied_set.contains(key))
                        .map(|key| (*key, StoreEnd::Skipped))
                        .collect();
                    self.stored(skipped);
                }
                self.tier.store_copies.insert(number.0, copied.clone());
                // Background D2H `Store` copies piggyback on the next real decode batch while
                // `in_flight > 0` (landing asynchronously via the runner's lander thread without
                // firing a synchronous empty carrier that blocks `Job::Stamp`), and still launch
                // an immediate empty carrier whenever the group is idle (`in_flight == 0`).
                self.exec.pending_carriers.entry(*group).or_insert(false);
            }
            // Answered at once, the store copied nothing but the keys it names.
            (Some(runtime::Request::Store { keys, .. }), Completion::Stored { keys: held }) => {
                let held_set: HashSet<Key> = held.iter().copied().collect();
                self.stored(keys.iter().map(|key| {
                    let end = if held_set.contains(key) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Skipped
                    };
                    (*key, end)
                }));
            }
            // A refusal, a host region short of room, or any other answer ends the store
            // without a copy.
            (Some(runtime::Request::Store { keys, .. }), _) => {
                self.stored(keys.iter().map(|key| (*key, StoreEnd::Failed)));
            }
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                // The answer to a store's `Finish` names no key: the copy's are those of its
                // `Store`.
                if let Some(keys) = self.tier.store_copies.remove(&copy.0) {
                    let end = if matches!(completion, Completion::Stored { .. }) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Failed
                    };
                    self.stored(keys.into_iter().map(|key| (key, end)));
                }
            }
            _ => {}
        }
    }

    /// The stores of `ended`'s keys ended as each states: the host holds a key's copy and the
    /// machine's `Store` of it is answered, or the store ended without one and the `Store` is
    /// dropped (its key offered again later only after a failure). A `Demote` whose stores all
    /// ended is replied to with the blocks it demoted, and a drain no store holds back any more
    /// is responded to.
    pub(in crate::scheduler::serving) fn stored(
        &mut self,
        ended: impl IntoIterator<Item = (Key, StoreEnd)>,
    ) {
        let mut offload_drained = false;
        let mut completed_eviction_demotes: Vec<(usize, usize, u8)> = Vec::new();
        for (key, end) in ended {
            let block_bytes = self
                .tier
                .store_key_bytes
                .get(&key)
                .map_or(0, |&(_, bytes)| bytes);
            if let Some((group, bytes)) = self.tier.store_key_bytes.remove(&key)
                && let Some(in_flight) = self.tier.store_bytes_in_flight.get_mut(&group)
            {
                *in_flight = in_flight.saturating_sub(bytes);
                if *in_flight == 0 {
                    self.tier.store_bytes_in_flight.remove(&group);
                }
            }
            let Some(store) = self.tier.storing.remove(&key) else {
                self.tier.eviction_demotes.remove(&key);
                continue;
            };
            let block = store.block();
            let group_index = usize::try_from(store.group()).ok();
            let demotes = store.demotes();
            let class = self.blocks.catalogue.class_of(block).unwrap_or(0);
            let was_eviction_demote = self.tier.eviction_demotes.remove(&key);
            let was_demote_unheld = self
                .tier
                .demoting_unheld
                .as_mut()
                .is_some_and(|demote| demote.pending.remove(&key));
            let measured_bytes = if block_bytes > 0 {
                block_bytes
            } else {
                self.class_block_bytes(class)
            };
            match end {
                StoreEnd::Held => self.take(store.stored()),
                StoreEnd::Skipped => {}
                StoreEnd::Failed => {
                    self.tier.offered.remove(&key);
                }
            }
            if was_eviction_demote || was_demote_unheld {
                match end {
                    StoreEnd::Held if !demotes => {
                        // An async write-through store was already in flight when device eviction
                        // pressure or switch-reclaim tail offload picked this block; now that the
                        // host holds it, synchronously demote its device copy while keeping the
                        // host tier entry.
                        self.take(Input::Demote { block });
                    }
                    StoreEnd::Held => {}
                    StoreEnd::Skipped | StoreEnd::Failed => {
                        // Host tier skipped, is full, or refused the store; fall back to direct
                        // GPU reclaim so device eviction pressure and switch-reclaim tail offloads
                        // always make forward progress instead of leaving unheld blocks pinned in
                        // the tail.
                        self.take(Input::Reclaim { block });
                    }
                }
            }
            if was_eviction_demote && let Some(index) = group_index {
                completed_eviction_demotes.push((index, block, class));
            }
            if let Some((_, pending, demoted)) = self.tier.demoting.as_mut()
                && pending.remove(&key)
                && end == StoreEnd::Held
            {
                *demoted += 1;
            }
            if was_demote_unheld && let Some(demote) = self.tier.demoting_unheld.as_mut() {
                match end {
                    StoreEnd::Held => {
                        demote.blocks += 1;
                        demote.bytes = demote.bytes.saturating_add(measured_bytes);
                        let idx = usize::from(class);
                        if demote.by_class.len() <= idx {
                            demote.by_class.resize(idx + 1, 0);
                        }
                        demote.by_class[idx] = demote.by_class[idx].saturating_add(1);
                    }
                    StoreEnd::Failed => {
                        demote.host_full_classes.insert(class);
                    }
                    StoreEnd::Skipped => {}
                }
            }
            offload_drained |= self.bounds_stored(&key, end == StoreEnd::Failed);
        }
        // The reclaimed blocks whose stores ended give their device pages back now.
        if !self.tier.behind_stores.is_empty() {
            let storing = &self.tier.storing;
            let (waiting, ended): (Vec<storage::Key>, Vec<storage::Key>) =
                std::mem::take(&mut self.tier.behind_stores)
                    .into_iter()
                    .partition(|key| storing.contains_key(key));
            self.tier.behind_stores = waiting;
            if !ended.is_empty() {
                self.submit_evicts(ended);
            }
        }
        self.perform();
        for (index, block, class) in completed_eviction_demotes {
            if self.blocks.catalogue.key_of(block).is_some() {
                continue;
            }
            let Some(completed) = self
                .groups
                .get(index)
                .map(|group| group.submitted.saturating_sub(u64::from(group.in_flight)))
            else {
                continue;
            };
            if let Some(places) = self.eviction_places_for_class(index, class) {
                self.blocks.reserve.evicted(index, completed, &places);
            }
        }
        self.flush_evicts();
        if offload_drained {
            self.approach_bounds(None);
        }
        self.advance_demote_unheld();
        self.reply_to_demote();
        self.yield_kept();
        self.respond_to_drain();
    }

    /// Replies to the `Demote` or `DemoteUnheld` under way once every store it issued ended.
    pub(in crate::scheduler) fn reply_to_demote(&mut self) {
        if self
            .tier
            .demoting
            .as_ref()
            .is_some_and(|(_, pending, _)| pending.is_empty())
            && let Some((reply, _, demoted)) = self.tier.demoting.take()
        {
            let _ = reply.send(demoted);
        }
        if self.tier.demoting_unheld.as_ref().is_some_and(|demote| {
            demote.reclaims.is_empty() && demote.demotes.is_empty() && demote.pending.is_empty()
        }) && let Some(demote) = self.tier.demoting_unheld.take()
        {
            let _ = demote.reply.send(types::DemotedUnheld {
                blocks: demote.blocks,
                bytes: demote.bytes,
                by_class: demote.by_class,
            });
        }
    }

    /// `Store`: queues the block for a `copy_budget`-paced host-tier `Request::Store` wave grouped
    /// by `(group, class)` ([`Scheduler::flush_stores`]), returning the queued key when accepted.
    pub(in crate::scheduler::serving) fn store(&mut self, store: Store) -> Option<Key> {
        let key = Key(store.digest().0);
        // The machine names a group by its index among the scheduler's groups.
        let group = usize::try_from(store.group())
            .ok()
            .and_then(|index| self.groups.get(index))
            .map(|group| group.id())?;
        let class = self.blocks.catalogue.class_of(store.block()).unwrap_or(0);
        self.tier.storing.insert(key, store);
        self.tier
            .pending_stores
            .entry((group, class))
            .or_default()
            .push_back(key);
        Some(key)
    }

    /// Submits batched `Request::Store` waves within each group's remaining `copy_budget` so
    /// copies start immediately on the next batch instead of queueing thousands of individual
    /// `Store` requests whose copy timeouts expire while waiting behind `copy_budget`.
    pub(in crate::scheduler) fn flush_stores(&mut self) {
        /// Upper bound on keys per batched `Request::Store` wave so a near-full host tier only
        /// rejects at most one modest wave on shortage.
        const MAX_STORE_WAVE_KEYS: usize = 64;

        if self.tier.pending_stores.is_empty() {
            return;
        }
        let max_ring_keys = self.pair.max_store_keys();
        let buckets: Vec<(runtime::GroupId, u8)> =
            self.tier.pending_stores.keys().copied().collect();
        for (group, class) in buckets {
            let block_bytes = self.class_block_bytes(class).max(1);
            let in_flight = self
                .tier
                .store_bytes_in_flight
                .get(&group)
                .copied()
                .unwrap_or(0);
            let remaining = self.policy.budget.copy_budget.saturating_sub(in_flight);
            let by_budget = if in_flight == 0 {
                usize::try_from(remaining / block_bytes)
                    .unwrap_or(usize::MAX)
                    .max(1)
            } else {
                usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
            };
            let limit = by_budget.min(max_ring_keys).min(MAX_STORE_WAVE_KEYS);
            if limit == 0 {
                continue;
            }
            let mut keys = Vec::with_capacity(limit);
            let empty = if let Some(queue) = self.tier.pending_stores.get_mut(&(group, class)) {
                while keys.len() < limit {
                    let Some(key) = queue.pop_front() else {
                        break;
                    };
                    keys.push(key);
                }
                queue.is_empty()
            } else {
                true
            };
            if empty {
                self.tier.pending_stores.remove(&(group, class));
            }
            if !keys.is_empty() {
                let wave_bytes = (keys.len() as u64).saturating_mul(block_bytes);
                for &key in &keys {
                    self.tier.store_key_bytes.insert(key, (group, block_bytes));
                }
                let entry = self.tier.store_bytes_in_flight.entry(group).or_default();
                *entry = entry.saturating_add(wave_bytes);
                self.pair.submit(runtime::Request::Store {
                    group,
                    keys,
                    tier: runtime::Medium::Host,
                });
            }
        }
    }

    /// `Demote`: every published block the host tier does not hold yet (one the write policy
    /// has not offered) is stored there, and the reply, the blocks stored, waits until those
    /// stores ended. A deployment without a host tier demotes nothing.
    pub(in crate::scheduler) fn demote(&mut self, reply: Sender<u32>) {
        if self.tier.hosted.is_empty() && self.tier.switch_hosted.is_empty() {
            let _ = reply.send(0);
            return;
        }
        if let Some((earlier, _, demoted)) = self.tier.demoting.take() {
            let _ = earlier.send(demoted);
        }
        let issued = self.store_unoffered();
        self.tier.demoting = Some((reply, issued, 0));
        self.reply_to_demote();
    }

    /// `DemoteUnheld`: reclaims superseded decode checkpoints and sub-block tails in `unheld_keys`
    /// directly via `Input::Reclaim`, and offloads remaining **unheld** published full blocks
    /// (`holder_count == 0`) of classes in `hosted ∪ switch_hosted` to the host tier via
    /// `Input::Demote`, streaming in bounded [`DEMOTE_UNHELD_WAVE_BLOCKS`] waves and replying with
    /// [`types::DemotedUnheld`] once all queued actions and host stores finish.
    pub(in crate::scheduler) fn demote_unheld(
        &mut self,
        _region: u8,
        unheld_keys: &[Key],
        reply: Sender<types::DemotedUnheld>,
    ) {
        if unheld_keys.is_empty() {
            let _ = reply.send(types::DemotedUnheld::default());
            return;
        }
        if let Some(earlier) = self.tier.demoting_unheld.take() {
            let _ = earlier.reply.send(types::DemotedUnheld {
                blocks: earlier.blocks,
                bytes: earlier.bytes,
                by_class: earlier.by_class,
            });
        }
        let mut reclaims = VecDeque::new();
        let mut demotes = VecDeque::new();
        let mut pending = HashSet::new();
        let mut seen = HashSet::new();
        let contexts = self.serving.contexts();
        for group in 0..self.groups.len() {
            for &key in unheld_keys {
                let digest = hlse_core::key::Key(key.0);
                let Some(shared) = contexts.shared_entry(group, &digest) else {
                    continue;
                };
                let Some(block) = shared.id else {
                    continue;
                };
                let Some(&class) = self.arenas.contexts.get(shared.ctx) else {
                    continue;
                };
                if self.effective_holder_count(group, &key) != 0 || !seen.insert(key) {
                    continue;
                }
                if self.blocks.catalogue.is_superseded(block)
                    || self.blocks.catalogue.is_tail(block)
                {
                    reclaims.push_back(block);
                    continue;
                }
                if !self.tier.has_host_class(class) {
                    continue;
                }
                if self.tier.storing.contains_key(&key) {
                    pending.insert(key);
                } else {
                    demotes.push_back((block, key));
                }
            }
        }
        self.tier.demoting_unheld = Some(DemoteUnheld {
            reply,
            reclaims,
            demotes,
            pending,
            host_full_classes: HashSet::new(),
            blocks: 0,
            bytes: 0,
            by_class: Vec::new(),
        });
        self.advance_demote_unheld();
    }

    /// Advances an active [`DemoteUnheld`] by at most [`DEMOTE_UNHELD_WAVE_BLOCKS`] actions while
    /// keeping queued host-tier stores bounded by [`DEMOTE_UNHELD_WAVE_BLOCKS`], then checks
    /// completion via [`Scheduler::reply_to_demote`].
    pub(in crate::scheduler) fn advance_demote_unheld(&mut self) {
        if self.tier.demoting_unheld.is_none() {
            return;
        }
        let store_budget = DEMOTE_UNHELD_WAVE_BLOCKS.saturating_sub(self.tier.queued_store_count());
        let mut wave_reclaims = Vec::new();
        let mut wave_demotes = Vec::new();
        let mut host_full_classes = HashSet::new();
        if let Some(demote) = self.tier.demoting_unheld.as_mut() {
            host_full_classes = demote.host_full_classes.clone();
            while wave_reclaims.len() < DEMOTE_UNHELD_WAVE_BLOCKS {
                let Some(block) = demote.reclaims.pop_front() else {
                    break;
                };
                wave_reclaims.push(block);
            }
            let wave_remaining = DEMOTE_UNHELD_WAVE_BLOCKS.saturating_sub(wave_reclaims.len());
            let mut stores_queued = 0usize;
            while wave_demotes.len() < wave_remaining {
                let Some(&(block, _)) = demote.demotes.front() else {
                    break;
                };
                let is_full = self
                    .blocks
                    .catalogue
                    .class_of(block)
                    .is_some_and(|class| host_full_classes.contains(&class));
                if !is_full && stores_queued >= store_budget {
                    break;
                }
                let Some(item) = demote.demotes.pop_front() else {
                    break;
                };
                if !is_full {
                    stores_queued += 1;
                }
                wave_demotes.push(item);
            }
        }
        if !wave_reclaims.is_empty() || !wave_demotes.is_empty() {
            let mut already_storing = Vec::new();
            let mut issued = HashSet::new();
            for block in wave_reclaims {
                if self.blocks.catalogue.key_of(block).is_some() {
                    self.take(Input::Reclaim { block });
                }
            }
            for (block, key) in wave_demotes {
                if self.blocks.catalogue.key_of(block).is_none() {
                    continue;
                }
                if self.tier.storing.contains_key(&key) {
                    already_storing.push(key);
                    continue;
                }
                if (0..self.groups.len()).any(|group| self.effective_holder_count(group, &key) != 0)
                {
                    continue;
                }
                let host_full = self
                    .blocks
                    .catalogue
                    .class_of(block)
                    .is_some_and(|class| host_full_classes.contains(&class));
                if host_full {
                    self.take(Input::Reclaim { block });
                } else {
                    self.tier.offered.insert(key);
                    self.take(Input::Demote { block });
                }
            }
            self.perform_into(Some(&mut issued));
            if let Some(demote) = self.tier.demoting_unheld.as_mut() {
                demote.pending.extend(issued);
                demote.pending.extend(already_storing);
            }
            self.flush_stores();
            self.flush_evicts();
        }
        self.reply_to_demote();
    }

    /// Stores to the host tier every published block the write policy has not offered it; the
    /// keys of the stores this issued (a block of a class without a host tier issues none).
    fn store_unoffered(&mut self) -> HashSet<Key> {
        let unoffered: Vec<(usize, Key)> = self
            .blocks
            .catalogue
            .published_keys()
            .into_iter()
            .filter(|(_, key)| !self.tier.offered.contains(key))
            .collect();
        let mut issued = HashSet::new();
        for (block, key) in unoffered {
            self.tier.offered.insert(key);
            self.take(Input::Store { block });
        }
        self.perform_into(Some(&mut issued));
        self.flush_stores();
        issued
    }

    /// The host-tier stores that keep every published block's KV: those [`Self::store_unoffered`]
    /// issues now, and those of published blocks already under way.
    pub(in crate::scheduler) fn store_published(&mut self) -> HashSet<Key> {
        let mut keys = self.store_unoffered();
        keys.extend(
            self.blocks
                .catalogue
                .published_keys()
                .into_iter()
                .map(|(_, key)| key)
                .filter(|key| self.tier.storing.contains_key(key)),
        );
        keys
    }
}

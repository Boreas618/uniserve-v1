//! Host-tier prefix storing, copy-budget wave pacing, and demotion replies.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crossbeam_channel::Sender;
use hlse_core::serving::{Input, Store};
use storage::Key;
use storage::runtime::{self, Completion, GroupId};

use super::{DemoteUnheld, QueuedDemote};
use crate::scheduler::serving::StoreEnd;
use crate::scheduler::{Scheduler, WorkerGroup, types};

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
                    .insert(number.0, (*group, *owner, *class, *at));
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
            (Some(runtime::Request::Release { .. }), Completion::Done) => {
                self.load_room();
            }
            (Some(runtime::Request::Detach { .. }), Completion::Done) => {
                self.load_room();
            }
            (Some(runtime::Request::SetTarget { .. }), Completion::Resized { .. }) => {
                self.load_room();
            }
            (Some(runtime::Request::Finish { copy, .. }), completion)
                if self.tier.load_copies.contains_key(&copy.0) =>
            {
                if let Some((_, owner, class, at)) = self.tier.load_copies.remove(&copy.0) {
                    self.evict_kept();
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
                let class = copied
                    .first()
                    .or_else(|| keys.first())
                    .and_then(|key| self.tier.storing.get(key))
                    .and_then(|store| self.blocks.catalogue.class_of(store.block()))
                    .unwrap_or(0);
                if copied.len() < keys.len() {
                    let copied_set: HashSet<Key> = copied.iter().copied().collect();
                    let skipped: Vec<(Key, StoreEnd)> = keys
                        .iter()
                        .filter(|key| !copied_set.contains(key))
                        .map(|key| (*key, StoreEnd::Skipped))
                        .collect();
                    self.stored(skipped);
                }
                self.tier
                    .store_copies
                    .insert(number.0, (*group, class, copied.clone()));
                // Expedite copies for classes already being detached so `Message::DetachHost`
                // drains immediately; otherwise background D2H `Store` copies piggyback on the
                // next real decode batch while `in_flight > 0` and still launch an immediate empty
                // carrier whenever the group is idle (`in_flight == 0`).
                if !self.tier.has_host_class(class) {
                    self.exec.pending_carriers.insert(*group, true);
                } else {
                    self.exec.pending_carriers.entry(*group).or_insert(false);
                }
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
                if let Some((_, _, keys)) = self.tier.store_copies.remove(&copy.0) {
                    self.evict_kept();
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
        if !self.tier.pending_detaches.is_empty() {
            self.try_finish_detach_host();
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
        let mut completed_eviction_demotes: Vec<(usize, usize, Key, u8)> = Vec::new();
        let mut failed_buckets: HashSet<(runtime::GroupId, u8)> = HashSet::new();
        let mut queue: VecDeque<(Key, StoreEnd)> = ended.into_iter().collect();
        while let Some((key, end)) = queue.pop_front() {
            let (store_group, block_bytes) = match self.tier.store_key_bytes.remove(&key) {
                Some((group, bytes)) => {
                    if let Some(in_flight) = self.tier.store_bytes_in_flight.get_mut(&group) {
                        *in_flight = in_flight.saturating_sub(bytes);
                        if *in_flight == 0 {
                            self.tier.store_bytes_in_flight.remove(&group);
                        }
                    }
                    (Some(group), bytes)
                }
                None => (None, 0),
            };
            let Some(store) = self.tier.storing.remove(&key) else {
                self.tier.eviction_demotes.remove(&key);
                continue;
            };
            let block = store.block();
            let group_index = usize::try_from(store.group()).ok();
            let bucket_group = store_group.or_else(|| {
                group_index
                    .and_then(|idx| self.groups.get(idx))
                    .map(WorkerGroup::id)
            });
            let demotes = store.demotes();
            let class = self.blocks.catalogue.class_of(block).unwrap_or(0);
            // If this class's host tier was detached while the store was in flight, never record
            // the completed copy in `Contexts::tier_blocks` (the host region is being torn down).
            let effective_end = if end == StoreEnd::Held && !self.tier.has_host_class(class) {
                StoreEnd::Failed
            } else {
                end
            };
            let was_eviction_demote = self.tier.eviction_demotes.remove(&key);
            let demote_unheld_targets: Vec<(u8, usize)> = self
                .tier
                .demoting_unheld
                .iter_mut()
                .filter_map(|(&region, demote)| {
                    demote
                        .pending
                        .remove(&key)
                        .map(|target_block| (region, target_block))
                })
                .collect();
            let store_block_demoted_unheld = demote_unheld_targets
                .iter()
                .any(|&(_, target_block)| target_block == block);
            let measured_bytes = if block_bytes > 0 {
                block_bytes
            } else {
                self.class_block_bytes(class)
            };
            match effective_end {
                StoreEnd::Held => {
                    self.note_cache_key(hlse_core::key::Key(key.0));
                    self.take(store.stored());
                    // A store issued before its class's host region closed ends in the region:
                    // the close waits for this block to leave it as well.
                    if self.tier.closed.contains(&class) {
                        self.tier.closed_keys.insert(key);
                    }
                }
                StoreEnd::Skipped => {}
                StoreEnd::Failed => {
                    self.tier.offered.remove(&key);
                }
            }
            let mut handled_blocks: HashSet<usize> = HashSet::new();
            if was_eviction_demote {
                handled_blocks.insert(block);
                match effective_end {
                    StoreEnd::Held if !demotes => {
                        // An async write-through store was already in flight when device eviction
                        // pressure picked this block; now that the host holds it, synchronously
                        // demote its device copy while keeping the host tier entry.
                        self.take(Input::Demote { block });
                    }
                    StoreEnd::Held => {}
                    StoreEnd::Skipped | StoreEnd::Failed => {
                        // Host tier skipped, was detached, is full, or refused the store; fall
                        // back to direct GPU reclaim so device eviction pressure always makes
                        // forward progress.
                        self.take(Input::Reclaim { block });
                    }
                }
            }
            for (region, target_block) in demote_unheld_targets {
                match effective_end {
                    StoreEnd::Held => {
                        if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                            demote.blocks += 1;
                            demote.bytes = demote.bytes.saturating_add(measured_bytes);
                            let idx = usize::from(class);
                            if demote.by_class.len() <= idx {
                                demote.by_class.resize(idx + 1, 0);
                            }
                            demote.by_class[idx] = demote.by_class[idx].saturating_add(1);
                        }
                        if !(target_block == block && demotes)
                            && handled_blocks.insert(target_block)
                        {
                            // `store.stored()` already inserted `key` into `Contexts::tier_blocks`,
                            // so `Input::Demote { block: target_block }` synchronously demotes
                            // only this region's device copy without touching unrelated regions'
                            // write-through blocks.
                            self.take(Input::Demote {
                                block: target_block,
                            });
                        }
                    }
                    StoreEnd::Skipped | StoreEnd::Failed => {
                        if handled_blocks.insert(target_block) {
                            self.take(Input::Reclaim {
                                block: target_block,
                            });
                        }
                    }
                }
            }
            if was_eviction_demote && let Some(index) = group_index {
                completed_eviction_demotes.push((index, block, key, class));
            }
            if let Some((_, pending, demoted)) = self.tier.demoting.as_mut()
                && pending.remove(&key)
                && effective_end == StoreEnd::Held
            {
                *demoted += 1;
            }
            if effective_end == StoreEnd::Failed
                && (store_block_demoted_unheld || was_eviction_demote)
                && let Some(group) = bucket_group
            {
                failed_buckets.insert((group, class));
            }
            offload_drained |= self.bounds_stored(&key, effective_end == StoreEnd::Failed);

            // Fast-circuit remaining queued stores only for the exact `(group, class)` bucket
            // that just failed (e.g. `Completion::Shortage` on a full host region) directly into
            // `Input::Reclaim` so subsequent waves do not fire doomed `Request::Store` RPCs while
            // leaving unrelated groups' queues untouched.
            if queue.is_empty() && !failed_buckets.is_empty() {
                for bucket in std::mem::take(&mut failed_buckets) {
                    for demote in self.tier.demoting_unheld.values_mut() {
                        if demote.queued_demotes.contains_key(&bucket) {
                            demote.failed_buckets.insert(bucket);
                        }
                    }
                    if let Some(pending) = self.tier.pending_stores.remove(&bucket) {
                        queue.extend(pending.into_iter().map(|k| (k, StoreEnd::Failed)));
                    }
                }
            }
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
        for (index, block, key, class) in completed_eviction_demotes {
            if self.blocks.catalogue.key_of(block).is_some() {
                continue;
            }
            if let Some(places) = self.eviction_places_for_class(index, class) {
                self.blocks.reserve.evicted(index, key, &places);
            }
        }
        self.advance_demote_unheld();
        self.flush_stores();
        self.flush_evicts();
        if offload_drained {
            self.approach_bounds(None);
        }
        self.reply_to_demote();
        self.yield_kept();
        self.respond_to_drain();
        self.try_finish_detach_host();
        self.try_finish_close_host();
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
        let finished_regions: Vec<u8> = self
            .tier
            .demoting_unheld
            .iter()
            .filter_map(|(&region, demote)| {
                (demote.pending.is_empty()
                    && demote.queued_reclaims.is_empty()
                    && demote.queued_demotes.is_empty())
                .then_some(region)
            })
            .collect();
        for region in finished_regions {
            if let Some(demote) = self.tier.demoting_unheld.remove(&region) {
                let _ = demote.reply.send(types::DemotedUnheld {
                    blocks: demote.blocks,
                    bytes: demote.bytes,
                    by_class: demote.by_class,
                });
            }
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

    /// Submits batched `Request::Store` requests within each group's remaining `copy_budget` and
    /// queue-pair ring capacity so copies start immediately on the next batch without overflowing
    /// the ring or expiring copy timeouts behind `copy_budget`.
    pub(in crate::scheduler) fn flush_stores(&mut self) {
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
            let by_budget = if self.policy.budget.copy_budget == 0 {
                usize::MAX
            } else {
                let remaining = self.policy.budget.copy_budget.saturating_sub(in_flight);
                if in_flight == 0 {
                    usize::try_from(remaining / block_bytes)
                        .unwrap_or(usize::MAX)
                        .max(1)
                } else {
                    usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
                }
            };
            let limit = by_budget.min(max_ring_keys);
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
        if !self.tier.stores_any() {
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

    /// Remaining host-store wave capacity (in keys) for `(group, class)` derived strictly from
    /// `copy_budget`, currently in-flight/queued/staged store bytes, and `Pair::max_store_keys()`.
    fn demote_wave_limit(&self, group: GroupId, class: u8, staged_group_bytes: u64) -> usize {
        let max_ring_keys = self.pair.max_store_keys();
        let pending_len = self
            .tier
            .pending_stores
            .get(&(group, class))
            .map_or(0, VecDeque::len);
        let block_bytes = self.class_block_bytes(class).max(1);
        let in_flight = self
            .tier
            .store_bytes_in_flight
            .get(&group)
            .copied()
            .unwrap_or(0);
        let queued_bytes = (pending_len as u64).saturating_mul(block_bytes);
        let committed = in_flight
            .saturating_add(queued_bytes)
            .saturating_add(staged_group_bytes);
        let by_budget = if self.policy.budget.copy_budget == 0 {
            max_ring_keys.saturating_sub(pending_len)
        } else {
            let remaining = self.policy.budget.copy_budget.saturating_sub(committed);
            if committed == 0 {
                usize::try_from(remaining / block_bytes)
                    .unwrap_or(usize::MAX)
                    .max(1)
            } else {
                usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
            }
        };
        by_budget.min(max_ring_keys)
    }

    /// Whether any active `DemoteUnheld` has queued work immediately eligible to advance on the
    /// next scheduler step (remaining reclaims, failed-bucket fallbacks, or demotes with positive
    /// `copy_budget` / ring capacity).
    pub(in crate::scheduler) fn has_ready_demote_unheld(&self) -> bool {
        self.tier.demoting_unheld.values().any(|demote| {
            !demote.queued_reclaims.is_empty()
                || demote
                    .queued_demotes
                    .iter()
                    .any(|(&(group, class), queue)| {
                        !queue.is_empty()
                            && (demote.failed_buckets.contains(&(group, class))
                                || !self.tier.stores_class(class)
                                || self.demote_wave_limit(group, class, 0) > 0)
                    })
        })
    }

    /// Advances queued `DemoteUnheld` reclaims and demotions by at most one `max_evict_keys()`
    /// reclaim slice and one `copy_budget`/`max_store_keys()` store wave per `(group, class)`
    /// bucket, keeping per-tick CPU work O(wave) rather than O(total cached blocks).
    pub(in crate::scheduler) fn advance_demote_unheld(&mut self) {
        if self.tier.demoting_unheld.is_empty() {
            return;
        }
        let regions: Vec<u8> = self.tier.demoting_unheld.keys().copied().collect();
        let mut reclaim_budget = self.pair.max_evict_keys();
        let mut staged_group_bytes: HashMap<GroupId, u64> = HashMap::new();
        let mut any_inputs = false;

        for region in regions {
            let mut reclaims_batch = Vec::new();
            let mut demotes_batch = Vec::new();
            let mut joined_pending: Vec<(Key, usize)> = Vec::new();

            if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                while reclaim_budget > 0 {
                    let Some(block) = demote.queued_reclaims.pop_front() else {
                        break;
                    };
                    reclaims_batch.push(block);
                    reclaim_budget -= 1;
                }
            }

            let buckets: Vec<(GroupId, u8)> = self
                .tier
                .demoting_unheld
                .get(&region)
                .map(|demote| demote.queued_demotes.keys().copied().collect())
                .unwrap_or_default();

            for (group, class) in buckets {
                let fallback_reclaim = !self.tier.stores_class(class)
                    || self
                        .tier
                        .demoting_unheld
                        .get(&region)
                        .is_some_and(|d| d.failed_buckets.contains(&(group, class)));

                if fallback_reclaim {
                    // Fast-circuit failed or detached host buckets directly to `Input::Reclaim`
                    // bounded by `reclaim_budget` (`Pair::max_evict_keys()`) without issuing extra
                    // `Store`s.
                    let mut remove_bucket = false;
                    if let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
                        && let Some(queue) = demote.queued_demotes.get_mut(&(group, class))
                    {
                        while reclaim_budget > 0 {
                            let Some(QueuedDemote {
                                group_idx,
                                block,
                                key,
                            }) = queue.pop_front()
                            else {
                                break;
                            };
                            let digest = hlse_core::key::Key(key.0);
                            let contexts = self.serving.contexts();
                            let still_unheld = contexts
                                .shared_entry(group_idx, &digest)
                                .and_then(|shared| shared.id)
                                == Some(block)
                                && self
                                    .handoff
                                    .adopted_holders
                                    .effective_holder_count(contexts, group_idx, &key)
                                    == 0;
                            if still_unheld {
                                reclaims_batch.push(block);
                                reclaim_budget -= 1;
                            }
                        }
                        remove_bucket = queue.is_empty();
                    }
                    if remove_bucket
                        && let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
                    {
                        demote.queued_demotes.remove(&(group, class));
                    }
                    continue;
                }

                let already_staged = staged_group_bytes.get(&group).copied().unwrap_or(0);
                let mut wave_budget = self.demote_wave_limit(group, class, already_staged);
                if wave_budget == 0 {
                    continue;
                }
                let block_bytes = self.class_block_bytes(class).max(1);
                let mut remove_bucket = false;
                if let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
                    && let Some(queue) = demote.queued_demotes.get_mut(&(group, class))
                {
                    while wave_budget > 0 {
                        let Some(QueuedDemote {
                            group_idx,
                            block,
                            key,
                        }) = queue.pop_front()
                        else {
                            break;
                        };
                        let digest = hlse_core::key::Key(key.0);
                        let contexts = self.serving.contexts();
                        let still_live_unheld = contexts
                            .shared_entry(group_idx, &digest)
                            .and_then(|shared| shared.id)
                            == Some(block)
                            && self
                                .handoff
                                .adopted_holders
                                .effective_holder_count(contexts, group_idx, &key)
                                == 0
                            && !contexts.has_tier_block(&digest);
                        if !still_live_unheld {
                            continue;
                        }
                        if self.tier.storing.contains_key(&key) {
                            joined_pending.push((key, block));
                        } else {
                            demotes_batch.push((block, key));
                            let entry = staged_group_bytes.entry(group).or_default();
                            *entry = entry.saturating_add(block_bytes);
                            wave_budget -= 1;
                        }
                    }
                    remove_bucket = queue.is_empty();
                }
                if remove_bucket && let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                    demote.queued_demotes.remove(&(group, class));
                }
            }

            if !joined_pending.is_empty()
                && let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
            {
                for (key, block) in joined_pending {
                    demote.pending.insert(key, block);
                }
            }

            if reclaims_batch.is_empty() && demotes_batch.is_empty() {
                continue;
            }
            any_inputs = true;
            let mut issued = HashSet::new();
            for block in reclaims_batch {
                self.take(Input::Reclaim { block });
            }
            for (block, key) in demotes_batch {
                self.tier.offered.insert(key);
                self.take(Input::Demote { block });
            }
            self.perform_into(Some(&mut issued));
            if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                for key in issued {
                    if let Some(store) = self.tier.storing.get(&key) {
                        demote.pending.insert(key, store.block());
                    }
                }
            }
        }

        if any_inputs {
            self.flush_stores();
            self.flush_evicts();
        }
    }

    /// `DemoteUnheld`: reclaims superseded decode checkpoints and sub-block tails on `region`
    /// directly via `Input::Reclaim`, and offloads remaining **unheld** published full blocks
    /// (`holder_count == 0`, not yet on host) of classes in `hosted ∪ switch_hosted` to the host
    /// tier via `Input::Demote` when `units == 0` or unowned pages reach past `units`, advancing
    /// incrementally within `copy_budget` / ring limits and replying with [`types::DemotedUnheld`]
    /// once all issued host stores finish.
    pub(in crate::scheduler) fn demote_unheld(
        &mut self,
        region: u8,
        units: u32,
        reply: Sender<types::DemotedUnheld>,
    ) {
        let (reclaims, live_unheld) = self.region_unheld_tail_candidates(region, units, None);
        if reclaims.is_empty() && live_unheld.is_empty() {
            let _ = reply.send(types::DemotedUnheld::default());
            return;
        }
        if let Some(earlier) = self.tier.demoting_unheld.remove(&region) {
            let _ = earlier.reply.send(types::DemotedUnheld {
                blocks: earlier.blocks,
                bytes: earlier.bytes,
                by_class: earlier.by_class,
            });
        }
        let mut pending: HashMap<Key, usize> = HashMap::new();
        let mut queued_demotes: BTreeMap<(GroupId, u8), VecDeque<QueuedDemote>> = BTreeMap::new();
        for candidate in live_unheld {
            if !self.tier.stores_class(candidate.class) {
                continue;
            }
            if self.tier.storing.contains_key(&candidate.key) {
                pending.insert(candidate.key, candidate.block);
            } else if let Some(group) = self.groups.get(candidate.group).map(WorkerGroup::id) {
                queued_demotes
                    .entry((group, candidate.class))
                    .or_default()
                    .push_back(QueuedDemote {
                        group_idx: candidate.group,
                        block: candidate.block,
                        key: candidate.key,
                    });
            }
        }
        self.tier.demoting_unheld.insert(
            region,
            DemoteUnheld {
                reply,
                pending,
                queued_reclaims: VecDeque::from(reclaims),
                queued_demotes,
                failed_buckets: HashSet::new(),
                blocks: 0,
                bytes: 0,
                by_class: Vec::new(),
            },
        );
        self.advance_demote_unheld();
        self.flush_stores();
        self.flush_evicts();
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

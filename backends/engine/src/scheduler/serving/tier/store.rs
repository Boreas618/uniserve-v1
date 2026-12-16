//! Host-tier prefix storing, copy-budget wave pacing, and demotion replies.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::serving::{Input, Store};
use storage::Key;
use storage::runtime::{self, Completion, GroupId};

use super::{AdaptivePacer, Bucket, DemoteUnheld, QueuedDemote, Storing};
use crate::scheduler::catalogue::FastBuildHasher;
use crate::scheduler::serving::StoreEnd;
use crate::scheduler::{KeepFailure, Reservations, Scheduler, StoreLoss, WorkerGroup, types};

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
                // Request admission loads need an immediate carrier; speculative group prefetches
                // piggyback on active decode batches unless the class is being detached (and still
                // launch a carrier immediately whenever the group is idle).
                let urgent = !self.is_prefetch_owner(*owner) || !self.tier.has_host_class(*class);
                self.control
                    .take(hlse_core::serving::ControlInput::MarkCarrier {
                        group: u32::from(group.0),
                        urgent,
                    });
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
            (Some(runtime::Request::EvictHost { keys }), completion) => {
                self.host_evicted(keys, completion);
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
                    .map_or(0, |storing| storing.bucket.class);
                if copied.len() < keys.len() {
                    let mut copied_set: HashSet<Key, FastBuildHasher> =
                        HashSet::with_capacity_and_hasher(copied.len(), FastBuildHasher);
                    copied_set.extend(copied.iter().copied());
                    let skipped: Vec<(Key, StoreEnd)> = keys
                        .iter()
                        .filter(|key| !copied_set.contains(key))
                        .map(|key| (*key, StoreEnd::Lost(StoreLoss::Skipped)))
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
                    self.control
                        .take(hlse_core::serving::ControlInput::MarkCarrier {
                            group: u32::from(group.0),
                            urgent: true,
                        });
                } else {
                    self.control
                        .take(hlse_core::serving::ControlInput::MarkCarrier {
                            group: u32::from(group.0),
                            urgent: false,
                        });
                }
            }
            // Answered at once, the store copied nothing but the keys it names.
            (Some(runtime::Request::Store { keys, .. }), Completion::Stored { keys: held }) => {
                let mut held_set: HashSet<Key, FastBuildHasher> =
                    HashSet::with_capacity_and_hasher(held.len(), FastBuildHasher);
                held_set.extend(held.iter().copied());
                self.stored(keys.iter().map(|key| {
                    let end = if held_set.contains(key) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Lost(StoreLoss::Skipped)
                    };
                    (*key, end)
                }));
            }
            // A refusal, a host region short of room, or any other answer ends the store
            // without a copy; the answer is what each key's loss states.
            (Some(runtime::Request::Store { keys, .. }), answer) => {
                let loss = StoreLoss::Answered(answer.clone());
                self.stored(keys.iter().map(|key| (*key, StoreEnd::Lost(loss.clone()))));
            }
            (Some(runtime::Request::Finish { copy, after, .. }), completion) => {
                // The answer to a store's `Finish` names no key: the copy's are those of its
                // `Store`. Attribute deferred retire stamps strictly to bounds waiting on these
                // keys before `self.stored(...)` clears them from `keeping`/`offloading`.
                if let Some((group, class, keys)) = self.tier.store_copies.remove(&copy.0) {
                    self.note_bound_deferred_store(&keys, class, after);
                    self.evict_kept();
                    let end = if matches!(completion, Completion::Stored { .. }) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Lost(StoreLoss::Copied(completion.clone()))
                    };
                    self.stored(keys.into_iter().map(|key| (key, end.clone())));
                    self.note_copy_released_class(self.group_index(group), class);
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
    ///
    /// A failed store that took units of a reservation fails its bucket: the stores still
    /// queued under that reservation in its group and class end unsubmitted
    /// ([`StoreLoss::Dropped`]), since the reclaim they keep blocks for cannot keep them all. A
    /// failed store that took the unreserved free units ends alone: an eviction's demotion falls
    /// back to reclaiming its block's device pages, and no other store is dropped with it. A
    /// reclaim that waited on a store not under its own reservation (the block was already being
    /// stored when the reclaim reached it) stores the block once more, under its own reservation,
    /// when that store ends without a host copy.
    pub(in crate::scheduler::serving) fn stored(
        &mut self,
        ended: impl IntoIterator<Item = (Key, StoreEnd)>,
    ) {
        if self.measured_step_time().is_none() {
            self.apply_stored_batch(ended);
            return;
        }
        // While online requests are active with a measured GPU step time, apply urgent shortage /
        // active-bound store completions inline before dispatch and defer large background
        // `DemoteUnheld` / write-through completions into `pending_stored` for post-dispatch
        // `AdaptivePacer` digestion bounded by `background_deadline` (`step_time / 2`).
        let bound_active = !self.arenas.bounds.is_empty();
        let mut urgent = Vec::new();
        for (key, end) in ended {
            let is_urgent = bound_active
                || self.tier.eviction_demotes.contains(&key)
                || self.tier.behind_stores.get(&key) == Some(&false);
            if is_urgent {
                urgent.push((key, end));
            } else {
                self.tier.pending_stored.push_back((key, end));
            }
        }
        if !urgent.is_empty() {
            self.apply_stored_batch(urgent);
        }
    }

    /// Digests queued background `Completion::Stored` entries post-dispatch in `AdaptivePacer`
    /// slices bounded by `deadline` (`step_time / 2`) and `should_yield()`, recording the
    /// measured per-key CPU digestion rate so subsequent `DemoteUnheld` waves size themselves to
    /// fit cleanly inside one half-step budget without magic constants.
    pub(in crate::scheduler) fn advance_pending_stored(
        &mut self,
        deadline: Option<Instant>,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> bool {
        if self.tier.pending_stored.is_empty() {
            return false;
        }
        let mut progressed = false;
        let mut pacer = AdaptivePacer::new();
        while !self.tier.pending_stored.is_empty() {
            if should_yield() || deadline.is_some_and(|limit| Instant::now() >= limit) {
                break;
            }
            let take = if deadline.is_some() {
                pacer.quantum.min(self.tier.pending_stored.len())
            } else {
                self.tier.pending_stored.len()
            };
            let batch_start = Instant::now();
            let was_demoting = !self.tier.demoting_unheld.is_empty();
            let batch: Vec<(Key, StoreEnd)> = self.tier.pending_stored.drain(..take).collect();
            let taken = batch.len();
            self.apply_stored_batch(batch);
            progressed = true;
            let elapsed = batch_start.elapsed();
            if deadline.is_some() && was_demoting {
                self.tier.record_stored_cpu(taken, elapsed);
            }
            if let Some(limit) = deadline {
                let done_at = Instant::now();
                pacer.record(
                    taken.max(1),
                    elapsed,
                    limit.saturating_duration_since(done_at),
                );
            }
        }
        progressed
    }

    fn apply_stored_batch(&mut self, ended: impl IntoIterator<Item = (Key, StoreEnd)>) {
        let mut offload_drained = false;
        let mut store_bytes_drained = false;
        let mut completed_eviction_demotes: Vec<(usize, usize, Key, u8)> = Vec::new();
        let mut failed_buckets: HashSet<Bucket> = HashSet::new();
        let mut short_host_regions: BTreeMap<u8, u64> = BTreeMap::new();
        // `(arena, key)`: a bound's block to store again under the bound's reservation.
        let mut bounds_again: Vec<(u32, Key)> = Vec::new();
        // Reclaimed keys whose host-tier store just completed (`behind_stores` O(1) drain),
        // split by whether they originated from cold-lane maintenance or online shortage pressure.
        let mut maintenance_behind_ended: Vec<Key> = Vec::new();
        let mut online_behind_ended: Vec<Key> = Vec::new();
        // Reused per-key scratch buffers to avoid O(N) heap allocations across large waves.
        let mut demote_unheld_targets: Vec<(u8, QueuedDemote)> = Vec::new();
        let mut handled_blocks: Vec<usize> = Vec::new();
        let mut queue: VecDeque<(Key, StoreEnd)> = ended.into_iter().collect();
        while let Some((key, end)) = queue.pop_front() {
            let Some(Storing {
                store,
                bucket,
                submitted,
            }) = self.tier.storing.remove(&key)
            else {
                self.clear_eviction_demote(&key);
                continue;
            };
            if let Some(is_maintenance) = self.tier.behind_stores.remove(&key) {
                if is_maintenance {
                    maintenance_behind_ended.push(key);
                } else {
                    online_behind_ended.push(key);
                }
            }
            if let Some(bytes) = submitted
                && let Some(in_flight) = self.tier.store_bytes_in_flight.get_mut(&bucket.group)
            {
                *in_flight = in_flight.saturating_sub(bytes);
                if *in_flight == 0 {
                    self.tier.store_bytes_in_flight.remove(&bucket.group);
                    store_bytes_drained = true;
                }
            }
            let block = store.block();
            let group_index = usize::try_from(store.group()).ok();
            let demotes = store.demotes();
            let class = bucket.class;
            // If this class's host tier was detached while the store was in flight, never record
            // the completed copy in `Contexts::tier_blocks` (the host region is being torn down).
            let effective_end = if end == StoreEnd::Held && !self.tier.has_host_class(class) {
                StoreEnd::Lost(StoreLoss::Detached)
            } else {
                end
            };
            let was_eviction_demote = self.clear_eviction_demote(&key);
            if demotes {
                self.blocks.catalogue.set_demoting(block, false);
            }
            demote_unheld_targets.clear();
            for (&region, demote) in &mut self.tier.demoting_unheld {
                if let Some(target) = demote.pending.remove(&key) {
                    demote_unheld_targets.push((region, target));
                }
            }
            let store_block_demoted_unheld = demote_unheld_targets
                .iter()
                .any(|(_, target)| target.block == block);
            let measured_bytes = submitted.unwrap_or_else(|| self.class_block_bytes(class));
            match &effective_end {
                StoreEnd::Held => {
                    self.note_cache_key(hlse_core::key::Key(key.0));
                    // A `DemoteUnheld` demotion's store ended: taking it reclaims the device copy,
                    // a maintenance eviction.
                    if demotes && store_block_demoted_unheld {
                        self.reclaim_for_maintenance(block);
                    }
                    self.take(store.stored());
                    self.touch_host_lru(key, class);
                    // A store issued before its class's host region closed ends in the region:
                    // the close waits for this block to leave it as well. One into an open
                    // switch region is the switch under way's.
                    if self.tier.closed.contains(&class) {
                        self.tier.closed_keys.insert(key);
                    } else if self.tier.switch_hosted.contains(&class) {
                        self.tier.kept.insert(key);
                    }
                }
                StoreEnd::Lost(StoreLoss::Skipped) => {}
                StoreEnd::Lost(loss) => {
                    self.tier.offered.remove(&key);
                    if bucket.reservation.is_none()
                        && self.tier.hosted.contains(&class)
                        && matches!(
                            loss,
                            StoreLoss::Answered(Completion::Shortage { .. })
                                | StoreLoss::Copied(Completion::Shortage { .. })
                        )
                        && let Some((host_region, units)) = self.class_host_region_units(class)
                    {
                        *short_host_regions.entry(host_region).or_default() += u64::from(units);
                    }
                }
            }
            handled_blocks.clear();
            if was_eviction_demote {
                handled_blocks.push(block);
                match &effective_end {
                    StoreEnd::Held if !demotes => {
                        // An async write-through store was already in flight when device eviction
                        // pressure picked this block; now that the host holds it, synchronously
                        // demote its device copy while keeping the host tier entry.
                        self.take(Input::Demote { block });
                    }
                    StoreEnd::Held => {}
                    StoreEnd::Lost(_) => {
                        // Host tier skipped, was detached, is full, or refused the store; fall
                        // back to direct GPU reclaim so device eviction pressure always makes
                        // forward progress.
                        self.take(Input::Reclaim { block });
                    }
                }
            }
            for (region, target) in demote_unheld_targets.drain(..) {
                match &effective_end {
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
                        if !(target.block == block && demotes)
                            && !handled_blocks.contains(&target.block)
                        {
                            handled_blocks.push(target.block);
                            // `store.stored()` already inserted `key` into `Contexts::tier_blocks`,
                            // so `Input::Demote { block: target.block }` synchronously demotes
                            // only this region's device copy without touching unrelated regions'
                            // write-through blocks.
                            self.reclaim_for_maintenance(target.block);
                            self.take(Input::Demote {
                                block: target.block,
                            });
                        }
                    }
                    StoreEnd::Lost(StoreLoss::Skipped) => {
                        // The pool skipped copying `key` because a usable host copy already exists
                        // or is being filled by another group, or no device copy remains in this
                        // group. For an unheld cached block, none of these is a host-keep failure:
                        // reclaim this group's local device entry (if still present) without
                        // failing the reclaim pass or re-queueing under the reservation.
                        if !handled_blocks.contains(&target.block)
                            && self.blocks.catalogue.key_of(target.block).is_some()
                        {
                            handled_blocks.push(target.block);
                            self.reclaim_for_maintenance(target.block);
                            self.take(Input::Reclaim {
                                block: target.block,
                            });
                        }
                    }
                    StoreEnd::Lost(loss) => {
                        let group = self.groups.get(target.group_idx).map(WorkerGroup::id);
                        let Some(demote) = self.tier.demoting_unheld.get_mut(&region) else {
                            continue;
                        };
                        let own = demote.reservations.of(class);
                        if let Some(group) = group
                            && own.is_some()
                            && own != bucket.reservation
                        {
                            // The store this demotion waited on took no units of its reservation:
                            // the block is stored once more, under the reservation, with the
                            // demotion's next wave.
                            demote
                                .queued_demotes
                                .entry((group, class))
                                .or_default()
                                .push_back(target);
                            continue;
                        }
                        demote.unkept.get_or_insert_with(|| KeepFailure::Store {
                            key,
                            loss: loss.clone(),
                        });
                        // A demotion that failed to keep a block of a group and class stores no
                        // more of that group and class: its reply states the failure already,
                        // and the blocks it would store stay on the device.
                        if effective_end.failed()
                            && let Some(group) = group
                        {
                            demote.queued_demotes.remove(&(group, class));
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
            if effective_end.failed() && bucket.reservation.is_some() {
                failed_buckets.insert(bucket);
            }
            if !self.arenas.bounds.is_empty() {
                let loss = match &effective_end {
                    StoreEnd::Held | StoreEnd::Lost(StoreLoss::Skipped) => None,
                    StoreEnd::Lost(loss) => Some(KeepFailure::Store {
                        key,
                        loss: loss.clone(),
                    }),
                };
                let (drained, again) = self.bounds_stored(&key, loss, bucket.reservation, class);
                offload_drained |= drained;
                bounds_again.extend(again.into_iter().map(|arena| (arena, key)));
            }

            // A reservation whose store failed keeps no more blocks of its group and class: the
            // stores still queued under it end without reaching the pool.
            if queue.is_empty() && !failed_buckets.is_empty() {
                for bucket in std::mem::take(&mut failed_buckets) {
                    if let Some(pending) = self.tier.pending_stores.remove(&bucket) {
                        queue.extend(
                            pending
                                .into_iter()
                                .map(|k| (k, StoreEnd::Lost(StoreLoss::Dropped))),
                        );
                    }
                }
            }
        }
        // The reclaimed blocks whose stores ended give their device pages back now: keep
        // maintenance evictions on `Lane::Cold` so switch offloads never flood `Lane::Hot` with
        // unbounded synchronous `Request::Evict` batches.
        if !maintenance_behind_ended.is_empty() {
            self.pair
                .submit_maintenance_evicts(maintenance_behind_ended);
        }
        if !online_behind_ended.is_empty() {
            self.submit_evicts(online_behind_ended);
        }
        self.perform();
        self.store_again_for_bounds(bounds_again);
        for (index, block, key, class) in completed_eviction_demotes {
            if self.blocks.catalogue.key_of(block).is_some() {
                continue;
            }
            // Only track `Reserve::awaiting_evict` when `self.perform()` actually queued an
            // eviction for `key`. If a concurrent `SetTarget` + `Listing::Shrunk` already forgot
            // `block`, no `Request::Evict` will be sent and registering `key` would leak
            // `returning(index)` forever, deadlocking `BoundMode::Compact`.
            if !self.blocks.evicts.pending_evicts.contains(&key)
                && !self.tier.behind_stores.contains_key(&key)
            {
                continue;
            }
            if let Some(places) = self.eviction_places_for_class(index, class) {
                self.blocks.reserve.evicted(index, key, &places);
            }
        }
        // Reactive host-tier LRU eviction when an unreserved permanent-host store hit `Shortage`
        // (for example, another session filled a shared host region while local occupancy appeared
        // below capacity).
        for (host_region, needed) in short_host_regions {
            let already_evicting = self
                .tier
                .lru_evicting_units
                .get(&host_region)
                .copied()
                .unwrap_or(0);
            if already_evicting < needed {
                self.evict_host_lru_for_region(host_region, needed - already_evicting);
            }
        }
        // Next `DemoteUnheld` wave stages post-dispatch in `advance_background` so online batch
        // dispatch never waits behind staging another background wave inside completion handling.
        self.flush_stores();
        self.flush_evicts();
        if offload_drained {
            self.approach_bounds(Some(&[]));
        }
        self.reply_to_demote();
        self.yield_kept();
        self.respond_to_drain();
        self.try_finish_detach_host();
        self.try_finish_close_host();
        if store_bytes_drained && self.serving.shortage_waiting() > 0 {
            self.take(Input::WakeShortage { group: None });
            self.perform();
        }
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
                (demote.unclassified.is_none()
                    && demote.pending.is_empty()
                    && demote.queued_reclaims.is_empty()
                    && demote.queued_demotes.is_empty())
                .then_some(region)
            })
            .collect();
        for region in finished_regions {
            if let Some(demote) = self.tier.demoting_unheld.remove(&region) {
                let _ = demote.reply.send(types::DemotedUnheld {
                    unkept: demote.unkept,
                    blocks: demote.blocks,
                    bytes: demote.bytes,
                    by_class: demote.by_class,
                    shortfall: demote.shortfall,
                });
            }
        }
    }

    /// `Store`: queues the block for a `copy_budget`-paced host-tier `Request::Store` wave of its
    /// [`Bucket`] ([`Scheduler::flush_stores`]), under the reservation `reservations` names for
    /// its class, returning the queued key when accepted. A key whose store is already under way
    /// keeps that store, which now answers this `Store`: one copy fills the host either way.
    pub(in crate::scheduler::serving) fn store(
        &mut self,
        store: Store,
        reservations: Option<&Reservations>,
    ) -> Option<Key> {
        let key = Key(store.digest().0);
        // The machine names a group by its index among the scheduler's groups.
        let group = usize::try_from(store.group())
            .ok()
            .and_then(|index| self.groups.get(index))
            .map(|group| group.id())?;
        if let Some(storing) = self.tier.storing.get_mut(&key) {
            let block = store.block();
            let demotes = store.demotes();
            storing.store = store;
            if demotes {
                self.blocks.catalogue.set_demoting(block, true);
            }
            return Some(key);
        }
        let block = store.block();
        let demotes = store.demotes();
        let class = self.blocks.catalogue.class_of(block).unwrap_or(0);
        let bucket = Bucket {
            group,
            class,
            reservation: reservations.and_then(|reservations| reservations.of(class)),
        };
        if let Some(reservation) = bucket.reservation {
            *self.tier.reserved_stores.entry(reservation).or_default() += 1;
        }
        self.tier.storing.insert(
            key,
            Storing {
                store,
                bucket,
                submitted: None,
            },
        );
        if demotes {
            self.blocks.catalogue.set_demoting(block, true);
        }
        self.tier
            .pending_stores
            .entry(bucket)
            .or_default()
            .push_back(key);
        Some(key)
    }

    /// A reclaim keeps the blocks `keys` on the host under `reservations`, and a store of each is
    /// under way already. A store that still waits in a queue taking the unreserved free units,
    /// not yet submitted, moves to the queue of the reservation its class has there, so the
    /// reclaim's block takes its reserved unit and waits on no unit another store may take. A
    /// store already submitted, or queued under a reservation, stays as it is: the reclaim waits
    /// for its end, and stores the block again under its own reservation if it ends without a
    /// host copy ([`Scheduler::stored`]).
    pub(in crate::scheduler) fn reserve_queued(
        &mut self,
        keys: impl IntoIterator<Item = Key>,
        reservations: &Reservations,
    ) {
        let mut moved: HashMap<Bucket, HashSet<Key>> = HashMap::new();
        for key in keys {
            let Some(storing) = self.tier.storing.get_mut(&key) else {
                continue;
            };
            if storing.submitted.is_some() || storing.bucket.reservation.is_some() {
                continue;
            }
            let Some((reservation, granted)) = reservations.granted(storing.bucket.class) else {
                continue;
            };
            let given = self.tier.reserved_stores.entry(reservation).or_default();
            if *given >= granted {
                // Reservation already reached its granted unit cap: keep this queued store in
                // its unreserved bucket rather than oversubscribing `reservation`.
                continue;
            }
            *given += 1;
            moved.entry(storing.bucket).or_default().insert(key);
            storing.bucket.reservation = Some(reservation);
            self.tier
                .pending_stores
                .entry(storing.bucket)
                .or_default()
                .push_back(key);
        }
        for (from, keys) in moved {
            if let Some(queue) = self.tier.pending_stores.get_mut(&from) {
                queue.retain(|key| !keys.contains(key));
                if queue.is_empty() {
                    self.tier.pending_stores.remove(&from);
                }
            }
        }
    }

    /// Submits batched `Request::Store` requests within each group's remaining `copy_budget` and
    /// queue-pair ring capacity so copies start immediately on the next batch without overflowing
    /// the ring or expiring copy timeouts behind `copy_budget`.
    pub(in crate::scheduler) fn flush_stores(&mut self) {
        if self.tier.pending_stores.is_empty() {
            return;
        }
        let max_ring_keys = self.pair.max_store_keys();
        let copy_budget = self.effective_copy_budget();
        let buckets: Vec<Bucket> = self.tier.pending_stores.keys().copied().collect();
        for bucket in buckets {
            let Bucket {
                group,
                class,
                reservation,
            } = bucket;
            let block_bytes = self.class_block_bytes(class).max(1);
            let in_flight = self
                .tier
                .store_bytes_in_flight
                .get(&group)
                .copied()
                .unwrap_or(0);
            let by_budget = match copy_budget {
                None => usize::MAX,
                Some(budget) => {
                    let remaining = budget.saturating_sub(in_flight);
                    if in_flight == 0 {
                        usize::try_from(remaining / block_bytes)
                            .unwrap_or(usize::MAX)
                            .max(1)
                    } else {
                        usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
                    }
                }
            };
            let mut limit = by_budget.min(max_ring_keys);
            if limit == 0 {
                continue;
            }
            // Proactive host-tier LRU eviction for unreserved permanent-host stores: when the host
            // region has fewer free units than this store wave needs, evict the oldest unused
            // blocks first (`Request::EvictHost` on `Lane::Cold`) and defer submitting stores that
            // exceed current free headroom until `Completion::Evicted` arrives so `Lane::Hot`
            // `Request::Store` never overtakes `EvictHost` into a `Shortage`.
            if reservation.is_none()
                && self.tier.hosted.contains(&class)
                && let Some((host_region, units_per_block)) = self.class_host_region_units(class)
            {
                let capacity = self.host_region_capacity_units(host_region);
                if capacity > 0 {
                    let pending_count = self
                        .tier
                        .pending_stores
                        .get(&bucket)
                        .map_or(0, VecDeque::len);
                    let wanted_blocks = limit.min(pending_count);
                    let wanted_units =
                        (wanted_blocks as u64).saturating_mul(u64::from(units_per_block));
                    let used_units = self.tier.host_lru.region_units(host_region);
                    let in_flight_units: u64 = self
                        .tier
                        .storing
                        .values()
                        .filter(|s| {
                            s.submitted.is_some()
                                && self
                                    .class_host_region_units(s.bucket.class)
                                    .is_some_and(|(r, _)| r == host_region)
                        })
                        .map(|s| {
                            self.class_host_region_units(s.bucket.class)
                                .map_or(1u64, |(_, u)| u64::from(u))
                        })
                        .sum();
                    let already_evicting = self
                        .tier
                        .lru_evicting_units
                        .get(&host_region)
                        .copied()
                        .unwrap_or(0);
                    // Units being evicted via `Request::EvictHost` on `Lane::Cold` have already
                    // left `host_lru` via `forget_tier`, yet remain occupied on the Storage Server
                    // until `Completion::Evicted` arrives.
                    let occupied_units = used_units
                        .saturating_add(in_flight_units)
                        .saturating_add(already_evicting);
                    let free_units = capacity.saturating_sub(occupied_units);
                    if free_units < wanted_units {
                        let deficit = wanted_units - free_units;
                        if already_evicting < deficit {
                            self.evict_host_lru_for_region(host_region, deficit - already_evicting);
                        }
                        if self
                            .tier
                            .lru_evicting_units
                            .get(&host_region)
                            .copied()
                            .unwrap_or(0)
                            > 0
                        {
                            let fitting = usize::try_from(free_units / u64::from(units_per_block))
                                .unwrap_or(limit);
                            limit = limit.min(fitting);
                            if limit == 0 {
                                continue;
                            }
                        }
                    }
                }
            }
            let mut keys = Vec::with_capacity(limit);
            let empty = if let Some(queue) = self.tier.pending_stores.get_mut(&bucket) {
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
                self.tier.pending_stores.remove(&bucket);
            }
            if !keys.is_empty() {
                let wave_bytes = (keys.len() as u64).saturating_mul(block_bytes);
                for key in &keys {
                    if let Some(storing) = self.tier.storing.get_mut(key) {
                        storing.submitted = Some(block_bytes);
                    }
                }
                let entry = self.tier.store_bytes_in_flight.entry(group).or_default();
                *entry = entry.saturating_add(wave_bytes);
                self.pair.submit(runtime::Request::Store {
                    group,
                    keys,
                    tier: runtime::Medium::Host,
                    reservation,
                });
            }
        }
    }

    /// `Demote`: every published block of a context class placed on `region` that the host tier
    /// does not hold yet (not yet offered by the write policy) is stored there when shrinking
    /// `region` to `units` reduces its current mapped capacity, and the reply, the blocks stored,
    /// waits until those stores end. A deployment without a host tier or a non-shrinking target
    /// demotes nothing.
    pub(in crate::scheduler) fn demote(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        if !self.tier.stores_any() {
            let _ = reply.send(0);
            return;
        }
        let arena = u32::from(region);
        let current_bytes = self.allocator.bytes(arena);
        let target_bytes = u64::from(units).saturating_mul(self.part(arena));
        if current_bytes > 0 && target_bytes >= current_bytes {
            let _ = reply.send(0);
            return;
        }
        let classes = self.classes_on_arena(arena);
        if classes.is_empty() {
            let _ = reply.send(0);
            return;
        }
        if let Some((earlier, _, demoted)) = self.tier.demoting.take() {
            let _ = earlier.send(demoted);
        }
        let issued = self.store_unoffered_in(&classes);
        self.tier.demoting = Some((reply, issued, 0));
        self.reply_to_demote();
    }

    /// Context classes whose device layout regions (or dual-arena immutable sibling) include
    /// `arena`.
    fn classes_on_arena(&self, arena: u32) -> HashSet<u8> {
        let mut classes = HashSet::new();
        for group in &self.groups {
            for &class in &self.arenas.contexts {
                let on_arena = group.regions(class).iter().any(|&r| {
                    let mapped = self.arena(r);
                    mapped == arena
                        || self
                            .dual_pair(mapped)
                            .is_some_and(|(rw, ro)| rw == arena || ro == arena)
                });
                if on_arena {
                    classes.insert(class);
                }
            }
        }
        classes
    }

    /// Remaining host-store wave capacity (in keys) for `bucket` derived strictly from
    /// [`Self::effective_copy_budget`], currently in-flight/queued/staged store bytes, and
    /// `Pair::max_store_keys()`.
    fn demote_wave_limit(&self, bucket: Bucket, staged_group_bytes: u64) -> usize {
        let max_ring_keys = self.pair.max_store_keys();
        let pending_len = self
            .tier
            .pending_stores
            .get(&bucket)
            .map_or(0, VecDeque::len);
        let block_bytes = self.class_block_bytes(bucket.class).max(1);
        let in_flight = self
            .tier
            .store_bytes_in_flight
            .get(&bucket.group)
            .copied()
            .unwrap_or(0);
        let queued_bytes = (pending_len as u64).saturating_mul(block_bytes);
        let committed = in_flight
            .saturating_add(queued_bytes)
            .saturating_add(staged_group_bytes);
        let by_budget = match self.effective_copy_budget() {
            None => max_ring_keys.saturating_sub(pending_len),
            Some(budget) => {
                let remaining = budget.saturating_sub(committed);
                if committed == 0 {
                    usize::try_from(remaining / block_bytes)
                        .unwrap_or(usize::MAX)
                        .max(1)
                } else {
                    usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
                }
            }
        };
        let by_cpu = if let Some(step_time) = self.online_step_time()
            && self.tier.stored_cpu_keys > 0
            && !self.tier.stored_cpu_elapsed.is_zero()
        {
            let half_step_ns = (step_time / 2).as_nanos();
            let elapsed_ns = self.tier.stored_cpu_elapsed.as_nanos();
            let cap = half_step_ns.saturating_mul(self.tier.stored_cpu_keys as u128) / elapsed_ns;
            usize::try_from(cap).unwrap_or(usize::MAX).max(1)
        } else {
            usize::MAX
        };
        by_budget.min(by_cpu).min(max_ring_keys)
    }

    /// Remaining unconsumed units in `reservations` for `class`.
    ///
    /// Returns `Some(n)` when `reservations` carries switch-time reservations (`Some(0)` if
    /// `class` was granted none or its reservation has reached capacity), and `None` when
    /// `reservations` is empty (unreserved permanent host tier).
    fn remaining_reservation_units(&self, reservations: &Reservations, class: u8) -> Option<u32> {
        if let Some((res_id, granted)) = reservations.granted(class) {
            let given = self.tier.reserved_stores.get(&res_id).copied().unwrap_or(0);
            Some(granted.saturating_sub(given))
        } else if !reservations.pairs().is_empty() {
            Some(0)
        } else {
            None
        }
    }

    /// Drains `queued_demotes[(group, class)]` once `class`'s reservation has `0` units left:
    /// skips stale/already-hosted blocks, joins blocks already in `self.tier.storing`, and
    /// records the exact remaining live unheld count in `demote.shortfall[class]` so callers
    /// renew reservations instead of submitting an over-budget `Request::Store`.
    fn drain_exhausted_demote_bucket(&mut self, region: u8, group: GroupId, class: u8) {
        let mut joined_pending: Vec<QueuedDemote> = Vec::new();
        let mut shortfall_count = 0u32;
        if let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
            && let Some(mut queue) = demote.queued_demotes.remove(&(group, class))
        {
            let contexts = self.serving.contexts();
            while let Some(queued) = queue.pop_front() {
                let digest = hlse_core::key::Key(queued.key.0);
                let still_live_unheld = contexts
                    .shared_entry(queued.group_idx, &digest)
                    .and_then(|shared| shared.id)
                    == Some(queued.block)
                    && contexts.holder_count(queued.group_idx, &digest) == 0
                    && !contexts.has_tier_block(&digest);
                if !still_live_unheld {
                    continue;
                }
                if self.tier.storing.contains_key(&queued.key) {
                    joined_pending.push(queued);
                } else {
                    shortfall_count = shortfall_count.saturating_add(1);
                }
            }
        }
        if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
            for queued in joined_pending {
                demote.pending.insert(queued.key, queued);
            }
            if shortfall_count > 0 {
                let idx = usize::from(class);
                if demote.shortfall.len() <= idx {
                    demote.shortfall.resize(idx + 1, 0);
                }
                demote.shortfall[idx] = demote.shortfall[idx].saturating_add(shortfall_count);
            }
        }
    }

    /// Whether any active `DemoteUnheld` has queued work immediately eligible to advance on the
    /// next scheduler step (unclassified blocks, remaining reclaims, unavailable host classes,
    /// exhausted reservation buckets ready to report `shortfall`, or demotes with positive wave
    /// capacity and—under online pacing—no active wave already in flight).
    pub(in crate::scheduler) fn has_ready_demote_unheld(&self) -> bool {
        let online_paced = self.online_step_time().is_some();
        self.tier.demoting_unheld.values().any(|demote| {
            demote.unclassified.is_some()
                || !demote.queued_reclaims.is_empty()
                || demote
                    .queued_demotes
                    .iter()
                    .any(|(&(group, class), queue)| {
                        let bucket = Bucket {
                            group,
                            class,
                            reservation: demote.reservations.of(class),
                        };
                        !queue.is_empty()
                            && (!self.tier.stores_class(class)
                                || self.remaining_reservation_units(&demote.reservations, class)
                                    == Some(0)
                                || ((!online_paced || demote.pending.is_empty())
                                    && self.demote_wave_limit(bucket, 0) > 0))
                    })
        })
    }

    /// Classifies a slice of `blocks` into `demoting_unheld[region]`'s `queued_reclaims`,
    /// `queued_demotes`, and `pending` sets.
    fn classify_demote_unheld_slice(
        &mut self,
        region: u8,
        blocks: &[storage::protocol::CachedBlock],
        reservations: &Reservations,
    ) {
        let unique: Vec<storage::protocol::CachedBlock> = {
            let Some(demote) = self.tier.demoting_unheld.get_mut(&region) else {
                return;
            };
            blocks
                .iter()
                .filter(|cached| demote.seen.insert(cached.key))
                .cloned()
                .collect()
        };
        if unique.is_empty() {
            return;
        }
        let (reclaims, live_unheld) = self.region_unheld_tail_candidates(&unique);
        let mut joined_pending: Vec<QueuedDemote> = Vec::new();
        let mut queued: Vec<(GroupId, u8, QueuedDemote)> = Vec::new();
        for candidate in live_unheld {
            let item = QueuedDemote {
                group_idx: candidate.group,
                block: candidate.block,
                key: candidate.key,
            };
            if self.tier.storing.contains_key(&candidate.key) {
                joined_pending.push(item);
            } else if let Some(group) = self.groups.get(candidate.group).map(WorkerGroup::id) {
                queued.push((group, candidate.class, item));
            }
        }
        if !joined_pending.is_empty() {
            self.reserve_queued(joined_pending.iter().map(|item| item.key), reservations);
        }
        if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
            demote.queued_reclaims.extend(reclaims);
            for item in joined_pending {
                demote.pending.insert(item.key, item);
            }
            for (group, class, item) in queued {
                demote
                    .queued_demotes
                    .entry((group, class))
                    .or_default()
                    .push_back(item);
            }
        }
    }

    /// Advances queued `DemoteUnheld` classification, reclaims, and host-store demotions.
    ///
    /// When `deadline` is `Some(limit)` (active online traffic with a measured GPU step duration),
    /// every phase runs in adaptive doubling + rate-fit quanta bounded by `limit` and
    /// `should_yield()`, and keeps at most one bounded `Request::Store` wave in flight per region
    /// so `Completion::Stored`, `Completion::Evicted`, and `Completion::Freed` bursts remain
    /// strictly bounded on both the scheduler and the storage server. When `deadline` is `None`
    /// (idle server or unmeasured start), advances a full ring/copy-budget wave synchronously.
    /// Returns `true` if any `Input::Reclaim` or `Input::Demote` was submitted.
    pub(in crate::scheduler) fn advance_demote_unheld(
        &mut self,
        deadline: Option<Instant>,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> bool {
        if self.tier.demoting_unheld.is_empty() {
            return false;
        }
        let regions: Vec<u8> = self.tier.demoting_unheld.keys().copied().collect();
        let mut reclaim_budget = self.pair.max_evict_keys();
        let mut staged_group_bytes: HashMap<GroupId, u64> = HashMap::new();
        let mut any_inputs = false;
        let mut classify_pacer = AdaptivePacer::new();
        let mut reclaim_pacer = AdaptivePacer::new();

        'regions: for region in regions {
            let Some(reservations) = self
                .tier
                .demoting_unheld
                .get(&region)
                .map(|demote| demote.reservations.clone())
            else {
                continue;
            };

            // Phase 1: classify remaining raw `CachedBlock`s incrementally.
            while let Some((blocks, cursor)) = self
                .tier
                .demoting_unheld
                .get(&region)
                .and_then(|demote| demote.unclassified.as_ref())
                .map(|(blocks, cursor)| (Arc::clone(blocks), *cursor))
            {
                if should_yield() || deadline.is_some_and(|limit| Instant::now() >= limit) {
                    break 'regions;
                }
                let remaining = blocks.len().saturating_sub(cursor);
                let take = if deadline.is_some() {
                    classify_pacer.quantum.min(remaining)
                } else {
                    remaining
                };
                let end = cursor + take;
                let batch_start = deadline.map(|_| Instant::now());
                self.classify_demote_unheld_slice(region, &blocks[cursor..end], &reservations);
                if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                    if end >= blocks.len() {
                        demote.unclassified = None;
                    } else {
                        demote.unclassified = Some((blocks, end));
                    }
                }
                if let (Some(limit), Some(started)) = (deadline, batch_start) {
                    let done_at = Instant::now();
                    classify_pacer.record(
                        take.max(1),
                        done_at.saturating_duration_since(started),
                        limit.saturating_duration_since(done_at),
                    );
                }
            }

            // Phase 2: advance queued maintenance reclaims incrementally with its own pacer so
            // cheap Phase 1 classification never inflates `Input::Reclaim` + `perform_into` quanta.
            while reclaim_budget > 0 {
                let queued_len = self
                    .tier
                    .demoting_unheld
                    .get(&region)
                    .map_or(0, |demote| demote.queued_reclaims.len());
                if queued_len == 0 {
                    break;
                }
                if should_yield() || deadline.is_some_and(|limit| Instant::now() >= limit) {
                    break 'regions;
                }
                let take = if deadline.is_some() {
                    reclaim_pacer.quantum.min(reclaim_budget).min(queued_len)
                } else {
                    reclaim_budget.min(queued_len)
                };
                let batch_start = deadline.map(|_| Instant::now());
                let mut reclaims_batch = Vec::with_capacity(take);
                if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                    for _ in 0..take {
                        if let Some(block) = demote.queued_reclaims.pop_front() {
                            reclaims_batch.push(block);
                        }
                    }
                }
                let taken = reclaims_batch.len();
                if taken == 0 {
                    break;
                }
                reclaim_budget -= taken;
                any_inputs = true;
                for block in reclaims_batch {
                    self.reclaim_for_maintenance(block);
                    self.take(Input::Reclaim { block });
                }
                self.perform_into(None, Some(&reservations));
                if let (Some(limit), Some(started)) = (deadline, batch_start) {
                    let done_at = Instant::now();
                    reclaim_pacer.record(
                        taken,
                        done_at.saturating_duration_since(started),
                        limit.saturating_duration_since(done_at),
                    );
                }
            }

            // Phase 3: drain detached buckets immediately; under online pacing, keep at most one
            // active `Request::Store` wave in flight per region.
            let buckets: Vec<(GroupId, u8)> = self
                .tier
                .demoting_unheld
                .get(&region)
                .map(|demote| demote.queued_demotes.keys().copied().collect())
                .unwrap_or_default();

            let mut active_buckets = Vec::new();
            for (group, class) in buckets {
                if !self.tier.stores_class(class) {
                    if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                        demote.unkept.get_or_insert(KeepFailure::NoHostTier);
                        demote.queued_demotes.remove(&(group, class));
                    }
                } else {
                    active_buckets.push((group, class));
                }
            }

            if self.online_step_time().is_some()
                && self
                    .tier
                    .demoting_unheld
                    .get(&region)
                    .is_some_and(|demote| !demote.pending.is_empty())
            {
                continue;
            }

            for (group, class) in active_buckets {
                let remaining_reserved = self.remaining_reservation_units(&reservations, class);
                if remaining_reserved == Some(0) {
                    self.drain_exhausted_demote_bucket(region, group, class);
                    continue;
                }
                let already_staged = staged_group_bytes.get(&group).copied().unwrap_or(0);
                let bucket = Bucket {
                    group,
                    class,
                    reservation: reservations.of(class),
                };
                let mut wave_budget = self.demote_wave_limit(bucket, already_staged);
                if let Some(cap) = remaining_reserved {
                    wave_budget = wave_budget.min(cap as usize);
                }
                if wave_budget == 0 {
                    continue;
                }
                let block_bytes = self.class_block_bytes(class).max(1);
                let mut staged_for_bucket = false;
                // Measure Phase 3's own `Input::Demote + perform_into` rate independently from
                // Phase 1/2 (and from skipped stale entries) so cheaper loops cannot overestimate
                // Phase 3's mutation quantum.
                let mut wave_scan_pacer = AdaptivePacer::new();
                let mut wave_mut_pacer = AdaptivePacer::new();

                while wave_budget > 0 {
                    let queue_len = self
                        .tier
                        .demoting_unheld
                        .get(&region)
                        .and_then(|demote| demote.queued_demotes.get(&(group, class)))
                        .map_or(0, VecDeque::len);
                    if queue_len == 0 {
                        break;
                    }
                    // Yield to an inbox message BEFORE staging any keys for this wave; once
                    // a `Request::Store` wave has begun, fill it up to `limit` (at most
                    // `step_time / 2`) or `wave_budget` so routine `Message::Submit` /
                    // `pair.signals()` traffic never truncates a wave to 1-3 blocks and
                    // wastes a multi-step GPU copy round-trip.
                    if (!staged_for_bucket && should_yield())
                        || deadline.is_some_and(|limit| Instant::now() >= limit)
                    {
                        break 'regions;
                    }
                    let mut_cap = if deadline.is_some() {
                        wave_mut_pacer.quantum.min(wave_budget).min(queue_len)
                    } else {
                        wave_budget.min(queue_len)
                    };
                    let scan_cap = if deadline.is_some() {
                        wave_scan_pacer.quantum.max(mut_cap.saturating_mul(2))
                    } else {
                        queue_len
                    };
                    let batch_start = deadline.map(|_| Instant::now());
                    let mut demotes_batch = Vec::with_capacity(mut_cap);
                    let mut joined_pending: Vec<QueuedDemote> = Vec::new();
                    let mut popped = 0usize;
                    let mut remove_bucket = false;
                    if let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
                        && let Some(queue) = demote.queued_demotes.get_mut(&(group, class))
                    {
                        while demotes_batch.len() < mut_cap && popped < scan_cap {
                            let Some(queued) = queue.pop_front() else {
                                break;
                            };
                            popped += 1;
                            let QueuedDemote {
                                group_idx,
                                block,
                                key,
                            } = queued;
                            let digest = hlse_core::key::Key(key.0);
                            let contexts = self.serving.contexts();
                            let still_live_unheld = contexts
                                .shared_entry(group_idx, &digest)
                                .and_then(|shared| shared.id)
                                == Some(block)
                                && contexts.holder_count(group_idx, &digest) == 0
                                && !contexts.has_tier_block(&digest);
                            if !still_live_unheld {
                                continue;
                            }
                            if self.tier.storing.contains_key(&key) {
                                joined_pending.push(queued);
                            } else {
                                demotes_batch.push((group_idx, block, key));
                                let entry = staged_group_bytes.entry(group).or_default();
                                *entry = entry.saturating_add(block_bytes);
                                wave_budget -= 1;
                            }
                        }
                        remove_bucket = queue.is_empty();
                    }
                    if remove_bucket
                        && let Some(demote) = self.tier.demoting_unheld.get_mut(&region)
                    {
                        demote.queued_demotes.remove(&(group, class));
                    }
                    if !joined_pending.is_empty() {
                        self.reserve_queued(
                            joined_pending.iter().map(|queued| queued.key),
                            &reservations,
                        );
                        if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                            for queued in joined_pending {
                                demote.pending.insert(queued.key, queued);
                            }
                        }
                    }
                    let mutated = demotes_batch.len();
                    if mutated > 0 {
                        any_inputs = true;
                        staged_for_bucket = true;
                        let mut issued = HashSet::new();
                        let mut targets: HashMap<Key, QueuedDemote, FastBuildHasher> =
                            HashMap::with_capacity_and_hasher(mutated, FastBuildHasher);
                        for (group_idx, block, key) in demotes_batch {
                            self.tier.offered.insert(key);
                            self.reclaim_for_maintenance(block);
                            self.take(Input::Demote { block });
                            targets.insert(
                                key,
                                QueuedDemote {
                                    group_idx,
                                    block,
                                    key,
                                },
                            );
                        }
                        self.perform_into(Some(&mut issued), Some(&reservations));
                        if let Some(demote) = self.tier.demoting_unheld.get_mut(&region) {
                            for key in issued {
                                if let Some(target) = targets.remove(&key) {
                                    demote.pending.insert(key, target);
                                }
                            }
                        }
                    }
                    if let (Some(limit), Some(started)) = (deadline, batch_start) {
                        let done_at = Instant::now();
                        let batch_elapsed = done_at.saturating_duration_since(started);
                        let remaining = limit.saturating_duration_since(done_at);
                        if mutated > 0 {
                            wave_mut_pacer.record(mutated, batch_elapsed, remaining);
                        } else {
                            wave_scan_pacer.record(popped.max(1), batch_elapsed, remaining);
                        }
                    }
                }

                // If this class's reservation just reached capacity while live blocks still sit in
                // `queued_demotes`, fold them into `demote.shortfall` immediately so the pass
                // replies as soon as the in-flight wave settles without needing an extra step.
                if self.remaining_reservation_units(&reservations, class) == Some(0) {
                    self.drain_exhausted_demote_bucket(region, group, class);
                }

                // Under online pacing, keep one active `Request::Store` wave per region at a time
                // so a single wave's `Completion::Stored` never combines multiple buckets.
                if deadline.is_some()
                    && (staged_for_bucket
                        || self
                            .tier
                            .demoting_unheld
                            .get(&region)
                            .is_some_and(|demote| !demote.pending.is_empty()))
                {
                    break;
                }
            }
        }

        if any_inputs {
            self.flush_stores();
            self.flush_evicts();
        }
        any_inputs
    }

    /// Reclaims disposable or already hosted pages. Saves each remaining
    /// complete block selected by the pool within the group's copy budget, under the reservation
    /// `reservations` names for its class. A block whose store is already under way waits for
    /// that store ([`Scheduler::reserve_queued`] moves one not yet submitted under the
    /// reservation).
    ///
    /// While online requests are active with a measured GPU step time, enqueues `blocks` in O(1)
    /// so classification and wave staging proceed post-dispatch within the online step budget.
    pub(in crate::scheduler) fn demote_unheld(
        &mut self,
        region: u8,
        blocks: Arc<[storage::protocol::CachedBlock]>,
        reservations: Reservations,
        reply: Sender<types::DemotedUnheld>,
    ) {
        if let Some(earlier) = self.tier.demoting_unheld.remove(&region) {
            let _ = earlier.reply.send(types::DemotedUnheld {
                unkept: Some(earlier.unkept.unwrap_or(KeepFailure::Superseded)),
                blocks: earlier.blocks,
                bytes: earlier.bytes,
                by_class: earlier.by_class,
                shortfall: earlier.shortfall,
            });
        }
        if blocks.is_empty() {
            let _ = reply.send(types::DemotedUnheld::default());
            return;
        }
        if self.measured_step_time().is_some() {
            self.tier.demoting_unheld.insert(
                region,
                DemoteUnheld {
                    reply,
                    reservations,
                    unclassified: Some((blocks, 0)),
                    seen: HashSet::with_hasher(FastBuildHasher),
                    pending: HashMap::with_hasher(FastBuildHasher),
                    queued_reclaims: VecDeque::new(),
                    queued_demotes: BTreeMap::new(),
                    unkept: None,
                    blocks: 0,
                    bytes: 0,
                    by_class: Vec::new(),
                    shortfall: Vec::new(),
                },
            );
            return;
        }
        self.tier.demoting_unheld.insert(
            region,
            DemoteUnheld {
                reply,
                reservations: reservations.clone(),
                unclassified: None,
                seen: HashSet::with_hasher(FastBuildHasher),
                pending: HashMap::with_hasher(FastBuildHasher),
                queued_reclaims: VecDeque::new(),
                queued_demotes: BTreeMap::new(),
                unkept: None,
                blocks: 0,
                bytes: 0,
                by_class: Vec::new(),
                shortfall: Vec::new(),
            },
        );
        self.classify_demote_unheld_slice(region, &blocks, &reservations);
        self.advance_demote_unheld(None, &mut || false);
        self.flush_stores();
        self.flush_evicts();
        self.reply_to_demote();
    }

    /// Stores to the host tier every published block in `classes` the write policy has not offered
    /// it; the keys of the stores this issued (a block of a class without a host tier issues none).
    fn store_unoffered_in(&mut self, classes: &HashSet<u8>) -> HashSet<Key> {
        let unoffered: Vec<(usize, Key)> = self
            .blocks
            .catalogue
            .published_keys_in(classes)
            .into_iter()
            .filter(|(_, key)| !self.tier.offered.contains(key))
            .collect();
        let mut issued = HashSet::new();
        for (block, key) in unoffered {
            self.tier.offered.insert(key);
            self.take(Input::Store { block });
        }
        self.perform_into(Some(&mut issued), None);
        self.flush_stores();
        issued
    }

    /// Joins stores already under way and issues every remaining required store, including
    /// blocks whose earlier write-through offer was skipped, each under the reservation
    /// `reservations` names for its class (a joined store not yet submitted moves under it,
    /// [`Scheduler::reserve_queued`]). Returns the keys the stores keep, or the first key the
    /// machine issued no store for, which leaves the request on the device.
    pub(in crate::scheduler) fn store_for_yield(
        &mut self,
        blocks: HashMap<Key, (usize, u8)>,
        reservations: Option<&Reservations>,
    ) -> Result<HashSet<Key>, Key> {
        if let Some(reservations) = reservations {
            let joined: Vec<Key> = blocks
                .keys()
                .filter(|key| self.tier.storing.contains_key(key))
                .copied()
                .collect();
            self.reserve_queued(joined, reservations);
        }
        for (&key, &(block, _)) in &blocks {
            if !self.tier.storing.contains_key(&key) {
                self.tier.offered.insert(key);
                self.take(Input::Store { block });
            }
        }
        self.perform_into(None, reservations);
        self.flush_stores();
        if let Some(&key) = blocks
            .keys()
            .find(|key| !self.tier.storing.contains_key(key))
        {
            return Err(key);
        }
        Ok(blocks.into_keys().collect())
    }
}

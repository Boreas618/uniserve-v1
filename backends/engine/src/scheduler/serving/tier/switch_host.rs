//! Event-driven temporary switch-host reload and detach state machine.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use hlse_core::serving::Input;
use storage::Key;
use storage::runtime::{self, OwnerId};

use super::PendingCatalogue;
use crate::scheduler::serving::StoreEnd;
use crate::scheduler::{Listing, Scheduler};

/// Upper bound on keys submitted in a single pre-detach Host->Device reload wave so each wave
/// fits cleanly inside `copy_budget` and any slot page table.
const MAX_RELOAD_WAVE_KEYS: usize = 64;

/// Wall-clock budget for best-effort cold (non-`priority_shared`) pre-detach host reloads while
/// live serving requests are active, preventing post-switch or rollback detach from stalling
/// steady-state serving for tens of seconds.
const ACTIVE_SERVING_COLD_RELOAD_BUDGET: Duration = Duration::from_millis(50);

/// Maximum cold (non-`priority_shared`) host blocks submitted for pre-detach reload while live
/// serving requests are active, bounding H2D traffic and `Request::Load` wave fanout.
const MAX_ACTIVE_SERVING_COLD_RELOAD_BLOCKS: usize = 256;

/// Event-driven Host->Device reload executed during `Message::DetachHost` before dropping
/// temporary switch-time host regions, restoring surviving host-only prefix blocks (prioritizing
/// overwritten `KeyForm::Snapshot` checkpoints) into free GPU cache capacity without evicting live
/// GPU blocks or preempting requests.
pub(in crate::scheduler) struct SwitchHostDetach {
    /// Original class filter passed to `Message::DetachHost` (`empty` detaches all `switch_hosted`).
    classes: Vec<u8>,
    /// Reply channel sent once reload (if any), catalogue relist, and `ForgetTier` finish.
    reply: Sender<()>,
    /// `(group_index, temporary_owner)` attached to receive `Request::Load` copies (`None` once
    /// detached).
    owner: Option<(usize, OwnerId)>,
    /// Remaining host-only `(class, key, priority_shared)` blocks to reload onto GPU
    /// (anchored shared-prefix overwritten snapshots first, then ordinary overwritten snapshots,
    /// then appended blocks).
    queue: VecDeque<(u8, Key, bool)>,
    /// Classes whose reload stopped early because the device arena filled or returned `Shortage`.
    stopped_classes: HashSet<u8>,
    /// Active wave's in-flight `Request::Load` positions: `(class, at) -> (key, settled)` where
    /// `Some(true)` indicates `owner` holds the loaded position and needs `Request::Release`, and
    /// `Some(false)` indicates `owner` holds nothing at `(class, at)`.
    in_flight: HashMap<(u8, u32), (Key, Option<bool>)>,
    /// Count of coalesced `Request::Release` RPCs still pending for the just-finished wave.
    pending_releases: usize,
    /// Remaining `Listing::Catalogue` completions before finalizing detach after reload so
    /// `Serving` learns every reloaded device block before `ForgetTier` drops the host tier.
    awaiting_catalogue: Option<usize>,
    /// Cold (non-`priority_shared`) blocks submitted for reload during this detach.
    cold_submitted: usize,
    reloaded: usize,
    skipped: usize,
    stopped_short: usize,
    started: Instant,
}

impl Scheduler {
    /// requests), refreshes the scheduler catalogue so `Serving` learns them on GPU, and then
    /// forgets the detached host tier and replies.
    pub(in crate::scheduler) fn detach_host(&mut self, classes: Vec<u8>, reply: Sender<()>) {
        if let Some(earlier) = self.tier.detaching_host.take() {
            if let Some((home, owner)) = earlier.owner {
                self.exec.detaching.insert(owner, home);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
            }
            self.finalize_detach_host(&earlier.classes, earlier.reply);
        }

        let detaching: Vec<u8> = if classes.is_empty() {
            self.tier
                .switch_hosted
                .iter()
                .copied()
                .filter(|c| !self.tier.hosted.contains(c))
                .collect()
        } else {
            classes
                .iter()
                .copied()
                .filter(|c| self.tier.switch_hosted.contains(c) && !self.tier.hosted.contains(c))
                .collect()
        };

        if detaching.is_empty()
            || self.lifecycle.draining.is_some()
            || self.lifecycle.paused
            || self.lifecycle.stopped
            || self.groups.is_empty()
        {
            self.finalize_detach_host(&classes, reply);
            return;
        }

        let Some(home) = (0..self.groups.len())
            .filter(|&index| self.groups[index].held < self.slots(index))
            .max_by_key(|&index| self.slots(index) - self.groups[index].held)
        else {
            self.finalize_detach_host(&classes, reply);
            return;
        };

        self.ensure_shared_prefix_snapshots_anchored();
        let queue = self.host_only_blocks_for_detach(home, &detaching);
        if queue.is_empty() {
            self.finalize_detach_host(&classes, reply);
            return;
        }

        let owner = self.alloc_owner();
        let group = self.groups[home].id();
        self.groups[home].held += 1;
        self.pair.submit(runtime::Request::Attach { owner, group });

        self.tier.detaching_host = Some(SwitchHostDetach {
            classes,
            reply,
            owner: Some((home, owner)),
            queue,
            stopped_classes: HashSet::new(),
            in_flight: HashMap::new(),
            pending_releases: 0,
            awaiting_catalogue: None,
            cold_submitted: 0,
            reloaded: 0,
            skipped: 0,
            stopped_short: 0,
            started: self.clock.now(),
        });
        self.advance_switch_host_detach();
    }

    /// Aborts any remaining pre-detach Host->Device reload waves once a drain begins so drain
    /// never waits behind best-effort host-tier reload.
    pub(in crate::scheduler) fn abort_switch_host_detach(&mut self) {
        let Some(detach) = self.tier.detaching_host.as_mut() else {
            return;
        };
        detach.stopped_short = detach.stopped_short.saturating_add(detach.queue.len());
        detach.queue.clear();
        let finalize_now = detach.awaiting_catalogue.is_some()
            || (detach.in_flight.is_empty() && detach.pending_releases == 0);
        if finalize_now && let Some(mut detach) = self.tier.detaching_host.take() {
            if let Some((home, owner)) = detach.owner.take() {
                self.exec.detaching.insert(owner, home);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
            }
            self.finalize_detach_host(&detach.classes, detach.reply);
        }
    }

    /// Whether group `home` currently has at least one active serving request.
    fn has_active_requests(&self, home: usize) -> bool {
        self.requests
            .homes
            .iter()
            .any(|(req, &group)| group == home && self.serving.view(req.0).is_some())
    }

    /// Whether cold (non-`priority_shared`) host-only snapshots and appended prefixes should be
    /// reloaded on `Message::DetachHost`.
    ///
    /// Skips cold blocks when observed prefix sharing is negligible (`< 1%` hit rate) or when
    /// live requests are actively serving with zero observed prefix hits (e.g. unique-prompt
    /// workloads after switch promotion or rollback), while preserving full cold reload on idle
    /// schedulers and genuine shared-prefix workloads (`>= 1%` hit rate).
    fn should_reload_cold_on_detach(&self, home: usize) -> bool {
        let stats = &self.obs.stats.prefix_cache_stats;
        let hits = stats.base.hits.saturating_add(stats.host_hits);
        let queries = stats.base.queries;
        if queries > 0 {
            hits.saturating_mul(100) >= queries
        } else {
            !self.has_active_requests(home) || hits > 0
        }
    }

    /// Collects host-tier blocks of `detaching` classes that are not currently resident on GPU in
    /// `home`, ordered with anchored shared-prefix overwritten snapshots first (`holders(anchor)
    /// >= 2`), followed (when [`Self::should_reload_cold_on_detach`] holds) by ordinary
    /// overwritten `KeyForm::Snapshot` checkpoints, then appended KV blocks.
    fn host_only_blocks_for_detach(
        &self,
        home: usize,
        detaching: &[u8],
    ) -> VecDeque<(u8, Key, bool)> {
        let reload_cold = self.should_reload_cold_on_detach(home);
        let contexts = self.serving.contexts();
        let mut seen = HashSet::new();
        let mut shared_snapshots = Vec::new();
        let mut snapshots = Vec::new();
        let mut prefixes = Vec::new();
        for (digest, shared) in contexts.tier_blocks() {
            if contexts
                .shared_entry(home, &digest)
                .is_some_and(|entry| entry.id.is_some())
            {
                continue;
            }
            let Some(&class) = self.arenas.contexts.get(shared.ctx) else {
                continue;
            };
            if !detaching.contains(&class) {
                continue;
            }
            let key = Key(digest.0);
            if !seen.insert(key) {
                continue;
            }
            if self.arenas.overwritten.contains(&class) {
                let is_shared = self
                    .blocks
                    .catalogue
                    .is_anchored_shared_key(&key, |anchor| {
                        self.handoff
                            .adopted_holders
                            .effective_holder_count(contexts, home, anchor)
                    });
                if is_shared {
                    shared_snapshots.push((class, key, true));
                } else if reload_cold {
                    snapshots.push((class, key, false));
                }
            } else if reload_cold {
                prefixes.push((class, key, false));
            }
        }
        let mut queue =
            VecDeque::with_capacity(shared_snapshots.len() + snapshots.len() + prefixes.len());
        queue.extend(shared_snapshots);
        queue.extend(snapshots);
        queue.extend(prefixes);
        queue
    }

    /// Bytes of free immutable-arena (`ro`) headroom reserved for active live-decode publishing on
    /// group `home` so best-effort pre-detach host reloads never fill `ro` into steady-state
    /// eviction thrashing. Returns `0` when no serving requests are active on `home`.
    pub(super) fn switch_host_detach_ro_reserve(
        &self,
        home: usize,
        rw_arena: u32,
        ro_arena: u32,
    ) -> u64 {
        if !self.has_active_requests(home) {
            return 0;
        }
        let step_reserve: u64 = self
            .immutable_class_rooms(home)
            .into_iter()
            .map(|class| {
                class
                    .places
                    .bytes()
                    .get(&ro_arena)
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(class.demand)
            })
            .fold(0u64, u64::saturating_add);
        step_reserve.max(self.dual_low_watermark_bytes(rw_arena))
    }

    /// Bytes of free mutable-arena (`rw`) headroom reserved for active decode growth on group
    /// `home` so best-effort cold pre-detach host reloads never starve live decode steps into
    /// compaction stalls or preemptions. Returns `0` when no serving requests are active on `home`.
    pub(super) fn switch_host_detach_rw_reserve(&self, home: usize, rw_arena: u32) -> u64 {
        if !self.has_active_requests(home) {
            return 0;
        }
        let horizon = self
            .groups
            .get(home)
            .map_or(2, |group| group.config.queue_depth.max(1) + 1);
        let step_reserve: u64 = self
            .class_rooms(home, horizon)
            .into_iter()
            .map(|class| {
                class
                    .places
                    .bytes()
                    .get(&rw_arena)
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(class.demand)
            })
            .fold(0u64, u64::saturating_add);
        if self.dual_pair(rw_arena).is_some() {
            step_reserve.max(self.dual_steady_rw_headroom_bytes(rw_arena))
        } else {
            step_reserve
        }
    }

    /// Drives the next Host->Device reload wave for an active [`SwitchHostDetach`], bounded by
    /// exact free device allocator bytes (reserving active publish headroom in `ro` for ordinary
    /// cold blocks) and `copy_budget`, or finishes reload and submits `Detach` + `List` once all
    /// eligible blocks have been processed.
    pub(in crate::scheduler::serving) fn advance_switch_host_detach(&mut self) {
        let (home, owner) = match self.tier.detaching_host.as_ref() {
            Some(detach)
                if detach.awaiting_catalogue.is_none()
                    && detach.in_flight.is_empty()
                    && detach.pending_releases == 0 =>
            {
                let Some(owner) = detach.owner else {
                    return;
                };
                owner
            }
            _ => return,
        };

        if self.lifecycle.draining.is_some() || self.lifecycle.paused || self.lifecycle.stopped {
            if let Some(detach) = self.tier.detaching_host.as_mut() {
                detach.stopped_short = detach.stopped_short.saturating_add(detach.queue.len());
                detach.queue.clear();
            }
            self.finish_switch_host_detach_loads();
            return;
        }

        let max_blocks = (self.groups[home].capacity.max_model_len as usize
            / self.arenas.block_size.max(1))
        .max(1);
        let group_id = self.groups[home].id();
        let group_busy =
            self.groups[home].in_flight > 0 || self.exec.pending_carriers.contains_key(&group_id);
        let has_active_requests = self.has_active_requests(home);
        let now = self.clock.now();

        loop {
            let next = {
                let Some(detach) = self.tier.detaching_host.as_mut() else {
                    return;
                };
                while let Some(&(class, _, priority_shared)) = detach.queue.front() {
                    if !priority_shared && detach.stopped_classes.contains(&class) {
                        detach.queue.pop_front();
                        detach.stopped_short += 1;
                    } else {
                        break;
                    }
                }
                detach
                    .queue
                    .front()
                    .map(|&(class, _, priority_shared)| (class, priority_shared))
            };

            let Some((class, priority_shared)) = next else {
                self.finish_switch_host_detach_loads();
                return;
            };

            // Cap best-effort cold reloads by wall time and total block budget whenever live
            // serving requests are active (`priority_shared` anchored snapshots stay exempt).
            let cold_remaining = if !priority_shared && has_active_requests {
                let Some(detach) = self.tier.detaching_host.as_mut() else {
                    return;
                };
                let time_exceeded = now.saturating_duration_since(detach.started)
                    >= ACTIVE_SERVING_COLD_RELOAD_BUDGET;
                let rem =
                    MAX_ACTIVE_SERVING_COLD_RELOAD_BLOCKS.saturating_sub(detach.cold_submitted);
                if time_exceeded || rem == 0 {
                    let mut kept = VecDeque::new();
                    while let Some(item) = detach.queue.pop_front() {
                        if item.2 {
                            kept.push_back(item);
                        } else {
                            detach.stopped_short += 1;
                        }
                    }
                    detach.queue = kept;
                    continue;
                }
                rem
            } else {
                usize::MAX
            };

            let block_bytes = self.class_block_bytes(class).max(1);
            let regions = self.groups[home].regions(class);
            let Some(&rw_region) = regions.first() else {
                self.stop_detach_class(class, priority_shared);
                continue;
            };
            let rw_arena = self.arena(rw_region);
            let ro_arena = regions.get(1).map(|&region| self.arena(region));

            // In dual-arena mode, reloaded blocks publish into `ro` (`publish_block_if_dual`);
            // bound ordinary cold reloads by exact free `ro` bytes above active decode publish
            // reserve so reloading stale host blocks never triggers self-inflicted GPU eviction
            // thrashing, while anchored shared-prefix snapshots still reload whenever `ro` can
            // hold them.
            let by_ro = if let Some(ro) = ro_arena {
                let (held, capacity) = self.allocator.usage(ro);
                let free = capacity.saturating_sub(held);
                let reserve = if priority_shared {
                    0
                } else {
                    self.switch_host_detach_ro_reserve(home, rw_arena, ro)
                };
                let avail = free.saturating_sub(reserve);
                if avail < block_bytes {
                    self.stop_detach_class(class, priority_shared);
                    continue;
                }
                usize::try_from(avail / block_bytes).unwrap_or(usize::MAX)
            } else {
                usize::MAX
            };

            let (rw_held, rw_cap) = self.allocator.usage(rw_arena);
            let rw_free = rw_cap.saturating_sub(rw_held);
            let rw_reserve = if priority_shared {
                0
            } else {
                self.switch_host_detach_rw_reserve(home, rw_arena)
            };
            let rw_avail = rw_free.saturating_sub(rw_reserve);
            if rw_avail < block_bytes {
                // In dual-arena mode, a previous wave's `publish_block_if_dual` `Move` may still
                // be draining `rw -> ro` on the active/pending carrier batch; wait for its `Freed`
                // or batch completion before giving up on `class`.
                if ro_arena.is_some() && group_busy {
                    return;
                }
                self.stop_detach_class(class, priority_shared);
                continue;
            }

            let by_rw = usize::try_from(rw_avail / block_bytes).unwrap_or(usize::MAX);
            let by_budget = usize::try_from(self.policy.budget.copy_budget / block_bytes)
                .unwrap_or(usize::MAX)
                .max(1);
            let limit = by_budget
                .min(by_rw)
                .min(by_ro)
                .min(cold_remaining)
                .min(max_blocks)
                .min(MAX_RELOAD_WAVE_KEYS);

            let mut wave = Vec::with_capacity(limit);
            if let Some(detach) = self.tier.detaching_host.as_mut() {
                while wave.len() < limit
                    && detach
                        .queue
                        .front()
                        .is_some_and(|&(c, _, p)| c == class && p == priority_shared)
                {
                    if let Some((_, key, _)) = detach.queue.pop_front() {
                        wave.push(key);
                    }
                }
                if !priority_shared {
                    detach.cold_submitted = detach.cold_submitted.saturating_add(wave.len());
                }
            }
            if wave.is_empty() {
                continue;
            }

            // Overwritten checkpoints live at column `1..=max_blocks`; appended blocks at `0..`.
            let base_at: u32 = if self.arenas.overwritten.contains(&class) {
                1
            } else {
                0
            };
            for (offset, key) in wave.into_iter().enumerate() {
                let at = base_at.saturating_add(u32::try_from(offset).unwrap_or(u32::MAX));
                self.pair.submit(runtime::Request::Load {
                    owner,
                    class,
                    at,
                    keys: vec![key],
                });
                if let Some(detach) = self.tier.detaching_host.as_mut() {
                    detach.in_flight.insert((class, at), (key, None));
                }
            }
            return;
        }
    }

    /// Handles `Load` / `Finish` completions for an active [`SwitchHostDetach`] reload owner.
    /// Marks `class` as stopped for further pre-detach host reloads and drops any remaining
    /// front-of-queue priority items for `class` when `priority_shared` is set.
    fn stop_detach_class(&mut self, class: u8, priority_shared: bool) {
        if let Some(detach) = self.tier.detaching_host.as_mut() {
            detach.stopped_classes.insert(class);
            if priority_shared {
                while detach
                    .queue
                    .front()
                    .is_some_and(|&(c, _, p)| c == class && p)
                {
                    detach.queue.pop_front();
                    detach.stopped_short += 1;
                }
            }
        }
    }

    pub(super) fn switch_host_detach_loaded(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        loaded: Option<bool>,
    ) -> bool {
        let wave_done = {
            let Some(detach) = self.tier.detaching_host.as_mut() else {
                return false;
            };
            if detach.owner.map(|(_, o)| o) != Some(owner) {
                return false;
            }
            if let Some((_, settled)) = detach.in_flight.get_mut(&(class, at)) {
                match loaded {
                    Some(true) => {
                        detach.reloaded += 1;
                        *settled = Some(true);
                    }
                    Some(false) => {
                        detach.skipped += 1;
                        *settled = Some(false);
                    }
                    None => {
                        detach.stopped_short += 1;
                        *settled = Some(false);
                    }
                }
            }
            !detach.in_flight.is_empty()
                && detach
                    .in_flight
                    .values()
                    .all(|(_, settled)| settled.is_some())
        };
        if wave_done {
            self.settle_switch_host_detach_wave();
        }
        true
    }

    /// Handles `Completion::Shortage` for an active [`SwitchHostDetach`] reload owner without
    /// evicting live GPU blocks or preempting requests: stops further reload for `class`.
    pub(super) fn switch_host_detach_short(&mut self, owner: OwnerId, class: u8, at: u32) -> bool {
        let wave_done = {
            let Some(detach) = self.tier.detaching_host.as_mut() else {
                return false;
            };
            if detach.owner.map(|(_, o)| o) != Some(owner) {
                return false;
            }
            detach.stopped_classes.insert(class);
            if let Some((_, settled)) = detach.in_flight.get_mut(&(class, at)) {
                detach.stopped_short += 1;
                *settled = Some(false);
            }
            !detach.in_flight.is_empty()
                && detach
                    .in_flight
                    .values()
                    .all(|(_, settled)| settled.is_some())
        };
        if wave_done {
            self.settle_switch_host_detach_wave();
        }
        true
    }

    /// Releases positions filled by the completed reload wave so `owner`'s reference drops while
    /// newly loaded shared blocks remain cached on GPU (`refs: 2 -> 1`) and positions `0..` / `1..=`
    /// can be reused by the next wave.
    fn settle_switch_host_detach_wave(&mut self) {
        let (owner, mut positions) = {
            let Some(detach) = self.tier.detaching_host.as_mut() else {
                return;
            };
            let Some((_, owner)) = detach.owner else {
                return;
            };
            let positions: Vec<(u8, u32)> = detach
                .in_flight
                .drain()
                .filter_map(|(pos, (_, settled))| (settled == Some(true)).then_some(pos))
                .collect();
            (owner, positions)
        };
        if positions.is_empty() {
            self.advance_switch_host_detach();
            return;
        }
        positions.sort_unstable();
        let mut runs: Vec<(u8, u32, u32)> = Vec::new();
        for (class, at) in positions {
            match runs.last_mut() {
                Some((last_class, start, count))
                    if *last_class == class && start.checked_add(*count) == Some(at) =>
                {
                    *count += 1;
                }
                _ => runs.push((class, at, 1)),
            }
        }
        if let Some(detach) = self.tier.detaching_host.as_mut() {
            detach.pending_releases = runs.len();
        }
        for (class, at, count) in runs {
            self.pair.submit(runtime::Request::Release {
                owner,
                class,
                at,
                count,
                after: Vec::new(),
            });
        }
    }

    /// Tracks `Request::Release` completion for an active [`SwitchHostDetach`] reload owner.
    pub(in crate::scheduler) fn switch_host_detach_released(&mut self, owner: OwnerId) {
        let ready = {
            let Some(detach) = self.tier.detaching_host.as_mut() else {
                return;
            };
            if detach.owner.map(|(_, o)| o) != Some(owner) || detach.pending_releases == 0 {
                return;
            }
            detach.pending_releases -= 1;
            detach.pending_releases == 0
        };
        if ready {
            self.advance_switch_host_detach();
        }
    }

    /// Detaches the temporary reload owner and, when any block was reloaded onto GPU while not
    /// draining, lists the pool catalogue so `Serving` learns the newly GPU-resident blocks before
    /// `ForgetTier` removes the temporary host tier.
    fn finish_switch_host_detach_loads(&mut self) {
        let (owner, reloaded, skip_catalogue) = {
            let Some(detach) = self.tier.detaching_host.as_mut() else {
                return;
            };
            (
                detach.owner.take(),
                detach.reloaded,
                self.lifecycle.draining.is_some()
                    || self.lifecycle.paused
                    || self.lifecycle.stopped,
            )
        };
        if let Some((home, owner)) = owner {
            self.exec.detaching.insert(owner, home);
            self.pair.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }
        if reloaded > 0 && !skip_catalogue {
            let prior_catalogues = self
                .tier
                .listing
                .iter()
                .filter(|listing| matches!(listing, Listing::Catalogue { .. }))
                .count()
                + self
                    .tier
                    .pending_catalogue
                    .iter()
                    .filter(|item| matches!(item, PendingCatalogue::Catalogue { .. }))
                    .count();
            if let Some(detach) = self.tier.detaching_host.as_mut() {
                detach.awaiting_catalogue = Some(prior_catalogues + 1);
            }
            self.list_catalogue(false);
            return;
        }
        if let Some(detach) = self.tier.detaching_host.take() {
            tracing::info!(
                scheduler = self.policy.index,
                reloaded = detach.reloaded,
                skipped = detach.skipped,
                stopped_short = detach.stopped_short,
                elapsed_ms = self
                    .clock
                    .now()
                    .saturating_duration_since(detach.started)
                    .as_secs_f64()
                    * 1e3,
                "finished pre-detach switch-host reload check"
            );
            self.finalize_detach_host(&detach.classes, detach.reply);
        }
    }

    /// Called right after `catalogued(...)` completes a `Listing::Catalogue`: finalizes a waiting
    /// [`SwitchHostDetach`] once its post-reload catalogue listing has been learned.
    pub(super) fn switch_host_detach_catalogued(&mut self) {
        let done = match self.tier.detaching_host.as_mut() {
            Some(detach) => match detach.awaiting_catalogue.as_mut() {
                Some(remaining) => {
                    *remaining = remaining.saturating_sub(1);
                    *remaining == 0
                }
                None => false,
            },
            None => false,
        };
        if done && let Some(detach) = self.tier.detaching_host.take() {
            tracing::info!(
                scheduler = self.policy.index,
                reloaded = detach.reloaded,
                skipped = detach.skipped,
                stopped_short = detach.stopped_short,
                elapsed_ms = self
                    .clock
                    .now()
                    .saturating_duration_since(detach.started)
                    .as_secs_f64()
                    * 1e3,
                "reloaded switch-host blocks to GPU before detaching temporary host tier"
            );
            self.finalize_detach_host(&detach.classes, detach.reply);
        }
    }

    /// Drops `classes` (or all classes when empty) from `self.switch_hosted`, emits
    /// `Input::ForgetTier` for tier blocks whose classes no longer have a host tier, clears stale
    /// offer tracking, and replies to `Message::DetachHost`.
    fn finalize_detach_host(&mut self, classes: &[u8], reply: Sender<()>) {
        if classes.is_empty() {
            self.tier.switch_hosted.clear();
        } else {
            self.tier.switch_hosted.retain(|c| !classes.contains(c));
        }
        // Abort any unsubmitted queued stores for classes that no longer have an attached host
        // tier so pending eviction-demotions fall back immediately instead of targeting a detached
        // host region.
        let detached_buckets: Vec<(runtime::GroupId, u8)> = self
            .tier
            .pending_stores
            .keys()
            .copied()
            .filter(|(_, class)| {
                !self.tier.hosted.contains(class) && !self.tier.switch_hosted.contains(class)
            })
            .collect();
        let mut aborted_stores = Vec::new();
        for bucket in detached_buckets {
            if let Some(queue) = self.tier.pending_stores.remove(&bucket) {
                aborted_stores.extend(queue);
            }
        }
        if !aborted_stores.is_empty() {
            self.stored(
                aborted_stores
                    .into_iter()
                    .map(|key| (key, StoreEnd::Failed)),
            );
        }
        // Drop every host-tier block belonging to a class that no longer has any attached host
        // tier (`hosted` or `switch_hosted`), so future arrivals never try to `Load` from a
        // detached host region and subsequent switches actually store recomputed blocks into their
        // fresh host region.
        let digests: Vec<hlse_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .filter(|(_, shared)| {
                self.arenas.contexts.get(shared.ctx).is_some_and(|class| {
                    !self.tier.hosted.contains(class) && !self.tier.switch_hosted.contains(class)
                })
            })
            .map(|(digest, _)| digest)
            .collect();
        for digest in &digests {
            let key = storage::Key(digest.0);
            self.tier.offered.remove(&key);
            self.tier.unfilled_loaded.remove(&key);
        }
        if !digests.is_empty() {
            self.take(Input::ForgetTier { digests });
            self.perform();
        }
        // If steady-state `hosted` is empty, forget remaining offered keys so a later switch can
        // re-offload blocks into a fresh temporary host region.
        if self.tier.hosted.is_empty() && self.tier.switch_hosted.is_empty() {
            self.tier.offered.clear();
            self.tier.unfilled_loaded.clear();
        }
        let _ = reply.send(());
    }
}

//! The page reserve: room kept free for already-scheduled batches, so that a batch's pages find
//! room on their first `allocate` and publish cleanly while the cache is full of unheld blocks
//! (`Scheduler::refill`).
//!
//! A prefix cache retains every published block until something needs its room, so a server
//! that served long enough runs with its arenas full of blocks no running request holds. Without
//! a reserve, the room for a step is made when its `Grow` falls short: the allocator's migration,
//! the shortage's relief and the evictions all run on the scheduler's thread between two steps,
//! and the evicted pages are placeable only after the next batch completes, so the device waits
//! for the host. The reserve makes that room proactively after a step is formed, while the steps
//! in flight run.
//!
//! Demand is computed strictly from currently scheduled batches (`exec.growing`, `exec.launched`,
//! `tier.loading`, `handoff.importing`) — never estimated from `queue_depth` or unscheduled
//! waiting queues ([`Scheduler::scheduled_grow_blocks`], [`Scheduler::scheduled_publish_blocks`]).
//! The refill is the earliest point at which an eviction reaches the pool ahead of the `Grow`s or
//! `Commit`s it makes room for: the queue pair holds every `Evict` behind the releases still
//! being stamped (`Pair::submit`), so an eviction issued when a step's `Grow`s are formed reaches
//! the pool ahead of subsequent placements and publishes.
//!
//! Room is counted in places of each page size ([`Places`]), never in bytes summed across sizes:
//! an allocator places a page only in a place of its own size (a vacant slot of a run of the
//! size, or free cells a new run of the size takes), so free bytes of one size are no room for
//! another. The refill counts each size's room as the allocator places it now (`Fit::now`): the
//! steps formed before room returns place their pages in the room that has arrived, so no step
//! relies on room still on its way, neither the places a compaction is emptying (its moves end
//! behind the copies in flight, at most two cells a `migrate`) nor the pages of evictions the
//! pool has not freed. What a size lacks beyond the room now is evicted, less the places of
//! evictions already made and not yet freed, which would otherwise be evicted again each step
//! until they arrive. Evictions follow the cache's least-recently-used order, superseded decode
//! checkpoints first (`Blocks::supersede`), taking only blocks that hold pages of a size still
//! lacking: such a block's release returns places of that size (its pages' slots, or the whole
//! cell of a page that fills one), while a block of other sizes returns room to the lacking size
//! only through a compaction. It decides nothing a schedule decides: it never preempts a request
//! or evicts a held block, and what it leaves (a true overload) still falls short and is relieved
//! by the schedule's `preempt` (`Scheduler::relieve`).

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use hlse::allocator::{Fit, Room};
use hlse_core::serving::Input;
use storage::Key;

use super::super::Scheduler;
use super::super::types::Error;

/// A page size as the allocator places it: the arena, the page's bytes and its alignment.
pub(in crate::scheduler) type Size = (u32, u64, u64);

/// Pages per page size: what a step places, what a block or a request holds, or the room an
/// allocator counts. A page takes a place of its own size only, so two sizes' counts never add.
/// Ordered by size, so that a room question asks the sizes in one order on every call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::scheduler) struct Places(BTreeMap<Size, u64>);

impl Places {
    /// Counts `pages` more pages of `size`.
    pub(in crate::scheduler) fn add(&mut self, size: Size, pages: u64) {
        if pages > 0 {
            let entry = self.0.entry(size).or_default();
            *entry = entry.saturating_add(pages);
        }
    }

    /// Counts the pages of `other`, `times` over.
    pub(in crate::scheduler) fn add_all(&mut self, other: &Places, times: u64) {
        for (&size, &pages) in &other.0 {
            self.add(size, pages.saturating_mul(times));
        }
    }

    /// These places' pages, `times` over.
    pub(in crate::scheduler) fn times(&self, times: u64) -> Places {
        let mut scaled = Places::default();
        scaled.add_all(self, times);
        scaled
    }

    /// The pages counted of `size`.
    pub(in crate::scheduler) fn get(&self, size: &Size) -> u64 {
        self.0.get(size).copied().unwrap_or(0)
    }

    /// The sizes with a count, and their pages, smallest size first.
    pub(in crate::scheduler) fn iter(&self) -> impl Iterator<Item = (&Size, &u64)> {
        self.0.iter()
    }

    pub(in crate::scheduler) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Total pages counted across all sizes.
    pub(in crate::scheduler) fn total_pages(&self) -> u64 {
        self.0.values().copied().fold(0u64, u64::saturating_add)
    }

    /// Whether these places hold at least `need`'s pages of every size `need` counts.
    pub(in crate::scheduler) fn covers(&self, need: &Places) -> bool {
        need.0.iter().all(|(size, &pages)| self.get(size) >= pages)
    }

    /// The pages of each size these places count beyond `room`'s: what a need lacks once the
    /// room is taken. Sizes the room covers are left out.
    pub(in crate::scheduler) fn beyond(&self, room: &Places) -> Places {
        let mut lack = Places::default();
        for (&size, &pages) in &self.0 {
            lack.add(size, pages.saturating_sub(room.get(&size)));
        }
        lack
    }

    /// The pages of each size `room` counts fewer of than these places: the sizes an allocator
    /// with that room cannot place these pages of, each with all of its pages here. A size the
    /// room covers is left out.
    pub(in crate::scheduler) fn short_of(&self, room: &Places) -> Places {
        let mut short = Places::default();
        for (&size, &pages) in &self.0 {
            if room.get(&size) < pages {
                short.add(size, pages);
            }
        }
        short
    }

    /// The bytes these places take per arena: each size's pages times its page's bytes.
    pub(in crate::scheduler) fn bytes(&self) -> HashMap<u32, u64> {
        let mut bytes: HashMap<u32, u64> = HashMap::new();
        for (&(arena, page, _), &pages) in &self.0 {
            let entry = bytes.entry(arena).or_default();
            *entry = entry.saturating_add(page.saturating_mul(pages));
        }
        bytes
    }

    /// Whether a block (or a request) holding `held` gives back a place of a size these freed
    /// places still count fewer of than `target`. One holding only sizes `target` no longer
    /// lacks returns no room the target needs, since an allocator places a page only in a place
    /// of its size: freeing it is no relief.
    pub(in crate::scheduler) fn relieved_by(&self, held: &Places, target: &Places) -> bool {
        held.0
            .iter()
            .any(|(size, &pages)| pages > 0 && self.get(size) < target.get(size))
    }
}

/// Maps unplaced immutable-arena publish demands onto the exact page sizes declared by
/// `ro_classes`, never converting bytes of one page size into eviction counts of another.
///
/// Matches `(ro, bytes, align)` verbatim when declared; if a demand's alignment normalization
/// differs (for example `align = 1` vs `0`), falls back to the declared `(ro, bytes)` entry in
/// `ro_classes` with the largest alignment.
fn publish_wanted(ro: u32, unplaced: &Places, ro_classes: &[ClassRoom]) -> Places {
    let mut wanted = Places::default();
    for (&(arena, bytes, align), &count) in unplaced.iter() {
        if arena != ro || count == 0 {
            continue;
        }
        let exact = (ro, bytes, align);
        let matched = if ro_classes.iter().any(|class| class.places.get(&exact) > 0) {
            Some(exact)
        } else {
            ro_classes
                .iter()
                .flat_map(|class| class.places.iter().map(|(&size, _)| size))
                .filter(|&(size_arena, size_bytes, _)| size_arena == ro && size_bytes == bytes)
                .max_by_key(|&(_, _, size_align)| size_align)
        };
        if let Some(size) = matched {
            wanted.add(size, count);
        }
    }
    wanted
}

/// The candidates, in their order, that relieve `target` beyond what `freed` already counts
/// ([`Places::relieved_by`]), each counted into `freed` as it is chosen, until `freed` covers
/// `target`.
pub(in crate::scheduler) fn choose<T>(
    target: &Places,
    freed: &mut Places,
    candidates: impl IntoIterator<Item = (T, Places)>,
) -> Vec<T> {
    let mut chosen = Vec::new();
    for (candidate, held) in candidates {
        if freed.covers(target) {
            break;
        }
        if freed.relieved_by(&held, target) {
            freed.add_all(&held, 1);
            chosen.push(candidate);
        }
    }
    chosen
}

/// Evictions the reserve made whose pages the pool has not yet freed, tracked strictly by pool
/// receipts (`Completion::Evicted` and `Completion::Freed`) with no magic-number batch timeout.
///
/// Each submitted eviction enters `awaiting_evict` under its block [`Key`]. When
/// `Completion::Evicted { keys }` returns from the pool:
/// - keys confirmed evicted move their remaining places into `awaiting_free` until
///   `Completion::Freed` arrives;
/// - keys kept by the pool (absent from `Completion::Evicted::keys`) are dropped immediately so
///   they never hold off later evictions.
#[derive(Default)]
pub(in crate::scheduler) struct Reserve {
    awaiting_evict: std::collections::HashMap<Key, (usize, Places)>,
    awaiting_free: BTreeMap<(usize, Size), u64>,
}

impl Reserve {
    /// The places of each size evicted on group `index` whose pages the pool has not freed yet.
    pub(in crate::scheduler) fn returning(&self, index: usize) -> Places {
        let mut returning = Places::default();
        for (group, places) in self.awaiting_evict.values() {
            if *group == index {
                returning.add_all(places, 1);
            }
        }
        for (&(group, size), &pages) in &self.awaiting_free {
            if group == index && pages > 0 {
                returning.add(size, pages);
            }
        }
        returning
    }

    /// Records a block `key` evicted on group `index` whose `Request::Evict` has been queued;
    /// cleared on [`Self::kept`] if the pool keeps the block, or promoted into `awaiting_free` on
    /// [`Self::confirm_evicted`] until its pages return via [`Self::arrived`].
    pub(in crate::scheduler) fn evicted(&mut self, index: usize, key: Key, places: &Places) {
        if places.is_empty() {
            return;
        }
        self.awaiting_evict.insert(key, (index, places.clone()));
    }

    /// The pool confirmed `key` was evicted (`Completion::Evicted`): moves its remaining unfreed
    /// places into `awaiting_free` until `Completion::Freed` returns them.
    pub(in crate::scheduler) fn confirm_evicted(&mut self, key: &Key) {
        let Some((index, places)) = self.awaiting_evict.remove(key) else {
            return;
        };
        for (&size, &pages) in places.iter() {
            if pages > 0 {
                *self.awaiting_free.entry((index, size)).or_insert(0) += pages;
            }
        }
    }

    /// The pool kept `key` (not in `Completion::Evicted::keys`), refused its `Request::Evict`, or
    /// the key was re-learned before eviction reached the pool: drops its returning places
    /// immediately so subsequent evictions are never held off.
    pub(in crate::scheduler) fn kept(&mut self, key: &Key) {
        self.awaiting_evict.remove(key);
    }

    /// The pool freed `pages`, each `(arena, bytes)`: subtracts one returning place of that size
    /// from `awaiting_free` first (or from `awaiting_evict` if `Completion::Freed` arrived on the
    /// hot lane ahead of `Completion::Evicted` on the cold lane).
    pub(in crate::scheduler) fn arrived(&mut self, pages: impl IntoIterator<Item = (u32, u64)>) {
        for (arena, bytes) in pages {
            if let Some(count) = self
                .awaiting_free
                .iter_mut()
                .find(|((_, (of, page, _)), count)| (*of, *page) == (arena, bytes) && **count > 0)
                .map(|(_, count)| count)
            {
                *count -= 1;
                continue;
            }
            let matching_key = self.awaiting_evict.iter().find_map(|(&key, (_, places))| {
                places
                    .iter()
                    .find(|&(&(of, page, _), &n)| (of, page) == (arena, bytes) && n > 0)
                    .map(|(&size, _)| (key, size))
            });
            if let Some((key, size)) = matching_key {
                let empty = if let Some((_, places)) = self.awaiting_evict.get_mut(&key) {
                    if let Some(count) = places.0.get_mut(&size) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            places.0.remove(&size);
                        }
                    }
                    places.is_empty()
                } else {
                    false
                };
                if empty {
                    self.awaiting_evict.remove(&key);
                }
            }
        }
        self.awaiting_free.retain(|_, count| *count > 0);
    }
}

/// One context class's exact scheduled-batch demand and pages on a group.
pub(super) struct ClassRoom {
    pub(super) class: u8,
    /// The pages of one block of the class, per page size.
    pub(super) places: Places,
    /// Exact block demand of currently scheduled batches for this class.
    pub(super) demand: u64,
}

/// Outcome of offering an unheld cached block for eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EvictOutcome {
    /// Device copy was evicted immediately (`Output::Reclaim { granted: true }`), either because
    /// the class has no host tier, the block is a superseded decode checkpoint or tail, or the
    /// host tier already held its copy (synchronous `Input::Demote`).
    Evicted,
    /// Host-tier store (`Input::Demote` -> `Output::Store`) is queued or already in flight; the
    /// device copy will evict as soon as the store lands (or fall back to `Input::Reclaim` on
    /// host-store failure).
    Demoting,
    /// Block could not be evicted (held or unknown).
    Ignored,
}

/// A cached block the reserve may evict: its pages per size, whether it is a superseded decode
/// checkpoint, whether it is an actively shared-prefix branch snapshot, and when it was last
/// released.
struct Candidate {
    block: usize,
    places: Places,
    superseded: bool,
    shared_prefix: bool,
    released: Instant,
}

impl Scheduler {
    /// Keeps each group's page reserve after a step is formed: per page size, the places the
    /// allocator holds now (`Allocator::room`), against the exact page demand of currently
    /// scheduled batches ([`Scheduler::scheduled_grow_blocks`],
    /// [`Scheduler::scheduled_publish_blocks`]) plus any active shrinking `Message::Bound` tail
    /// evacuation window. The places the sizes lack beyond the evictions on their way back are
    /// evicted in one batch: one machine pass and one `Evict`.
    ///
    /// The allocator is asked after every step that has scheduled demand or an active bound: an
    /// arena's free bytes say nothing of whether a page of a given size fits, since a vacant slot
    /// holds only pages of its run's size and a page of another size needs a whole cell. Its
    /// answer is one walk of the free cells per size, stopped once the demand is counted. An
    /// allocator that does not count room is read by the free bytes of its arena
    /// ([`Scheduler::counted_room`]).
    pub(in crate::scheduler) fn refill(&mut self) {
        for index in 0..self.groups.len() {
            self.refill_group(index);
        }
    }

    /// Whether `arena` may currently hold live pages past `bound_bytes` that must be relocated
    /// below the bound rather than dropped directly by `BufferPool::evict_past`.
    ///
    /// When zero requests are running (`running.is_empty()`), every block past `bound_bytes` is
    /// unheld cache that `Request::SetTarget` evicts directly without touching cached blocks
    /// below the bound. On dual-arena immutable arenas (`kv_ro`), published shared blocks are not
    /// indexed in `Allocator::owners`, so active requests still require bounded tail evacuation.
    /// On single-arena and mutable arenas, tail evacuation is needed only when a running request
    /// holds private pages past `bound_bytes` or maps shared blocks on `arena`.
    fn bound_has_relocatable_tail(
        &self,
        bound_arena: u32,
        bound_bytes: u64,
        running: &HashMap<storage::runtime::OwnerId, proto::request::RequestId>,
    ) -> bool {
        if running.is_empty() {
            return false;
        }
        if self
            .dual_pair(bound_arena)
            .is_some_and(|(_, ro)| ro == bound_arena)
        {
            return true;
        }
        if self
            .allocator
            .any_owner_past(bound_arena, bound_bytes, running.keys())
        {
            return true;
        }
        self.requests.homes.iter().any(|(&id, &group_idx)| {
            let Some(group) = self.groups.get(group_idx) else {
                return false;
            };
            let maps_arena = self.arenas.contexts.iter().any(|&class| {
                group
                    .regions(class)
                    .iter()
                    .any(|&region| self.arena(region) == bound_arena)
            });
            maps_arena
                && self
                    .requests
                    .get(&id)
                    .is_some_and(|entry| !entry.binding.shared.is_empty())
        })
    }

    /// Adds a bounded sliding window of active `Message::Bound` tail pages past each bound to
    /// `need` for every matching page size present in `classes`, keeping `Slabs::evacuate_tail`
    /// continuously fed without dumping thousands of blocks into a single-step burst.
    ///
    /// Queries only bound arenas that actually appear in `classes` and have relocatable running
    /// holdings past the bound ([`Self::bound_has_relocatable_tail`]), passing each page size's
    /// sliding window cap to [`Allocator::tail_pages_past_bound_capped`] so scanning stops after
    /// at most `window` unfixed pages per size (`O(window)` instead of scanning tens of thousands
    /// of tail pages on every decode step).
    fn add_bound_tail_need(&self, need: &mut Places, classes: &[ClassRoom]) {
        let active = self.active_bounds();
        if active.is_empty() {
            return;
        }
        let running = self.running_owners();
        if running.is_empty() {
            return;
        }
        for (bound_arena, bound_bytes) in active {
            if !self.bound_has_relocatable_tail(bound_arena, bound_bytes, &running) {
                continue;
            }
            let mut targets: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
            for class in classes {
                for &(arena, page_bytes, align) in class.places.iter().map(|(size, _)| size) {
                    if arena != bound_arena {
                        continue;
                    }
                    let window = self.bound_tail_evac_window(bound_arena, page_bytes);
                    if window == 0 {
                        continue;
                    }
                    targets
                        .entry(page_bytes)
                        .and_modify(|(best_align, _)| {
                            if align > *best_align {
                                *best_align = align;
                            }
                        })
                        .or_insert((align, window));
                }
            }
            if targets.is_empty() {
                continue;
            }
            let size_caps: BTreeMap<u64, u64> = targets
                .iter()
                .map(|(&page_bytes, &(_, window))| (page_bytes, window))
                .collect();
            let tail_counts =
                self.allocator
                    .tail_pages_past_bound_capped(bound_arena, bound_bytes, &size_caps);
            for (page_bytes, count) in tail_counts {
                if let Some(&(align, window)) = targets.get(&page_bytes) {
                    need.add((bound_arena, page_bytes, align), count.min(window));
                }
            }
        }
    }

    fn refill_group(&mut self, index: usize) {
        if self.groups.get(index).is_none() {
            return;
        }
        let classes = self.class_rooms(index);
        if classes.is_empty() {
            return;
        }

        // Exact pages of each size demanded by currently scheduled unplaced batches on this group:
        // every class that places pages of a size takes places of it, so their counts add up.
        let mut need = Places::default();
        for class in &classes {
            need.add_all(&class.places, class.demand);
        }
        // When an active `Message::Bound` (`reply.is_some()`) still has movable pages extending
        // strictly past `bound_bytes`, include a bounded sliding window of their per-size counts
        // in `need` so the page reserve keeps `Slabs::evacuate_tail` continuously fed below
        // `bound_bytes` without dumping thousands of blocks into a single-step eviction/offload
        // burst on multi-hundred-segment switch reclaims.
        self.add_bound_tail_need(&mut need, &classes);

        if !need.is_empty() {
            let Some((room, _)) = self.ask_room(&need) else {
                return;
            };

            // What each size lacks of the room now, beyond the places of the evictions still on
            // their way back, which are evicted once and never counted as room.
            let returning = self.blocks.reserve.returning(index);
            let wanted = need.beyond(&room).beyond(&returning);
            if !wanted.is_empty() {
                let mut evict_wanted = Places::default();
                for (&size @ (arena, _, _), &pages) in wanted.iter() {
                    let dual_rw_handled = if let Some((rw, ro)) = self.dual_pair(arena)
                        && arena == rw
                    {
                        let free_pool = match self.free_pool_bytes(rw, ro) {
                            Ok(bytes) => bytes,
                            Err(error) => {
                                self.fail(error);
                                return;
                            }
                        };
                        let holds_unheld = match self.dual_mutable_holds_unheld_cache(index, rw, ro)
                        {
                            Ok(v) => v,
                            Err(error) => {
                                self.fail(error);
                                return;
                            }
                        };
                        (free_pool > 0 || self.allocator.bytes(ro) > 0) && !holds_unheld
                    } else {
                        false
                    };
                    if !dual_rw_handled {
                        evict_wanted.add(size, pages);
                    }
                }
                for (arena, lack_bytes) in wanted.bytes() {
                    if let Some((rw, ro)) = self.dual_pair(arena)
                        && arena == rw
                    {
                        let free_pool = match self.free_pool_bytes(rw, ro) {
                            Ok(bytes) => bytes,
                            Err(error) => {
                                self.fail(error);
                                return;
                            }
                        };
                        if free_pool > 0
                            || (self.allocator.bytes(ro) > 0
                                && self.immutable_has_shiftable_room(index, ro))
                        {
                            // In dual-arena mode (`[rw, ro]`), committed cached blocks publish to `ro`,
                            // not `rw`: evicting the prefix cache on `rw`'s reserve check would destroy
                            // `ro`'s cache without freeing `rw`. Expand `rw` from the shared free pool
                            // or shift the frontier `ro -> rw` instead (only when `ro` has at least one
                            // whole free segment or an unheld cached block to give up).
                            self.request_arena_expansion(rw, lack_bytes, false, 0);
                        }
                    }
                }
                if !evict_wanted.is_empty() {
                    let _ = self.evict_in(index, &evict_wanted, &classes);
                }
            }

            // Proactive lookahead for dual-arena `rw`: fire a coarse batch `ExpandArena` when
            // scheduled batches demand `rw` bytes and `rw` free bytes fall below the lookahead
            // low-watermark so background VMM mapping overlaps GPU compute well before `free == 0`.
            let rw_demand_bytes = need.bytes();
            let rw_returning_bytes = returning.bytes();
            let mut seen_rw = Vec::new();
            for class in &classes {
                let Some(rw_reg) = self
                    .groups
                    .get(index)
                    .and_then(|g| g.regions(class.class).first().copied())
                else {
                    continue;
                };
                let rw = self.arena(rw_reg);
                if seen_rw.contains(&rw) {
                    continue;
                }
                let Some((pair_rw, ro)) = self.dual_pair(rw) else {
                    continue;
                };
                if rw != pair_rw {
                    continue;
                }
                seen_rw.push(rw);
                let step_demand = rw_demand_bytes.get(&rw).copied().unwrap_or(0);
                if step_demand == 0 {
                    continue;
                }
                let (rw_held, rw_size) = self.allocator.usage(rw);
                let rw_free = rw_size.saturating_sub(rw_held);
                let free_pool = match self.free_pool_bytes(rw, ro) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                };
                if free_pool > 0 {
                    let low = match self.dual_low_watermark_bytes(rw, step_demand) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            self.fail(error);
                            return;
                        }
                    };
                    if rw_free < low {
                        let lack = low.saturating_sub(rw_free);
                        self.request_arena_expansion(rw, lack, false, 0);
                    }
                } else if self.allocator.bytes(ro) > 0 {
                    // Once `free_pool == 0`, trigger proactive `RoToRw` only below the compact
                    // steady-state headroom band (`rw_headroom_units`) and only when `ro`
                    // holds at least one whole free segment or an unheld cached block (never
                    // sub-segment tail fragmentation) and returning `rw` frees do not already cover
                    // it.
                    let steady = match self.dual_steady_rw_headroom_bytes(rw, step_demand) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            self.fail(error);
                            return;
                        }
                    };
                    let rw_effective_free =
                        rw_free.saturating_add(rw_returning_bytes.get(&rw).copied().unwrap_or(0));
                    if rw_effective_free < steady && self.immutable_has_shiftable_room(index, ro) {
                        let lack = steady.saturating_sub(rw_effective_free);
                        self.request_arena_expansion(rw, lack, false, 0);
                    }
                }
            }
        }

        // Proactive publish headroom for paired immutable arenas (`[rw, ro]`): keep exact commit
        // capacity in `ro` for currently scheduled batches (and active shrinking `Message::Bound`
        // tail evacuation) via the three-step ladder (free pool -> same-side LRU eviction in `ro`
        // -> cross-frontier migration from spare `rw`).
        self.refill_immutable(index, &need);
    }

    /// Maintains publish headroom in any dual-arena immutable partner (`ro`) of group `index` for
    /// currently scheduled batches, and when `ro` has an active shrinking `Message::Bound`, evicts
    /// the exact LRU shortfall below the bound required for periodic `migrate(&[])`
    /// (`Slabs::evacuate_tail`) to compact live pages out of `ro`'s tail without stalling active
    /// decode in `rw`.
    fn refill_immutable(&mut self, index: usize, rw_need: &Places) {
        let ro_classes = self.immutable_class_rooms(index);
        if ro_classes.is_empty() {
            return;
        }
        let mut ro_need = Places::default();
        for class in &ro_classes {
            ro_need.add_all(&class.places, class.demand);
        }
        let active_bounds = self.active_bounds();
        self.add_bound_tail_need(&mut ro_need, &ro_classes);
        if ro_need.is_empty() {
            return;
        }
        let Some((ro_room, _)) = self.ask_room(&ro_need) else {
            return;
        };
        let returning = self.blocks.reserve.returning(index);
        let ro_wanted = ro_need.beyond(&ro_room).beyond(&returning);
        let ro_wanted_bytes = ro_wanted.bytes();

        // Step 1 (proactive lookahead while `free_pool > 0`): pre-map coarse batches into `ro`
        // once `ro_free < low_watermark` even before step publish headroom runs short. Never expand
        // a bounded shrinking `ro`.
        let mut seen_ro = Vec::new();
        for class in &ro_classes {
            for (&(ro, _, _), _) in class.places.iter() {
                if seen_ro.contains(&ro) {
                    continue;
                }
                let Some((rw, ro_arena)) = self.dual_pair(ro) else {
                    continue;
                };
                if ro != ro_arena {
                    continue;
                }
                seen_ro.push(ro);
                if active_bounds.iter().any(|&(a, _)| a == ro) {
                    continue;
                }
                let free_pool = match self.free_pool_bytes(rw, ro) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                };
                if free_pool > 0 {
                    let (ro_held, ro_size) = self.allocator.usage(ro);
                    let ro_free = ro_size.saturating_sub(ro_held);
                    let ro_step_demand = ro_need.bytes().get(&ro).copied().unwrap_or(0);
                    let low = match self.dual_low_watermark_bytes(rw, ro_step_demand) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            self.fail(error);
                            return;
                        }
                    };
                    let step_lack = ro_wanted_bytes.get(&ro).copied().unwrap_or(0);
                    let lack = step_lack.max(low.saturating_sub(ro_free));
                    if lack > 0 {
                        self.request_arena_expansion(ro, lack, false, 0);
                    }
                }
            }
        }

        if ro_wanted.is_empty() {
            return;
        }
        let rw_reserve_bytes = rw_need.bytes();
        for (ro, lack_bytes) in ro_wanted_bytes {
            let Some((rw, ro_arena)) = self.dual_pair(ro) else {
                continue;
            };
            if ro != ro_arena {
                continue;
            }
            let ro_bounded = active_bounds.iter().any(|&(a, _)| a == ro);
            let free_pool = match self.free_pool_bytes(rw, ro) {
                Ok(bytes) => bytes,
                Err(error) => {
                    self.fail(error);
                    return;
                }
            };
            if !ro_bounded && (free_pool > 0 || self.immutable_awaiting_growth(ro)) {
                continue;
            }
            // Step 2 (steady state `free_pool == 0`, or active shrinking bound on `ro`): recycle
            // cold unheld cached blocks in `ro` via pure in-place LRU eviction (zero VMM calls).
            let evicted = self.evict_in(index, &ro_wanted, &ro_classes);
            if ro_bounded {
                let returning_after = self.blocks.reserve.returning(index);
                let cross_wanted = self.bounded_cross_class_cell_need(
                    index,
                    ro,
                    &ro_wanted,
                    &ro_classes,
                    &returning_after,
                );
                if !cross_wanted.is_empty() {
                    let _ = self.evict_in(index, &cross_wanted, &ro_classes);
                }
            }
            // Step 3: only if `ro` is not actively shrinking and has neither unheld cached blocks
            // nor in-flight returning frees (100% pinned by active requests) AND `rw` sits above
            // its high-watermark hysteresis band (enforced by verified `DualExpandPolicy`), shift
            // the frontier `rw -> ro`.
            if evicted == 0 && !ro_bounded {
                let ro_reclaimable = self.immutable_has_reclaimable(index, ro, &returning);
                let rw_reserve = rw_reserve_bytes.get(&rw).copied().unwrap_or(0);
                self.request_arena_expansion(ro, lack_bytes, ro_reclaimable, rw_reserve);
            }
        }
    }

    /// Whether `rw` of dual-arena pair `(rw, ro)` on group `index` may hold unheld published
    /// blocks (or unpublished held blocks waiting on `ro` room) while `ro` cannot donate any more
    /// physical segments (`free_pool == 0` and either `ro` sits at `MIN_DONOR_SEGS` or is pinned).
    ///
    /// Every byte of an unheld named block resides in either `ro` (counted in `ro_held`) or `rw`:
    /// `unheld_bytes > ro_held` proves by the pigeonhole principle that unheld cached blocks
    /// occupy `rw`, and `ro_size - ro_held < min_block_bytes` means `ro` has no room for even a
    /// single block to relocate out of `rw`. In either case reclaiming unheld cache relieves `rw`
    /// directly (or unblocks `retry_unpublished` out of `rw`) instead of livelocking while `ro`
    /// cannot donate.
    pub(super) fn dual_mutable_holds_unheld_cache(
        &self,
        index: usize,
        rw: u32,
        ro: u32,
    ) -> Result<bool, super::super::Error> {
        if self.free_pool_bytes(rw, ro)? > 0 {
            return Ok(false);
        }
        let (ro_held, ro_size) = self.allocator.usage(ro);
        let ro_part = self.arenas.part_bytes_of(ro)?;
        if ro_size > ro_part && !self.arenas.expand.donor_pinned(ro) {
            return Ok(false);
        }
        let Some(group) = self.groups.get(index) else {
            return Ok(false);
        };
        let mut unheld_bytes: u64 = 0;
        let mut min_block_bytes: u64 = u64::MAX;
        for (ctx, &class) in self.arenas.contexts.iter().enumerate() {
            let Some(&reg) = group.regions(class).first() else {
                continue;
            };
            if self.arena(reg) != rw {
                continue;
            }
            let count = self.evictable_unheld_named_count(index, ctx) as u64;
            if count == 0 {
                continue;
            }
            let bytes = self.class_block_bytes(class);
            if bytes > 0 {
                min_block_bytes = min_block_bytes.min(bytes);
                unheld_bytes = unheld_bytes.saturating_add(count.saturating_mul(bytes));
            }
        }
        if unheld_bytes == 0 {
            return Ok(false);
        }
        Ok(unheld_bytes > ro_held || ro_size.saturating_sub(ro_held) < min_block_bytes)
    }

    /// Whether immutable arena `ro` on group `index` holds at least one whole free segment or an
    /// unheld cached block that proactive `RoToRw` compaction could actually reclaim (preventing
    /// doomed 0-segment `Bound` attempts on sub-segment tail fragmentation).
    fn immutable_has_shiftable_room(&self, index: usize, ro: u32) -> bool {
        let (ro_held, ro_size) = self.allocator.usage(ro);
        let ro_part = self.part(ro).max(1);
        let has_free_seg = ro_size.saturating_sub(ro_held) >= ro_part;
        let has_unheld =
            (0..self.arenas.contexts.len()).any(|ctx| self.has_evictable_unheld_named(index, ctx));
        has_free_seg || has_unheld
    }

    /// Per-size page window below a shrinking `Message::Bound` kept ready for periodic
    /// `migrate(&[])` (`Slabs::evacuate_tail`): unbounded (`u64::MAX`) when `copy_budget == 0`
    /// (matching [`allocators::Slabs`] and [`Scheduler::flush_stores`]), and otherwise sized
    /// directly to `max(copy_budget, part(arena))` bytes (at least 1 page).
    fn bound_tail_evac_window(&self, arena: u32, page_bytes: u64) -> u64 {
        if self.policy.budget.copy_budget == 0 {
            return u64::MAX;
        }
        let page = page_bytes.max(1);
        let cell = self.part(arena);
        let target_bytes = self.policy.budget.copy_budget.max(cell).max(page);
        (target_bytes / page).max(1)
    }

    /// Computes whole-cell cross-class eviction demand on bounded immutable arena `ro` when one or
    /// more lacking page sizes in `ro_wanted` have zero same-class unheld cached blocks (e.g. live
    /// GDN snapshot pages stranded past `bound` while Class 0 holds gigabytes of cold prefix
    /// cache). Evicts full `part(ro)` cells' worth of blocks from the coarsest unheld donor
    /// class(es) on `ro` (net of bytes already returning or demoting) so `Slabs` can compact and
    /// convert whole cells for the starved tail class.
    fn bounded_cross_class_cell_need(
        &self,
        index: usize,
        ro: u32,
        ro_wanted: &Places,
        ro_classes: &[ClassRoom],
        returning: &Places,
    ) -> Places {
        let cell_bytes = self.part(ro).max(1);
        let mut starved_bytes: u64 = 0;
        for (&size @ (arena, page_bytes, _), &pages) in ro_wanted.iter() {
            if arena != ro || pages == 0 {
                continue;
            }
            let has_same_class_unheld = ro_classes.iter().any(|class| {
                class.places.get(&size) > 0 && self.unheld_named_for_class(index, class.class) > 0
            });
            if !has_same_class_unheld {
                starved_bytes = starved_bytes.saturating_add(pages.saturating_mul(page_bytes));
            }
        }
        if starved_bytes == 0 {
            return Places::default();
        }

        let target_cells = starved_bytes.div_ceil(cell_bytes).max(1);
        let target_bytes = target_cells.saturating_mul(cell_bytes);
        let returning_ro = returning.bytes().get(&ro).copied().unwrap_or(0);
        let demoting_ro = self
            .in_flight_eviction_demote_places_for_group(index)
            .bytes()
            .get(&ro)
            .copied()
            .unwrap_or(0);
        let mut remaining_bytes = target_bytes
            .saturating_sub(returning_ro)
            .saturating_sub(demoting_ro);
        if remaining_bytes == 0 {
            return Places::default();
        }

        // Collect donor classes on `ro` that have unheld cached blocks, preferring coarser blocks
        // first so emptying one whole slab cell takes the fewest evictions/copies.
        let mut donors: Vec<(&ClassRoom, u64, u64)> = ro_classes
            .iter()
            .filter_map(|class| {
                let unheld = self.unheld_named_for_class(index, class.class) as u64;
                if unheld == 0 {
                    return None;
                }
                let block_ro_bytes = class.places.bytes().get(&ro).copied().unwrap_or(0);
                (block_ro_bytes > 0).then_some((class, unheld, block_ro_bytes))
            })
            .collect();
        donors.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| (b.1.saturating_mul(b.2)).cmp(&(a.1.saturating_mul(a.2))))
        });

        let mut cross_wanted = Places::default();
        for (donor, unheld, block_ro_bytes) in donors {
            let blocks = remaining_bytes.div_ceil(block_ro_bytes).min(unheld);
            if blocks == 0 {
                continue;
            }
            cross_wanted.add_all(&donor.places, blocks);
            remaining_bytes = remaining_bytes.saturating_sub(blocks.saturating_mul(block_ro_bytes));
            if remaining_bytes == 0 {
                break;
            }
        }
        cross_wanted
    }

    /// Whether immutable arena `ro` is still waiting on initial or cross-layout post-switch
    /// segment growth (`ro` currently maps zero bytes, or carries outstanding `Message::Growing`
    /// growth while unshared with any co-resident predecessor, `region_sessions(ro) <= 1`).
    ///
    /// When a same-layout successor shares an already-populated `kv_ro` (`bytes(ro) > 0` and
    /// `region_sessions(ro) >= 2`) while waiting for its predecessor to retire, cold unheld
    /// blocks in `kv_ro` must recycle in place (with `Contexts` shared holders protecting active
    /// shared prefixes) so `kv_rw` does not fill with unpublished commits and stall decode.
    fn immutable_awaiting_growth(&self, ro: u32) -> bool {
        self.allocator.bytes(ro) == 0
            || (self.arenas.growth.contains_key(&ro) && self.region_sessions(ro) <= 1)
    }

    /// Whether immutable arena `ro` on group `index` still has cold unheld cached blocks or
    /// already-dispatched evictions returning to `ro` (so `ro` must recycle in place instead of
    /// stealing physical segments from `rw`).
    fn immutable_has_reclaimable(&self, index: usize, ro: u32, returning: &Places) -> bool {
        let ro_returning = returning.bytes().get(&ro).copied().unwrap_or(0) > 0;
        let ro_unheld =
            (0..self.arenas.contexts.len()).any(|ctx| self.has_evictable_unheld_named(index, ctx));
        ro_returning || ro_unheld
    }

    /// Reactively relieves a failed publish `Allocate` in immutable arena `ro` (when `free_pool`
    /// is empty) by evicting only cold unheld cached blocks whose page sizes match `unplaced`
    /// (preserving per-size isolation in hybrid models so one unplaced large state page never
    /// evicts thousands of small-context prefix blocks), falling back to cross-frontier migration
    /// from `rw` only when `ro` holds zero unheld cached blocks and zero returning frees (verified
    /// `DualExpandPolicy` enforces `ro_reclaimable` and `rw_high` hysteresis).
    pub(super) fn relieve_immutable_publish(&mut self, ro: u32, unplaced: &Places) {
        let Some((rw, ro_arena)) = self.dual_pair(ro) else {
            return;
        };
        if ro != ro_arena {
            return;
        }
        let missing_bytes = unplaced.bytes().get(&ro).copied().unwrap_or(0);
        if missing_bytes == 0 {
            return;
        }
        let ro_bounded = self.active_bounds().iter().any(|&(a, _)| a == ro);
        if !ro_bounded {
            let free_pool = match self.free_pool_bytes(rw, ro) {
                Ok(bytes) => bytes,
                Err(error) => {
                    self.fail(error);
                    return;
                }
            };
            if free_pool > 0 {
                self.request_arena_expansion(ro, missing_bytes, false, 0);
                return;
            }
            if self.immutable_awaiting_growth(ro) {
                return;
            }
        }
        let mut total_evicted: u64 = 0;
        let mut any_ro_reclaimable = false;
        for index in 0..self.groups.len() {
            let ro_classes = self.immutable_class_rooms(index);
            if ro_classes.is_empty() {
                continue;
            }
            let wanted = publish_wanted(ro, unplaced, &ro_classes);
            let returning = self.blocks.reserve.returning(index);
            if self.immutable_has_reclaimable(index, ro, &returning) {
                any_ro_reclaimable = true;
            }
            let wanted = wanted.beyond(&returning);
            if !wanted.is_empty() {
                total_evicted =
                    total_evicted.saturating_add(self.evict_in(index, &wanted, &ro_classes));
            }
        }
        if total_evicted == 0 && !ro_bounded {
            let rw_reserve = if any_ro_reclaimable {
                0
            } else {
                self.dual_rw_reserve_bytes(rw)
            };
            self.request_arena_expansion(ro, missing_bytes, any_ro_reclaimable, rw_reserve);
        }
    }

    /// Exact scheduled-batch reserve bytes required in mutable arena `rw` across all groups that
    /// map it, so reactive publish relief (`relieve_immutable_publish`) respects the same
    /// `rw_keep` floor as proactive [`Self::refill_immutable`].
    fn dual_rw_reserve_bytes(&self, rw: u32) -> u64 {
        let mut need = Places::default();
        for index in 0..self.groups.len() {
            for class in self.class_rooms(index) {
                need.add_all(&class.places, class.demand);
            }
        }
        need.bytes().get(&rw).copied().unwrap_or(0)
    }

    /// Dual-arena context classes on group `index` targeting their immutable partner (`ro`), each
    /// carrying the exact block publish demand of currently scheduled batches.
    pub(super) fn immutable_class_rooms(&self, index: usize) -> Vec<ClassRoom> {
        let Some(group) = self.groups.get(index) else {
            return Vec::new();
        };
        let mut classes: Vec<u8> = self.arenas.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        classes
            .into_iter()
            .filter_map(|class| {
                let regs = group.regions(class);
                if regs.len() != 2 {
                    return None;
                }
                let ro = self.arena(regs[1]);
                let places = self.class_places_in(class, ro)?;
                let demand = self.scheduled_publish_blocks(index, class);
                (!places.is_empty()).then_some(ClassRoom {
                    class,
                    places,
                    demand,
                })
            })
            .collect()
    }

    /// The room of each size of `sizes` the allocator counts (`Allocator::room`), each asked up
    /// to its pages: the places it holds now (`Fit::now`) and once its own moves ended
    /// (`Fit::after_moves`). The sizes are asked in one call, whose answers hold together; the
    /// call also tells the allocator which sizes to compact for at its next `migrate`, the
    /// sizes short now of what its moves make. `None` when the allocator faulted, which fails
    /// the scheduler.
    pub(in crate::scheduler) fn ask_room(&mut self, sizes: &Places) -> Option<(Places, Places)> {
        if sizes.is_empty() {
            return Some((Places::default(), Places::default()));
        }
        let asked: Vec<Room> = sizes
            .iter()
            .map(|(&(arena, bytes, align), &pages)| Room {
                arena,
                bytes,
                align,
                enough: pages,
            })
            .collect();
        match self.allocator.room(&asked) {
            Ok((counted, answers)) => {
                for answer in answers {
                    self.pair.submit(answer);
                }
                Some(self.counted_room(&asked, counted.as_deref()))
            }
            Err(fault) => {
                self.fail(Error::Schedule(fault));
                None
            }
        }
    }

    /// The room of each size of `asked`, now and once the allocator's moves ended, strictly from
    /// the allocator's slot-level `Fit` answers (no byte-sum fallback).
    fn counted_room(&self, asked: &[Room], counted: Option<&[Fit]>) -> (Places, Places) {
        let (mut now, mut after_moves) = (Places::default(), Places::default());
        let Some(fits) = counted else {
            return (now, after_moves);
        };
        for (at, size) in asked.iter().enumerate() {
            let fit = fits.get(at).copied().unwrap_or_default();
            let key = (size.arena, size.bytes, size.align);
            now.add(key, fit.now);
            after_moves.add(key, fit.after_moves);
        }
        (now, after_moves)
    }

    /// O(1)-fast-path count of named unheld shared blocks belonging to layout class `class` on
    /// group `index`, excluding blocks held in-place by migrated continuations or protected as
    /// resident prefixes of active host-tier loads.
    pub(super) fn unheld_named_for_class(&self, index: usize, class: u8) -> usize {
        self.arenas
            .contexts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c == class)
            .map(|(ctx, _)| self.evictable_unheld_named_count(index, ctx))
            .sum()
    }

    /// The device arena places returned when one cached block of `class` on group `index` is
    /// evicted: its immutable partner (`ro`) in dual-arena mode, otherwise its primary arena.
    pub(super) fn eviction_places_for_class(&self, index: usize, class: u8) -> Option<Places> {
        let group = self.groups.get(index)?;
        let regions = group.regions(class);
        if regions.len() == 2 {
            self.class_places_in(class, self.arena(regions[1]))
        } else {
            self.class_places(index, class)
        }
    }

    /// Returns the block's key when evicting `block` should offload to an attached host tier via
    /// `Input::Demote` instead of destroying it directly via `Input::Reclaim`: requires an active
    /// host tier (`hosted ∪ switch_hosted`), a non-superseded checkpoint, and a full block (never
    /// a sub-block tail).
    pub(super) fn can_demote_on_evict(&self, block: usize) -> Option<Key> {
        let key = self.blocks.catalogue.key_of(block)?;
        let class = self.blocks.catalogue.class_of(block)?;
        let hosted = self.tier.stores_class(class);
        if !hosted
            || self.blocks.catalogue.is_superseded(block)
            || self.blocks.catalogue.is_tail(block)
        {
            return None;
        }
        Some(key)
    }

    /// Sums device places covered by in-flight eviction-triggered host demotions on group `index`,
    /// resolving each block's class to its [`Places`] via `resolve`.
    fn sum_in_flight_eviction_demote_places(
        &self,
        index: usize,
        resolve: impl Fn(u8) -> Option<Places>,
    ) -> Places {
        let mut total = Places::default();
        for key in &self.tier.eviction_demotes {
            let Some(store) = self.tier.storing.get(key) else {
                continue;
            };
            if usize::try_from(store.group()).ok() != Some(index) {
                continue;
            }
            let Some(class) = self.blocks.catalogue.class_of(store.block()) else {
                continue;
            };
            if let Some(places) = resolve(class) {
                total.add_all(&places, 1);
            }
        }
        total
    }

    /// Device places already covered by in-flight eviction-triggered host demotions on group
    /// `index`, resolved against `class_places`.
    fn in_flight_eviction_demote_places(
        &self,
        index: usize,
        class_places: &HashMap<u8, Places>,
    ) -> Places {
        self.sum_in_flight_eviction_demote_places(index, |class| class_places.get(&class).cloned())
    }

    /// Device places already covered by in-flight eviction-triggered host demotions on group
    /// `index`, using each class's eviction arena (`ro` when dual-arena, otherwise primary).
    pub(super) fn in_flight_eviction_demote_places_for_group(&self, index: usize) -> Places {
        self.sum_in_flight_eviction_demote_places(index, |class| {
            self.eviction_places_for_class(index, class)
        })
    }

    /// Offers unheld published block `block` for eviction: when its class has an attached host
    /// tier (`hosted ∪ switch_hosted`) and the block is neither a superseded decode checkpoint nor
    /// a sub-block tail, routes through `Input::Demote` so its host copy is preserved before
    /// device eviction (synchronously if the host already holds it, or asynchronously via
    /// `Output::Store` with automatic `Input::Reclaim` fallback if the host store fails).
    pub(super) fn evict_or_demote_block(&mut self, block: usize) -> EvictOutcome {
        let Some(key) = self.can_demote_on_evict(block) else {
            self.take(Input::Reclaim { block });
            let (granted, _) = self.perform();
            return if granted > 0 {
                EvictOutcome::Evicted
            } else {
                EvictOutcome::Ignored
            };
        };
        if self.tier.storing.contains_key(&key) {
            self.tier.eviction_demotes.insert(key);
            return EvictOutcome::Demoting;
        }
        self.tier.offered.insert(key);
        self.take(Input::Demote { block });
        let (granted, _) = self.perform();
        if granted > 0 {
            EvictOutcome::Evicted
        } else if self.tier.storing.contains_key(&key) {
            self.tier.eviction_demotes.insert(key);
            EvictOutcome::Demoting
        } else {
            EvictOutcome::Ignored
        }
    }

    /// Evicts, for group `index`, the cached blocks no request of the group holds that the
    /// cache's least-recently-used order gives way first — superseded decode checkpoints first,
    /// ordinary unheld blocks next, and actively shared-prefix branch snapshots last — among the
    /// blocks of the classes holding pages of a size `wanted` counts, until their pages cover
    /// `wanted` ([`choose`]). When a block's class has an active host tier (`hosted ∪
    /// switch_hosted`), non-superseded full blocks demote to host via `Input::Demote` instead of
    /// being destroyed via `Input::Reclaim`.
    pub(super) fn evict_in(&mut self, index: usize, wanted: &Places, classes: &[ClassRoom]) -> u64 {
        let class_map: HashMap<u8, Places> = classes
            .iter()
            .map(|class| (class.class, class.places.clone()))
            .collect();
        let in_flight_demoting = self.in_flight_eviction_demote_places(index, &class_map);
        let remaining_wanted = wanted.beyond(&in_flight_demoting);
        if remaining_wanted.is_empty() {
            return u64::from(!in_flight_demoting.is_empty());
        }

        if classes
            .iter()
            .any(|class| self.arenas.overwritten.contains(&class.class))
        {
            self.ensure_shared_prefix_snapshots_anchored();
        }
        let single_group = self.groups.len() <= 1;
        let contexts = self.serving.contexts();
        let eviction_demotes = &self.tier.eviction_demotes;
        let storing = &self.tier.storing;
        let loading = &self.tier.loading;
        let holders = |key: &Key| contexts.holder_count(index, &hlse_core::key::Key(key.0));
        let skip_protected = |key: &Key| {
            eviction_demotes.contains(key)
                || storing.get(key).is_some_and(|store| store.demotes())
                || loading
                    .iter()
                    .any(|l| !l.yielding && l.group == index && l.protected_keys.contains(key))
        };

        let mut candidates: Vec<Candidate> = Vec::new();
        for class in classes {
            // Skip scanning `Blocks::unheld` altogether when the verified `unheld_named` index
            // confirms zero unheld named blocks exist for this class on `index`, and clamp
            // `limit` on single-group schedulers so scanning stops at the last unheld block
            // instead of walking tens of thousands of held blocks.
            let unheld_for_class = self.unheld_named_for_class(index, class.class);
            if unheld_for_class == 0 {
                continue;
            }
            // The blocks of the class that cover its share of the most lacking size it holds.
            let limit = class
                .places
                .iter()
                .filter(|(_, pages)| **pages > 0)
                .map(|(size, pages)| remaining_wanted.get(size).div_ceil(*pages))
                .max()
                .unwrap_or(0);
            if limit == 0 {
                continue;
            }
            let mut limit = usize::try_from(limit).unwrap_or(usize::MAX);
            if single_group {
                limit = limit.min(unheld_for_class);
            }
            for (block, released) in self.blocks.catalogue.oldest_unheld_skipping(
                class.class,
                limit,
                holders,
                skip_protected,
            ) {
                let shared_prefix = self
                    .blocks
                    .catalogue
                    .is_shared_prefix_snapshot(block, holders);
                candidates.push(Candidate {
                    block,
                    places: class.places.clone(),
                    superseded: self.blocks.catalogue.is_superseded(block),
                    shared_prefix,
                    released,
                });
            }
        }
        candidates.sort_by_key(|candidate| {
            (
                !candidate.superseded,
                candidate.shared_prefix,
                candidate.released,
            )
        });

        let mut freed = Places::default();
        let offered = choose(
            &remaining_wanted,
            &mut freed,
            candidates.into_iter().map(|candidate| {
                (
                    (candidate.block, candidate.places.clone()),
                    candidate.places,
                )
            }),
        );
        if offered.is_empty() {
            return u64::from(!in_flight_demoting.is_empty());
        }

        // Which blocks the reserve takes, by the first bytes of their keys and how long ago each
        // was published, for the debug record below: it tells a prompt's cached chain from a
        // running request's decode blocks.
        let taken: Vec<(String, u128)> = if tracing::enabled!(tracing::Level::DEBUG) {
            let now = self.clock.now();
            offered
                .iter()
                .filter_map(|&(block, _)| {
                    let key = self.blocks.catalogue.key_of(block)?;
                    let age = self
                        .blocks
                        .catalogue
                        .published_at(block)
                        .map_or(0, |at| now.saturating_duration_since(at).as_millis());
                    let prefix: String = key.0[..6].iter().map(|b| format!("{b:02x}")).collect();
                    Some((prefix, age))
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut demoted: u64 = 0;
        let mut demote_offered: Vec<(usize, Key, Places)> = Vec::new();
        let mut reclaim_offered: Vec<(usize, Option<Key>, Places)> = Vec::new();
        for (block, places) in offered {
            if let Some(key) = self.can_demote_on_evict(block) {
                if self.tier.storing.contains_key(&key) {
                    self.tier.eviction_demotes.insert(key);
                    demoted += 1;
                } else {
                    self.tier.offered.insert(key);
                    self.take(Input::Demote { block });
                    demote_offered.push((block, key, places));
                }
            } else {
                let key = self.blocks.catalogue.key_of(block);
                self.take(Input::Reclaim { block });
                reclaim_offered.push((block, key, places));
            }
        }
        let (evicted, _) = self.perform();

        for (block, key, places) in reclaim_offered {
            if self.blocks.catalogue.key_of(block).is_none()
                && let Some(key) = key
            {
                self.blocks.reserve.evicted(index, key, &places);
            }
        }
        for (block, key, places) in demote_offered {
            if self.tier.storing.contains_key(&key) {
                self.tier.eviction_demotes.insert(key);
                demoted += 1;
            } else if self.blocks.catalogue.key_of(block).is_none() {
                self.blocks.reserve.evicted(index, key, &places);
            }
        }
        self.flush_stores();

        tracing::debug!(
            group = index,
            ?wanted,
            evicted,
            demoted,
            ?taken,
            "the page reserve evicted or demoted released blocks"
        );

        evicted.saturating_add(demoted)
    }

    /// The context classes group `index` places pages of, with their pages per size and the
    /// exact unplaced block demand of currently scheduled batches.
    pub(super) fn class_rooms(&self, index: usize) -> Vec<ClassRoom> {
        let mut classes: Vec<u8> = self.arenas.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        classes
            .into_iter()
            .filter_map(|class| {
                let places = self.class_places(index, class)?;
                let demand = self.scheduled_grow_blocks(index, class);
                (!places.is_empty()).then_some(ClassRoom {
                    class,
                    places,
                    demand,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flash-Next TP4's page sizes in its device arena: the recurrent state's page, which fills
    /// a 28 MiB cell alone, and the five smaller sizes, many to a cell.
    const STATE: Size = (0, 28_864_512, 262_144);
    const SMALL: [Size; 5] = [
        (0, 442_368, 4096),
        (0, 184_320, 4096),
        (0, 36_864, 4096),
        (0, 15_360, 1024),
        (0, 2_304, 2048),
    ];

    fn places(sizes: &[(Size, u64)]) -> Places {
        let mut places = Places::default();
        for &(size, pages) in sizes {
            places.add(size, pages);
        }
        places
    }

    /// The cache's oldest blocks no request holds: 124 + 23 + 105 + 23 + 81 of the smaller
    /// sizes (more bytes in all than a state page), then three recurrent-state blocks.
    fn cached_blocks() -> (Vec<(usize, Places)>, usize) {
        let mut candidates: Vec<(usize, Places)> = Vec::new();
        for (size, count) in SMALL.into_iter().zip([124, 23, 105, 23, 81]) {
            for _ in 0..count {
                candidates.push((candidates.len(), places(&[(size, 1)])));
            }
        }
        let first_state = candidates.len();
        for _ in 0..3 {
            candidates.push((candidates.len(), places(&[(STATE, 1)])));
        }
        (candidates, first_state)
    }

    /// The arena full of cached blocks with one free cell, as a step's request asks for two
    /// recurrent-state pages and two of each smaller size: the smaller sizes have vacant slots to
    /// spare and the state's size has one place. Whether the room is counted as the reserve
    /// counts it (what the need lacks beyond the room) or as a shortage's relief does (the
    /// step's pages of each size the room cannot place), the room made is state blocks alone:
    /// the smaller blocks the cache would give up first free no place of the state's size.
    /// Together with the room, the chosen blocks' places hold the step's pages of every size.
    #[test]
    fn a_lacking_page_size_is_relieved_by_blocks_of_its_size_alone() {
        let mut need = places(&[(STATE, 2)]);
        let mut room = places(&[(STATE, 1)]);
        for size in SMALL {
            need.add(size, 2);
            room.add(size, 50);
        }

        for (lack, states) in [(need.beyond(&room), 1), (need.short_of(&room), 2)] {
            assert_eq!(lack, places(&[(STATE, states)]));
            let (candidates, first_state) = cached_blocks();

            let mut freed = Places::default();
            let chosen = choose(&lack, &mut freed, candidates);

            let expected: Vec<usize> = (first_state..first_state + states as usize).collect();
            assert_eq!(chosen, expected);
            let mut placed = room.clone();
            placed.add_all(&freed, 1);
            assert!(placed.covers(&need), "{placed:?} holds {need:?}");
        }
    }

    /// Qwen3.6 TP4's page sizes in its device arena: the KV page, the short convolution page and
    /// the gated delta state page, the arena's largest, which sizes its cells.
    const KV: Size = (0, 655_360, 131_072);
    const CONV: Size = (0, 65_536, 65_536);
    const DELTA: Size = (0, 16_097_280, 262_144);

    /// The arena full of cached blocks with no free cell, the convolution and state runs full
    /// and the KV runs with vacant slots to spare, as a request's first step asks for two KV
    /// pages and its live and checkpoint pages of each recurrent size: the room lacks every
    /// convolution and state page, while the arena's free bytes lie in KV slots. The cache's
    /// oldest blocks are KV blocks (hundreds, more bytes in all than the step), then blocks of
    /// the recurrent sizes. Counted by the reserve or by a shortage's relief, the room made is
    /// recurrent blocks alone, as many as return the step's places of each recurrent size: a KV
    /// block returns a KV slot, which no page of another size takes.
    #[test]
    fn small_page_sizes_short_beside_unheld_blocks_of_another_size() {
        let need = places(&[(KV, 2), (CONV, 2), (DELTA, 2)]);
        let room = places(&[(KV, 120)]);

        let mut candidates: Vec<(usize, Places)> = Vec::new();
        for _ in 0..600 {
            candidates.push((candidates.len(), places(&[(KV, 1)])));
        }
        let first_recurrent = candidates.len();
        for _ in 0..4 {
            candidates.push((candidates.len(), places(&[(CONV, 1)])));
            candidates.push((candidates.len(), places(&[(DELTA, 1)])));
        }

        for lack in [need.beyond(&room), need.short_of(&room)] {
            assert_eq!(lack, places(&[(CONV, 2), (DELTA, 2)]));

            let mut freed = Places::default();
            let chosen = choose(&lack, &mut freed, candidates.clone());

            let expected: Vec<usize> = (first_recurrent..first_recurrent + 4).collect();
            assert_eq!(chosen, expected);
            let mut placed = room.clone();
            placed.add_all(&freed, 1);
            assert!(placed.covers(&need), "{placed:?} holds {need:?}");
        }
    }

    /// A block holding pages of several sizes is chosen when one of them lacks, and counts the
    /// places of every size it holds; once every size is covered, no further block is chosen.
    #[test]
    fn a_block_counts_every_size_it_holds_and_choosing_stops_once_covered() {
        let checkpoint = places(&[(STATE, 1), (SMALL[1], 1), (SMALL[3], 1), (SMALL[4], 1)]);
        let lack = places(&[(STATE, 2), (SMALL[1], 1)]);
        let candidates = (0..4).map(|block| (block, checkpoint.clone()));

        let mut freed = Places::default();
        let chosen = choose(&lack, &mut freed, candidates);

        assert_eq!(chosen, vec![0, 1]);
        assert_eq!(freed.get(&STATE), 2);
        assert_eq!(freed.get(&SMALL[4]), 2);
    }

    /// The reserve tracks evictions strictly by pool receipts (`Completion::Evicted` and
    /// `Completion::Freed`): confirmed evictions remain returning until their pages arrive (even
    /// across arbitrary batch counts), while blocks the pool kept are dropped immediately on
    /// `kept(key)` instead of waiting on a magic batch count.
    #[test]
    fn evicted_places_track_exact_pool_receipts_without_batch_expiry() {
        let key_a = Key([1; 32]);
        let key_b = Key([2; 32]);
        let key_kept = Key([3; 32]);
        let mut reserve = Reserve::default();
        reserve.evicted(0, key_a, &places(&[(STATE, 1)]));
        reserve.evicted(0, key_b, &places(&[(STATE, 1)]));

        let need = places(&[(STATE, 2)]);
        let returning = reserve.returning(0);
        assert!(
            need.beyond(&Places::default())
                .beyond(&returning)
                .is_empty()
        );

        // Confirm both evictions via `Completion::Evicted`: they stay pending until `Freed`.
        reserve.confirm_evicted(&key_a);
        reserve.confirm_evicted(&key_b);
        assert_eq!(reserve.returning(0), places(&[(STATE, 2)]));

        // Unrelated page sizes leave them untouched; matching `Freed` pages clear them exactly.
        reserve.arrived([(0, SMALL[0].1), (0, STATE.1), (0, STATE.1)]);
        let need = places(&[(STATE, 3)]);
        let room = places(&[(STATE, 2)]);
        let returning = reserve.returning(0);
        assert_eq!(need.beyond(&room).beyond(&returning), places(&[(STATE, 1)]));

        // A block the pool kept clears immediately on `kept(&key)` with zero delay.
        reserve.evicted(0, key_kept, &places(&[(STATE, 1)]));
        assert_eq!(reserve.returning(0), places(&[(STATE, 1)]));
        reserve.kept(&key_kept);
        assert!(reserve.returning(0).is_empty());
    }

    /// Reactive immutable-arena publish relief (`publish_wanted`) must map unplaced demands only
    /// onto their own page sizes across mixed hybrid classes (Flash-Next's 14.43 MB state vs
    /// 2.3 KB ring state, a 6,264x ratio), never dividing one large unplaced page's bytes into
    /// eviction counts for unrelated small context classes.
    #[test]
    fn publish_wanted_isolates_unplaced_page_sizes_across_mixed_hybrid_classes() {
        const RO: u32 = 1;
        const RW: u32 = 0;
        const GDN: Size = (RO, 14_432_256, 262_144);
        const KV_RO: Size = (RO, 442_368, 4096);
        const PLE: Size = (RO, 184_320, 4096);
        const MTP: Size = (RO, 36_864, 4096);
        const RING: Size = (RO, 15_360, 1024);
        const MTP_RING: Size = (RO, 2_304, 2048);

        let all_sizes = [KV_RO, GDN, PLE, RING, MTP, MTP_RING];
        let ro_classes: Vec<ClassRoom> = all_sizes
            .iter()
            .enumerate()
            .map(|(class, &size)| ClassRoom {
                class: class as u8,
                places: places(&[(size, 1)]),
                demand: 1,
            })
            .collect();

        // One unplaced 14.43 MB GDN page must ask for exactly one GDN page and zero small pages.
        let unplaced = places(&[(GDN, 1)]);
        let wanted = publish_wanted(RO, &unplaced, &ro_classes);
        assert_eq!(wanted, places(&[(GDN, 1)]));

        let mut candidates: Vec<(usize, Places)> = Vec::new();
        for &small in &[KV_RO, PLE, RING, MTP, MTP_RING] {
            for _ in 0..64 {
                candidates.push((candidates.len(), places(&[(small, 1)])));
            }
        }
        let first_gdn = candidates.len();
        for _ in 0..3 {
            candidates.push((candidates.len(), places(&[(GDN, 1)])));
        }

        let mut freed = Places::default();
        let chosen = choose(&wanted, &mut freed, candidates);
        assert_eq!(chosen, vec![first_gdn]);
        assert_eq!(freed, places(&[(GDN, 1)]));

        // Alignment normalization (`align = 1` on demand) still resolves cleanly to GDN alone,
        // and multi-size unplaced demands ignore other arenas while isolating each lacking size.
        let mixed = places(&[((RO, GDN.1, 1), 2), (KV_RO, 3), ((RW, GDN.1, GDN.2), 5)]);
        let wanted_mixed = publish_wanted(RO, &mixed, &ro_classes);
        assert_eq!(wanted_mixed, places(&[(GDN, 2), (KV_RO, 3)]));
    }
}

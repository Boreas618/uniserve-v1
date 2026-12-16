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

use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::time::Instant;

use hlse::allocator::{Fit, Room};
use hlse_core::serving::Input;
use storage::Key;

use super::super::Scheduler;
use super::super::catalogue::FastBuildHasher;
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

    /// Raises each size's count in `self` to at least the count in `other`.
    pub(in crate::scheduler) fn max_with(&mut self, other: &Places) {
        for (&size, &pages) in &other.0 {
            if pages > 0 {
                let entry = self.0.entry(size).or_default();
                *entry = (*entry).max(pages);
            }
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

    /// Converts into core's verified [`hlse_core::serving::PagePlaces`].
    pub(in crate::scheduler) fn to_page_places(&self) -> hlse_core::serving::PagePlaces {
        hlse_core::serving::PagePlaces {
            entries: self.0.iter().map(|(&size, &pages)| (size, pages)).collect(),
        }
    }

    /// Reconstructs from core's verified [`hlse_core::serving::PagePlaces`].
    pub(in crate::scheduler) fn from_page_places(places: &hlse_core::serving::PagePlaces) -> Self {
        let mut out = Self::default();
        for &(size, pages) in &places.entries {
            out.add(size, pages);
        }
        out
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

    /// Filters these places down to entries targeting `arena`.
    pub(in crate::scheduler) fn for_arena(&self, arena: u32) -> Places {
        let mut filtered = Places::default();
        for (&size, &pages) in &self.0 {
            if size.0 == arena {
                filtered.add(size, pages);
            }
        }
        filtered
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
/// Both `unplaced` and `ro_classes` normalize alignments with `align.max(1)`, so matching is
/// strictly verbatim on `(ro, bytes, align.max(1))`.
fn publish_wanted(ro: u32, unplaced: &Places, ro_classes: &[ClassRoom]) -> Places {
    let mut wanted = Places::default();
    for (&(arena, bytes, align), &count) in unplaced.iter() {
        if arena != ro || count == 0 {
            continue;
        }
        let exact = (ro, bytes, align.max(1));
        if ro_classes.iter().any(|class| class.places.get(&exact) > 0) {
            wanted.add(exact, count);
        }
    }
    wanted
}

/// The candidates, in their order, that relieve `target` beyond what `freed` already counts
/// ([`Places::relieved_by`]), each counted into `freed` as it is chosen, until `freed` covers
/// `target`.
pub(in crate::scheduler) fn choose<T, P: Borrow<Places>>(
    target: &Places,
    freed: &mut Places,
    candidates: impl IntoIterator<Item = (T, P)>,
) -> Vec<T> {
    let mut chosen = Vec::new();
    for (candidate, held) in candidates {
        if freed.covers(target) {
            break;
        }
        let held = held.borrow();
        if freed.relieved_by(held, target) {
            freed.add_all(held, 1);
            chosen.push(candidate);
        }
    }
    chosen
}

/// Dense swap-remove set providing strict O(1) insert, remove, and arbitrary-element peek with
/// zero tombstone retention.
struct IndexedSet<T> {
    items: Vec<T>,
    pos: HashMap<T, usize, FastBuildHasher>,
}

impl<T> Default for IndexedSet<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            pos: HashMap::with_hasher(FastBuildHasher),
        }
    }
}

impl<T: Copy + Eq + Hash> IndexedSet<T> {
    fn insert(&mut self, item: T) {
        if self.pos.contains_key(&item) {
            return;
        }
        let idx = self.items.len();
        self.items.push(item);
        self.pos.insert(item, idx);
    }

    fn remove(&mut self, item: &T) {
        let Some(idx) = self.pos.remove(item) else {
            return;
        };
        let last_idx = self.items.len() - 1;
        self.items.swap_remove(idx);
        if idx < last_idx {
            let moved = self.items[idx];
            self.pos.insert(moved, idx);
        }
    }

    fn last(&self) -> Option<T> {
        self.items.last().copied()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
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
///
/// Incremental `(group, Size)` totals (`evict_totals`) keep [`Self::returning`] O(|sizes|), and
/// `(arena, bytes)` reverse indices (`free_by_page`, `evict_by_page`) keep [`Self::arrived`]
/// O(1) per freed page even under tens of thousands of concurrent evictions and freed pages.
#[derive(Default)]
pub(in crate::scheduler) struct Reserve {
    awaiting_evict: HashMap<Key, (usize, Places), FastBuildHasher>,
    evict_totals: BTreeMap<(usize, Size), u64>,
    evict_by_page: HashMap<(u32, u64), IndexedSet<(Key, Size)>, FastBuildHasher>,
    awaiting_free: BTreeMap<(usize, Size), u64>,
    free_by_page: HashMap<(u32, u64), IndexedSet<(usize, Size)>, FastBuildHasher>,
}

impl Reserve {
    fn dec_total(map: &mut BTreeMap<(usize, Size), u64>, key: (usize, Size), delta: u64) -> bool {
        let Some(count) = map.get_mut(&key) else {
            return false;
        };
        *count = count.saturating_sub(delta);
        if *count == 0 {
            map.remove(&key);
            true
        } else {
            false
        }
    }

    fn remove_from_index<T: Copy + Eq + Hash>(
        index: &mut HashMap<(u32, u64), IndexedSet<T>, FastBuildHasher>,
        page: (u32, u64),
        item: &T,
    ) {
        let empty = if let Some(bucket) = index.get_mut(&page) {
            bucket.remove(item);
            bucket.is_empty()
        } else {
            false
        };
        if empty {
            index.remove(&page);
        }
    }

    /// The places of each size evicted on group `index` whose pages the pool has not freed yet.
    pub(in crate::scheduler) fn returning(&self, index: usize) -> Places {
        let mut returning = Places::default();
        let range = (index, (0u32, 0u64, 0u64))..=(index, (u32::MAX, u64::MAX, u64::MAX));
        for (&(_, size), &pages) in self.evict_totals.range(range.clone()) {
            if pages > 0 {
                returning.add(size, pages);
            }
        }
        for (&(_, size), &pages) in self.awaiting_free.range(range) {
            if pages > 0 {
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
        if self.awaiting_evict.contains_key(&key) {
            self.kept(&key);
        }
        for (&size @ (arena, bytes, _), &pages) in places.iter() {
            if pages > 0 {
                let total = self.evict_totals.entry((index, size)).or_insert(0);
                *total = total.saturating_add(pages);
                self.evict_by_page
                    .entry((arena, bytes))
                    .or_default()
                    .insert((key, size));
            }
        }
        self.awaiting_evict.insert(key, (index, places.clone()));
    }

    /// The pool confirmed `key` was evicted (`Completion::Evicted`): moves its remaining unfreed
    /// places into `awaiting_free` until `Completion::Freed` returns them.
    pub(in crate::scheduler) fn confirm_evicted(&mut self, key: &Key) {
        let Some((index, places)) = self.awaiting_evict.remove(key) else {
            return;
        };
        for (&size @ (arena, bytes, _), &pages) in places.iter() {
            if pages > 0 {
                Self::dec_total(&mut self.evict_totals, (index, size), pages);
                Self::remove_from_index(&mut self.evict_by_page, (arena, bytes), &(*key, size));
                let entry = self.awaiting_free.entry((index, size)).or_insert(0);
                *entry = entry.saturating_add(pages);
                self.free_by_page
                    .entry((arena, bytes))
                    .or_default()
                    .insert((index, size));
            }
        }
    }

    /// The pool kept `key` (not in `Completion::Evicted::keys`), refused its `Request::Evict`, or
    /// the key was re-learned before eviction reached the pool: drops its returning places
    /// immediately so subsequent evictions are never held off.
    pub(in crate::scheduler) fn kept(&mut self, key: &Key) {
        let Some((index, places)) = self.awaiting_evict.remove(key) else {
            return;
        };
        for (&size @ (arena, bytes, _), &pages) in places.iter() {
            if pages > 0 {
                Self::dec_total(&mut self.evict_totals, (index, size), pages);
                Self::remove_from_index(&mut self.evict_by_page, (arena, bytes), &(*key, size));
            }
        }
    }

    fn decrement_free(&mut self, arena: u32, bytes: u64) -> bool {
        let Some(free_key) = self
            .free_by_page
            .get(&(arena, bytes))
            .and_then(IndexedSet::last)
        else {
            return false;
        };
        if Self::dec_total(&mut self.awaiting_free, free_key, 1) {
            Self::remove_from_index(&mut self.free_by_page, (arena, bytes), &free_key);
        }
        true
    }

    fn decrement_evict(&mut self, arena: u32, bytes: u64) -> bool {
        let Some((key, size)) = self
            .evict_by_page
            .get(&(arena, bytes))
            .and_then(IndexedSet::last)
        else {
            return false;
        };
        let mut remove_key = false;
        let mut size_emptied = false;
        let mut group_idx = None;
        if let Some((group, places)) = self.awaiting_evict.get_mut(&key) {
            group_idx = Some(*group);
            if let Some(count) = places.0.get_mut(&size) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    places.0.remove(&size);
                    size_emptied = true;
                }
            }
            remove_key = places.is_empty();
        }
        if let Some(group) = group_idx {
            Self::dec_total(&mut self.evict_totals, (group, size), 1);
        }
        if size_emptied {
            Self::remove_from_index(&mut self.evict_by_page, (arena, bytes), &(key, size));
        }
        if remove_key {
            self.awaiting_evict.remove(&key);
        }
        true
    }
    /// The pool freed `pages`, each `(arena, bytes)`: subtracts one returning place of that size
    /// from `awaiting_free` first (or from `awaiting_evict` if `Completion::Freed` arrived on the
    /// hot lane ahead of `Completion::Evicted` on the cold lane).
    ///
    /// In dual-arena mode (`[rw, ro]`), an evicted cached block may still reside physically in
    /// `rw` (unpublished) when `refill_immutable` recorded it under `ro`, or already in `ro` when
    /// recorded under `rw`. When no exact `(arena, bytes)` entry is pending, `partner(arena)`
    /// resolves the paired half so freed pages from the opposite half never leave `awaiting_free`
    /// permanently leaked (which would stall `BoundMode::Compact` forever).
    pub(in crate::scheduler) fn arrived(
        &mut self,
        pages: impl IntoIterator<Item = (u32, u64)>,
        partner: impl Fn(u32) -> Option<u32>,
    ) {
        if self.awaiting_free.is_empty() && self.awaiting_evict.is_empty() {
            return;
        }
        for (arena, bytes) in pages {
            if self.decrement_free(arena, bytes)
                || partner(arena).is_some_and(|p| self.decrement_free(p, bytes))
                || self.decrement_evict(arena, bytes)
                || partner(arena).is_some_and(|p| self.decrement_evict(p, bytes))
            {
                continue;
            }
        }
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

/// A cached block the reserve may evict: its class index in `classes`, whether it is a superseded
/// decode checkpoint, whether it is an actively shared-prefix branch snapshot, and when it was
/// last released.
struct Candidate {
    block: usize,
    class_idx: usize,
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
                let mut expanded_rw = Vec::new();
                for (arena, _) in wanted.bytes() {
                    if let Some((rw, ro)) = self.dual_pair(arena)
                        && arena == rw
                    {
                        if expanded_rw.contains(&rw) {
                            continue;
                        }
                        expanded_rw.push(rw);
                        let ro_shiftable = self.allocator.bytes(ro) > 0
                            && self.immutable_has_shiftable_room(index, ro);
                        let can_grow = match self.can_grow_dual_mutable(rw, ro, ro_shiftable) {
                            Ok(v) => v,
                            Err(error) => {
                                self.fail(error);
                                return;
                            }
                        };
                        if can_grow {
                            // In dual-arena mode (`[rw, ro]`), committed cached blocks publish to `ro`,
                            // not `rw`: evicting the prefix cache on `rw`'s reserve check would destroy
                            // `ro`'s cache without freeing `rw`. Expand `rw` from the shared free pool,
                            // epoch-private quota under shared `ro`, or by shifting the frontier
                            // `ro -> rw` when unshared `ro` has room to give up.
                            //
                            // Size an already-triggered expansion to the exact whole-cell slab
                            // requirement of `wanted`, live unplaced demand, and the retained
                            // writable working set (`writable_next_block_places`, strictly within
                            // `RwToRo`'s `rw_keep < rw_high` floor), coalescing concurrent and
                            // next-wave deficits into one multi-segment flight.
                            let wanted_bytes = self.places_deficit_bytes(rw, &wanted);
                            let returning_rw = self.dual_rw_returning(rw);
                            let active_rw = self.dual_rw_active_demand(rw);
                            let working_deficit = self
                                .dual_rw_slot_deficit_bytes(rw, &active_rw, &returning_rw)
                                .unwrap_or(0);
                            let min_lack = wanted_bytes.max(working_deficit);
                            if min_lack > 0 {
                                let lack_bytes =
                                    self.dual_rw_expand_bytes(rw, min_lack, &returning_rw);
                                self.expand_arena(rw, lack_bytes);
                            }
                        }
                    }
                }
                if !evict_wanted.is_empty() {
                    let _ = self.evict_in(index, &evict_wanted, &classes);
                }
            }
        }

        // Proactive lookahead for dual-arena `rw`: inspect per-size-class slab capacity against
        // live unplaced writable demand (scheduled batches, pending/in-flight handoff imports,
        // shortage-waiting requests, and waiting continuations) as well as physical uncarved-cell
        // headroom, so hybrid models expand `rw` before a large page class hits 0 slots while
        // smaller classes still hold free bytes, while keeping `RoToRw`'s upper bound strictly
        // below `RwToRo`'s working-set retention threshold (`D_expand ⊂ D_retain`). Suppressed
        // while `Pause` holds the scheduler at a quiescent boundary so speculative lookahead does
        // not race with pause-gated switch/drain boundaries.
        if !self.control.is_paused() {
            let rw_demand_bytes = need.bytes();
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
                let active_rw = self.dual_rw_active_demand(rw);
                if step_demand == 0 && active_rw.is_empty() {
                    continue;
                }
                let returning_rw = self.dual_rw_returning(rw);
                let slot_deficit_opt =
                    self.dual_rw_slot_deficit_bytes(rw, &active_rw, &returning_rw);
                let slot_deficit = slot_deficit_opt.unwrap_or(0);
                let (rw_held, rw_size) = self.allocator.occupied_usage(rw);
                let rw_free = rw_size.saturating_sub(rw_held);
                let free_pool = match self.free_pool_bytes(rw, ro) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                };
                if free_pool > 0 {
                    if step_demand == 0 && slot_deficit == 0 {
                        continue;
                    }
                    let demand_bytes = step_demand.max(self.places_deficit_bytes(rw, &active_rw));
                    let low = match self.dual_low_watermark_bytes(rw, demand_bytes) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            self.fail(error);
                            return;
                        }
                    };
                    let lack = slot_deficit.max(low.saturating_sub(rw_free));
                    if lack > 0 {
                        self.expand_arena(rw, lack);
                    }
                } else {
                    // Once `free_pool == 0`, every segment added to `rw` is taken from `ro` (or
                    // epoch-private quota under shared `ro`). Under the built-in slab allocator
                    // (`Some(slot_deficit)`), trigger growth strictly on exact per-size-class
                    // slab deficit (`slot_deficit > 0`) for live unplaced demand (`active_rw`),
                    // so free slots already carved inside `occupied_usage(rw)` are never
                    // double-counted as an uncarved-byte shortage that steals segments from `ro`
                    // and inflates `rw` into `RwToRo`'s `rw_high` band. Fall back to the
                    // byte-level `rw_headroom_units` watermark only when `rw` uses a custom
                    // allocator without read-only slot queries (`slot_deficit_opt.is_none()`).
                    let ro_shiftable = self.allocator.bytes(ro) > 0
                        && self.immutable_has_shiftable_room(index, ro);
                    let can_grow = match self.can_grow_dual_mutable(rw, ro, ro_shiftable) {
                        Ok(v) => v,
                        Err(error) => {
                            self.fail(error);
                            return;
                        }
                    };
                    if can_grow {
                        let lack = match slot_deficit_opt {
                            Some(deficit) if deficit > 0 => {
                                self.dual_rw_expand_bytes(rw, deficit, &returning_rw)
                            }
                            Some(_) => 0,
                            None if step_demand > 0 => {
                                let steady =
                                    match self.dual_steady_rw_headroom_bytes(rw, step_demand) {
                                        Ok(bytes) => bytes,
                                        Err(error) => {
                                            self.fail(error);
                                            return;
                                        }
                                    };
                                let rw_returning_bytes =
                                    returning_rw.bytes().get(&rw).copied().unwrap_or(0);
                                let rw_effective_free = rw_free.saturating_add(rw_returning_bytes);
                                steady.saturating_sub(rw_effective_free)
                            }
                            None => 0,
                        };
                        if lack > 0 {
                            self.expand_arena(rw, lack);
                        }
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
        // Include any cross-arena dual-arena publish pages (`kv_rw -> kv_ro`) still parked in
        // `BufferPool::paging.unpublished` so residual backlog from concurrent upcalls, skipped
        // `has_pending_migrate` frees, or deferred `SharedSession` windows drains continuously.
        let mut parked_ros = Vec::new();
        for class in &ro_classes {
            for &(ro, _, _) in class.places.iter().map(|(size, _)| size) {
                if !parked_ros.contains(&ro) {
                    parked_ros.push(ro);
                    let parked = self.arenas.parked_publishes.places_for_ro(ro);
                    if !parked.is_empty() {
                        ro_need.add_all(&parked, 1);
                    }
                }
            }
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
                    let (ro_held, ro_size) = self.allocator.occupied_usage(ro);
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
                        self.expand_arena(ro, lack);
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
            // Step 2 (steady state `free_pool == 0`): unified memory, so `ro` takes the writable
            // half's surplus before it evicts a cached block. The shift runs on the update thread;
            // while it is in flight (or temporarily deferred by `SharedSession`/`Draining` while
            // `rw` retains surplus above `rw_high`), the publishes that lack room stay parked in
            // `rw` instead of evicting shared prefix blocks from `ro`.
            let rw_reserve = rw_reserve_bytes
                .get(&rw)
                .copied()
                .unwrap_or(0)
                .max(self.dual_rw_reserve_bytes(rw));
            if !ro_bounded {
                match self.grow_immutable(ro, lack_bytes, rw_reserve) {
                    super::super::arenas::ImmutableGrowth::Expanding
                    | super::super::arenas::ImmutableGrowth::Deferred => continue,
                    super::super::arenas::ImmutableGrowth::Evict => {}
                }
            }
            // Step 3 (the policy refused the shift, or an active shrinking bound on `ro`): recycle
            // cold unheld cached blocks in `ro` by in-place LRU eviction (zero VMM calls).
            self.evict_in(index, &ro_wanted, &ro_classes);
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
    pub(in crate::scheduler) fn dual_mutable_holds_unheld_cache(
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
        let mut ro_lacks_block_room = false;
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
            // Under the native slab allocator, `ro_size - ro_held` includes unusable remainder
            // bytes past the last whole slab cell and vacant slots of smaller page sizes. Check
            // exact slot-level placeability for one block of this class in `ro`.
            if !ro_lacks_block_room
                && let Some(one_block) = self.class_places_in(class, ro)
                && let Some(room_now) = self.room_readonly_places(&one_block)
                && !room_now.covers(&one_block)
            {
                ro_lacks_block_room = true;
            }
        }
        if unheld_bytes == 0 {
            return Ok(false);
        }
        Ok(self.arenas.parked_publishes.has_from_rw(rw, ro)
            || unheld_bytes > ro_held
            || ro_lacks_block_room
            || ro_size.saturating_sub(ro_held) < min_block_bytes)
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
    /// large recurrent-state snapshot pages stranded past `bound` while a smaller block class
    /// holds cold prefix cache). Evicts full `part(ro)` cells' worth of blocks from the coarsest
    /// unheld donor class(es) on `ro` (net of bytes already returning or demoting) so `Slabs` can
    /// compact and convert whole cells for the starved tail class.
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

    /// Flushes any cross-arena dual-arena publish pages (`kv_rw -> kv_ro`) still parked in
    /// `self.arenas.parked_publishes` targeting `ro` through [`Self::relieve_immutable_publish`].
    pub(in crate::scheduler) fn drain_parked_publishes(&mut self, ro: u32) {
        let parked = self.arenas.parked_publishes.places_for_ro(ro);
        if !parked.is_empty() {
            self.relieve_immutable_publish(ro, &parked);
            self.flush_evicts();
        }
    }

    /// Reactively relieves a failed publish `Allocate` in immutable arena `ro`, taking space in
    /// the order of unified memory: the pair's unmapped free pool, then the writable half's
    /// surplus beyond its held units, its step reserve and a one-quantum hysteresis band (a
    /// cross-frontier shift the verified `DualExpandPolicy` admits), and only when the policy
    /// refuses both, cold unheld cached blocks of `ro` whose page sizes match the cumulative
    /// parked publish backlog (`parked_publishes ∪ unplaced`) beyond in-flight returning evictions
    /// (preserving per-size isolation in hybrid models so one unplaced large state page never
    /// evicts thousands of small-context prefix blocks).
    pub(super) fn relieve_immutable_publish(&mut self, ro: u32, unplaced: &Places) {
        let Some((rw, ro_arena)) = self.dual_pair(ro) else {
            return;
        };
        if ro != ro_arena {
            return;
        }
        let mut cumulative = self.arenas.parked_publishes.places_for_ro(ro);
        cumulative.max_with(unplaced);
        let missing_bytes = cumulative.bytes().get(&ro).copied().unwrap_or(0);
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
                self.expand_arena(ro, missing_bytes);
                return;
            }
            if self.immutable_awaiting_growth(ro) {
                return;
            }
            // Unified memory: the writable half's surplus before any cached block; while `RwToRo`
            // is temporarily suppressed (`SharedSession`/`Draining`) and `rw` retains surplus,
            // keep publishes parked in `rw` rather than evicting shared `ro` prefix blocks.
            match self.grow_immutable(ro, missing_bytes, self.dual_rw_reserve_bytes(rw)) {
                super::super::arenas::ImmutableGrowth::Expanding
                | super::super::arenas::ImmutableGrowth::Deferred => return,
                super::super::arenas::ImmutableGrowth::Evict => {}
            }
        }
        for index in 0..self.groups.len() {
            let ro_classes = self.immutable_class_rooms(index);
            if ro_classes.is_empty() {
                continue;
            }
            let wanted = publish_wanted(ro, &cumulative, &ro_classes);
            let returning = self.blocks.reserve.returning(index);
            let wanted = wanted.beyond(&returning);
            if !wanted.is_empty() {
                self.evict_in(index, &wanted, &ro_classes);
            }
        }
    }

    /// Per-size-class retained writable places for `rw` (`scheduled.max(next_block).max(1)` across
    /// every writable size class), shared by [`Self::dual_rw_reserve_bytes`] and
    /// [`Self::provision_dual_writable`].
    pub(in crate::scheduler) fn dual_rw_reserve_places(&self, rw: u32) -> Places {
        let mut scheduled = Places::default();
        let mut sizes: Vec<(u32, u64, u64)> = Vec::new();
        for index in 0..self.groups.len() {
            for class in self.class_rooms(index) {
                for &(arena, page_bytes, align) in class.places.iter().map(|(k, _)| k) {
                    if arena == rw && page_bytes > 0 && !sizes.contains(&(arena, page_bytes, align))
                    {
                        sizes.push((arena, page_bytes, align));
                    }
                }
                scheduled.add_all(&class.places, class.demand);
            }
        }
        let next_block = self.writable_next_block_places(rw);
        for &(arena, page_bytes, align) in next_block.iter().map(|(k, _)| k) {
            if arena == rw && page_bytes > 0 && !sizes.contains(&(arena, page_bytes, align)) {
                sizes.push((arena, page_bytes, align));
            }
        }
        let mut reserve = Places::default();
        for size in sizes {
            let pages = scheduled.get(&size).max(next_block.get(&size)).max(1);
            reserve.add(size, pages);
        }
        reserve
    }

    /// Reserve bytes required in mutable arena `rw` across all groups that map it, rounded up per
    /// distinct writable page size class to whole `part(rw)` slab cells.
    ///
    /// Because the built-in slab allocator dedicates each `part(rw)` cell to a single page size
    /// class, `K` distinct writable page sizes (e.g. hybrid attention KV + small metadata + large
    /// recurrent-state checkpoints) physically occupy at least `K` whole cells even when their raw
    /// byte sum is below one cell. Rounding each size class's peak of scheduled batch demand,
    /// running next-block/checkpoint demand, and its 1-page class floor to whole slab cells
    /// prevents `RwToRo` from stripping `rw` below its active multi-size-class working set and
    /// eliminates `RoToRw <-> RwToRo` ping-pong on hybrid models.
    pub(in crate::scheduler) fn dual_rw_reserve_bytes(&self, rw: u32) -> u64 {
        let part = self.part(rw).max(1);
        let reserve = self.dual_rw_reserve_places(rw);
        let mut total_cells: u64 = 0;
        let mut reserve_pages: Vec<(u64, u64, u64)> = Vec::new();
        for (&(_, page_bytes, align), &pages) in reserve.iter() {
            reserve_pages.push((page_bytes, align, pages));
            let cells = if page_bytes <= part {
                pages.div_ceil((part / page_bytes).max(1))
            } else {
                pages.saturating_mul(page_bytes.div_ceil(part))
            };
            total_cells = total_cells.saturating_add(cells);
        }
        let part_bytes = total_cells.saturating_mul(part);
        let min_bytes = self.allocator.minimum_bytes(rw, &reserve_pages);
        part_bytes.max(min_bytes)
    }

    /// Pure read-only slot-level room query (`Fit::now`) for `sizes`, asking larger page sizes
    /// first so contiguous free runs are reserved in placement priority order without mutating
    /// compaction state. Returns `None` when any queried arena uses a custom WebAssembly
    /// allocator.
    pub(in crate::scheduler) fn room_readonly_places(&self, sizes: &Places) -> Option<Places> {
        if sizes.is_empty() {
            return Some(Places::default());
        }
        let mut asked: Vec<Room> = sizes
            .iter()
            .filter(|(_, pages)| **pages > 0)
            .map(|(&(arena, bytes, align), &pages)| Room {
                arena,
                bytes,
                align: align.max(1),
                enough: pages,
            })
            .collect();
        if asked.is_empty() {
            return Some(Places::default());
        }
        asked.sort_unstable_by(|a, b| {
            b.bytes
                .cmp(&a.bytes)
                .then_with(|| a.arena.cmp(&b.arena))
                .then_with(|| b.align.cmp(&a.align))
        });
        let fits = self.allocator.room_readonly(&asked)?;
        let mut now = Places::default();
        for (room, fit) in asked.iter().zip(&fits) {
            now.add((room.arena, room.bytes, room.align), fit.now);
        }
        Some(now)
    }

    /// Exact whole-cell byte capacity required by `arena` to place every page count in `deficit`
    /// targeting `arena` simultaneously under the native slab allocator's exact `cell_of`/`span_of`
    /// geometry (falling back to the raw byte sum for custom allocators).
    pub(in crate::scheduler) fn places_deficit_bytes(&self, arena: u32, deficit: &Places) -> u64 {
        let pages: Vec<(u64, u64, u64)> = deficit
            .iter()
            .filter_map(|(&(page_arena, bytes, align), &count)| {
                (page_arena == arena && count > 0).then_some((bytes, align.max(1), count))
            })
            .collect();
        if pages.is_empty() {
            return 0;
        }
        self.allocator.minimum_bytes(arena, &pages)
    }

    /// Returning freed pages targeting `rw` summed across every worker group placing in `rw`.
    pub(in crate::scheduler) fn dual_rw_returning(&self, rw: u32) -> Places {
        let mut returning = Places::default();
        for group_idx in 0..self.groups.len() {
            let group_ret = self.blocks.reserve.returning(group_idx).for_arena(rw);
            if !group_ret.is_empty() {
                returning.add_all(&group_ret, 1);
            }
        }
        returning
    }

    /// Per-size-class slab slot deficit (in exact whole-cell bytes) of `demand` targeting `rw`
    /// beyond `rw`'s current `Fit::now` room and `returning` frees; returns `None` when `rw` uses
    /// a custom WebAssembly allocator.
    pub(in crate::scheduler) fn dual_rw_slot_deficit_bytes(
        &self,
        rw: u32,
        demand: &Places,
        returning: &Places,
    ) -> Option<u64> {
        let rw_demand = demand.for_arena(rw);
        if rw_demand.is_empty() {
            return Some(0);
        }
        let room_now = self.room_readonly_places(&rw_demand)?;
        let deficit = rw_demand.beyond(&room_now).beyond(returning);
        Some(self.places_deficit_bytes(rw, &deficit))
    }

    /// Coalesced byte deficit for an already-triggered writable dual-arena (`rw`) expansion.
    ///
    /// Keeps the expansion trigger strictly gated on real unplaced demand (`dual_rw_active_demand`
    /// or a concrete allocation/import shortage) so steady state never oscillates, while sizing
    /// any triggered flight to cover the full retained working-set deficit
    /// (`writable_next_block_places`, including upcoming overwritten checkpoints). Because
    /// `writable_next_block_places(rw) ⊆ dual_rw_reserve_bytes(rw)`, the resulting expansion stays
    /// strictly below `RwToRo`'s `rw_keep < rw_high` threshold while collapsing serial 1-segment
    /// ramps into a single multi-segment flight.
    pub(in crate::scheduler) fn dual_rw_expand_bytes(
        &self,
        rw: u32,
        min_deficit: u64,
        returning: &Places,
    ) -> u64 {
        let retain = self.writable_next_block_places(rw);
        let retain_deficit = self
            .dual_rw_slot_deficit_bytes(rw, &retain, returning)
            .unwrap_or(0);
        min_deficit.max(retain_deficit)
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
    /// group `index`, excluding blocks held in-place by migrated continuations, blocks currently
    /// demoting to host, or blocks protected as resident prefixes of active host-tier loads.
    pub(super) fn unheld_named_for_class(&self, index: usize, class: u8) -> usize {
        let catalogue_evictable = self.blocks.catalogue.evictable_len(class);
        if catalogue_evictable == 0 {
            return 0;
        }
        let sum: usize = self
            .arenas
            .contexts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c == class)
            .map(|(ctx, _)| self.evictable_unheld_named_count(index, ctx))
            .sum();
        if self.groups.len() <= 1 {
            sum.min(catalogue_evictable)
        } else {
            sum
        }
    }

    /// Marks `key` as an active eviction-triggered host demotion, updating O(1) per-group/class
    /// counters and excluding the block from `Blocks::evictable` in O(log N).
    pub(super) fn mark_eviction_demote(&mut self, key: Key) {
        let owner = self.tier.storing.get(&key).and_then(|storing| {
            let group = usize::try_from(storing.store.group()).ok()?;
            let class = self
                .blocks
                .catalogue
                .class_of(storing.store.block())
                .unwrap_or(storing.bucket.class);
            Some((group, class))
        });
        self.tier.eviction_demotes.insert(key, owner);
        self.blocks.catalogue.set_demoting_by_key(&key, true);
    }

    /// Clears `key` from `tier.eviction_demotes`, updating O(1) counters and restoring the block
    /// to `Blocks::evictable` if no demoting `storing` entry remains for it.
    pub(super) fn clear_eviction_demote(&mut self, key: &Key) -> bool {
        let removed = self.tier.eviction_demotes.remove(key);
        if removed
            && !self
                .tier
                .storing
                .get(key)
                .is_some_and(|storing| storing.store.demotes())
        {
            self.blocks.catalogue.set_demoting_by_key(key, false);
        }
        removed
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

    /// Sums device places covered by in-flight eviction-triggered host demotions on group `index`
    /// in O(classes), resolving each class's unit count to its [`Places`] via `resolve`.
    fn sum_in_flight_eviction_demote_places(
        &self,
        index: usize,
        resolve: impl Fn(u8) -> Option<Places>,
    ) -> Places {
        let mut total = Places::default();
        for (class, count) in self.tier.eviction_demotes.group_class_counts(index) {
            if let Some(places) = resolve(class) {
                total.add_all(&places, count as u64);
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
            self.mark_eviction_demote(key);
            return EvictOutcome::Demoting;
        }
        self.tier.offered.insert(key);
        self.take(Input::Demote { block });
        let (granted, _) = self.perform();
        if granted > 0 {
            EvictOutcome::Evicted
        } else if self.tier.storing.contains_key(&key) {
            self.mark_eviction_demote(key);
            EvictOutcome::Demoting
        } else {
            EvictOutcome::Ignored
        }
    }
}

/// Result of offering unheld cached blocks for eviction in [`Scheduler::evict_in`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EvictProgress {
    /// Blocks newly evicted or newly queued for eviction-triggered host demotion in this call.
    pub(super) offered: u64,
    /// Whether eviction-triggered host demotions are currently in flight toward the target.
    pub(super) in_flight_demoting: bool,
}

impl Scheduler {
    /// Submits a batch of unheld blocks for eviction (or host-tier demotion when eligible),
    /// runs one serving machine pass, records newly in-flight eviction demotions, and optionally
    /// tracks evicted places on `reserve_group`. Returns `(evicted, newly_demoting)`.
    pub(super) fn submit_block_evictions(
        &mut self,
        blocks: Vec<(usize, Option<Places>)>,
        reserve_group: Option<usize>,
    ) -> (u64, u64) {
        let mut demoted: u64 = 0;
        let mut demote_offered: Vec<(usize, Key, Option<Places>)> = Vec::new();
        let mut reclaim_offered: Vec<(usize, Option<Key>, Option<Places>)> = Vec::new();
        for (block, places) in blocks {
            if let Some(key) = self.can_demote_on_evict(block) {
                if self.tier.storing.contains_key(&key) {
                    self.mark_eviction_demote(key);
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
                && let (Some(group), Some(key), Some(places)) = (reserve_group, key, places)
                && (self.blocks.evicts.pending_evicts.contains(&key)
                    || self.tier.behind_stores.contains_key(&key))
            {
                self.blocks.reserve.evicted(group, key, &places);
            }
        }
        for (block, key, places) in demote_offered {
            if self.tier.storing.contains_key(&key) {
                self.mark_eviction_demote(key);
                demoted += 1;
            } else if self.blocks.catalogue.key_of(block).is_none()
                && let (Some(group), Some(places)) = (reserve_group, places)
                && (self.blocks.evicts.pending_evicts.contains(&key)
                    || self.tier.behind_stores.contains_key(&key))
            {
                self.blocks.reserve.evicted(group, key, &places);
            }
        }
        self.flush_stores();
        (evicted, demoted)
    }

    /// Evicts, for group `index`, the cached blocks no request of the group holds that the
    /// cache's least-recently-used order gives way first — superseded decode checkpoints first,
    /// ordinary unheld blocks next, and actively shared-prefix branch snapshots last — among the
    /// blocks of the classes holding pages of a size `wanted` counts, until their pages cover
    /// `wanted` ([`choose`]). When a block's class has an active host tier (`hosted ∪
    /// switch_hosted`), non-superseded full blocks demote to host via `Input::Demote` instead of
    /// being destroyed via `Input::Reclaim`.
    pub(super) fn evict_in(
        &mut self,
        index: usize,
        wanted: &Places,
        classes: &[ClassRoom],
    ) -> EvictProgress {
        let class_map: HashMap<u8, Places> = classes
            .iter()
            .map(|class| (class.class, class.places.clone()))
            .collect();
        let in_flight_demoting = self.in_flight_eviction_demote_places(index, &class_map);
        let has_in_flight = !in_flight_demoting.is_empty();
        let remaining_wanted = wanted.beyond(&in_flight_demoting);
        if remaining_wanted.is_empty() {
            return EvictProgress {
                offered: 0,
                in_flight_demoting: has_in_flight,
            };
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
                || storing
                    .get(key)
                    .is_some_and(|storing| storing.store.demotes())
                || loading
                    .iter()
                    .any(|l| !l.yielding && l.group == index && l.protected_keys.contains(key))
        };

        let mut candidates: Vec<Candidate> = Vec::new();
        for (class_idx, class) in classes.iter().enumerate() {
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
                    class_idx,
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
                    (candidate.block, candidate.class_idx),
                    &classes[candidate.class_idx].places,
                )
            }),
        );
        if offered.is_empty() {
            return EvictProgress {
                offered: 0,
                in_flight_demoting: has_in_flight,
            };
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

        let batch = offered
            .into_iter()
            .map(|(block, class_idx)| (block, Some(classes[class_idx].places.clone())))
            .collect();
        let (evicted, demoted) = self.submit_block_evictions(batch, Some(index));

        tracing::debug!(
            group = index,
            ?wanted,
            evicted,
            demoted,
            ?taken,
            "the page reserve evicted or demoted released blocks"
        );

        EvictProgress {
            offered: evicted.saturating_add(demoted),
            in_flight_demoting: has_in_flight || demoted > 0,
        }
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

    /// Synthetic hybrid page sizes: one large state page occupying an entire cell alone, and
    /// smaller block classes sharing cells with many slots per cell.
    const LARGE_STATE: Size = (0, 16 * 1024 * 1024, 256 * 1024);
    const SMALL_CLASSES: [Size; 3] = [
        (0, 512 * 1024, 4096),
        (0, 128 * 1024, 4096),
        (0, 16 * 1024, 1024),
    ];

    fn places(sizes: &[(Size, u64)]) -> Places {
        let mut places = Places::default();
        for &(size, pages) in sizes {
            places.add(size, pages);
        }
        places
    }

    /// The reserve tracks evictions strictly by pool receipts (`Completion::Evicted` and
    /// `Completion::Freed`): confirmed evictions remain returning until their pages arrive,
    /// while blocks the pool kept are dropped immediately on `kept(key)`.
    #[test]
    fn evicted_places_track_exact_pool_receipts_without_batch_expiry() {
        let key_a = Key([1; 32]);
        let key_b = Key([2; 32]);
        let key_kept = Key([3; 32]);
        let mut reserve = Reserve::default();
        reserve.evicted(0, key_a, &places(&[(LARGE_STATE, 1)]));
        reserve.evicted(0, key_b, &places(&[(LARGE_STATE, 1)]));

        let need = places(&[(LARGE_STATE, 2)]);
        let returning = reserve.returning(0);
        assert!(
            need.beyond(&Places::default())
                .beyond(&returning)
                .is_empty()
        );

        // Confirm both evictions via `Completion::Evicted`: they stay pending until `Freed`.
        reserve.confirm_evicted(&key_a);
        reserve.confirm_evicted(&key_b);
        assert_eq!(reserve.returning(0), places(&[(LARGE_STATE, 2)]));

        // Unrelated page sizes leave them untouched; matching `Freed` pages clear them exactly.
        reserve.arrived(
            [
                (0, SMALL_CLASSES[0].1),
                (0, LARGE_STATE.1),
                (0, LARGE_STATE.1),
            ],
            |_| None,
        );
        let need = places(&[(LARGE_STATE, 3)]);
        let room = places(&[(LARGE_STATE, 2)]);
        let returning = reserve.returning(0);
        assert_eq!(
            need.beyond(&room).beyond(&returning),
            places(&[(LARGE_STATE, 1)])
        );

        // A block the pool kept clears immediately on `kept(&key)` with zero delay.
        reserve.evicted(0, key_kept, &places(&[(LARGE_STATE, 1)]));
        assert_eq!(reserve.returning(0), places(&[(LARGE_STATE, 1)]));
        reserve.kept(&key_kept);
        assert!(reserve.returning(0).is_empty());

        // Dual-arena eviction whose block still resided unpublished in `rw` (arena 0) while
        // `refill_immutable` recorded it under `ro` (arena 2) must clear on `Freed` from `rw`
        // via the dual-arena partner resolver instead of leaking `returning(0)` forever.
        const RO_KV: Size = (2, 2 * 1024 * 1024, 1);
        let key_unpub = Key([9; 32]);
        reserve.evicted(0, key_unpub, &places(&[(RO_KV, 1)]));
        reserve.confirm_evicted(&key_unpub);
        assert_eq!(reserve.returning(0), places(&[(RO_KV, 1)]));
        reserve.arrived([(0, RO_KV.1)], |a| match a {
            0 => Some(2),
            2 => Some(0),
            _ => None,
        });
        assert!(reserve.returning(0).is_empty());
    }

    /// Page-size demand arithmetic (`Places::beyond`, `Places::short_of`, `Places::covers`) keeps
    /// unrelated page sizes isolated: surplus slots of smaller classes never satisfy a deficit in
    /// a larger state class, and only matching page sizes relieve a target.
    #[test]
    fn page_size_deficits_remain_isolated_across_classes() {
        const RO: u32 = 1;
        const RW: u32 = 0;
        const LARGE_RO: Size = (RO, 16 * 1024 * 1024, 256 * 1024);
        const SMALL_RO: Size = (RO, 512 * 1024, 4096);
        const TINY_RO: Size = (RO, 4 * 1024, 1024);

        let need = places(&[(LARGE_RO, 2), (SMALL_RO, 2), (TINY_RO, 2)]);
        let room = places(&[(LARGE_RO, 1), (SMALL_RO, 50), (TINY_RO, 50)]);
        assert_eq!(need.beyond(&room), places(&[(LARGE_RO, 1)]));
        assert_eq!(need.short_of(&room), places(&[(LARGE_RO, 2)]));

        // Unplaced publish demands on `RO` match only declared `(RO, bytes, align)` entries and
        // ignore demands belonging to other arenas or undeclared alignments.
        let ro_classes: Vec<ClassRoom> = [LARGE_RO, SMALL_RO, TINY_RO]
            .into_iter()
            .enumerate()
            .map(|(class, size)| ClassRoom {
                class: class as u8,
                places: places(&[(size, 1)]),
                demand: 1,
            })
            .collect();
        let mixed = places(&[
            (LARGE_RO, 2),
            (SMALL_RO, 3),
            ((RW, LARGE_RO.1, LARGE_RO.2), 5),
            ((RO, LARGE_RO.1, 1), 4),
        ]);
        let wanted = publish_wanted(RO, &mixed, &ro_classes);
        assert_eq!(wanted, places(&[(LARGE_RO, 2), (SMALL_RO, 3)]));
    }

    /// Indexed `Reserve` preserves `awaiting_free`-first matching, overwrite/kept cleanup, and
    /// scales linearly over large batches of awaiting evictions and freed pages.
    #[test]
    fn reserve_indexed_arrived_matches_free_first_and_scales_linearly() {
        const ARENA_A: Size = (0, 65_536, 4096);
        const ARENA_B: Size = (1, 131_072, 4096);

        let mut reserve = Reserve::default();
        let k_free = Key([1; 32]);
        let k_evict = Key([2; 32]);
        let k_kept = Key([3; 32]);

        // Group 0 has confirmed `awaiting_free`; group 1 has unconfirmed `awaiting_evict`.
        reserve.evicted(0, k_free, &places(&[(ARENA_A, 2)]));
        reserve.confirm_evicted(&k_free);
        reserve.evicted(1, k_evict, &places(&[(ARENA_A, 2)]));
        reserve.evicted(1, k_kept, &places(&[(ARENA_A, 3)]));
        reserve.kept(&k_kept);

        assert_eq!(reserve.returning(0), places(&[(ARENA_A, 2)]));
        assert_eq!(reserve.returning(1), places(&[(ARENA_A, 2)]));

        // Two freed pages drain group 0's `awaiting_free` first before touching `awaiting_evict`.
        reserve.arrived([(0, ARENA_A.1), (0, ARENA_A.1)], |_| None);
        assert!(reserve.returning(0).is_empty());
        assert_eq!(reserve.returning(1), places(&[(ARENA_A, 2)]));

        // Next freed page drains group 1's `awaiting_evict`, and a later `confirm_evicted`
        // promotes only the 1 remaining page.
        reserve.arrived([(0, ARENA_A.1)], |_| None);
        assert_eq!(reserve.returning(1), places(&[(ARENA_A, 1)]));
        reserve.confirm_evicted(&k_evict);
        assert_eq!(reserve.returning(1), places(&[(ARENA_A, 1)]));
        reserve.arrived([(0, ARENA_A.1)], |_| None);
        assert!(reserve.returning(1).is_empty());

        // Large batch: 10_000 awaiting evictions + 10_000 mismatched frees + 10_000 matching frees.
        const N: usize = 10_000;
        for i in 0..N {
            let mut raw = [0u8; 32];
            raw[..8].copy_from_slice(&(i as u64).to_le_bytes());
            reserve.evicted(0, Key(raw), &places(&[(ARENA_A, 1)]));
        }
        assert_eq!(reserve.returning(0), places(&[(ARENA_A, N as u64)]));
        reserve.arrived((0..N).map(|_| (1, ARENA_B.1)), |_| None);
        assert_eq!(reserve.returning(0), places(&[(ARENA_A, N as u64)]));
        reserve.arrived((0..N).map(|_| (0, ARENA_A.1)), |_| None);
        assert!(reserve.returning(0).is_empty());
    }

    /// Verifies exact receipt accounting and linear scaling when thousands of evictions are
    /// pending and tens of thousands of unrelated and matching freed pages arrive.
    #[test]
    fn reserve_arrived_and_returning_scale_linearly_at_m3_volume() {
        const RO: u32 = 1;
        const RO_BLOCK: Size = (RO, 640 * 1024, 4096);
        const RO_OTHER: Size = (RO, 64 * 1024, 4096);
        let mut reserve = Reserve::default();
        let block_places = places(&[(RO_BLOCK, 1)]);

        // Queue 10,000 unconfirmed evictions, overwrite one key, confirm half, keep 1,000.
        for i in 0..10_000u32 {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            reserve.evicted(0, Key(raw), &block_places);
        }
        // Overwriting an existing awaiting_evict key must not double-count `evict_totals`.
        reserve.evicted(0, Key([0u8; 32]), &block_places);
        assert_eq!(reserve.returning(0), places(&[(RO_BLOCK, 10_000)]));

        for i in 0..5_000u32 {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            reserve.confirm_evicted(&Key(raw));
        }
        for i in 5_000..6_000u32 {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            reserve.kept(&Key(raw));
        }
        assert_eq!(reserve.returning(0), places(&[(RO_BLOCK, 9_000)]));

        // 40,000 unrelated freed pages + 7,000 matching freed pages (5,000 from awaiting_free +
        // 2,000 out-of-order directly from awaiting_evict) leave exactly 2,000 returning.
        reserve.arrived(
            (0..40_000)
                .map(|_| (RO, RO_OTHER.1))
                .chain((0..7_000).map(|_| (RO, RO_BLOCK.1))),
            |_| None,
        );
        assert_eq!(reserve.returning(0), places(&[(RO_BLOCK, 2_000)]));

        // Drain the final 2,000 pages and verify zero leftover state.
        reserve.arrived((0..2_000).map(|_| (RO, RO_BLOCK.1)), |_| None);
        assert!(reserve.returning(0).is_empty());
        assert!(reserve.awaiting_evict.is_empty());
        assert!(reserve.awaiting_free.is_empty());
        assert!(reserve.evict_by_page.is_empty());
        assert!(reserve.free_by_page.is_empty());
    }
}

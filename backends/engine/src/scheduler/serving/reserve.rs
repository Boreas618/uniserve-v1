//! The page reserve: room kept free ahead of the steps in flight, so that a step's pages find
//! room on their first `allocate` while the cache is full of blocks no request reads
//! (`Scheduler::refill`).
//!
//! A prefix cache retains every published block until something needs its room, so a server
//! that served long enough runs with its arenas full of blocks no running request holds. Without
//! a reserve, the room for a step is made when its `Grow` falls short: the allocator's migration,
//! the shortage's relief and the evictions all run on the scheduler's thread between two steps,
//! and the evicted pages are placeable only after the next batch completes, so the device waits
//! for the host. The reserve makes that room earlier, after a step is formed, while the steps in
//! flight run.
//!
//! What it keeps is the demand of the steps placed before its evictions return: per group and
//! context class, the blocks the group's next steps may place, as many as its queue depth and one
//! more ([`Scheduler::steps_blocks`]), its low watermark, refilled to exactly that. The refill is
//! the earliest point at which an eviction reaches the pool ahead of the `Grow`s it makes room
//! for: the queue pair holds every `Evict` behind the releases still being stamped
//! (`Pair::submit`), so an eviction issued when a step's `Grow`s are formed would reach the pool
//! after them.
//!
//! Room is counted in places of each page size ([`Places`]), never in bytes summed across sizes:
//! an allocator places a page only in a place of its own size (a vacant slot of a run of the
//! size, or free cells a new run of the size takes), so free bytes of one size are no room for
//! another. The refill counts each size's room as the allocator places it once its own moves
//! ended (`Fit::after_moves`): room the allocator makes by moving pages of other sizes together
//! (a compaction, which the next step-end `migrate` starts) costs no cached block. What a size
//! lacks beyond that, and beyond the places of evictions still on their way back, is evicted in
//! the cache's least-recently-used order, superseded decode checkpoints first
//! (`Blocks::supersede`), taking only blocks that hold pages of a size still lacking: such a
//! block's release returns places of that size (its pages' slots, or the whole cell of a page
//! that fills one), while a block of other sizes returns room to the lacking size only through a
//! compaction, which the allocator counts in `after_moves` itself once it has the slots to move
//! into. It decides nothing a schedule decides: it never preempts a request or evicts a held
//! block, and what it leaves (a true overload) still falls short and is relieved by the
//! schedule's `preempt` (`Scheduler::relieve`).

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

/// Evictions the reserve made whose pages the pool has not yet freed: per group and page size,
/// the pages evicted and the group's completed batches when they were. An evicted block's pages
/// retire behind no batch and return on the pool's next advance, which the group's next
/// completed batch follows, so they count as room until two batches complete after them.
#[derive(Default)]
pub(in crate::scheduler) struct Reserve {
    pending: HashMap<(usize, Size), Vec<(u64, u64)>>,
}

impl Reserve {
    /// The places of each size evicted on group `index` still on their way back, the expired
    /// evictions dropped given the group's `completed` batches.
    fn returning(&mut self, index: usize, completed: u64) -> Places {
        let mut returning = Places::default();
        self.pending.retain(|&(group, size), pending| {
            if group != index {
                return true;
            }
            pending.retain(|&(at, _)| completed < at.saturating_add(2));
            returning.add(size, pending.iter().map(|&(_, pages)| pages).sum());
            !pending.is_empty()
        });
        returning
    }
}

/// One context class's demand and pages on a group.
struct ClassRoom {
    class: u8,
    /// The pages of one block of the class, per page size.
    places: Places,
    /// The low watermark: the blocks the steps placed before the refill's evictions return may
    /// place ([`Scheduler::steps_blocks`] of the refill's horizon).
    demand: u64,
}

/// A cached block the reserve may evict: its pages per size, whether it is a superseded decode
/// checkpoint, and when it was last released.
struct Candidate {
    block: usize,
    places: Places,
    superseded: bool,
    released: Instant,
}

impl Scheduler {
    /// Keeps each group's page reserve after a step is formed: per page size, the places the
    /// allocator counts once its own moves ended (`Allocator::room`), against the pages the
    /// classes' low watermarks place of it ([`Scheduler::steps_blocks`] of the group's queue
    /// depth and one more step). The places the sizes lack beyond the evictions on their way back
    /// are evicted in one batch: one machine pass and one `Evict`.
    ///
    /// The allocator is asked after every step that has a watermark: an arena's free bytes say
    /// nothing of whether a page of a given size fits, since a vacant slot holds only pages of
    /// its run's size and a page of another size needs a whole cell. Its answer is one walk of
    /// the free cells per size, stopped once the watermark is counted. An allocator that does
    /// not count room is read by the free bytes of its arena ([`Scheduler::counted_room`]).
    pub(in crate::scheduler) fn refill(&mut self) {
        self.blocks.seed();
        for index in 0..self.groups.len() {
            self.refill_group(index);
        }
    }

    fn refill_group(&mut self, index: usize) {
        let Some(group) = self.groups.get(index) else {
            return;
        };
        let completed = group.submitted.saturating_sub(u64::from(group.in_flight));
        let horizon = group.config.queue_depth.max(1) + 1;
        let classes = self.class_rooms(index, horizon);
        if classes.is_empty() {
            return;
        }

        // The pages of each size the watermarks place: every class that places pages of a size
        // takes places of it, so the classes' pages of one size add up.
        let mut need = Places::default();
        for class in &classes {
            need.add_all(&class.places, class.demand);
        }
        let Some((_, room)) = self.ask_room(&need) else {
            return;
        };

        // What each size lacks once the allocator's moves ended, beyond the places of the
        // evictions still on their way back.
        let returning = self.reserve.returning(index, completed);
        let wanted = need.beyond(&room).beyond(&returning);
        if !wanted.is_empty() {
            self.evict_in(index, &wanted, &classes, completed);
        }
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

    /// The room of each size of `asked`, now and once the allocator's moves ended, from its
    /// answers `counted`; from the free bytes of each size's arena when the allocator does not
    /// count room, each size counted alone against them (the most such an allocator's arena
    /// could place of it), as the allocator interface leaves such a base to do.
    fn counted_room(&self, asked: &[Room], counted: Option<&[Fit]>) -> (Places, Places) {
        let (mut now, mut after_moves) = (Places::default(), Places::default());
        for (at, size) in asked.iter().enumerate() {
            let fit = match counted {
                Some(fits) => fits.get(at).copied().unwrap_or_default(),
                None => {
                    let (held, bytes) = self.allocator.usage(size.arena);
                    let pages = bytes.saturating_sub(held) / size.bytes.max(1);
                    Fit {
                        now: pages,
                        after_moves: pages,
                    }
                }
            };
            let key = (size.arena, size.bytes, size.align);
            now.add(key, fit.now);
            after_moves.add(key, fit.after_moves);
        }
        (now, after_moves)
    }

    /// Evicts, for group `index`, the cached blocks no request of the group holds that the
    /// cache's least-recently-used order gives way first, superseded decode checkpoints ahead
    /// of all, among the blocks of the classes holding pages of a size `wanted` counts, until
    /// their pages cover `wanted` ([`choose`]). Each class's order is read only as far as its
    /// pages of the wanted sizes reach, so the work follows the lack.
    fn evict_in(&mut self, index: usize, wanted: &Places, classes: &[ClassRoom], completed: u64) {
        let contexts = self.serving.contexts();
        let holders = |key: &Key| contexts.holder_count(index, &hlse_core::key::Key(key.0));

        let mut candidates: Vec<Candidate> = Vec::new();
        for class in classes {
            // The blocks of the class that cover its share of the most lacking size it holds.
            let limit = class
                .places
                .iter()
                .filter(|(_, pages)| **pages > 0)
                .map(|(size, pages)| wanted.get(size).div_ceil(*pages))
                .max()
                .unwrap_or(0);
            if limit == 0 {
                continue;
            }
            let limit = usize::try_from(limit).unwrap_or(usize::MAX);
            for (block, released) in self.blocks.oldest_unheld(class.class, limit, holders) {
                candidates.push(Candidate {
                    block,
                    places: class.places.clone(),
                    superseded: self.blocks.is_superseded(block),
                    released,
                });
            }
        }
        candidates.sort_by_key(|candidate| (!candidate.superseded, candidate.released));

        let mut freed = Places::default();
        let offered = choose(
            wanted,
            &mut freed,
            candidates
                .into_iter()
                .map(|candidate| (candidate.block, candidate.places)),
        );
        if offered.is_empty() {
            return;
        }

        let granted = self.granted;
        for &block in &offered {
            self.take(Input::Reclaim { block });
        }
        self.perform();
        let evicted = self.granted - granted;
        tracing::debug!(
            group = index,
            ?wanted,
            offered = offered.len(),
            evicted,
            "the page reserve evicted released blocks"
        );

        // Every block offered is unheld, so each is granted; the places count those that were.
        let offered = offered.len() as u64;
        for (&size, &pages) in freed.iter() {
            let returned = pages
                .saturating_mul(evicted)
                .checked_div(offered)
                .unwrap_or(0);
            if returned > 0 {
                self.reserve
                    .pending
                    .entry((index, size))
                    .or_default()
                    .push((completed, returned));
            }
        }
    }

    /// The context classes group `index` places pages of, with their pages per size and the
    /// blocks the next `horizon` steps may place; a class of none is left out.
    fn class_rooms(&self, index: usize, horizon: usize) -> Vec<ClassRoom> {
        let mut classes: Vec<u8> = self.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        classes
            .into_iter()
            .filter_map(|class| {
                let places = self.class_places(index, class)?;
                let demand = self.steps_blocks(index, class, horizon) as u64;
                (demand > 0 && !places.is_empty()).then_some(ClassRoom {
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
}

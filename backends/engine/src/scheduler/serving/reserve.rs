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
//! after them. It counts each class's room as the allocator places it once
//! its own moves ended (`Fit::after_moves`): room the allocator makes by moving pages of other
//! sizes together (a compaction, which the next step-end `migrate` starts) costs no cached
//! block. What room lacks beyond that, and beyond evictions still on their way back, is evicted
//! per arena in the cache's one least-recently-used order across the arena's classes,
//! superseded decode checkpoints first (`Blocks::supersede`), until the evicted bytes cover the
//! lack: the allocator turns freed bytes of one size into room of another by the same
//! compaction. It decides nothing a schedule decides: it never preempts a request or evicts a
//! held block, and what it leaves (a true overload) still falls short and is relieved by the
//! schedule's `preempt` (`Scheduler::relieve`).

use std::collections::HashMap;
use std::time::Instant;

use hlse::allocator::{Fit, Room};
use hlse_core::serving::Input;
use storage::Key;

use super::super::Scheduler;
use super::super::types::Error;

/// Evictions the reserve made whose pages the pool has not yet freed: per group and arena, the
/// bytes evicted and the group's completed batches when they were. An evicted block's pages
/// retire behind no batch and return on the pool's next advance, which the group's next
/// completed batch follows, so they count as room until two batches complete after them.
#[derive(Default)]
pub(in crate::scheduler) struct Reserve {
    pending: HashMap<(usize, u32), Vec<(u64, u64)>>,
}

impl Reserve {
    /// The bytes evicted in `arena` on group `index` still on their way back, the expired
    /// evictions dropped given the group's `completed` batches.
    fn returning(&mut self, (index, arena): (usize, u32), completed: u64) -> u64 {
        let Some(pending) = self.pending.get_mut(&(index, arena)) else {
            return 0;
        };
        pending.retain(|&(at, _)| completed < at.saturating_add(2));
        pending.iter().map(|&(_, bytes)| bytes).sum()
    }
}

/// One context class's demand and pages on a group.
struct ClassRoom {
    class: u8,
    /// The pages of one block of the class, by (bytes, alignment), and how many of each.
    pages: Vec<((u64, u64), u64)>,
    arena: u32,
    block_bytes: u64,
    /// The low watermark: the blocks the steps placed before the refill's evictions return may
    /// place ([`Scheduler::steps_blocks`] of the refill's horizon).
    demand: u64,
}

/// A cached block the reserve may evict: its class and block bytes, whether it is a superseded
/// decode checkpoint, and when it was last released.
struct Candidate {
    block: usize,
    bytes: u64,
    superseded: bool,
    released: Instant,
}

impl Scheduler {
    /// Keeps each group's page reserve after a step is formed: per context class, the blocks the
    /// allocator places once its own moves ended (`Allocator::room`), against the class's low
    /// watermark ([`Scheduler::steps_blocks`] of the group's queue depth and one more step). Per
    /// arena, the bytes
    /// the classes lack beyond the evicted bytes on their way back are evicted in one batch: one
    /// machine pass and one `Evict` for the arena.
    ///
    /// The allocator is asked after every step that has a watermark: an arena's free bytes say
    /// nothing of whether a page of a given size fits, since a vacant slot holds only pages of
    /// its run's size and a page of another size needs a whole cell. Its answer is one walk of
    /// the free cells per size, stopped once the watermark is counted. An allocator that does
    /// not count room is read by the free bytes of its arena.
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

        // The allocator's room for every page size of every class, counted to the demand's
        // pages.
        let mut sizes: Vec<Room> = Vec::new();
        for class in &classes {
            for &((bytes, align), count) in &class.pages {
                let enough = class.demand.saturating_mul(count);
                match sizes.iter_mut().find(|size| {
                    (size.arena, size.bytes, size.align) == (class.arena, bytes, align)
                }) {
                    Some(size) => size.enough = size.enough.max(enough),
                    None => sizes.push(Room {
                        arena: class.arena,
                        bytes,
                        align,
                        enough,
                    }),
                }
            }
        }
        let counted = match self.allocator.room(&sizes) {
            Ok((counted, answers)) => {
                for answer in answers {
                    self.pair.submit(answer);
                }
                counted
            }
            Err(fault) => {
                self.fail(Error::Schedule(fault));
                return;
            }
        };

        // Per arena, the bytes of the blocks its classes lack once the allocator's moves ended.
        let mut lack: HashMap<u32, u64> = HashMap::new();
        for class in &classes {
            let room = match &counted {
                Some(counted) => Self::block_room(class, &sizes, counted),
                None => {
                    let (held, size) = self.allocator.usage(class.arena);
                    size.saturating_sub(held) / class.block_bytes.max(1)
                }
            };
            let short = class.demand.saturating_sub(room);
            *lack.entry(class.arena).or_default() += short.saturating_mul(class.block_bytes);
        }

        let mut arenas: Vec<(u32, u64)> =
            lack.into_iter().filter(|&(_, bytes)| bytes > 0).collect();
        arenas.sort_unstable();
        for (arena, bytes) in arenas {
            let returning = self.reserve.returning((index, arena), completed);
            let wanted = bytes.saturating_sub(returning);
            if wanted > 0 {
                self.evict_in(index, (arena, wanted), &classes, completed);
            }
        }
    }

    /// The blocks of `class` the allocator places once its moves ended: a block needs each of
    /// its page sizes, so its room is the scarcest of them.
    fn block_room(class: &ClassRoom, sizes: &[Room], counted: &[Fit]) -> u64 {
        class
            .pages
            .iter()
            .map(|&((bytes, align), count)| {
                let at = sizes.iter().position(|size| {
                    (size.arena, size.bytes, size.align) == (class.arena, bytes, align)
                });
                let room = at
                    .and_then(|at| counted.get(at))
                    .map_or(0, |fit| fit.after_moves);
                room / count.max(1)
            })
            .min()
            .unwrap_or(0)
    }

    /// Evicts, in arena `arena` of group `index`, the cached blocks no request of the group
    /// holds that the arena's least-recently-used order gives way first, superseded decode
    /// checkpoints ahead of all, until their bytes cover `wanted`. Each class's order is read
    /// only as far as `wanted` reaches in its blocks, so the work follows the lack.
    fn evict_in(
        &mut self,
        index: usize,
        (arena, wanted): (u32, u64),
        classes: &[ClassRoom],
        completed: u64,
    ) {
        let contexts = self.serving.contexts();
        let holders = |key: &Key| contexts.holder_count(index, &hlse_core::key::Key(key.0));

        let mut candidates: Vec<Candidate> = Vec::new();
        for class in classes.iter().filter(|class| class.arena == arena) {
            let limit = wanted.div_ceil(class.block_bytes.max(1));
            let limit = usize::try_from(limit).unwrap_or(usize::MAX);
            for (block, released) in self.blocks.oldest_unheld(class.class, limit, holders) {
                candidates.push(Candidate {
                    block,
                    bytes: class.block_bytes,
                    superseded: self.blocks.is_superseded(block),
                    released,
                });
            }
        }
        candidates.sort_by_key(|candidate| (!candidate.superseded, candidate.released));

        let mut offered: Vec<usize> = Vec::new();
        let mut bytes: u64 = 0;
        for candidate in candidates {
            if bytes >= wanted {
                break;
            }
            bytes = bytes.saturating_add(candidate.bytes);
            offered.push(candidate.block);
        }
        if offered.is_empty() {
            return;
        }

        let granted = self.granted;
        for &block in &offered {
            self.take(Input::Reclaim { block });
        }
        self.perform();
        let evicted = self.granted - granted;
        // Every block offered is unheld, so each is granted; the bytes count those that were.
        let evicted_bytes = bytes
            .saturating_mul(evicted)
            .checked_div(offered.len() as u64)
            .unwrap_or(0);
        tracing::debug!(
            group = index,
            arena,
            wanted,
            offered = offered.len(),
            evicted,
            "the page reserve evicted released blocks"
        );
        self.reserve
            .pending
            .entry((index, arena))
            .or_default()
            .push((completed, evicted_bytes));
    }

    /// The context classes group `index` places pages of, with their page sizes, arena, block
    /// bytes and the blocks the next `horizon` steps may place; a class of none is left out.
    fn class_rooms(&self, index: usize, horizon: usize) -> Vec<ClassRoom> {
        let mut classes: Vec<u8> = self.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        classes
            .into_iter()
            .filter_map(|class| {
                let (arena, block_bytes) = self.class_pages(index, class)?;
                let shape = self.layout_classes.get(usize::from(class))?;
                let mut pages: Vec<((u64, u64), u64)> = Vec::new();
                for &page in &shape.pages {
                    match pages.iter_mut().find(|(known, _)| *known == page) {
                        Some((_, count)) => *count += 1,
                        None => pages.push((page, 1)),
                    }
                }
                let demand = self.steps_blocks(index, class, horizon) as u64;
                (demand > 0 && !pages.is_empty()).then_some(ClassRoom {
                    class,
                    pages,
                    arena,
                    block_bytes,
                    demand,
                })
            })
            .collect()
    }
}

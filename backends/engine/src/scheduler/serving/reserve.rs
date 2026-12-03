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
//! flight run: per group and context class it keeps at least the pages the steps that may be
//! placed before the next refill take ([`Scheduler::refill`]'s low watermark), and refills to
//! twice that by evicting the blocks no request holds that were released longest ago. It decides
//! nothing a schedule decides: it never preempts a request or evicts a held block, it evicts no
//! block that the cache's least-recently-used order across the classes of an arena would not
//! evict first (superseded decode checkpoints aside, `Blocks::supersede`), and what it leaves
//! (a true overload, or room a class makes only from another class's bytes) still falls short
//! and is relieved by the schedule's `preempt` (`Scheduler::relieve`).

use std::collections::HashMap;
use std::time::Instant;

use evoserve::allocator::Room;
use evoserve_core::serving::Input;
use storage::Key;

use super::super::Scheduler;
use super::super::types::Error;

/// Evictions the reserve made whose pages the pool has not yet freed: per group and context
/// class, the blocks evicted and the group's completed batches when they were. An evicted block's
/// pages retire behind no batch and return on the pool's next advance, which the group's next
/// completed batch follows, so they count as room until two batches complete after them.
#[derive(Default)]
pub(in crate::scheduler) struct Reserve {
    pending: HashMap<(usize, u8), Vec<(u64, usize)>>,
}

impl Reserve {
    /// The blocks of `class` evicted on group `index` still on their way back, the expired
    /// evictions dropped given the group's `completed` batches.
    fn returning(&mut self, (index, class): (usize, u8), completed: u64) -> usize {
        let Some(pending) = self.pending.get_mut(&(index, class)) else {
            return 0;
        };
        pending.retain(|&(at, _)| completed < at.saturating_add(2));
        pending.iter().map(|&(_, blocks)| blocks).sum()
    }
}

/// The largest share of an arena a class's high watermark takes: one sixteenth of its bytes. A
/// step bound larger than that (a small arena under a large step budget) keeps the reserve to
/// it, and a step that outgrows it falls short and is relieved as without a reserve.
const RESERVE_SHARE: u64 = 16;

/// One context class's room on a group, in blocks.
struct ClassRoom {
    class: u8,
    /// The pages of one block of the class, by (bytes, alignment), and how many of each.
    pages: Vec<((u64, u64), u64)>,
    arena: u32,
    block_bytes: u64,
    /// The blocks one step may place ([`Scheduler::step_blocks`]).
    step: u64,
    /// The arena's bytes.
    arena_bytes: u64,
}

impl ClassRoom {
    /// The low watermark: the blocks `horizon` steps may place, at most half of the class's
    /// share of its arena ([`RESERVE_SHARE`]).
    fn low(&self, horizon: u64) -> u64 {
        let share = self.arena_bytes / RESERVE_SHARE / self.block_bytes.max(1);
        self.step.saturating_mul(horizon).min(share / 2)
    }
}

impl Scheduler {
    /// Keeps each group's page reserve after a step is formed: per context class, the blocks the
    /// allocator places now without a move (`Allocator::room`) and the evicted blocks on their
    /// way back, against the low watermark of the blocks the steps in flight and the next one
    /// may place (one step's bound times the group's queue depth plus one). Below it, the
    /// blocks no request holds that were released longest ago are evicted to twice the low
    /// watermark, in one batch: one machine pass and one `Evict` for the batch.
    ///
    /// An allocator that does not count room is read by the free bytes of its arena. A step whose
    /// arenas hold well over every class's high watermark in free bytes asks nothing, so the
    /// allocator is crossed into only once the cache runs near full.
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
        let horizon = u64::try_from(group.config.queue_depth.max(1)).unwrap_or(1) + 1;
        let classes = self.class_rooms(index);
        if classes.is_empty() {
            return;
        }

        // Nothing to ask while each arena's free bytes cover twice every class's high watermark
        // there: no size can lack room then, whatever the allocator's runs.
        let mut high_bytes: HashMap<u32, u64> = HashMap::new();
        for class in &classes {
            let high = class.low(horizon).saturating_mul(2);
            *high_bytes.entry(class.arena).or_default() += high.saturating_mul(class.block_bytes);
        }
        let near_full = high_bytes.iter().any(|(&arena, &high)| {
            let (held, size) = self.allocator.usage(arena);
            size.saturating_sub(held) < high.saturating_mul(2)
        });
        if !near_full {
            return;
        }

        // The allocator's room for every page size of every class, counted to the high
        // watermark's pages.
        let mut sizes: Vec<Room> = Vec::new();
        for class in &classes {
            let high = class.low(horizon).saturating_mul(2);
            for &((bytes, align), count) in &class.pages {
                let enough = high.saturating_mul(count);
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

        let mut evict: Vec<(u8, usize)> = Vec::new();
        for class in &classes {
            let low = class.low(horizon);
            if low == 0 {
                continue;
            }
            let room = match &counted {
                // A block needs each of its page sizes: its room is the scarcest of them.
                Some(counted) => class
                    .pages
                    .iter()
                    .map(|&((bytes, align), count)| {
                        let at = sizes.iter().position(|size| {
                            (size.arena, size.bytes, size.align) == (class.arena, bytes, align)
                        });
                        at.and_then(|at| counted.get(at)).copied().unwrap_or(0) / count.max(1)
                    })
                    .min()
                    .unwrap_or(0),
                None => {
                    let (held, size) = self.allocator.usage(class.arena);
                    size.saturating_sub(held) / class.block_bytes.max(1)
                }
            };
            let returning = self.reserve.returning((index, class.class), completed) as u64;
            let available = room.saturating_add(returning);
            if available < low {
                let wanted = low.saturating_mul(2).saturating_sub(available);
                evict.push((class.class, usize::try_from(wanted).unwrap_or(usize::MAX)));
            }
        }
        if evict.is_empty() {
            return;
        }

        // The oldest released blocks no request of the group holds, offered to the machine in
        // one pass: each is granted, as nothing holds it.
        let contexts = self.serving.contexts();
        let holders = |key: &Key| contexts.holder_count(index, &evoserve_core::key::Key(key.0));
        // Each class's least recently used unheld block: a class gives way only blocks the
        // cache as a whole gives way first. Its blocks used after another class's oldest one in
        // the same arena stay; the rest of its lack falls short and is relieved as without a
        // reserve, where the schedule's shortage policy frees the arena's bytes and the
        // allocator moves pages to place the class's own (an arena whose classes keep pages of
        // different sizes in separate runs makes one class's room from another's only so).
        let oldest: Vec<(u8, u32, Option<Instant>)> = classes
            .iter()
            .map(|class| {
                let used = self.blocks.oldest_use(class.class, holders);
                (class.class, class.arena, used)
            })
            .collect();
        let mut victims: Vec<(u8, Vec<usize>)> = Vec::new();
        for (class, wanted) in evict {
            let arena = classes
                .iter()
                .find(|known| known.class == class)
                .map(|known| known.arena);
            let bound = oldest
                .iter()
                .filter(|&&(other, at, _)| other != class && Some(at) == arena)
                .filter_map(|&(_, _, used)| used)
                .min();
            let candidates = self.blocks.oldest_unheld(class, wanted, holders);
            // Superseded decode checkpoints lead the order and give way first whatever their age.
            let blocks = candidates
                .into_iter()
                .take_while(|&(block, used)| {
                    self.blocks.is_superseded(block) || bound.is_none_or(|bound| used <= bound)
                })
                .map(|(block, _)| block)
                .collect();
            victims.push((class, blocks));
        }
        for (class, blocks) in victims {
            if blocks.is_empty() {
                continue;
            }
            let granted = self.granted;
            for &block in &blocks {
                self.take(Input::Reclaim { block });
            }
            self.perform();
            let evicted = usize::try_from(self.granted - granted).unwrap_or(usize::MAX);
            tracing::debug!(
                group = index,
                class,
                offered = blocks.len(),
                evicted,
                "the page reserve evicted released blocks"
            );
            self.reserve
                .pending
                .entry((index, class))
                .or_default()
                .push((completed, evicted));
        }
    }

    /// The context classes group `index` places pages of, with their page sizes, arena, block
    /// bytes and the blocks one step may place.
    fn class_rooms(&self, index: usize) -> Vec<ClassRoom> {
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
                let step = self.step_blocks(index, class) as u64;
                let (_, arena_bytes) = self.allocator.usage(arena);
                (step > 0 && !pages.is_empty()).then_some(ClassRoom {
                    class,
                    pages,
                    arena,
                    block_bytes,
                    step,
                    arena_bytes,
                })
            })
            .collect()
    }
}

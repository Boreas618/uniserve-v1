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
//! placed before its evictions return take ([`Scheduler::refill`]'s low watermark), and refills
//! to it by evicting the blocks no request holds that were released longest ago. It decides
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

/// One context class's room on a group, in blocks.
struct ClassRoom {
    class: u8,
    /// The pages of one block of the class, by (bytes, alignment), and how many of each.
    pages: Vec<((u64, u64), u64)>,
    arena: u32,
    block_bytes: u64,
    /// The low watermark: the blocks the steps placed before the refill's evictions return may
    /// place ([`Scheduler::steps_blocks`] of the refill's horizon).
    low: u64,
}

impl Scheduler {
    /// Keeps each group's page reserve after a step is formed: per context class, the blocks the
    /// allocator places now without a move (`Allocator::room`) and the evicted blocks on their
    /// way back, against the low watermark, the blocks the steps formed before this refill's
    /// evictions return may place: the next steps of the group, as many as its queue depth and
    /// one more ([`Scheduler::steps_blocks`]). Below it, the blocks no request holds that were
    /// released longest ago are evicted to the watermark, in one batch: one machine pass and one
    /// `Evict` for the batch.
    ///
    /// The refill is the earliest point at which an eviction reaches the pool ahead of the
    /// `Grow`s it makes room for. The queue pair holds every `Evict` behind the releases still
    /// being stamped (`Pair::submit`), whose stamps return only with the executor's next
    /// submission, so that a block a request just gave up is evicted rather than refused as
    /// still held. An eviction issued when a step's `Grow`s are formed would reach the pool
    /// after them and could not serve that step. The watermark therefore covers every step
    /// placed before the refill's evictions return, and a step falls short only in a true
    /// overload, or where a class needs another class's bytes, which the shortage's relief
    /// decides (`Scheduler::relieve`).
    ///
    /// An allocator that does not count room is read by the free bytes of its arena. A step whose
    /// arenas hold four times every class's watermark in free bytes asks nothing, so the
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
        let horizon = group.config.queue_depth.max(1) + 1;
        let classes = self.class_rooms(index, horizon);
        if classes.is_empty() {
            return;
        }

        // Nothing to ask while each arena's free bytes cover four times every class's watermark
        // there: the free bytes then hold the watermark's pages whatever the allocator's runs.
        let mut low_bytes: HashMap<u32, u64> = HashMap::new();
        for class in &classes {
            *low_bytes.entry(class.arena).or_default() +=
                class.low.saturating_mul(class.block_bytes);
        }
        let near_full = low_bytes.iter().any(|(&arena, &low)| {
            let (held, size) = self.allocator.usage(arena);
            size.saturating_sub(held) < low.saturating_mul(4)
        });
        if !near_full {
            return;
        }

        // The allocator's room for every page size of every class, counted to the watermark's
        // pages.
        let mut sizes: Vec<Room> = Vec::new();
        for class in &classes {
            for &((bytes, align), count) in &class.pages {
                let enough = class.low.saturating_mul(count);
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
            let low = class.low;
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
                let wanted = low - available;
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
    /// bytes and the blocks the next `horizon` steps may place.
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
                let low = self.steps_blocks(index, class, horizon) as u64;
                (low > 0 && !pages.is_empty()).then_some(ClassRoom {
                    class,
                    pages,
                    arena,
                    block_bytes,
                    low,
                })
            })
            .collect()
    }
}

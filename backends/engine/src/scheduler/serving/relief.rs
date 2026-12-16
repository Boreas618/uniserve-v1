//! Capacity calculations, shortage relief, preemption, and readmission (`Scheduler::relieve`,
//! `preempt`, `readmit`).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use hlse::allocator::Vacancy;
use hlse::request::Request as View;
use hlse::schedule::{Block, BlockId, Shortage};
use hlse_core::Machine as _;
use hlse_core::serving::{
    ArenaRole, Input, ReliefCandidate, ShortageContext, cache_role_reclaimable,
    plan_shortage_relief, reclaim_unheld_after_preempt_allowed,
};
use proto::request::{FinishReason, RequestId};
use storage::runtime;

use super::super::Scheduler;
use super::Loading;
use super::reserve::Places;

/// One page size of a shortage's record (`Scheduler::record_shortage`): its arena and page
/// bytes, the step's pages and those with the next step's beside them, the built-in
/// allocator's vacancy for it, and the pages the allocator places now and after its moves.
struct ShortSize<'a> {
    arena: u32,
    bytes: u64,
    step: u64,
    wanted: u64,
    /// `None` while a deployment's allocator serves, which is never asked, or when the
    /// built-in one does not answer: the record then leaves the field out.
    vacancy: Option<&'a Vacancy>,
    now: u64,
    after_moves: u64,
}

impl std::fmt::Debug for ShortSize<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut size = f.debug_struct("ShortSize");
        size.field("arena", &self.arena)
            .field("bytes", &self.bytes)
            .field("step", &self.step)
            .field("wanted", &self.wanted);

        // A vacancy nobody stated is left out rather than written as absent.
        if let Some(vacancy) = self.vacancy {
            size.field("cells", &vacancy.cells)
                .field("closing", &vacancy.closing)
                .field("span", &vacancy.span)
                .field("slots", &vacancy.slots);
        }

        size.field("now", &self.now)
            .field("after_moves", &self.after_moves)
            .finish()
    }
}

/// Collected candidate cache blocks and their per-size page footprints for one shortage wave.
struct ReliefBlocks {
    entries: Vec<(usize, Block)>,
    pages: HashMap<usize, Places>,
}

/// Borrowed inputs for applying a shortage wave's schedule-chosen victims.
struct ReliefApply<'a> {
    lack: &'a Places,
    target: &'a Places,
    loads: &'a HashMap<RequestId, (Places, bool)>,
    lent: &'a [(RequestId, Places)],
    ids: &'a [usize],
    block_pages: &'a HashMap<usize, Places>,
}

/// The bytes [`Scheduler::holds_alone`] describes each arena at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::scheduler) enum Extent {
    /// What the arena reaches through its growth outstanding ([`Scheduler::reach`]).
    Reach,
    /// What it reaches, or the bytes its region is numbered to when that is more, as a promoted
    /// target's arena grows into its predecessor's memory.
    Numbered,
    /// What it holds now, jointly across a dual arena's halves.
    Now,
}

impl Scheduler {
    /// The positions a request can take on group `index`: the longest context whose pages, as
    /// [`Scheduler::needs`] counts them for a request that writes the cache, fit in every arena of
    /// the group within that arena's room: the bytes no allocation holds there, and those of the
    /// published blocks of the group no running request holds, which a shortage reclaims before
    /// any request gives way ([`Scheduler::relieve`]). Every context of the request takes its
    /// pages, so the arena that fills first bounds the positions, whichever context's pages lie
    /// there. What `pick` is lent as each group's free positions on every step, and what the
    /// scheduler's report states the leader can route there.
    ///
    /// In closed form, with no allocation: in an arena, a request of `n` blocks needs the fixed
    /// pages of its overwritten contexts plus, per appended context, its block's bytes times
    /// `n`, or times its window's blocks once `n` passes them. That is a nondecreasing
    /// piecewise-linear function of `n`, inverted segment by segment between the windows' ends;
    /// the positions are the fewest blocks over the arenas times the block's positions.
    pub(in crate::scheduler) fn room_positions(
        &self,
        index: usize,
    ) -> Result<u32, super::super::Error> {
        let Some(group) = self.groups.get(index) else {
            return Ok(0);
        };
        let block = self.arenas.block_size.max(1);

        // Blocks fewer than this many fit in every arena visited so far; `u64::MAX` for no bound.
        let mut blocks = u64::MAX;
        for (first, &class) in self.arenas.contexts.iter().enumerate() {
            let Some((arena, ..)) = self.context_pages(group, first, class) else {
                continue;
            };

            // Visit each arena once, at the first context whose pages lie in it.
            let seen = self.arenas.contexts[..first]
                .iter()
                .enumerate()
                .any(|(context, &class)| {
                    self.context_pages(group, context, class)
                        .is_some_and(|(earlier, ..)| earlier == arena)
                });
            if seen {
                continue;
            }

            blocks = blocks.min(self.arena_blocks(index, group, arena)?);
            if blocks == 0 {
                return Ok(0);
            }
        }

        if blocks == u64::MAX {
            return Ok(u32::MAX);
        }
        Ok(u32::try_from(blocks.saturating_mul(block as u64)).unwrap_or(u32::MAX))
    }

    /// The most blocks of every context a request writing the cache can take in `arena` of
    /// `group` (index `index`) within the arena's room; `u64::MAX` when its needs stop growing
    /// within the room (every appended context there is windowed, or none is), and 0 when the
    /// fixed pages alone do not fit.
    ///
    /// Computes both the allocator's exact slot-level bound (via `Allocator::room_readonly`,
    /// respecting slab geometry, alignment, and fragmentation) and the joint arena byte bound
    /// (preventing uncarved shared slabs from being double-counted across distinct page sizes),
    /// returning their minimum so admission capacity always agrees with `Allocator::room`.
    fn arena_blocks(
        &self,
        index: usize,
        group: &super::super::WorkerGroup,
        arena: u32,
    ) -> Result<u64, super::super::Error> {
        // 1. Joint byte-level capacity bound across `[rw, ro]` + unmapped free pool + unheld blocks
        //    (ensures distinct page sizes sharing uncarved slabs are never double-counted).
        let (held, size) = self.joint_usage(arena)?;
        let mut room = size.saturating_sub(held);
        let mut fixed: u64 = 0;
        let mut size_shapes: Vec<(u64, u64)> = Vec::new();
        for (context, &class) in self.arenas.contexts.iter().enumerate() {
            let Some((at, bytes, pages, _)) = self.context_pages(group, context, class) else {
                continue;
            };
            if at != arena {
                continue;
            }
            let unheld = self.evictable_unheld_named_count(index, context) as u64;
            room = room.saturating_add(unheld.saturating_mul(bytes));
            fixed = fixed.saturating_add(pages.saturating_mul(bytes));
            if let Some(shape) = self.arenas.layout_classes.get(usize::from(class)) {
                for &(page_bytes, align) in &shape.pages {
                    if page_bytes > 0 && !size_shapes.contains(&(page_bytes, align)) {
                        size_shapes.push((page_bytes, align));
                    }
                }
            }
        }
        if fixed > room {
            return Ok(0);
        }

        // Walk the segments between the appended contexts' window ends: on each, the need grows
        // by the bytes of every appended context still growing per block.
        let (mut reached, mut need) = (0u64, fixed);
        let joint_byte_blocks = loop {
            let (mut slope, mut next) = (0u64, u64::MAX);
            for (context, &class) in self.arenas.contexts.iter().enumerate() {
                let Some((at, bytes, _, most)) = self.context_pages(group, context, class) else {
                    continue;
                };
                if at != arena || most <= reached {
                    continue;
                }
                slope = slope.saturating_add(bytes);
                next = next.min(most);
            }
            if slope == 0 {
                break u64::MAX;
            }

            let left = room - need;
            let span = next - reached;
            if next != u64::MAX && slope.checked_mul(span).is_some_and(|grow| grow <= left) {
                need += slope * span;
                reached = next;
                continue;
            }
            break reached.saturating_add(left / slope);
        };

        // 2. Allocator slot-level bound per `(page_bytes, align)` so fragmented slabs never report
        //    phantom capacity that `Allocator::room` cannot actually place.
        //
        //    Query each distinct `(page_bytes, align)` in its own `room_readonly` call: inside a
        //    single `room_readonly` call, multiple rooms on the same `arena` share `Promised` free
        //    cells serially, so passing `enough: u64::MAX` for multiple page shapes on a shared
        //    hybrid arena (e.g. KV + recurrent state) would let the first shape claim every free
        //    cell and starve later shapes to 0. Joint byte conservation across all shapes is
        //    already bounded by `joint_byte_blocks` above.
        if size_shapes.is_empty() {
            return Ok(joint_byte_blocks);
        }
        let dual_ro = self
            .dual_pair(arena)
            .filter(|&(rw, _)| rw == arena)
            .map(|(_, ro)| ro);
        let free_pool = match dual_ro {
            Some(ro) => self.free_pool_bytes(arena, ro)?,
            None => 0,
        };
        let mut slot_blocks = joint_byte_blocks;
        let mut rooms = Vec::with_capacity(1 + usize::from(dual_ro.is_some()));
        for &(page_bytes, align) in &size_shapes {
            rooms.clear();
            rooms.push(hlse::allocator::Room {
                arena,
                bytes: page_bytes,
                align,
                enough: u64::MAX,
            });
            if let Some(ro) = dual_ro {
                rooms.push(hlse::allocator::Room {
                    arena: ro,
                    bytes: page_bytes,
                    align,
                    enough: u64::MAX,
                });
            }
            let Some(fits) = self.allocator.room_readonly(&rooms) else {
                return Ok(joint_byte_blocks);
            };
            let mut avail = fits[0].after_moves;
            if dual_ro.is_some() {
                avail = avail
                    .saturating_add(fits[1].after_moves)
                    .saturating_add(free_pool / page_bytes.max(1));
            }
            let mut fixed_slots = 0u64;
            for (context, &class) in self.arenas.contexts.iter().enumerate() {
                let Some((at, _, fixed_blocks, _)) = self.context_pages(group, context, class)
                else {
                    continue;
                };
                if at != arena {
                    continue;
                }
                let per_block =
                    self.arenas
                        .layout_classes
                        .get(usize::from(class))
                        .map_or(0u64, |shape| {
                            shape
                                .pages
                                .iter()
                                .filter(|&&(b, a)| b == page_bytes && a == align)
                                .count() as u64
                        });
                if per_block == 0 {
                    continue;
                }
                let unheld = self.evictable_unheld_named_count(index, context) as u64;
                avail = avail.saturating_add(unheld.saturating_mul(per_block));
                fixed_slots = fixed_slots.saturating_add(fixed_blocks.saturating_mul(per_block));
            }
            if fixed_slots > avail {
                return Ok(0);
            }
            let (mut s_reached, mut s_need) = (0u64, fixed_slots);
            let per_size_blocks = loop {
                let (mut slope, mut next) = (0u64, u64::MAX);
                for (context, &class) in self.arenas.contexts.iter().enumerate() {
                    let Some((at, _, _, most)) = self.context_pages(group, context, class) else {
                        continue;
                    };
                    if at != arena || most <= s_reached {
                        continue;
                    }
                    let per_block =
                        self.arenas
                            .layout_classes
                            .get(usize::from(class))
                            .map_or(0u64, |shape| {
                                shape
                                    .pages
                                    .iter()
                                    .filter(|&&(b, a)| b == page_bytes && a == align)
                                    .count() as u64
                            });
                    if per_block == 0 {
                        continue;
                    }
                    slope = slope.saturating_add(per_block);
                    next = next.min(most);
                }
                if slope == 0 {
                    break u64::MAX;
                }
                let left = avail - s_need;
                let span = next - s_reached;
                if next != u64::MAX && slope.checked_mul(span).is_some_and(|grow| grow <= left) {
                    s_need += slope * span;
                    s_reached = next;
                    continue;
                }
                break s_reached.saturating_add(left / slope);
            };
            slot_blocks = slot_blocks.min(per_size_blocks);
            if slot_blocks == 0 {
                return Ok(0);
            }
        }
        Ok(slot_blocks)
    }

    /// Authoritative fixed and maximum appended block bounds `(fixed, max_appended)` for `context`
    /// of class `class` on `group`, parameterized by whether the request `writes` the prefix cache.
    fn context_block_bounds(
        &self,
        group: &super::super::WorkerGroup,
        context: usize,
        class: u8,
        writes: bool,
    ) -> Option<(u64, u64)> {
        let shape = self.arenas.layout_classes.get(usize::from(class))?;
        let block = self.arenas.block_size.max(1);
        let bounds = match shape.context {
            Some(runtime::Context::Appended { .. }) => {
                let window = self.arenas.windows.get(context).copied().unwrap_or(0);
                if window == 0 {
                    (0, u64::MAX)
                } else {
                    (0, (window.div_ceil(block) + 1) as u64)
                }
            }
            Some(runtime::Context::Overwritten) if writes => {
                (2 + group.capacity.call_window as u64, 0)
            }
            Some(runtime::Context::Overwritten) => (2, 0),
            None => (0, 0),
        };
        Some(bounds)
    }

    /// Where context `context` (of class `class`) of a request on `group` keeps its pages and how
    /// many it takes, as [`Scheduler::needs`] counts them for a request that writes the cache:
    /// `(arena, bytes of one block, blocks taken whatever the length, most blocks it grows to)`.
    fn context_pages(
        &self,
        group: &super::super::WorkerGroup,
        context: usize,
        class: u8,
    ) -> Option<(u32, u64, u64, u64)> {
        let &region = group.regions(class).first()?;
        let bytes = self.class_block_bytes(class);
        let (fixed, most) = self.context_block_bounds(group, context, class, true)?;
        Some((self.arena(region), bytes, fixed, most))
    }

    /// The loads under way into requests of group `index`.
    pub(super) fn loading_in(&self, index: usize) -> impl Iterator<Item = &Loading> {
        self.tier
            .loading
            .iter()
            .filter(move |loading| self.requests.homes.get(&loading.load.request()) == Some(&index))
    }

    /// The blocks of `loading` whose pages the pool placed, in its deepest class: those loaded
    /// into the owner's pages and those whose copy is under way. Every appended context's
    /// blocks cover the same positions.
    fn load_placed(&self, loading: &Loading) -> usize {
        let copying: Vec<(u8, u32)> = self
            .tier
            .load_copies
            .values()
            .filter(|(_, owner, ..)| *owner == loading.owner)
            .map(|(_, _, class, at)| (*class, *at))
            .collect();
        let mut per_class: HashMap<u8, usize> = HashMap::new();
        for (index, (class, at, _, ok)) in loading.blocks.iter().enumerate() {
            let placed = match ok {
                Some(ok) => *ok && !loading.unfilled.contains(&index),
                None => copying.contains(&(*class, *at)),
            };
            if placed {
                *per_class.entry(*class).or_default() += 1;
            }
        }
        per_class.values().copied().max().unwrap_or(0)
    }

    /// The blocks of `loading` the pool has not placed, in its deepest class: what the load
    /// still lacks, those found short and those not answered yet alike.
    fn load_lacks(&self, loading: &Loading) -> usize {
        let mut per_class: HashMap<u8, usize> = HashMap::new();
        for (class, ..) in &loading.blocks {
            *per_class.entry(*class).or_default() += 1;
        }
        let blocks = per_class.values().copied().max().unwrap_or(0);
        blocks.saturating_sub(self.load_placed(loading))
    }

    /// The positions of waiting request `id`'s record: its prompt and the tokens it generated.
    pub(super) fn waiting_record(&self, id: RequestId) -> usize {
        let prompt = self.requests.get(&id).map_or(0, |entry| entry.prompt.len());
        self.record_len(id).max(prompt)
    }

    /// The positions of group `index` a waiting request may start into, a load or a preempted
    /// request's resumption: those free or held by published blocks no running request holds
    /// ([`Scheduler::room_positions`]), less those its running requests are still to take
    /// ([`Scheduler::promised`]) and those of the records of the requests loading there that
    /// their loads have not placed.
    pub(super) fn spare_positions(&self, index: usize) -> Result<usize, super::super::Error> {
        let block = self.arenas.block_size.max(1);
        let loading: usize = self
            .loading_in(index)
            .map(|loading| {
                let id = loading.load.request();
                self.waiting_record(id)
                    .saturating_sub(self.load_placed(loading).saturating_mul(block))
            })
            .sum();
        Ok((self.room_positions(index)? as usize)
            .saturating_sub(self.promised(index))
            .saturating_sub(loading))
    }

    /// The load of request `id` gives way to its group's shortage: its blocks the pool found no
    /// room for are not asked again, and once those in flight are answered every block it
    /// loaded is given back and the load waits to start again ([`Scheduler::withdraw_load`]).
    fn yield_load(&mut self, id: RequestId) {
        let Some(position) = self
            .tier
            .loading
            .iter()
            .position(|loading| loading.load.request() == id)
        else {
            return;
        };
        let loading = &mut self.tier.loading[position];
        let was_yielding = loading.yielding;
        loading.yielding = true;
        for index in std::mem::take(&mut loading.short) {
            if let Some(block) = loading.blocks.get_mut(index) {
                block.3 = Some(false);
            }
        }
        if !was_yielding {
            let keys: Vec<storage::Key> = self.tier.loading[position]
                .protected_keys
                .iter()
                .copied()
                .collect();
            self.unprotect_loading_keys(&keys);
        }
        if self.tier.loading[position]
            .blocks
            .iter()
            .all(|block| block.3.is_some())
        {
            self.finish_load(position);
        }
    }

    /// Request `id`'s reservation through `top` on group `index` found no room. A request whose
    /// contexts need more pages through `top` than the group's arenas reach
    /// ([`Scheduler::reach`]) can never be placed: one whose prompt does ends with an error, as a
    /// pool refuses pages past its size, and one whose decode outgrew the cache ends where it is
    /// full (`CacheCapacity`), as does a decoding request alone on its group that nothing gives
    /// way to while no growth is outstanding (with growth outstanding it waits for the room).
    /// Otherwise the schedule's `preempt`, lent the group's requests that can give way
    /// (`Serving::preemptible`) and the oldest released blocks no request holds (a window
    /// bounded by the relief's need, `Blocks::oldest_unheld`), names what gives way, in its order.
    ///
    /// Room is counted in places of each page size ([`Places`]): an allocator places a page only
    /// in a place of its own size, so the bytes a block of one size frees are no room for a page
    /// of another. The allocator is asked how many pages of each size the step places it holds
    /// room for now (`Allocator::room`); a size it holds room for lacks nothing, and a size it
    /// does not lacks the step's pages of it ([`Scheduler::step_lack`]). The room counted is the
    /// room now, not once the allocator's own moves ended: the step asks again at once, and a
    /// compaction moves at most two cells a `migrate`, behind the copies in flight, so room it
    /// makes arrives steps later; the relief frees places of the lacking size instead.
    ///
    /// What gives way is counted in the places it frees: a block the pages of its class, which
    /// its release returns as places of their own sizes (the slots of a run of the size, or the
    /// whole cell of a page that fills one), and a request the pages it holds. A block is offered
    /// to the machine (`Input::Reclaim`, granted when no request of the group holds it) only when
    /// it frees a place of a size still lacking, until the freed places cover the step's lack and
    /// any remaining scheduled unplaced batches on the group ([`Scheduler::scheduled_grow_places`]);
    /// a block holding only sizes that lack nothing is passed over, as its release would leave the
    /// step short. Blocks of other sizes reach a lacking size
    /// only through a compaction, which the allocator starts on its own for the sizes the room
    /// question found short. A request is preempted (`Input::Preempt`), giving every position it
    /// holds back, only while the lack itself is uncovered, and waits to be admitted again by a
    /// decision that names it, once its group has room ([`Scheduler::readmit`]).
    ///
    /// `answer` names what the pool answered the request's `Grow` with (`Shortage`, or a
    /// refusal for size), which the shortage's record states. `credited` is the places other
    /// requests of the group gave back by giving way while that `Grow` waited for its answer
    /// ([`Scheduler::credit_given_way`]): the pool answered without them, so they count as
    /// freed, and a lack they cover names no further victim (two requests short at once give up
    /// one of them, not both).
    pub(super) fn relieve(
        &mut self,
        id: RequestId,
        index: usize,
        top: usize,
        credited: Places,
        answer: &'static str,
    ) {
        // A request whose decode outgrew the whole cache ends where the cache is full: its next
        // step needs more pages than the group's arenas hold at all.
        let decoding = self
            .serving
            .view(id)
            .is_some_and(|view| view.computed >= view.prompt);
        let writes = self
            .requests
            .get(&id)
            .is_none_or(|entry| entry.binding.writes);

        // The step's pages per size: those its `Grow` places past what the request holds, of
        // every class, so a recurrent state's checkpoint page counts beside the appended blocks;
        // a load lacks the blocks the pool found no room for.
        let loading = self
            .tier
            .loading
            .iter()
            .find(|loading| loading.load.request() == id);
        let growing_step = loading.is_none();
        let step = match loading {
            Some(loading) => {
                let lacking = self.load_lacks(loading).max(1) as u64;
                self.block_places(index).times(lacking)
            }
            None => {
                let held = self.serving.view(id).map_or(0, |view| view.computed);
                // A request no step of which launched yet (`Entry::seen`) holds no live page.
                let starts = self
                    .requests
                    .get(&id)
                    .is_some_and(|entry| !entry.cursor.seen);
                self.step_lack(index, (held, top), (writes, starts))
            }
        };
        // The group owes these pages to the request until its next reservation is placed; no
        // preempted request resumes into them meanwhile ([`Scheduler::readmit`]).
        self.control
            .take(hlse_core::serving::ControlInput::SetLacked {
                request: id,
                places: step.to_page_places(),
            });
        // The step's pages plus the exact unplaced page demand of any other currently scheduled
        // batches on this group, and the room the allocator holds for them now and once its moves
        // ended, each counted up to them.
        let mut wanted = step.clone();
        wanted.add_all(&self.scheduled_grow_places(index), 1);
        let Some((room, after_moves)) = self.ask_room(&wanted) else {
            return;
        };
        let sizes: Vec<(u32, u64, u64)> = wanted.iter().map(|(&size, _)| size).collect();
        let vacancy = self.allocator.vacancy(&sizes);
        self.record_shortage(
            id,
            (index, top),
            answer,
            (&step, &wanted),
            (&room, &after_moves, vacancy.as_deref()),
        );

        // A context no arena of the group could ever hold, even alone at the bytes it reaches:
        // a decoding request ends where the cache is full, a prompt is refused for size.
        let holds = match self.holds_alone(index, top, writes, Extent::Reach) {
            Ok(v) => v,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        if !holds {
            if decoding {
                self.end_at_capacity(id);
            } else {
                self.refuse(
                    id,
                    format!(
                        "the arenas of worker group {index} cannot hold the pages of a \
                         {top}-position context at the bytes they reach: {:?}",
                        runtime::Cause::Size
                    ),
                );
                self.perform();
            }
            return;
        }

        // What the step lacks: its pages of each size the room cannot place. What the relief
        // evicts of the cached blocks no request holds: of each size the room cannot place
        // with one more step's pages beside the step's, those pages, so that the steps after it
        // place their pages without a shortage of their own. Running requests give way for the
        // lack alone.
        let lack = step.short_of(&room);
        let target = wanted.short_of(&room);

        // In dual-arena mode (`[rw, ro]`), request expansion from the shared free pool or donor
        // arena whenever `rw` runs short of the target pages before preempting running requests.
        if let Err(error) = self.expand_dual_mutable_for_shortage(index, &target) {
            self.fail(error);
            return;
        }
        // Flush any parked cross-arena publish backlog (`kv_rw -> kv_ro`) occupying `rw` so
        // `BufferPool::retry_unpublished(ro)` can vacate `rw` even if `ro` is full or pinned.
        let mut drained_ro = Vec::new();
        for (arena, _) in target.bytes() {
            if let Some((rw, ro)) = self.dual_pair(arena)
                && arena == rw
                && !drained_ro.contains(&ro)
                && self.arenas.parked_publishes.has_from_rw(rw, ro)
            {
                drained_ro.push(ro);
                self.drain_parked_publishes(ro);
            }
        }

        // While this epoch takes requests over from a leaving epoch, the bytes a growing step
        // lacks are held by the leaving epoch: the step asks for exactly what its arenas lack
        // with the group's other scheduled steps and the imports in flight, and waits for the
        // answer, which wakes it. The group's pre-copy holders stay, as each holds what a
        // continuation imports. An expansion's completion or cancellation wakes the step alike,
        // so it waits for one under way rather than reclaim holders the continuations use.
        if growing_step && !lack.is_empty() {
            let demanding = self.succeeding() && {
                let needs = wanted.bytes();
                let in_flight = self.in_flight_import_needs();
                let shortage = lack.bytes();
                self.demand_room(&needs, &in_flight, Some(&shortage))
            };
            let expanding = lack
                .bytes()
                .into_iter()
                .any(|(arena, _)| self.arenas.is_pair_expanding(arena))
                && self.handoff.imports.values().any(|entry| {
                    entry.home == index && entry.is_precopy() && !entry.held.is_empty()
                });
            if demanding || expanding {
                self.take(Input::DeferShortage { request: id });
                self.perform();
                return;
            }
        }

        // The group's loads under way: each request loading there, the places its placed pages
        // hold and whether it gives way already ([`Scheduler::yield_load`]).
        let block_places = self.block_places(index);
        let loads: HashMap<RequestId, (Places, bool)> = self
            .loading_in(index)
            .map(|loading| {
                let request = loading.load.request();
                let placed = block_places.times(self.load_placed(loading) as u64);
                (request, (placed, loading.yielding))
            })
            .collect();
        let oversized_prompts = match self.oversized_prefills_in(index) {
            Ok(set) => set,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        // The places a running request's pages hold across committed and placed in-flight steps.
        let held_places = |request: RequestId| {
            let held_pos = self
                .serving
                .view(request)
                .map_or(0, |view| view.computed.saturating_add(view.in_flight));
            let writes = self
                .requests
                .get(&request)
                .is_none_or(|entry| entry.binding.writes);
            self.needs_places(index, held_pos, writes)
                .unwrap_or_default()
        };
        // The requests already giving way free their pages once their steps end, and the loads
        // giving way once their copies in flight end: the request waits for them rather than
        // take more victims than its step lacks.
        let mut freed = credited;
        for request in self.all_yielding() {
            if self.requests.homes.get(&request) == Some(&index) {
                freed.add_all(&held_places(request), 1);
            }
        }
        for (placed, _) in loads.values().filter(|(_, yielding)| *yielding) {
            freed.add_all(placed, 1);
        }
        let demoting = self.in_flight_eviction_demote_places_for_group(index);
        if !demoting.is_empty() {
            freed.add_all(&demoting, 1);
        }
        if freed.covers(&lack) {
            self.adjust_credited(index, id, &Places::default(), &lack);
            return;
        }
        let preempted = self.serving.preempted();
        let alone = !self.requests.homes.iter().any(|(&request, &home)| {
            home == index && request != id && !preempted.contains(&request)
        });
        let growing = self.below_reach(index);
        let is_continuation = |req: RequestId| {
            self.requests
                .get(&req)
                .is_some_and(|entry| entry.input.lend.is_some())
        };
        // Only signal `import_deadlock` when group `index` has a pending handoff/move import
        // actually parked waiting for room (`shortage_wait` or unsubmitted) and no in-flight
        // dual-arena expansion is already growing its target arena. A normal already-submitted
        // `LocalCopy` in flight is not deadlocked and must not trip `yield_fresh_for_imports` to
        // self-preempt local running decode requests while `kv_rw` expands.
        let import_deadlock = self.handoff.imports.values().any(|pending| {
            pending.home == index
                && pending.transfer().is_some_and(|transfer| {
                    (transfer.shortage_wait || transfer.submitted_at.is_none())
                        && !transfer
                            .needs
                            .keys()
                            .any(|&arena| self.arenas.is_pair_expanding(arena))
                })
        });

        // Classify the shortage arena role (`Mutable` unless every lacking page targets `ro`) and
        // each context class's authoritative cached-block arena role.
        let shortage_only_immutable = !target.is_empty()
            && target
                .bytes()
                .into_iter()
                .all(|(arena, _)| self.dual_pair(arena).is_some_and(|(_, ro)| arena == ro));
        let shortage_role = if shortage_only_immutable {
            ArenaRole::Immutable
        } else {
            ArenaRole::Mutable
        };
        let class_cache_roles = match self.group_class_cache_roles(index) {
            Ok(roles) => roles,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let group_cache_role = if class_cache_roles
            .values()
            .any(|&role| role == ArenaRole::Immutable)
        {
            ArenaRole::Immutable
        } else {
            ArenaRole::Mutable
        };

        let (candidates, mut candidate_places) =
            self.collect_relief_victims(index, &loads, &oversized_prompts, held_places);
        let plan = plan_shortage_relief(&ShortageContext {
            short_req: id,
            short_is_continuation: is_continuation(id),
            shortage_role,
            cache_role: group_cache_role,
            candidates: &candidates,
            growing,
            import_deadlock,
            alone,
            returning: self.returning_for_group(index),
        });
        let mut lent: Vec<(RequestId, Places)> = plan
            .victims
            .into_iter()
            .filter_map(|req| candidate_places.remove(&req).map(|places| (req, places)))
            .collect();
        lent.sort_unstable_by_key(|(request, _)| request.0);

        let ReliefBlocks {
            entries: blocks,
            pages: block_pages,
        } = match self.collect_relief_blocks(index, shortage_role, &class_cache_roles, &target) {
            Ok(collected) => collected,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        // Nothing gives way. With growth outstanding the request waits for the room it brings.
        // Otherwise a request alone on its group has the whole cache, and what it lacks is held
        // outside it (another epoch's memory, which no growth is coming from): a decoding one
        // ends where the cache is full, and a prompt is refused for size, rather than wait for
        // room nothing will free.
        if lent.is_empty() && blocks.is_empty() {
            // `step` is the incremental page set beyond what `id` already holds (`0` for an
            // unstarted prompt, `computed..top` for an active decode). Checking `room_holds(&step)`
            // verifies whether each target arena itself can place `step` (without double-counting
            // `id`'s own held pages and without pooling a dual-arena partner `kv_ro` or unmapped
            // `free_pool` segments, whose expansion is already tracked by `group_room_pending`).
            // Using `group_room_pending(index)` here — the exact same predicate passed to
            // `Input::ResolveShortageStall` — guarantees an alone request never parks in
            // `DeferShortage` unless an asynchronous room transition will keep it parked and wake
            // it deterministically.
            let free_holds = self.room_holds(&step);
            if alone && !self.group_room_pending(index) && !free_holds {
                if decoding {
                    self.end_at_capacity(id);
                } else {
                    self.refuse(
                        id,
                        format!(
                            "the arenas of worker group {index} hold no room for a \
                             {top}-position context, nothing gives way and no growth is \
                             outstanding: {:?}",
                            runtime::Cause::Size
                        ),
                    );
                    self.perform();
                }
            } else {
                self.take(Input::DeferShortage { request: id });
                self.perform();
            }
            return;
        }

        let views = lent
            .iter()
            .map(|(request, _)| View::new(*request, Some(index)))
            .collect();
        let (ids, lent_blocks): (Vec<usize>, Vec<Block>) = blocks.into_iter().unzip();
        self.sync_schedule_inputs();
        let positions = u32::try_from(top).unwrap_or(u32::MAX);
        let victims =
            match self
                .schedule
                .preempt(views, lent_blocks, Shortage::new(index, positions))
            {
                Ok(victims) => victims,
                Err(fault) => return self.schedule_failed(fault),
            };
        self.control
            .take(hlse_core::serving::ControlInput::RecordShortage { group: index });

        self.apply_relief_victims(
            index,
            id,
            (top, decoding, alone),
            &mut freed,
            ReliefApply {
                lack: &lack,
                target: &target,
                loads: &loads,
                lent: &lent,
                ids: &ids,
                block_pages: &block_pages,
            },
            victims,
        );
    }

    /// Authoritative cache arena role for context `class` on group `index`: `Immutable` when the
    /// class uses a dual-arena `[rw, ro]` pair whose immutable half exists or can grow from the
    /// free pool and `rw` holds no unheld cached blocks; `Mutable` otherwise.
    fn class_cache_role(&self, index: usize, class: u8) -> Result<ArenaRole, super::super::Error> {
        let Some(region) = self
            .groups
            .get(index)
            .and_then(|group| group.regions(class).first().copied())
        else {
            return Ok(ArenaRole::Mutable);
        };
        let primary = self.arena(region);
        let Some((rw, ro)) = self.dual_pair(primary).filter(|&(rw, _)| primary == rw) else {
            return Ok(ArenaRole::Mutable);
        };
        let free_pool = self.free_pool_bytes(rw, ro)?;
        let holds_unheld = self.dual_mutable_holds_unheld_cache(index, rw, ro)?;
        if (free_pool > 0 || self.allocator.bytes(ro) > 0) && !holds_unheld {
            Ok(ArenaRole::Immutable)
        } else {
            Ok(ArenaRole::Mutable)
        }
    }

    /// Computes [`Self::class_cache_role`] for every context class of group `index`.
    fn group_class_cache_roles(
        &self,
        index: usize,
    ) -> Result<HashMap<u8, ArenaRole>, super::super::Error> {
        let mut roles = HashMap::new();
        for &class in &self.arenas.contexts {
            if let std::collections::hash_map::Entry::Vacant(slot) = roles.entry(class) {
                slot.insert(self.class_cache_role(index, class)?);
            }
        }
        Ok(roles)
    }

    /// Requests dual-arena `rw` expansion from the shared free pool, donor `ro`, or epoch-private
    /// quota whenever a shortage targets a mutable half of a dual-arena pair.
    pub(in crate::scheduler) fn expand_dual_mutable_for_shortage(
        &mut self,
        index: usize,
        target: &Places,
    ) -> Result<(), super::super::Error> {
        let unheld_bytes: u64 = self
            .arenas
            .contexts
            .iter()
            .enumerate()
            .filter_map(|(ctx, &class)| {
                let count = self.evictable_unheld_named_count(index, ctx) as u64;
                let bytes = self.class_block_bytes(class);
                (bytes > 0).then_some(count.saturating_mul(bytes))
            })
            .fold(0, u64::saturating_add);
        for (arena, bytes) in target.bytes() {
            if let Some((rw, ro)) = self.dual_pair(arena)
                && arena == rw
            {
                let (ro_held, ro_size) = self.allocator.usage(ro);
                let ro_reclaimable = ro_size.saturating_sub(ro_held).saturating_add(unheld_bytes);
                if self.can_grow_dual_mutable(rw, ro, ro_size > 0 && ro_reclaimable > 0)? {
                    let target_bytes = self.places_deficit_bytes(rw, target).max(bytes);
                    let returning_rw = self.dual_rw_returning(rw);
                    let lack_bytes = self.dual_rw_expand_bytes(rw, target_bytes, &returning_rw);
                    self.expand_arena(rw, lack_bytes);
                }
            }
        }
        Ok(())
    }

    /// Prefilling requests on group `index` whose prompt its arenas do not hold even alone at the
    /// bytes currently mapped.
    fn oversized_prefills_in(
        &mut self,
        index: usize,
    ) -> Result<HashSet<RequestId>, super::super::Error> {
        let prefilling: Vec<(RequestId, usize, bool)> = self
            .requests
            .homes
            .iter()
            .filter(|&(_, &home)| home == index)
            .filter_map(|(&request, _)| {
                let view = self.serving.view(request)?;
                let writes = self
                    .requests
                    .get(&request)
                    .is_none_or(|entry| entry.binding.writes);
                (view.computed < view.prompt).then_some((request, view.prompt, writes))
            })
            .collect();
        let mut oversized = HashSet::new();
        for (request, prompt, writes) in prefilling {
            if !self.holds_alone(index, prompt, writes, Extent::Now)? {
                oversized.insert(request);
            }
        }
        Ok(oversized)
    }

    /// Gathers active running requests and active host loads on group `index` as preemption
    /// candidates for `core::serving::plan_shortage_relief`.
    fn collect_relief_victims(
        &self,
        index: usize,
        loads: &HashMap<RequestId, (Places, bool)>,
        oversized_prompts: &HashSet<RequestId>,
        held_places: impl Fn(RequestId) -> Places,
    ) -> (Vec<ReliefCandidate>, HashMap<RequestId, Places>) {
        let preempted_now = self.resumable_preempted();
        let is_continuation = |req: RequestId| {
            self.requests
                .get(&req)
                .is_some_and(|entry| entry.input.lend.is_some())
        };
        let mut candidate_places: HashMap<RequestId, Places> = HashMap::new();
        let mut candidates: Vec<ReliefCandidate> = Vec::new();
        for (&request, &home) in &self.requests.homes {
            if home != index
                || self.is_yielding(request)
                || preempted_now.contains(&request)
                || self.serving.view(request).is_none()
            {
                continue;
            }
            if self
                .requests
                .get(&request)
                .and_then(|entry| entry.owner)
                .and_then(|(owner, _)| self.handoff.imports.get(&owner))
                .is_some_and(|entry| {
                    matches!(
                        entry.phase,
                        crate::scheduler::handoff::ImportPhase::Handoff { .. }
                    )
                })
            {
                continue;
            }
            let places = held_places(request);
            let held_rw = places.total_pages();
            let oversized = oversized_prompts.contains(&request);
            candidates.push(ReliefCandidate {
                request,
                held_rw,
                held_ro: 0,
                is_continuation: is_continuation(request),
                waiting_room: self.serving.is_shortage_waiting(request),
                oversized,
            });
            candidate_places.insert(request, places);
        }
        for (&request, (placed, yielding)) in loads {
            if *yielding || candidate_places.contains_key(&request) {
                continue;
            }
            candidates.push(ReliefCandidate {
                request,
                held_rw: placed.total_pages(),
                held_ro: 0,
                is_continuation: is_continuation(request),
                waiting_room: self.serving.is_shortage_waiting(request),
                oversized: false,
            });
            candidate_places.insert(request, placed.clone());
        }
        (candidates, candidate_places)
    }

    /// Collects unheld published blocks eligible to relieve `target` on group `index`, bounded by
    /// the class's lacking count and the configured step call budget (`policy.budget.calls`).
    fn collect_relief_blocks(
        &mut self,
        index: usize,
        shortage_role: ArenaRole,
        class_cache_roles: &HashMap<u8, ArenaRole>,
        target: &Places,
    ) -> Result<ReliefBlocks, super::super::Error> {
        let mut classes: Vec<u8> = self.arenas.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        let mut blocks: Vec<(usize, Block)> = Vec::new();
        let mut block_pages: HashMap<usize, Places> = HashMap::new();
        for class in classes {
            let cache_role = class_cache_roles
                .get(&class)
                .copied()
                .unwrap_or(ArenaRole::Mutable);
            if !cache_role_reclaimable(shortage_role, cache_role) {
                continue;
            }
            let Some(region) = self
                .groups
                .get(index)
                .and_then(|g| g.regions(class).first().copied())
            else {
                continue;
            };
            let primary = self.arena(region);
            let dual = (cache_role == ArenaRole::Immutable)
                .then(|| self.dual_pair(primary))
                .flatten();
            let Some(places) = (match dual {
                Some((_, ro)) => self.class_places_in(class, ro),
                None => self.class_places(index, class),
            }) else {
                continue;
            };
            if let Some((rw, ro)) = dual {
                let (ro_held, ro_size) = self.allocator.usage(ro);
                let free_pool = self.free_pool_bytes(rw, ro)?;
                if free_pool > 0
                    || (shortage_role == ArenaRole::Mutable
                        && (self.arenas.region_sessions(ro) > 1
                            || self.can_grow_mutable_under_shared_ro(rw)?))
                    || (self.arenas.expand.is_expanding(rw) && ro_size > ro_held)
                {
                    continue;
                }
            }
            let needed = places
                .iter()
                .map(|(size, &pages)| target.get(size).div_ceil(pages.max(1)))
                .max()
                .unwrap_or(0);
            if needed == 0 {
                continue;
            }
            let needed = usize::try_from(needed).unwrap_or(usize::MAX);
            let unheld_for_class = self.unheld_named_for_class(index, class);
            if unheld_for_class == 0 {
                continue;
            }
            let mut window = needed.max(self.policy.budget.calls);
            if self.groups.len() <= 1 {
                window = window.min(unheld_for_class);
            }
            if self.arenas.overwritten.contains(&class) {
                self.ensure_shared_prefix_snapshots_anchored();
            }
            let contexts = self.serving.contexts();
            let eviction_demotes = &self.tier.eviction_demotes;
            let storing = &self.tier.storing;
            let loading = &self.tier.loading;
            let oldest = self.blocks.catalogue.oldest_unheld_skipping(
                class,
                window,
                |key| contexts.holder_count(index, &hlse_core::key::Key(key.0)),
                |key| {
                    eviction_demotes.contains(key)
                        || storing
                            .get(key)
                            .is_some_and(|storing| storing.store.demotes())
                        || loading.iter().any(|l| {
                            !l.yielding && l.group == index && l.protected_keys.contains(key)
                        })
                },
            );
            for (id, released) in oldest {
                let at = hlse::time::Instant::from_nanos(registry::clock::at(released));
                let lent = Block::new(
                    BlockId(id as u64),
                    0,
                    at,
                    u32::try_from(self.arenas.block_size).unwrap_or(u32::MAX),
                );
                blocks.push((id, lent));
                block_pages.insert(id, places.clone());
            }
        }
        Ok(ReliefBlocks {
            entries: blocks,
            pages: block_pages,
        })
    }

    /// Executes the schedule's chosen block evictions and request preemptions for a shortage wave.
    fn apply_relief_victims(
        &mut self,
        index: usize,
        id: RequestId,
        (top, decoding, alone): (usize, bool, bool),
        freed: &mut Places,
        apply: ReliefApply<'_>,
        victims: Vec<Result<usize, usize>>,
    ) {
        let ReliefApply {
            lack,
            target,
            loads,
            lent,
            ids,
            block_pages,
        } = apply;
        let mut evicted = false;
        let mut preempted = false;
        let mut yielding = false;
        let mut self_gave_way = false;
        let mut newly_freed = Places::default();
        for victim in victims {
            if freed.covers(target) {
                break;
            }
            match victim {
                Err(position) => {
                    let Some(places) = ids.get(position).and_then(|block| block_pages.get(block))
                    else {
                        continue;
                    };
                    if !freed.relieved_by(places, target) {
                        continue;
                    }
                    match self.evict_or_demote_block(ids[position]) {
                        super::reserve::EvictOutcome::Evicted
                        | super::reserve::EvictOutcome::Demoting => {
                            evicted = true;
                            freed.add_all(places, 1);
                            newly_freed.add_all(places, 1);
                        }
                        super::reserve::EvictOutcome::Ignored => {}
                    }
                }
                Ok(position) => {
                    if freed.covers(lack) {
                        break;
                    }
                    if let Some((request, places)) = lent.get(position) {
                        let request = *request;
                        if loads.contains_key(&request) {
                            self.yield_load(request);
                            yielding = true;
                        } else if self.serving.preemptible().contains(&request)
                            && !self.has_in_flight_pins(request)
                        {
                            self.preempt(request);
                            newly_freed.add_all(places, 1);
                            preempted = true;
                        } else {
                            self.control
                                .take(hlse_core::serving::ControlInput::MarkYielding { request });
                            yielding = true;
                        }
                        if request == id {
                            self_gave_way = true;
                            break;
                        }
                        freed.add_all(places, 1);
                    }
                }
            }
        }
        if !newly_freed.is_empty() || freed.covers(lack) {
            let consumed = if self_gave_way {
                Places::default()
            } else {
                lack.clone()
            };
            self.adjust_credited(index, id, &newly_freed, &consumed);
        }
        if !evicted && !preempted && !yielding {
            self.take(Input::DeferShortage { request: id });
            let arenas: Vec<(u32, u64, u64)> = self
                .context_arenas()
                .into_iter()
                .map(|arena| {
                    let (held, size) = self.allocator.usage(arena);
                    (arena, held, size)
                })
                .collect();
            tracing::warn!(
                request = id.0,
                group = index,
                top,
                held_requests = self.groups.get(index).map_or(0, |group| group.held),
                published = self.blocks.catalogue.len(),
                ?arenas,
                "a shortage found nothing that gives way"
            );
            if alone && decoding && !self.group_room_pending(index) {
                self.end_at_capacity(id);
                return;
            }
        }
        if preempted {
            self.reclaim_unheld(index);
        }
        self.perform();
        self.flush_stores();
        self.flush_evicts();
    }

    /// The pages of one block of class `class` on group `index` placed in explicit arena `arena`.
    pub(super) fn class_places_in(&self, class: u8, arena: u32) -> Option<Places> {
        let shape = self.arenas.layout_classes.get(usize::from(class))?;
        let mut places = Places::default();
        for &(bytes, align) in &shape.pages {
            places.add((arena, bytes, align.max(1)), 1);
        }
        Some(places)
    }

    /// The pages of one block of class `class` on group `index`, per page size: each of the
    /// class's page shapes in the arena its pages of the group lie in. `None` for a class the
    /// group places nowhere.
    pub(super) fn class_places(&self, index: usize, class: u8) -> Option<Places> {
        let group = self.groups.get(index)?;
        let region = *group.regions(class).first()?;
        self.class_places_in(class, self.arena(region))
    }

    /// The pages per size of one block of positions of every appended context on group
    /// `index`: what a block of a request's record takes across its appended classes.
    fn block_places(&self, index: usize) -> Places {
        let mut places = Places::default();
        for &class in &self.arenas.contexts {
            if self.arenas.overwritten.contains(&class) {
                continue;
            }
            if let Some(each) = self.class_places(index, class) {
                places.add_all(&each, 1);
            }
        }
        places
    }

    /// The pages per size a step through `top` of a request holding `held` computed positions
    /// on group `index` places: each appended context's blocks past the held ones, at least one
    /// block; for a request that `writes` the cache, the checkpoint page each overwritten
    /// context takes where the step crosses a block's end; and, for a request that `starts`
    /// (no step of it launched yet), each overwritten context's live page, which its first
    /// step's `Grow` places beside that checkpoint ([`overwritten_pages`]). A sliding window's
    /// context places every block too: the step's `Grow` places each block from the held
    /// positions through `top`, and only its `Commit` drops the blocks the window no longer
    /// reads. An upper bound: a step that crosses no block's end places no checkpoint, and such
    /// a step is rarely short.
    fn step_lack(
        &self,
        index: usize,
        (held, top): (usize, usize),
        (writes, starts): (bool, bool),
    ) -> Places {
        let block = self.arenas.block_size.max(1);
        let lacking = top.div_ceil(block).saturating_sub(held / block).max(1);
        let mut lack = Places::default();
        for &class in &self.arenas.contexts {
            let Some(each) = self.class_places(index, class) else {
                continue;
            };
            let blocks = if self.arenas.overwritten.contains(&class) {
                usize::from(writes) + usize::from(starts)
            } else {
                lacking
            };
            lack.add_all(&each, blocks as u64);
        }
        lack
    }

    /// Exact unplaced page demand across every currently scheduled batch on group `index`
    /// (`exec.growing`, `tier.loading`, and `handoff.importing`).
    fn scheduled_grow_places(&self, index: usize) -> Places {
        let mut classes: Vec<u8> = self.arenas.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        let mut demand = Places::default();
        for class in classes {
            let Some(each) = self.class_places(index, class) else {
                continue;
            };
            let blocks = self.scheduled_grow_blocks(index, class);
            demand.add_all(&each, blocks);
        }
        demand
    }

    /// Exact number of unplaced blocks of context class `class` required by currently scheduled
    /// batches on group `index` (`exec.growing`, `tier.loading`, and `handoff.importing`).
    ///
    /// Computes demand strictly from already-scheduled batches rather than extrapolating waiting
    /// queues or `queue_depth`.
    pub(in crate::scheduler) fn scheduled_grow_blocks(&self, index: usize, class: u8) -> u64 {
        let block = self.arenas.block_size.max(1);
        let is_overwritten = self.arenas.overwritten.contains(&class);
        let mut blocks: u64 = 0;

        for grow in self.control.growing_values() {
            if grow.group() as usize != index {
                continue;
            }
            let (base, top) = grow.positions();
            if is_overwritten {
                let id = grow.request();
                let starts = self
                    .requests
                    .get(&id)
                    .is_some_and(|entry| !entry.cursor.seen)
                    && !self.exec.has_launched_request(id);
                let writes_checkpoint = self.checkpoint(id, base, top) > 0;
                blocks = blocks
                    .saturating_add(u64::from(starts))
                    .saturating_add(u64::from(writes_checkpoint));
            } else {
                let already_blocks = base.div_ceil(block);
                for &(context, through) in grow.reserve() {
                    if self.arenas.contexts.get(context) == Some(&class) {
                        let new_blocks = through.div_ceil(block).saturating_sub(already_blocks);
                        blocks = blocks.saturating_add(new_blocks as u64);
                    }
                }
            }
        }

        for loading in &self.tier.loading {
            if loading.load.group() as usize != index {
                continue;
            }
            let unplaced = loading
                .blocks
                .iter()
                .filter(|&&(block_class, _, _, status)| block_class == class && status.is_none())
                .count();
            blocks = blocks.saturating_add(unplaced as u64);
        }

        for entry in self.handoff.imports.values() {
            if entry.home != index {
                continue;
            }
            // Waiting transfers compete for space in submit_roomed_imports.
            // Only a submitted transfer can consume this step's reservation.
            if let Some(transfer) = entry.transfer()
                && transfer.submitted_at.is_some()
                && let runtime::Request::Import { tables, .. } = &transfer.request
            {
                for &(table_class, _, count) in tables {
                    if table_class == class {
                        blocks = blocks.saturating_add(u64::from(count));
                    }
                }
            }
        }

        blocks
    }

    /// Exact number of full blocks (or overwritten checkpoints) of context class `class` that
    /// currently scheduled batches on group `index` (`exec.launched`, `exec.growing`, and
    /// `handoff.imports`) will publish to `ImmutableArena` (`kv_ro`) upon completion.
    pub(in crate::scheduler) fn scheduled_publish_blocks(&self, index: usize, class: u8) -> u64 {
        let block = self.arenas.block_size.max(1);
        let is_overwritten = self.arenas.overwritten.contains(&class);
        let contexts_in_class = self.arenas.contexts.iter().filter(|&&c| c == class).count() as u64;
        if contexts_in_class == 0 {
            return 0;
        }

        let step_publish = |id: RequestId, base: usize, top: usize| -> u64 {
            if !self
                .requests
                .get(&id)
                .is_some_and(|entry| entry.binding.writes)
            {
                return 0;
            }
            if is_overwritten {
                u64::from(self.checkpoint(id, base, top) > 0)
            } else {
                let completed = (top / block).saturating_sub(base / block) as u64;
                completed.saturating_mul(contexts_in_class)
            }
        };

        let mut blocks: u64 = 0;
        for launched in self.exec.launched.values() {
            if launched.group() != index {
                continue;
            }
            for row in launched.rows() {
                let top = row.base.saturating_add(row.bound);
                blocks = blocks.saturating_add(step_publish(row.request, row.base, top));
            }
        }
        for grow in self.control.growing_values() {
            if grow.group() as usize != index {
                continue;
            }
            let (base, top) = grow.positions();
            blocks = blocks.saturating_add(step_publish(grow.request(), base, top));
        }
        for entry in self.handoff.imports.values() {
            if entry.home != index {
                continue;
            }
            if let crate::scheduler::handoff::ImportPhase::Handoff { token, transfer } =
                &entry.phase
                && transfer.submitted_at.is_some()
            {
                let (base, top) = token.positions();
                blocks = blocks.saturating_add(step_publish(token.request(), base, top));
            }
        }
        blocks
    }

    /// Reclaims the published blocks of group `index` no running request holds: a preempted
    /// request's blocks give way too, so that its resumption finds the room the shortage took
    /// rather than its own blocks.
    fn reclaim_unheld(&mut self, index: usize) {
        let mut classes: Vec<u8> = self.arenas.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        let mut unheld: Vec<(usize, Option<Places>)> = Vec::new();
        for class in classes {
            let cache_role = match self.class_cache_role(index, class) {
                Ok(role) => role,
                Err(error) => {
                    self.fail(error);
                    return;
                }
            };
            if !reclaim_unheld_after_preempt_allowed(cache_role) {
                continue;
            }
            let unheld_for_class = self.unheld_named_for_class(index, class);
            if unheld_for_class == 0 {
                continue;
            }
            let limit = if self.groups.len() <= 1 {
                unheld_for_class
            } else {
                usize::MAX
            };
            if self.arenas.overwritten.contains(&class) {
                self.ensure_shared_prefix_snapshots_anchored();
            }
            let contexts = self.serving.contexts();
            let eviction_demotes = &self.tier.eviction_demotes;
            let storing = &self.tier.storing;
            let oldest = self.blocks.catalogue.oldest_unheld_skipping(
                class,
                limit,
                |key| contexts.holder_count(index, &hlse_core::key::Key(key.0)),
                |key| {
                    eviction_demotes.contains(key)
                        || storing
                            .get(key)
                            .is_some_and(|storing| storing.store.demotes())
                },
            );
            unheld.extend(oldest.into_iter().map(|(block, _)| (block, None)));
        }
        if !unheld.is_empty() {
            let _ = self.submit_block_evictions(unheld, None);
        }
    }

    /// Whether `id` is currently waiting for an emitted host-tier `Load` (queued or in flight) or
    /// arrival catalogue `List` (in flight or mid-reconciliation) while still in
    /// `RequestState::Waiting` inside `Serving`.
    pub(in crate::scheduler) fn is_awaiting_tier_or_list(&self, id: RequestId) -> bool {
        self.tier.loading.iter().any(|l| l.load.request() == id)
            || self.tier.loads_waiting.iter().any(|l| l.request() == id)
            || self.tier.is_awaiting_arrival_list(id)
    }

    /// Authoritative preempted requests eligible for `Input::Resume`: every waiting request in
    /// `Serving::preempted()` not currently awaiting an emitted `Load` or `List`.
    pub(in crate::scheduler) fn resumable_preempted(&self) -> Vec<RequestId> {
        self.serving
            .preempted()
            .into_iter()
            .filter(|&id| !self.is_awaiting_tier_or_list(id))
            .collect()
    }

    /// Per-size-class next-step page deficit on `arena` from requests currently parked in
    /// shortage wait (`Serving::is_shortage_waiting`).
    pub(in crate::scheduler) fn deferred_shortage_places(&self, arena: u32) -> Places {
        let mut total = Places::default();
        for (&id, &home) in &self.requests.homes {
            if !self.serving.is_shortage_waiting(id) {
                continue;
            }
            let Some(view) = self.serving.view(id) else {
                continue;
            };
            let writes = self
                .requests
                .get(&id)
                .is_none_or(|entry| entry.binding.writes);
            let held_pos = view.computed.saturating_add(view.in_flight);
            let step_tokens = usize::try_from(self.serving.stated(id).unwrap_or(1))
                .unwrap_or(1)
                .max(1);
            let target_pos = held_pos.saturating_add(step_tokens);
            let need_target = self
                .needs_places(home, target_pos, writes)
                .unwrap_or_default();
            let need_held = self
                .needs_places(home, held_pos, writes)
                .unwrap_or_default();
            let delta = need_target.beyond(&need_held).for_arena(arena);
            total.add_all(&delta, 1);
        }
        total
    }

    /// Next-step byte deficit on `arena` from requests currently parked in shortage wait
    /// (`Serving::is_shortage_waiting`), rounded up per size class under the allocator's exact
    /// slab/cell geometry. Returns zero when no request is deferred on a shortage, avoiding
    /// spurious reverse expansions triggered by normal in-flight grows that already fit.
    pub(in crate::scheduler) fn deferred_shortage_bytes(&self, arena: u32) -> u64 {
        let places = self.deferred_shortage_places(arena);
        self.places_deficit_bytes(arena, &places)
    }

    /// Live unplaced byte demand targeting `arena` from currently waiting requests: sums
    /// currently scheduled unplaced grows/loads/imports plus the next-step page deficit of any
    /// request currently parked in shortage wait (`Serving::is_shortage_waiting`). Drops to zero
    /// immediately once waiting requests are satisfied, reclaimed, or cancelled.
    pub(in crate::scheduler) fn live_shortage_bytes(&self, arena: u32) -> u64 {
        let mut total: u64 = 0;
        for group_idx in 0..self.groups.len() {
            let mut classes = self.arenas.contexts.clone();
            classes.sort_unstable();
            classes.dedup();
            for class in classes {
                let blocks = self.scheduled_grow_blocks(group_idx, class);
                if blocks == 0 {
                    continue;
                }
                if let Some(places) = self.class_places(group_idx, class) {
                    let bytes = places
                        .times(blocks)
                        .bytes()
                        .get(&arena)
                        .copied()
                        .unwrap_or(0);
                    total = total.saturating_add(bytes);
                }
            }
        }
        total.saturating_add(self.deferred_shortage_bytes(arena))
    }

    /// Preempts one yielding request whose steps and pins have settled, returning its home group
    /// when a live preemption occurred so callers can coalesce `reclaim_unheld` per group.
    fn preempt_yielding_request(
        &mut self,
        request: RequestId,
        touched_bounds: &mut bool,
    ) -> Option<usize> {
        let owner = self
            .requests
            .get(&request)
            .and_then(|entry| entry.owner.map(|(owner, _)| owner));
        for bound in &mut self.arenas.bounds {
            if bound.yielding.contains(&request) {
                *touched_bounds = true;
                if let Some(owner) = owner {
                    bound.yielded_owners.insert(owner);
                }
            }
        }
        self.remove_yielding(request);
        // The places its pages hold, which its preemption gives back.
        let home = self.requests.homes.get(&request).copied();
        let places = home.map(|home| {
            let computed = self.serving.view(request).map_or(0, |view| view.computed);
            let writes = self
                .requests
                .get(&request)
                .is_none_or(|entry| entry.binding.writes);
            self.needs_places(home, computed, writes)
                .unwrap_or_default()
        });
        self.preempt(request);
        if let (Some(home), Some(places)) = (home, places) {
            self.adjust_credited(home, request, &places, &Places::default());
            self.control
                .take(hlse_core::serving::ControlInput::RecordShortage { group: home });
            return Some(home);
        }
        None
    }

    /// Preempts a single yielding request `request` immediately once its pins settle
    /// ([`Scheduler::map_settled`]) without sweeping unrelated yielding requests during completion
    /// draining.
    pub(super) fn preempt_yielding_one(&mut self, request: RequestId) {
        if !self.is_yielding(request) {
            return;
        }
        let mut touched_bounds = false;
        if self.serving.view(request).is_none() || self.serving.preempted().contains(&request) {
            if self
                .arenas
                .bounds
                .iter()
                .any(|bound| bound.yielding.contains(&request))
            {
                touched_bounds = true;
            }
            self.remove_yielding(request);
            if touched_bounds {
                self.wake_idle_reclaim_bounds();
            }
            return;
        }
        if !self.serving.preemptible().contains(&request) || self.has_in_flight_pins(request) {
            return;
        }
        let home = self.preempt_yielding_request(request, &mut touched_bounds);
        if let Some(home) = home {
            self.reclaim_unheld(home);
        }
        self.perform();
        self.flush_evicts();
        if touched_bounds {
            self.wake_idle_reclaim_bounds();
        }
    }

    /// Preempts each request giving way (either shortage/import `exec.yielding` or an active
    /// yielding [`Bound`]) whose steps in flight ended, and forgets one that ended meanwhile. Its
    /// group resumes nothing in this step, as in the step of a shortage that preempted at once.
    ///
    /// When `deadline` is `Some(limit)` (active online traffic with a measured GPU step duration),
    /// always preempts at least one eligible request for forward progress and yields to the next
    /// step once `Instant::now() >= limit`, returning `true` when additional immediately
    /// preemptible yielding requests remain.
    pub(in crate::scheduler) fn preempt_yielding(&mut self, deadline: Option<Instant>) -> bool {
        if !self.has_yielding() {
            return false;
        }
        let preemptible = self.serving.preemptible();
        let yielding = self.all_yielding();
        let mut touched_bounds = false;
        let mut preempted_homes: HashSet<usize> = HashSet::new();
        let mut preempted_any = false;
        let mut more_work = false;
        for request in yielding {
            if self.serving.view(request).is_none() || self.serving.preempted().contains(&request) {
                if self
                    .arenas
                    .bounds
                    .iter()
                    .any(|bound| bound.yielding.contains(&request))
                {
                    touched_bounds = true;
                }
                self.remove_yielding(request);
                continue;
            }
            if !preemptible.contains(&request) || self.has_in_flight_pins(request) {
                continue;
            }
            if preempted_any && deadline.is_some_and(|limit| Instant::now() >= limit) {
                more_work = true;
                break;
            }
            if let Some(home) = self.preempt_yielding_request(request, &mut touched_bounds) {
                preempted_homes.insert(home);
            }
            preempted_any = true;
        }
        for home in preempted_homes {
            self.reclaim_unheld(home);
        }
        self.perform();
        self.flush_evicts();
        if touched_bounds {
            self.wake_idle_reclaim_bounds();
        }
        more_work
    }

    /// Preempts or marks yielding every running non-continuation (`lend.is_none()`) on group
    /// `index` while post-switch arena growth is still outstanding and handoff imports cannot yet
    /// fit into `kv_rw`. Without this, brand-new prefills admitted in the brief window before
    /// lent continuations arrive can pin `kv_rw` and deadlock the handoff that the predecessor
    /// must finish before releasing GPU memory for arena growth.
    pub(super) fn yield_non_continuations_for_imports(&mut self, index: usize) {
        if !self.below_reach(index) {
            return;
        }
        let Ok(group) = u32::try_from(index) else {
            return;
        };
        let (holders, zero_page) = self.serving.non_continuations_to_yield(group);
        for req in zero_page {
            self.take(Input::DeferShortage { request: req });
        }
        let preemptible = self.serving.preemptible();
        let mut victims: Vec<RequestId> = holders
            .into_iter()
            .filter(|req| !self.is_yielding(*req))
            .collect();
        if victims.is_empty() {
            return;
        }
        victims.sort_unstable_by_key(|req| req.0);
        let mut preempted_any = false;
        for req in victims {
            if preemptible.contains(&req) && !self.has_in_flight_pins(req) {
                self.preempt(req);
                preempted_any = true;
            } else {
                self.control
                    .take(hlse_core::serving::ControlInput::MarkYielding { request: req });
            }
        }
        if preempted_any {
            let group_index = index;
            self.control
                .take(hlse_core::serving::ControlInput::RecordShortage { group: group_index });
            self.reclaim_unheld(group_index);
            self.perform();
            self.flush_evicts();
        }
    }

    /// Updates the pending-relief credit ([`hlse_core::serving::Control`]) of every unanswered
    /// reservation of another request on group `index` after a shortage or yielding preemption
    /// freed `added` places and claimed `consumed` places for its own retry: each waiting
    /// reservation receives `(credit + added).saturating_sub(consumed)` per page size.
    fn adjust_credited(
        &mut self,
        index: usize,
        exclude: RequestId,
        added: &Places,
        consumed: &Places,
    ) {
        let Ok(group) = u32::try_from(index) else {
            return;
        };
        self.control
            .take(hlse_core::serving::ControlInput::AdjustCredited {
                group,
                exclude,
                added: added.to_page_places(),
                consumed: consumed.to_page_places(),
            });
    }

    /// Ends request `id` where the cache is full (`FinishReason::CacheCapacity`), its committed
    /// tokens sent.
    fn end_at_capacity(&mut self, id: RequestId) {
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.delivery.cancelled = Some(FinishReason::CacheCapacity);
        }
        self.take(Input::Cancelled { request: id });
        self.perform();
    }

    /// Records a shortage of request `id` for a `top`-position context on group `index`, which
    /// the pool `answer`ed: per page size the step places or one more step beside it may place
    /// (`wanted`), the step's pages of it and those with the next step's beside them; the free
    /// memory the built-in allocator keeps for it (`Allocator::vacancy`): its arena's free cells,
    /// the cells closing behind moves in flight, the cells one run of the size takes and the
    /// size's vacant slots, left out while a deployment's allocator serves, which is never asked;
    /// and the pages of it the allocator places now and once its own moves ended
    /// (`Allocator::room`, counted up to the wanted pages). A size with no vacant slot and fewer
    /// free cells than a run of it takes is short whatever its arena's free bytes, which lie in
    /// slots of other sizes. Also the published blocks the scheduler knows, held by a request or
    /// not. Observation only: it keeps nothing and decides nothing.
    fn record_shortage(
        &mut self,
        id: RequestId,
        (index, top): (usize, usize),
        answer: &str,
        (step, wanted): (&Places, &Places),
        (room, after_moves, vacancy): (&Places, &Places, Option<&[Vacancy]>),
    ) {
        let edge = (index, top);
        let should_warn = self.obs.shortage_warned.get(&id) != Some(&edge);
        if !should_warn && !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let pages: Vec<ShortSize<'_>> = wanted
            .iter()
            .enumerate()
            .map(|(at, (&size @ (arena, bytes, _), &wanted))| ShortSize {
                arena,
                bytes,
                step: step.get(&size),
                wanted,
                vacancy: vacancy.and_then(|vacancy| vacancy.get(at)),
                now: room.get(&size),
                after_moves: after_moves.get(&size),
            })
            .collect();
        // Count named blocks with zero holders per context.
        let unheld: usize = (0..self.arenas.contexts.len())
            .map(|context| self.serving.contexts().unheld_named_count(index, context))
            .sum();
        let held_blocks = self.blocks.catalogue.len().saturating_sub(unheld);
        if should_warn {
            self.obs.shortage_warned.insert(id, edge);
            tracing::warn!(
                request = id.0,
                group = index,
                top,
                answer,
                // Per page size ([`ShortSize`]).
                ?pages,
                // The page sizes the allocator's last answer placed nowhere: the class that lacked.
                unplaced = ?self.allocator.unplaced_all(),
                published = self.blocks.catalogue.len(),
                published_held = held_blocks,
                published_unheld = self.blocks.catalogue.len() - held_blocks,
                running = self.groups.get(index).map_or(0, |group| group.held),
                "a request's pages found no room"
            );
        } else {
            tracing::debug!(
                request = id.0,
                group = index,
                top,
                answer,
                ?pages,
                unplaced = ?self.allocator.unplaced_all(),
                published = self.blocks.catalogue.len(),
                published_held = held_blocks,
                published_unheld = self.blocks.catalogue.len() - held_blocks,
                running = self.groups.get(index).map_or(0, |group| group.held),
                "a request's pages found no room"
            );
        }
    }

    /// Whether group `index`'s arenas, each holding nothing else and at the bytes `at` states
    /// for it, hold the pages of a `top`-position context of a request that `writes` the cache
    /// or not ([`Scheduler::needs_places`]): asked of the allocator ([`Allocator::holds`]),
    /// which alone knows how its arenas place pages of each size. `false` for no such group.
    ///
    /// [`Allocator::holds`]: hlse::allocator::Allocator::holds
    pub(in crate::scheduler) fn holds_alone(
        &mut self,
        index: usize,
        top: usize,
        writes: bool,
        at: Extent,
    ) -> Result<bool, super::super::Error> {
        let Some(places) = self.needs_places(index, top, writes) else {
            return Ok(false);
        };
        let mut reach: Vec<(u32, u64)> = Vec::new();
        for arena in places.bytes().into_keys() {
            let bytes = match at {
                Extent::Reach => self.reach(arena)?,
                Extent::Numbered => self
                    .reach(arena)?
                    .max(self.arenas.numbered_bytes.get(&arena).copied().unwrap_or(0)),
                Extent::Now => self.joint_usage(arena)?.1,
            };
            reach.push((arena, bytes));
        }
        let pages: Vec<hlse::allocator::Room> = places
            .iter()
            .map(|(&(arena, bytes, align), &enough)| hlse::allocator::Room {
                arena,
                bytes,
                align,
                enough,
            })
            .collect();
        self.allocator
            .holds(&reach, &pages)
            .map_err(super::super::Error::Schedule)
    }

    /// Whether room may still return to worker group `index`'s arenas: a batch is in flight or
    /// queued on `index`; the pool owes a response to a non-follow request targeting `index`; an
    /// eviction, move, empty carrier, kept-block retry, or eviction demotion targeting `index` is
    /// still in flight. Scoped per DP group so active traffic on another DP group never masks a
    /// shortage stall on `index`.
    pub(super) fn returning_for_group(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        let group_id = group.id();
        let key_in_group = |key: &storage::Key| self.blocks.evicts.key_in_group(key, index);
        group.in_flight > 0
            || !group.queued.is_empty()
            || self.pair.owes_for_group(group_id, key_in_group)
            || self.pair.has_pending_releases_for_group(group_id)
            || self.pair.evicting_for_group(key_in_group)
            || self.pair.has_moves_for_group(group_id)
            || self
                .control
                .pending_carrier(u32::from(group_id.0))
                .is_some()
            || self.blocks.evicts.pending_evicts_for_group(index)
            || self.blocks.evicts.kept_for_group(index)
            || self.tier.eviction_demotes.has_group(index)
    }

    /// Whether any unshared dual-arena immutable donor (`kv_ro`) on group `index` that sits above
    /// its single-segment floor is currently running a `BoundMode::Compact` shrink or is
    /// `DonorPinned` while a transient `Store`/`Clone` copy, an active cross-arena `Publish` move
    /// targeting `kv_ro`'s held tail, or a same-epoch P/D standing handoff lend reading it drains
    /// (whose completion emits deterministic `DonorFreed` and `WakeShortage` wakeups).
    ///
    /// Keeps `alone` shortage checks from prematurely refusing a request that fits in the dual
    /// arena's reach while a transient `kv_ro` pin is actively draining, without masking genuinely
    /// pinned or minimum-floor donors (`outgrow[uncached]`), cross-epoch drain lends (which could
    /// AB-BA deadlock a successor waiting on this GPU), or unrelated `Reclaim` / `hold_shrink`
    /// bounds or routine background `offer()` stores on an unpinned donor.
    pub(super) fn dual_donor_releasing_for_group(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        let group_id = group.id();
        let store_bytes = self
            .tier
            .store_bytes_in_flight
            .get(&group_id)
            .copied()
            .unwrap_or(0)
            > 0;
        let has_handoff_lend = self
            .handoff
            .standing
            .values()
            .any(|lend| !lend.drain && lend.home == index);
        for &class in &self.arenas.contexts {
            let Some(&region) = group.regions(class).first() else {
                continue;
            };
            let arena = self.arena(region);
            let Some((_, ro)) = self.dual_pair(arena) else {
                continue;
            };
            if self.region_sessions(ro) > 1 || self.allocator.bytes(ro) <= self.part(ro) {
                continue;
            }
            if self
                .arenas
                .bounds
                .iter()
                .any(|bound| bound.arena == ro && bound.is_compact())
            {
                return true;
            }
            if !self.arenas.expand.donor_pinned(ro) {
                continue;
            }
            let held_bound = self
                .arenas
                .compact_held
                .get(&ro)
                .map_or(0, |&(bound_bytes, _)| bound_bytes);
            if store_bytes
                || has_handoff_lend
                || self
                    .tier
                    .store_copies
                    .values()
                    .any(|&(gid, c, _)| gid == group_id && c == class)
                || self.blocks.cloning.values().any(|&(_, c, _, _)| c == class)
                || self
                    .arenas
                    .in_flight_publishes
                    .has_pending_past(ro, held_bound)
            {
                return true;
            }
        }
        false
    }

    /// Whether room may still return to any worker group's arenas.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn returning(&self) -> bool {
        (0..self.groups.len()).any(|index| self.returning_for_group(index))
    }

    /// Whether the free slots of group `index`'s arenas hold the pages of a `top`-position
    /// context of a request that `writes` the cache or not: checked against both the allocator's
    /// slot-level room (`Allocator::room_readonly`) and each target arena's free byte capacity so
    /// fragmented arenas never falsely claim free room.
    #[cfg(test)]
    pub(in crate::scheduler) fn free_holds(
        &self,
        index: usize,
        top: usize,
        writes: bool,
    ) -> Result<bool, super::super::Error> {
        let Some(places) = self.needs_places(index, top, writes) else {
            return Ok(false);
        };
        Ok(self.room_holds(&places))
    }

    /// Whether each target arena's own currently mapped free memory holds `places` (pages per
    /// size): checked against `Allocator::usage(arena)` and the allocator's slot-level room
    /// (`Allocator::room_readonly`, counting the cells its compactions can empty) for each target
    /// arena alone, without pooling a dual-arena partner (`kv_ro`) or unmapped `free_pool`
    /// segments. Read-only: the allocator records nothing.
    ///
    /// Dual-arena expansion from `kv_ro` or `free_pool` is governed by `expand_arena` /
    /// `below_reach` (`growing`); once no expansion is active, `kv_ro` and `free_pool` cannot
    /// place pages in `kv_rw`.
    pub(in crate::scheduler) fn room_holds(&self, places: &Places) -> bool {
        for (arena, need) in places.bytes() {
            let (held, bytes) = self.allocator.usage(arena);
            if need > bytes.saturating_sub(held) {
                return false;
            }
        }
        if places.is_empty() {
            return true;
        }
        let rooms: Vec<hlse::allocator::Room> = places
            .iter()
            .map(|(&(arena, bytes, align), &enough)| hlse::allocator::Room {
                arena,
                bytes,
                align,
                enough,
            })
            .collect();
        let Some(fits) = self.allocator.room_readonly(&rooms) else {
            return true;
        };
        rooms
            .iter()
            .zip(&fits)
            .all(|(room, fit)| fit.after_moves >= room.enough)
    }

    /// The pages per size of a `top`-position context of a request that `writes` the cache or
    /// not on group `index`: each context's blocks ([`Scheduler::needs`] counts their bytes) in
    /// its class's page sizes; `None` for no such group.
    fn needs_places(&self, index: usize, top: usize, writes: bool) -> Option<Places> {
        let group = self.groups.get(index)?;
        let block = self.arenas.block_size.max(1);
        let all_blocks = top.div_ceil(block) as u64;
        let mut needs = Places::default();
        for (context, &class) in self.arenas.contexts.iter().enumerate() {
            let Some((fixed, most)) = self.context_block_bounds(group, context, class, writes)
            else {
                continue;
            };
            let Some(places) = self.class_places(index, class) else {
                continue;
            };
            let blocks = fixed.saturating_add(all_blocks.min(most));
            needs.add_all(&places, blocks);
        }
        Some(needs)
    }

    /// The bytes arena `arena` reaches: what it holds now (jointly across `[rw, ro]` plus any
    /// unmapped shared pool segments for dual-arena pairs), or, while it has growth outstanding
    /// (`Message::Growing`), what that growth brings it to when that is more. Growth is finite and
    /// known: the engine creating segments, or the memory of the deployment's other epochs
    /// returning to the quota as they drain; an arena below its numbering with none, as after a
    /// warm give-back that stays, reaches what it holds. A bound outstanding (`Message::Bound`)
    /// lowers what the arena places pages within, not what it reaches: no request is refused for
    /// size, or ended at capacity, for a bound that its own pages may still be holding off.
    fn reach(&self, arena: u32) -> Result<u64, super::super::Error> {
        if let Some((rw, ro)) = self.dual_pair(arena) {
            let (_, pool) = self.joint_usage(rw)?;
            let growing = self
                .arenas
                .growth
                .get(&rw)
                .copied()
                .unwrap_or(0)
                .max(self.arenas.growth.get(&ro).copied().unwrap_or(0));
            return Ok(pool.max(growing));
        }
        let held = self.allocator.bytes(arena);
        Ok(self
            .arenas
            .growth
            .get(&arena)
            .copied()
            .unwrap_or(held)
            .max(held))
    }

    /// Whether worker group `index` has actual arena growth currently in flight or explicitly
    /// requested: an active dual-arena expansion (`is_pair_expanding`) or an explicit
    /// `Message::Growing(_, Some(bytes))` ceiling not yet reached by mapped bytes.
    ///
    /// Static unmapped `free_pool` bytes with no expansion in flight are never reported as growing:
    /// once an expansion actually starts, `is_pair_expanding` becomes `true`; if `DualExpandPolicy`
    /// refuses expansion (`Bounded`, `Draining`, `SharedSession`, `DonorPinned`), no growth is in
    /// flight.
    pub(in crate::scheduler) fn below_reach(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        for &class in &self.arenas.contexts {
            let Some(&region) = group.regions(class).first() else {
                continue;
            };
            let arena = self.arena(region);
            if let Some((rw, ro)) = self.dual_pair(arena) {
                if self.arenas.is_pair_expanding(rw) {
                    return true;
                }
                let growing = self
                    .arenas
                    .growth
                    .get(&rw)
                    .copied()
                    .unwrap_or(0)
                    .max(self.arenas.growth.get(&ro).copied().unwrap_or(0));
                let mapped = self
                    .allocator
                    .bytes(rw)
                    .saturating_add(self.allocator.bytes(ro));
                if mapped < growing {
                    return true;
                }
            } else if self
                .arenas
                .growth
                .get(&arena)
                .is_some_and(|&growing| self.allocator.bytes(arena) < growing)
            {
                return true;
            }
        }
        false
    }

    /// Single source of truth for whether worker group `index` has an asynchronous event-driven
    /// room transition currently in flight whose completion deterministically emits
    /// `Input::WakeShortage`:
    /// - pages returning from batches, evictions, releases, moves, or demotes (`returning_for_group`),
    /// - an active `Bound` (`Message::Bound` or `hold_shrink`) on any context arena (`bounded`),
    /// - an unshared above-floor dual `kv_ro` donor draining a `Compact` bound or transient
    ///   `Store`/`Clone` copy (`dual_donor_releasing_for_group`),
    /// - active dual-arena expansion or explicit `Message::Growing` ceiling not yet reached
    ///   (`below_reach`),
    /// - an unanswered cross-epoch `Output::Demand` on any context arena (`arena_demanding`,
    ///   whose `Message::Answered` always calls `wake_short_imports`), or
    /// - an in-flight `Request::SetTarget` resize on any context arena.
    ///
    /// Shared by `relieve()`, `apply_relief_victims()`, and `dispatch_budgeted()`
    /// (`Input::ResolveShortageStall`) so deferral and wakeup can never disagree or spin.
    pub(super) fn group_room_pending(&self, index: usize) -> bool {
        if self.returning_for_group(index)
            || self.bounded(index)
            || self.dual_donor_releasing_for_group(index)
            || self.below_reach(index)
        {
            return true;
        }
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        self.arenas.contexts.iter().any(|&class| {
            group.regions(class).iter().any(|&region| {
                let arena = self.arena(region);
                self.resizing(arena) || self.arena_demanding(arena)
            })
        })
    }

    /// Preempts request `id`: the machine takes every position it holds back (its cells
    /// released to the pool) and it waits, its slot and entry kept, until a decision admits it
    /// again ([`Scheduler::readmit`]). An answer held about it is dropped: the machine answers no
    /// question about a preempted request.
    pub(super) fn preempt(&mut self, id: RequestId) {
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.delivery.held = None;
        }
        self.take(Input::Preempt { request: id });
        if self.serving.preempted().contains(&id) {
            tracing::info!(
                request = id.0,
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "the scheduler preempted a request"
            );
            self.count_preempted();
        }
    }

    /// Resumes the preempted requests a decision's answer `named`, in the order it named them,
    /// each on its own group, while that group has room for its whole record, free or held by
    /// published blocks no running request holds, beyond the room the group's other running
    /// requests and loads under way are still to take ([`Scheduler::spare_positions`], the rule
    /// a waiting load starts by); the first that does not fit waits,
    /// and those named after it with it, as the base admits waiting requests "until the first
    /// whose memory it cannot place" (`Schedule::pick`). The schedule's order is the order of
    /// admission: one that gives way lowest priority first and admits highest priority first
    /// resumes a request given up for its low priority after every request of higher priority
    /// that waits with it.
    ///
    /// The room a resumed request is promised is the room it finds: the scheduler's machine
    /// assumes that a resumed request eventually gets the positions it computes again (its
    /// progress obligation), and two requests resumed into room only one of them fits would
    /// each fall short, give way to the other and be resumed again, for ever. So a request is
    /// resumed only into what the running requests of its group, those resumed before it among
    /// them, and its loads under way do not still need: the positions of their records they have
    /// not reserved or loaded, and those their `Grow`s reserved that the pool has not placed yet.
    /// With nothing else running
    /// there, the first request named resumes whenever its record alone fits, so the rule
    /// trades no livelock for starvation.
    ///
    /// Positions alone do not show the room a resumed request takes: a page size can be full
    /// while others have free slots (a recurrent state's page, which takes a whole cell, while
    /// the appended blocks' runs still hold vacant slots). So a request resumes only when the
    /// allocator places, now, every page it holds once it computed its record again beside what
    /// its group still owes ([`Scheduler::resume_fits`]): a request preempted for a page size
    /// that has no room stays preempted until that size has room for all it keeps, rather than
    /// resume, fall short as its steps go on and give way again.
    /// When `deadline` is `Some(limit)` (active online traffic with a measured GPU step duration),
    /// always resumes at least one fitting request for forward progress and yields to the next
    /// step once `Instant::now() >= limit`, returning `true` when additional eligible candidates
    /// remain so the scheduler loop continues immediately after posting the current GPU batch.
    pub(in crate::scheduler) fn readmit(
        &mut self,
        named: Vec<RequestId>,
        deadline: Option<Instant>,
    ) -> bool {
        // Track blocked groups so a stalled/full group preserves per-group FIFO ordering without
        // head-of-line blocking preempted requests belonging to other groups with spare room.
        let mut blocked_groups = std::collections::HashSet::new();
        let mut resumed_any = false;
        let mut more_work = false;
        for id in named {
            if !self.serving.preempted().contains(&id) {
                continue;
            }
            let Some(&home) = self.requests.homes.get(&id) else {
                continue;
            };
            if blocked_groups.contains(&home) {
                continue;
            }
            // A reservation of it withdrawn before the pool answered its `Grow` waits for that
            // answer, which may still change what the pool holds at its positions.
            if self.serving.unanswered(id) {
                blocked_groups.insert(home);
                continue;
            }
            // No resumption on a group short since the last decision (vLLM admits no waiting
            // request in a step that preempted): the published blocks no request holds give way
            // to the short request's pages first (a short `Grow` reclaims them,
            // [`Scheduler::relieve`]).
            if self.control.has_shortage(home) {
                blocked_groups.insert(home);
                continue;
            }
            // No resumption that would map cached blocks past a bound its group's regions keep
            // free of new mappings ([`Scheduler::bound_skips_prefix_read`]: a yielding bound,
            // whose holders past it give way, or one under a deployment allocator that compacts
            // no tail page). A resumption maps the deepest cached prefix of the request's record
            // unless the request skips reading the prefix cache, which its arrival fixed: resumed
            // under such a bound, a request that gave way for it would map the blocks past it
            // again, hold the bound's tail and give way at the bound's next yield, and the tail
            // would never empty. It waits for the bound to end; the allocator places a resumed
            // request's new pages within the bound ([`Scheduler::resume_fits`] asks its room).
            if self.bound_skips_prefix_read(home) && self.reads_prefix_cache(id) {
                blocked_groups.insert(home);
                continue;
            }
            if resumed_any && deadline.is_some_and(|limit| Instant::now() >= limit) {
                more_work = true;
                break;
            }
            let waiting_record = self.waiting_record(id);
            let spare = match self.spare_positions(home) {
                Ok(positions) => positions,
                Err(error) => {
                    self.fail(error);
                    return false;
                }
            };
            let fits = match self.resume_fits(id, home) {
                Ok(fits) => fits,
                Err(error) => {
                    self.fail(error);
                    return false;
                }
            };
            // A group with nothing running and nothing owed resumes the request whatever its
            // positions count: nothing else would ever free room there, and the request's own
            // shortage evicts the cached blocks no request holds, or ends it when the whole
            // cache cannot hold it ([`Scheduler::relieve`]).
            if !fits.is_some_and(|idle| idle || spare >= waiting_record) {
                blocked_groups.insert(home);
                continue;
            }
            tracing::info!(
                request = id.0,
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "the scheduler readmitted a preempted request"
            );
            // Its records of a short step end with the preemption: what it owes from here is
            // counted from its record ([`Scheduler::resume_fits`]).
            self.control
                .take(hlse_core::serving::ControlInput::ClearLacked { request: id });
            self.take(Input::Resume { request: id });
            self.perform();
            resumed_any = true;
        }
        more_work
    }

    /// Whether group `index`'s arenas place, now, every page request `id` holds once it resumed
    /// and computed its record again, beside every page the group still owes; `Some(idle)` when
    /// they do, with whether the group is idle (nothing running there and nothing owed), and
    /// `None` when they do not.
    ///
    /// A request's pages at a length are those [`Scheduler::needs_places`] counts: each appended
    /// context's blocks through it, and each overwritten context's live page, the checkpoint it
    /// holds and, for a request that writes the cache, one checkpoint per step in flight. The
    /// group owes the unplaced pages of its reservations in flight, loads and imports
    /// ([`Scheduler::scheduled_grow_places`]); for each running request, the pages of its record
    /// and its next position it has not reserved yet (all of them for a request being admitted
    /// or resumed, a block for a decoding request whose next position starts one), its
    /// overwritten contexts' pages among them until a placement gave it its live pages; and the
    /// pages of each running request's step that last found no room and has not been placed since
    /// (`ExecutionState::lacked`). Counting each running request's next position keeps the room a
    /// preempted request's own pages gave back from being handed straight back to it while the
    /// requests that made it give way still grow into that room.
    ///
    /// The room is the one a shortage is decided by ([`Scheduler::room_now_holds`]): the slots
    /// the allocator places each page size in now, in the arena a `Grow` places that size in. A
    /// request resumes only when it can hold, together with the others, what it keeps holding,
    /// rather than resume into room its first step fits, fall short as its steps go on and give
    /// way again. Room that only a later change of the arenas makes, as the cells a compaction
    /// will empty, the read-only half of a dual arena or the shared pool's unmapped segments, is
    /// no room for it: a `Grow` places none of its pages there, so a request resumed into it
    /// falls short at its first step and, the newest request of its group, gives way again.
    ///
    /// With no request running on the group and nothing owed there, any request resumes: no
    /// other request's step can fall short against it, and its own shortage, if any, evicts the
    /// cached blocks no request holds or ends it when the whole cache cannot hold it
    /// ([`Scheduler::relieve`]).
    fn resume_fits(
        &self,
        id: RequestId,
        index: usize,
    ) -> Result<Option<bool>, super::super::Error> {
        let writes = self
            .requests
            .get(&id)
            .is_none_or(|entry| entry.binding.writes);
        // Each running request owes the pages of its record and its next position.
        let (mut wanted, running) =
            self.running_owed(index, Some(id), false, |record, reserved| {
                record.max(reserved) + 1
            });
        if !running && wanted.is_empty() {
            return Ok(Some(true));
        }
        let Some(held) = self.needs_places(index, self.waiting_record(id) + 1, writes) else {
            return Ok(None);
        };
        wanted.add_all(&held, 1);
        Ok(self.room_now_holds(&wanted).then_some(false))
    }

    /// The pages group `index` owes beyond what its running requests hold, and whether any
    /// request other than `exclude` runs there: the unplaced pages of its reservations in flight,
    /// loads and imports ([`Scheduler::scheduled_grow_places`]); for each running request, the
    /// pages of its context through position `through(record, reserved)` it has not reserved
    /// yet (`record` the positions of its record, `reserved` those its steps computed or
    /// reserved, none while it is being admitted or resumed), its overwritten contexts' pages
    /// among them until a placement gave it its live pages; and the pages of each running
    /// request's step that last found no room and has not been placed since
    /// (`ExecutionState::lacked`).
    fn running_owed(
        &self,
        index: usize,
        exclude: Option<RequestId>,
        imports_accounted_separately: bool,
        through: impl Fn(usize, usize) -> usize,
    ) -> (Places, bool) {
        let preempted = self.serving.preempted();
        let writes_of = |request: RequestId| {
            self.requests
                .get(&request)
                .is_none_or(|entry| entry.binding.writes)
        };
        let mut wanted = self.scheduled_grow_places(index);
        let mut running = false;
        for (&request, &home) in &self.requests.homes {
            if home != index || Some(request) == exclude || preempted.contains(&request) {
                continue;
            }
            // A request the serving machine no longer records has ended and holds nothing.
            if self.serving.requests().get(request).is_none() {
                continue;
            }
            running = true;
            if let Some(owed) = self.control.lacked(request) {
                wanted.add_all(&Places::from_page_places(owed), 1);
            }
            // The positions it reserved: none while it is being admitted or resumed (it is not
            // running yet, so the machine states no view of it).
            let reserved = self
                .serving
                .view(request)
                .map_or(0, |view| view.computed.saturating_add(view.in_flight));
            let through = through(self.record_len(request), reserved);
            let writes = writes_of(request);
            let (Some(whole), Some(reserved_places), Some(overwritten)) = (
                self.needs_places(index, through, writes),
                self.needs_places(index, reserved, writes),
                self.needs_places(index, 0, writes),
            ) else {
                continue;
            };
            // The overwritten contexts' pages count as held once a placement gave the request
            // its live pages (its strays name each at position 0), while its `Grow` that
            // places them waits for the pool, or while an active `ImportTransfer` whose tables
            // cover every overwritten class is already counted (`scheduled_grow_places` for
            // submitted transfers, and `unsubmitted_import_places_in` when the caller adds
            // unsubmitted transfers separately). A request admitted or resumed earlier in this
            // decision or a previous one, whose first step is still to be reserved, holds none
            // of them: a preemption gives back every live page and checkpoint, and its first
            // `Grow` places them anew. Counting them held would leave the room they take to the
            // next request resumed beside it, and both would fall short at their first steps.
            let places_overwritten = self.requests.get(&request).is_some_and(|entry| {
                self.arenas
                    .overwritten
                    .iter()
                    .all(|&class| entry.binding.strays.contains(&(class, 0)))
                    || entry.owner.is_some_and(|(owner, _)| {
                        self.control.growing_contains(owner.0)
                            || self
                                .handoff
                                .imports
                                .get(&owner)
                                .and_then(super::super::PendingImport::transfer)
                                .is_some_and(|transfer| {
                                    (imports_accounted_separately
                                        || transfer.submitted_at.is_some())
                                        && matches!(
                                            &transfer.request,
                                            runtime::Request::Import { tables, .. }
                                                if self.arenas.overwritten.iter().all(|&class| {
                                                    tables.iter().any(|&(c, _, count)| {
                                                        c == class && count > 0
                                                    })
                                                })
                                        )
                                })
                    })
            });
            // `needs_places` at no position counts only the overwritten contexts' pages, so
            // what lies beyond them is the appended contexts' blocks through `reserved`.
            let held = if places_overwritten {
                reserved_places
            } else {
                reserved_places.beyond(&overwritten)
            };
            wanted.add_all(&whole.beyond(&held), 1);
        }
        (wanted, running)
    }

    /// Guaranteed minimum writable placement on `rw` for waiting continuations queued in
    /// `self.requests.waiting` (`lend.is_some()`): each continuation that will land on a group
    /// placing in `rw` requires at least its live overwritten state page(s) plus one writable
    /// appended tail block regardless of prefix-cache adoption.
    ///
    /// When multiple DP groups in this scheduler use distinct `rw` arenas, attributes a waiting
    /// continuation to `rw` only when it already owns an adoptable follower holder on a group
    /// placing in `rw`, preventing one queued continuation from being double-counted across
    /// unrelated DP groups.
    pub(in crate::scheduler) fn waiting_continuation_places_in(&self, rw: u32) -> Places {
        let mut rw_groups = Vec::new();
        for index in 0..self.groups.len() {
            if self.group_places_in(index, rw) {
                rw_groups.push(index);
            }
        }
        let Some(&default_group) = rw_groups.first() else {
            return Places::default();
        };
        let covers_all_groups = rw_groups.len() == self.groups.len();
        let mut wanted = Places::default();
        for &id in &self.requests.waiting {
            let Some(entry) = self.requests.get(&id) else {
                continue;
            };
            if entry.input.lend.is_none() {
                continue;
            }
            let target_group = if covers_all_groups {
                Some(default_group)
            } else {
                entry.input.lend.as_ref().and_then(|lend| {
                    let endpoint = lend
                        .endpoint
                        .as_ref()
                        .filter(|at| Some(*at) != self.policy.config.storage.as_ref())
                        .cloned();
                    let key = (endpoint, lend.session, lend.owner);
                    self.handoff
                        .imports
                        .values()
                        .find(|pending| pending.follow_key().as_ref() == Some(&key))
                        .map(|pending| pending.home)
                        .filter(|home| rw_groups.contains(home))
                })
            };
            let Some(group_idx) = target_group else {
                continue;
            };
            let block = self.arenas.block_size.max(1);
            let lent_tokens = entry
                .input
                .lend
                .as_ref()
                .map_or(0, |lend| lend.tokens as usize);
            let overwritten_pages = 1u64 + u64::from(entry.binding.writes && lent_tokens >= block);
            for &class in &self.arenas.overwritten {
                if let Some(each) = self.class_places(group_idx, class) {
                    wanted.add_all(&each.for_arena(rw), overwritten_pages);
                }
            }
            let tail = self.block_places(group_idx).for_arena(rw);
            wanted.add_all(&tail, 1);
        }
        wanted
    }

    /// Upcoming overwritten-context checkpoint pages in `rw`: one checkpoint per active writing
    /// running request on groups placing in `rw` that already holds its live overwritten page(s)
    /// and does not already have a checkpoint `Grow` in flight.
    pub(in crate::scheduler) fn upcoming_overwritten_checkpoint_places(&self, rw: u32) -> Places {
        if self.arenas.overwritten.is_empty() {
            return Places::default();
        }
        let preempted = self.serving.preempted();
        let mut wanted = Places::default();
        for index in 0..self.groups.len() {
            if !self.group_places_in(index, rw) {
                continue;
            }
            let mut overwritten_rw = Places::default();
            for &class in &self.arenas.overwritten {
                if let Some(each) = self.class_places(index, class) {
                    overwritten_rw.add_all(&each.for_arena(rw), 1);
                }
            }
            if overwritten_rw.is_empty() {
                continue;
            }
            let mut upcoming_checkpoints = 0u64;
            for (&request, &home) in &self.requests.homes {
                if home != index || preempted.contains(&request) {
                    continue;
                }
                if self.serving.requests().get(request).is_none() {
                    continue;
                }
                let Some(entry) = self.requests.get(&request) else {
                    continue;
                };
                if !entry.binding.writes {
                    continue;
                }
                let has_live_overwritten = self
                    .arenas
                    .overwritten
                    .iter()
                    .all(|&class| entry.binding.strays.contains(&(class, 0)));
                if !has_live_overwritten {
                    continue;
                }
                let growing_checkpoint = self.control.growing_values().iter().any(|grow| {
                    grow.request() == request && {
                        let (base, top) = grow.positions();
                        self.checkpoint(request, base, top) > 0
                    }
                });
                if !growing_checkpoint {
                    upcoming_checkpoints = upcoming_checkpoints.saturating_add(1);
                }
            }
            if upcoming_checkpoints > 0 {
                wanted.add_all(&overwritten_rw, upcoming_checkpoints);
            }
        }
        wanted
    }

    /// Live unplaced per-size-class demand targeting writable dual-arena `rw` across all groups
    /// placing in `rw`:
    /// - currently scheduled unplaced batches (`exec.growing`, `tier.loading`, submitted
    ///   `handoff.imports`),
    /// - active unsubmitted / shortage-waiting `handoff.imports` (`Handoff` and `Moving`
    ///   transfers),
    /// - requests parked in shortage wait (`Serving::is_shortage_waiting`), and
    /// - waiting continuations queued in `self.requests.waiting` (`lend.is_some()`).
    ///
    /// Strictly narrower than [`Self::writable_next_block_places`] (which additionally retains
    /// future next-block appended pages and every active writing request's upcoming overwritten
    /// checkpoint to guard `RwToRo` shrinkage). Excluding hypothetical simultaneous future
    /// checkpoints from the proactive `RoToRw` trigger establishes a physics-derived
    /// non-overlapping deadband (`D_expand ⊂ D_retain < rw_keep < rw_high`) so `RoToRw` never
    /// inflates `kv_rw` past `RwToRo`'s threshold and oscillates across block boundaries.
    pub(in crate::scheduler) fn dual_rw_active_demand(&self, rw: u32) -> Places {
        let mut demand = Places::default();
        for index in 0..self.groups.len() {
            if !self.group_places_in(index, rw) {
                continue;
            }
            demand.add_all(&self.scheduled_grow_places(index).for_arena(rw), 1);
        }
        demand.add_all(&self.unsubmitted_import_places_in(rw), 1);
        demand.add_all(&self.deferred_shortage_places(rw), 1);
        demand.add_all(&self.waiting_continuation_places_in(rw), 1);
        demand
    }

    /// Pages every active workload on groups placing in `rw` owes in `rw` through its next block
    /// boundary:
    /// - scheduled unplaced batches (`exec.growing`, `tier.loading`, submitted `handoff.imports`),
    /// - running requests' next appended block and upcoming overwritten checkpoint (one per
    ///   active writing request without an in-flight checkpoint `Grow`),
    /// - unsubmitted / shortage-waiting `handoff.imports` (`Handoff` and `Moving` transfers)
    ///   using their exact post-adoption per-size-class `transfer.places`, and
    /// - waiting continuations queued in `self.requests.waiting` (`lend.is_some()`).
    ///
    /// Shared across [`Self::writable_unmet`] and [`Scheduler::dual_rw_reserve_bytes`] so `RwToRo`
    /// retains the true per-size-class working set + import headroom, while returning empty when
    /// idle so unused `rw` segments yield freely to `ro`.
    pub(in crate::scheduler) fn writable_next_block_places(&self, rw: u32) -> Places {
        let block = self.arenas.block_size.max(1);
        let mut wanted = Places::default();
        for index in 0..self.groups.len() {
            if !self.group_places_in(index, rw) {
                continue;
            }
            let (owed, _) = self.running_owed(index, None, true, |record, reserved| {
                record.max(reserved).next_multiple_of(block) + 1
            });
            for (&size, &pages) in owed.iter() {
                if size.0 == rw && pages > 0 {
                    wanted.add(size, pages);
                }
            }
        }
        wanted.add_all(&self.upcoming_overwritten_checkpoint_places(rw), 1);
        wanted.add_all(&self.unsubmitted_import_places_in(rw), 1);
        wanted.add_all(&self.waiting_continuation_places_in(rw), 1);
        wanted
    }

    /// Whether writable arena `rw` has demand its room would not meet once it gave `segments`
    /// whole segments of `segment_bytes` to its read-only partner, so that the partner evicts its
    /// own unheld blocks instead of taking them ([`Scheduler::grow_immutable`]). The demand of the
    /// groups placing pages in `rw`:
    ///
    /// - a running request waits for room there: its last step found none and has not been
    ///   placed since (`ExecutionState::lacked`);
    /// - a request that ran there and was preempted waits to be readmitted
    ///   ([`Scheduler::resumable_preempted`], of the requests a step launched): its pages come
    ///   back to `rw` when it resumes, and a segment taken meanwhile keeps it out;
    /// - the pages every running request owes through its next block
    ///   ([`Scheduler::writable_next_block_places`], including upcoming overwritten checkpoints)
    ///   are not placed, now and together, by `rw`'s free slots and cells beside pages of the
    ///   largest of their sizes that fill the segments given ([`Scheduler::room_now_holds`]).
    ///
    /// Requests of equal lengths that decode together reach their next blocks at the same step,
    /// and a page size is short whatever the arena's free bytes when no slot of it is vacant and
    /// no free run of cells takes it, so the owed pages are asked per page size at slot level,
    /// beside the cells the segments given take away. A segment the partner takes fills with the
    /// running requests' published blocks and does not come back before they end.
    pub(in crate::scheduler) fn writable_unmet(
        &self,
        rw: u32,
        segment_bytes: u64,
        segments: u64,
    ) -> bool {
        // The requests that ran and gave way, and wait to be readmitted: not those still to be
        // admitted for the first time, nor those whose blocks load from the host tier.
        let readmitting: Vec<RequestId> = self
            .resumable_preempted()
            .into_iter()
            .filter(|id| self.requests.get(id).is_some_and(|entry| entry.cursor.seen))
            .collect();
        for index in 0..self.groups.len() {
            if !self.group_places_in(index, rw) {
                continue;
            }
            let homed = |request: &RequestId| self.requests.homes.get(request) == Some(&index);
            let waiting = self.control.lacked_entries().any(|(request, pages)| {
                homed(&request)
                    && pages
                        .entries
                        .iter()
                        .any(|&((arena, _, _), count)| arena == rw && count > 0)
            });
            if waiting || readmitting.iter().any(homed) {
                return true;
            }
        }
        let mut wanted = self.writable_next_block_places(rw);
        // The largest page size owed stands for the segments given: pages of it that fill them.
        let Some(largest) = wanted
            .iter()
            .map(|(&size, _)| size)
            .max_by_key(|size| size.1)
        else {
            return false;
        };
        let given = segments
            .saturating_mul(segment_bytes)
            .div_ceil(largest.1.max(1));
        wanted.add(largest, given);
        !self.room_now_holds(&wanted)
    }

    /// Whether group `index` places pages of any context class in arena `arena`.
    fn group_places_in(&self, index: usize, arena: u32) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        self.arenas.contexts.iter().any(|&class| {
            group
                .regions(class)
                .iter()
                .any(|&region| self.arena(region) == arena)
        })
    }

    /// Whether the allocator places `places` (pages per size) now, each size in the arena its
    /// pages name: the slots of each size free now (`Fit::now`), the room a step's shortage is
    /// decided by ([`Scheduler::relieve`] counts `Fit::now` of `Allocator::room` for the arena a
    /// `Grow` places in). Asked read-only (`Allocator::room_readonly`, which records nothing and
    /// starts no compaction) in one call, so that sizes sharing an arena's free cells are counted
    /// together, each up to its pages. A deployment's own allocator answers no read-only
    /// question; for it the answer is `true`, as [`Scheduler::room_holds`] answers.
    fn room_now_holds(&self, places: &Places) -> bool {
        if places.is_empty() {
            return true;
        }
        let rooms: Vec<hlse::allocator::Room> = places
            .iter()
            .map(|(&(arena, bytes, align), &enough)| hlse::allocator::Room {
                arena,
                bytes,
                align,
                enough,
            })
            .collect();
        let Some(fits) = self.allocator.room_readonly(&rooms) else {
            return true;
        };
        rooms
            .iter()
            .zip(&fits)
            .all(|(room, fit)| fit.now >= room.enough)
    }

    /// Whether request `request`'s admissions read the prefix cache: its arrival did not fix it
    /// to skip reading it (`NewRequest::skip_reading_prefix_cache`), so each admission, a
    /// resumption's included, maps the deepest cached prefix of its record.
    fn reads_prefix_cache(&self, request: RequestId) -> bool {
        self.serving
            .slot(request)
            .and_then(|slot| self.serving.contexts().requests().get(slot))
            .is_some_and(|context| !context.skip_reading_prefix_cache)
    }

    /// The positions of request `request`'s record: its prompt and the tokens it generated.
    fn record_len(&self, request: RequestId) -> usize {
        self.serving
            .requests()
            .get(request)
            .map_or(0, |record| record.prompt.len() + record.generated.len())
    }

    /// The positions group `index`'s running requests are still to take there: of each, the
    /// positions of its record past those its steps computed or reserved, and the positions its
    /// `Grow` in flight reserved, which the pool has not placed yet and the group's free
    /// positions still count free.
    fn promised(&self, index: usize) -> usize {
        let unreserved: usize = self
            .requests
            .homes
            .iter()
            .filter(|(_, home)| **home == index)
            .filter_map(|(&request, _)| {
                let view = self.serving.view(request)?;
                let reserved = view.computed.saturating_add(view.in_flight);
                Some(self.record_len(request).saturating_sub(reserved))
            })
            .sum();
        let growing: usize = self
            .control
            .growing_values()
            .iter()
            .filter(|grow| grow.group() as usize == index)
            .map(|grow| {
                let (base, top) = grow.positions();
                top.saturating_sub(base)
            })
            .sum();

        unreserved.saturating_add(growing)
    }
}

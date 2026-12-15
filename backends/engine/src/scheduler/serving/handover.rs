//! The leaving epoch's side of an update's request-granular hand over (`Message::Holders`,
//! `Message::Fence`, `Message::Hand`, `Message::Unfence`).
//!
//! During an update every byte the new epoch of the deployment asks for comes from the epoch that
//! leaves. The engine head states, at the Storage Server's request, a release plan of each GPU:
//! the tail segments of its KV regions, tail first, each with its exact bytes and the requests that
//! hold it (`crate::process::updates::operations::handover`). This module answers the three
//! questions that plan needs of the scheduler that owns a region:
//!
//! - **Who holds a segment** ([`Scheduler::segment_holders`]). A page of the region is held by
//!   the running request that owns it, by the request whose lend owns it (the demanding epoch's
//!   import of that request releases it), or, for a cached block's page, by every running or lent
//!   request whose table maps the block. A cached block no request maps is held by nobody: the
//!   release demotes it to the host first. A page of any other owner (a shared-prefix helper of
//!   a seeding target) is no request's: the plan ends before its segment.
//! - **That a segment gains no holder** ([`Scheduler::fence`]). The planned tail is fenced: the
//!   allocator places no page at or past the fence, and no admission maps a cached block there
//!   while it stands, so a later plan binds no more requests to an object than an earlier one.
//! - **Hand one request over** ([`Scheduler::hand`]). The request stops at its next step
//!   boundary, the pool moves every page its owner holds to the host arena of the switch, and the
//!   request lends its committed positions; the demanding epoch's import reads them from the host.
//!   The request then holds nothing in the leaving epoch's device memory, which is what the
//!   Storage Server's `CommandDone` states. A request a drain lent already has only its lent
//!   owner's pages moved. The request's `Migratable` terminal is held until the leaving epoch's
//!   drain begins or the update ends ([`Scheduler::release_handed`]), so the daemon routes its
//!   continuation to the engine that serves then, never back to this epoch while it still serves
//!   beside the target.

use std::collections::{BTreeSet, HashMap};

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::handoff::{
    RequestHandoverInput, RequestHandoverOutcome, RequestHandoverOutput, SwapOutcome,
};
use hlse_core::serving::Input;
use proto::request::{Event, RequestId};
use storage::Key;
use storage::protocol::{CachedBlock, RequestKey};
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;
use super::super::catalogue::FastBuildHasher;
use super::super::types::{Handed, Reservations, SegmentHolders};

/// Event-driven waiter for `Message::WaitRelocateClear`: woken from `handle_freed` as soon as no
/// held page in its arena satisfies `page_blocks_relocation`.
pub(in crate::scheduler) struct RelocateWait {
    borrowed: Vec<(u64, u64)>,
    movers: Vec<(u64, u64, u64)>,
    reply: Sender<bool>,
}

/// Pure I/O reply channels for an active request handover; all protocol phases and terminal-hold
/// gating live inside [`hlse_core::handoff::RequestHandover`].
pub(in crate::scheduler) struct HandoverChannels {
    /// The command that drives the hand over: told [`Handed::Lent`] once the lend stands, and
    /// [`Handed::Done`] or [`Handed::Failed`] at the end.
    reply: Sender<Handed>,
    /// Additional commands that named the same request while this hand over is already under way
    /// (for instance, a tensor-parallel request spanning several GPUs): each waits for the same
    /// hand over to end and receives its final [`Handed::Done`] or [`Handed::Failed`].
    waiters: Vec<Sender<Handed>>,
}

/// Physical layout metadata for a standing lend (home group and shared published blocks); all
/// protocol flags (`swapped`, `handed`, key, request) live inside
/// [`hlse_core::handoff::RequestHandover`].
pub(in crate::scheduler) struct LentMeta {
    /// The group whose arenas hold the lent owner's pages.
    pub(in crate::scheduler) home: usize,
    /// The published blocks the lent owner's table maps, each with its context class.
    pub(in crate::scheduler) shared: HashMap<Key, u8, FastBuildHasher>,
}

impl Scheduler {
    /// The name across epochs of request `id`: the epoch that first admitted it and the number
    /// that epoch gave it (`CacheResume`, set for every entry at its arrival).
    pub(in crate::scheduler) fn request_key(&self, id: RequestId) -> Option<RequestKey> {
        let resume = self.requests.get(&id)?.input.cache.resume.as_ref()?;
        Some(RequestKey {
            origin: resume.epoch,
            request: resume.request_id,
        })
    }

    /// `Message::Holders`: the holders of each tail segment of region `region` whose byte starts
    /// are `starts` (ascending; the last segment runs to the region's end), from the allocator's
    /// pages and the cached blocks `blocks` the pool resolved by address past `starts[0]`.
    pub(in crate::scheduler) fn segment_holders(
        &mut self,
        region: u8,
        starts: &[u64],
        blocks: &[CachedBlock],
        reply: Sender<Vec<SegmentHolders>>,
    ) {
        let mut segments: Vec<SegmentHolders> = vec![SegmentHolders::default(); starts.len()];
        let Some(&first) = starts.first() else {
            let _ = reply.send(segments);
            return;
        };
        let arena = u32::from(region);
        let segment_of = |offset: u64| {
            starts
                .partition_point(|&start| start <= offset)
                .checked_sub(1)
        };

        // Who maps each published block: the running requests by their tables, the lent
        // requests by the tables their lends keep.
        let running = self.running_owners();
        let mut mappers: HashMap<Key, Vec<(RequestKey, bool)>, FastBuildHasher> =
            HashMap::default();
        for &id in running.values() {
            let (Some(entry), Some(key)) = (self.requests.get(&id), self.request_key(id)) else {
                continue;
            };
            for (_, &block) in entry.binding.shared.iter() {
                mappers.entry(block).or_default().push((key, false));
            }
        }
        // Include blocks whose `Request::Commit` batch is still in flight in `blocks.publishes`:
        // the buffer pool may already have published and pinned the block under the committing
        // owner (`refs == 2`) before the enclosing `Publish` batch completes `publish.learned()`
        // and updates `entry.binding.shared`.
        for (owner, block) in self.blocks.publishes.in_flight_owner_keys() {
            if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                mappers.entry(block).or_default().push((key, false));
            }
        }
        for (&owner, meta) in &self.handoff.lent_meta {
            let Some(key) = self.handoff.handover.lent_key(owner.0) else {
                continue;
            };
            for &block in meta.shared.keys() {
                mappers.entry(block).or_default().push((key, true));
            }
        }

        let cached: HashMap<u64, Key> = blocks
            .iter()
            .map(|block| (block.offset, block.key))
            .collect();
        let mut foreign: BTreeSet<OwnerId> = BTreeSet::new();
        let active_fence = self.arenas.fences.get(&arena).cloned();
        let mut fenced_keys: std::collections::HashSet<Key> = std::collections::HashSet::new();
        for (offset, bytes, owner) in self.allocator.held_past(arena, first) {
            if owner.is_none()
                && let Some(ranges) = active_fence.as_deref()
                && hlse::allocator::slab::overlaps_fenced(offset, bytes, ranges)
                && let Some(&block) = cached.get(&offset)
            {
                fenced_keys.insert(block);
            }
            // A page that starts below the first segment and crosses into it is held there.
            let Some(index) = segment_of(offset.max(first)) else {
                continue;
            };
            let segment = &mut segments[index];
            match owner {
                Some(owner) => {
                    if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                        segment.holders.push((key, false));
                    } else if let Some(key) = self.handoff.handover.lent_key(owner.0) {
                        segment.holders.push((key, true));
                    } else {
                        segment.foreign = true;
                        foreign.insert(owner);
                    }
                }
                None => {
                    if let Some(block) = cached.get(&offset)
                        && let Some(found) = mappers.get(block)
                    {
                        segment.holders.extend(found.iter().copied());
                    }
                }
            }
        }
        if active_fence.is_some() {
            self.apply_arena_fenced_keys(arena, fenced_keys);
            if self.arenas.fenced_pending.remove(&arena) {
                self.admit();
            }
        }
        for segment in &mut segments {
            segment.holders.sort_unstable();
            segment.holders.dedup_by_key(|(key, _)| *key);
        }
        if !foreign.is_empty() {
            self.log_foreign_owners(region, &foreign);
        }
        let _ = reply.send(segments);
    }

    /// States what the owners of a region's tail pages are that no running or lent request is:
    /// for each, the request whose entry names it, if any, and whether that request ended, is
    /// preempted, or waits.
    fn log_foreign_owners(&self, region: u8, foreign: &BTreeSet<OwnerId>) {
        let preempted: BTreeSet<RequestId> = self.serving.preempted().into_iter().collect();
        let described: Vec<String> = foreign
            .iter()
            .map(|&owner| {
                let request = self
                    .requests
                    .iter()
                    .find(|(_, entry)| entry.owner.is_some_and(|(held, _)| held == owner));
                match request {
                    Some((id, entry)) => format!(
                        "{}:request={} ended={} preempted={} waiting={}",
                        owner.0,
                        id.0,
                        entry.delivery.ended,
                        preempted.contains(id),
                        self.requests.waiting.contains(id)
                    ),
                    None => format!("{}:no request", owner.0),
                }
            })
            .collect();
        tracing::info!(
            region,
            owners = foreign.len(),
            described = ?described,
            "owners that are no running or lent request hold pages of a release plan's tail"
        );
    }

    /// Whether a page `[offset, offset + bytes)` in `arena` blocks a relocation: it overlaps any
    /// `borrowed` byte range, or it overlaps a mover slot `(slot_start, slot_end, shift)` in
    /// `movers` and is either fixed or not wholly relocatable within
    /// `[slot_start.max(shift), slot_end)`.
    fn page_blocks_relocation(
        &self,
        arena: u32,
        offset: u64,
        bytes: u64,
        borrowed: &[(u64, u64)],
        movers: &[(u64, u64, u64)],
    ) -> bool {
        let end = offset.saturating_add(bytes);
        if borrowed
            .iter()
            .any(|&(b_start, b_end)| offset < b_end && end > b_start)
        {
            return true;
        }
        for &(slot_start, slot_end, shift) in movers {
            if offset < slot_end && end > slot_start {
                let relocatable = offset >= slot_start
                    && end <= slot_end
                    && offset >= shift
                    && !self.allocator.is_fixed(arena, offset);
                if !relocatable {
                    return true;
                }
            }
        }
        false
    }

    /// Whether any page currently held in `arena` blocks a relocation over `borrowed` and `movers`.
    fn has_relocate_blocking_pages(
        &self,
        arena: u32,
        borrowed: &[(u64, u64)],
        movers: &[(u64, u64, u64)],
    ) -> bool {
        let Some(first) = borrowed
            .iter()
            .map(|&(start, _)| start)
            .chain(movers.iter().map(|&(start, _, _)| start))
            .min()
        else {
            return false;
        };
        self.allocator
            .held_past(arena, first)
            .into_iter()
            .any(|(offset, bytes, _)| {
                self.page_blocks_relocation(arena, offset, bytes, borrowed, movers)
            })
    }

    /// `Message::WaitRelocateClear`: answers `true` once no page in `region` blocks relocation
    /// over `borrowed` and `movers` (immediately when already clear, otherwise event-driven from
    /// `handle_freed` as in-flight `DemoteUnheld` evictions complete).
    pub(in crate::scheduler) fn wait_relocate_clear(
        &mut self,
        region: u8,
        borrowed: Vec<(u64, u64)>,
        movers: Vec<(u64, u64, u64)>,
        reply: Sender<bool>,
    ) {
        let arena = u32::from(region);
        if !self.has_relocate_blocking_pages(arena, &borrowed, &movers) {
            let _ = reply.send(true);
            return;
        }
        self.handoff
            .relocate_waits
            .entry(arena)
            .or_default()
            .push(RelocateWait {
                borrowed,
                movers,
                reply,
            });
    }

    /// Re-checks event-driven `Message::WaitRelocateClear` waiters for every arena touched by
    /// newly freed pages.
    pub(in crate::scheduler) fn check_relocate_waits(&mut self, pages: &[runtime::Page]) {
        if self.handoff.relocate_waits.is_empty() {
            return;
        }
        let mut arenas: Vec<u32> = Vec::new();
        for page in pages {
            if self.handoff.relocate_waits.contains_key(&page.arena)
                && !arenas.contains(&page.arena)
            {
                arenas.push(page.arena);
            }
        }
        for arena in arenas {
            let Some(waiters) = self.handoff.relocate_waits.remove(&arena) else {
                continue;
            };
            let mut still_waiting = Vec::new();
            for waiter in waiters {
                if self.has_relocate_blocking_pages(arena, &waiter.borrowed, &waiter.movers) {
                    still_waiting.push(waiter);
                } else {
                    let _ = waiter.reply.send(true);
                }
            }
            if !still_waiting.is_empty() {
                self.handoff.relocate_waits.insert(arena, still_waiting);
            }
        }
    }

    /// `Message::RelocatePages`: returns the descending byte offsets of pages in `region` that
    /// block a relocation (overlapping `borrowed` slots, or fixed / boundary-crossing / reserved
    /// in `movers`).
    pub(in crate::scheduler) fn relocate_pages(
        &self,
        region: u8,
        borrowed: &[(u64, u64)],
        movers: &[(u64, u64, u64)],
        reply: Sender<storage::protocol::TailPages>,
    ) {
        let arena = u32::from(region);
        let floor = borrowed
            .iter()
            .map(|&(start, _)| start)
            .chain(movers.iter().map(|&(start, _, _)| start))
            .min();
        let mut offsets: Vec<u64> = match floor {
            Some(first) => self
                .allocator
                .held_past(arena, first)
                .into_iter()
                .filter(|&(offset, bytes, _)| {
                    self.page_blocks_relocation(arena, offset, bytes, borrowed, movers)
                })
                .map(|(offset, _, _)| offset)
                .collect(),
            None => Vec::new(),
        };
        offsets.sort_unstable_by(|a, b| b.cmp(a));
        let _ = reply.send(storage::protocol::TailPages {
            arena,
            groups: self
                .groups
                .iter()
                .map(super::super::WorkerGroup::id)
                .collect(),
            offsets,
        });
    }

    /// `Message::RelocateHolders`: returns the holders of pages in `region` that block a
    /// relocation (overlapping `borrowed` slots, or fixed / boundary-crossing / reserved in
    /// `movers`), resolving unowned pages through `blocks`.
    pub(in crate::scheduler) fn relocate_holders(
        &mut self,
        region: u8,
        borrowed: &[(u64, u64)],
        movers: &[(u64, u64, u64)],
        blocks: &[CachedBlock],
        reply: Sender<SegmentHolders>,
    ) {
        let mut segment = SegmentHolders::default();
        let floor = borrowed
            .iter()
            .map(|&(start, _)| start)
            .chain(movers.iter().map(|&(start, _, _)| start))
            .min();
        let Some(first) = floor else {
            let _ = reply.send(segment);
            return;
        };
        let arena = u32::from(region);
        let running = self.running_owners();
        let mut mappers: HashMap<Key, Vec<(RequestKey, bool)>, FastBuildHasher> =
            HashMap::default();
        for &id in running.values() {
            let (Some(entry), Some(key)) = (self.requests.get(&id), self.request_key(id)) else {
                continue;
            };
            for (_, &block) in entry.binding.shared.iter() {
                mappers.entry(block).or_default().push((key, false));
            }
        }
        // Include blocks whose `Request::Commit` batch is still in flight in `blocks.publishes`:
        // the buffer pool may already have published and pinned the block under the committing
        // owner (`refs == 2`) before the enclosing `Publish` batch completes `publish.learned()`
        // and updates `entry.binding.shared`.
        for (owner, block) in self.blocks.publishes.in_flight_owner_keys() {
            if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                mappers.entry(block).or_default().push((key, false));
            }
        }
        for (&owner, meta) in &self.handoff.lent_meta {
            if let Some(key) = self.handoff.handover.lent_key(owner.0) {
                for &block in meta.shared.keys() {
                    mappers.entry(block).or_default().push((key, true));
                }
            }
        }
        let cached: HashMap<u64, Key> = blocks
            .iter()
            .map(|block| (block.offset, block.key))
            .collect();
        let mut foreign: BTreeSet<OwnerId> = BTreeSet::new();
        let active_fence = self.arenas.fences.get(&arena).cloned();
        let mut fenced_keys: std::collections::HashSet<Key> = std::collections::HashSet::new();
        for (offset, bytes, owner) in self.allocator.held_past(arena, first) {
            if owner.is_none()
                && let Some(ranges) = active_fence.as_deref()
                && hlse::allocator::slab::overlaps_fenced(offset, bytes, ranges)
                && let Some(&block) = cached.get(&offset)
            {
                fenced_keys.insert(block);
            }
            if !self.page_blocks_relocation(arena, offset, bytes, borrowed, movers) {
                continue;
            }
            match owner {
                Some(owner) => {
                    if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                        segment.holders.push((key, false));
                    } else if let Some(key) = self.handoff.handover.lent_key(owner.0) {
                        segment.holders.push((key, true));
                    } else {
                        segment.foreign = true;
                        foreign.insert(owner);
                    }
                }
                None => {
                    if let Some(block) = cached.get(&offset)
                        && let Some(found) = mappers.get(block)
                    {
                        segment.holders.extend(found.iter().copied());
                    }
                }
            }
        }
        if active_fence.is_some() {
            self.apply_arena_fenced_keys(arena, fenced_keys);
            if self.arenas.fenced_pending.remove(&arena) {
                self.admit();
            }
        }
        segment.holders.sort_unstable();
        segment.holders.dedup_by_key(|(key, _)| *key);
        if !foreign.is_empty() {
            self.log_foreign_owners(region, &foreign);
        }
        let _ = reply.send(segment);
    }

    /// Marks every worker group that uses `arena` as needing an urgent carrier batch so the pool
    /// advances and asks the scheduler's next `migrate` upcall promptly.
    pub(in crate::scheduler) fn mark_relocation_carriers(&mut self, arena: u32) {
        let groups: Vec<runtime::GroupId> = self
            .groups
            .iter()
            .filter(|group| {
                self.arenas.contexts.iter().any(|&class| {
                    group
                        .regions(class)
                        .iter()
                        .any(|&region| self.arena(region) == arena)
                })
            })
            .map(super::super::WorkerGroup::id)
            .collect();
        for group in groups {
            self.control
                .take(hlse_core::serving::ControlInput::MarkCarrier {
                    group: u32::from(group.0),
                    urgent: true,
                });
        }
    }

    /// `Message::Relocate`: atomically lowers `region`'s allocator bound to `new_units`, adopts
    /// every movable page in `windows` (`(src_start, src_end, shift)`) at its alias destination
    /// `offset - shift`, lifts the hole fence, queues all relocation moves for the next `migrate`
    /// upcall, and signals `drained` once no held page ends past `new_units`.
    pub(in crate::scheduler) fn relocate(
        &mut self,
        region: u8,
        new_units: u32,
        windows: Vec<(u64, u64, u64)>,
        drained: Sender<()>,
    ) {
        let arena = u32::from(region);
        let new_bytes = u64::from(new_units).saturating_mul(self.part(arena));
        self.arenas.fences.remove(&arena);
        self.arenas.fenced_pending.remove(&arena);
        self.apply_arena_fenced_keys(arena, std::collections::HashSet::new());
        match self.allocator.relocate(arena, new_bytes, windows, drained) {
            Ok(has_moves) => {
                if has_moves {
                    self.mark_relocation_carriers(arena);
                }
                self.admit();
            }
            Err(fault) => self.fail(super::super::types::Error::Schedule(fault)),
        }
    }

    /// Replaces the exact set of cached-block keys fenced in `Contexts` for `arena`, fencing
    /// newly covered keys and unfencing keys no longer covered by any active fenced arena of a
    /// group.
    pub(in crate::scheduler) fn apply_arena_fenced_keys(
        &mut self,
        arena: u32,
        next: std::collections::HashSet<Key>,
    ) {
        let prev = self.arenas.fenced_keys.remove(&arena).unwrap_or_default();
        let to_fence: Vec<hlse_core::key::Key> = next
            .difference(&prev)
            .map(|k| hlse_core::key::Key(k.0))
            .collect();
        let removed: Vec<Key> = prev.difference(&next).copied().collect();
        if !next.is_empty() {
            self.arenas.fenced_keys.insert(arena, next);
        }
        if to_fence.is_empty() && removed.is_empty() {
            return;
        }
        let groups: Vec<usize> = (0..self.groups.len())
            .filter(|&index| {
                self.arenas.contexts.iter().any(|&class| {
                    self.groups[index]
                        .regions(class)
                        .iter()
                        .any(|&region| self.arena(region) == arena)
                })
            })
            .collect();
        for g in groups {
            if !to_fence.is_empty() {
                self.take(Input::SetFenced {
                    group: g as hlse_core::fault::GroupId,
                    keys: to_fence.clone(),
                    fenced: true,
                });
            }
            if !removed.is_empty() {
                let to_unfence: Vec<hlse_core::key::Key> = removed
                    .iter()
                    .filter(|key| {
                        !self.arenas.contexts.iter().any(|&class| {
                            self.groups[g].regions(class).iter().any(|&region| {
                                let other = self.arena(region);
                                other != arena
                                    && self
                                        .arenas
                                        .fenced_keys
                                        .get(&other)
                                        .is_some_and(|keys| keys.contains(key))
                            })
                        })
                    })
                    .map(|k| hlse_core::key::Key(k.0))
                    .collect();
                if !to_unfence.is_empty() {
                    self.take(Input::SetFenced {
                        group: g as hlse_core::fault::GroupId,
                        keys: to_unfence,
                        fenced: false,
                    });
                }
            }
        }
    }

    /// Marks one newly published cached block `key` whose page overlaps `arena`'s active fence as
    /// fenced in `Contexts` across every group using `arena`.
    pub(in crate::scheduler) fn fence_arena_key(&mut self, arena: u32, key: Key) {
        if !self
            .arenas
            .fenced_keys
            .entry(arena)
            .or_default()
            .insert(key)
        {
            return;
        }
        let groups: Vec<usize> = (0..self.groups.len())
            .filter(|&index| {
                self.arenas.contexts.iter().any(|&class| {
                    self.groups[index]
                        .regions(class)
                        .iter()
                        .any(|&region| self.arena(region) == arena)
                })
            })
            .collect();
        for g in groups {
            self.take(Input::SetFenced {
                group: g as hlse_core::fault::GroupId,
                keys: vec![hlse_core::key::Key(key.0)],
                fenced: true,
            });
        }
    }

    /// `Message::Fence`: from now on arena `region` places no page overlapping any byte interval
    /// in `ranges` and cached blocks overlapping those intervals are fenced in `Contexts`, so no
    /// object of the release plan gains a holder while resident blocks outside the fence remain
    /// readable; an empty `ranges` lifts the arena's fence. A later fence replaces it.
    pub(in crate::scheduler) fn set_fence(&mut self, region: u8, ranges: Vec<(u64, u64)>) {
        let arena = u32::from(region);
        let normalized = hlse::allocator::slab::normalize_fenced(&ranges);
        let lifted = normalized.is_empty();
        if lifted {
            self.arenas.fences.remove(&arena);
            self.arenas.fenced_pending.remove(&arena);
            self.apply_arena_fenced_keys(arena, std::collections::HashSet::new());
        } else {
            self.arenas.fences.insert(arena, normalized.clone());
            if self.allocator.has_unowned_in_ranges(arena, &normalized) {
                self.arenas.fenced_pending.insert(arena);
            } else {
                self.arenas.fenced_pending.remove(&arena);
                self.apply_arena_fenced_keys(arena, std::collections::HashSet::new());
            }
        }
        self.allocator.set_fences(arena, normalized);
        if lifted {
            self.expand_donor_freed(arena);
            self.wake_short_imports();
            if self.serving.shortage_waiting() > 0 {
                self.take(Input::WakeShortage { group: None });
                self.perform();
            }
            self.admit();
            self.refill();
        }
    }

    /// `Message::Unfence`: no release plan currently stands on any GPU of this epoch, so every
    /// fence is lifted while an outstanding bound keeps its own limit. Terminals of handed
    /// requests stay held until the switch actually ends ([`Self::end_handover_switch`]) or this
    /// epoch drains ([`Self::drain`]), so a `LiftReclaim` between allocation waves of a starting
    /// target never sends a handed request back to this still-serving epoch.
    pub(in crate::scheduler) fn unfence(&mut self) {
        let fenced: Vec<u32> = self.arenas.fences.drain().map(|(arena, _)| arena).collect();
        for arena in fenced {
            self.arenas.fenced_pending.remove(&arena);
            self.apply_arena_fenced_keys(arena, std::collections::HashSet::new());
            self.allocator.set_fences(arena, Vec::new());
            self.expand_donor_freed(arena);
        }
        self.wake_short_imports();
        if self.serving.shortage_waiting() > 0 {
            self.take(Input::WakeShortage { group: None });
            self.perform();
        }
        self.admit();
        self.refill();
    }

    /// Drives `self.handoff.handover` with `input` and performs every output it emits.
    fn drive_handover(
        &mut self,
        input: RequestHandoverInput,
        mut incoming_reply: Option<Sender<Handed>>,
        mut swap_reservations: Option<Reservations>,
        fail_reason: Option<&str>,
        mut incoming_terminal: Option<Event>,
        direct_terminal: bool,
    ) -> Option<Event> {
        self.handoff.handover.take(input);
        let outputs = hlse_core::machine::drain(&mut self.handoff.handover);
        let mut send_now = None;
        let mut lent_any = false;
        let mut check_drain = false;
        for output in outputs {
            match output {
                RequestHandoverOutput::CoalesceWaiter { request } => {
                    if let Some(reply) = incoming_reply.take()
                        && let Some(channels) =
                            self.handoff.handover_channels.get_mut(&RequestId(request))
                    {
                        channels.waiters.push(reply);
                    }
                }
                RequestHandoverOutput::ImmediateDone { .. } => {
                    if let Some(reply) = incoming_reply.take() {
                        let _ = reply.send(Handed::Done);
                    }
                }
                RequestHandoverOutput::ImmediateAbsent { .. } => {
                    if let Some(reply) = incoming_reply.take() {
                        let _ = reply.send(Handed::Absent);
                    }
                }
                RequestHandoverOutput::StartDriver { request, key } => {
                    tracing::info!(
                        request,
                        origin = key.origin,
                        number = key.request,
                        "a request is handed over to the deployment's other epoch"
                    );
                    if let Some(reply) = incoming_reply.take() {
                        self.handoff.handover_channels.insert(
                            RequestId(request),
                            HandoverChannels {
                                reply,
                                waiters: Vec::new(),
                            },
                        );
                    }
                }
                RequestHandoverOutput::StartLentDriver { request, owner } => {
                    if let Some(reply) = incoming_reply.take() {
                        self.handoff.handover_channels.insert(
                            RequestId(request),
                            HandoverChannels {
                                reply,
                                waiters: Vec::new(),
                            },
                        );
                    }
                    self.tell_lent(RequestId(request), OwnerId(owner));
                }
                RequestHandoverOutput::SubmitLend { request } => {
                    self.take(Input::Lend {
                        request: RequestId(request),
                    });
                    lent_any = true;
                }
                RequestHandoverOutput::TellLent { request, owner } => {
                    self.tell_lent(RequestId(request), OwnerId(owner));
                }
                RequestHandoverOutput::SubmitSwapOut { request, owner } => {
                    if let Some(reservations) = swap_reservations.take() {
                        tracing::info!(
                            request,
                            owner,
                            "a handed request's pages are swapped out to the host"
                        );
                        self.pair.submit(runtime::Request::SwapOut {
                            owner: OwnerId(owner),
                            reservations: reservations.pairs(),
                        });
                    }
                }
                RequestHandoverOutput::ReleaseHeldQuestions { request } => {
                    self.release_held(RequestId(request));
                }
                RequestHandoverOutput::HoldTerminal { request } => {
                    if let Some(terminal) = incoming_terminal.take() {
                        self.handoff
                            .held_terminals
                            .insert(RequestId(request), terminal);
                    }
                }
                RequestHandoverOutput::SendTerminal { .. } => {
                    send_now = incoming_terminal.take();
                }
                RequestHandoverOutput::ReleaseTerminal { request } => {
                    let id = RequestId(request);
                    if let Some(terminal) = self.handoff.held_terminals.remove(&id) {
                        if direct_terminal {
                            self.obs.send_direct(id, terminal);
                        } else {
                            self.send_unheld(id, terminal);
                        }
                    }
                }
                RequestHandoverOutput::Finish { request, outcome } => {
                    let id = RequestId(request);
                    let handed = match outcome {
                        RequestHandoverOutcome::Done => Handed::Done,
                        RequestHandoverOutcome::Failed => {
                            let reason = fail_reason.map(ToOwned::to_owned).unwrap_or_else(|| {
                                format!("handing request {request} over failed")
                            });
                            tracing::warn!(request, %reason, "handing a request over failed");
                            Handed::Failed(reason)
                        }
                    };
                    if let Some(channels) = self.handoff.handover_channels.remove(&id) {
                        for waiter in channels.waiters {
                            let _ = waiter.send(handed.clone());
                        }
                        let _ = channels.reply.send(handed);
                    }
                }
                RequestHandoverOutput::CheckDrain => {
                    check_drain = true;
                }
            }
        }
        if lent_any {
            self.perform();
        }
        if check_drain {
            self.respond_to_drain();
        }
        send_now
    }

    /// `Message::ReleaseHanded`: the switch ended while this epoch keeps serving (the update
    /// rolled back or the other epoch left). Lifts any remaining fence and feeds
    /// [`RequestHandoverInput::EndSwitch`].
    pub(in crate::scheduler) fn end_handover_switch(&mut self) {
        self.unfence();
        self.drive_handover(
            RequestHandoverInput::EndSwitch,
            None,
            None,
            None,
            None,
            false,
        );
    }

    /// `Message::Hand`: hands the request named `key` over to the deployment's other epoch.
    /// `reply` is told [`Handed::Lent`] once the request's lend stands, with the host units its
    /// swap-out takes, and [`Handed::Done`] once the request holds nothing in this epoch's
    /// device memory; [`Handed::Absent`] at once when this scheduler holds no page of it.
    pub(in crate::scheduler) fn hand(&mut self, key: RequestKey, reply: Sender<Handed>) {
        let running = self
            .running_owners()
            .into_values()
            .find(|&id| self.request_key(id) == Some(key))
            .map(|id| id.0);
        self.drive_handover(
            RequestHandoverInput::Hand { key, running },
            Some(reply),
            None,
            None,
            None,
            false,
        );
        self.hand_idle();
    }

    /// `Message::Lends`: the requests whose lends stand now, by their names across epochs.
    pub(in crate::scheduler) fn standing_lends(&self) -> Vec<RequestKey> {
        self.handoff.handover.standing_lends()
    }

    /// Whether request `id` is being handed over: it forms no new step.
    pub(in crate::scheduler) fn is_handing(&self, id: RequestId) -> bool {
        self.handoff.handover.is_handing(id.0)
    }

    /// Lends every stopping request whose steps in flight landed. A request that ended meanwhile
    /// holds nothing any more, and its hand over is done.
    pub(in crate::scheduler) fn hand_idle(&mut self) {
        let stopping = self.handoff.handover.stopping_requests();
        if stopping.is_empty() {
            return;
        }
        let preemptible = self.serving.preemptible();
        for request in stopping {
            let id = RequestId(request);
            if self.serving.view(id).is_none() {
                self.drive_handover(
                    RequestHandoverInput::RequestGone { request },
                    None,
                    None,
                    None,
                    None,
                    false,
                );
                continue;
            }
            if !preemptible.contains(&id) || self.has_in_flight_pins(id) {
                continue;
            }
            self.drive_handover(
                RequestHandoverInput::BeginLend { request },
                None,
                None,
                None,
                None,
                false,
            );
        }
    }

    /// Whether the lend of request `id` is a hand over's: it migrates as a drain's does.
    pub(in crate::scheduler) fn lends_for_hand(&self, id: RequestId) -> bool {
        self.handoff.handover.is_lending(id.0)
    }

    /// The pool answered the lend of request `id`: it stands under `owner`, or it was refused
    /// (`None`).
    pub(in crate::scheduler) fn hand_lent(&mut self, id: RequestId, owner: Option<OwnerId>) {
        let reason = format!("the pool refused the lend of handed request {}", id.0);
        self.drive_handover(
            RequestHandoverInput::LendAnswered {
                request: id.0,
                owner: owner.map(|o| o.0),
            },
            None,
            None,
            Some(&reason),
            None,
            false,
        );
    }

    /// Tells the head of handed request `id` that the lend of `owner` stands, with the host units
    /// of each context class its swap-out takes.
    fn tell_lent(&mut self, id: RequestId, owner: OwnerId) {
        let Some(meta) = self.handoff.lent_meta.get(&owner) else {
            let reason = format!("the lend of handed request {} is not recorded", id.0);
            if let Some(channels) = self.handoff.handover_channels.remove(&id) {
                let failure = Handed::Failed(reason);
                for waiter in channels.waiters {
                    let _ = waiter.send(failure.clone());
                }
                let _ = channels.reply.send(failure);
            }
            return;
        };
        let mut units = self.private_units(owner, meta.home);
        for &class in meta.shared.values() {
            add_units(&mut units, class, 1);
        }
        if let Some(channels) = self.handoff.handover_channels.get(&id) {
            let _ = channels.reply.send(Handed::Lent { units });
        }
    }

    /// The pages of each context class `owner` holds in the arenas of group `home`: the private
    /// host blocks its swap-out takes.
    fn private_units(&self, owner: OwnerId, home: usize) -> Vec<u32> {
        let mut units = Vec::new();
        let Some(group) = self.groups.get(home) else {
            return units;
        };
        for &class in &self.arenas.contexts {
            let pages: usize = group
                .regions(class)
                .iter()
                .map(|&region| self.allocator.owned_pages(self.arena(region), owner))
                .sum();
            add_units(&mut units, class, u32::try_from(pages).unwrap_or(u32::MAX));
        }
        units
    }

    /// `Message::SwapOut`: the head answered [`Handed::Lent`] for the handed request named `key`.
    pub(in crate::scheduler) fn swap_out(
        &mut self,
        key: RequestKey,
        reservations: Result<Reservations, String>,
    ) {
        match reservations {
            Ok(reservations) => {
                self.drive_handover(
                    RequestHandoverInput::SwapOut {
                        key,
                        reserved: true,
                    },
                    None,
                    Some(reservations),
                    None,
                    None,
                    false,
                );
            }
            Err(reason) => {
                self.drive_handover(
                    RequestHandoverInput::SwapOut {
                        key,
                        reserved: false,
                    },
                    None,
                    None,
                    Some(&reason),
                    None,
                    false,
                );
            }
        }
    }

    /// The pool answered the swap-out of `owner`.
    pub(in crate::scheduler) fn swapped_out(&mut self, owner: OwnerId, completion: &Completion) {
        let (outcome, reason) = match completion {
            Completion::Done => (SwapOutcome::Done, None),
            Completion::Refused {
                cause: runtime::Cause::Copy,
            } => {
                tracing::info!(
                    owner = owner.0,
                    "an import reads the lend already: its pages leave as it returns the lend"
                );
                (SwapOutcome::Reading, None)
            }
            other => (
                SwapOutcome::Failed,
                Some(format!(
                    "the pool answered the swap-out of lent owner {} with {other:?}",
                    owner.0
                )),
            ),
        };
        let swapped_done = matches!(outcome, SwapOutcome::Done);
        self.drive_handover(
            RequestHandoverInput::SwapAnswered {
                owner: owner.0,
                outcome,
            },
            None,
            None,
            reason.as_deref(),
            None,
            false,
        );
        // Swapping a lent owner out to the host drops its device reference on shared cached blocks
        // (`refs: 2 -> 1`) without emitting `Completion::Freed` for those blocks; wake non-reclaim
        // bounds (`BoundMode::Wait`, `BoundMode::Compact`, `hold_shrink`) to re-probe `SetTarget`.
        if swapped_done {
            self.wake_non_reclaim_bounds();
        }
    }

    /// Follows a swap-out: the pool answers `Request::SwapOut` with the copy of the lent owner's
    /// pages to the host, which its group's next batch carries out (a batch of no rows when the
    /// group forms none), and the `Finish` of that copy with `Done` once the owner's table points
    /// at the host; or the swap-out at once with `Done` when nothing needs copying, or with a
    /// refusal or a shortage ([`Self::swapped_out`]).
    pub(in crate::scheduler) fn swap_copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        match (request, completion) {
            (Some(runtime::Request::SwapOut { owner, .. }), Completion::Copy { group, .. }) => {
                self.handoff.swap_copies.insert(number.0, *owner);
                self.control
                    .take(hlse_core::serving::ControlInput::MarkCarrier {
                        group: u32::from(group.0),
                        urgent: true,
                    });
            }
            (Some(runtime::Request::SwapOut { owner, .. }), completion) => {
                self.swapped_out(*owner, completion);
            }
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                if let Some(owner) = self.handoff.swap_copies.remove(&copy.0) {
                    self.swapped_out(owner, completion);
                }
            }
            _ => {}
        }
    }

    /// The lend of `owner` ended: its pages are no request's any more.
    pub(in crate::scheduler) fn forget_lent(&mut self, owner: OwnerId) {
        self.handoff.lent_meta.remove(&owner);
        self.drive_handover(
            RequestHandoverInput::LentReturned { owner: owner.0 },
            None,
            None,
            None,
            None,
            false,
        );
    }

    /// Records the lend of request `id` by `owner` that now stands, so that its pages and the
    /// blocks it maps name the request as their holder in later plans.
    pub(in crate::scheduler) fn note_lent(&mut self, id: RequestId, owner: OwnerId) {
        let (Some(key), Some(&home), Some(entry)) = (
            self.request_key(id),
            self.requests.homes.get(&id),
            self.requests.get(&id),
        ) else {
            return;
        };
        let shared = entry
            .binding
            .shared
            .iter()
            .filter_map(|((ctx, _), &block)| Some((block, *self.arenas.contexts.get(ctx)?)))
            .collect();
        self.handoff
            .lent_meta
            .insert(owner, LentMeta { home, shared });
        self.drive_handover(
            RequestHandoverInput::NoteLent {
                owner: owner.0,
                request: id.0,
                key,
            },
            None,
            None,
            None,
            None,
            false,
        );
    }

    /// The terminal of handed request `id`, held while this epoch still serves beside the update's
    /// target. Returns the event when it leaves now.
    pub(in crate::scheduler) fn hold_handed(
        &mut self,
        id: RequestId,
        terminal: Event,
    ) -> Option<Event> {
        self.drive_handover(
            RequestHandoverInput::TerminalArrived { request: id.0 },
            None,
            None,
            None,
            Some(terminal),
            false,
        )
    }

    /// Sends the held terminals of the requests handed over once the drain begins.
    pub(in crate::scheduler) fn release_handed(&mut self) {
        self.drive_handover(
            RequestHandoverInput::BeginDrain,
            None,
            None,
            None,
            None,
            false,
        );
    }

    /// Fails every hand over under way with `reason` and releases any held terminals directly: the
    /// scheduler failed or stops.
    pub(in crate::scheduler) fn abort_hands(&mut self, reason: &str) {
        self.drive_handover(
            RequestHandoverInput::AbortAll,
            None,
            None,
            Some(reason),
            None,
            true,
        );
        for (_, waiters) in std::mem::take(&mut self.handoff.relocate_waits) {
            for waiter in waiters {
                let _ = waiter.reply.send(false);
            }
        }
    }
}

/// Adds `count` units of context class `class` to `units`.
fn add_units(units: &mut Vec<u32>, class: u8, count: u32) {
    let class = usize::from(class);
    if units.len() <= class {
        units.resize(class + 1, 0);
    }
    units[class] = units[class].saturating_add(count);
}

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

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crossbeam_channel::Sender;
use hlse_core::serving::Input;
use proto::request::{Event, RequestId};
use storage::Key;
use storage::protocol::{CachedBlock, RequestKey};
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;
use super::super::catalogue::FastBuildHasher;
use super::super::types::{Handed, SegmentHolders};

/// Event-driven waiter for `Message::WaitRelocateClear`: woken from `handle_freed` as soon as no
/// held page in its arena satisfies `page_blocks_relocation`.
pub(in crate::scheduler) struct RelocateWait {
    borrowed: Vec<(u64, u64)>,
    movers: Vec<(u64, u64, u64)>,
    reply: Sender<bool>,
}

/// A request whose hand over is under way, with the channel that tells the head how far it got.
pub(in crate::scheduler) struct Handing {
    /// The request's name across epochs, as the Storage Server's command states it.
    key: RequestKey,
    /// Told [`Handed::Lent`] once the lend stands, and [`Handed::Done`] or [`Handed::Failed`] at
    /// the end.
    reply: Sender<Handed>,
    /// How far the hand over got.
    phase: HandPhase,
}

/// The phases of one hand over, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandPhase {
    /// The running request forms no new step; it lends once its steps in flight landed.
    Stopping,
    /// The request's lend is submitted to the pool.
    Lending,
    /// The lend of `owner` stands; the head grows the switch's host region by the exact units its
    /// swap-out takes and then asks for it (`Message::SwapOut`).
    Lent { owner: OwnerId },
    /// The pool copies the pages of `owner` to the host and repoints its table there.
    SwappingOut { owner: OwnerId },
    /// An import already reads the lend of `owner`, so its pages are not swapped out: they leave
    /// as that import returns the lend, which needs no memory of this epoch.
    Returning { owner: OwnerId },
}

/// The request a lent owner's lend carries, with the published blocks its table maps.
pub(in crate::scheduler) struct LentRequest {
    /// The request's name across epochs.
    pub(in crate::scheduler) key: RequestKey,
    /// The engine's number of the request.
    pub(in crate::scheduler) id: RequestId,
    /// The group whose arenas hold the lent owner's pages.
    pub(in crate::scheduler) home: usize,
    /// The published blocks the lent owner's table maps, each with its context class.
    pub(in crate::scheduler) shared: HashMap<Key, u8, FastBuildHasher>,
    /// The host units of each context class the lent owner's private pages take once its
    /// swap-out ended; empty before.
    pub(in crate::scheduler) swapped: Vec<u32>,
    /// Whether the lend is a hand over's: its pages are in the switch's host memory, which stays
    /// attached until the lend ends.
    pub(in crate::scheduler) handed: bool,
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
        &self,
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
        for lent in self.handoff.lent_requests.values() {
            for &block in lent.shared.keys() {
                mappers.entry(block).or_default().push((lent.key, true));
            }
        }

        let cached: HashMap<u64, Key> = blocks
            .iter()
            .map(|block| (block.offset, block.key))
            .collect();
        let mut foreign: BTreeSet<OwnerId> = BTreeSet::new();
        for (offset, _, owner) in self.allocator.held_past(arena, first) {
            // A page that starts below the first segment and crosses into it is held there.
            let Some(index) = segment_of(offset.max(first)) else {
                continue;
            };
            let segment = &mut segments[index];
            match owner {
                Some(owner) => {
                    if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                        segment.holders.push((key, false));
                    } else if let Some(lent) = self.handoff.lent_requests.get(&owner) {
                        segment.holders.push((lent.key, true));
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
        &self,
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
        for lent in self.handoff.lent_requests.values() {
            for &block in lent.shared.keys() {
                mappers.entry(block).or_default().push((lent.key, true));
            }
        }
        let cached: HashMap<u64, Key> = blocks
            .iter()
            .map(|block| (block.offset, block.key))
            .collect();
        let mut foreign: BTreeSet<OwnerId> = BTreeSet::new();
        for (offset, bytes, owner) in self.allocator.held_past(arena, first) {
            if !self.page_blocks_relocation(arena, offset, bytes, borrowed, movers) {
                continue;
            }
            match owner {
                Some(owner) => {
                    if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                        segment.holders.push((key, false));
                    } else if let Some(lent) = self.handoff.lent_requests.get(&owner) {
                        segment.holders.push((lent.key, true));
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
            self.exec.mark_carrier(group, true);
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

    /// `Message::Fence`: from now on arena `region` places no page overlapping any byte interval
    /// in `ranges` and no admission maps a cached block of it, so no object of the release plan
    /// gains a holder; an empty `ranges` lifts the arena's fence. A later fence replaces it.
    pub(in crate::scheduler) fn set_fence(&mut self, region: u8, ranges: Vec<(u64, u64)>) {
        let arena = u32::from(region);
        let normalized = hlse::allocator::slab::normalize_fenced(&ranges);
        let lifted = normalized.is_empty();
        if lifted {
            self.arenas.fences.remove(&arena);
        } else {
            self.arenas.fences.insert(arena, normalized.clone());
        }
        self.allocator.set_fences(arena, normalized);
        if lifted {
            self.admit();
        }
    }

    /// `Message::Unfence`: the update ended for this epoch (it serves on, or it retires). Every
    /// fence is lifted, an outstanding bound keeps its own limit, and the terminals of the
    /// requests handed over are sent ([`Self::release_handed`]).
    pub(in crate::scheduler) fn unfence(&mut self) {
        let fenced: Vec<u32> = self.arenas.fences.drain().map(|(arena, _)| arena).collect();
        for arena in fenced {
            self.allocator.set_fences(arena, Vec::new());
        }
        self.release_handed();
        self.admit();
    }

    /// `Message::Hand`: hands the request named `key` over to the deployment's other epoch.
    /// `reply` is told [`Handed::Lent`] once the request's lend stands, with the host units its
    /// swap-out takes, and [`Handed::Done`] once the request holds nothing in this epoch's
    /// device memory; [`Handed::Absent`] at once when this scheduler holds no page of it.
    pub(in crate::scheduler) fn hand(&mut self, key: RequestKey, reply: Sender<Handed>) {
        if self
            .handoff
            .handing
            .values()
            .any(|handing| handing.key == key)
        {
            let _ = reply.send(Handed::Failed(format!(
                "request {}/{} is being handed over already",
                key.origin, key.request
            )));
            return;
        }
        // A request a drain lent already: only its lent owner's pages move to the host.
        if let Some((&owner, lent)) = self
            .handoff
            .lent_requests
            .iter()
            .find(|(_, lent)| lent.key == key)
        {
            let id = lent.id;
            self.handoff.handing.insert(
                id,
                Handing {
                    key,
                    reply,
                    phase: HandPhase::Lent { owner },
                },
            );
            self.tell_lent(id, owner);
            return;
        }
        let running = self
            .running_owners()
            .into_values()
            .find(|&id| self.request_key(id) == Some(key));
        let Some(id) = running else {
            let _ = reply.send(Handed::Absent);
            return;
        };
        tracing::info!(
            request = id.0,
            origin = key.origin,
            number = key.request,
            "a request is handed over to the deployment's other epoch"
        );
        self.handoff.handing.insert(
            id,
            Handing {
                key,
                reply,
                phase: HandPhase::Stopping,
            },
        );
        self.hand_idle();
    }

    /// `Message::Lends`: the requests whose lends stand now, by their names across epochs. A
    /// release plan names those no planned object names (`Request::ReleasePlan::lends`): each
    /// keeps the epoch's session, and so its retirement, until it is handed over.
    pub(in crate::scheduler) fn standing_lends(&self) -> Vec<RequestKey> {
        self.handoff
            .lent_requests
            .values()
            .map(|lent| lent.key)
            .collect()
    }

    /// Whether request `id` is being handed over: it forms no new step.
    pub(in crate::scheduler) fn is_handing(&self, id: RequestId) -> bool {
        self.handoff.handing.contains_key(&id)
    }

    /// Lends every stopping request whose steps in flight landed. A request that ended meanwhile
    /// holds nothing any more, and its hand over is done.
    pub(in crate::scheduler) fn hand_idle(&mut self) {
        let stopping: Vec<RequestId> = self
            .handoff
            .handing
            .iter()
            .filter(|(_, handing)| handing.phase == HandPhase::Stopping)
            .map(|(&id, _)| id)
            .collect();
        if stopping.is_empty() {
            return;
        }
        let preemptible = self.serving.preemptible();
        let mut lent_any = false;
        for id in stopping {
            if self.serving.view(id).is_none() {
                self.finish_hand(id, Handed::Done);
                continue;
            }
            if !preemptible.contains(&id) || self.has_in_flight_pins(id) {
                continue;
            }
            if let Some(handing) = self.handoff.handing.get_mut(&id) {
                handing.phase = HandPhase::Lending;
            }
            self.take(Input::Lend { request: id });
            lent_any = true;
        }
        if lent_any {
            self.perform();
        }
    }

    /// Whether the lend of request `id` is a hand over's: it migrates as a drain's does.
    pub(in crate::scheduler) fn lends_for_hand(&self, id: RequestId) -> bool {
        self.handoff
            .handing
            .get(&id)
            .is_some_and(|handing| handing.phase == HandPhase::Lending)
    }

    /// The pool answered the lend of request `id`: it stands under `owner`, or it was refused
    /// (`None`). A handed request's terminal is held from now on ([`Self::hold_handed`]), and the
    /// head is told the host units its swap-out takes.
    pub(in crate::scheduler) fn hand_lent(&mut self, id: RequestId, owner: Option<OwnerId>) {
        if !self.lends_for_hand(id) {
            return;
        }
        let Some(owner) = owner else {
            self.finish_hand(
                id,
                Handed::Failed(format!(
                    "the pool refused the lend of handed request {}",
                    id.0
                )),
            );
            return;
        };
        self.handoff.handed.insert(id);
        if let Some(lent) = self.handoff.lent_requests.get_mut(&owner) {
            lent.handed = true;
        }
        if let Some(handing) = self.handoff.handing.get_mut(&id) {
            handing.phase = HandPhase::Lent { owner };
        }
        self.tell_lent(id, owner);
    }

    /// Tells the head of handed request `id` that the lend of `owner` stands, with the host units
    /// of each context class its swap-out takes: one per page the owner holds in the class's
    /// arenas of its group, and one per published block its table maps that the host tier holds
    /// no copy of; and the units the private pages of the earlier swap-outs whose lends still
    /// stand take. Every count is of the owners' own tables, none an estimate.
    fn tell_lent(&mut self, id: RequestId, owner: OwnerId) {
        let Some(lent) = self.handoff.lent_requests.get(&owner) else {
            self.finish_hand(
                id,
                Handed::Failed(format!(
                    "the lend of handed request {} is not recorded",
                    id.0
                )),
            );
            return;
        };
        let private = self.private_units(owner, lent.home);
        let mut units = private.clone();
        let contexts = self.serving.contexts();
        for (block, &class) in &lent.shared {
            if !contexts.has_tier_block(&hlse_core::key::Key(block.0)) {
                add_units(&mut units, class, 1);
            }
        }
        let mut occupied: Vec<u32> = Vec::new();
        for (&other, standing) in &self.handoff.lent_requests {
            if other == owner {
                continue;
            }
            for (class, &count) in standing.swapped.iter().enumerate() {
                add_units(&mut occupied, u8::try_from(class).unwrap_or(u8::MAX), count);
            }
        }
        if let Some(lent) = self.handoff.lent_requests.get_mut(&owner) {
            lent.swapped = private;
        }
        if let Some(handing) = self.handoff.handing.get(&id) {
            let _ = handing.reply.send(Handed::Lent { units, occupied });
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

    /// `Message::SwapOut`: the head grew the switch's host region for the handed request named
    /// `key`; the pool copies its lent owner's pages there and repoints the owner's table.
    pub(in crate::scheduler) fn swap_out(&mut self, key: RequestKey) {
        let Some((&id, handing)) = self
            .handoff
            .handing
            .iter_mut()
            .find(|(_, handing)| handing.key == key)
        else {
            return;
        };
        let HandPhase::Lent { owner } = handing.phase else {
            return;
        };
        handing.phase = HandPhase::SwappingOut { owner };
        tracing::info!(
            request = id.0,
            owner = owner.0,
            "a handed request's pages are swapped out to the host"
        );
        self.pair.submit(runtime::Request::SwapOut { owner });
    }

    /// The pool answered the swap-out of `owner`: its table points at the host and its device
    /// pages are released (`Done`). The pool refuses the swap-out of a lend an import already
    /// reads (`Cause::Copy`): that import returns the lend with no memory of this epoch, so the
    /// pages are left to the return. Any other answer fails the hand over.
    pub(in crate::scheduler) fn swapped_out(&mut self, owner: OwnerId, completion: &Completion) {
        let Some(id) = self
            .handoff
            .handing
            .iter()
            .find(|(_, handing)| handing.phase == HandPhase::SwappingOut { owner })
            .map(|(&id, _)| id)
        else {
            return;
        };
        match completion {
            Completion::Done => self.finish_hand(id, Handed::Done),
            Completion::Refused {
                cause: runtime::Cause::Copy,
            } => {
                tracing::info!(
                    request = id.0,
                    owner = owner.0,
                    "an import reads the lend already: its pages leave as it returns the lend"
                );
                if let Some(handing) = self.handoff.handing.get_mut(&id) {
                    handing.phase = HandPhase::Returning { owner };
                }
            }
            other => {
                if let Some(lent) = self.handoff.lent_requests.get_mut(&owner) {
                    lent.swapped.clear();
                }
                self.finish_hand(
                    id,
                    Handed::Failed(format!(
                        "the pool answered the swap-out of handed request {} with {other:?}",
                        id.0
                    )),
                );
            }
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
            (Some(runtime::Request::SwapOut { owner }), Completion::Copy { group, .. }) => {
                self.handoff.swap_copies.insert(number.0, *owner);
                self.exec.pending_carriers.insert(*group, true);
            }
            (Some(runtime::Request::SwapOut { owner }), completion) => {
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

    /// The lend of `owner` ended: its pages are no request's any more, and a hand over that
    /// waited for its import's return is done.
    pub(in crate::scheduler) fn forget_lent(&mut self, owner: OwnerId) {
        let handed = self
            .handoff
            .lent_requests
            .remove(&owner)
            .is_some_and(|lent| lent.handed);
        let returned = self
            .handoff
            .handing
            .iter()
            .find(|(_, handing)| handing.phase == HandPhase::Returning { owner })
            .map(|(&id, _)| id);
        if let Some(id) = returned {
            self.finish_hand(id, Handed::Done);
        }
        if handed {
            self.respond_to_drain();
        }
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
        self.handoff.lent_requests.insert(
            owner,
            LentRequest {
                key,
                id,
                home,
                shared,
                swapped: Vec::new(),
                handed: false,
            },
        );
    }

    /// The terminal of handed request `id`, held while this epoch still serves beside the update's
    /// target: the daemon routes a continuation to the engine that serves, which would be this
    /// one. Once this epoch drains, the target serves, and the terminal leaves at once; so does
    /// the terminal of a request that was not handed over. Returns the event when it leaves now.
    pub(in crate::scheduler) fn hold_handed(
        &mut self,
        id: RequestId,
        terminal: Event,
    ) -> Option<Event> {
        if !self.handoff.handed.remove(&id) || self.lifecycle.draining.is_some() {
            return Some(terminal);
        }
        self.handoff.held_terminals.insert(id, terminal);
        None
    }

    /// Sends the held terminals of the requests handed over: the drain began, or the update
    /// ended. The daemon routes each continuation to the engine that serves from now on.
    pub(in crate::scheduler) fn release_handed(&mut self) {
        let held: BTreeMap<RequestId, Event> = std::mem::take(&mut self.handoff.held_terminals)
            .into_iter()
            .collect();
        for (id, terminal) in held {
            self.send_unheld(id, terminal);
        }
    }

    /// Answers the hand over of request `id` and forgets it. A request that failed to hand over
    /// and still runs takes its held questions back.
    fn finish_hand(&mut self, id: RequestId, outcome: Handed) {
        let Some(handing) = self.handoff.handing.remove(&id) else {
            return;
        };
        if let Handed::Failed(reason) = &outcome {
            tracing::warn!(request = id.0, %reason, "handing a request over failed");
            self.release_held(id);
        }
        let _ = handing.reply.send(outcome);
    }

    /// Fails every hand over under way with `reason`: the scheduler stops.
    pub(in crate::scheduler) fn abort_hands(&mut self, reason: &str) {
        for (_, handing) in std::mem::take(&mut self.handoff.handing) {
            let _ = handing.reply.send(Handed::Failed(reason.to_owned()));
        }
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

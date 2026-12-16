//! Context layout metadata, arena sizing, dual-arena expansion policy, mapped-segment ceilings,
//! and resize/bound tracking.

use std::collections::{BTreeMap, HashMap, HashSet};

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::dual_pool::expand::{lookahead_watermark_units, rw_headroom_units};
use hlse_core::dual_pool::{DualExpandPolicy, ExpandInput, ExpandOutput, ExpandRule};
use storage::runtime;

use super::allocator::Allocator;
use super::serving::Bound;
use super::types::{Error, ExpandFlightId, Output};
use super::{Scheduler, WorkerGroup};

/// Reply channel for an unanswered `Request::SetTarget` submitted by `Message::Resize` or
/// `Message::ExpandResize`.
pub(super) enum ResizeReply {
    Direct(Sender<u32>),
    Expand(Sender<Option<u32>>),
}

impl ResizeReply {
    pub(super) fn send(self, units: u32) {
        match self {
            Self::Direct(tx) => {
                let _ = tx.send(units);
            }
            Self::Expand(tx) => {
                let _ = tx.send(Some(units));
            }
        }
    }
}

/// An unanswered declarative `Request::SetTarget` submitted to the buffer pool, tracked in
/// submission FIFO order.
pub(super) struct PendingTarget {
    pub(super) arena: u32,
    pub(super) asked: u64,
    /// Present only for an explicit `Message::Resize` or `Message::ExpandResize` whose caller
    /// waits for the reached units.
    pub(super) reply: Option<ResizeReply>,
    /// Ensures at most one automatic `Request::Lease` re-acquisition on `Cause::Class` refusal.
    pub(super) lease_retried: bool,
    /// Monotonic submission sequence number for pairing post-`Moved` `SetTarget` completions
    /// against [`InFlightPublishes`].
    pub(super) seq: u64,
}

/// One live cross-arena `Publish` (`kv_rw -> kv_ro`) move (`Completion::Move` with
/// `src.arena != dst.arena`) tracked from emission until its destination page settles in
/// `BufferPool` (`Completion::Fixed(false)` / `Completion::Freed` / `Completion::Undone`, or a
/// post-`Moved` `Completion::Fixed(true)` when another session pins the destination).
#[derive(Debug, Clone)]
pub(super) struct InFlightPublish {
    pub(super) dst: runtime::Page,
    pub(super) worker_done: bool,
    pub(super) deferred_until: BTreeMap<runtime::GroupId, u64>,
    pub(super) settled_by_target_seq: Option<u64>,
    pub(super) resized_after_moved: bool,
}

/// O(1)-indexed tracker of live cross-arena `Publish` moves (`kv_rw -> kv_ro`), keyed by move
/// `id` and destination `(arena, offset)`.
///
/// Allows [`BoundMode::Compact`] and [`Scheduler::dual_donor_releasing_for_group`] to see
/// in-flight cross-arena publish moves (including moves started before `begin_bound` or from
/// `Request::Load` / `retry_unpublished`), expedite non-urgent carriers, and distinguish active
/// local GPU moves from moves parked in `BufferPool` `held_ends` behind external drain lends.
#[derive(Default)]
pub(super) struct InFlightPublishes {
    by_id: HashMap<u64, InFlightPublish>,
    by_dst: HashMap<(u32, u64), u64>,
}

impl InFlightPublishes {
    pub(super) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub(super) fn insert(&mut self, id: u64, dst: runtime::Page) {
        if let Some(prev) = self.by_id.remove(&id) {
            self.by_dst.remove(&(prev.dst.arena, prev.dst.offset));
        }
        if let Some(prev_id) = self.by_dst.insert((dst.arena, dst.offset), id)
            && prev_id != id
        {
            self.by_id.remove(&prev_id);
        }
        self.by_id.insert(
            id,
            InFlightPublish {
                dst,
                worker_done: false,
                deferred_until: BTreeMap::new(),
                settled_by_target_seq: None,
                resized_after_moved: false,
            },
        );
    }

    pub(super) fn remove_by_dst(&mut self, arena: u32, offset: u64) -> Option<InFlightPublish> {
        let id = self.by_dst.remove(&(arena, offset))?;
        self.by_id.remove(&id)
    }

    /// Removes a tracked publish on `Completion::Fixed { fixed: true }` only after the worker
    /// already returned `Request::Moved` (`worker_done == true`), which occurs when `BufferPool`
    /// finished the move and re-stated `fixed = true` because another session pins the page.
    pub(super) fn remove_if_worker_done_by_dst(&mut self, arena: u32, offset: u64) -> bool {
        let Some(&id) = self.by_dst.get(&(arena, offset)) else {
            return false;
        };
        if self.by_id.get(&id).is_some_and(|entry| entry.worker_done) {
            self.by_dst.remove(&(arena, offset));
            self.by_id.remove(&id);
            return true;
        }
        false
    }

    /// Marks cross-arena publish `id` as finished on the GPU worker (`Request::Moved { id, after }`)
    /// and records any unreturned `after` batch stamps, returning its destination page if tracked.
    pub(super) fn note_moved(
        &mut self,
        id: u64,
        pending_after: &[(runtime::GroupId, u64)],
    ) -> Option<runtime::Page> {
        let entry = self.by_id.get_mut(&id)?;
        entry.worker_done = true;
        for &(group, stamp) in pending_after {
            entry
                .deferred_until
                .entry(group)
                .and_modify(|cur| *cur = (*cur).max(stamp))
                .or_insert(stamp);
        }
        Some(entry.dst)
    }

    /// Clears satisfied `deferred_until` batch stamps on `group` once `returned` advances, returning
    /// the destination pages of any tracked publishes whose last deferred stamp just cleared.
    pub(super) fn clear_deferred_retires(
        &mut self,
        group: runtime::GroupId,
        returned: u64,
    ) -> Vec<runtime::Page> {
        let mut ready = Vec::new();
        for entry in self.by_id.values_mut() {
            if entry
                .deferred_until
                .get(&group)
                .is_some_and(|&stamp| returned >= stamp)
            {
                entry.deferred_until.remove(&group);
                if entry.worker_done && entry.deferred_until.is_empty() {
                    ready.push(entry.dst);
                }
            }
        }
        ready
    }

    /// Records `seq` on every tracked publish targeting `arena` that was already worker-complete
    /// with all deferred stamps returned when `Request::SetTarget` (`seq`) was submitted.
    pub(super) fn note_target_submitted(&mut self, arena: u32, seq: u64) {
        for entry in self.by_id.values_mut() {
            if entry.dst.arena == arena
                && entry.worker_done
                && entry.deferred_until.is_empty()
                && entry.settled_by_target_seq.is_none()
            {
                entry.settled_by_target_seq = Some(seq);
            }
        }
    }

    /// Marks tracked publishes on `arena` whose post-`Moved` `SetTarget` (`<= seq`) completed
    /// without unfixing the destination first, proving `Request::Moved` was parked in `held_ends`.
    pub(super) fn mark_resized_through(&mut self, arena: u32, seq: u64) {
        for entry in self.by_id.values_mut() {
            if entry.dst.arena == arena
                && entry
                    .settled_by_target_seq
                    .is_some_and(|settled_seq| settled_seq <= seq)
            {
                entry.resized_after_moved = true;
            }
        }
    }

    /// Whether any cross-arena publish targeting `arena` past `bytes` has not yet been proved
    /// parked in `held_ends` by a post-`Moved` `SetTarget`.
    pub(super) fn has_pending_past(&self, arena: u32, bytes: u64) -> bool {
        self.by_id.values().any(|entry| {
            entry.dst.arena == arena
                && entry.dst.offset.saturating_add(entry.dst.bytes) > bytes
                && !entry.resized_after_moved
        })
    }

    /// Whether any cross-arena publish targeting `arena` past `bytes` is still executing on (or
    /// queued for) a GPU worker (`!worker_done`).
    pub(super) fn has_worker_pending_past(&self, arena: u32, bytes: u64) -> bool {
        self.by_id.values().any(|entry| {
            entry.dst.arena == arena
                && entry.dst.offset.saturating_add(entry.dst.bytes) > bytes
                && !entry.worker_done
        })
    }

    /// Prunes tracked publishes on arenas matching `arena_filter` whose destination page is no
    /// longer present in an authoritative `Completion::Upcall { held: Some(held), .. }` snapshot.
    pub(super) fn prune_absent_held(
        &mut self,
        arena_filter: impl Fn(u32) -> bool,
        held: &[runtime::Page],
    ) {
        if self.by_id.is_empty() {
            return;
        }
        let present: HashSet<(u32, u64)> =
            held.iter().map(|page| (page.arena, page.offset)).collect();
        let stale: Vec<(u64, (u32, u64))> = self
            .by_id
            .iter()
            .filter_map(|(&id, entry)| {
                (arena_filter(entry.dst.arena)
                    && !present.contains(&(entry.dst.arena, entry.dst.offset)))
                .then_some((id, (entry.dst.arena, entry.dst.offset)))
            })
            .collect();
        for (id, dst_key) in stale {
            self.by_id.remove(&id);
            if self.by_dst.get(&dst_key) == Some(&id) {
                self.by_dst.remove(&dst_key);
            }
        }
    }
}

/// Deduplicated set of dual-arena publish pages (`kv_rw -> kv_ro`) whose `Allocate(kv_ro)`
/// upcall returned `None` (parked in `BufferPool::paging.unpublished` while still occupying
/// `kv_rw`).
///
/// Keyed by each parked source page's unique physical identity `(src_arena, src_offset)` so:
/// - overlapping `Commit` upcalls accumulate their exact union instead of cancelling each other
///   against `blocks.reserve.returning`,
/// - repeated `retry_unpublished` failures on the same source page are idempotent (never
///   double-counted), and
/// - placement in `kv_ro`, `Completion::Move`/`Repoint`, or `Completion::Freed` of the source
///   page removes or re-keys it in O(1).
#[derive(Default)]
pub(super) struct ParkedPublishes {
    /// `(src_arena, src_offset) -> (dst_ro_arena, page_bytes, align)`
    by_src: HashMap<(u32, u64), (u32, u64, u64)>,
}

impl ParkedPublishes {
    pub(super) fn is_empty(&self) -> bool {
        self.by_src.is_empty()
    }

    pub(super) fn record_unplaced(
        &mut self,
        src_arena: u32,
        src_offset: u64,
        dst_ro: u32,
        bytes: u64,
        align: u64,
    ) {
        if bytes > 0 {
            self.by_src
                .insert((src_arena, src_offset), (dst_ro, bytes, align.max(1)));
        }
    }

    pub(super) fn remove_src(&mut self, src_arena: u32, src_offset: u64) {
        self.by_src.remove(&(src_arena, src_offset));
    }

    /// Re-keys a parked source page after an intra-arena compaction move inside `kv_rw`.
    pub(super) fn rekey_src(
        &mut self,
        old_arena: u32,
        old_offset: u64,
        new_arena: u32,
        new_offset: u64,
    ) {
        if let Some(entry) = self.by_src.remove(&(old_arena, old_offset)) {
            self.by_src.insert((new_arena, new_offset), entry);
        }
    }

    pub(super) fn has_for_ro(&self, ro: u32) -> bool {
        self.by_src.values().any(|&(dst_ro, _, _)| dst_ro == ro)
    }

    pub(super) fn has_from_rw(&self, rw: u32, ro: u32) -> bool {
        self.by_src
            .iter()
            .any(|(&(src_arena, _), &(dst_ro, _, _))| src_arena == rw && dst_ro == ro)
    }

    pub(super) fn places_for_ro(&self, ro: u32) -> super::serving::Places {
        let mut places = super::serving::Places::default();
        for &(dst_ro, bytes, align) in self.by_src.values() {
            if dst_ro == ro {
                places.add((ro, bytes, align), 1);
            }
        }
        places
    }

    /// Prunes parked entries whose source page in an arena matching `arena_filter` is absent from
    /// an authoritative `Completion::Upcall { held: Some(held), .. }` snapshot.
    pub(super) fn prune_absent_held(
        &mut self,
        arena_filter: impl Fn(u32) -> bool,
        held: &[runtime::Page],
    ) {
        if self.by_src.is_empty() {
            return;
        }
        let present: HashSet<(u32, u64)> =
            held.iter().map(|page| (page.arena, page.offset)).collect();
        self.by_src.retain(|&(src_arena, src_offset), _| {
            !arena_filter(src_arena) || present.contains(&(src_arena, src_offset))
        });
    }
}

/// Owns the session's context/region layout metadata, mapped-segment ceilings, dual-arena
/// expansion state machine, in-flight resizes, and active shrink bounds.
pub(super) struct ArenaState {
    /// The session layout's classes.
    pub(super) layout_classes: Vec<runtime::Class>,
    /// The context class of each of the model's contexts, by declaration index.
    pub(super) contexts: Vec<u8>,
    /// The classes of the overwritten contexts.
    pub(super) overwritten: Vec<u8>,
    /// The sliding window of each context, in positions (0 for full contexts).
    pub(super) windows: Vec<usize>,
    /// The positions of a block of the appended contexts.
    pub(super) block_size: usize,
    /// Validated wire representation of [`Self::block_size`] (`<= u16::MAX`).
    block_tokens: u16,
    /// The medium of each region of the session, by its position in the session layout.
    pub(super) layout_regions: Vec<runtime::Medium>,
    /// The number the buffer pool gave each region of the session layout.
    pub(super) region_numbers: Vec<u8>,
    /// The part bytes of each region, by number: what a region's units are stated in.
    pub(super) part_bytes: HashMap<u32, u64>,
    /// The bytes each region's numbering spans, by number (`limit - reserved` units of its part
    /// bytes): the most its arena ever holds in this epoch.
    pub(super) numbered_bytes: HashMap<u32, u64>,
    /// Active session count and monotonic mirror version per region number reported via
    /// `Message::RegionSessions`.
    pub(super) region_sessions: HashMap<u32, (u32, u64)>,
    /// Bytes each arena with growth outstanding reaches through it (`Message::Growing`).
    pub(super) growth: HashMap<u32, u64>,
    /// Verified dual-arena expansion policy (`[MutableArena, ImmutableArena]`).
    pub(super) expand: DualExpandPolicy,
    /// The rule the expansion policy last refused an expansion of each dual arena by, until an
    /// expansion of it is emitted: a refusal is recorded when its rule changes, so the record of a
    /// writable half short of pages names what keeps it from growing without one line per step.
    pub(super) expand_refused: HashMap<u32, ExpandRule>,
    /// Monotonic counter incremented on every [`Scheduler::expand_donor_freed`] call per arena,
    /// closing the cross-thread lost-wakeup race between `answer_held()` (`T0`) and the operations
    /// thread's `Message::CancelExpand { donor_pinned: true }` (`T2`).
    pub(super) donor_free_seq: HashMap<u32, u64>,
    /// Last `(bound_bytes, donor_free_seq)` recorded at `T0` when a [`BoundMode::Compact`] bound
    /// on a donor arena answered `Bounded::Held`, cleared once the donor unpins or shrinks.
    pub(super) compact_held: HashMap<u32, (u64, u64)>,
    /// Owners whose `Request::Release` or `Request::Detach` is currently in flight after dropping
    /// at least one shared published block to zero holders, mapped to their home group index so
    /// `handle_release_done` emits `DonorFreed` strictly for releases that actually unpinned
    /// `kv_ro` blocks (never for unrelated local requests under a remote `StandingLend`).
    pub(super) ro_releasing_owners: HashMap<storage::runtime::OwnerId, usize>,
    /// Each `SetTarget` the pool has not answered, in submission FIFO order.
    pub(super) resizing: Vec<PendingTarget>,
    /// Next monotonic sequence number assigned to a submitted `PendingTarget`.
    pub(super) next_target_seq: u64,
    /// Live cross-arena `Publish` (`kv_rw -> kv_ro`) moves tracked from `Completion::Move` until
    /// their destination page unfixes or frees in `BufferPool`.
    pub(super) in_flight_publishes: InFlightPublishes,
    /// Cross-arena `Publish` (`kv_rw -> kv_ro`) source pages whose `Allocate(kv_ro)` upcall
    /// returned `None` and are parked in `BufferPool::paging.unpublished` inside `kv_rw`.
    pub(super) parked_publishes: ParkedPublishes,
    /// Bounds the scheduler waits for its regions to reach (`Message::Bound`), one per arena.
    pub(super) bounds: Vec<Bound>,
    /// Byte intervals `[start, end)` per arena where a release plan of the leaving epoch keeps its
    /// objects (`Message::Fence`): the allocator places no page overlapping any fenced interval,
    /// and cached blocks overlapping those intervals are marked fenced in `Contexts` so no object
    /// of the plan gains a holder while resident blocks outside the fence stay readable. A bound
    /// of the arena never lifts it; relocation or the end of the update does (`Message::Relocate`,
    /// `Message::Unfence`).
    pub(super) fences: HashMap<u32, Vec<(u64, u64)>>,
    /// Exact cached-block keys currently marked fenced in `Contexts` on behalf of each arena's
    /// active fence (`fences`).
    pub(super) fenced_keys: HashMap<u32, std::collections::HashSet<storage::Key>>,
    /// Arenas whose active `fences` overlap at least one unowned page whose exact `CachedBlock`
    /// keys have not yet been resolved by `Message::Holders` / `Message::RelocateHolders`.
    pub(super) fenced_pending: std::collections::HashSet<u32>,
    /// The bytes of each arena's demand the engine head has not answered yet (`Output::Demand`),
    /// by number: an arena has one at a time, and what it lacks is judged again once it is
    /// answered (`Message::Answered`).
    pub(super) demands: HashMap<u32, u64>,
    /// The arenas whose last demand was refused, by number, with the bytes they still lacked.
    /// No demand of one is sent again before its next resize, the only event that changes what
    /// it holds room for.
    pub(super) refused: HashMap<u32, u64>,
}

/// Outcome of consulting [`DualExpandPolicy`] for an immutable dual-arena (`kv_ro`) shortfall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::scheduler) enum ImmutableGrowth {
    /// An expansion of `kv_ro` was emitted or is already in flight.
    Expanding,
    /// `RwToRo` is temporarily suppressed (`SharedSession` / `Draining` / transient `Resizing`)
    /// while `kv_rw` still has surplus above `rw_high` and no unmet writable demand: keep
    /// unpublished blocks parked in `kv_rw` rather than evicting shared prefix blocks from `kv_ro`.
    Deferred,
    /// `kv_rw` has no spare surplus (or unmet demand, pinned donor, or active bound on `kv_ro`):
    /// caller may recycle cold unheld blocks in `kv_ro` via in-place LRU eviction.
    Evict,
}

/// Derived context-class declarations passed from [`super::group::declarations`] into
/// [`ArenaState::from_layout`].
pub(super) struct ContextDecls {
    pub(super) contexts: Vec<u8>,
    pub(super) overwritten: Vec<u8>,
    pub(super) windows: Vec<usize>,
    pub(super) block_size: usize,
}

impl ArenaState {
    /// Derives arena capacities, mapped-segment ceilings, and dual-arena expansion pairs from the
    /// opened session layout and worker groups, configuring `allocator`'s mapped limits in lockstep.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] if a dual-arena region is missing a positive `part_bytes` entry
    /// or if [`DualExpandPolicy`] rejects pair registration.
    pub(super) fn from_layout(
        layout: &runtime::Open,
        opened: &runtime::Opened,
        workers: &[WorkerGroup],
        decls: ContextDecls,
        region_numbers: Vec<u8>,
        allocator: &mut Allocator,
    ) -> Result<Self, Error> {
        let ContextDecls {
            contexts,
            overwritten,
            windows,
            block_size,
        } = decls;
        let block_tokens = u16::try_from(block_size).map_err(|_| {
            Error::Storage(format!(
                "context block_size {block_size} exceeds wire u16::MAX"
            ))
        })?;
        let number = |region: u8| {
            u32::from(
                region_numbers
                    .get(usize::from(region))
                    .copied()
                    .unwrap_or(region),
            )
        };
        let part_bytes: HashMap<u32, u64> = layout
            .regions
            .iter()
            .enumerate()
            .map(|(index, region)| (number(index as u8), region.part_bytes))
            .collect();
        let numbered_bytes: HashMap<u32, u64> = layout
            .regions
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let limit = if region.tier == runtime::Medium::Host {
                    opened
                        .limits
                        .get(index)
                        .copied()
                        .filter(|&l| l > 0)
                        .unwrap_or(region.limit)
                        .max(region.limit)
                } else {
                    region.limit
                };
                let units = limit.saturating_sub(region.reserved);
                (
                    number(index as u8),
                    u64::from(units).saturating_mul(region.part_bytes),
                )
            })
            .collect();
        for (index, region) in layout.regions.iter().enumerate() {
            if region.tier != runtime::Medium::Device {
                continue;
            }
            let Some(segs) = opened.segments.get(index) else {
                continue;
            };
            if segs.is_empty() {
                continue;
            }
            let mapped_units = segs
                .iter()
                .map(|&(_, first, units)| first.saturating_add(units))
                .max()
                .unwrap_or(0)
                .saturating_sub(region.reserved);
            let bytes = u64::from(mapped_units).saturating_mul(region.part_bytes);
            let arena = number(index as u8);
            allocator.set_mapped_limit(arena, bytes);
        }
        let mut expand = DualExpandPolicy::new();
        for group in workers {
            for &class in &contexts {
                let regs = group.regions(class);
                if regs.len() == 2 {
                    let rw = number(regs[0]);
                    let ro = number(regs[1]);
                    if rw != ro && expand.dual_pair(rw).is_none() && expand.dual_pair(ro).is_none()
                    {
                        let rw_part = part_bytes
                            .get(&rw)
                            .copied()
                            .filter(|&bytes| bytes > 0)
                            .ok_or_else(|| {
                                Error::Storage(format!(
                                    "dual-arena mutable region {rw} missing positive part_bytes"
                                ))
                            })?;
                        let ro_part = part_bytes
                            .get(&ro)
                            .copied()
                            .filter(|&bytes| bytes > 0)
                            .ok_or_else(|| {
                                Error::Storage(format!(
                                    "dual-arena immutable region {ro} missing positive part_bytes"
                                ))
                            })?;
                        let rw_mapped =
                            u32::try_from(allocator.bytes(rw) / rw_part).unwrap_or(u32::MAX);
                        let ro_mapped =
                            u32::try_from(allocator.bytes(ro) / ro_part).unwrap_or(u32::MAX);
                        let pool_units = rw_mapped.saturating_add(ro_mapped);
                        let pool_ceiling_units = numbered_bytes
                            .get(&rw)
                            .copied()
                            .map_or(pool_units, |bytes| {
                                u32::try_from(bytes / rw_part).unwrap_or(u32::MAX)
                            })
                            .max(pool_units);
                        let quantum_units = opened
                            .segments
                            .get(usize::from(regs[0]))
                            .and_then(|segs| segs.first().map(|&(_, _, units)| units))
                            .or_else(|| {
                                opened
                                    .segments
                                    .get(usize::from(regs[1]))
                                    .and_then(|segs| segs.first().map(|&(_, _, units)| units))
                            })
                            .unwrap_or(1)
                            .max(1);
                        expand.take(ExpandInput::RegisterPair {
                            rw_arena: rw,
                            ro_arena: ro,
                            rw_mapped,
                            ro_mapped,
                            pool_units,
                            pool_ceiling_units,
                            quantum_units,
                        });
                        while let Some(out) = expand.next() {
                            if let ExpandOutput::Refused { rule } = out {
                                return Err(Error::Storage(format!(
                                    "dual-arena pair ({rw}, {ro}) registration refused: {rule:?}"
                                )));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            layout_classes: layout.classes.clone(),
            contexts,
            overwritten,
            windows,
            block_size,
            block_tokens,
            layout_regions: layout.regions.iter().map(|region| region.tier).collect(),
            region_numbers,
            part_bytes,
            numbered_bytes,
            region_sessions: HashMap::new(),
            growth: HashMap::new(),
            expand,
            expand_refused: HashMap::new(),
            donor_free_seq: HashMap::new(),
            compact_held: HashMap::new(),
            ro_releasing_owners: HashMap::new(),
            resizing: Vec::new(),
            next_target_seq: 1,
            in_flight_publishes: InFlightPublishes::default(),
            parked_publishes: ParkedPublishes::default(),
            bounds: Vec::new(),
            fences: HashMap::new(),
            fenced_keys: HashMap::new(),
            fenced_pending: std::collections::HashSet::new(),
            demands: HashMap::new(),
            refused: HashMap::new(),
        })
    }

    /// Monotonic donor-free sequence number for `arena` (`0` before any `expand_donor_freed`).
    pub(super) fn donor_free_seq_of(&self, arena: u32) -> u64 {
        self.donor_free_seq.get(&arena).copied().unwrap_or(0)
    }

    /// Validated wire token count of a full appended block (`block_size <= u16::MAX`).
    pub(super) fn block_tokens(&self) -> u16 {
        self.block_tokens
    }

    /// Returns the positive `part_bytes` configured for `arena`, or an explicit [`Error::Storage`]
    /// if the arena is absent from the session layout or has zero `part_bytes`.
    pub(super) fn part_bytes_of(&self, arena: u32) -> Result<u64, Error> {
        match self.part_bytes.get(&arena).copied() {
            Some(bytes) if bytes > 0 => Ok(bytes),
            Some(_) => Err(Error::Storage(format!(
                "arena {arena} has invalid zero part_bytes in layout"
            ))),
            None => Err(Error::Storage(format!(
                "arena {arena} is missing from scheduler layout part_bytes"
            ))),
        }
    }

    /// The arena the buffer pool numbers layout region `region`.
    pub(super) fn arena(&self, region: u8) -> u32 {
        u32::from(
            self.region_numbers
                .get(usize::from(region))
                .copied()
                .unwrap_or(region),
        )
    }

    /// Active session count sharing `arena`, defaulting to `1` (unshared) when unreported.
    pub(super) fn region_sessions(&self, arena: u32) -> u32 {
        self.region_sessions
            .get(&arena)
            .map_or(1, |&(sessions, _)| sessions)
    }

    /// Whether a `Resize` of `arena` is still unanswered.
    pub(super) fn is_resizing(&self, arena: u32) -> bool {
        self.resizing.iter().any(|entry| entry.arena == arena)
    }

    /// Whether `arena` has an in-flight dual-arena expansion in the verified [`DualExpandPolicy`].
    pub(super) fn is_expanding(&self, arena: u32) -> bool {
        self.expand.is_expanding(arena)
    }

    /// Whether `arena` or its dual-arena partner currently has an in-flight conversion in the
    /// verified [`DualExpandPolicy`] (which serializes conversions per pair via
    /// `ExpandRule::InFlight`).
    pub(super) fn is_pair_expanding(&self, arena: u32) -> bool {
        self.is_expanding(arena)
            || self.expand.dual_pair(arena).is_some_and(|(rw, ro)| {
                let partner = if arena == rw { ro } else { rw };
                self.is_expanding(partner)
            })
    }

    /// Feeds one control input into the verified [`DualExpandPolicy`] and checks its outcome:
    /// - returns `Ok(false)` when [`ExpandRule::StaleVersion`] rejects an out-of-order receipt or
    ///   unmatched `flight_id`;
    /// - returns `Err(Error::Storage)` when [`ExpandRule::UnknownPair`] or
    ///   [`ExpandRule::InvalidPair`] indicates a missing/misaddressed dual-arena entry;
    /// - otherwise returns `Ok(true)`.
    pub(super) fn expand_take_dual(&mut self, input: ExpandInput) -> Result<bool, Error> {
        self.expand.take(input);
        let mut stale = false;
        while let Some(out) = self.expand.next() {
            match out {
                ExpandOutput::Refused {
                    rule: ExpandRule::StaleVersion,
                } => {
                    stale = true;
                }
                ExpandOutput::Refused {
                    rule: rule @ (ExpandRule::UnknownPair | ExpandRule::InvalidPair),
                } => {
                    return Err(Error::Storage(format!(
                        "dual-arena expansion mirror rejected {input:?}: {rule:?}"
                    )));
                }
                ExpandOutput::Refused { .. } | ExpandOutput::Expand { .. } => {}
            }
        }
        if stale {
            tracing::debug!(
                ?input,
                "ignored stale out-of-order dual-arena mirror update"
            );
            return Ok(false);
        }
        Ok(true)
    }

    /// Applies `input` to [`DualExpandPolicy`] only when `arena` belongs to a registered dual
    /// pair, skipping single-arena regions (e.g. slots or non-dual KV) cleanly.
    pub(super) fn expand_take_if_dual(
        &mut self,
        arena: u32,
        input: ExpandInput,
    ) -> Result<bool, Error> {
        if self.expand.dual_pair(arena).is_none() {
            return Ok(false);
        }
        self.expand_take_dual(input)
    }
}

impl Scheduler {
    /// The arenas the scheduler's groups take context pages from, by number, each once.
    pub(super) fn context_arenas(&self) -> Vec<u32> {
        let mut arenas: Vec<u32> = Vec::new();
        for group in &self.groups {
            for &class in &self.arenas.contexts {
                for &region in group.regions(class) {
                    let arena = self.arena(region);
                    if !arenas.contains(&arena) {
                        arenas.push(arena);
                    }
                }
            }
        }
        arenas
    }

    /// Updates [`DualExpandPolicy`]'s draining state (`ExpandInput::SetDraining`).
    pub(in crate::scheduler) fn expand_set_draining(&mut self, draining: bool) {
        if let Err(error) = self
            .arenas
            .expand_take_dual(ExpandInput::SetDraining { draining })
        {
            self.fail(error);
        }
    }

    /// Sets [`DualExpandPolicy`]'s physical pool capacity to `rw_mapped + ro_mapped + free_units`
    /// using the scheduler's authoritative `BufferPool`-reached arena extents, eliminating phantom
    /// `free_units` whenever `DualPool` holds mapped segments past a peer-capped region extent.
    ///
    /// Rejects stale versions (`< pool_version`) cleanly without mutating mirror state, and
    /// returns an explicit [`Error::Storage`] if `region` is not a registered dual pair or lacks
    /// valid `part_bytes`.
    pub(super) fn sync_free_pool(
        &mut self,
        region: u8,
        free_units: u32,
        version: u64,
    ) -> Result<bool, Error> {
        let arena = u32::from(region);
        let (rw, ro) = self.dual_pair(arena).ok_or_else(|| {
            Error::Storage(format!(
                "PoolFree for unregistered dual-arena region {region}"
            ))
        })?;
        let rw_part = self.arenas.part_bytes_of(rw)?;
        let ro_part = self.arenas.part_bytes_of(ro)?;
        let rw_mapped = u32::try_from(self.allocator.bytes(rw) / rw_part).unwrap_or(u32::MAX);
        let ro_mapped = u32::try_from(self.allocator.bytes(ro) / ro_part).unwrap_or(u32::MAX);
        let pool_units = rw_mapped
            .saturating_add(ro_mapped)
            .saturating_add(free_units);
        self.arenas.expand_take_dual(ExpandInput::SetPoolCapacity {
            rw_arena: rw,
            pool_units,
            version,
        })
    }

    /// Handles `Message::CancelExpand`: validates the active `flight_id` against
    /// [`DualExpandPolicy`], optionally refreshes free-pool units if the operations thread
    /// observed a real versioned snapshot, and settles only that matching flight.
    pub(super) fn cancel_expand(
        &mut self,
        target: u8,
        flight_id: ExpandFlightId,
        free_units: Option<(u32, u64)>,
        donor_pinned: bool,
    ) -> Result<(), Error> {
        let arena = u32::from(target);
        if self.dual_pair(arena).is_none() {
            return Err(Error::Storage(format!(
                "CancelExpand for unregistered dual-arena region {target}"
            )));
        }
        let was_expanding = self.arenas.is_expanding(arena);
        let ExpandFlightId::Policy(id) = flight_id;
        if self.arenas.expand.active_flight_id(arena) != Some(id) {
            tracing::debug!(
                arena,
                flight_id = id,
                "ignored stale CancelExpand for superseded flight"
            );
            return Ok(());
        }
        if let Some((free, version)) = free_units {
            self.sync_free_pool(target, free, version)?;
        }
        let donor_arena = self.arenas.expand.active_flight(arena).and_then(|flight| {
            self.dual_pair(arena).map(|(rw, ro)| match flight.donor {
                hlse_core::dual_pool::Subregion::Mutable => rw,
                hlse_core::dual_pool::Subregion::Immutable => ro,
            })
        });
        let mut effective_donor_pinned = donor_pinned;
        if donor_pinned
            && let Some(donor) = donor_arena
            && let Some(&(_held_bound, held_seq)) = self.arenas.compact_held.get(&donor)
        {
            // Clear a stale `donor_pinned: true` cancellation ONLY when a genuine donor-unpinning
            // event (`expand_donor_freed(donor)`) fired after `T0` (`answer_held()`). Never clear
            // based on local `allocator.census_past == 0`: a remote cross-host P/D `StandingLend`
            // (`BufferPool::borrows`) can pin `kv_ro`'s tail with zero local running holders.
            if self.arenas.donor_free_seq_of(donor) > held_seq {
                effective_donor_pinned = false;
                self.arenas.compact_held.remove(&donor);
                tracing::debug!(
                    arena,
                    donor,
                    held_seq,
                    current_seq = self.arenas.donor_free_seq_of(donor),
                    "cleared stale donor_pinned cancellation after post-Held donor progress"
                );
            }
        }
        if effective_donor_pinned {
            self.record_pinned_donor(arena);
        } else if let Some(donor) = donor_arena {
            self.arenas.compact_held.remove(&donor);
        }
        let _ = self.arenas.expand_take_dual(ExpandInput::CancelInFlight {
            arena,
            flight_id: id,
            donor_pinned: effective_donor_pinned,
        })?;
        if was_expanding && !self.arenas.is_expanding(arena) {
            self.wake_after_expand_settled(arena);
            // If a cancelled `RwToRo` flight left unpublished publish pages parked in `kv_rw`
            // (deferred by `relieve_immutable_publish` while `grow_immutable` returned
            // `Expanding`), drain them now through `relieve_immutable_publish` so cold `kv_ro`
            // blocks recycle in place instead of stranding those pages in `kv_rw`.
            if self.dual_pair(arena).is_some_and(|(_, ro)| ro == arena)
                && self.arenas.parked_publishes.has_for_ro(arena)
            {
                self.drain_parked_publishes(arena);
            }
        }
        Ok(())
    }

    /// Handles `Message::RegionSessions`: rejects missing layout regions with an explicit error
    /// and ignores out-of-order updates carrying an older monotonic `version` than the last
    /// applied session count.
    pub(super) fn apply_region_sessions(
        &mut self,
        region: u8,
        sessions: u32,
        version: u64,
    ) -> Result<(), Error> {
        let arena = u32::from(region);
        let _ = self.arenas.part_bytes_of(arena)?;
        if let Some(&(_, prev_version)) = self.arenas.region_sessions.get(&arena)
            && version < prev_version
        {
            tracing::debug!(
                arena,
                sessions,
                version,
                prev_version,
                "ignored stale out-of-order RegionSessions update"
            );
            return Ok(());
        }
        if self.dual_pair(arena).is_some()
            && !self.arenas.expand_take_dual(ExpandInput::SetSessions {
                arena,
                sessions,
                version,
            })?
        {
            return Ok(());
        }
        let prev = self
            .arenas
            .region_sessions
            .insert(arena, (sessions, version))
            .map(|(old, _)| old);
        if prev.map_or(sessions <= 1, |old| sessions < old) {
            self.trigger_hold_shrink(&[]);
            // If an immutable dual-arena previously deferred expansion solely due to
            // `SharedSession` while coexisting with another epoch, trigger its `RwToRo` shift
            // immediately once the peer session closes (`sessions <= 1`) so blocks parked in
            // `kv_rw` flush into `kv_ro` without waiting for another commit or eviction.
            if sessions <= 1
                && self.arenas.expand_refused.get(&arena) == Some(&ExpandRule::SharedSession)
                && let Some((rw, ro)) = self.dual_pair(arena)
                && arena == ro
                && !self.arenas.bounds.iter().any(|bound| bound.arena == ro)
            {
                let rw_reserve = self.dual_rw_reserve_bytes(rw);
                let _ = self.grow_immutable(ro, self.part(ro), rw_reserve);
            }
        }
        Ok(())
    }

    /// Decision for an immutable dual-arena (`kv_ro`) publish shortfall before resorting to
    /// in-place LRU eviction.
    pub(in crate::scheduler) fn grow_immutable(
        &mut self,
        ro: u32,
        lack_bytes: u64,
        rw_reserve_bytes: u64,
    ) -> ImmutableGrowth {
        let growing = |this: &Self| {
            this.arenas
                .expand
                .active_flight(ro)
                .is_some_and(|flight| flight.target == hlse_core::dual_pool::Subregion::Immutable)
        };
        if growing(self) {
            return ImmutableGrowth::Expanding;
        }
        // The writable half gives a segment only when it has no demand the segment may be
        // needed for: a segment shifted back to it for requests that fell short or were
        // preempted stays there until they placed their pages, so the two shifts never chase
        // each other.
        let Some((rw, _)) = self.dual_pair(ro) else {
            return ImmutableGrowth::Evict;
        };
        let segment_bytes = match self.arenas.part_bytes_of(rw) {
            Ok(bytes) => bytes.max(1),
            Err(error) => {
                self.fail(error);
                return ImmutableGrowth::Evict;
            }
        };
        if self.writable_unmet(rw, segment_bytes, lack_bytes.div_ceil(segment_bytes).max(1)) {
            return ImmutableGrowth::Evict;
        }
        if self.expand_ro_with_rw_reserve(ro, lack_bytes, rw_reserve_bytes) || growing(self) {
            return ImmutableGrowth::Expanding;
        }
        let (rw_held, _) = self.allocator.occupied_usage(rw);
        let rw_held_units = u32::try_from(rw_held.div_ceil(segment_bytes)).unwrap_or(u32::MAX);
        let rw_reserve_units =
            u32::try_from(rw_reserve_bytes.div_ceil(segment_bytes)).unwrap_or(u32::MAX);
        if self
            .arenas
            .expand
            .should_defer_ro_eviction(ro, rw_held_units, rw_reserve_units)
        {
            ImmutableGrowth::Deferred
        } else {
            ImmutableGrowth::Evict
        }
    }

    /// Records why the read-only half could not give the flight on `arena`'s pair the segments it
    /// asked for (`CancelExpand` with the donor pinned): the pages past the room left after the
    /// flight, how many of them the pool fixed (another queue pair's tables name them, as during
    /// a generation's trial) and how many lie outside the allocator's runs, neither of which a
    /// move relocates. Read only on this refusal, never on a step.
    fn record_pinned_donor(&self, arena: u32) {
        let Some(flight) = self.arenas.expand.active_flight(arena) else {
            return;
        };
        if flight.from_free || flight.donor != hlse_core::dual_pool::Subregion::Immutable {
            return;
        }
        let Some((_, ro)) = self.dual_pair(arena) else {
            return;
        };
        let asked = u64::from(flight.units).saturating_mul(self.part(ro));
        let bound = self.allocator.bytes(ro).saturating_sub(asked);
        let (pages, fixed, outside) = self.allocator.census_past(ro, bound);
        tracing::info!(
            arena = ro,
            bound,
            reach = self.allocator.reach(ro).0,
            pages,
            fixed,
            outside,
            "the read-only tail an expansion of the writable half asked for is held"
        );
    }

    /// Wakes waiters deferred while a dual-arena conversion on `arena` was in flight or while
    /// `arena` was marked `DonorPinned`, including partner-arena shortages serialized behind
    /// `ExpandRule::InFlight`. Captures live partner shortage before `wake_short_imports` clears
    /// `is_shortage_waiting` flags.
    fn wake_after_expand_settled(&mut self, arena: u32) {
        let partner_shortage = self.dual_pair(arena).and_then(|(rw, ro)| {
            let partner = if arena == ro { rw } else { ro };
            let lacking = self.deferred_shortage_bytes(partner);
            (lacking > 0).then_some((partner, lacking))
        });
        self.wake_short_imports();
        if self.serving.shortage_waiting() > 0 {
            self.take(hlse_core::serving::Input::WakeShortage { group: None });
        }
        self.submit_roomed_imports();
        self.load_room();
        if let Some((partner, lacking)) = partner_shortage {
            let _ = self.expand_arena(partner, lacking);
        }
    }

    /// Deterministic wake event: pages or cached blocks were freed/unheld in `arena`, clearing
    /// its pinned-donor bit inside [`DualExpandPolicy`] without wall-clock timers. When this
    /// transitions `arena` from pinned to unpinned, wakes shortage-stalled imports, host loads,
    /// and partner-arena expansions waiting on the freed donor.
    pub(in crate::scheduler) fn expand_donor_freed(&mut self, arena: u32) {
        let entry = self.arenas.donor_free_seq.entry(arena).or_insert(0);
        *entry = entry.saturating_add(1);
        let was_pinned = self.arenas.expand.donor_pinned(arena);
        if let Err(error) = self
            .arenas
            .expand_take_if_dual(arena, ExpandInput::DonorFreed { arena })
        {
            self.fail(error);
            return;
        }
        if was_pinned && !self.arenas.expand.donor_pinned(arena) {
            self.arenas.compact_held.remove(&arena);
            self.wake_after_expand_settled(arena);
        }
    }

    /// Notifies every dual-arena immutable partner (`kv_ro`) of this scheduler that a donor pin
    /// completed in the buffer pool (such as a `Release`/`Detach`, `LendReturned`, or dual-arena
    /// `Commit`/`Publish` completion).
    pub(in crate::scheduler) fn notify_all_ro_donor_freed(&mut self) {
        let mut ro_arenas = Vec::new();
        for arena in self.context_arenas() {
            if let Some((_, ro)) = self.dual_pair(arena)
                && !ro_arenas.contains(&ro)
            {
                ro_arenas.push(ro);
            }
        }
        for ro in ro_arenas {
            self.expand_donor_freed(ro);
        }
    }

    /// Returns `Some((rw, ro))` when `arena` is either half of a dual-arena context class
    /// (`[rw, ro]`) on any worker group of this scheduler, or `None` for single-arena classes.
    pub(in crate::scheduler) fn dual_pair(&self, arena: u32) -> Option<(u32, u32)> {
        self.arenas.expand.dual_pair(arena)
    }

    /// Joint `(held_bytes, capacity_bytes)` across `arena` and its dual-arena partner (if any),
    /// including unmapped segments held in the shared physical pool.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] if a registered dual-arena pair lacks `part_bytes` or
    /// `pool_units` in the mirror.
    pub(in crate::scheduler) fn joint_usage(&self, arena: u32) -> Result<(u64, u64), Error> {
        let Some((rw, ro)) = self.dual_pair(arena) else {
            return Ok(self.allocator.usage(arena));
        };
        let (rw_held, rw_size) = self.allocator.usage(rw);
        let (ro_held, ro_size) = self.allocator.usage(ro);
        let mapped = rw_size.saturating_add(ro_size);
        let part = self.arenas.part_bytes_of(rw)?;
        let pool_units = self.arenas.expand.pool_units(rw).ok_or_else(|| {
            Error::Storage(format!(
                "dual-arena mirror missing pool_units for arena {rw}"
            ))
        })?;
        let total = u64::from(pool_units).saturating_mul(part).max(mapped);
        Ok((rw_held.saturating_add(ro_held), total))
    }

    /// Unmapped physical bytes remaining in the shared pool of dual-arena pair `(rw, ro)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] if `rw` is missing `part_bytes` or unregistered in
    /// [`DualExpandPolicy`].
    pub(in crate::scheduler) fn free_pool_bytes(&self, rw: u32, _ro: u32) -> Result<u64, Error> {
        let part = self.arenas.part_bytes_of(rw)?;
        let free_units = self.arenas.expand.free_units(rw).ok_or_else(|| {
            Error::Storage(format!(
                "dual-arena mirror missing free_units for arena {rw}"
            ))
        })?;
        Ok(u64::from(free_units).saturating_mul(part))
    }

    /// Proactive lookahead low-watermark (in bytes) for dual-arena pair keyed by `rw`, computed by
    /// the verified [`lookahead_watermark_units`] formula from one step's demand aligned to the
    /// physical segment quantum.
    pub(in crate::scheduler) fn dual_low_watermark_bytes(
        &self,
        rw: u32,
        step_demand_bytes: u64,
    ) -> Result<u64, Error> {
        let part = self.arenas.part_bytes_of(rw)?;
        let step_units = u32::try_from(step_demand_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let quantum = self
            .arenas
            .expand
            .quantum_units(rw)
            .filter(|&q| q > 0)
            .ok_or_else(|| {
                Error::Storage(format!(
                    "dual-arena mirror missing positive quantum_units for arena {rw}"
                ))
            })?;
        Ok(u64::from(lookahead_watermark_units(step_units, quantum)).saturating_mul(part))
    }

    /// Steady-state `kv_rw` headroom cushion (in bytes) for dual-arena pair keyed by `rw` when
    /// `free_pool == 0`, computed by the verified [`rw_headroom_units`] formula aligned to the
    /// physical segment quantum.
    pub(in crate::scheduler) fn dual_steady_rw_headroom_bytes(
        &self,
        rw: u32,
        rw_reserve_bytes: u64,
    ) -> Result<u64, Error> {
        let part = self.arenas.part_bytes_of(rw)?;
        let reserve_units = u32::try_from(rw_reserve_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let quantum = self
            .arenas
            .expand
            .quantum_units(rw)
            .filter(|&q| q > 0)
            .ok_or_else(|| {
                Error::Storage(format!(
                    "dual-arena mirror missing positive quantum_units for arena {rw}"
                ))
            })?;
        Ok(u64::from(rw_headroom_units(reserve_units, quantum)).saturating_mul(part))
    }

    /// Whether writable dual-arena `rw` can request epoch-private quota-backed segment creation
    /// while its paired `ro` is shared across coexisting sessions (`ro_sessions > 1`), queried
    /// directly from the verified [`DualExpandPolicy`].
    pub(in crate::scheduler) fn can_grow_mutable_under_shared_ro(
        &self,
        rw: u32,
    ) -> Result<bool, Error> {
        Ok(self.serving.allows_arena_expansion() && self.arenas.expand.can_grow_private_quota(rw))
    }

    /// Single source of truth for whether writable dual-arena `rw` (paired with `ro`) can expand
    /// via any verified [`DualExpandPolicy`] path:
    /// 1. unmapped segments in the shared free pool (`free_pool > 0`),
    /// 2. epoch-private quota-backed growth under shared `kv_ro` (`can_grow_private_quota`), or
    /// 3. cross-frontier `ro -> rw` migration when `ro` is unshared (`region_sessions(ro) <= 1`)
    ///    and the caller confirms `ro_has_donor_room`.
    pub(in crate::scheduler) fn can_grow_dual_mutable(
        &self,
        rw: u32,
        ro: u32,
        ro_has_donor_room: bool,
    ) -> Result<bool, Error> {
        if !self.serving.allows_arena_expansion() {
            return Ok(false);
        }
        if self.free_pool_bytes(rw, ro)? > 0 {
            return Ok(true);
        }
        if self.arenas.expand.can_grow_private_quota(rw) {
            return Ok(true);
        }
        Ok(self.arenas.region_sessions(ro) <= 1 && ro_has_donor_room)
    }

    /// Delegates dual-arena expansion admission and coarse batch sizing exclusively to the verified
    /// [`DualExpandPolicy`] with zero extra writable-half reserve (`rw_reserve_bytes == 0`) and
    /// emits `Output::ExpandArena` iff it outputs `ExpandOutput::Expand`.
    pub(in crate::scheduler) fn expand_arena(&mut self, target: u32, missing_bytes: u64) -> bool {
        self.expand_ro_with_rw_reserve(target, missing_bytes, 0)
    }

    /// Delegates dual-arena expansion admission and coarse batch sizing exclusively to the verified
    /// [`DualExpandPolicy`] while reserving `rw_reserve_bytes` on the paired writable half
    /// (`kv_rw`).
    pub(in crate::scheduler) fn expand_ro_with_rw_reserve(
        &mut self,
        target: u32,
        missing_bytes: u64,
        rw_reserve_bytes: u64,
    ) -> bool {
        match self.try_request_arena_expansion(target, missing_bytes, rw_reserve_bytes) {
            Ok(emitted) => emitted,
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    fn try_request_arena_expansion(
        &mut self,
        target: u32,
        missing_bytes: u64,
        rw_reserve_bytes: u64,
    ) -> Result<bool, Error> {
        // Mutual exclusion with active drain (`NoExpandDuringDrain`), enforced by `core::Serving`.
        if !self.serving.allows_arena_expansion() {
            return Ok(false);
        }
        let Some((rw, ro)) = self.dual_pair(target) else {
            return Ok(false);
        };
        // Never migrate segments out of a fenced `kv_ro` or grow a fenced `kv_rw` behind an active
        // handover release plan. When `kv_rw` itself is unfenced and only its paired `kv_ro` is
        // fenced, allow `kv_rw` to draw strictly from already-parked free-pool units (`free > 0`),
        // clamped to `free` so `DualExpandPolicy` emits `from_free = true` and never touches
        // fenced `kv_ro`.
        if self.arenas.fences.contains_key(&rw) {
            return Ok(false);
        }
        let free_only_cap = if self.arenas.fences.contains_key(&ro) {
            if target != rw {
                return Ok(false);
            }
            let free = self.arenas.expand.free_units(rw).unwrap_or(0);
            if free == 0 {
                return Ok(false);
            }
            Some(free)
        } else {
            None
        };
        // Coalesce concurrent waiting shortage demand across requests parked in shortage wait on
        // `kv_rw` so a post-promote surge emits one multi-segment `ExpandArena` flight instead of
        // N serial 1-segment flights, without counting normal in-flight grows that already fit in
        // `kv_rw` (which would over-expand past `rw_high` and trigger `RoToRw <-> RwToRo`
        // ping-pong).
        let effective_missing = if target == rw {
            missing_bytes.max(self.deferred_shortage_bytes(rw))
        } else {
            missing_bytes
        };
        let target_part = self.arenas.part_bytes_of(target)?;
        let mut missing_units =
            u32::try_from(effective_missing.div_ceil(target_part).max(1)).unwrap_or(u32::MAX);
        if let Some(free) = free_only_cap {
            missing_units = missing_units.min(free);
        }
        let rw_part = self.arenas.part_bytes_of(rw)?;
        let (rw_held, _) = self.allocator.occupied_usage(rw);
        let rw_held_units = u32::try_from(rw_held.div_ceil(rw_part)).unwrap_or(u32::MAX);
        let rw_reserve_units =
            u32::try_from(rw_reserve_bytes.div_ceil(rw_part)).unwrap_or(u32::MAX);

        self.arenas.expand.take(ExpandInput::RequestExpand {
            target_arena: target,
            missing_units,
            rw_held_units,
            rw_reserve_units,
        });
        let mut emitted = false;
        while let Some(out) = self.arenas.expand.next() {
            match out {
                ExpandOutput::Expand {
                    target_arena,
                    donor_arena,
                    units,
                    flight_id,
                    ..
                } => {
                    if let (Ok(target_u8), Ok(donor_u8)) =
                        (u8::try_from(target_arena), u8::try_from(donor_arena))
                    {
                        self.emit(Output::ExpandArena {
                            target: target_u8,
                            donor: donor_u8,
                            units,
                            flight_id: ExpandFlightId::Policy(flight_id),
                        });
                        emitted = true;
                    }
                }
                ExpandOutput::Refused {
                    rule: rule @ (ExpandRule::UnknownPair | ExpandRule::InvalidPair),
                } => {
                    return Err(Error::Storage(format!(
                        "RequestExpand rejected for arena {target}: {rule:?}"
                    )));
                }
                // An expansion or a resize in flight answers the demand already.
                ExpandOutput::Refused {
                    rule: ExpandRule::InFlight | ExpandRule::Resizing,
                } => {}
                ExpandOutput::Refused { rule } => {
                    if self.arenas.expand_refused.insert(target, rule) != Some(rule) {
                        tracing::info!(
                            arena = target,
                            missing_units,
                            ?rule,
                            "the expansion policy refused to grow a dual arena"
                        );
                    }
                }
            }
        }
        if emitted {
            self.arenas.expand_refused.remove(&target);
        }
        Ok(emitted)
    }

    /// Pre-handover working-set check for `ro_region`: before `handover::describe_release` fences
    /// `kv_ro`, asks `DualExpandPolicy` (the single verified expansion entry point) for an
    /// Before `handover::describe_release` fences a dual-arena `kv_ro` region (`ro_region`),
    /// checks whether its paired writable `kv_rw` needs headroom to absorb active next-block
    /// allocations and transient concurrency surges across the multi-second handover fence, and
    /// if so asks the verified [`DualExpandPolicy`] for a synchronous expansion flight.
    ///
    /// Covers both per-size-class slab slot deficits (every writable size class matching
    /// [`Self::dual_rw_reserve_bytes`], preventing small-class free bytes from masking zero free
    /// cells in large recurrent-state classes) and the verified steady-state headroom cushion
    /// [`Self::dual_steady_rw_headroom_bytes`] (`rw_headroom_units`, strictly `2 * quantum` below
    /// `RwToRo`'s `rw_high` hysteresis floor). Returns `None` when `kv_rw` is idle with no
    /// deferred shortage, already holds its required slots and headroom, or expansion is not
    /// currently admissible.
    pub(in crate::scheduler) fn provision_dual_writable(
        &mut self,
        ro_region: u8,
    ) -> Option<(u8, u8, u32, ExpandFlightId)> {
        if !self.serving.allows_arena_expansion() {
            return None;
        }
        let ro_arena = u32::from(ro_region);
        let (rw, ro) = self.dual_pair(ro_arena)?;
        if ro != ro_arena {
            return None;
        }
        if self.arenas.fences.contains_key(&rw) || self.arenas.fences.contains_key(&ro) {
            return None;
        }
        let next_block = self.writable_next_block_places(rw);
        let (rw_held, rw_cap) = self.allocator.occupied_usage(rw);
        let has_active_work = rw_held > 0 || !next_block.is_empty();
        let returning = self.dual_rw_returning(rw);
        let rw_reserve_bytes = self.dual_rw_reserve_bytes(rw);
        let (slot_deficit, headroom_deficit) = if has_active_work {
            let demand = self.dual_rw_reserve_places(rw);
            let slot_deficit = self
                .dual_rw_slot_deficit_bytes(rw, &demand, &returning)
                .unwrap_or(0);
            let steady_headroom = self
                .dual_steady_rw_headroom_bytes(rw, rw_reserve_bytes)
                .ok()?;
            let rw_returning_bytes = returning.bytes().get(&rw).copied().unwrap_or(0);
            let rw_effective_free = rw_cap
                .saturating_sub(rw_held)
                .saturating_add(rw_returning_bytes);
            (
                slot_deficit,
                steady_headroom.saturating_sub(rw_effective_free),
            )
        } else {
            (0, 0)
        };
        let deficit_bytes = slot_deficit
            .max(headroom_deficit)
            .max(self.deferred_shortage_bytes(rw));
        if deficit_bytes == 0 {
            return None;
        }
        let rw_part = self.arenas.part_bytes_of(rw).ok()?;
        let missing_units =
            u32::try_from(deficit_bytes.div_ceil(rw_part).max(1)).unwrap_or(u32::MAX);
        let rw_held_units = u32::try_from(rw_held.div_ceil(rw_part)).unwrap_or(u32::MAX);
        let rw_reserve_units =
            u32::try_from(rw_reserve_bytes.div_ceil(rw_part)).unwrap_or(u32::MAX);

        self.arenas.expand.take(ExpandInput::RequestExpand {
            target_arena: rw,
            missing_units,
            rw_held_units,
            rw_reserve_units,
        });
        let mut flight = None;
        while let Some(out) = self.arenas.expand.next() {
            if let ExpandOutput::Expand {
                target_arena,
                donor_arena,
                units,
                flight_id,
                ..
            } = out
                && let (Ok(target_u8), Ok(donor_u8)) =
                    (u8::try_from(target_arena), u8::try_from(donor_arena))
            {
                flight = Some((
                    target_u8,
                    donor_u8,
                    units,
                    ExpandFlightId::Policy(flight_id),
                ));
            }
        }
        flight
    }

    /// The arena the buffer pool numbers the layout's region `region`.
    pub(super) fn arena(&self, region: u8) -> u32 {
        self.arenas.arena(region)
    }

    /// Active session count sharing `arena` (`Message::RegionSessions`), defaulting to `1`
    /// (unshared) when not yet reported.
    pub(super) fn region_sessions(&self, arena: u32) -> u32 {
        self.arenas.region_sessions(arena)
    }

    /// Whether any segmented device KV arena of `class` currently holds active `BufferPool` bytes
    /// exceeding what this engine's ranks actually map (stored authoritatively in `allocator`).
    pub(super) fn class_exceeds_mapped(&self, class: u8) -> bool {
        for worker in &self.groups {
            for &region in worker.regions(class) {
                if let Some(&num) = self.arenas.region_numbers.get(usize::from(region)) {
                    let arena = u32::from(num);
                    if self
                        .allocator
                        .mapped_limit(arena)
                        .is_some_and(|limit| self.allocator.bytes(arena) > limit)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// `Resize`: the region's arena takes `units` of its part bytes; the reply is the units it
    /// reached, at its `Resized`.
    pub(super) fn resize(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        self.resize_with(region, units, ResizeReply::Direct(reply));
    }

    /// `ExpandResize`: dual-arena expansion resize linearized against active handover `Fence`s and
    /// `BoundMode::Wait`/`BoundMode::Compact` bounds on `region`. Rejects with `None` without
    /// cancelling the bound when handover owns the arena; otherwise performs the resize and
    /// replies `Some(reached_units)`.
    pub(super) fn expand_resize(&mut self, region: u8, units: u32, reply: Sender<Option<u32>>) {
        let arena = u32::from(region);
        let handover_active = self.arenas.fences.contains_key(&arena)
            || self
                .arenas
                .bounds
                .iter()
                .any(|bound| bound.arena == arena && bound.is_handover_bound());
        if handover_active {
            let _ = reply.send(None);
            return;
        }
        self.end_bounds(Some(arena));
        self.resize_with(region, units, ResizeReply::Expand(reply));
    }

    fn resize_with(&mut self, region: u8, units: u32, reply: ResizeReply) {
        let arena = u32::from(region);
        let part = match self.arenas.part_bytes_of(arena) {
            Ok(part) => part,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let bytes = u64::from(units).saturating_mul(part);
        if self
            .allocator
            .mapped_limit(arena)
            .is_some_and(|limit| bytes > limit)
        {
            self.allocator.set_mapped_limit(arena, bytes);
        }
        if self.context_arenas().contains(&arena) {
            self.pair.submit(runtime::Request::Lease { arena });
        }
        self.submit_target(arena, bytes, Some(reply));
    }

    /// Asks the pool to end each group's `slots` region at the group's step-page-backed slots
    /// again while it holds rows past them ([`WorkerGroup::unbacked_rows`]): a row that came
    /// free leaves the region with this resize, before the pool could give it to a new owner.
    /// Called when a slot row comes free: an owner's detach was answered and its stamps
    /// returned, or a lend ended. A draining scheduler attaches no owner and asks nothing.
    pub(super) fn trim_slot_rows(&mut self) {
        if self.control.is_draining() {
            return;
        }
        let trims: Vec<(u32, u64)> = self
            .groups
            .iter()
            .filter(|group| group.unbacked_rows > 0)
            .filter_map(|group| {
                let arena = self
                    .arenas
                    .region_numbers
                    .get(usize::from(group.layout.slots))
                    .copied()
                    .map(u32::from)?;
                let part = self.arenas.part_bytes.get(&arena).copied()?;
                Some((arena, u64::from(group.mapped_slots).saturating_mul(part)))
            })
            .collect();

        for (arena, bytes) in trims {
            self.submit_target(arena, bytes, None);
        }
    }

    /// Submits declarative `SetTarget { arena, bytes }` to the pool.
    pub(super) fn submit_target(&mut self, arena: u32, bytes: u64, reply: Option<ResizeReply>) {
        let seq = self.arenas.next_target_seq;
        self.arenas.next_target_seq = self.arenas.next_target_seq.saturating_add(1);
        self.arenas
            .in_flight_publishes
            .note_target_submitted(arena, seq);
        self.pair
            .submit(runtime::Request::SetTarget { arena, bytes });
        self.arenas.resizing.push(PendingTarget {
            arena,
            asked: bytes,
            reply,
            lease_retried: false,
            seq,
        });
        if let Err(error) = self.arenas.expand_take_if_dual(
            arena,
            ExpandInput::SetResizing {
                arena,
                resizing: true,
            },
        ) {
            self.fail(error);
        }
    }

    /// Whether a `SetTarget` of `arena` is still unanswered.
    pub(super) fn resizing(&self, arena: u32) -> bool {
        self.arenas.is_resizing(arena)
    }

    /// Handles `Completion::Refused { cause }` for an in-flight `Request::SetTarget { arena, bytes }`.
    pub(super) fn target_refused(&mut self, arena: u32, bytes: u64, cause: runtime::Cause) {
        let Some(position) = self
            .arenas
            .resizing
            .iter()
            .position(|entry| entry.arena == arena)
        else {
            tracing::warn!(
                arena,
                bytes,
                ?cause,
                "the buffer pool refused an untracked SetTarget request"
            );
            return;
        };
        let mut pending = self.arenas.resizing.remove(position);
        let retry_relevant = pending.reply.is_some()
            || self.control.is_shrinking_drain()
            || self.arenas.bounds.iter().any(|bound| bound.arena == arena);
        if cause == runtime::Cause::Class
            && retry_relevant
            && self.context_arenas().contains(&arena)
            && !pending.lease_retried
        {
            pending.lease_retried = true;
            tracing::warn!(
                arena,
                bytes,
                ?cause,
                "the buffer pool refused a SetTarget after a lost lease; re-acquiring lease once"
            );
            self.pair.submit(runtime::Request::Lease { arena });
            self.pair.submit(runtime::Request::SetTarget {
                arena,
                bytes: pending.asked,
            });
            self.arenas.resizing.push(pending);
            if let Err(error) = self.arenas.expand_take_if_dual(
                arena,
                ExpandInput::SetResizing {
                    arena,
                    resizing: true,
                },
            ) {
                self.fail(error);
            }
            return;
        }

        tracing::warn!(
            arena,
            bytes,
            ?cause,
            "the buffer pool refused a SetTarget request; settling waiter with current arena units"
        );
        let cur_bytes = self.allocator.bytes(arena);
        let part = match self.arenas.part_bytes_of(arena) {
            Ok(part) => part,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let cur_units = u32::try_from(cur_bytes / part).unwrap_or(u32::MAX);
        let still_resizing = self.resizing(arena);
        let was_expanding = self.arenas.is_expanding(arena);
        if let Err(error) = self.arenas.expand_take_if_dual(
            arena,
            ExpandInput::SetResizing {
                arena,
                resizing: still_resizing,
            },
        ) {
            self.fail(error);
            return;
        }
        if let Some(flight_id) = self.arenas.expand.active_flight_id(arena)
            && let Err(error) = self.arenas.expand_take_dual(ExpandInput::CancelInFlight {
                arena,
                flight_id,
                donor_pinned: false,
            })
        {
            self.fail(error);
            return;
        }
        if was_expanding && !self.arenas.is_expanding(arena) {
            if let Some((rw, ro)) = self.dual_pair(arena) {
                let partner = if arena == ro { rw } else { ro };
                self.arenas.compact_held.remove(&partner);
            }
            self.wake_after_expand_settled(arena);
            // If a cancelled `RwToRo` flight left unpublished publish pages parked in `kv_rw`
            // (deferred by `relieve_immutable_publish` while `grow_immutable` returned
            // `Expanding`), drain them now through `relieve_immutable_publish` so cold `kv_ro`
            // blocks recycle in place instead of stranding those pages in `kv_rw`.
            if self.dual_pair(arena).is_some_and(|(_, ro)| ro == arena)
                && self.arenas.parked_publishes.has_for_ro(arena)
            {
                self.drain_parked_publishes(arena);
            }
        }
        if !still_resizing && self.serving.shortage_waiting() > 0 {
            self.take(hlse_core::serving::Input::WakeShortage { group: None });
        }
        if let Some(reply) = pending.reply {
            reply.send(cur_units);
        }
        if self.control.is_shrinking_drain() {
            self.control
                .take(hlse_core::serving::ControlInput::DrainTargetRefused { arena });
            let mut shrink_failed = false;
            while let Some(out) = self.control.next() {
                if matches!(
                    out,
                    hlse_core::serving::ControlOutput::DrainShrinkRefused { .. }
                ) {
                    shrink_failed = true;
                }
            }
            if shrink_failed {
                self.emit(Output::DrainFailed(format!(
                    "draining arena {arena} shrink to 0 refused: {cause:?}"
                )));
            }
            self.respond_to_drain();
            self.give_back();
        }
        self.arenas
            .in_flight_publishes
            .mark_resized_through(arena, pending.seq);
        self.bound_resized(arena, cur_bytes);
    }

    /// The `Resized` of the first unanswered `SetTarget` of `arena`, which takes `bytes`.
    pub(super) fn resized(&mut self, arena: u32, bytes: u64, given: u64) {
        let part = match self.arenas.part_bytes_of(arena) {
            Ok(part) => part,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let units = u32::try_from(bytes / part).unwrap_or(u32::MAX);
        let given_units = u32::try_from(given / part).unwrap_or(u32::MAX);
        // The units the answered `SetTarget` asked for. For a group's `slots` region they are
        // the request slots the engine mapped step pages for; the region reaches more when
        // owners still hold rows past them, and those rows are not backed.
        let asked_units = self
            .arenas
            .resizing
            .iter()
            .find(|entry| entry.arena == arena)
            .map_or(units, |entry| {
                u32::try_from(entry.asked / part).unwrap_or(u32::MAX)
            });
        let backed = units.min(asked_units);
        let mut slots_grew = false;
        for group in &mut self.groups {
            if self
                .arenas
                .region_numbers
                .get(usize::from(group.layout.slots))
                .copied()
                .map(u32::from)
                == Some(arena)
            {
                let open = group.open_slots();
                group.mapped_slots = backed.min(group.capacity.slots);
                group.unbacked_rows = units - backed;
                if group.open_slots() > open {
                    slots_grew = true;
                }
            }
        }
        // Waiting requests are admitted by the step that reads this completion
        // (`Scheduler::step` admits after its completions); moves and returns are woken here.
        if slots_grew {
            if self.handoff.has_waiting_move_slots() {
                self.flush_waiting_move_slots();
            }
            if !self.handoff.pending_returns.is_empty() {
                self.flush_pending_returns();
            }
        }
        // A resize changes the room the arena holds, so a demand of it refused before (or a
        // refused leading step-page chunk) may be asked again for what it lacks now.
        self.arenas.refused.remove(&arena);
        for group in &mut self.groups {
            group.clear_refused_chunks();
        }
        let pending = self
            .arenas
            .resizing
            .iter()
            .position(|entry| entry.arena == arena)
            .map(|position| self.arenas.resizing.remove(position));
        if let Some(seq) = pending.as_ref().map(|entry| entry.seq) {
            self.arenas
                .in_flight_publishes
                .mark_resized_through(arena, seq);
        }
        let still_resizing = self.resizing(arena);
        let was_expanding = self.arenas.is_expanding(arena);
        if let Err(error) = self.arenas.expand_take_if_dual(
            arena,
            ExpandInput::SetResizing {
                arena,
                resizing: still_resizing,
            },
        ) {
            self.fail(error);
            return;
        }
        if let Err(error) = self.arenas.expand_take_if_dual(
            arena,
            ExpandInput::Resized {
                arena,
                units,
                given_units,
            },
        ) {
            self.fail(error);
            return;
        }
        if was_expanding && !self.arenas.is_expanding(arena) {
            if let Some((rw, ro)) = self.dual_pair(arena) {
                let partner = if arena == ro { rw } else { ro };
                self.arenas.compact_held.remove(&partner);
            }
            self.wake_after_expand_settled(arena);
            // If a cancelled `RwToRo` flight left unpublished publish pages parked in `kv_rw`
            // (deferred by `relieve_immutable_publish` while `grow_immutable` returned
            // `Expanding`), drain them now through `relieve_immutable_publish` so cold `kv_ro`
            // blocks recycle in place instead of stranding those pages in `kv_rw`.
            if self.dual_pair(arena).is_some_and(|(_, ro)| ro == arena)
                && self.arenas.parked_publishes.has_for_ro(arena)
            {
                self.drain_parked_publishes(arena);
            }
        } else if bytes > given {
            self.wake_short_imports();
        }
        if !still_resizing && self.serving.shortage_waiting() > 0 {
            self.take(hlse_core::serving::Input::WakeShortage { group: None });
        }

        let is_context = self.context_arenas().contains(&arena);
        let asked = pending.as_ref().map_or(bytes, |entry| entry.asked);
        let is_reply = pending.as_ref().is_some_and(|entry| entry.reply.is_some());
        if let Some(reply) = pending.and_then(|entry| entry.reply) {
            reply.send(units);
        }

        // Any shrinking `SetTarget` (`asked < given`) may have evicted unheld cached blocks past
        // `asked` server-side via `ConvergeTarget`; reconcile the scheduler's catalogue once
        // whenever cached keys may still exist or a final drain shrink stopped short of `asked`.
        let final_drain_short = bytes > asked
            && self.control.is_shrinking_drain()
            && self
                .control
                .drain_shrinking()
                .is_some_and(|pending| pending.contains(&arena));
        if (asked < given || bytes < given)
            && is_context
            && (self.has_cached_evictables() || final_drain_short)
        {
            self.relist_shrunk();
        }

        if is_reply {
            let mapped = self.allocator.mapped_limit(arena).unwrap_or(u64::MAX);
            let kept = asked.max(given).min(mapped);
            if bytes > kept && is_context {
                self.hold_shrink(arena, kept);
                return;
            }
            if asked < given
                && bytes <= asked
                && self
                    .allocator
                    .mapped_limit(arena)
                    .is_some_and(|limit| bytes < limit)
            {
                self.allocator.set_mapped_limit(arena, bytes);
            }
        }

        if self.control.is_shrinking_drain() {
            self.control
                .take(hlse_core::serving::ControlInput::DrainTargetResized { arena, bytes });
            let mut drain_updated = false;
            while let Some(out) = self.control.next() {
                if matches!(
                    out,
                    hlse_core::serving::ControlOutput::DrainShrinkUpdated { .. }
                ) {
                    drain_updated = true;
                }
            }
            if drain_updated {
                if let Ok(region) = u8::try_from(arena) {
                    self.emit(Output::Shrunk(region, units));
                }
                // Advance `respond_to_drain` before `give_back` so once the last `giving`
                // shrink finishes on a drained scheduler it claims `drain.shrinking` instead of
                // letting `give_back` re-issue another `giving` SetTarget on the same arena.
                self.respond_to_drain();
                self.give_back();
            }
        }

        self.bound_resized(arena, bytes);
    }
}

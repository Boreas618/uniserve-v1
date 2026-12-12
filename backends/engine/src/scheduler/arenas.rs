//! Context layout metadata, arena sizing, dual-arena expansion policy, mapped-segment ceilings,
//! and resize/bound tracking.

use std::collections::{HashMap, HashSet};

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::dual_pool::expand::{lookahead_watermark_units, rw_headroom_units};
use hlse_core::dual_pool::{DualExpandPolicy, ExpandInput, ExpandOutput, ExpandRule};
use storage::runtime;

use super::allocator::Allocator;
use super::serving::Bound;
use super::types::Output;
use super::{Scheduler, WorkerGroup};

/// An unanswered declarative `Request::SetTarget` submitted to the buffer pool, tracked in
/// submission FIFO order.
pub(super) struct PendingTarget {
    pub(super) arena: u32,
    pub(super) asked: u64,
    /// Present only for an explicit `Message::Resize` whose caller waits for the reached units.
    pub(super) reply: Option<Sender<u32>>,
    /// Ensures at most one automatic `Request::Lease` re-acquisition on `Cause::Class` refusal.
    pub(super) lease_retried: bool,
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
    /// The medium of each region of the session, by its position in the session layout.
    pub(super) layout_regions: Vec<runtime::Medium>,
    /// The number the buffer pool gave each region of the session layout.
    pub(super) region_numbers: Vec<u8>,
    /// The part bytes of each region, by number: what a region's units are stated in.
    pub(super) part_bytes: HashMap<u32, u64>,
    /// The bytes each region's numbering spans, by number (`limit - reserved` units of its part
    /// bytes): the most its arena ever holds in this epoch.
    pub(super) numbered_bytes: HashMap<u32, u64>,
    /// Active session count per region number reported via `Message::RegionSessions`.
    pub(super) region_sessions: HashMap<u32, u32>,
    /// Bytes each arena with growth outstanding reaches through it (`Message::Growing`).
    pub(super) growth: HashMap<u32, u64>,
    /// Verified dual-arena expansion policy (`[MutableArena, ImmutableArena]`).
    pub(super) expand: DualExpandPolicy,
    /// Writable dual-arena regions (`kv_rw`) currently executing an epoch-private quota-backed
    /// `ExpandArena` while sibling `kv_ro` is shared across coexisting sessions (`ro_sessions > 1`).
    pub(super) rw_quota_grow_in_flight: HashSet<u32>,
    /// Writable dual-arena regions (`kv_rw`) whose last epoch-private quota-backed `ExpandArena`
    /// hit quota exhaustion while `ro_sessions > 1`; cleared deterministically on any
    /// `SetSessions`, `SetPoolCapacity`, `Resized`, or `DonorFreed` event so no spin loop occurs.
    pub(super) rw_quota_grow_exhausted: HashSet<u32>,
    /// Each `SetTarget` the pool has not answered, in submission FIFO order.
    pub(super) resizing: Vec<PendingTarget>,
    /// Bounds the scheduler waits for its regions to reach (`Message::Bound`), one per arena.
    pub(super) bounds: Vec<Bound>,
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
    pub(super) fn from_layout(
        layout: &runtime::Open,
        opened: &runtime::Opened,
        workers: &[WorkerGroup],
        decls: ContextDecls,
        region_numbers: Vec<u8>,
        allocator: &mut Allocator,
    ) -> Self {
        let ContextDecls {
            contexts,
            overwritten,
            windows,
            block_size,
        } = decls;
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
        let numbered_bytes = layout
            .regions
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let units = region.limit.saturating_sub(region.reserved);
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
                        let rw_part = part_bytes.get(&rw).copied().unwrap_or(0).max(1);
                        let ro_part = part_bytes.get(&ro).copied().unwrap_or(0).max(1);
                        let rw_mapped =
                            u32::try_from(allocator.bytes(rw) / rw_part).unwrap_or(u32::MAX);
                        let ro_mapped =
                            u32::try_from(allocator.bytes(ro) / ro_part).unwrap_or(u32::MAX);
                        let pool_units = rw_mapped.saturating_add(ro_mapped);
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
                            quantum_units,
                        });
                        while expand.next().is_some() {}
                    }
                }
            }
        }
        Self {
            layout_classes: layout.classes.clone(),
            contexts,
            overwritten,
            windows,
            block_size,
            layout_regions: layout.regions.iter().map(|region| region.tier).collect(),
            region_numbers,
            part_bytes,
            numbered_bytes,
            region_sessions: HashMap::new(),
            growth: HashMap::new(),
            expand,
            rw_quota_grow_in_flight: HashSet::new(),
            rw_quota_grow_exhausted: HashSet::new(),
            resizing: Vec::new(),
            bounds: Vec::new(),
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
        self.region_sessions.get(&arena).copied().unwrap_or(1)
    }

    /// Whether a `Resize` of `arena` is still unanswered.
    pub(super) fn is_resizing(&self, arena: u32) -> bool {
        self.resizing.iter().any(|entry| entry.arena == arena)
    }

    /// Whether `arena` has any in-flight dual-arena expansion — either a verified
    /// [`DualExpandPolicy`] free-pool/frontier transition or an epoch-private `kv_rw` quota-backed
    /// growth while sibling `kv_ro` is shared.
    pub(super) fn is_expanding(&self, arena: u32) -> bool {
        self.expand.is_expanding(arena) || self.rw_quota_grow_in_flight.contains(&arena)
    }

    /// Feeds one control input into the verified [`DualExpandPolicy`] and drains any refusal
    /// diagnostics, keeping epoch-private shared-`kv_ro` quota-grow flight/exhaustion tracking in
    /// lockstep without wall-clock timers.
    pub(super) fn expand_take(&mut self, input: ExpandInput) {
        match input {
            ExpandInput::CancelInFlight { arena } => {
                if self.rw_quota_grow_in_flight.remove(&arena) {
                    self.rw_quota_grow_exhausted.insert(arena);
                }
            }
            ExpandInput::Resized { arena, .. } => {
                self.rw_quota_grow_in_flight.remove(&arena);
                self.rw_quota_grow_exhausted.remove(&arena);
                if let Some((rw, _)) = self.expand.dual_pair(arena) {
                    self.rw_quota_grow_exhausted.remove(&rw);
                }
            }
            ExpandInput::SetPoolCapacity { rw_arena, .. } => {
                self.rw_quota_grow_exhausted.remove(&rw_arena);
            }
            ExpandInput::SetSessions { arena, sessions } if sessions <= 1 => {
                if let Some((rw, _)) = self.expand.dual_pair(arena) {
                    self.rw_quota_grow_exhausted.remove(&rw);
                }
            }
            ExpandInput::DonorFreed { arena } => {
                if let Some((rw, _)) = self.expand.dual_pair(arena) {
                    self.rw_quota_grow_exhausted.remove(&rw);
                }
            }
            ExpandInput::SetDraining { draining: true } => {
                self.rw_quota_grow_in_flight.clear();
            }
            _ => {}
        }
        self.expand.take(input);
        while self.expand.next().is_some() {}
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

    /// Feeds one control input into the verified [`DualExpandPolicy`] and drains any refusal
    /// diagnostics.
    pub(in crate::scheduler) fn expand_take(&mut self, input: ExpandInput) {
        self.arenas.expand_take(input);
    }

    /// Sets [`DualExpandPolicy`]'s physical pool capacity to `rw_mapped + ro_mapped + free_units`
    /// using the scheduler's authoritative `BufferPool`-reached arena extents, eliminating phantom
    /// `free_units` whenever `DualPool` holds mapped segments past a peer-capped region extent.
    pub(super) fn sync_free_pool(&mut self, region: u8, free_units: u32) {
        let Some((rw, ro)) = self.dual_pair(u32::from(region)) else {
            return;
        };
        let rw_part = self.arenas.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let ro_part = self.arenas.part_bytes.get(&ro).copied().unwrap_or(0).max(1);
        let rw_mapped = u32::try_from(self.allocator.bytes(rw) / rw_part).unwrap_or(u32::MAX);
        let ro_mapped = u32::try_from(self.allocator.bytes(ro) / ro_part).unwrap_or(u32::MAX);
        let pool_units = rw_mapped
            .saturating_add(ro_mapped)
            .saturating_add(free_units);
        self.expand_take(ExpandInput::SetPoolCapacity {
            rw_arena: rw,
            pool_units,
        });
    }

    /// Deterministic wake event: pages or cached blocks were freed/unheld in `arena`, clearing
    /// its pinned-donor bit inside [`DualExpandPolicy`] without wall-clock timers.
    pub(in crate::scheduler) fn expand_donor_freed(&mut self, arena: u32) {
        self.expand_take(ExpandInput::DonorFreed { arena });
    }

    /// Returns `Some((rw, ro))` when `arena` is either half of a dual-arena context class
    /// (`[rw, ro]`) on any worker group of this scheduler, or `None` for single-arena classes.
    pub(in crate::scheduler) fn dual_pair(&self, arena: u32) -> Option<(u32, u32)> {
        self.arenas.expand.dual_pair(arena)
    }

    /// Joint `(held_bytes, capacity_bytes)` across `arena` and its dual-arena partner (if any),
    /// including unmapped segments held in the shared physical pool.
    pub(in crate::scheduler) fn joint_usage(&self, arena: u32) -> (u64, u64) {
        let Some((rw, ro)) = self.dual_pair(arena) else {
            return self.allocator.usage(arena);
        };
        let (rw_held, rw_size) = self.allocator.usage(rw);
        let (ro_held, ro_size) = self.allocator.usage(ro);
        let mapped = rw_size.saturating_add(ro_size);
        let part = self.arenas.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let total = self
            .arenas
            .expand
            .pool_units(rw)
            .map_or(0, |units| u64::from(units).saturating_mul(part))
            .max(mapped);
        (rw_held.saturating_add(ro_held), total)
    }

    /// Unmapped physical bytes remaining in the shared pool of dual-arena pair `(rw, ro)`.
    pub(in crate::scheduler) fn free_pool_bytes(&self, rw: u32, _ro: u32) -> u64 {
        let part = self.arenas.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        u64::from(self.arenas.expand.free_units(rw)).saturating_mul(part)
    }

    /// Proactive lookahead low-watermark (in bytes) for dual-arena pair keyed by `rw`, computed by
    /// the verified [`lookahead_watermark_units`] formula from one step's demand aligned to the
    /// physical segment quantum.
    pub(in crate::scheduler) fn dual_low_watermark_bytes(
        &self,
        rw: u32,
        step_demand_bytes: u64,
    ) -> u64 {
        let part = self.arenas.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let step_units = u32::try_from(step_demand_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let quantum = self.arenas.expand.quantum_units(rw).unwrap_or(1).max(1);
        u64::from(lookahead_watermark_units(step_units, quantum)).saturating_mul(part)
    }

    /// Steady-state `kv_rw` headroom cushion (in bytes) for dual-arena pair keyed by `rw` when
    /// `free_pool == 0`, computed by the verified [`rw_headroom_units`] formula aligned to the
    /// physical segment quantum.
    pub(in crate::scheduler) fn dual_steady_rw_headroom_bytes(
        &self,
        rw: u32,
        rw_reserve_bytes: u64,
    ) -> u64 {
        let part = self.arenas.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let reserve_units = u32::try_from(rw_reserve_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let quantum = self.arenas.expand.quantum_units(rw).unwrap_or(1).max(1);
        u64::from(rw_headroom_units(reserve_units, quantum)).saturating_mul(part)
    }

    /// Whether writable dual-arena `rw` can request epoch-private quota-backed segment creation
    /// while its paired `ro` is shared across coexisting sessions (`ro_sessions > 1`): true iff
    /// `rw` is unshared (`rw_sessions <= 1`), `ro` is shared (`ro_sessions > 1`), no resize or
    /// quota-grow is already in flight or exhausted, and the dual pair still has unallocated
    /// numbering below its session ceiling.
    pub(in crate::scheduler) fn can_grow_mutable_under_shared_ro(&self, rw: u32) -> bool {
        let Some((pair_rw, ro)) = self.dual_pair(rw) else {
            return false;
        };
        if rw != pair_rw || !self.serving.allows_arena_expansion() {
            return false;
        }
        if self.region_sessions(rw) > 1 || self.region_sessions(ro) <= 1 {
            return false;
        }
        if self.resizing(rw)
            || self.arenas.rw_quota_grow_in_flight.contains(&rw)
            || self.arenas.rw_quota_grow_exhausted.contains(&rw)
        {
            return false;
        }
        let numbered = self.arenas.numbered_bytes.get(&rw).copied().unwrap_or(0);
        let (_, total_pool_bytes) = self.joint_usage(rw);
        total_pool_bytes < numbered
    }

    /// Delegates dual-arena expansion admission and coarse batch sizing to the verified
    /// [`DualExpandPolicy`] and emits `Output::ExpandArena` iff it outputs `ExpandOutput::Expand`,
    /// or when `target` is an epoch-private `kv_rw` refused solely by `SharedSession` (shared
    /// `kv_ro` during coexistence) with unallocated numbering remaining below its ceiling.
    pub(in crate::scheduler) fn request_arena_expansion(
        &mut self,
        target: u32,
        missing_bytes: u64,
        ro_has_reclaimable: bool,
        rw_reserve_bytes: u64,
    ) -> bool {
        // Mutual exclusion with active drain (`NoExpandDuringDrain`), enforced by `core::Serving`.
        if !self.serving.allows_arena_expansion() {
            return false;
        }
        let Some((rw, ro)) = self.dual_pair(target) else {
            return false;
        };
        let target_part = self
            .arenas
            .part_bytes
            .get(&target)
            .copied()
            .unwrap_or(0)
            .max(1);
        let missing_units =
            u32::try_from(missing_bytes.div_ceil(target_part).max(1)).unwrap_or(u32::MAX);
        let rw_part = self.arenas.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let (rw_held, _) = self.allocator.usage(rw);
        let rw_held_units = u32::try_from(rw_held.div_ceil(rw_part)).unwrap_or(u32::MAX);
        let rw_reserve_units =
            u32::try_from(rw_reserve_bytes.div_ceil(rw_part)).unwrap_or(u32::MAX);

        self.arenas.expand.take(ExpandInput::RequestExpand {
            target_arena: target,
            missing_units,
            ro_has_reclaimable,
            rw_held_units,
            rw_reserve_units,
        });
        let mut emitted = false;
        let mut refused_shared_session = false;
        while let Some(out) = self.arenas.expand.next() {
            match out {
                ExpandOutput::Expand {
                    target_arena,
                    donor_arena,
                    units,
                    ..
                } => {
                    if let (Ok(target_u8), Ok(donor_u8)) =
                        (u8::try_from(target_arena), u8::try_from(donor_arena))
                    {
                        self.emit(Output::ExpandArena {
                            target: target_u8,
                            donor: donor_u8,
                            units,
                        });
                        emitted = true;
                    }
                }
                ExpandOutput::Refused {
                    rule: ExpandRule::SharedSession,
                } => {
                    refused_shared_session = true;
                }
                ExpandOutput::Refused { .. } => {}
            }
        }
        if !emitted
            && refused_shared_session
            && target == rw
            && self.can_grow_mutable_under_shared_ro(rw)
            && let (Ok(target_u8), Ok(donor_u8)) = (u8::try_from(rw), u8::try_from(ro))
        {
            let numbered = self.arenas.numbered_bytes.get(&rw).copied().unwrap_or(0);
            let (_, total_pool_bytes) = self.joint_usage(rw);
            let spare_units =
                u32::try_from(numbered.saturating_sub(total_pool_bytes) / rw_part).unwrap_or(0);
            let quantum = self.arenas.expand.quantum_units(rw).unwrap_or(1).max(1);
            let aligned = missing_units
                .div_ceil(quantum)
                .saturating_mul(quantum)
                .max(quantum)
                .min(spare_units);
            if aligned > 0 {
                self.arenas.rw_quota_grow_in_flight.insert(rw);
                self.emit(Output::ExpandArena {
                    target: target_u8,
                    donor: donor_u8,
                    units: aligned,
                });
                emitted = true;
            }
        }
        emitted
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
        let arena = u32::from(region);
        let part = self.arenas.part_bytes.get(&arena).copied().unwrap_or(0);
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
        if self.lifecycle.draining.is_some() {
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
    pub(super) fn submit_target(&mut self, arena: u32, bytes: u64, reply: Option<Sender<u32>>) {
        self.pair
            .submit(runtime::Request::SetTarget { arena, bytes });
        self.arenas.resizing.push(PendingTarget {
            arena,
            asked: bytes,
            reply,
            lease_retried: false,
        });
        self.expand_take(ExpandInput::SetResizing {
            arena,
            resizing: true,
        });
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
            || self
                .lifecycle
                .draining
                .as_ref()
                .is_some_and(|drain| drain.shrink)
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
            self.expand_take(ExpandInput::SetResizing {
                arena,
                resizing: true,
            });
            return;
        }

        tracing::warn!(
            arena,
            bytes,
            ?cause,
            "the buffer pool refused a SetTarget request; settling waiter with current arena units"
        );
        let cur_bytes = self.allocator.bytes(arena);
        let part = self
            .arenas
            .part_bytes
            .get(&arena)
            .copied()
            .unwrap_or(0)
            .max(1);
        let cur_units = u32::try_from(cur_bytes / part).unwrap_or(u32::MAX);
        let still_resizing = self.resizing(arena);
        let was_expanding = self.arenas.is_expanding(arena);
        self.expand_take(ExpandInput::SetResizing {
            arena,
            resizing: still_resizing,
        });
        self.expand_take(ExpandInput::CancelInFlight { arena });
        if was_expanding && !self.arenas.is_expanding(arena) {
            self.wake_short_imports();
        }
        if let Some(reply) = pending.reply {
            let _ = reply.send(cur_units);
        }
        if let Some(drain) = self
            .lifecycle
            .draining
            .as_mut()
            .filter(|drain| drain.shrink)
        {
            let mut shrink_failed = false;
            if let Some(pos) = drain.giving.iter().position(|known| *known == arena) {
                drain.giving.remove(pos);
            } else if let Some(pending_shrink) = drain.shrinking.as_mut()
                && pending_shrink.contains(&arena)
            {
                shrink_failed = true;
                if !drain.retry_shrink.contains(&arena) {
                    drain.retry_shrink.push(arena);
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
        self.bound_resized(arena, cur_bytes);
    }

    /// The `Resized` of the first unanswered `SetTarget` of `arena`, which takes `bytes`.
    pub(super) fn resized(&mut self, arena: u32, bytes: u64, given: u64) {
        let part = self
            .arenas
            .part_bytes
            .get(&arena)
            .copied()
            .unwrap_or(0)
            .max(1);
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
        let pending = self
            .arenas
            .resizing
            .iter()
            .position(|entry| entry.arena == arena)
            .map(|position| self.arenas.resizing.remove(position));
        let still_resizing = self.resizing(arena);
        let was_expanding = self.arenas.is_expanding(arena);
        self.expand_take(ExpandInput::SetResizing {
            arena,
            resizing: still_resizing,
        });
        self.expand_take(ExpandInput::Resized {
            arena,
            units,
            given_units,
        });
        if bytes > given || (was_expanding && !self.arenas.is_expanding(arena)) {
            self.wake_short_imports();
        }

        let is_context = self.context_arenas().contains(&arena);
        let asked = pending.as_ref().map_or(bytes, |entry| entry.asked);
        let is_reply = pending.as_ref().is_some_and(|entry| entry.reply.is_some());
        if let Some(reply) = pending.and_then(|entry| entry.reply) {
            let _ = reply.send(units);
        }

        // Any shrinking `SetTarget` (`asked < given`) may have evicted unheld cached blocks past
        // `asked` server-side via `ConvergeTarget`; reconcile the scheduler's catalogue once
        // whenever cached keys may still exist or a final drain shrink stopped short of `asked`.
        let final_drain_short = bytes > asked
            && self.lifecycle.draining.as_ref().is_some_and(|drain| {
                drain.shrink
                    && drain
                        .shrinking
                        .as_ref()
                        .is_some_and(|pending| pending.contains(&arena))
            });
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

        if let Some(drain) = self
            .lifecycle
            .draining
            .as_mut()
            .filter(|drain| drain.shrink)
        {
            let mut drain_updated = false;
            if let Some(position) = drain.giving.iter().position(|known| *known == arena) {
                drain.giving.remove(position);
                drain_updated = true;
            } else if let Some(pending_shrink) = drain.shrinking.as_mut()
                && let Some(position) = pending_shrink.iter().position(|known| *known == arena)
            {
                if bytes == 0 {
                    pending_shrink.remove(position);
                    drain.retry_shrink.retain(|&known| known != arena);
                } else if !drain.retry_shrink.contains(&arena) {
                    drain.retry_shrink.push(arena);
                }
                drain_updated = true;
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

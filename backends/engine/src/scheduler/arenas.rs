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
use super::types::{Error, ExpandFlightId, Output};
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
    /// Writable dual-arena regions (`kv_rw`) currently executing an epoch-private quota-backed
    /// `ExpandArena` while sibling `kv_ro` is shared across coexisting sessions (`ro_sessions > 1`),
    /// keyed to the active `PrivateQuota` flight ID so stale cancellations cannot clear newer
    /// flights.
    pub(super) rw_quota_grow_in_flight: HashMap<u32, u64>,
    /// Monotonic counter issuing `ExpandFlightId::PrivateQuota` identifiers.
    pub(super) rw_quota_flight_seq: u64,
    /// Writable dual-arena regions (`kv_rw`) whose last epoch-private quota-backed `ExpandArena`
    /// hit quota exhaustion while `ro_sessions > 1`; cleared deterministically on any
    /// `SetSessions`, `SetPoolCapacity`, `Resized`, or `DonorFreed` event so no spin loop occurs.
    pub(super) rw_quota_grow_exhausted: HashSet<u32>,
    /// The rule the expansion policy last refused an expansion of each dual arena by, until an
    /// expansion of it is emitted: a refusal is recorded when its rule changes, so the record of a
    /// writable half short of pages names what keeps it from growing without one line per step.
    pub(super) expand_refused: HashMap<u32, ExpandRule>,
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
            rw_quota_grow_in_flight: HashMap::new(),
            rw_quota_flight_seq: 0,
            rw_quota_grow_exhausted: HashSet::new(),
            expand_refused: HashMap::new(),
            resizing: Vec::new(),
            bounds: Vec::new(),
        })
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

    /// Whether `arena` has any in-flight dual-arena expansion — either a verified
    /// [`DualExpandPolicy`] free-pool/frontier transition or an epoch-private `kv_rw` quota-backed
    /// growth while sibling `kv_ro` is shared.
    pub(super) fn is_expanding(&self, arena: u32) -> bool {
        self.expand.is_expanding(arena) || self.rw_quota_grow_in_flight.contains_key(&arena)
    }

    /// Feeds one control input into the verified [`DualExpandPolicy`] and checks its outcome:
    /// - returns `Ok(false)` without mutating quota-grow tracking when [`ExpandRule::StaleVersion`]
    ///   rejects an out-of-order receipt or unmatched `flight_id`;
    /// - returns `Err(Error::Storage)` when [`ExpandRule::UnknownPair`] or
    ///   [`ExpandRule::InvalidPair`] indicates a missing/misaddressed dual-arena entry;
    /// - otherwise returns `Ok(true)` and updates epoch-private shared-`kv_ro` quota-grow tracking
    ///   in lockstep.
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
        match input {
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
            ExpandInput::SetSessions {
                arena, sessions, ..
            } if sessions <= 1 => {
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

    /// Handles `Message::CancelExpand`: validates the active `flight_id` (`Policy` or
    /// `PrivateQuota`), optionally refreshes free-pool units if the operations thread observed a
    /// real versioned snapshot, and then settles only that matching flight (leaving any newer
    /// flight untouched and preserving `rw_quota_grow_exhausted` across the attached free-pool
    /// sync).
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
        match flight_id {
            ExpandFlightId::Policy(id) => {
                if self.arenas.expand.active_flight_id(arena) != Some(id) {
                    tracing::debug!(
                        arena,
                        flight_id = id,
                        "ignored stale Policy CancelExpand for superseded flight"
                    );
                    return Ok(());
                }
                if let Some((free, version)) = free_units {
                    self.sync_free_pool(target, free, version)?;
                }
                if donor_pinned {
                    self.record_pinned_donor(arena);
                }
                let _ = self.arenas.expand_take_dual(ExpandInput::CancelInFlight {
                    arena,
                    flight_id: id,
                    donor_pinned,
                })?;
            }
            ExpandFlightId::PrivateQuota(id) => {
                if self.arenas.rw_quota_grow_in_flight.get(&arena) != Some(&id) {
                    tracing::debug!(
                        arena,
                        flight_id = id,
                        "ignored stale PrivateQuota CancelExpand for superseded flight"
                    );
                    return Ok(());
                }
                if let Some((free, version)) = free_units {
                    self.sync_free_pool(target, free, version)?;
                }
                self.arenas.rw_quota_grow_in_flight.remove(&arena);
                self.arenas.rw_quota_grow_exhausted.insert(arena);
            }
        }
        if was_expanding && !self.arenas.is_expanding(arena) {
            self.wake_short_imports();
            self.submit_roomed_imports();
            self.load_room();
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
        }
        Ok(())
    }

    /// Whether the read-only half `ro` takes the segments it lacks from its pair's free pool or
    /// from the writable half's surplus instead of evicting cached blocks: an expansion of `ro`
    /// was emitted for `lack_bytes` now, or one is already in flight. `rw_reserve_bytes` is the
    /// writable half's step reserve, which the policy keeps mapped with its held units and a
    /// one-quantum hysteresis band. `false` when the writable half has demand the segments may be
    /// needed for ([`Scheduler::writable_unmet`]: a request waiting for its room or to be
    /// readmitted, or running requests' next blocks it would no longer place) or the policy
    /// refuses (the writable half has no surplus, its tail is pinned, a session shares the pair,
    /// a bound or a drain is active), and the caller evicts. The shift itself runs on the update
    /// thread, never on a step.
    pub(in crate::scheduler) fn grow_immutable(
        &mut self,
        ro: u32,
        lack_bytes: u64,
        rw_reserve_bytes: u64,
    ) -> bool {
        let growing = |this: &Self| {
            this.arenas
                .expand
                .active_flight(ro)
                .is_some_and(|flight| flight.target == hlse_core::dual_pool::Subregion::Immutable)
        };
        if growing(self) {
            return true;
        }
        // The writable half gives a segment only when it has no demand the segment may be
        // needed for: a segment shifted back to it for requests that fell short or were
        // preempted stays there until they placed their pages, so the two shifts never chase
        // each other.
        let Some((rw, _)) = self.dual_pair(ro) else {
            return false;
        };
        let segment_bytes = match self.arenas.part_bytes_of(rw) {
            Ok(bytes) => bytes.max(1),
            Err(error) => {
                self.fail(error);
                return false;
            }
        };
        if self.writable_unmet(rw, segment_bytes, lack_bytes.div_ceil(segment_bytes).max(1)) {
            return false;
        }
        self.expand_ro_with_rw_reserve(ro, lack_bytes, rw_reserve_bytes) || growing(self)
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

    /// Deterministic wake event: pages or cached blocks were freed/unheld in `arena`, clearing
    /// its pinned-donor bit inside [`DualExpandPolicy`] without wall-clock timers.
    pub(in crate::scheduler) fn expand_donor_freed(&mut self, arena: u32) {
        if let Err(error) = self
            .arenas
            .expand_take_if_dual(arena, ExpandInput::DonorFreed { arena })
        {
            self.fail(error);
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
    /// while its paired `ro` is shared across coexisting sessions (`ro_sessions > 1`): true iff
    /// `rw` is unshared (`rw_sessions <= 1`), `ro` is shared (`ro_sessions > 1`), no resize or
    /// quota-grow is already in flight or exhausted, and the dual pair still has unallocated
    /// numbering below its session ceiling.
    pub(in crate::scheduler) fn can_grow_mutable_under_shared_ro(
        &self,
        rw: u32,
    ) -> Result<bool, Error> {
        let Some((pair_rw, ro)) = self.dual_pair(rw) else {
            return Ok(false);
        };
        if rw != pair_rw || !self.serving.allows_arena_expansion() {
            return Ok(false);
        }
        if self.region_sessions(rw) > 1 || self.region_sessions(ro) <= 1 {
            return Ok(false);
        }
        if self.resizing(rw)
            || self.arenas.rw_quota_grow_in_flight.contains_key(&rw)
            || self.arenas.rw_quota_grow_exhausted.contains(&rw)
        {
            return Ok(false);
        }
        let numbered = self
            .arenas
            .numbered_bytes
            .get(&rw)
            .copied()
            .ok_or_else(|| {
                Error::Storage(format!(
                    "dual-arena mutable region {rw} missing from numbered_bytes"
                ))
            })?;
        let (_, total_pool_bytes) = self.joint_usage(rw)?;
        Ok(total_pool_bytes < numbered)
    }

    /// Delegates dual-arena expansion admission and coarse batch sizing to the verified
    /// [`DualExpandPolicy`] with zero extra writable-half reserve (`rw_reserve_bytes == 0`),
    /// emitting `Output::ExpandArena` iff it outputs `ExpandOutput::Expand` or epoch-private
    /// `kv_rw` quota growth applies under a shared `kv_ro`.
    pub(in crate::scheduler) fn expand_arena(&mut self, target: u32, missing_bytes: u64) -> bool {
        self.expand_ro_with_rw_reserve(target, missing_bytes, 0)
    }

    /// Delegates immutable-arena (`kv_ro`) expansion to [`DualExpandPolicy`] while reserving
    /// `rw_reserve_bytes` on the paired writable half (`kv_rw`).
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
        let target_part = self.arenas.part_bytes_of(target)?;
        let missing_units =
            u32::try_from(missing_bytes.div_ceil(target_part).max(1)).unwrap_or(u32::MAX);
        let rw_part = self.arenas.part_bytes_of(rw)?;
        let (rw_held, _) = self.allocator.usage(rw);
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
        let mut refused_shared_session = false;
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
                    rule: ExpandRule::SharedSession,
                } => {
                    refused_shared_session = true;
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
        if !emitted
            && refused_shared_session
            && target == rw
            && self.can_grow_mutable_under_shared_ro(rw)?
            && let (Ok(target_u8), Ok(donor_u8)) = (u8::try_from(rw), u8::try_from(ro))
        {
            let numbered = self
                .arenas
                .numbered_bytes
                .get(&rw)
                .copied()
                .ok_or_else(|| {
                    Error::Storage(format!(
                        "dual-arena mutable region {rw} missing from numbered_bytes"
                    ))
                })?;
            let (_, total_pool_bytes) = self.joint_usage(rw)?;
            let spare_units =
                u32::try_from(numbered.saturating_sub(total_pool_bytes) / rw_part).unwrap_or(0);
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
            let aligned = missing_units
                .div_ceil(quantum)
                .saturating_mul(quantum)
                .max(quantum)
                .min(spare_units);
            if aligned > 0 {
                self.arenas.rw_quota_flight_seq = self.arenas.rw_quota_flight_seq.saturating_add(1);
                let flight_id = self.arenas.rw_quota_flight_seq;
                self.arenas.rw_quota_grow_in_flight.insert(rw, flight_id);
                self.emit(Output::ExpandArena {
                    target: target_u8,
                    donor: donor_u8,
                    units: aligned,
                    flight_id: ExpandFlightId::PrivateQuota(flight_id),
                });
                emitted = true;
            }
        }
        Ok(emitted)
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
        if self.arenas.rw_quota_grow_in_flight.remove(&arena).is_some() {
            self.arenas.rw_quota_grow_exhausted.insert(arena);
        }
        if was_expanding && !self.arenas.is_expanding(arena) {
            self.wake_short_imports();
            self.submit_roomed_imports();
            self.load_room();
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
        let pending = self
            .arenas
            .resizing
            .iter()
            .position(|entry| entry.arena == arena)
            .map(|position| self.arenas.resizing.remove(position));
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

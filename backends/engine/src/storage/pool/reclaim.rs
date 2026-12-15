//! Dual-arena pool control, region/placement bookkeeping, and segment wake/reclaim.

use std::sync::Arc;

use hlse_core::dual_pool::{DualPoolOutput, MigrateDir, Subregion};
use platform::{Event, Recording};

use super::arena::{Extent, InFlightWork, RestoreKind, SplitRelease, SplitRestore};
use super::info;
use super::{CacheRegions, KvStorage, Placement};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;

/// Planned out-of-lock dual-arena `MapFree` transition: `(storage, target, requested, output)`.
pub(crate) type DualRetirePlan = (Arc<Storage>, Subregion, usize, DualPoolOutput);

/// Planned out-of-lock dual-arena exact-handle unpark transition:
/// `(storage, target, parked_indices, output)`.
pub(crate) type DualUnparkPlan = (Arc<Storage>, Subregion, Vec<usize>, DualPoolOutput);

/// Event-driven drain snapshot for an active dual-arena retire:
/// `(in_flight_work, extent, target_bytes, wait_ro, needs_publish)`.
pub(crate) type DualRetireDrain = (InFlightWork, Extent, u64, bool, bool);

impl KvStorage {
    /// Held segment counts `(ro_held, rw_held)` in `"always"` mode, or `None` in single-arena mode.
    pub fn dual_held_segments(&self) -> Option<(u32, u32)> {
        self.arena.dual_held_segments()
    }

    /// Dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)` in `"always"`
    /// mode, or `None` in single-arena mode.
    pub(crate) fn dual_pool_units(&self) -> Option<(u32, u32, u32, u32)> {
        self.arena.dual_pool_units()
    }

    /// Authoritative [`hlse_core::dual_pool::DualPool`] layout snapshot for `region`, or `None`
    /// outside `"always"` dual-arena mode.
    pub(crate) fn dual_layout(&self, region: u8) -> Option<info::DualLayout> {
        let regions = self.regions.as_ref()?;
        let arena_ro = regions.arena_ro?;
        let (subregion, peer_region) = if region == regions.arena {
            (Subregion::Mutable, arena_ro)
        } else if region == arena_ro {
            (Subregion::Immutable, regions.arena)
        } else {
            return None;
        };
        self.arena.dual_layout(subregion, peer_region)
    }

    /// Phase 1 (non-blocking) of a two-phase dual-arena park driven by [`hlse_core::DualPool`].
    pub(crate) fn begin_park_segments(&mut self, region: u8, count: u32) -> Result<()> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?
            .ok_or(Error::State(
                "parking dual segments requires write_protection = \"always\" mode",
            ))?;
        self.arena.begin_park_segments(subregion, count)
    }

    /// Phase 1a of page relocation: prepares `(storage, subregion, DualPoolOutput::Relocated)`
    /// for out-of-lock `Storage::apply_dual_pool_output`.
    pub(crate) fn prepare_relocate(
        &mut self,
        region: u8,
    ) -> Result<(Arc<Storage>, Subregion, DualPoolOutput)> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?
            .ok_or(Error::State(
                "relocating dual segments requires write_protection = \"always\" mode",
            ))?;
        let (storage, op) = self.arena.prepare_relocate(subregion)?;
        Ok((storage, subregion, op))
    }

    /// Phase 1b of page relocation: commits a completed `Relocated` VMM operation into `DualPool`.
    /// Returns `true` when aliases remain mapped (phase 2 + phase 3 required).
    pub(crate) fn commit_relocate(
        &mut self,
        subregion: Subregion,
        planned: &DualPoolOutput,
    ) -> Result<bool> {
        self.arena.commit_relocate(subregion, planned)
    }

    /// Phase 3a of page relocation: shrinks `Extent` to `new_extent_units` after phase 2 drained
    /// all pages above `L'`, so `Extent::is_returned` observes the final lease drain.
    pub(crate) fn shrink_relocate_extent(&mut self) -> Result<()> {
        self.arena.shrink_relocate_extent()
    }

    /// Whether a page move `(from, to)` moves between two active VMM aliases of the same physical
    /// segment handle at the identical intra-segment offset.
    pub(crate) fn is_alias_move(
        &self,
        from: &storage::runtime::Page,
        to: &storage::runtime::Page,
    ) -> bool {
        let (arena_rw, arena_ro) = self.region_ids();
        self.arena.is_alias_move(from, to, arena_rw, arena_ro)
    }

    /// Whether a page move `(from, to)` is an alias move that needs zero device copy (same
    /// physical bytes and no per-page metadata to copy).
    pub(crate) fn is_zero_copy_alias_move(
        &self,
        from: &storage::runtime::Page,
        to: &storage::runtime::Page,
    ) -> bool {
        self.is_alias_move(from, to) && self.per_page.is_empty()
    }

    /// Plans cold-start / post-grow working-buffer pre-mapping counts `(want_rw, want_ro)` from
    /// the dual-arena free pool without running any CUDA VMM call.
    pub(crate) fn plan_premap_initial_buffers(&self) -> (u32, u32) {
        self.arena.plan_premap_initial_buffers()
    }

    /// Phase 1 (under brief lock): prepares `(storage, target, requested, DualPoolOutput::MapFree)`
    /// for out-of-lock `Storage::apply_dual_pool_output`.
    pub(crate) fn prepare_map_free(
        &mut self,
        subregion: Subregion,
        count: u32,
    ) -> Result<Option<DualRetirePlan>> {
        self.arena.prepare_map_free(subregion, count)
    }

    /// Phase 2 (under brief lock): commits a completed `MapFree` transition into `DualPool`.
    pub(crate) fn commit_map_free(
        &mut self,
        target: Subregion,
        requested: usize,
        planned: &DualPoolOutput,
    ) -> Result<u32> {
        self.arena.commit_map_free(target, requested, planned)
    }

    /// Per-rank VMM serialization gate acquired outside `Mutex<KvStorage>` around every
    /// multi-phase VMM transition so concurrent growth, reclaim, and switches serialize cleanly.
    pub(crate) fn vmm_gate(&self) -> Arc<std::sync::Mutex<()>> {
        self.arena.vmm_gate()
    }

    /// Phase 1 (under brief lock): prepares exact-handle unpark rollback of `count` just-parked
    /// tail segments back into `subregion` for out-of-lock `Storage::apply_dual_pool_output`.
    pub(crate) fn prepare_unpark(
        &mut self,
        subregion: Subregion,
        count: u32,
    ) -> Result<Option<DualUnparkPlan>> {
        self.arena.prepare_unpark(subregion, count)
    }

    /// Phase 2 (under brief lock): commits a completed exact-handle unpark into `DualPool`.
    pub(crate) fn commit_unpark(
        &mut self,
        target: Subregion,
        parked_indices: &[usize],
    ) -> Result<u32> {
        self.arena.commit_unpark(target, parked_indices)
    }

    /// Atomically transfers ownership of all peer-owned handles mapped inside `region`'s
    /// dual-arena subregion to `region`'s subregion via [`hlse_core::DualPool`].
    pub(crate) fn rehome_dual(&mut self, region: u8) -> Result<u32> {
        let Some(subregion) = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?
        else {
            return Ok(0);
        };
        self.arena.rehome_dual(subregion)
    }

    /// The live `MutableArena` (`kv_rw`) segment demand floor, or `None` outside dual-arena mode.
    pub(crate) fn dual_rw_demand(&self) -> Option<u32> {
        self.arena.dual_rw_demand()
    }

    /// Updates the scheduler-observed live `MutableArena` (`kv_rw`) segment demand floor so
    /// demand-driven `epoch::grow` allocates directly into `kv_rw` before filling `kv_ro`.
    pub(crate) fn set_dual_rw_demand(&mut self, demand_segments: u32) {
        self.arena.set_dual_rw_demand(demand_segments);
    }

    /// Phase 1 (non-blocking) of a dual-arena frontier migration driven by [`hlse_core::DualPool`].
    pub(crate) fn begin_migrate_segments(
        &mut self,
        direction: MigrateDir,
        count: u32,
    ) -> Result<()> {
        self.arena.begin_migrate_segments(direction, count)
    }

    /// Non-blocking reclamation of completed [`SmCopier`] descriptor slices.
    pub(super) fn reclaim_work(&mut self) -> Result<()> {
        self.publisher.reclaim_completed()?;
        Ok(())
    }

    /// Records `event` as a blocking [`Event<Pending>`] and hands it immediately to the per-device
    /// `cuda-reclaim-pa` waiter thread (`platform::reclaim::park` on drop), binding an
    /// [`InFlightWorkGuard`] alongside its `Extent` / `DualMapping` leases.
    ///
    /// Because hardware completion is actively awaited on `cuda-reclaim-pa` rather than parked in
    /// a passive `VecDeque` that only worker steps poll, all `Extent` launch leases and
    /// `InFlightWork` counts drop as soon as the GPU finishes—even when all worker threads are
    /// idle after `Drain`—eliminating deadlocks in `StepGrowHandle::release`
    /// (`Extent::wait_launched_before`) and `SplitRelease` / `DualPool` retire.
    pub(super) fn retain_work(&mut self, mut event: Event<Recording>) -> Result<()> {
        self.reclaim_work()?;
        event.hold_guard(self.in_flight_work.enter());
        drop(event.record()?);
        Ok(())
    }

    /// Returns the active async-work tracker and [`Extent`] drain target for an active dual-arena
    /// retire so the caller can await GPU work completion and [`Extent`] lease return outside
    /// `Mutex<KvStorage>` without polling or `thread::sleep`.
    pub(crate) fn take_dual_retire_drain(&mut self) -> Result<DualRetireDrain> {
        self.reclaim_work()?;
        let (extent, target_bytes, wait_ro, needs_publish) = self.arena.retire_drain_target()?;
        Ok((
            self.in_flight_work.clone(),
            extent,
            target_bytes,
            wait_ro,
            needs_publish,
        ))
    }

    /// Observes drained launch leases and publish work on an active dual-arena retire, advancing
    /// [`hlse_core::DualPool`] to ready-for-remap once both gates have drained.
    pub(crate) fn observe_dual_retire_drained(&mut self) -> Result<bool> {
        self.reclaim_work()?;
        self.arena
            .poll_retire_drained(self.in_flight_work.is_empty())
    }

    /// Blocking event-driven drain helper for direct single-threaded GPU unit tests.
    #[cfg(test)]
    pub(crate) fn wait_dual_retire_drained(&mut self) -> Result<()> {
        loop {
            let (in_flight_work, extent, target_bytes, wait_ro, _needs_publish) =
                self.take_dual_retire_drain()?;
            in_flight_work.wait_empty(extent.cancel())?;
            if wait_ro {
                extent.wait_ro_returned(target_bytes)?;
            } else {
                extent.wait_returned(target_bytes)?;
            }
            if self.observe_dual_retire_drained()? {
                return Ok(());
            }
        }
    }

    /// Phase 2a (under brief lock): prepares `(storage, DualPoolOutput)` for out-of-lock batched
    /// `move_segments_range` / `park_range`.
    pub(crate) fn prepare_complete_dual_retire(
        &mut self,
    ) -> Result<(Arc<Storage>, DualPoolOutput)> {
        self.arena.prepare_complete_dual_retire()
    }

    /// Phase 2b (under brief lock): commits a completed dual retire remap into `DualPool`.
    pub(crate) fn commit_dual_retire(&mut self) -> Result<(u32, u32)> {
        self.arena.commit_dual_retire()
    }

    /// Convenience single-threaded retire completion for direct GPU unit tests.
    #[cfg(test)]
    pub(crate) fn complete_dual_retire(
        &mut self,
        background: &platform::Background,
        stream: &platform::Stream,
    ) -> Result<(u32, u32)> {
        self.arena.complete_dual_retire(background, stream)
    }

    /// Cancels an active two-phase dual-arena retire before VMM remapping and restores extents.
    pub(crate) fn cancel_dual_retire(&mut self) {
        self.arena.cancel_dual_retire();
    }

    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes` in
    /// `"always"` mode, `0` otherwise).
    pub fn mutable_base_offset(&self) -> u64 {
        self.arena.mut_va_start()
    }

    /// GuardPage length in bytes (one device VMM granularity in `"always"` mode, `0` otherwise).
    pub fn guard_bytes(&self) -> u64 {
        self.arena.guard_bytes()
    }

    /// Resolves `region` to this arena's subregion: `Some(Some(Subregion))` in dual-arena mode,
    /// `Some(None)` for the single-arena main region, or `None` if `region` is not a device region
    /// of this arena.
    pub(crate) fn arena_subregion(&self, region: u8) -> Option<Option<Subregion>> {
        let regions = self.regions.as_ref()?;
        if self.arena.is_dual() {
            if regions.arena_ro == Some(region) {
                Some(Some(Subregion::Immutable))
            } else if regions.arena == region {
                Some(Some(Subregion::Mutable))
            } else {
                None
            }
        } else if regions.arena == region {
            Some(None)
        } else {
            None
        }
    }

    /// Returns `(ro_region, rw_region)` when this storage operates in `"always"` dual-arena mode,
    /// or `None` for single-arena / unconfigured storages. Immutable for the lifetime of the arena.
    pub(crate) fn dual_region_pair(&self) -> Option<(u8, u8)> {
        if !self.arena.is_dual() {
            return None;
        }
        let regions = self.regions.as_ref()?;
        Some((regions.arena_ro?, regions.arena))
    }

    /// Configured `(arena_rw, arena_ro)` region IDs for page-offset translation.
    pub(super) fn region_ids(&self) -> (Option<u32>, Option<u32>) {
        match &self.regions {
            Some(regions) => (
                Some(u32::from(regions.arena)),
                regions.arena_ro.map(u32::from),
            ),
            None => (None, None),
        }
    }

    /// The segment table of the device region `region` as this rank holds it, with the bytes one
    /// unit takes, which a segment gives back per unit. `None` for a region that is not the
    /// arena's or whose memory is not split.
    pub(crate) fn segment_table(
        &self,
        region: u8,
    ) -> Option<(crate::storage::pool::info::CacheTable, u64)> {
        let subregion = self.arena_subregion(region)?;
        let (segments, held, mapped) = self.arena.subregion_segments(subregion)?;
        let table = crate::storage::pool::info::CacheTable {
            segments: segments.into_owned(),
            held,
            mapped,
        };
        Some((table, self.arena.unit_bytes()))
    }

    /// The device regions of the arena whose memory is split into segments, by number. Empty
    /// before [`Self::set_regions`].
    pub(crate) fn split_regions(&self) -> Vec<u8> {
        match &self.regions {
            Some(regions) if self.arena.segments().is_some() => {
                let mut out = vec![regions.arena];
                if let Some(ro) = regions.arena_ro {
                    out.push(ro);
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// States the regions of the arena's memory, as the buffer pool numbered them in its
    /// response to `Open`: what [`Self::copy`] and [`Self::move_pages`] tell a page by.
    ///
    /// # Errors
    ///
    /// Host regions stated for another number of classes than the layout's.
    pub fn set_regions(&mut self, regions: CacheRegions) -> Result<()> {
        let classes = self.config.layout.classes.len();
        if regions.host.len() != classes {
            return Err(Error::Invalid(format!(
                "host regions stated for {} classes of an arena of {classes}",
                regions.host.len()
            )));
        }
        if let Some(host) = &mut self.host {
            host.numbered(&regions.host);
        }
        self.regions = Some(regions);
        Ok(())
    }

    /// Records where the rank's part of `subregion`'s units is stated, replacing any previous
    /// placement of the same `subregion`.
    pub(crate) fn add_placement(&mut self, subregion: Option<Subregion>, placement: Placement) {
        if let Some(existing) = self
            .placements
            .iter_mut()
            .find(|(held, _)| *held == subregion)
        {
            existing.1 = placement;
        } else {
            self.placements.push((subregion, placement));
        }
    }

    /// Every recorded `(subregion, Placement)` pair for this arena (`[None]` in single-arena mode;
    /// `[Some(Immutable), Some(Mutable)]` in dual-arena `"always"` mode).
    pub(crate) fn placements(&self) -> &[(Option<Subregion>, Placement)] {
        &self.placements
    }

    /// How the rank's part of `subregion` lays out the blocks of its classes, as every place of it
    /// states it (`storage::protocol::Request::Place`): each class's block in the copy manifest's
    /// vocabulary ([`CacheLayout::paged`]), with where each E4M3 part's scales lie (offset by
    /// `mut_va_start` for `Some(Subregion::Mutable)` so scales align with unified per-page
    /// indices), by which a handoff copies a request's blocks between replicas of any two layouts.
    /// `None` for an arena of no class it describes, whose blocks no handoff moves.
    pub(crate) fn unit_layout_of(
        &self,
        subregion: Option<Subregion>,
    ) -> Option<::storage::protocol::UnitLayout> {
        let base_offset = match subregion {
            Some(Subregion::Mutable) if self.arena.is_dual() => self.arena.mut_va_start(),
            _ => 0,
        };
        let mut paged = self.config.layout.paged();
        for class in &mut paged {
            let Some((_, appended)) = self
                .config
                .layout
                .appended()
                .find(|(held, _)| *held == class.class)
            else {
                continue;
            };
            let Some(per_page) = self.per_page.iter().find(|held| held.class == class.class) else {
                continue;
            };
            // A block's parts are each layer's fields in order (`CacheLayout::paged`): part
            // `layer · fields + field` has field `field`'s scale of the layer's page, at the page's
            // own index of the class's alignment.
            let fields = appended.parts.len();
            let mut scales = Vec::new();
            for layer in 0..appended.layers as usize {
                for (field, key) in per_page.scale_keys.iter().enumerate() {
                    let Some((key, gpu)) = *key else {
                        continue;
                    };
                    scales.push(::storage::protocol::ScalePlane {
                        part: (layer * fields + field) as u32,
                        key,
                        location: ::storage::Location::Device { gpu },
                        offset: base_offset + appended.layer_offset(layer as u32),
                        align: per_page.align,
                    });
                }
            }
            class.scales = scales;
        }
        (!paged.is_empty()).then_some(::storage::protocol::UnitLayout { paged })
    }

    /// Whether `region` is memory of the arena, as [`Self::set_regions`] stated it: the arena
    /// (`arena_rw` / `arena_ro`) or a class's host region.
    pub(crate) fn holds(&self, region: u8) -> bool {
        self.regions.as_ref().is_some_and(|regions| {
            regions.arena == region
                || regions.arena_ro == Some(region)
                || regions.host.contains(&Some(region))
        })
    }

    /// Snapshots the given-back segments of `region` to create again, those before segment `to`
    /// (every one up to its physical budget for `None`). Newly created segments are always tagged
    /// with this epoch's `own_epoch` ([`RestoreKind::Create`]).
    pub(crate) fn prepare_wake(&self, region: u8, to: Option<u32>) -> Result<Option<SplitRestore>> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena
            .prepare_restore_subregion(subregion, to, RestoreKind::Create)
    }

    /// Snapshots predecessor-owned segments of `region` up to `to` for zero-copy import
    /// ([`RestoreKind::Import`]), preserving each part's original predecessor `epoch`.
    pub(crate) fn prepare_import(&self, region: u8, to: u32) -> Result<Option<SplitRestore>> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena
            .prepare_restore_subregion(subregion, Some(to), RestoreKind::Import)
    }

    /// Records the segments freshly created by [`SplitRestore::run`] into [`DualPool`] (or
    /// single-arena `released_from`), re-tagging committed parts to this epoch's collision-free
    /// `(own_epoch, ordinal)` and refreshing `device.runs` keys when `segment_keys` are supplied.
    pub(crate) fn commit_wake(
        &mut self,
        region: u8,
        held: u32,
        parked: Option<bool>,
        part_indices: Option<&[usize]>,
        segment_keys: Option<&[Option<super::arena::SegmentKey>]>,
    ) -> Result<()> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena.commit_restore_subregion(
            subregion,
            held,
            parked,
            part_indices,
            segment_keys,
            RestoreKind::Create,
        )
    }

    /// Records predecessor segments zero-copy imported by [`SplitRestore::run_import`] into
    /// [`DualPool`] (or single-arena `released_from`), preserving their predecessor epochs.
    pub(crate) fn commit_import(
        &mut self,
        region: u8,
        held: u32,
        part_indices: &[usize],
    ) -> Result<()> {
        let subregion = self
            .arena_subregion(region)
            .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
        self.arena.commit_restore_subregion(
            subregion,
            held,
            None,
            Some(part_indices),
            None,
            RestoreKind::Import,
        )
    }

    /// Atomically pre-checks all `regions` read-only and prepares one RAII-guarded
    /// [`SplitRelease`] (shrinking live extents and detaching in-flight GPU work without yet
    /// committing `DualPoolInput::Detach`).
    ///
    /// Dropping the returned [`SplitRelease`] before [`SplitRelease::run`] commits automatically
    /// rolls back the shrunk extents cleanly.
    pub(crate) fn prepare_releases(
        cache: &Arc<std::sync::Mutex<Self>>,
        regions: &[u8],
        first: u32,
        bounded_mapped: u32,
    ) -> Result<Option<SplitRelease>> {
        let mut release = {
            let mut guard = service::lock(cache);
            let mut subregions = Vec::with_capacity(regions.len());
            for &region in regions {
                let subregion = guard
                    .arena_subregion(region)
                    .ok_or_else(|| Error::Invalid(format!("region {region} is not the arena's")))?;
                subregions.push(subregion);
            }
            let Some(mut release) =
                guard
                    .arena
                    .prepare_release_subregions(&subregions, first, bounded_mapped)?
            else {
                return Ok(None);
            };
            release.with_in_flight_work(
                guard.in_flight_work.clone(),
                guard.arena.extent().cancel_arc(),
            );
            release
        };
        // Attach rollback AFTER dropping the `Mutex<KvStorage>` guard so dropping `SplitRelease`
        // can never re-enter the same mutex.
        release.attach_rollback(cache);
        Ok(Some(release))
    }

    pub(super) fn in_flight_work_empty(&self) -> bool {
        self.in_flight_work.is_empty()
    }

    pub(super) fn preview_prepared_release(
        &self,
        planned: &[super::arena::PlannedSubregionRelease],
    ) -> Result<Vec<super::arena::CommittedSubregionRelease>> {
        let publish_drained = self.in_flight_work.is_empty();
        self.arena
            .preview_prepared_release_subregions(planned, publish_drained)
    }

    pub(super) fn begin_subregion_release_commit(
        &mut self,
        entry: &super::arena::PlannedSubregionRelease,
        publish_drained: bool,
    ) -> Result<()> {
        self.arena
            .begin_subregion_release_commit(entry, publish_drained)
    }

    pub(super) fn commit_single_prepared_release(
        &mut self,
        entry: &super::arena::PlannedSubregionRelease,
        publish_drained: bool,
    ) -> Result<()> {
        self.arena
            .commit_single_prepared_release(entry, publish_drained)
    }

    pub(crate) fn reconcile_released(&mut self) -> Result<()> {
        self.arena.reconcile_released()
    }

    pub(super) fn cancel_prepared_release(&mut self) {
        self.arena.cancel_prepared_release();
    }

    pub(super) fn finish_release_vmm(&mut self) {
        self.arena.finish_release_vmm();
    }
}

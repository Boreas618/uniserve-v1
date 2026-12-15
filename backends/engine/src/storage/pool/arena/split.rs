//! Detached out-of-lock VMM segment release, restore, import, and initial split setup.
//!
//! Work packets (`SplitRelease`, `SplitRestore`) are prepared under `KvStorage`'s lock and executed
//! outside it so in-flight GPU work drains and VMM unmap/remap chunks interleave cleanly with live
//! serving steps.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use hlse_core::dual_pool::{
    DualPool, DualPoolInput, SegmentRange, StepChunks, StepChunksInput, StepChunksOutput, Subregion,
};
use hlse_core::machine::Machine;
use platform::{
    Background, Completed, DeviceId, Event, PendingRelease, SegmentKind, Stream, StreamFence,
};
use proto::config::WriteProtection;
use service::lock;

use super::dual::DualShell;
use super::extent::Extent;
use super::{ARENA, ArenaProtection, SPARES, Segments};
use crate::error::{Error, Result};
use crate::storage::allocation::{PreparedUnmap, Storage, await_returned};
use crate::storage::exclusive::{
    CachePlaneRun, CacheSegment, ExclusiveStorage, PendingKeyRelease, SegmentPart, SegmentedConfig,
};
use crate::storage::pool::segments::PlaneSegment;

/// Target segmented storage shared by [`SplitRelease`] and [`SplitRestore`].
pub(super) struct SegmentTarget {
    pub(super) device: DeviceId,
    pub(super) peers: Vec<DeviceId>,
    pub(super) parts: Vec<SegmentPart>,
    pub(super) storage: Arc<Storage>,
}

impl SegmentTarget {
    /// Builds a [`SegmentedConfig`] for releasing, restoring, or importing parts without reserving
    /// new address space.
    pub(super) fn segmented_config(&self) -> SegmentedConfig<'_> {
        SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            spares: &[],
        }
    }
}

/// Mode-specific segment teardown actions for [`SplitRelease`].
pub(super) enum ReleaseMode {
    /// Single-arena mode (`"off"`): unmap tail segments directly.
    Single,
    /// Dual-arena mode (`"always"`): optionally release parked free handles and park borrowed peer
    /// tail handles before unmapping owned segments.
    Dual {
        /// Borrowed peer tail `(start, count, park_front)` to park back into `DualMapping::parked`.
        park_tail: Option<(usize, usize, bool)>,
        /// Parked free-pool indices to release (matches `DualPool::detach` Step 1).
        release_parked_indices: Vec<usize>,
    },
}

/// Extent-drain target awaited by [`SplitRelease::run`] before unmapping physical segments.
#[derive(Clone)]
pub(super) struct ExtentWait {
    pub(super) extent: Extent,
    pub(super) held: u64,
    pub(super) wait_ro: bool,
}

/// One subregion's prepared release plan (extent already shrunk; `DualPoolInput::Detach` NOT yet
/// committed until real stream/lease drains and physical VMM teardown succeed).
#[derive(Clone)]
pub(in crate::storage::pool) struct PlannedSubregionRelease {
    pub(super) subregion: Option<Subregion>,
    pub(super) first: u32,
    pub(super) bounded_mapped: u32,
    /// The arena's extent, already shrunk to `held` bytes: launches issued before it shrank may
    /// still lease the units given back.
    pub(super) wait: ExtentWait,
}

/// Physical VMM teardown and Storage Server key-release payload previewed AFTER real launch
/// leases and publish events have drained, executed outside `Mutex<KvStorage>`, and committed
/// into [`hlse_core::DualPool`] / `released_from` ONLY AFTER physical VMM + Storage Server
/// teardown succeeds (or reconciled from actual observed `DualMapping` state on mid-VMM error).
pub(in crate::storage::pool) struct CommittedSubregionRelease {
    pub(super) plan: PlannedSubregionRelease,
    pub(super) publish_drained: bool,
    pub(super) target: SegmentTarget,
    pub(super) mode: ReleaseMode,
    /// Mapped VA segment indices to unmap paired 1-to-1 with each slot's retained Storage Server
    /// `parts` index (`Some(part_index)` when retained, `None` when unretained).
    pub(super) mapped_segments: Vec<(usize, Option<usize>)>,
    /// Retained Storage Server `parts` indices for already-parked free-pool handles released in
    /// Step 1 (`ReleaseMode::Dual::release_parked_indices`).
    pub(super) parked_key_parts: Vec<usize>,
    pub(super) first: u32,
    pub(super) units: u32,
}

/// Detached, RAII-guarded segment-release work returned by
/// [`super::Arena::prepare_release_subregions`] / [`super::super::KvStorage::prepare_releases`].
///
/// Phase 1 shrinks live [`Extent`] bounds and detaches in-flight GPU work without mutating
/// [`DualPool`] or `released_from`. Phase 2 ([`Self::run`]) observes real GPU event and launch
/// lease drainage outside `Mutex<KvStorage>`, then commits `DualPoolInput::Detach` with the actual
/// observed `(lease_drained, publish_drained)` flags before unmapping physical segments.
///
/// If dropped before `DualPoolInput::Detach` commits (e.g. a sibling rank failed Phase 1, an event
/// failed, or the epoch cancelled during drain), [`Drop`] automatically rolls back the shrunk
/// extents cleanly so zero segments leak and `DualPool` stays untouched.
pub(crate) struct SplitRelease {
    pub(super) planned: Vec<PlannedSubregionRelease>,
    pub(super) pending_work: Mutex<Vec<platform::Event<platform::Pending>>>,
    pub(super) in_flight_work: super::InFlightWork,
    pub(super) cancel: Option<Arc<crate::process::control::host::CancelSignal>>,
    pub(super) rollback_cache: Option<Weak<Mutex<super::super::KvStorage>>>,
    pub(super) settled: AtomicBool,
}

impl Drop for SplitRelease {
    fn drop(&mut self) {
        if self.settled.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(cache) = self.rollback_cache.as_ref().and_then(Weak::upgrade) {
            let mut guard = lock(&cache);
            guard.cancel_prepared_release();
        }
    }
}

impl SplitRelease {
    /// Attaches caller-recorded GPU fences (such as the worker's stream fence) whose completion
    /// must be awaited before observing `lease_drained` and `publish_drained`.
    pub(crate) fn with_pending_work(&mut self, work: Vec<platform::Event<platform::Pending>>) {
        self.pending_work
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(work);
    }

    /// Attaches the owning [`KvStorage`]'s active async-work tracker so Phase 2 waits outside
    /// `Mutex<KvStorage>` until all fills/restores parked on `cuda-reclaim-pa` have finished.
    pub(crate) fn with_in_flight_work(
        &mut self,
        in_flight_work: super::InFlightWork,
        cancel: Option<Arc<crate::process::control::host::CancelSignal>>,
    ) {
        self.in_flight_work = in_flight_work;
        self.cancel = cancel;
    }

    /// Attaches the owning [`KvStorage`] mutex for automatic RAII rollback on unexecuted drop.
    pub(crate) fn attach_rollback(&mut self, cache: &Arc<Mutex<super::super::KvStorage>>) {
        self.rollback_cache = Some(Arc::downgrade(cache));
    }

    /// Observes real GPU event, launch-lease, and `LocalCopy`-buffer drains outside `cache`
    /// BEFORE any physical VMM mutation, then executes each subregion's VMM + Storage Server
    /// teardown and commits `DualPoolInput::Detach` / `released_from` ONLY AFTER physical teardown
    /// succeeds (reconciling against actual observed `DualMapping` residency if VMM/RPC fails
    /// mid-way so `DualPool` and `DualMapping` never diverge).
    #[cfg(test)]
    pub(crate) fn run(
        &self,
        background: &Background,
        cache: &Mutex<super::super::KvStorage>,
        owner: &dyn ExclusiveStorage,
    ) -> Result<()> {
        let pending = self.run_deferred(background, cache, owner)?;
        for item in pending {
            item.finish(background)?;
        }
        Ok(())
    }

    /// Like [`Self::run`], but detaches mapped VA slots in host memory and commits
    /// `DualPoolInput::CommitDetach` immediately without holding `Arena::vmm_gate` or
    /// `WeightBinding::restructure` across `cuMemUnmap`, `cuMemRelease`, or Storage Server
    /// `Request::Retain`. Callers must finish the returned [`PendingKeyRelease`]s outside locks.
    pub(crate) fn run_deferred(
        &self,
        background: &Background,
        cache: &Mutex<super::super::KvStorage>,
        owner: &dyn ExclusiveStorage,
    ) -> Result<Vec<PendingKeyRelease>> {
        let began = std::time::Instant::now();
        let mut last_completed: Option<Event<Completed>> = None;
        let prepared: Vec<CommittedSubregionRelease> = loop {
            if let Some(completed) = self.drain_outside_lock()? {
                last_completed = Some(completed);
            }
            let mut guard = lock(cache);
            if !guard.in_flight_work_empty() {
                drop(guard);
                // New async GPU work arrived after `pending_work` fences were awaited; clear
                // `last_completed` so a fresh device stream fence covers it before unmap.
                last_completed = None;
                continue;
            }
            match guard.preview_prepared_release(&self.planned) {
                Ok(ops) => break ops,
                Err(error) => {
                    guard.cancel_prepared_release();
                    self.settled.store(true, Ordering::Release);
                    return Err(error);
                }
            }
        };

        // Construct a verified `StreamFence` for every subregion target (reusing the awaited
        // worker/in-flight completion when present, or fencing all streams of the target device).
        let mut fences = Vec::with_capacity(prepared.len());
        for op in &prepared {
            let fence = match &last_completed {
                Some(completed) => StreamFence::from_completed(op.target.device, completed),
                None => StreamFence::fence_device(background, op.target.device)?,
            };
            fences.push(fence);
        }

        // Pre-drain ALL active `LocalCopy` buffer leases BEFORE mutating any VMM mapping or
        // committing `DualPoolInput::Detach`: if an active copy is cancelled here, ZERO physical
        // segments have been unmapped and `SplitRelease::drop` rolls back shrunk extents cleanly.
        let mut park_permits: Vec<Option<PreparedUnmap<'_>>> = Vec::with_capacity(prepared.len());
        for (op, fence) in prepared.iter().zip(&fences) {
            let park_permit = if let ReleaseMode::Dual {
                park_tail: Some((start, count, _)),
                ..
            } = op.mode
            {
                Some(
                    op.target
                        .storage
                        .prepare_unmap_range(start, count, false, fence)?,
                )
            } else {
                None
            };
            if !op.mapped_segments.is_empty() {
                let segs: Vec<usize> = op.mapped_segments.iter().map(|&(idx, _)| idx).collect();
                let _pre_drained = op.target.storage.prepare_unmap(segs, true, fence)?;
            }
            park_permits.push(park_permit);
        }

        // Execute and commit one subregion at a time so each subregion stages `BeginDetach`
        // before VMM mutations and reconciles in place via `ReconcileDetach` from observed
        // `DualMapping` state on any mid-VMM or Storage Server failure.
        let mut deferred: Vec<PendingKeyRelease> = Vec::with_capacity(prepared.len());
        for ((op, fence), park_permit) in prepared.iter().zip(&fences).zip(park_permits) {
            {
                let mut guard = lock(cache);
                if let Err(error) =
                    guard.begin_subregion_release_commit(&op.plan, op.publish_drained)
                {
                    guard.cancel_prepared_release();
                    self.settled.store(true, Ordering::Release);
                    for item in deferred {
                        let _ = item.finish(background);
                    }
                    return Err(error);
                }
            }
            match execute_single_release_deferred(background, op, fence, park_permit, owner, began)
            {
                Ok(pending) => {
                    let mut guard = lock(cache);
                    if let Err(error) =
                        guard.commit_single_prepared_release(&op.plan, op.publish_drained)
                    {
                        let _ = guard.reconcile_released();
                        drop(guard);
                        self.settled.store(true, Ordering::Release);
                        let _ = pending.finish(background);
                        for item in deferred {
                            let _ = item.finish(background);
                        }
                        return Err(error);
                    }
                    if !pending.is_ready() {
                        deferred.push(pending);
                    }
                }
                Err(error) => {
                    // Never reconcile/re-expand `DualPool` over partially unmapped VA: leave the
                    // fatal `PartialUnmap` intact so `EpochLoop` fails the engine immediately.
                    if !error.is_partial_unmap() {
                        let mut guard = lock(cache);
                        if let Err(reconcile_err) = guard.reconcile_released() {
                            tracing::warn!(
                                %reconcile_err,
                                "reconciling dual-arena pool state after release failure failed"
                            );
                        }
                    }
                    self.settled.store(true, Ordering::Release);
                    for item in deferred {
                        let _ = item.finish(background);
                    }
                    return Err(error);
                }
            }
        }

        lock(cache).finish_release_vmm();
        self.settled.store(true, Ordering::Release);
        Ok(deferred)
    }

    fn drain_outside_lock(&self) -> Result<Option<Event<Completed>>> {
        let pending = std::mem::take(
            &mut *self
                .pending_work
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let mut last_completed = None;
        for work in pending {
            last_completed = Some(work.wait()?);
        }
        self.in_flight_work.wait_empty(self.cancel.as_deref())?;
        for entry in &self.planned {
            if entry.wait.wait_ro {
                entry.wait.extent.wait_ro_returned(entry.wait.held)?;
            } else {
                entry.wait.extent.wait_returned(entry.wait.held)?;
            }
        }
        Ok(last_completed)
    }
}

fn execute_single_release_deferred(
    background: &Background,
    op: &CommittedSubregionRelease,
    fence: &StreamFence,
    park_permit: Option<PreparedUnmap<'_>>,
    owner: &dyn ExclusiveStorage,
    began: std::time::Instant,
) -> Result<PendingKeyRelease> {
    let mut parked_returned: Option<PendingRelease<usize>> = None;
    let (parked_count, parked_back) = match &op.mode {
        ReleaseMode::Single => (0usize, 0usize),
        ReleaseMode::Dual {
            park_tail,
            release_parked_indices,
        } => {
            // Step 1 (matching `DualPool::detach`): release subregion-owned parked handles first.
            if !release_parked_indices.is_empty() {
                parked_returned = Some(
                    op.target
                        .storage
                        .release_parked_indices(release_parked_indices)?,
                );
            }
            // Step 2: park borrowed peer tail handles back into `DualMapping::parked` in one
            // batched VMM call (`LocalCopy` leases already drained via `park_permit` before Step 1).
            let mut parked_back = 0usize;
            if let Some((start, count, park_front)) = *park_tail {
                let permit = match park_permit {
                    Some(permit) => permit,
                    None => op
                        .target
                        .storage
                        .prepare_unmap_range(start, count, false, fence)?,
                };
                op.target
                    .storage
                    .park_range(background, permit, park_front, true)?;
                parked_back = count;
            }
            (release_parked_indices.len(), parked_back)
        }
    };

    // Step 3: detach subregion-owned mapped tail segments in host memory so `cuMemUnmap`,
    // `cuMemRelease` (for both parked and mapped handles), and Storage Server `Request::Retain`
    // run outside `Arena::vmm_gate` and `WeightBinding::restructure`.
    let pending = if !op.mapped_segments.is_empty()
        || !op.parked_key_parts.is_empty()
        || parked_returned.is_some()
    {
        let config = op.target.segmented_config();
        let segs: Vec<usize> = op.mapped_segments.iter().map(|&(idx, _)| idx).collect();
        let mut keys: Vec<usize> =
            Vec::with_capacity(op.parked_key_parts.len() + op.mapped_segments.len());
        keys.extend_from_slice(&op.parked_key_parts);
        for &(_, key_part) in &op.mapped_segments {
            if let Some(key_idx) = key_part {
                keys.push(key_idx);
            }
        }
        owner.detach_segments_with_keys(
            background,
            &config,
            &op.target.storage,
            (&segs, &keys),
            parked_returned,
            fence,
        )?
    } else {
        PendingKeyRelease::ready()
    };

    let first = op.first;
    let segments = op.mapped_segments.len();
    let units = op.units;
    if pending.is_ready() {
        tracing::info!(
            first,
            segments,
            parked = parked_count,
            parked_back,
            units,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "gave back segments of the arena"
        );
        return Ok(PendingKeyRelease::ready());
    }

    Ok(PendingKeyRelease::deferred(move |background| {
        pending.finish(background)?;
        tracing::info!(
            first,
            segments,
            parked = parked_count,
            parked_back,
            units,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "gave back segments of the arena"
        );
        Ok(())
    }))
}

/// Mode-specific segment restoration behavior for [`SplitRestore`].
#[derive(Clone, Copy, Debug)]
pub(super) enum RestoreMode {
    /// Single-arena mode (`"off"`).
    Single,
    /// Dual-arena mode (`"always"`).
    Dual {
        /// Whether restored segments belong to hardware read-only `ImmutableArena`.
        immutable: bool,
        /// When `Some(front)`, park newly created handles into `DualMapping::parked` right after
        /// creation (`front` selects front/back) instead of leaving them mapped directly.
        park_into_free: Option<bool>,
    },
}

/// Whether a [`SplitRestore`] allocates fresh segments owned by this epoch ([`Self::Create`]) or
/// zero-copy imports existing retained predecessor segments ([`Self::Import`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestoreKind {
    /// Allocate and publish fresh physical segments tagged with this epoch's `own_epoch`.
    Create,
    /// Zero-copy import live predecessor segments under their original `part.segment.epoch`.
    Import,
}

/// Detached segment-restore work returned by [`super::Arena::prepare_restore_subregion`].
pub(crate) struct SplitRestore {
    pub(super) target: SegmentTarget,
    pub(super) mode: RestoreMode,
    pub(super) kind: RestoreKind,
    /// Free `Segments::parts` indices carrying Storage Server tensor metadata/keys.
    pub(super) indices: Vec<usize>,
    /// Unmapped `DualVmm` / `Storage` virtual slot indices (`[base_idx + mapped .. capacity)`)
    /// where each restored segment is mapped (and parked, when `park_into_free.is_some()`).
    pub(super) vmm_slots: Vec<usize>,
    pub(super) from: u32,
    pub(super) count: u32,
    /// The byte range of the arena the segments hold.
    pub(super) range: (u64, u64),
}

impl SplitRestore {
    /// The held-segment count to commit once [`Self::run`] succeeds.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Whether [`Self::run`] parks restored handles into `free_slots` (`Some(front)`) rather than
    /// leaving them mapped directly (`None`).
    pub(crate) fn parked(&self) -> Option<bool> {
        match self.mode {
            RestoreMode::Single => None,
            RestoreMode::Dual { park_into_free, .. } => park_into_free,
        }
    }

    /// Exact `Segments::parts` indices created (and published to Storage Server) by [`Self::run`].
    pub(crate) fn part_indices(&self) -> &[usize] {
        &self.indices
    }

    /// Resolves the exact Storage Server `(Key, gpu_uuid)` for every part in `self.indices` from
    /// `self.target.parts` (which carries the re-tagged `(own_epoch, ordinal)` for
    /// `RestoreKind::Create`) so `commit_wake` keeps `device.runs` and `dual.meta` keys in sync
    /// with the tensors published by [`Self::run`].
    pub(crate) fn segment_keys(
        &self,
        owner: &dyn ExclusiveStorage,
    ) -> Result<Vec<Option<super::SegmentKey>>> {
        let config = self.target.segmented_config();
        self.indices
            .iter()
            .map(|&part_idx| owner.segment_key(&config, part_idx))
            .collect()
    }

    /// Creates the segments again at their addresses in one atomic Storage Server + VMM batch,
    /// then either parks them into the free pool (`park_into_free.is_some()`) or zeroes them on
    /// `stream` and synchronizes it (via `Lease<ReadWrite>` for hardware-RO `DualReadOnly`
    /// segments). Any failure rolls back every restored/parked segment atomically.
    pub(crate) fn run(
        &self,
        background: &Background,
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<()> {
        if self.kind != RestoreKind::Create {
            return Err(Error::Invariant(
                "SplitRestore::run requires RestoreKind::Create".into(),
            ));
        }
        let began = std::time::Instant::now();
        let config = self.target.segmented_config();

        let (dual_ro, park_into_free) = match self.mode {
            RestoreMode::Single => (false, None),
            RestoreMode::Dual {
                immutable,
                park_into_free,
            } => (immutable, park_into_free),
        };

        let pairs: Vec<(usize, usize)> = self
            .indices
            .iter()
            .copied()
            .zip(self.vmm_slots.iter().copied())
            .collect();
        owner.restore_segments_at(background, &config, &self.target.storage, &pairs)?;

        if let Some(park_front) = park_into_free {
            // Freshly restored segments are parked before being exposed to any GPU stream, page
            // table, or `LocalCopy` reader. Park from `self.vmm_slots` (guaranteed unmapped before
            // `restore_segments_at`), never `self.indices` which may have wrapped around into
            // already-mapped lower virtual slots.
            let unexposed = StreamFence::unexposed(self.target.device);
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for &slot in &self.vmm_slots {
                match runs.last_mut() {
                    Some((start, len)) if *start + *len == slot => *len += 1,
                    _ => runs.push((slot, 1)),
                }
            }
            // When parking at the front (`Immutable`), process runs in reverse with
            // `reverse = true` so `DualMapping::parked` preserves ascending `handle_id` order
            // matching `DualPool::free_slots`.
            if park_front {
                runs.reverse();
            }
            let mut parked = 0usize;
            let mut parked_slots: Vec<usize> = Vec::with_capacity(self.vmm_slots.len());
            let park_res: Result<()> = (|| {
                for &(start, len) in &runs {
                    let permit = self
                        .target
                        .storage
                        .prepare_unmap_range(start, len, false, &unexposed)?;
                    self.target
                        .storage
                        .park_range(background, permit, park_front, park_front)?;
                    parked += len;
                    parked_slots.extend(start..start + len);
                }
                Ok(())
            })();
            if let Err(error) = park_res {
                let mut undo_errors = Vec::new();
                let mut fatal = error.is_partial_unmap();
                if parked > 0
                    && let Err(undo) = self
                        .target
                        .storage
                        .release_parked(parked, park_front)
                        .and_then(|returned| await_returned(background, returned).map(drop))
                {
                    fatal |= undo.is_partial_unmap();
                    undo_errors.push(format!("release_parked({parked}): {undo}"));
                }
                let unparked_slots: Vec<usize> = self
                    .vmm_slots
                    .iter()
                    .copied()
                    .filter(|slot| !parked_slots.contains(slot))
                    .collect();
                if let Err(undo) = owner.release_segments_with_keys(
                    background,
                    &config,
                    &self.target.storage,
                    &unparked_slots,
                    &self.indices,
                    &unexposed,
                ) {
                    fatal |= undo.is_partial_unmap();
                    undo_errors.push(format!("release_segments_with_keys: {undo}"));
                }
                if !undo_errors.is_empty() {
                    return Err(crate::error::rollback_error(
                        fatal,
                        format!(
                            "a parked wake failed ({error}), and rolling back restored segments \
                             failed too ({})",
                            undo_errors.join("; ")
                        ),
                    ));
                }
                return Err(error);
            }
            tracing::info!(
                first = self.from,
                segments = self.count - self.from,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "created and parked dual-arena segments into free pool"
            );
            return Ok(());
        }

        let (first, _bytes) = self.range;
        let zero_res: Result<()> = (|| {
            let mut filled = platform::Event::recording(stream);
            let mut pos = first;
            for &index in &self.indices {
                let length = self.target.parts[index].length as u64;
                if dual_ro {
                    let write = self.target.storage.write_lease_at(pos, length)?;
                    filled.join(platform::fill_u8(&write, 0, stream)?)?;
                } else {
                    let range = self.target.storage.lease().slice(pos, length)?;
                    filled.join(platform::fill_u8(&range, 0, stream)?)?;
                }
                pos += length;
            }
            filled.wait()?;
            Ok(())
        })();
        if let Err(error) = zero_res {
            // Synchronize `stream` into a `StreamFence` BEFORE rolling back any restored segments
            // so earlier `fill_u8` commands on `stream` cannot race `cuMemUnmap` / `cuMemRelease`.
            // If synchronization itself fails (device fault), refuse to unmap over live stream work.
            let rollback_fence = match StreamFence::synchronize_stream(background, stream) {
                Ok(fence) => fence,
                Err(sync_err) => {
                    return Err(crate::error::rollback_error(
                        true,
                        format!(
                            "a wake failed ({error}), and fencing the zeroing stream before \
                             rollback failed too ({sync_err}); refusing unmap over live stream work"
                        ),
                    ));
                }
            };
            if let Err(undo) = owner.release_segments_with_keys(
                background,
                &config,
                &self.target.storage,
                &self.vmm_slots,
                &self.indices,
                &rollback_fence,
            ) {
                return Err(crate::error::rollback_error(
                    error.is_partial_unmap() || undo.is_partial_unmap(),
                    format!(
                        "a wake failed ({error}), and giving the segments it restored back \
                         failed too ({undo})"
                    ),
                ));
            }
            return Err(error);
        }

        tracing::info!(
            first = self.from,
            segments = self.count - self.from,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "created the arena's segments again"
        );
        Ok(())
    }

    /// Atomically rolls back every segment created (and parked, if applicable) by a completed
    /// [`Self::run`] before [`super::super::KvStorage::commit_wake`] is applied, used by
    /// `WeightBinding::create_of` when a sibling rank fails mid-round (e.g. `Quota` deferral) so
    /// all ranks remain strictly lockstep in `DualPool` ownership.
    pub(crate) fn rollback(
        &self,
        background: &Background,
        owner: &dyn ExclusiveStorage,
    ) -> Result<()> {
        let config = self.target.segmented_config();
        // `Self::run` already awaited `filled.wait()` (or parked without exposing any stream),
        // and `commit_wake` never published these segments to any runner or page table.
        let unexposed = StreamFence::unexposed(self.target.device);
        if let Some(park_front) = self.parked() {
            // The handles created for the restore are back at the driver before their keys
            // leave the Storage Server below; pass empty `segments` because the temporary
            // `vmm_slots` were already unmapped during parking.
            let returned = self
                .target
                .storage
                .release_parked(self.indices.len(), park_front)?;
            let _ = await_returned(background, returned)?;
            owner.release_segments_with_keys(
                background,
                &config,
                &self.target.storage,
                &[],
                &self.indices,
                &unexposed,
            )
        } else {
            owner.release_segments_with_keys(
                background,
                &config,
                &self.target.storage,
                &self.vmm_slots,
                &self.indices,
                &unexposed,
            )
        }
    }

    /// Rolls back a subset of directly imported segment indices (e.g. when
    /// `KvStorage::commit_wake` rejects a restore commit after `run_import`).
    pub(crate) fn rollback_indices(
        &self,
        background: &Background,
        owner: &dyn ExclusiveStorage,
        indices: &[usize],
    ) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let config = self.target.segmented_config();
        let unexposed = StreamFence::unexposed(self.target.device);
        owner.release_segments(
            background,
            &config,
            &self.target.storage,
            indices,
            &unexposed,
        )
    }

    /// Zero-copy imports existing retained predecessor segments in `[from, count)` without
    /// allocating new physical memory or zeroing live prefix-cache contents, returning the new
    /// contiguous held segment count (`from + imported`).
    pub(crate) fn run_import(
        &self,
        background: &Background,
        owner: &dyn ExclusiveStorage,
    ) -> Result<u32> {
        if self.kind != RestoreKind::Import {
            return Err(Error::Invariant(
                "SplitRestore::run_import requires RestoreKind::Import".into(),
            ));
        }
        let began = std::time::Instant::now();
        let config = self.target.segmented_config();
        let imported = owner.import_existing_segments(
            background,
            &config,
            &self.target.storage,
            &self.indices,
        )?;
        let held = self.from.saturating_add(imported as u32);
        if imported > 0 {
            tracing::info!(
                first = self.from,
                segments = imported,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "zero-copy imported shared segments of the arena"
            );
        }
        Ok(held)
    }
}

/// Chunked VMM backing layout for arena step pages (`column = 1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepLayout {
    /// Total reserved byte span of step pages from `step_va_start`.
    pub total_bytes: u64,
    /// Per-chunk byte lengths in VA order, summing to `total_bytes`.
    pub chunk_lengths: Vec<u64>,
    /// Optional cap on leading chunks mapped immediately during `Arena::open` (`None` maps all).
    pub initial_chunks: Option<usize>,
}

/// Which `column = 1` step-page chunks of one rank are mapped and zeroed.
///
/// Each chunk maps and releases on its own, so the mapped chunks form any set. Every visibility
/// transition passes exclusively through the verified [`StepChunks`] machine under `machine`,
/// which emits the exact `highest_mapped` chunk driving [`Extent::step_end`]; `mapped` mirrors the
/// machine's per-chunk flags under the same lock for lock-free worker-thread reads
/// ([`StepGrowHandle::is_mapped`]). Mapping and releasing run off the worker threads and hold the
/// lock of the chunk they change alone for all their waits.
pub(crate) struct StepChunkState {
    chunks: Box<[Mutex<()>]>,
    machine: Mutex<StepChunks>,
    mapped: Box<[AtomicBool]>,
}

impl StepChunkState {
    /// The state of `total` chunks of which those `mapped` names are mapped.
    pub(crate) fn new(total: usize, mapped: impl Fn(usize) -> bool) -> Self {
        let initial: Vec<bool> = (0..total).map(mapped).collect();
        let atomic_flags = initial.iter().map(|&flag| AtomicBool::new(flag)).collect();
        Self {
            chunks: (0..total).map(|_| Mutex::new(())).collect(),
            machine: Mutex::new(StepChunks::new(initial)),
            mapped: atomic_flags,
        }
    }

    fn is_mapped(&self, chunk: usize) -> bool {
        self.mapped
            .get(chunk)
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

/// Lock-free handle that maps and releases the `column = 1` step-page chunks of an arena's
/// reserved virtual address space, strictly off the inference worker threads.
#[derive(Clone)]
pub(crate) struct StepGrowHandle {
    storage: Option<Arc<Storage>>,
    part_start: usize,
    step_va_start: u64,
    chunk_lengths: Arc<[u64]>,
    state: Arc<StepChunkState>,
    extent: Extent,
    own_epoch: u64,
}

impl StepGrowHandle {
    pub(super) fn new(
        storage: Option<Arc<Storage>>,
        (part_start, step_va_start, chunk_lengths): (usize, u64, Arc<[u64]>),
        (state, extent): (Arc<StepChunkState>, Extent),
        own_epoch: u64,
    ) -> Self {
        Self {
            storage,
            part_start,
            step_va_start,
            chunk_lengths,
            state,
            extent,
            own_epoch,
        }
    }

    /// Total number of step-page chunks in this arena.
    pub(crate) fn total_chunks(&self) -> usize {
        self.chunk_lengths.len()
    }

    #[cfg(test)]
    pub(super) fn lock_chunk_for_test(&self, chunk: usize) -> std::sync::MutexGuard<'_, ()> {
        lock(&self.state.chunks[chunk])
    }

    /// Whether chunk `chunk` is mapped and zeroed; read on the worker thread before a row of the
    /// chunk is staged.
    pub(crate) fn is_mapped(&self, chunk: usize) -> bool {
        self.state.is_mapped(chunk)
    }

    /// The chunks mapped and zeroed, by index.
    pub(crate) fn mapped(&self) -> Vec<usize> {
        (0..self.chunk_lengths.len())
            .filter(|&chunk| self.state.is_mapped(chunk))
            .collect()
    }

    /// Per-chunk byte lengths in VA order; chunk `0`'s includes the alignment pad before it.
    pub(crate) fn chunk_lengths(&self) -> &[u64] {
        &self.chunk_lengths
    }

    /// Total physical bytes the mapped chunks hold.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.mapped()
            .into_iter()
            .map(|chunk| self.chunk_lengths[chunk])
            .sum()
    }

    /// The arena byte offset chunk `chunk` starts at.
    fn chunk_start(&self, chunk: usize) -> u64 {
        self.step_va_start + self.chunk_lengths[..chunk].iter().sum::<u64>()
    }

    /// Whether `[offset, offset + bytes)` of the arena lies inside one mapped chunk.
    pub(crate) fn covers(&self, offset: u64, bytes: u64) -> bool {
        let Some(last) = offset.checked_add(bytes) else {
            return false;
        };
        let mut start = self.step_va_start;
        for (chunk, &length) in self.chunk_lengths.iter().enumerate() {
            let end = start + length;
            if offset >= start && last <= end {
                return self.state.is_mapped(chunk);
            }
            start = end;
        }
        false
    }

    /// Maps and zeroes the chunks of `chunks` that are not mapped, in any order and wherever
    /// they lie, strictly off the inference worker threads; returns how many it mapped.
    ///
    /// Each chunk's physical memory is an exact private reservation of its bytes, which the
    /// Storage Server answers as it answers any demand of the epoch: from the free quota, or,
    /// during an update, from what the leaving epoch releases. The chunk is zeroed on `stream`
    /// and the zeroing awaited before its flag is published, so a step that reads the flag sees
    /// zeroed memory without a wait of its own.
    pub(crate) fn map(
        &self,
        background: &Background,
        chunks: &[usize],
        stream: Option<&Stream>,
    ) -> Result<usize> {
        self.map_inner(background, chunks, stream, false)
    }

    /// Opportunistic variant of [`Self::map`] for background `grow_step_pages`: skips any chunk
    /// whose per-chunk mutex is already held by an in-flight `map_step_chunks` or `release` call
    /// instead of stalling `Lane::Serial` behind a 100ms+ Storage Server reclaim wait.
    pub(crate) fn map_try_skip(
        &self,
        background: &Background,
        chunks: &[usize],
        stream: Option<&Stream>,
    ) -> Result<usize> {
        self.map_inner(background, chunks, stream, true)
    }

    fn map_inner(
        &self,
        background: &Background,
        chunks: &[usize],
        stream: Option<&Stream>,
        skip_contended: bool,
    ) -> Result<usize> {
        let mut mapped_now = 0usize;
        for &chunk in chunks {
            if chunk >= self.chunk_lengths.len() || self.state.is_mapped(chunk) {
                continue;
            }
            let _chunk = if skip_contended {
                match self.state.chunks[chunk].try_lock() {
                    Ok(guard) => guard,
                    Err(std::sync::TryLockError::WouldBlock) => continue,
                    Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
                }
            } else {
                lock(&self.state.chunks[chunk])
            };
            if self.state.is_mapped(chunk) {
                continue;
            }
            let offset = self.chunk_start(chunk);
            let length = self.chunk_lengths[chunk];
            if let Some(storage) = &self.storage {
                let part = self.part_start + chunk;
                // A chunk whose release failed after the driver kept its segment is reused as
                // it is, and zeroed again below.
                if !storage.segment_mapped(part)? {
                    let bytes = usize::try_from(length)
                        .map_err(|_| Error::Invalid("step-page chunk exceeds usize".into()))?;
                    storage.create_segment_local_pooled(background, part, self.own_epoch, bytes)?;
                }
                if let Some(stream) = stream {
                    let range = storage.lease().slice(offset, length)?;
                    let fill = platform::fill_u8(&range, 0, stream)?;
                    let mut event = Event::recording(stream);
                    event.join(fill)?;
                    event.wait()?;
                }
            }
            self.set_mapped(chunk, true);
            mapped_now += 1;
        }
        if mapped_now > 0 {
            tracing::info!(
                mapped_now,
                mapped_chunks = self.mapped().len(),
                total_chunks = self.chunk_lengths.len(),
                mapped_bytes = self.mapped_bytes(),
                "mapped step-page chunks off the inference threads"
            );
        }
        Ok(mapped_now)
    }

    /// Unmaps and releases the chunks of `chunks` that are mapped; returns how many it released
    /// and their bytes. The virtual address span stays reserved, so the chunks map again at the
    /// same addresses ([`Self::map`]).
    ///
    /// Callers ensure that no step issued from now on addresses a row of the chunks: no request
    /// holds a slot row in them. The flags drop first, so a row of them that is staged anyway is
    /// refused on the host; the release then waits for the launches issued before it, and for
    /// them alone, fences all non-capturing device streams and drains any `LocalCopy` leases
    /// before the driver unmaps the memory, and aborts if the epoch is cancelled.
    pub(crate) fn release(
        &self,
        background: &Background,
        chunks: &[usize],
    ) -> Result<(usize, u64)> {
        // The chunks' locks are taken in ascending order, and a mapping holds one lock at a time,
        // so two operations never wait for each other's locks.
        let mut named: Vec<usize> = chunks
            .iter()
            .copied()
            .filter(|&chunk| chunk < self.chunk_lengths.len())
            .collect();
        named.sort_unstable();
        named.dedup();
        let _held: Vec<_> = named
            .iter()
            .map(|&chunk| lock(&self.state.chunks[chunk]))
            .collect();
        let hidden: Vec<usize> = named
            .into_iter()
            .filter(|&chunk| {
                self.state.is_mapped(chunk)
                    || self.storage.as_ref().is_some_and(|storage| {
                        storage
                            .segment_mapped(self.part_start + chunk)
                            .unwrap_or(false)
                    })
            })
            .collect();
        if hidden.is_empty() {
            return Ok((0, 0));
        }
        for &chunk in &hidden {
            self.set_mapped(chunk, false);
        }

        // Every launch leased from here on was staged with the flags down, so the rows of these
        // chunks it names are refused on the host; the launches leased before are waited for.
        let mark = self.extent.launch_mark();
        self.extent.wait_launched_before(mark)?;

        let bytes: u64 = hidden.iter().map(|&chunk| self.chunk_lengths[chunk]).sum();
        if let Some(storage) = &self.storage {
            let parts: Vec<usize> = hidden
                .iter()
                .map(|&chunk| self.part_start + chunk)
                .filter(|&part| storage.segment_mapped(part).unwrap_or(false))
                .collect();
            if !parts.is_empty() {
                let device = storage
                    .device()
                    .ok_or(Error::State("step-page chunk storage holds no CUDA device"))?;
                // Fence all non-capturing streams on `device` strictly AFTER `set_mapped(false)`
                // and `wait_launched_before(mark)` so every GPU access to these step chunks has
                // finished on hardware before `cuMemUnmap`.
                let fence = StreamFence::fence_device(background, device)?;
                let permit = storage.prepare_unmap(parts, true, &fence)?;
                // The ledger lowers each chunk's reservation once the driver has its memory back;
                // the caller reports the bytes as released only after that.
                let returned = storage.release_segments(background, permit)?;
                await_returned(background, returned)?;
            }
        }
        tracing::info!(
            released_chunks = hidden.len(),
            total_chunks = self.chunk_lengths.len(),
            released_bytes = bytes,
            "released step-page chunks"
        );
        Ok((hidden.len(), bytes))
    }

    /// Updates chunk `chunk`'s visibility through the verified [`StepChunks`] machine and moves
    /// [`Extent::step_end`] to the machine's verified `highest_mapped` bound atomically under
    /// `self.state.machine`.
    fn set_mapped(&self, chunk: usize, mapped: bool) {
        let mut machine = lock(&self.state.machine);
        machine.take(StepChunksInput::SetMapped { chunk, mapped });
        if let Some(StepChunksOutput::Updated { highest_mapped, .. }) = machine.next() {
            self.state.mapped[chunk].store(mapped, Ordering::Release);
            let step_end = highest_mapped.map_or(self.step_va_start, |highest| {
                self.chunk_start(highest) + self.chunk_lengths[highest]
            });
            self.extent.set_step_end(step_end);
        }
    }
}

/// Computes the exact newly created bytes `Arena::open` must pre-reclaim across `column == 0`
/// (newly minted KV segments where `!existing`) and `column == 1` (initially mapped step-page
/// chunks where `create == true`, even though `local == true`).
pub(super) fn pre_reclaim_created_bytes(
    parts: &[PlaneSegment],
    segment_parts: &[SegmentPart],
) -> u64 {
    segment_parts
        .iter()
        .enumerate()
        .filter(|&(idx, p)| {
            p.create
                && match p.column {
                    1 => true,
                    0 if !p.local => parts.get(idx).is_some_and(|part| !part.existing),
                    _ => false,
                }
        })
        .map(|(_, p)| p.length as u64)
        .sum()
}

/// What [`split`] takes: the storage, its segments, the primary/immutable runs, the mutable runs
/// (in `"always"` mode), the byte ranges created for this rank (`(offset, bytes, is_dual_ro)`),
/// and `(step_part_start, mapped_step_chunks)`: the first step-page part and the chunks mapped.
pub(super) type Split = (
    Arc<Storage>,
    Option<Segments>,
    Vec<CachePlaneRun>,
    Vec<CachePlaneRun>,
    Vec<(u64, u64, bool)>,
    (usize, Vec<usize>),
);

/// Maximum physical segments allocatable to `MutableArena` (`kv_rw`) within `total` dual-arena
/// segments: `0` when empty, `1` when `total == 1`, and `total - 1` otherwise (reserving segment
/// 0 at `VA_ARENA_BASE + 0` for `ImmutableArena`'s padding-gather page). Derived strictly from
/// the padding-page layout invariant — never a hardcoded percentage split.
pub(crate) const fn max_dual_rw_segments(total: u32) -> u32 {
    if total <= 1 { total } else { total - 1 }
}

/// Computes the physical segment count for `MutableArena` (`kv_rw`) derived purely from the
/// rank's [`CacheLayout`], active `slots`, pipeline `queue_depth`, physical segment size
/// `seg_bytes`, and total dual-arena capacity `total_segments` (zero magic numbers, zero fixed
/// ratio split, zero model or hardware special cases).
///
/// `MutableArena` holds only active in-flight mutable working pages — not long-lived prefix cache
/// (which publishes into zero-copy shareable `ImmutableArena`). Each active request slot holds up
/// to `1 + queue_depth.max(1)` concurrent pages per context class (its live page plus in-flight
/// newly grown and retiring checkpoint/tail pages awaiting async GPU completion). Grouping by
/// distinct slab page size and adding one spare headroom segment per distinct page size accounts
/// for per-size slab-cell isolation without hoarding GPU memory in idle `kv_rw`. Clamped only to
/// `[1, max_dual_rw_segments(total_segments)]` (reserving segment 0 for `ImmutableArena`'s
/// padding-gather page when `total_segments >= 2`).
pub(crate) fn dual_rw_working_segments(
    layout: &crate::storage::pool::CacheLayout,
    slots: u32,
    queue_depth: usize,
    seg_bytes: u64,
    total_segments: u32,
) -> u32 {
    if total_segments == 0 {
        return 0;
    }
    let ceiling = max_dual_rw_segments(total_segments);
    if total_segments == 1 || seg_bytes == 0 {
        return ceiling;
    }

    let concurrent_pages_per_slot =
        u64::from(slots.max(1)).saturating_mul((queue_depth.max(1) as u64).saturating_add(1));
    let mut pages_by_size: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    for class in &layout.classes {
        for (page_bytes, _) in class.pages() {
            if page_bytes == 0 {
                continue;
            }
            *pages_by_size.entry(page_bytes).or_insert(0) = pages_by_size
                .get(&page_bytes)
                .copied()
                .unwrap_or(0)
                .saturating_add(concurrent_pages_per_slot);
        }
    }
    if pages_by_size.is_empty() {
        return 1_u32.min(ceiling);
    }

    let mut working_segs: u64 = 0;
    for (page_bytes, total_pages) in pages_by_size {
        let segs_for_size = if page_bytes > seg_bytes {
            total_pages.saturating_mul(page_bytes.div_ceil(seg_bytes))
        } else {
            let pages_per_seg = (seg_bytes / page_bytes).max(1);
            total_pages.div_ceil(pages_per_seg)
        };
        // Add one spare headroom segment per distinct page size so the slab allocator can open a
        // fresh cell while an earlier cell retires without stalling active decode.
        working_segs = working_segs.saturating_add(segs_for_size).saturating_add(1);
    }
    u32::try_from(working_segs)
        .unwrap_or(u32::MAX)
        .max(1)
        .min(ceiling)
}

/// Conserved dual-arena segment budget `(ro_target, rw_target)` with `ro_target + rw_target == total`.
///
/// Single authoritative budgeting law shared by `open_rank` (`initial_dual_targets`), `Arena::open`
/// (`dual_ro_create_cap`, `DualShell` init), `DualShell::table_targets`, and
/// `Arena::plan_premap_initial_buffers`:
/// - `min_rw` is the non-negotiable `MutableArena` floor (e.g. `least` segments at open time, or
///   `rw_owned` in a live [`DualPool`]), clamped to `total`.
/// - `ro_floor` is the live/shared `ImmutableArena` prefix to preserve (e.g. `existing_ro` at open
///   time, or `ro_owned` in a live [`DualPool`]), protected up to `total - min_rw` so shared
///   predecessor segments are never crushed by a speculative working-set hint.
/// - `desired_rw` (e.g. `warm_rw` or `warm_rw.max(rw_demand)`) takes up to the remaining mutable
///   headroom `min(total - protected_ro, max_dual_rw_segments(total)).max(min_rw)` (at least `1`
///   whenever `rw_cap > 0`), and all leftover physical segments go to `ImmutableArena`.
pub(crate) const fn dual_segment_budget(
    total: u32,
    ro_floor: u32,
    min_rw: u32,
    desired_rw: u32,
) -> (u32, u32) {
    if total == 0 {
        return (0, 0);
    }
    let min_rw = if min_rw < total { min_rw } else { total };
    let max_ro = total.saturating_sub(min_rw);
    let protected_ro = if ro_floor < max_ro { ro_floor } else { max_ro };
    let rw_room = total.saturating_sub(protected_ro);
    let max_rw_limit = max_dual_rw_segments(total);
    let rw_bounded = if rw_room < max_rw_limit {
        rw_room
    } else {
        max_rw_limit
    };
    let rw_cap = if rw_bounded > min_rw {
        rw_bounded
    } else {
        min_rw
    };
    let rw_floor = if rw_cap > 0 && min_rw == 0 { 1 } else { min_rw };
    let rw_wanted = if desired_rw > rw_floor {
        desired_rw
    } else {
        rw_floor
    };
    let rw_target = if rw_wanted < rw_cap {
        rw_wanted
    } else {
        rw_cap
    };
    (total.saturating_sub(rw_target), rw_target)
}

/// Computes the maximum number of leading `ImmutableArena` (`column = 0`) segments `Arena::open`
/// may map during initial split, preserving exact physical budget room (`count - rw_n`) for
/// `MutableArena` (`initial_rw_segments`) when explicit, or conserving all `existing_ro` shared
/// predecessor segments via [`dual_segment_budget`] when `initial_rw_segments` is `None`.
pub(super) fn dual_ro_create_cap(
    protection: ArenaProtection,
    count: u32,
    requested_total: u32,
    existing_ro: u32,
) -> u32 {
    match (protection.mode, protection.initial_rw_segments) {
        (WriteProtection::Always, Some(rw_n)) => count.saturating_sub(rw_n),
        (WriteProtection::Always, None) => {
            let min_rw = u32::from(requested_total > 0);
            let desired_rw = protection.rw_warm_segments.unwrap_or(min_rw);
            dual_segment_budget(requested_total, existing_ro, min_rw, desired_rw).0
        }
        (WriteProtection::Off, _) => count,
    }
}

/// Takes the arena of `parts` segments of units of `unit_bytes` and chunked `step_layout` of step
/// pages, keyed by `epoch`, the rank's own, on `device`, which `peers` address, from `owner`,
/// honoring `protection` (`"always"` or `"off"`).
pub(super) fn split(
    background: &Background,
    (parts, unit_bytes, step_layout, epoch): (&[PlaneSegment], u64, &StepLayout, u64),
    protection: ArenaProtection,
    guard_bytes: u64,
    (device, peers, spare): (DeviceId, &[DeviceId], usize),
    owner: &dyn ExclusiveStorage,
) -> Result<Split> {
    let count = parts.len();
    let region_bytes: u64 = parts
        .iter()
        .map(|part| u64::from(part.segment.units) * unit_bytes)
        .sum();

    let requested_total = parts.iter().filter(|p| p.create).count() as u32;
    let existing_ro = parts.iter().filter(|p| p.existing).count() as u32;
    let ro_create_cap = dual_ro_create_cap(protection, count as u32, requested_total, existing_ro);

    let mut segment_parts: Vec<SegmentPart> = Vec::new();
    let rw_start_index;

    let defer_shared_part = |part: &PlaneSegment, index: usize| {
        protection
            .defer_shared_prefix
            .is_some_and(|keep| part.segment.epoch != epoch && (index as u32) >= keep)
    };

    match protection.mode {
        WriteProtection::Always => {
            // [ImmutableArena (N DualReadOnly, retained) | GuardPage (Guard) | MutableArena (N ReadWrite, local)]
            for (i, part) in parts.iter().enumerate() {
                segment_parts.push(SegmentPart {
                    length: (u64::from(part.segment.units) * unit_bytes) as usize,
                    column: 0,
                    segment: part.segment,
                    create: part.create
                        && (i as u32) < ro_create_cap
                        && !defer_shared_part(part, i),
                    kind: SegmentKind::DualReadOnly,
                    local: false,
                });
            }
            segment_parts.push(SegmentPart {
                length: guard_bytes as usize,
                column: 2,
                segment: CacheSegment {
                    epoch,
                    ordinal: 0,
                    units: 0,
                },
                create: false,
                kind: SegmentKind::Guard,
                local: true,
            });
            rw_start_index = segment_parts.len();
            for (i, part) in parts.iter().enumerate() {
                // MutableArena segments are retained at the Storage Server under this epoch's own
                // key (`column = 3`, own `epoch`, monotonic ordinal `i`) so TransferServer handoff
                // imports read/write `kv_rw` spans directly and give-back drops all keys in one
                // `retain` RPC. Keeping `create: false` prevents hard-fault relaunches from ever
                // re-importing a crashed process's `MutableArena` (`take_parts` purges any stale
                // column-3 storages of this epoch before fresh `restore_segments` allocation
                // below), and sizing after `ro_held` ensures `ro_held + rw_held <= initial_total`.
                segment_parts.push(SegmentPart {
                    length: (u64::from(part.segment.units) * unit_bytes) as usize,
                    column: 3,
                    segment: CacheSegment {
                        epoch,
                        ordinal: i as u32,
                        units: part.segment.units,
                    },
                    create: false,
                    kind: SegmentKind::ReadWrite,
                    local: false,
                });
            }
        }
        WriteProtection::Off => {
            rw_start_index = 0;
            for (i, part) in parts.iter().enumerate() {
                segment_parts.push(SegmentPart {
                    length: (u64::from(part.segment.units) * unit_bytes) as usize,
                    column: 0,
                    segment: part.segment,
                    create: part.create && !defer_shared_part(part, i),
                    kind: SegmentKind::ReadWrite,
                    local: false,
                });
            }
        }
    }

    // Step pages: epoch-private `column = 1` chunk-of-slots-major VMM segments (`local: true`),
    // never mapped by any other epoch or exported to TransferServer. Full VA is reserved up front
    // so `spares[field, slot, spare]` offsets and CUDA Graph pointers never change, while only
    // `initial_chunks` leading chunks are backed at `Arena::open`.
    let step_part_start = segment_parts.len();
    let step_chunk_count = step_layout.chunk_lengths.len();
    let initial_step_chunks = step_layout
        .initial_chunks
        .map_or(step_chunk_count, |n| n.min(step_chunk_count));
    for (chunk_idx, &chunk_len) in step_layout.chunk_lengths.iter().enumerate() {
        segment_parts.push(SegmentPart {
            length: chunk_len as usize,
            column: 1,
            segment: CacheSegment {
                epoch,
                ordinal: chunk_idx as u32,
                units: 1,
            },
            create: chunk_idx < initial_step_chunks,
            kind: SegmentKind::ReadWrite,
            local: true,
        });
    }

    let spares = match spare {
        0 => Vec::new(),
        length => vec![length; SPARES],
    };
    let config = SegmentedConfig {
        name: ARENA,
        device,
        parts: &segment_parts,
        access: peers,
        spares: &spares,
    };
    // Request exact reclaim for all physical allocations `Arena::open` is about to make across
    // EVERY write-protection mode (`Off`, `Trial`, `Always`): own-epoch retained parts (such as
    // `step_pages` — up to multi-GB at 128K context — or cross-layout segments) plus local
    // `MutableArena` segments in `"always"` mode (recurrent `spares` are VA-only reservations with
    // zero initial physical backing) BEFORE `owner.segmented(&config)` maps any predecessor
    // segments, so the predecessor frees the full exact deficit from unshared tail segments before
    // any segment enters `epochs = [predecessor, successor]`.
    {
        let rw_bytes: u64 = if protection.mode == WriteProtection::Always {
            let planned_rw = match protection.initial_rw_segments {
                Some(rw_n) => rw_n.min(count as u32) as usize,
                None => {
                    let planned_ro = ro_create_cap.min(requested_total);
                    requested_total.saturating_sub(planned_ro) as usize
                }
            };
            segment_parts[rw_start_index..rw_start_index + planned_rw]
                .iter()
                .map(|p| p.length as u64)
                .sum()
        } else {
            0
        };
        // Only count physical allocations this `Arena::open` will actually create: initially
        // mapped `column == 1` step-page chunks (`create == true`) plus `column == 0` segments
        // newly minted by this open (`!existing`). Segments already present in the Storage Server
        // table (`existing == true`) are zero-copy imported even on same-epoch rollback where
        // `part.segment.epoch == epoch`.
        let own_created_bytes = pre_reclaim_created_bytes(parts, &segment_parts);
        let needed_bytes = rw_bytes.saturating_add(own_created_bytes);
        if needed_bytes > 0 {
            owner.pre_reclaim(device, needed_bytes)?;
        }
    }
    let (storage, mut made) = owner.segmented(background, &config)?;

    // In `"always"` mode, count mapped `ImmutableArena` segments (zero-copy imported on hard-fault
    // respawn or newly created on fresh start), then allocate `MutableArena` locally for the
    // remaining physical budget (`ro_held + rw_held <= initial_total`, zero HBM overshoot).
    let (dual_ro_held, dual_rw_target) = if protection.mode == WriteProtection::Always {
        let mut ro_held = count as u32;
        for seg in 0..count {
            if !storage.segment_mapped(seg)? {
                ro_held = seg as u32;
                break;
            }
        }
        for seg in ro_held as usize..count {
            if storage.segment_mapped(seg)? {
                return Err(Error::Invalid(format!(
                    "ImmutableArena segment {seg} is mapped past ro_held {ro_held}"
                )));
            }
        }
        let rw_target = match protection.initial_rw_segments {
            Some(rw_n) => rw_n.min((count as u32).saturating_sub(ro_held)),
            None => {
                let physical_target = requested_total.max(ro_held).min(count as u32);
                physical_target.saturating_sub(ro_held)
            }
        };
        let rw_indices: Vec<usize> = (0..rw_target as usize)
            .map(|i| rw_start_index + i)
            .collect();
        if !rw_indices.is_empty() {
            owner.restore_segments(background, &config, &storage, &rw_indices)?;
            for &idx in &rw_indices {
                if let Some(flag) = made.get_mut(idx) {
                    *flag = true;
                }
            }
        }
        (Some(ro_held), rw_target)
    } else {
        (None, 0)
    };

    // Every retained segment's run, mapped or given back: a segment created again later keeps its
    // key, so the runs of the segments held at any time are the first ones (`Arena::runs_of`).
    let mut runs = Vec::with_capacity(count);
    let mut keyed = true;
    let mut runs_rw = Vec::with_capacity(if dual_ro_held.is_some() { count } else { 0 });
    let mut keyed_rw = dual_ro_held.is_some();
    let mut created = Vec::new();
    let mut first = 0;
    let mut first_rw = 0;
    let mut offset = 0;
    for (index, part) in segment_parts.iter().enumerate() {
        if index < count {
            match owner.segment_key(&config, index)? {
                Some((key, gpu)) => runs.push(CachePlaneRun {
                    field: format!("{ARENA}/0"),
                    key,
                    gpu,
                    first,
                    count: part.segment.units,
                    offset: 0,
                    bytes: unit_bytes,
                }),
                None => keyed = false,
            }
            first += part.segment.units;
        } else if dual_ro_held.is_some()
            && index >= rw_start_index
            && index < rw_start_index + count
        {
            match owner.segment_key(&config, index)? {
                Some((key, gpu)) => runs_rw.push(CachePlaneRun {
                    field: format!("{ARENA}/0"),
                    key,
                    gpu,
                    first: first_rw,
                    count: part.segment.units,
                    offset: 0,
                    bytes: unit_bytes,
                }),
                None => keyed_rw = false,
            }
            first_rw += part.segment.units;
        }
        if made.get(index).copied().unwrap_or(false) {
            created.push((
                offset,
                part.length as u64,
                part.kind == SegmentKind::DualReadOnly,
            ));
        }
        offset += part.length as u64;
    }

    if !keyed {
        runs.clear();
    }
    if !keyed_rw {
        runs_rw.clear();
    }

    let all_ro_segments: Vec<CacheSegment> = parts.iter().map(|part| part.segment).collect();
    let dual = if let Some(ro_held) = dual_ro_held {
        let total_segs = count as u32;
        let (_, rw_warm_segments) =
            dual_segment_budget(total_segs, 0, 0, protection.rw_warm_segments.unwrap_or(0));
        let mut shell = DualShell {
            pool: DualPool::new(count),
            mut_va_start: region_bytes + guard_bytes,
            meta: HashMap::new(),
            next_handle_id: 1,
            rw_warm_segments,
            rw_demand_segments: 0,
        };
        for (i, &seg) in all_ro_segments.iter().enumerate().take(ro_held as usize) {
            let handle = shell.alloc_handle(Subregion::Immutable, seg, i, runs.get(i).cloned());
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle,
            });
            let _ = shell.pool.next();
        }
        for (i, &ro_seg) in all_ro_segments
            .iter()
            .enumerate()
            .take(dual_rw_target as usize)
        {
            let seg = CacheSegment {
                epoch,
                ordinal: i as u32,
                units: ro_seg.units,
            };
            let handle = shell.alloc_handle(
                Subregion::Mutable,
                seg,
                rw_start_index + i,
                runs_rw.get(i).cloned(),
            );
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle,
            });
            let _ = shell.pool.next();
        }
        Some(shell)
    } else {
        None
    };

    let released_from = if let Some(dual) = &dual {
        dual.pool.total_held() as u32
    } else {
        let mut released_from = count as u32;
        for segment in 0..count {
            if !storage.segment_mapped(segment)? {
                released_from = segment as u32;
                break;
            }
        }
        for segment in released_from as usize..count {
            if storage.segment_mapped(segment)? {
                return Err(Error::Invalid(format!(
                    "segment {segment} of the arena is mapped while it is given back from segment \
                     {released_from}"
                )));
            }
        }
        released_from
    };

    // Chunks map and release on their own, so the arena reopens with whichever of them the
    // storage still maps.
    let mut mapped_step_chunks = Vec::new();
    for chunk_idx in 0..step_chunk_count {
        if storage.segment_mapped(step_part_start + chunk_idx)? {
            mapped_step_chunks.push(chunk_idx);
        }
    }

    let segments = Segments {
        segments: all_ro_segments,
        own_epoch: epoch,
        range: SegmentRange::new(count as u32, released_from),
        parts: segment_parts,
        spares,
        dual,
    };
    Ok((
        storage,
        Some(segments),
        runs,
        runs_rw,
        created,
        (step_part_start, mapped_step_chunks),
    ))
}

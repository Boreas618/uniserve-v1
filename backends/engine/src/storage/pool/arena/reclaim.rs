//! Subregion segment detach, reconciliation, restore preparation, and restore commit for
//! [`Arena`].

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use hlse_core::dual_pool::{
    DetachRequest, DualPoolInput, DualPoolOutput, DualPoolRule, SegmentRangeInput, Subregion,
};
use hlse_core::machine::Machine;

use super::split::{
    CommittedSubregionRelease, ExtentWait, PlannedSubregionRelease, ReleaseMode, RestoreKind,
    RestoreMode, SegmentTarget, SplitRelease, SplitRestore,
};
use super::{Arena, first_unit_of};
use crate::error::{Error, Result};
use crate::storage::exclusive::CacheSegment;

/// The error of a `Detach` the dual pool refused with `rule`. A refusal because the peer
/// subregion still maps the subregion's handles is typed ([`Error::PeerBorrowed`]): the pool
/// answers it under the cache's lock, so it is the authoritative statement that the segments
/// are in use now, whatever a caller read of the layout before.
fn detach_refused(rule: DualPoolRule, message: String) -> Error {
    match rule {
        DualPoolRule::BorrowedByPeer => Error::PeerBorrowed(message),
        _ => Error::Invalid(message),
    }
}

impl Arena {
    /// Phase 1 (under brief `Mutex<KvStorage>`): read-only pre-checks EVERY requested subregion
    /// in `subregions` BEFORE mutating any extent or state, then shrinks the affected live
    /// [`Extent`]s without yet committing `DualPoolInput::Detach` (serialized across callers by
    /// `Arena::vmm_gate`).
    ///
    /// Actual `DualPoolInput::Detach` commits ONLY in [`Self::commit_prepared_release_subregions`]
    /// AFTER real GPU event and launch-lease drains have been observed outside `Mutex<KvStorage>`.
    pub(crate) fn prepare_release_subregions(
        &mut self,
        subregions: &[Option<Subregion>],
        first: u32,
        bounded_mapped: u32,
    ) -> Result<Option<SplitRelease>> {
        if subregions.is_empty() {
            return Ok(None);
        }
        let units = self.units;
        let unit_bytes = self.unit_bytes;
        let Some(device) = &mut self.device else {
            return Err(Error::State(
                "the arena holds no device: it has no segment to give back",
            ));
        };
        let Some(segments) = &mut device.segments else {
            return Err(Error::Invalid(format!(
                "the arena of {units} units is not split into segments, which is what gives \
                 storage back"
            )));
        };

        let seg_list = &segments.segments;
        // Phase 1a: pure read-only pre-check across ALL requested subregions so a failure on the
        // second subregion NEVER leaves the first subregion mutated or half-detached.
        let mut planned: Vec<PlannedSubregionRelease> = Vec::with_capacity(subregions.len());
        if let Some(dual) = segments.dual.as_ref() {
            let mut reqs = Vec::with_capacity(subregions.len());
            for &subregion in subregions {
                let Some(sub) = subregion else {
                    return Err(Error::Invalid(format!(
                        "dual-arena release received non-dual subregion {subregion:?}"
                    )));
                };
                reqs.push(DetachRequest {
                    subregion: sub,
                    keep_owned: first as usize,
                    bounded_mapped: bounded_mapped as usize,
                    lease_drained: true,
                    publish_drained: true,
                });
            }
            let previews = dual.pool.preview_detach_sequence(&reqs).map_err(|rule| {
                detach_refused(
                    rule,
                    format!(
                        "DualPool refused Detach pre-check (keep_owned={first}, \
                         bounded_mapped={bounded_mapped}): {rule:?}"
                    ),
                )
            })?;
            for (subregion, preview) in subregions.iter().copied().zip(previews) {
                let Some(sub) = subregion else {
                    continue;
                };
                let (park_tail_count, released_segs) = match preview.output {
                    DualPoolOutput::Detached {
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_count,
                        ..
                    } => (
                        park_tail_count,
                        release_parked_indices.len() + release_mapped_count,
                    ),
                    other => {
                        return Err(Error::Invariant(format!(
                            "unexpected DualPool output for Detach pre-check: {other:?}"
                        )));
                    }
                };
                if released_segs == 0 && park_tail_count == 0 {
                    continue;
                }
                let mapped_after = preview.mapped_after as u32;
                let (held, wait_ro) = match sub {
                    Subregion::Immutable => (
                        u64::from(first_unit_of(seg_list, mapped_after)) * unit_bytes,
                        true,
                    ),
                    Subregion::Mutable => {
                        let rw_bytes =
                            u64::from(first_unit_of(seg_list, mapped_after)) * unit_bytes;
                        (dual.mut_va_start + rw_bytes, false)
                    }
                };
                planned.push(PlannedSubregionRelease {
                    subregion,
                    first,
                    bounded_mapped,
                    wait: ExtentWait {
                        extent: self.extent.clone(),
                        held,
                        wait_ro,
                    },
                });
            }
            if planned.is_empty() {
                return Ok(None);
            }
            // Phase 1b: all subregions passed read-only validation; shrink live extents so no new
            // launch leases the retiring tail while Phase 2 observes real drains. `DualPool` stays
            // untouched until Phase 2 stages and commits each subregion.
            for entry in &planned {
                if entry.wait.wait_ro {
                    self.extent.set_ro(entry.wait.held);
                } else {
                    self.extent.set(entry.wait.held);
                }
            }
        } else {
            let from = segments.range.mapped();
            if first >= from {
                tracing::info!(
                    first,
                    released_from = from,
                    "no segment is left to give back: these were given back already"
                );
                return Ok(None);
            }
            let held = u64::from(first_unit_of(seg_list, first)) * unit_bytes;
            self.extent.set(held);
            planned.push(PlannedSubregionRelease {
                subregion: subregions[0],
                first,
                bounded_mapped,
                wait: ExtentWait {
                    extent: self.extent.clone(),
                    held,
                    wait_ro: false,
                },
            });
        }

        Ok(Some(SplitRelease {
            planned,
            pending_work: Mutex::new(Vec::new()),
            in_flight_work: super::InFlightWork::default(),
            cancel: self.extent.cancel_arc(),
            rollback_cache: None,
            settled: AtomicBool::new(false),
        }))
    }

    /// Phase 2a (under brief `Mutex<KvStorage>`, AFTER GPU event and launch-lease drains finished
    /// and BEFORE any physical VMM mutation): previews `DualPoolInput::Detach` on a cloned
    /// [`DualPool`] with the ACTUAL measured `(lease_drained, publish_drained)` flags without
    /// mutating live `DualPool`, `meta`, or `released_from`.
    pub(crate) fn preview_prepared_release_subregions(
        &self,
        planned: &[PlannedSubregionRelease],
        publish_drained: bool,
    ) -> Result<Vec<CommittedSubregionRelease>> {
        let units = self.units;
        let Some(device) = &self.device else {
            return Err(Error::State(
                "the arena holds no device: it has no segment to give back",
            ));
        };
        let Some(segments) = &device.segments else {
            return Err(Error::Invalid(format!(
                "the arena of {units} units is not split into segments, which is what gives \
                 storage back"
            )));
        };

        let seg_list = &segments.segments;
        let mut previewed = Vec::with_capacity(planned.len());

        if let Some(dual) = &segments.dual {
            let mut reqs = Vec::with_capacity(planned.len());
            for entry in planned {
                let Some(sub) = entry.subregion else {
                    return Err(Error::Invalid(format!(
                        "dual-arena preview received non-dual subregion {:?}",
                        entry.subregion
                    )));
                };
                let lease_drained = if entry.wait.wait_ro {
                    entry.wait.extent.is_ro_returned(entry.wait.held)
                } else {
                    entry.wait.extent.is_returned(entry.wait.held)
                };
                reqs.push(DetachRequest {
                    subregion: sub,
                    keep_owned: entry.first as usize,
                    bounded_mapped: entry.bounded_mapped as usize,
                    lease_drained,
                    publish_drained,
                });
            }
            let previews = dual.pool.preview_detach_sequence(&reqs).map_err(|rule| {
                detach_refused(
                    rule,
                    format!(
                        "DualPool refused Detach preview (publish_drained={publish_drained}): \
                         {rule:?}"
                    ),
                )
            })?;
            for (entry, preview) in planned.iter().zip(previews) {
                let Some(sub) = entry.subregion else {
                    continue;
                };
                let (
                    park_tail_start,
                    park_tail_count,
                    release_parked_indices,
                    release_mapped_start,
                    release_mapped_count,
                ) = match preview.output {
                    DualPoolOutput::Detached {
                        park_tail_start,
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_start,
                        release_mapped_count,
                        ..
                    } => (
                        park_tail_start,
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_start,
                        release_mapped_count,
                    ),
                    other => {
                        return Err(Error::Invariant(format!(
                            "unexpected DualPool output for Detach preview: {other:?}"
                        )));
                    }
                };
                let actual_released_segs =
                    (release_parked_indices.len() + release_mapped_count) as u32;
                if actual_released_segs == 0 && park_tail_count == 0 {
                    continue;
                }
                let mut parked_key_parts = Vec::with_capacity(preview.released_parked_ids.len());
                for id in preview.released_parked_ids {
                    if let Some(meta) = dual.meta.get(&id) {
                        parked_key_parts.push(meta.1);
                    }
                }
                let mut mapped_segments = Vec::with_capacity(release_mapped_count);
                for (offset, id) in preview.released_mapped_ids.into_iter().enumerate() {
                    let part_index = dual.meta.get(&id).map(|meta| meta.1);
                    mapped_segments.push((release_mapped_start + offset, part_index));
                }
                let park_tail = (park_tail_count > 0).then_some((
                    park_tail_start,
                    park_tail_count,
                    sub == Subregion::Immutable,
                ));
                let seg_units = seg_list.first().map_or(0, |s| s.units);
                let released = actual_released_segs.saturating_mul(seg_units);
                previewed.push(CommittedSubregionRelease {
                    plan: entry.clone(),
                    publish_drained,
                    target: SegmentTarget {
                        device: device.device,
                        peers: device.peers.clone(),
                        parts: segments.parts.clone(),
                        storage: Arc::clone(&device.storage),
                    },
                    mode: ReleaseMode::Dual {
                        park_tail,
                        release_parked_indices,
                    },
                    mapped_segments,
                    parked_key_parts,
                    first: entry.first,
                    units: released,
                });
            }
            return Ok(previewed);
        }

        // Single-arena mode: verify real launch-lease drainage before returning preview.
        for entry in planned {
            if !entry.wait.extent.is_returned(entry.wait.held) {
                return Err(Error::Invalid(format!(
                    "single-arena detach observed live launch leases past byte {}",
                    entry.wait.held
                )));
            }
            let from = segments.range.mapped();
            if entry.first >= from {
                continue;
            }
            let mapped_segments: Vec<(usize, Option<usize>)> = (entry.first..from)
                .map(|index| (index as usize, Some(index as usize)))
                .collect();
            let released = first_unit_of(seg_list, from) - first_unit_of(seg_list, entry.first);
            previewed.push(CommittedSubregionRelease {
                plan: entry.clone(),
                publish_drained,
                target: SegmentTarget {
                    device: device.device,
                    peers: device.peers.clone(),
                    parts: segments.parts.clone(),
                    storage: Arc::clone(&device.storage),
                },
                mode: ReleaseMode::Single,
                mapped_segments,
                parked_key_parts: Vec::new(),
                first: entry.first,
                units: released,
            });
        }
        Ok(previewed)
    }

    /// Stages `DualPoolInput::BeginDetach` for one subregion right before out-of-lock physical VMM
    /// teardown begins so [`Self::commit_single_prepared_release`] commits in place and
    /// [`Self::reconcile_released`] reconciles in place on mid-VMM failure with zero snapshot
    /// cloning.
    pub(crate) fn begin_subregion_release_commit(
        &mut self,
        entry: &PlannedSubregionRelease,
        publish_drained: bool,
    ) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Err(Error::State(
                "the arena holds no device: it has no segment to give back",
            ));
        };
        let Some(segments) = &mut device.segments else {
            return Err(Error::Invalid(
                "cannot stage detach on an unsplit arena".into(),
            ));
        };
        let Some(dual) = &mut segments.dual else {
            return Ok(());
        };
        let Some(sub) = entry.subregion else {
            return Err(Error::Invalid(format!(
                "dual-arena detach stage received non-dual subregion {:?}",
                entry.subregion
            )));
        };
        let lease_drained = if entry.wait.wait_ro {
            entry.wait.extent.is_ro_returned(entry.wait.held)
        } else {
            entry.wait.extent.is_returned(entry.wait.held)
        };
        dual.pool.take(DualPoolInput::BeginDetach {
            subregion: sub,
            keep_owned: entry.first as usize,
            bounded_mapped: entry.bounded_mapped as usize,
            lease_drained,
            publish_drained,
        });
        match dual.pool.next() {
            Some(DualPoolOutput::Detached { .. }) => Ok(()),
            Some(DualPoolOutput::Refused { rule }) => Err(detach_refused(
                rule,
                format!(
                    "DualPool refused BeginDetach({sub:?}, keep_owned={}, bounded_mapped={}): \
                     {rule:?}",
                    entry.first, entry.bounded_mapped
                ),
            )),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for BeginDetach: {other:?}"
            ))),
        }
    }

    /// Phase 2b (under brief `Mutex<KvStorage>`, AFTER physical VMM teardown and Storage Server
    /// key drop for `entry` succeeded): commits [`DualPoolInput::CommitDetach`] (or
    /// `SegmentRangeInput::Release`) and prunes released handle metadata.
    pub(crate) fn commit_single_prepared_release(
        &mut self,
        entry: &PlannedSubregionRelease,
        _publish_drained: bool,
    ) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Err(Error::State(
                "the arena holds no device: it has no segment to give back",
            ));
        };
        let Some(segments) = &mut device.segments else {
            return Err(Error::Invalid(
                "cannot commit detach on an unsplit arena".into(),
            ));
        };

        if let Some(dual) = &mut segments.dual {
            let Some(sub) = entry.subregion else {
                return Err(Error::Invalid(format!(
                    "dual-arena commit received non-dual subregion {:?}",
                    entry.subregion
                )));
            };
            dual.pool.take(DualPoolInput::CommitDetach);
            match dual.pool.next() {
                Some(DualPoolOutput::Detached { .. }) => {}
                Some(DualPoolOutput::Refused { rule }) => {
                    return Err(detach_refused(
                        rule,
                        format!(
                            "DualPool refused CommitDetach({sub:?}, keep_owned={}, \
                             bounded_mapped={}): {rule:?}",
                            entry.first, entry.bounded_mapped
                        ),
                    ));
                }
                other => {
                    return Err(Error::Invariant(format!(
                        "unexpected DualPool output for CommitDetach: {other:?}"
                    )));
                }
            }
            dual.prune_unheld_meta();
            self.sync_extents();
            return Ok(());
        }

        segments
            .range
            .take(SegmentRangeInput::Release { first: entry.first });
        let _ = segments.range.next();
        self.sync_extents();
        Ok(())
    }

    /// Reconciles `DualPool` / `released_from` and live extents from ACTUAL observed `DualMapping`
    /// segment residency after a mid-VMM or Storage Server release failure, ensuring `DualPool`
    /// never diverges from hardware mappings.
    pub(crate) fn reconcile_released(&mut self) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };
        let Some(segments) = &mut device.segments else {
            return Ok(());
        };

        if let Some(dual) = &mut segments.dual {
            let cap = dual.pool.capacity();
            let rw_start = dual.pool.rw_start_index();
            let mut ro_held = 0usize;
            for seg in 0..cap {
                if !device.storage.segment_mapped(seg)? {
                    break;
                }
                ro_held = seg + 1;
            }
            let mut rw_held = 0usize;
            for seg in 0..cap {
                if !device.storage.segment_mapped(rw_start + seg)? {
                    break;
                }
                rw_held = seg + 1;
            }
            let parked_count = device.storage.parked_count();
            dual.reconcile_from_observed(ro_held, rw_held, parked_count);
            self.sync_extents();
            return Ok(());
        }

        let mut held = 0;
        for segment in 0..segments.count() {
            if !device.storage.segment_mapped(segment as usize)? {
                break;
            }
            held = segment + 1;
        }
        segments
            .range
            .take(SegmentRangeInput::Reconcile { observed: held });
        let _ = segments.range.next();
        self.sync_extents();
        Ok(())
    }

    /// Cancels a prepared (uncommitted) release, aborting any staged [`DualPool`] detach and
    /// restoring live extents to match the untouched [`DualPool`] / [`SegmentRange`] state.
    pub(crate) fn cancel_prepared_release(&mut self) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
            && let Some(dual) = segments.dual.as_mut()
            && dual.pool.detaching().is_some()
        {
            dual.pool.take(DualPoolInput::CancelDetach);
            let _ = dual.pool.next();
        }
        self.sync_extents();
    }

    /// Ensures no staged detach remains after physical VMM teardown finishes following a committed
    /// release.
    pub(crate) fn finish_release_vmm(&mut self) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
            && let Some(dual) = segments.dual.as_mut()
            && dual.pool.detaching().is_some()
        {
            dual.pool.take(DualPoolInput::CancelDetach);
            let _ = dual.pool.next();
        }
    }

    /// The given-back segments of `subregion` to create again, those before segment `to` (up to
    /// the subregion's physical share for `None`), for the caller to create or import outside the
    /// cache's lock and the worker thread, then [`Self::commit_restore_subregion`].
    ///
    /// When `kind == RestoreKind::Create`, the planned `indices` in the returned
    /// [`SplitRestore`]'s cloned `parts` are tagged with `segments.own_epoch` so fresh
    /// `Allocate`/`Put` calls never collide with a still-retained predecessor exclusive tensor
    /// (and rollback releases the newly created own-epoch handles without mutating `self` on
    /// failure). When `kind == RestoreKind::Import`, the planned `parts` keep their predecessor
    /// segment epochs so `take_parts` maps the predecessor's existing tensors zero-copy.
    pub(crate) fn prepare_restore_subregion(
        &self,
        subregion: Option<Subregion>,
        to: Option<u32>,
        kind: RestoreKind,
    ) -> Result<Option<SplitRestore>> {
        let device = self.device()?;
        let Some(segments) = device.segments.as_ref() else {
            return Err(Error::Invalid(format!(
                "the arena of {} units is not split into segments, which is what gives storage \
                 back",
                self.units
            )));
        };

        let (from, count, indices, vmm_slots, first, bytes, mode) =
            match (&segments.dual, subregion) {
                (Some(dual), Some(sub)) => {
                    let owned = dual.pool.owned_count(sub) as u32;
                    let table_len = dual.table_target_len(sub);
                    let capacity = dual.pool.capacity();
                    let room = match to {
                        // Explicit subregion target (e.g., epoch-private `kv_rw` growth under shared
                        // `kv_ro`): bounded by `DualPool`'s per-subregion VA ceiling (`capacity`) and
                        // combined `2 * capacity` slot ceiling.
                        Some(_) => capacity.saturating_sub(dual.pool.owned_count(sub)).min(
                            capacity
                                .saturating_mul(2)
                                .saturating_sub(dual.pool.total_held()),
                        ) as u32,
                        // Implicit restore to table budget (`to == None`): preserve single-session
                        // physical conservation `ro + rw + free <= capacity`.
                        None => capacity.saturating_sub(dual.pool.total_held()) as u32,
                    };
                    let target = to.map_or(table_len, |t| t.min(owned.saturating_add(room)));
                    if target <= owned || room == 0 {
                        return Ok(None);
                    }
                    let wanted = (target - owned).min(room);
                    let (indices, park) = dual.plan_restore_parts(sub, wanted);
                    let add = indices.len() as u32;
                    if add == 0 {
                        return Ok(None);
                    }
                    let target = owned + add;
                    let (mapped, base_idx, base_va, dual_ro) = match sub {
                        Subregion::Immutable => (dual.pool.ro_held() as u32, 0usize, 0u64, true),
                        Subregion::Mutable => (
                            dual.pool.rw_held() as u32,
                            dual.pool.rw_start_index(),
                            dual.mut_va_start,
                            false,
                        ),
                    };
                    // Every segment mapped by `SplitRestore::run` MUST stage into an unmapped
                    // `DualVmm` virtual slot in `[base_idx + mapped, base_idx + capacity)` — never an
                    // already-mapped slot `< mapped` even when `plan_restore_parts` wrapped around to
                    // reuse a free lower `part_index` for parked allocation.
                    let vmm_slots: Vec<usize> = (mapped..mapped + add)
                        .map(|slot| base_idx + slot as usize)
                        .collect();
                    let (first, bytes) = if park.is_none() {
                        let start_slot = mapped;
                        let end_slot = start_slot + add;
                        let first =
                            base_va + u64::from(segments.first_unit(start_slot)) * self.unit_bytes;
                        let bytes = u64::from(segments.first_unit(end_slot)) * self.unit_bytes
                            - u64::from(segments.first_unit(start_slot)) * self.unit_bytes;
                        (first, bytes)
                    } else {
                        (0, 0)
                    };
                    (
                        owned,
                        target,
                        indices,
                        vmm_slots,
                        first,
                        bytes,
                        RestoreMode::Dual {
                            immutable: dual_ro,
                            park_into_free: park,
                        },
                    )
                }
                _ => {
                    let from = segments.range.mapped();
                    let count = to.map_or(segments.count(), |to| to.min(segments.count()));
                    if count <= from {
                        return Ok(None);
                    }
                    let first = u64::from(segments.first_unit(from)) * self.unit_bytes;
                    let bytes = u64::from(segments.first_unit(count)) * self.unit_bytes - first;
                    let indices: Vec<usize> = (from..count).map(|index| index as usize).collect();
                    let vmm_slots = indices.clone();
                    (
                        from,
                        count,
                        indices,
                        vmm_slots,
                        first,
                        bytes,
                        RestoreMode::Single,
                    )
                }
            };

        let mut parts = segments.parts.clone();
        if kind == RestoreKind::Create {
            let ordinals = segments.plan_create_ordinals(&indices)?;
            for (&part_idx, ordinal) in indices.iter().zip(ordinals) {
                let part = parts.get_mut(part_idx).ok_or_else(|| {
                    Error::Invariant(format!(
                        "planned restore part index {part_idx} exceeds part table length {}",
                        segments.parts.len()
                    ))
                })?;
                part.segment.epoch = segments.own_epoch;
                part.segment.ordinal = ordinal;
            }
        }

        Ok(Some(SplitRestore {
            target: SegmentTarget {
                device: device.device,
                peers: device.peers.clone(),
                parts,
                storage: Arc::clone(&device.storage),
            },
            mode,
            kind,
            indices,
            vmm_slots,
            from,
            count,
            range: (first, bytes),
        }))
    }

    /// Records the segments restored by [`SplitRestore`] into [`DualPool`] (or single-arena
    /// `released_from`): the extent grows only once they are mapped again.
    ///
    /// When `kind == RestoreKind::Create`, updates the committed segment metadata (`dual.meta`,
    /// `segments.parts`, `segments.segments`, and `device.runs` keys when supplied) to the
    /// collision-free `(own_epoch, ordinal)` allocated by [`Segments::plan_create_ordinals`] only
    /// after [`DualPool`]/[`SegmentRange`] accepts the commit so subsequent grants, placements,
    /// and releases match the own-epoch tensors actually allocated on the Storage Server. When
    /// `kind == RestoreKind::Import`, preserves each imported segment's predecessor `(epoch,
    /// ordinal)`.
    ///
    /// Fails cleanly without mutating [`DualPool`] or `meta` whenever any restored `slot` lacks
    /// authoritative segment metadata (never clamping indices or fabricating `1` unit) or
    /// [`DualPool`] refuses `AllocateParked`/`Restore`.
    pub(crate) fn commit_restore_subregion(
        &mut self,
        subregion: Option<Subregion>,
        held: u32,
        parked: Option<bool>,
        part_indices: Option<&[usize]>,
        restored_keys: Option<&[Option<super::SegmentKey>]>,
        kind: RestoreKind,
    ) -> Result<()> {
        struct RetaggedPart {
            part_idx: usize,
            seg_slot: Option<usize>,
            ordinal: u32,
            run_key: Option<super::SegmentKey>,
        }

        let Some(device) = self.device.as_mut() else {
            return Err(Error::State(
                "cannot commit restored segments on an arena with no device",
            ));
        };
        let Some(segments) = device.segments.as_mut() else {
            return Err(Error::Invalid(
                "cannot commit restored segments on an unsplit arena".into(),
            ));
        };

        let own_epoch = segments.own_epoch;
        let parts_len = segments.parts.len();
        let mut retagged_parts: Vec<RetaggedPart> = Vec::new();
        match (segments.dual.as_ref(), subregion) {
            (Some(dual), Some(sub)) => {
                let owned = dual.pool.owned_count(sub) as u32;
                let mapped_before = match sub {
                    Subregion::Immutable => dual.pool.ro_held(),
                    Subregion::Mutable => dual.pool.rw_held(),
                };
                let base_idx = match sub {
                    Subregion::Immutable => 0usize,
                    Subregion::Mutable => dual.pool.rw_start_index(),
                };
                let add = held.saturating_sub(owned) as usize;
                if add > 0 {
                    let resolved: Vec<usize> = match part_indices {
                        Some(indices) => {
                            if indices.len() < add {
                                return Err(Error::Invariant(format!(
                                    "commit_restore_subregion({sub:?}) needed {add} part indices \
                                     but received only {}",
                                    indices.len()
                                )));
                            }
                            indices[..add].to_vec()
                        }
                        None => {
                            let start_slot = mapped_before.max(owned as usize);
                            (0..add).map(|k| base_idx + start_slot + k).collect()
                        }
                    };
                    // Compute collision-free `own_epoch` ordinals BEFORE mutating `dual.meta` or
                    // stepping `DualPool` so the pre-commit state matches
                    // `prepare_restore_subregion` identically.
                    let create_ordinals = if kind == RestoreKind::Create {
                        Some(segments.plan_create_ordinals(&resolved)?)
                    } else {
                        None
                    };
                    let all_ro = &segments.segments;
                    // Validate every restored slot's segment metadata BEFORE allocating handles
                    // or stepping `DualPool`.
                    let mut validated = Vec::with_capacity(resolved.len());
                    for (pos, part_index) in resolved.into_iter().enumerate() {
                        if part_index >= parts_len {
                            return Err(Error::Invariant(format!(
                                "restored part index {part_index} exceeds part table length \
                                 {parts_len}"
                            )));
                        }
                        let slot = part_index.checked_sub(base_idx).ok_or_else(|| {
                            Error::Invariant(format!(
                                "restored part index {part_index} precedes {sub:?} base {base_idx}"
                            ))
                        })?;
                        let base_seg = all_ro.get(slot).copied().ok_or_else(|| {
                            Error::Invariant(format!(
                                "missing cache segment metadata for restored {sub:?} slot {slot} \
                                 (segment table length {})",
                                all_ro.len()
                            ))
                        })?;
                        let new_key =
                            restored_keys.and_then(|keys| keys.get(pos).copied().flatten());
                        let (seg, run) = match sub {
                            Subregion::Immutable => {
                                let (seg, mut run) = if let Some(ordinals) = &create_ordinals {
                                    (
                                        CacheSegment {
                                            epoch: own_epoch,
                                            ordinal: ordinals[pos],
                                            units: base_seg.units,
                                        },
                                        device.runs.get(slot).cloned(),
                                    )
                                } else {
                                    (base_seg, device.runs.get(slot).cloned())
                                };
                                if kind == RestoreKind::Create
                                    && let Some((key, gpu)) = new_key
                                    && let Some(run) = run.as_mut()
                                {
                                    run.key = key;
                                    run.gpu = gpu;
                                }
                                (seg, run)
                            }
                            Subregion::Mutable => (
                                CacheSegment {
                                    epoch: own_epoch,
                                    ordinal: u32::try_from(slot).map_err(|_| {
                                        Error::Invariant(format!(
                                            "restored Mutable slot {slot} exceeds u32"
                                        ))
                                    })?,
                                    units: base_seg.units,
                                },
                                device.runs_rw.get(slot).cloned(),
                            ),
                        };
                        if let Some(ordinals) = &create_ordinals {
                            let seg_slot = matches!(sub, Subregion::Immutable).then_some(slot);
                            let run_key = matches!(sub, Subregion::Immutable)
                                .then_some(new_key)
                                .flatten();
                            retagged_parts.push(RetaggedPart {
                                part_idx: part_index,
                                seg_slot,
                                ordinal: ordinals[pos],
                                run_key,
                            });
                        }
                        validated.push((part_index, seg, run));
                    }

                    let Some(dual) = segments.dual.as_mut() else {
                        return Err(Error::Invariant(
                            "dual pool missing during restore commit".into(),
                        ));
                    };
                    if parked.is_some() {
                        if !dual.pool.can_allocate_parked(sub, validated.len()) {
                            return Err(Error::Invariant(format!(
                                "DualPool cannot allocate {} parked handles for {sub:?} \
                                 (owned={}, total_held={}, capacity={}, detaching={})",
                                validated.len(),
                                dual.pool.owned_count(sub),
                                dual.pool.total_held(),
                                dual.pool.capacity(),
                                dual.pool.detaching().is_some()
                            )));
                        }
                    } else if dual.pool.pending().is_some() || dual.pool.detaching().is_some() {
                        return Err(Error::Invariant(format!(
                            "DualPool cannot restore {sub:?} while retire/detach is active"
                        )));
                    }

                    let pre_meta = dual.meta.clone();
                    let pre_next_id = dual.next_handle_id;

                    let commit_res: Result<()> = (|| {
                        let mut handles = Vec::with_capacity(validated.len());
                        for (part_index, seg, run) in validated {
                            handles.push(dual.alloc_handle(sub, seg, part_index, run));
                        }
                        if let Some(front) = parked {
                            let ordered: Vec<_> = if front {
                                handles.into_iter().rev().collect()
                            } else {
                                handles
                            };
                            for handle in ordered {
                                dual.pool
                                    .take(DualPoolInput::AllocateParked { handle, front });
                                match dual.pool.next() {
                                    Some(DualPoolOutput::Parked { .. }) => {}
                                    Some(DualPoolOutput::Refused { rule }) => {
                                        return Err(Error::Invariant(format!(
                                            "DualPool refused AllocateParked({sub:?}, front={front}): \
                                             {rule:?}"
                                        )));
                                    }
                                    other => {
                                        return Err(Error::Invariant(format!(
                                            "unexpected DualPool output for AllocateParked({sub:?}): \
                                             {other:?}"
                                        )));
                                    }
                                }
                            }
                        } else {
                            dual.pool.take(DualPoolInput::Restore {
                                subregion: sub,
                                handles,
                            });
                            match dual.pool.next() {
                                Some(DualPoolOutput::Restored { .. }) => {}
                                Some(DualPoolOutput::Refused { rule }) => {
                                    return Err(Error::Invariant(format!(
                                        "DualPool refused Restore({sub:?}): {rule:?}"
                                    )));
                                }
                                other => {
                                    return Err(Error::Invariant(format!(
                                        "unexpected DualPool output for Restore({sub:?}): {other:?}"
                                    )));
                                }
                            }
                        }
                        Ok(())
                    })();

                    if let Err(error) = commit_res {
                        dual.meta = pre_meta;
                        dual.next_handle_id = pre_next_id;
                        return Err(error);
                    }
                }
            }
            (Some(_), None) => {
                return Err(Error::Invalid(format!(
                    "dual-arena commit_restore received non-dual subregion {subregion:?}"
                )));
            }
            (None, _) => {
                if held > segments.count() {
                    return Err(Error::Invariant(format!(
                        "single-arena commit_restore held {held} exceeds segment count {}",
                        segments.count()
                    )));
                }
                if (held as usize) > parts_len {
                    return Err(Error::Invariant(format!(
                        "single-arena commit_restore held {held} exceeds part table length \
                         {parts_len}"
                    )));
                }
                let prev_mapped = segments.range.mapped();
                if kind == RestoreKind::Create && held > prev_mapped {
                    let resolved: Vec<usize> = ((prev_mapped as usize)..(held as usize)).collect();
                    let create_ordinals = segments.plan_create_ordinals(&resolved)?;
                    for (pos, (idx, ordinal)) in
                        resolved.into_iter().zip(create_ordinals).enumerate()
                    {
                        let run_key =
                            restored_keys.and_then(|keys| keys.get(pos).copied().flatten());
                        retagged_parts.push(RetaggedPart {
                            part_idx: idx,
                            seg_slot: Some(idx),
                            ordinal,
                            run_key,
                        });
                    }
                }
                segments
                    .range
                    .take(SegmentRangeInput::Restore { up_to: held });
                let _ = segments.range.next();
            }
        }
        for RetaggedPart {
            part_idx,
            seg_slot,
            ordinal,
            run_key,
        } in retagged_parts
        {
            segments.parts[part_idx].segment.epoch = own_epoch;
            segments.parts[part_idx].segment.ordinal = ordinal;
            if let Some(slot) = seg_slot {
                segments.segments[slot].epoch = own_epoch;
                segments.segments[slot].ordinal = ordinal;
                if let Some((key, gpu)) = run_key
                    && let Some(run) = device.runs.get_mut(slot)
                {
                    run.key = key;
                    run.gpu = gpu;
                }
            }
        }
        self.sync_extents();
        Ok(())
    }
}

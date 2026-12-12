//! Subregion segment detach, reconciliation, restore preparation, and restore commit for
//! [`Arena`].

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use hlse_core::dual_pool::{DualPoolInput, DualPoolOutput, DualPoolRule, Subregion};
use hlse_core::machine::Machine;

use super::split::{
    CommittedSubregionRelease, ExtentWait, PlannedSubregionRelease, ReleaseMode, RestoreMode,
    SegmentTarget, SplitRelease, SplitRestore,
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
            let mut check_pool = dual.pool.clone();
            for &subregion in subregions {
                let Some(sub) = subregion else {
                    return Err(Error::Invalid(format!(
                        "dual-arena release received non-dual subregion {subregion:?}"
                    )));
                };
                let owned_before = check_pool.owned_count(sub) as u32;
                if first >= owned_before {
                    continue;
                }
                check_pool.take(DualPoolInput::Detach {
                    subregion: sub,
                    keep_owned: first as usize,
                    bounded_mapped: bounded_mapped as usize,
                    lease_drained: true,
                    publish_drained: true,
                });
                let (park_tail_count, released_segs) = match check_pool.next() {
                    Some(DualPoolOutput::Detached {
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_count,
                        ..
                    }) => (
                        park_tail_count,
                        release_parked_indices.len() + release_mapped_count,
                    ),
                    Some(DualPoolOutput::Refused { rule }) => {
                        return Err(detach_refused(
                            rule,
                            format!(
                                "DualPool refused Detach({sub:?}, keep_owned={first}, \
                                 bounded_mapped={bounded_mapped}): {rule:?}"
                            ),
                        ));
                    }
                    other => {
                        return Err(Error::Invariant(format!(
                            "unexpected DualPool output for Detach pre-check: {other:?}"
                        )));
                    }
                };
                if released_segs == 0 && park_tail_count == 0 {
                    continue;
                }
                let mapped_after = match sub {
                    Subregion::Immutable => check_pool.ro_held() as u32,
                    Subregion::Mutable => check_pool.rw_held() as u32,
                };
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
            // untouched until Phase 2 commits.
            for entry in &planned {
                if entry.wait.wait_ro {
                    self.extent.set_ro(entry.wait.held);
                } else {
                    self.extent.set(entry.wait.held);
                }
            }
        } else {
            let from = segments.released_from;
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
            let mut sim_pool = dual.pool.clone();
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
                let owned_before = sim_pool.owned_count(sub) as u32;
                if entry.first >= owned_before {
                    continue;
                }
                let pre_free_ids: Vec<u64> =
                    sim_pool.free_slots().iter().map(|h| h.handle_id).collect();
                let pre_mapped_ids: Vec<u64> = match sub {
                    Subregion::Immutable => {
                        sim_pool.ro_slots().iter().map(|h| h.handle_id).collect()
                    }
                    Subregion::Mutable => sim_pool.rw_slots().iter().map(|h| h.handle_id).collect(),
                };
                sim_pool.take(DualPoolInput::Detach {
                    subregion: sub,
                    keep_owned: entry.first as usize,
                    bounded_mapped: entry.bounded_mapped as usize,
                    lease_drained,
                    publish_drained,
                });
                let (
                    park_tail_start,
                    park_tail_count,
                    release_parked_indices,
                    release_mapped_start,
                    release_mapped_count,
                ) = match sim_pool.next() {
                    Some(DualPoolOutput::Detached {
                        park_tail_start,
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_start,
                        release_mapped_count,
                        ..
                    }) => (
                        park_tail_start,
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_start,
                        release_mapped_count,
                    ),
                    Some(DualPoolOutput::Refused { rule }) => {
                        return Err(detach_refused(
                            rule,
                            format!(
                                "DualPool refused Detach({sub:?}, keep_owned={}, \
                                 bounded_mapped={}, lease_drained={lease_drained}, \
                                 publish_drained={publish_drained}): {rule:?}",
                                entry.first, entry.bounded_mapped
                            ),
                        ));
                    }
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
                let mapped_after = match sub {
                    Subregion::Immutable => sim_pool.ro_held(),
                    Subregion::Mutable => sim_pool.rw_held(),
                };
                let mut parked_key_parts = Vec::with_capacity(release_parked_indices.len());
                for &fi in &release_parked_indices {
                    if let Some(&id) = pre_free_ids.get(fi)
                        && let Some(meta) = dual.meta.get(&id)
                    {
                        parked_key_parts.push(meta.1);
                    }
                }
                let mut mapped_segments = Vec::with_capacity(release_mapped_count);
                for offset in 0..release_mapped_count {
                    let part_index = pre_mapped_ids
                        .get(mapped_after + offset)
                        .and_then(|id| dual.meta.get(id))
                        .map(|meta| meta.1);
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
            let from = segments.released_from;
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

    /// Captures the exact `(pre_pool, post_pool, pre_meta)` snapshot for one subregion right
    /// before out-of-lock physical VMM teardown begins so [`Self::reconcile_released`] can
    /// rebuild `DualPool` accurately from observed `DualMapping` residency on mid-VMM failure.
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
                "cannot snapshot detach on an unsplit arena".into(),
            ));
        };
        let Some(dual) = &mut segments.dual else {
            return Ok(());
        };
        let Some(sub) = entry.subregion else {
            return Err(Error::Invalid(format!(
                "dual-arena detach snapshot received non-dual subregion {:?}",
                entry.subregion
            )));
        };
        let lease_drained = if entry.wait.wait_ro {
            entry.wait.extent.is_ro_returned(entry.wait.held)
        } else {
            entry.wait.extent.is_returned(entry.wait.held)
        };
        let mut post_pool = dual.pool.clone();
        post_pool.take(DualPoolInput::Detach {
            subregion: sub,
            keep_owned: entry.first as usize,
            bounded_mapped: entry.bounded_mapped as usize,
            lease_drained,
            publish_drained,
        });
        match post_pool.next() {
            Some(DualPoolOutput::Detached { .. }) => {
                dual.pre_detach = Some((dual.pool.clone(), post_pool, dual.meta.clone()));
                Ok(())
            }
            Some(DualPoolOutput::Refused { rule }) => Err(detach_refused(
                rule,
                format!(
                    "DualPool refused Detach({sub:?}, keep_owned={}, bounded_mapped={}): {rule:?}",
                    entry.first, entry.bounded_mapped
                ),
            )),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for Detach snapshot: {other:?}"
            ))),
        }
    }

    /// Phase 2b (under brief `Mutex<KvStorage>`, AFTER physical VMM teardown and Storage Server
    /// key drop for `entry` succeeded): commits `DualPoolInput::Detach` (or `released_from`) and
    /// clears `pre_detach`.
    pub(crate) fn commit_single_prepared_release(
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
            let lease_drained = if entry.wait.wait_ro {
                entry.wait.extent.is_ro_returned(entry.wait.held)
            } else {
                entry.wait.extent.is_returned(entry.wait.held)
            };
            let prev_ids: Vec<u64> = dual
                .pool
                .ro_slots()
                .iter()
                .chain(dual.pool.rw_slots())
                .chain(dual.pool.free_slots())
                .map(|h| h.handle_id)
                .collect();
            dual.pool.take(DualPoolInput::Detach {
                subregion: sub,
                keep_owned: entry.first as usize,
                bounded_mapped: entry.bounded_mapped as usize,
                lease_drained,
                publish_drained,
            });
            match dual.pool.next() {
                Some(DualPoolOutput::Detached { .. }) => {}
                Some(DualPoolOutput::Refused { rule }) => {
                    return Err(detach_refused(
                        rule,
                        format!(
                            "DualPool refused Detach commit ({sub:?}, keep_owned={}, \
                             bounded_mapped={}): {rule:?}",
                            entry.first, entry.bounded_mapped
                        ),
                    ));
                }
                other => {
                    return Err(Error::Invariant(format!(
                        "unexpected DualPool output for Detach commit: {other:?}"
                    )));
                }
            }
            for id in prev_ids {
                let still_held = dual
                    .pool
                    .ro_slots()
                    .iter()
                    .chain(dual.pool.rw_slots())
                    .chain(dual.pool.free_slots())
                    .any(|h| h.handle_id == id);
                if !still_held {
                    dual.meta.remove(&id);
                }
            }
            dual.pre_detach = None;
            self.sync_extents();
            return Ok(());
        }

        if entry.first < segments.released_from {
            segments.released_from = entry.first;
        }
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
        segments.released_from = held;
        self.sync_extents();
        Ok(())
    }

    /// Cancels a prepared (uncommitted) release, clearing `pre_detach` and restoring live extents
    /// to match the untouched [`DualPool`] / `released_from` state.
    pub(crate) fn cancel_prepared_release(&mut self) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
            && let Some(dual) = segments.dual.as_mut()
        {
            dual.pre_detach = None;
        }
        self.sync_extents();
    }

    /// Clears `pre_detach` after physical VMM teardown finishes following a committed release.
    pub(crate) fn finish_release_vmm(&mut self) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
            && let Some(dual) = segments.dual.as_mut()
        {
            dual.pre_detach = None;
        }
    }

    /// The given-back segments of `subregion` to create again, those before segment `to` (up to
    /// the subregion's physical share for `None`), for the caller to create outside the cache's
    /// lock and the worker thread, then [`Self::commit_restore_subregion`].
    pub(crate) fn prepare_restore_subregion(
        &self,
        subregion: Option<Subregion>,
        to: Option<u32>,
    ) -> Result<Option<SplitRestore>> {
        let device = self.device()?;
        let Some(segments) = device.segments.as_ref() else {
            return Err(Error::Invalid(format!(
                "the arena of {} units is not split into segments, which is what gives storage \
                 back",
                self.units
            )));
        };

        let (from, count, indices, first, bytes, mode) = match (&segments.dual, subregion) {
            (Some(dual), Some(sub)) => {
                let owned = dual.pool.owned_count(sub) as u32;
                let table_len = dual.table_target_len(sub);
                let room = (dual.pool.capacity() - dual.pool.total_held()) as u32;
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
                let (mapped, base_va, dual_ro) = match sub {
                    Subregion::Immutable => (dual.pool.ro_held() as u32, 0u64, true),
                    Subregion::Mutable => (dual.pool.rw_held() as u32, dual.mut_va_start, false),
                };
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
                    first,
                    bytes,
                    RestoreMode::Dual {
                        immutable: dual_ro,
                        park_into_free: park,
                    },
                )
            }
            _ => {
                let from = segments.released_from;
                let count = to.map_or(segments.count(), |to| to.min(segments.count()));
                if count <= from {
                    return Ok(None);
                }
                let first = u64::from(segments.first_unit(from)) * self.unit_bytes;
                let bytes = u64::from(segments.first_unit(count)) * self.unit_bytes - first;
                let indices = (from..count).map(|index| index as usize).collect();
                (from, count, indices, first, bytes, RestoreMode::Single)
            }
        };

        Ok(Some(SplitRestore {
            target: SegmentTarget {
                device: device.device,
                peers: device.peers.clone(),
                parts: segments.parts.clone(),
                storage: Arc::clone(&device.storage),
            },
            mode,
            indices,
            from,
            count,
            range: (first, bytes),
        }))
    }

    /// Records the segments restored by [`SplitRestore`] into [`DualPool`] (or single-arena
    /// `released_from`): the extent grows only once they are mapped again.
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
    ) -> Result<()> {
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
        let all_ro = &segments.segments;
        match (&mut segments.dual, subregion) {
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
                    // Validate every restored slot's segment metadata BEFORE allocating handles
                    // or stepping `DualPool`.
                    let mut validated = Vec::with_capacity(resolved.len());
                    for part_index in resolved {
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
                        let (seg, run) = match sub {
                            Subregion::Immutable => (base_seg, device.runs.get(slot).cloned()),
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
                        validated.push((part_index, seg, run));
                    }

                    let pre_pool = dual.pool.clone();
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
                        dual.pool = pre_pool;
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
                segments.released_from = held;
            }
        }
        self.sync_extents();
        Ok(())
    }
}

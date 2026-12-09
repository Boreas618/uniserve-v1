//! Subregion segment detach, reconciliation, restore preparation, and restore commit for
//! [`Arena`].

use std::sync::{Arc, Mutex};

use hlse_core::dual_pool::{DualPoolInput, DualPoolOutput, Subregion};
use hlse_core::machine::Machine;

use super::dual::{DetachSnapshot, DualShell};
use super::split::{
    ExtentWait, ReleaseMode, RestoreMode, SegmentTarget, SplitRelease, SplitRestore,
};
use super::{Arena, ArenaSubregion, first_unit_of};
use crate::error::{Error, Result};
use crate::storage::exclusive::CacheSegment;

impl Arena {
    /// Marks the segments from `first` on of `subregion` as given back (enforcing that `subregion`
    /// has already been bounded in the scheduler down to `bounded_mapped` mapped segments) and
    /// returns the unmap and Storage-Server release work, for the caller to run off the worker
    /// thread and outside the cache's lock.
    pub(crate) fn detach_release_subregion(
        &mut self,
        subregion: ArenaSubregion,
        first: u32,
        bounded_mapped: u32,
    ) -> Result<Option<SplitRelease>> {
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

        let own_epoch = segments.own_epoch;
        let seg_list = &segments.segments;
        let (mapped_segments, parked_key_parts, mode, released, held, wait_ro) =
            match (&mut segments.dual, DualShell::subregion_of(subregion)) {
                (Some(dual), Some(sub)) => {
                    if dual.vmm_in_flight {
                        return Err(Error::State(
                            "another dual-arena VMM operation is already in flight",
                        ));
                    }
                    let owned_before = dual.pool.owned_count(sub) as u32;
                    if first >= owned_before {
                        return Ok(None);
                    }
                    // Snapshot handle vectors and metadata before detach so we can both resolve every
                    // released Storage Server `part_index` and faithfully reconcile surviving
                    // `(ro_slots, rw_slots, free_slots, meta)` if `SplitRelease::run` fails mid-way.
                    let pre_ro = dual.pool.ro_slots().to_vec();
                    let pre_rw = dual.pool.rw_slots().to_vec();
                    let pre_free = dual.pool.free_slots().to_vec();
                    let pre_meta = dual.meta.clone();
                    let pre_free_ids: Vec<u64> = pre_free.iter().map(|h| h.handle_id).collect();
                    let pre_mapped_ids: Vec<u64> = match sub {
                        Subregion::Immutable => pre_ro.iter().map(|h| h.handle_id).collect(),
                        Subregion::Mutable => pre_rw.iter().map(|h| h.handle_id).collect(),
                    };
                    let prev_ids: Vec<u64> = pre_ro
                        .iter()
                        .chain(&pre_rw)
                        .chain(&pre_free)
                        .map(|h| h.handle_id)
                        .collect();

                    dual.pool.take(DualPoolInput::Detach {
                        subregion: sub,
                        keep_owned: first as usize,
                        bounded_mapped: bounded_mapped as usize,
                        lease_drained: true,
                        publish_drained: true,
                    });
                    let (
                        park_tail_start,
                        park_tail_count,
                        release_parked_indices,
                        release_mapped_start,
                        release_mapped_count,
                    ) = match dual.pool.next() {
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
                            return Err(Error::Invalid(format!(
                                "DualPool refused Detach({sub:?}, keep_owned={first}, \
                             bounded_mapped={bounded_mapped}): {rule:?}"
                            )));
                        }
                        other => {
                            return Err(Error::Invariant(format!(
                                "unexpected DualPool output for Detach: {other:?}"
                            )));
                        }
                    };
                    let actual_released_segs =
                        (release_parked_indices.len() + release_mapped_count) as u32;
                    if actual_released_segs == 0 && park_tail_count == 0 {
                        return Ok(None);
                    }
                    let mapped_after = match sub {
                        Subregion::Immutable => dual.pool.ro_held(),
                        Subregion::Mutable => dual.pool.rw_held(),
                    };
                    let mut parked_key_parts: Vec<usize> =
                        Vec::with_capacity(release_parked_indices.len());
                    for &fi in &release_parked_indices {
                        if let Some(&id) = pre_free_ids.get(fi)
                            && let Some(meta) = dual.meta.get(&id)
                        {
                            parked_key_parts.push(meta.part_index);
                        }
                    }
                    let mut mapped_segments: Vec<(usize, Option<usize>)> =
                        Vec::with_capacity(release_mapped_count);
                    for offset in 0..release_mapped_count {
                        let part_index = pre_mapped_ids
                            .get(mapped_after + offset)
                            .and_then(|id| dual.meta.get(id))
                            .map(|meta| meta.part_index);
                        mapped_segments.push((release_mapped_start + offset, part_index));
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
                    dual.last_detach = Some(DetachSnapshot {
                        subregion: sub,
                        pre_ro,
                        pre_rw,
                        pre_free,
                        post_step2_free: dual.pool.free_slots().to_vec(),
                        pre_meta,
                        release_parked_indices: release_parked_indices.clone(),
                        park_tail_count,
                    });
                    dual.sync_views(seg_list, own_epoch);
                    let park_tail = (park_tail_count > 0).then_some((
                        park_tail_start,
                        park_tail_count,
                        sub == Subregion::Immutable,
                    ));
                    let mapped_after_u32 = mapped_after as u32;
                    let seg_units = seg_list.first().map_or(0, |s| s.units);
                    let released = actual_released_segs.saturating_mul(seg_units);
                    let (held, wait_ro) = match sub {
                        Subregion::Immutable => {
                            let held =
                                u64::from(first_unit_of(seg_list, mapped_after_u32)) * unit_bytes;
                            self.extent.set_ro(held);
                            (held, true)
                        }
                        Subregion::Mutable => {
                            let rw_bytes =
                                u64::from(first_unit_of(seg_list, mapped_after_u32)) * unit_bytes;
                            let held = dual.mut_va_start + rw_bytes;
                            self.extent.set(held);
                            (held, false)
                        }
                    };
                    (
                        mapped_segments,
                        parked_key_parts,
                        ReleaseMode::Dual {
                            park_tail,
                            release_parked_indices,
                        },
                        released,
                        held,
                        wait_ro,
                    )
                }
                _ => {
                    let from = segments.released_from;
                    if first >= from {
                        tracing::info!(
                            first,
                            released_from = from,
                            "no segment is left to give back: these were given back already"
                        );
                        return Ok(None);
                    }
                    let mapped_segments: Vec<(usize, Option<usize>)> = (first..from)
                        .map(|index| (index as usize, Some(index as usize)))
                        .collect();
                    let released = first_unit_of(seg_list, from) - first_unit_of(seg_list, first);
                    segments.released_from = first;
                    // The extent shrinks before the segments are unmapped: every step issued from here
                    // on refuses an entry of them.
                    let held = u64::from(first_unit_of(seg_list, first)) * unit_bytes;
                    self.extent.set(held);
                    (
                        mapped_segments,
                        Vec::new(),
                        ReleaseMode::Single,
                        released,
                        held,
                        false,
                    )
                }
            };

        Ok(Some(SplitRelease {
            target: SegmentTarget {
                device: device.device,
                peers: device.peers.clone(),
                parts: segments.parts.clone(),
                storage: Arc::clone(&device.storage),
                dual: segments.dual_storage,
            },
            mode,
            mapped_segments,
            parked_key_parts,
            first,
            units: released,
            wait: ExtentWait {
                extent: self.extent.clone(),
                held,
                wait_ro,
            },
            pending_work: Mutex::new(Vec::new()),
        }))
    }

    /// Reconciles the segments given back with the storage's mapped segments after a failed
    /// [`SplitRelease::run`].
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
            dual.reconcile_from_observed(
                ro_held,
                rw_held,
                parked_count,
                &segments.segments,
                segments.own_epoch,
            );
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

    /// The given-back segments of `subregion` to create again, those before segment `to` (up to
    /// the subregion's physical share for `None`), for the caller to create outside the cache's
    /// lock and the worker thread, then [`Self::commit_restore_subregion`].
    pub(crate) fn prepare_restore_subregion(
        &self,
        subregion: ArenaSubregion,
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

        let (from, count, indices, first, bytes, mode) =
            match (&segments.dual, DualShell::subregion_of(subregion)) {
                (Some(dual), Some(sub)) => {
                    let owned = dual.pool.owned_count(sub) as u32;
                    let table_len = match sub {
                        Subregion::Immutable => dual.ro_table_segments.len() as u32,
                        Subregion::Mutable => dual.rw_table_segments.len() as u32,
                    };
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
                        Subregion::Mutable => {
                            (dual.pool.rw_held() as u32, dual.mut_va_start, false)
                        }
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
                dual: segments.dual_storage,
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
    /// When `part_indices` is `Some`, each newly created handle records the exact `part_index`
    /// (and matching segment metadata / Storage Server run) that [`SplitRestore`] published,
    /// keeping `DualShell::meta` aligned with Storage Server even when frontier migration pushed
    /// `mapped != owned` or skipped already-retained parked parts.
    pub(crate) fn commit_restore_subregion(
        &mut self,
        subregion: ArenaSubregion,
        held: u32,
        parked: Option<bool>,
        part_indices: Option<&[usize]>,
    ) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
        {
            let own_epoch = segments.own_epoch;
            let all_ro = &segments.segments;
            match (&mut segments.dual, DualShell::subregion_of(subregion)) {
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
                            Some(indices) => indices.iter().copied().take(add).collect(),
                            None => {
                                let start_slot = mapped_before.max(owned as usize);
                                (0..add).map(|k| base_idx + start_slot + k).collect()
                            }
                        };
                        let mut handles = Vec::with_capacity(resolved.len());
                        for part_index in resolved {
                            let slot = part_index.saturating_sub(base_idx);
                            let (seg, run) = match sub {
                                Subregion::Immutable => (
                                    all_ro[slot.min(all_ro.len().saturating_sub(1))],
                                    device.runs.get(slot).cloned(),
                                ),
                                Subregion::Mutable => (
                                    CacheSegment {
                                        epoch: own_epoch,
                                        ordinal: slot as u32,
                                        units: all_ro
                                            .get(slot)
                                            .or_else(|| all_ro.first())
                                            .map_or(1, |s| s.units),
                                    },
                                    device.runs_rw.get(slot).cloned(),
                                ),
                            };
                            handles.push(dual.alloc_handle(sub, seg, part_index, run));
                        }
                        if let Some(front) = parked {
                            // `AllocateParked { front: true }` inserts at `free_slots[0]`; push in
                            // reverse so each newly parked Immutable batch sits in ascending
                            // `handle_id` / Storage Server ordinal order (matching `ParkTail` and
                            // descending-ordinal `detach_parked_immutable`).
                            if front {
                                for handle in handles.into_iter().rev() {
                                    dual.pool
                                        .take(DualPoolInput::AllocateParked { handle, front });
                                    let _ = dual.pool.next();
                                }
                            } else {
                                for handle in handles {
                                    dual.pool
                                        .take(DualPoolInput::AllocateParked { handle, front });
                                    let _ = dual.pool.next();
                                }
                            }
                        } else {
                            dual.pool.take(DualPoolInput::Restore {
                                subregion: sub,
                                handles,
                            });
                            let _ = dual.pool.next();
                        }
                        dual.last_detach = None;
                        dual.sync_views(all_ro, own_epoch);
                    }
                }
                _ => {
                    segments.released_from = held;
                }
            }
        }
        self.sync_extents();
    }
}

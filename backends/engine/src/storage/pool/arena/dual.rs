//! Dual-arena (`ImmutableArena` / `MutableArena`) control shell and segmented release/restore
//! state transitions over the Verus-verified [`DualPool`] machine.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use hlse_core::dual_pool::{
    DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
    needs_publish_drain, owner_column, retire_source,
};
use hlse_core::machine::Machine;

use super::extent::Extent;
use super::split::max_dual_rw_segments;
use super::{Arena, first_unit_of};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{CachePlaneRun, CacheSegment};

/// Static Storage Server `(segment, part_index, run)` tuple per physical `SlotHandle::handle_id`.
pub(super) type HandleMeta = (CacheSegment, usize, Option<CachePlaneRun>);

/// Stateless execution shell over the Verus-verified [`DualPool`] machine inside a single
/// contiguous [`platform::DualMapping`] (`[ImmutableArena | GuardPage | MutableArena | StepPages]`).
pub(super) struct DualShell {
    /// Authoritative physical segment slot ownership, pending retire state, and free pool.
    pub(super) pool: DualPool,
    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes`).
    pub(super) mut_va_start: u64,
    /// Static Storage Server `(segment, part_index, run)` metadata per `SlotHandle::handle_id`.
    pub(super) meta: HashMap<u64, HandleMeta>,
    /// Monotonic handle identifier generator for newly seeded/restored physical handles.
    pub(super) next_handle_id: u64,
    /// Layout-derived steady working-set target (in segments) for `MutableArena` (`kv_rw`),
    /// bounded only by [`max_dual_rw_segments`] (leaving segment 0 for `ImmutableArena`'s
    /// padding-gather page). Steady growth funds `kv_rw` up to
    /// `rw_warm_segments.max(rw_demand_segments)` first and directs remaining GPU capacity into
    /// zero-copy shareable `ImmutableArena` (`kv_ro`).
    pub(super) rw_warm_segments: u32,
    /// Live demand floor (in segments) observed by the scheduler for `MutableArena` (`kv_rw`),
    /// allowing demand-driven `epoch::grow` to fund active `kv_rw` demand directly before filling
    /// `ImmutableArena` (`kv_ro`) without hard-coding a larger cold-start `kv_rw` budget.
    pub(super) rw_demand_segments: u32,
    /// Snapshot `(pre_pool, post_pool, pre_meta)` captured right before out-of-lock physical VMM
    /// detach execution so [`Self::reconcile_from_observed`] can reconstruct exact surviving
    /// mapped/parked handles and metadata if VMM teardown or Storage Server key release fails
    /// mid-way.
    pub(super) pre_detach: Option<(DualPool, DualPool, HashMap<u64, HandleMeta>)>,
}

impl DualShell {
    pub(super) fn alloc_handle(
        &mut self,
        owner: Subregion,
        segment: CacheSegment,
        part_index: usize,
        run: Option<CachePlaneRun>,
    ) -> SlotHandle {
        let handle_id = self.next_handle_id;
        self.next_handle_id += 1;
        self.meta.insert(handle_id, (segment, part_index, run));
        SlotHandle {
            handle_id,
            owner,
            column: owner_column(owner),
        }
    }

    /// Selects `part_index` values in `[base_idx + mapped, base_idx + capacity)` for restoring up
    /// to `add` physical segments owned by `sub`, skipping every `part_index` already retained by
    /// any live handle in `self.meta` (`ro_slots`, `rw_slots`, or `free_slots`) so Storage Server
    /// `put` never collides with an already-retained exclusive tensor (`ExclusivePutExists`).
    ///
    /// Returns `(indices, park_into_free)`: direct mapping (`park_into_free == None`) is chosen
    /// only when `sub` holds no foreign handles, `mapped == owned`, and every part in
    /// `[base_idx + mapped, base_idx + mapped + add)` is unretained; otherwise the restored
    /// handles are parked into `free_slots` (`Some(sub == Subregion::Immutable)`).
    pub(super) fn plan_restore_parts(
        &self,
        sub: Subregion,
        add: u32,
    ) -> (Vec<usize>, Option<bool>) {
        let owned = self.pool.owned_count(sub) as u32;
        let capacity = self.pool.capacity() as u32;
        let (mapped, base_idx, has_foreign, dual_ro) = match sub {
            Subregion::Immutable => (
                self.pool.ro_held() as u32,
                0usize,
                self.pool
                    .ro_slots()
                    .iter()
                    .any(|h| h.owner != Subregion::Immutable),
                true,
            ),
            Subregion::Mutable => (
                self.pool.rw_held() as u32,
                self.pool.rw_start_index(),
                self.pool
                    .rw_slots()
                    .iter()
                    .any(|h| h.owner != Subregion::Mutable),
                false,
            ),
        };
        let used_parts: HashSet<usize> = self.meta.values().map(|m| m.1).collect();
        let direct_end = mapped.saturating_add(add);
        let direct_ok = !has_foreign
            && mapped == owned
            && direct_end <= capacity
            && (mapped..direct_end).all(|slot| !used_parts.contains(&(base_idx + slot as usize)));
        if direct_ok {
            let indices = (mapped..direct_end)
                .map(|slot| base_idx + slot as usize)
                .collect();
            return (indices, None);
        }
        // Scan `[mapped..capacity)` first, then wrap around to `[0..mapped)` so arbitrary
        // `Rehome` ownership transfers that retain higher `part_index`es never starve lower free
        // `part_index`es when `total_held + add <= capacity`.
        let indices: Vec<usize> = (mapped..capacity)
            .chain(0..mapped)
            .map(|slot| base_idx + slot as usize)
            .filter(|part_index| !used_parts.contains(part_index))
            .take(add as usize)
            .collect();
        (indices, Some(dual_ro))
    }

    /// Computes the `CachePlaneRun` list for `sub` directly from [`DualPool`]'s authoritative
    /// slot vector and `self.meta` on demand.
    pub(super) fn runs_for(&self, sub: Subregion) -> Vec<CachePlaneRun> {
        let (slots, held) = match sub {
            Subregion::Immutable => (self.pool.ro_slots(), self.pool.ro_held()),
            Subregion::Mutable => (self.pool.rw_slots(), self.pool.rw_held()),
        };
        let mut runs = Vec::with_capacity(held);
        let mut first = 0_u32;
        for h in slots {
            if let Some((segment, _, run)) = self.meta.get(&h.handle_id) {
                if let Some(mut run) = run.clone() {
                    run.first = first;
                    run.count = segment.units;
                    runs.push(run);
                }
                first += segment.units;
            }
        }
        if runs.len() != held {
            runs.clear();
        }
        runs
    }

    /// Computes the conserved physical segment budget `(ro_target, rw_target)` directly from
    /// [`DualPool`] ownership and live `rw_warm_segments` / `rw_demand_segments` targets.
    fn table_targets(&self) -> (u32, u32) {
        // Physical conservation for `create_fitting` / `whole` / `fitting_segments`:
        // `rw_target + ro_target == pool.capacity() == N`, `rw_owned <= rw_target`, and
        // `ro_owned <= ro_target`. Budget `MutableArena` (`rw`) to its layout-derived working set
        // (`rw_warm_segments`) or live demand floor (`rw_demand_segments`) rather than rigidly
        // pinning 50% of large GPUs in non-shareable `kv_rw`; remaining capacity flows into
        // shareable `ImmutableArena` (`ro`).
        let total = self.pool.capacity() as u32;
        let ro_owned = self.pool.owned_count(Subregion::Immutable) as u32;
        let rw_owned = self.pool.owned_count(Subregion::Mutable) as u32;
        let warm_floor = self
            .rw_warm_segments
            .min(max_dual_rw_segments(total))
            .max(u32::from(total > 0));
        let rw_target = warm_floor
            .max(self.rw_demand_segments)
            .max(rw_owned)
            .min(total.saturating_sub(ro_owned));
        let ro_target = total.saturating_sub(rw_target);
        (ro_target, rw_target)
    }

    /// Target segment-table length for `sub` (conserving `ro + rw == capacity`).
    pub(super) fn table_target_len(&self, sub: Subregion) -> u32 {
        let (ro_target, rw_target) = self.table_targets();
        match sub {
            Subregion::Immutable => ro_target,
            Subregion::Mutable => rw_target,
        }
    }

    /// Computes the segment table for `sub` directly from [`DualPool`]'s authoritative slot pools
    /// on demand (conserving `ro.len() + rw.len() == pool.capacity()`).
    pub(super) fn table_segments_for(
        &self,
        sub: Subregion,
        all_ro: &[CacheSegment],
        own_epoch: u64,
    ) -> Vec<CacheSegment> {
        let (ro_target, rw_target) = self.table_targets();
        match sub {
            Subregion::Immutable => {
                let used_parts: HashSet<usize> = self.meta.values().map(|m| m.1).collect();
                // Rebuild `Immutable` table segments `[0..ro_owned]` across ALL three slot pools
                // (`ro_slots`, `free_slots`, and `rw_slots`) in strictly ascending `handle_id`
                // (chronological creation) order so `RoToRw` borrowing and
                // `AllocateParked(front=true)` never omit borrowed handles or reorder previously
                // granted Storage Server segment ordinals.
                let mut owned_ro: Vec<(u64, CacheSegment)> = self
                    .pool
                    .ro_slots()
                    .iter()
                    .chain(self.pool.free_slots())
                    .chain(self.pool.rw_slots())
                    .filter(|h| h.owner == Subregion::Immutable)
                    .filter_map(|h| self.meta.get(&h.handle_id).map(|m| (h.handle_id, m.0)))
                    .collect();
                owned_ro.sort_unstable_by_key(|&(id, _)| id);

                let mut out = Vec::with_capacity(ro_target as usize);
                for (_, seg) in owned_ro {
                    out.push(seg);
                }
                for (idx, &seg) in all_ro.iter().enumerate() {
                    if out.len() >= ro_target as usize {
                        break;
                    }
                    if !used_parts.contains(&idx) {
                        out.push(seg);
                    }
                }
                out
            }
            Subregion::Mutable => all_ro
                .iter()
                .take(rw_target as usize)
                .enumerate()
                .map(|(i, seg)| CacheSegment {
                    epoch: own_epoch,
                    ordinal: i as u32,
                    units: seg.units,
                })
                .collect(),
        }
    }

    /// Rebuilds `self.pool` and `self.meta` from the ACTUAL observed physical `DualMapping`
    /// segment counts `(ro_held, rw_held, parked_count)` after a partial out-of-lock VMM/RPC
    /// detach failure, preserving exact surviving handle ownership and Storage Server metadata.
    pub(super) fn reconcile_from_observed(
        &mut self,
        ro_held: usize,
        rw_held: usize,
        parked_count: usize,
    ) {
        let cap = self.pool.capacity();
        let (surviving_ro, surviving_rw, surviving_free, source_meta) =
            if let Some((pre_pool, post_pool, pre_meta)) = self.pre_detach.take() {
                let post_step2_free = post_pool.free_slots().to_vec();
                let post_step2_ids: HashSet<u64> =
                    post_step2_free.iter().map(|h| h.handle_id).collect();
                // Handles that remained in `free_slots` after Step 1 (parked release) and before
                // Step 2 (tail parking) are the pre-detach free handles that still exist in the
                // post-detach `free_slots`.
                let post_step1_free: Vec<SlotHandle> = pre_pool
                    .free_slots()
                    .iter()
                    .copied()
                    .filter(|h| post_step2_ids.contains(&h.handle_id))
                    .collect();
                let step1_removed = pre_pool
                    .free_slots()
                    .len()
                    .saturating_sub(post_step1_free.len());
                let park_tail_count = post_step2_free.len().saturating_sub(post_step1_free.len());
                let (sub_held, pre_sub_len) = if post_pool.ro_held() < pre_pool.ro_held() {
                    (ro_held, pre_pool.ro_held())
                } else {
                    (rw_held, pre_pool.rw_held())
                };
                let step2_done = park_tail_count > 0
                    && parked_count == post_step2_free.len()
                    && sub_held <= pre_sub_len.saturating_sub(park_tail_count);
                let step1_done = step1_removed > 0 && parked_count == post_step1_free.len();
                let free = if step2_done {
                    post_step2_free
                } else if step1_done {
                    post_step1_free
                } else if parked_count == pre_pool.free_slots().len() {
                    pre_pool.free_slots().to_vec()
                } else {
                    post_step2_free.into_iter().take(parked_count).collect()
                };
                let ro = pre_pool
                    .ro_slots()
                    .iter()
                    .take(ro_held)
                    .copied()
                    .collect::<Vec<_>>();
                let rw = pre_pool
                    .rw_slots()
                    .iter()
                    .take(rw_held)
                    .copied()
                    .collect::<Vec<_>>();
                (ro, rw, free, pre_meta)
            } else {
                let ro = self.pool.ro_slots().iter().take(ro_held).copied().collect();
                let rw = self.pool.rw_slots().iter().take(rw_held).copied().collect();
                let free = self
                    .pool
                    .free_slots()
                    .iter()
                    .take(parked_count)
                    .copied()
                    .collect();
                (ro, rw, free, std::mem::take(&mut self.meta))
            };

        let mut pool = DualPool::new(cap);
        let mut meta =
            HashMap::with_capacity(surviving_ro.len() + surviving_rw.len() + surviving_free.len());
        for handle in surviving_ro {
            if let Some(entry) = source_meta.get(&handle.handle_id) {
                meta.insert(handle.handle_id, entry.clone());
            }
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle,
            });
            let _ = pool.next();
        }
        for handle in surviving_rw {
            if let Some(entry) = source_meta.get(&handle.handle_id) {
                meta.insert(handle.handle_id, entry.clone());
            }
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle,
            });
            let _ = pool.next();
        }
        for handle in surviving_free {
            if let Some(entry) = source_meta.get(&handle.handle_id) {
                meta.insert(handle.handle_id, entry.clone());
            }
            pool.take(DualPoolInput::AllocateParked {
                handle,
                front: false,
            });
            let _ = pool.next();
        }
        self.pool = pool;
        self.meta = meta;
    }

    /// Previews the exact inverse of `ParkRange(target, count)` without owner-first reselection:
    /// selects the exact `count` handles just pushed to the front (`Immutable`) or back
    /// (`Mutable`, reversed) of `free_slots` so rollback restores bit-for-bit identical handle
    /// ownership and `peer_borrowed` counts across all hosts.
    pub(super) fn plan_unpark(
        &mut self,
        target: Subregion,
        count: u32,
    ) -> Result<Option<(Vec<usize>, DualPoolOutput)>> {
        let req = count as usize;
        if req == 0 {
            return Ok(None);
        }
        let free_len = self.pool.free_held();
        if free_len < req {
            return Err(Error::Invalid(format!(
                "DualPool cannot unpark {req} handles into {target:?}: only {free_len} parked"
            )));
        }
        let parked_indices: Vec<usize> = match target {
            // `Park(Immutable)` pops tail `ro_slots` and inserts at front with `reverse=true`,
            // placing `[ro[n-req], ..., ro[n-1]]` at `free_slots[0..req]` in forward order.
            Subregion::Immutable => (0..req).collect(),
            // `Park(Mutable)` pops tail `rw_slots` and appends to back with `reverse=true`,
            // placing `[rw[n-1], ..., rw[n-req]]` at `free_slots[free_len-req..free_len]`.
            Subregion::Mutable => ((free_len - req)..free_len).rev().collect(),
        };
        let dst_start = match target {
            Subregion::Immutable => self.pool.ro_held(),
            Subregion::Mutable => self.pool.rw_start_index() + self.pool.rw_held(),
        };
        Ok(Some((
            parked_indices.clone(),
            DualPoolOutput::MapFree {
                target,
                dst_start,
                count: req,
                parked_indices,
            },
        )))
    }

    /// Commits a completed [`Self::plan_unpark`] physical VMM remap onto `self.pool`, moving the
    /// exact `parked_indices` handles back onto `target`'s mapped tail while keeping all remaining
    /// `free_slots` and `meta` entries unchanged.
    pub(super) fn commit_unpark(
        &mut self,
        target: Subregion,
        parked_indices: &[usize],
    ) -> Result<u32> {
        let free = self.pool.free_slots();
        let mut selected = Vec::with_capacity(parked_indices.len());
        let mut taken = vec![false; free.len()];
        for &idx in parked_indices {
            let Some(&handle) = free.get(idx) else {
                return Err(Error::Invariant(format!(
                    "unpark index {idx} out of bounds for {} parked handles",
                    free.len()
                )));
            };
            if taken[idx] {
                return Err(Error::Invariant(format!(
                    "duplicate unpark parked index {idx}"
                )));
            }
            taken[idx] = true;
            selected.push(handle);
        }

        let mut ro_slots = self.pool.ro_slots().to_vec();
        let mut rw_slots = self.pool.rw_slots().to_vec();
        match target {
            Subregion::Immutable => ro_slots.extend(selected),
            Subregion::Mutable => rw_slots.extend(selected),
        }
        let remaining_free: Vec<SlotHandle> = free
            .iter()
            .enumerate()
            .filter_map(|(i, &h)| (!taken[i]).then_some(h))
            .collect();

        let cap = self.pool.capacity();
        let mut pool = DualPool::new(cap);
        for handle in ro_slots {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle,
            });
            let _ = pool.next();
        }
        for handle in rw_slots {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle,
            });
            let _ = pool.next();
        }
        for handle in remaining_free {
            pool.take(DualPoolInput::AllocateParked {
                handle,
                front: false,
            });
            let _ = pool.next();
        }
        self.pool = pool;
        Ok(parked_indices.len() as u32)
    }

    /// Previews a `DualPoolInput::MapFree` transition on a cloned [`DualPool`] without advancing
    /// `self.pool`'s live mapped extents, returning `(requested, DualPoolOutput::MapFree { .. })`
    /// while callers hold `Arena::vmm_gate` across the out-of-lock physical VMM remap.
    pub(super) fn plan_map_free(
        &mut self,
        target: Subregion,
        count: u32,
    ) -> Result<Option<(usize, DualPoolOutput)>> {
        let req = (count as usize).min(self.pool.free_held());
        if req == 0 {
            return Ok(None);
        }
        let mut preview = self.pool.clone();
        preview.take(DualPoolInput::MapFree { target, count: req });
        match preview.next() {
            Some(output @ DualPoolOutput::MapFree { .. }) => Ok(Some((req, output))),
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused MapFree({target:?}, {req}): {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for MapFree: {other:?}"
            ))),
        }
    }

    /// Commits a previously planned `MapFree` transition onto live `self.pool` after the physical
    /// VMM `map_parked_indices` call succeeded outside `Mutex<KvStorage>`.
    pub(super) fn commit_map_free(
        &mut self,
        target: Subregion,
        requested: usize,
        planned: &DualPoolOutput,
    ) -> Result<u32> {
        let DualPoolOutput::MapFree {
            dst_start: expected_dst,
            parked_indices: expected_parked,
            ..
        } = planned
        else {
            return Err(Error::Invariant(format!(
                "unexpected planned output for MapFree commit: {planned:?}"
            )));
        };
        self.pool.take(DualPoolInput::MapFree {
            target,
            count: requested,
        });
        match self.pool.next() {
            Some(DualPoolOutput::MapFree {
                dst_start,
                count: n,
                parked_indices,
                ..
            }) => {
                if dst_start != *expected_dst || parked_indices.as_slice() != expected_parked {
                    return Err(Error::Invariant(format!(
                        "DualPool MapFree commit diverged from prepared plan: expected \
                         dst={expected_dst} parked={expected_parked:?}, got dst={dst_start} \
                         parked={parked_indices:?}"
                    )));
                }
                Ok(n as u32)
            }
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused MapFree commit ({target:?}, {requested}): {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for MapFree commit: {other:?}"
            ))),
        }
    }

    /// Previews `DualPoolInput::Relocate { subregion, drained: true }` on a cloned [`DualPool`]
    /// without mutating live `self.pool` while physical VMM unmap/park + alias mapping runs
    /// outside `Mutex<KvStorage>`.
    pub(super) fn plan_relocate(&mut self, subregion: Subregion) -> Result<DualPoolOutput> {
        let mut preview = self.pool.clone();
        preview.take(DualPoolInput::Relocate {
            subregion,
            drained: true,
        });
        match preview.next() {
            Some(op @ DualPoolOutput::Relocated { .. }) => Ok(op),
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused Relocate({subregion:?}): {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for Relocate: {other:?}"
            ))),
        }
    }

    /// Commits a completed `Relocate` VMM remap onto live `self.pool`. Returns whether aliases
    /// remain mapped (requiring phase 2 repointing and phase 3 unaliasing).
    pub(super) fn commit_relocate(
        &mut self,
        subregion: Subregion,
        planned: &DualPoolOutput,
    ) -> Result<bool> {
        self.pool.take(DualPoolInput::Relocate {
            subregion,
            drained: true,
        });
        match self.pool.next() {
            Some(actual @ DualPoolOutput::Relocated { .. }) => {
                if actual != *planned {
                    return Err(Error::Invariant(format!(
                        "DualPool Relocate commit diverged from prepared plan: expected \
                         {planned:?}, got {actual:?}"
                    )));
                }
                Ok(!self.pool.aliases().is_empty())
            }
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused Relocate commit ({subregion:?}): {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for Relocate commit: {other:?}"
            ))),
        }
    }

    /// Previews `DualPoolInput::CompleteRetire` on a cloned [`DualPool`] without advancing live
    /// `self.pool` (keeping `pending().is_some()` and pre-remap extents intact while physical VMM
    /// unmap/remap runs under `Arena::vmm_gate` outside `Mutex<KvStorage>`).
    pub(super) fn plan_complete_retire(&mut self) -> Result<DualPoolOutput> {
        let mut preview = self.pool.clone();
        preview.take(DualPoolInput::CompleteRetire);
        match preview.next() {
            Some(
                op @ (DualPoolOutput::MoveRange { .. }
                | DualPoolOutput::ParkRange { .. }
                | DualPoolOutput::Unaliased { .. }),
            ) => Ok(op),
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused CompleteRetire: {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for CompleteRetire: {other:?}"
            ))),
        }
    }

    /// Commits `DualPoolInput::CompleteRetire` onto live `self.pool` after the physical VMM range
    /// move/park/unalias succeeded outside `Mutex<KvStorage>`.
    pub(super) fn commit_complete_retire(&mut self) -> Result<(u32, u32)> {
        self.pool.take(DualPoolInput::CompleteRetire);
        match self.pool.next() {
            Some(
                DualPoolOutput::MoveRange { .. }
                | DualPoolOutput::ParkRange { .. }
                | DualPoolOutput::Unaliased { .. },
            ) => {}
            Some(DualPoolOutput::Refused { rule }) => {
                return Err(Error::Invalid(format!(
                    "DualPool refused CompleteRetire commit: {rule:?}"
                )));
            }
            other => {
                return Err(Error::Invariant(format!(
                    "unexpected DualPool output for CompleteRetire commit: {other:?}"
                )));
            }
        }
        Ok((self.pool.ro_held() as u32, self.pool.rw_held() as u32))
    }

    /// Highest mapped slot count of `sub` including active relocation aliases.
    pub(super) fn mapped_slots_including_aliases(&self, sub: Subregion) -> usize {
        let held = match sub {
            Subregion::Immutable => self.pool.ro_held(),
            Subregion::Mutable => self.pool.rw_held(),
        };
        let Some(retire) = self.pool.pending() else {
            return held;
        };
        if retire.kind != RetireKind::Relocate(sub) {
            return held;
        }
        self.pool
            .aliases()
            .iter()
            .map(|&(src, _)| src + 1)
            .max()
            .map_or(held, |max_alias| held.max(max_alias))
    }
}

impl Arena {
    /// Dual-arena pool unit capacities `(ro_units, rw_units, free_units, seg_units)` read
    /// directly from [`DualPool`], or `None` outside `"always"` mode.
    pub(crate) fn dual_pool_units(&self) -> Option<(u32, u32, u32, u32)> {
        let segments = self.device.as_ref()?.segments.as_ref()?;
        let dual = segments.dual.as_ref()?;
        let seg_units = segments.segments.first().map_or(0, |s| s.units);
        let ro_units = (dual.pool.ro_held() as u32).saturating_mul(seg_units);
        let rw_units = (dual.pool.rw_held() as u32).saturating_mul(seg_units);
        let free_units = (dual.pool.free_held() as u32).saturating_mul(seg_units);
        Some((ro_units, rw_units, free_units, seg_units))
    }

    /// Authoritative [`DualPool`] ownership/mapping snapshot for `sub` (`peer_region` filled
    /// by the caller), or `None` outside `"always"` dual-arena mode.
    pub(crate) fn dual_layout(
        &self,
        sub: Subregion,
        peer_region: u8,
    ) -> Option<super::super::info::DualLayout> {
        let segments = self.device.as_ref()?.segments.as_ref()?;
        let dual = segments.dual.as_ref()?;
        let seg_units = segments.segments.first().map_or(0, |s| s.units);
        let (mapped, peer_mapped, peer_sub) = match sub {
            Subregion::Immutable => (
                dual.pool.ro_held() as u32,
                dual.pool.rw_held() as u32,
                Subregion::Mutable,
            ),
            Subregion::Mutable => (
                dual.pool.rw_held() as u32,
                dual.pool.ro_held() as u32,
                Subregion::Immutable,
            ),
        };
        let (borrowed_slots, aliases) = dual.pool.relocation_plan(peer_sub);
        let peer_borrowed_slots: Vec<u32> =
            borrowed_slots.into_iter().map(|slot| slot as u32).collect();
        let peer_relocation_aliases: Vec<(u32, u32)> = aliases
            .into_iter()
            .map(|(src, dst)| (src as u32, dst as u32))
            .collect();
        Some(super::super::info::DualLayout {
            peer_region,
            mapped,
            peer_mapped,
            peer_borrowed: dual.pool.borrowed_by_peer(sub) as u32,
            peer_borrowed_floor: dual.pool.peer_borrowed_floor(sub) as u32,
            peer_borrowed_slots,
            peer_relocation_aliases,
            parked_owned: dual.pool.parked_owned(sub) as u32,
            peer_parked_owned: dual.pool.parked_owned(peer_sub) as u32,
            borrowed_tail: dual.pool.borrowed_tail_count(sub) as u32,
            owned: dual.pool.owned_count(sub) as u32,
            seg_units,
        })
    }

    /// Plans cold-start / post-grow working-buffer pre-mapping counts `(want_rw, want_ro)` from
    /// [`DualPool`]'s free pool without running any CUDA VMM call: maps `Mutable`-owned parked
    /// handles into `Mutable` up to `rw_warm_segments` (plus any active `rw_demand_segments` or
    /// 1-segment floor), and only leading `Immutable`-owned (`column = 0`) parked handles into
    /// `Immutable`.
    pub(crate) fn plan_premap_initial_buffers(&self) -> (u32, u32) {
        let Some(segments) = self.device.as_ref().and_then(|d| d.segments.as_ref()) else {
            return (0, 0);
        };
        let Some(dual) = segments.dual.as_ref() else {
            return (0, 0);
        };
        let free = dual.pool.free_held() as u32;
        if free == 0 {
            return (0, 0);
        }
        let total = dual.pool.capacity() as u32;
        let rw_held = dual.pool.rw_held() as u32;
        let rw_parked_owned = dual.pool.parked_owned(Subregion::Mutable) as u32;
        let warm_target = dual
            .rw_warm_segments
            .min(max_dual_rw_segments(total))
            .max(u32::from(total > 0));
        let warm_rw_need = warm_target.saturating_sub(rw_held).min(rw_parked_owned);
        let demand_rw_need = u32::from(total > 0)
            .max(dual.rw_demand_segments)
            .saturating_sub(rw_held);
        let want_rw = warm_rw_need.max(demand_rw_need).min(free);
        let remaining = free.saturating_sub(want_rw);
        let ro_owned_front = dual
            .pool
            .free_slots()
            .iter()
            .take_while(|h| h.owner == Subregion::Immutable)
            .count() as u32;
        let want_ro = remaining.min(ro_owned_front);
        (want_rw, want_ro)
    }

    /// Phase 1 (under brief `Mutex<KvStorage>`): plans mapping up to `count` parked physical
    /// segments from [`DualPool`]'s free pool into `target` and returns `(storage, target,
    /// requested, DualPoolOutput::MapFree)` for out-of-lock execution.
    pub(crate) fn prepare_map_free(
        &mut self,
        target: Subregion,
        count: u32,
    ) -> Result<Option<crate::storage::pool::reclaim::DualRetirePlan>> {
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device: it has no free pool to map",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented"))?;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        let Some((requested, output)) = dual.plan_map_free(target, count)? else {
            return Ok(None);
        };
        Ok(Some((
            Arc::clone(&device.storage),
            target,
            requested,
            output,
        )))
    }

    /// Phase 2 (under brief `Mutex<KvStorage>`): commits a completed `MapFree` transition into
    /// [`DualPool`] and refreshes arena extents.
    pub(crate) fn commit_map_free(
        &mut self,
        target: Subregion,
        requested: usize,
        planned: &DualPoolOutput,
    ) -> Result<u32> {
        let mapped = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device: it has no free pool to commit",
            ))?;
            let segments = device
                .segments
                .as_mut()
                .ok_or(Error::State("dual arena must be segmented"))?;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual pool missing"))?;
            dual.commit_map_free(target, requested, planned)?
        };
        self.sync_extents();
        Ok(mapped)
    }

    /// Phase 1 (under brief `Mutex<KvStorage>`): prepares exact-handle unpark rollback of `count`
    /// just-parked tail segments back into `target` for out-of-lock `Storage::apply_dual_pool_output`.
    pub(crate) fn prepare_unpark(
        &mut self,
        target: Subregion,
        count: u32,
    ) -> Result<Option<crate::storage::pool::reclaim::DualUnparkPlan>> {
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device: it has no parked handles to unpark",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented"))?;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        let Some((indices, output)) = dual.plan_unpark(target, count)? else {
            return Ok(None);
        };
        Ok(Some((Arc::clone(&device.storage), target, indices, output)))
    }

    /// Phase 2 (under brief `Mutex<KvStorage>`): commits a completed exact-handle unpark
    /// transition into [`DualPool`] and refreshes arena extents.
    pub(crate) fn commit_unpark(
        &mut self,
        target: Subregion,
        parked_indices: &[usize],
    ) -> Result<u32> {
        let unparked = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device: it has no parked handles to commit",
            ))?;
            let segments = device
                .segments
                .as_mut()
                .ok_or(Error::State("dual arena must be segmented"))?;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual pool missing"))?;
            dual.commit_unpark(target, parked_indices)?
        };
        self.sync_extents();
        Ok(unparked)
    }
    /// Atomically transfers ownership of every peer-owned handle currently mapped inside
    /// `target` to `target` via [`DualPoolInput::Rehome`], driving `peer_borrowed(peer)` to
    /// `0` without moving any slot or VMM mapping. Returns the number of handles rehomed.
    pub(crate) fn rehome_dual(&mut self, target: Subregion) -> Result<u32> {
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device for dual-arena ownership transfer",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented to rehome"))?;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        dual.pool.take(DualPoolInput::Rehome { target });
        let rehomed = match dual.pool.next() {
            Some(DualPoolOutput::Rehomed { count, .. }) => count as u32,
            Some(DualPoolOutput::Refused { rule }) => {
                return Err(Error::Invalid(format!(
                    "DualPool refused Rehome({target:?}): {rule:?}"
                )));
            }
            other => {
                return Err(Error::Invariant(format!(
                    "unexpected DualPool output for Rehome: {other:?}"
                )));
            }
        };
        Ok(rehomed)
    }

    /// The live `MutableArena` (`kv_rw`) segment demand floor ([`Self::set_dual_rw_demand`]), or
    /// `None` outside dual-arena mode.
    pub(crate) fn dual_rw_demand(&self) -> Option<u32> {
        self.device
            .as_ref()
            .and_then(|d| d.segments.as_ref())
            .and_then(|s| s.dual.as_ref())
            .map(|dual| dual.rw_demand_segments)
    }

    /// Updates the scheduler-observed live `MutableArena` (`kv_rw`) segment demand floor so
    /// demand-driven `epoch::grow` funds active `kv_rw` demand directly before growing `kv_ro`.
    pub(crate) fn set_dual_rw_demand(&mut self, demand_segments: u32) {
        if let Some(dual) = self
            .device
            .as_mut()
            .and_then(|d| d.segments.as_mut())
            .and_then(|s| s.dual.as_mut())
        {
            dual.rw_demand_segments = demand_segments;
        }
    }

    /// Phase 1 (non-blocking) of a two-phase dual-arena park: asks [`DualPool`] to shrink
    /// `sub`'s live extent by `count` segments so subsequent launches never address the
    /// retiring tail before parking its handles into `free_slots`.
    pub(crate) fn begin_park_segments(&mut self, sub: Subregion, count: u32) -> Result<()> {
        if !self.is_dual() {
            return Err(Error::State(
                "parking dual segments requires write_protection = \"always\" mode",
            ));
        }
        let unit_bytes = self.unit_bytes;
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device: it has no physical segment to park",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented to park"))?;
        let seg_list = &segments.segments;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        dual.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(sub),
            count: count as usize,
        });
        match dual.pool.next() {
            Some(DualPoolOutput::ShrinkExtent { source, new_units }) => {
                let bytes = u64::from(first_unit_of(seg_list, new_units as u32)) * unit_bytes;
                match source {
                    Subregion::Immutable => self.extent.set_ro(bytes),
                    Subregion::Mutable => self.extent.set(dual.mut_va_start + bytes),
                }
                Ok(())
            }
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused BeginRetire(Park({sub:?}), {count}): {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for BeginRetire(Park): {other:?}"
            ))),
        }
    }

    /// Phase 1 (non-blocking) of a two-phase dual-arena frontier migration: asks [`DualPool`] to
    /// shrink the retiring subregion's live extent by `count` segments so subsequent launches
    /// never address the retiring tail.
    pub(crate) fn begin_migrate_segments(
        &mut self,
        direction: MigrateDir,
        count: u32,
    ) -> Result<()> {
        if !self.is_dual() {
            return Err(Error::State(
                "segment migration requires write_protection = \"always\" mode",
            ));
        }
        let unit_bytes = self.unit_bytes;
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device: it has no physical segment to migrate",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented to migrate"))?;
        let seg_list = &segments.segments;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        dual.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(direction),
            count: count as usize,
        });
        match dual.pool.next() {
            Some(DualPoolOutput::ShrinkExtent { source, new_units }) => {
                let bytes = u64::from(first_unit_of(seg_list, new_units as u32)) * unit_bytes;
                match source {
                    Subregion::Immutable => self.extent.set_ro(bytes),
                    Subregion::Mutable => self.extent.set(dual.mut_va_start + bytes),
                }
                Ok(())
            }
            Some(DualPoolOutput::Refused { rule }) => Err(Error::Invalid(format!(
                "DualPool refused BeginRetire({direction:?}, {count}): {rule:?}"
            ))),
            other => Err(Error::Invariant(format!(
                "unexpected DualPool output for BeginRetire: {other:?}"
            ))),
        }
    }

    /// Returns `(extent, target_bytes, wait_ro, needs_publish_drain)` for an active [`DualPool`]
    /// retire so callers can await GPU event completion and [`Extent`]'s condvar outside
    /// `Mutex<KvStorage>` with zero polling or `thread::sleep`.
    pub(crate) fn retire_drain_target(&self) -> Result<(Extent, u64, bool, bool)> {
        let unit_bytes = self.unit_bytes;
        let device = self.device.as_ref().ok_or(Error::State(
            "the arena holds no device for dual retire drain",
        ))?;
        let segments = device
            .segments
            .as_ref()
            .ok_or(Error::State("dual arena must be segmented"))?;
        let dual = segments
            .dual
            .as_ref()
            .ok_or(Error::State("dual pool missing"))?;
        let retire = dual
            .pool
            .pending()
            .ok_or(Error::State("no dual-arena retire is active"))?;
        let bytes = u64::from(first_unit_of(
            &segments.segments,
            retire.new_extent_units as u32,
        )) * unit_bytes;
        let (target_bytes, wait_ro) = match retire_source(retire.kind) {
            Subregion::Immutable => (bytes, true),
            Subregion::Mutable => (dual.mut_va_start + bytes, false),
        };
        Ok((
            self.extent.clone(),
            target_bytes,
            wait_ro,
            needs_publish_drain(retire.kind),
        ))
    }

    /// Observes drained [`Extent`] leases and publish work on an active [`DualPool`] retire,
    /// feeding [`DualPoolInput::ObserveLeaseDrain`] / [`DualPoolInput::ObservePublishDrain`] into
    /// [`DualPool`] and returning whether phase 2 (`prepare_complete_dual_retire`) may run.
    pub(crate) fn poll_retire_drained(&mut self, publish_drained: bool) -> Result<bool> {
        let unit_bytes = self.unit_bytes;
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device for dual retire drain",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented"))?;
        let seg_list = &segments.segments;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        let Some(retire) = dual.pool.pending() else {
            return Err(Error::State("no dual-arena retire is active"));
        };
        if !retire.lease_drained {
            let bytes =
                u64::from(first_unit_of(seg_list, retire.new_extent_units as u32)) * unit_bytes;
            let drained = match retire_source(retire.kind) {
                Subregion::Immutable => self.extent.is_ro_returned(bytes),
                Subregion::Mutable => self.extent.is_returned(dual.mut_va_start + bytes),
            };
            if drained {
                dual.pool.take(DualPoolInput::ObserveLeaseDrain);
                let _ = dual.pool.next();
            }
        }
        if publish_drained && needs_publish_drain(retire.kind) && !retire.publish_drained {
            dual.pool.take(DualPoolInput::ObservePublishDrain);
            let _ = dual.pool.next();
        }
        let updated = dual
            .pool
            .pending()
            .ok_or(Error::State("dual-arena retire vanished unexpectedly"))?;
        Ok(
            updated.lease_drained
                && (!needs_publish_drain(updated.kind) || updated.publish_drained),
        )
    }

    /// Phase 2a (under brief `Mutex<KvStorage>`): previews `DualPoolInput::CompleteRetire` and
    /// returns `(storage, DualPoolOutput)` so batched VMM `move_segments_range` / `park_range`
    /// executes outside `Mutex<KvStorage>`.
    pub(crate) fn prepare_complete_dual_retire(
        &mut self,
    ) -> Result<(Arc<Storage>, DualPoolOutput)> {
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device for dual retire completion",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented"))?;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        let op = dual.plan_complete_retire()?;
        Ok((Arc::clone(&device.storage), op))
    }

    /// Phase 2b (under brief `Mutex<KvStorage>`): commits a completed dual retire VMM remap into
    /// [`DualPool`] and refreshes arena extents.
    pub(crate) fn commit_dual_retire(&mut self) -> Result<(u32, u32)> {
        let (ro_held, rw_held) = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device for dual retire commit",
            ))?;
            let segments = device
                .segments
                .as_mut()
                .ok_or(Error::State("dual arena must be segmented"))?;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual pool missing"))?;
            dual.commit_complete_retire()?
        };
        self.sync_extents();
        Ok((ro_held, rw_held))
    }

    /// Convenience single-threaded retire completion for direct GPU unit tests.
    #[cfg(test)]
    pub(crate) fn complete_dual_retire(&mut self) -> Result<(u32, u32)> {
        let (storage, op) = self.prepare_complete_dual_retire()?;
        if let Err(error) = storage.apply_dual_pool_output(&op) {
            if !error.is_partial_unmap() {
                self.cancel_dual_retire();
            }
            return Err(error);
        }
        self.commit_dual_retire()
    }

    /// Phase 1a (under brief `Mutex<KvStorage>`): previews `DualPoolInput::Relocate` for
    /// `subregion` and returns `(storage, DualPoolOutput::Relocated)` for out-of-lock VMM
    /// execution.
    pub(crate) fn prepare_relocate(
        &mut self,
        subregion: Subregion,
    ) -> Result<(Arc<Storage>, DualPoolOutput)> {
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device for dual relocation",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented to relocate"))?;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        let op = dual.plan_relocate(subregion)?;
        Ok((Arc::clone(&device.storage), op))
    }

    /// Phase 1b (under brief `Mutex<KvStorage>`): commits a completed `Relocated` VMM operation
    /// into [`DualPool`]. Returns `true` when aliases remain mapped (phase 2 + phase 3 required)
    /// and refreshes extents (keeping alias addresses covered until phase 3 shrinks them).
    pub(crate) fn commit_relocate(
        &mut self,
        subregion: Subregion,
        planned: &DualPoolOutput,
    ) -> Result<bool> {
        let has_aliases = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device for dual relocation commit",
            ))?;
            let segments = device
                .segments
                .as_mut()
                .ok_or(Error::State("dual arena must be segmented to relocate"))?;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual pool missing"))?;
            dual.commit_relocate(subregion, planned)?
        };
        if has_aliases {
            match subregion {
                Subregion::Immutable => self.extent.set_ro(self.immutable_mapped_bytes()),
                Subregion::Mutable => {
                    let rw = self.mutable_mapped_bytes();
                    if rw > 0 {
                        self.extent.set(self.mut_va_start() + rw);
                    }
                }
            }
        } else {
            self.sync_extents();
        }
        Ok(has_aliases)
    }

    /// Phase 3a (under brief `Mutex<KvStorage>`): shrinks the relocating subregion's live
    /// [`Extent`] down to `new_extent_units` AFTER phase 2 drained every page above `L'`, so
    /// subsequent `Extent::is_returned` checks observe that every launch addressing the old alias
    /// slots has returned before `Unaliased` unmaps them.
    pub(crate) fn shrink_relocate_extent(&mut self) -> Result<()> {
        let unit_bytes = self.unit_bytes;
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device for dual relocation shrink",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented"))?;
        let seg_list = &segments.segments;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        let retire = dual
            .pool
            .pending()
            .ok_or(Error::State("no dual-arena relocation is active"))?;
        let RetireKind::Relocate(sub) = retire.kind else {
            return Err(Error::State("active dual-arena retire is not a relocation"));
        };
        let bytes = u64::from(first_unit_of(seg_list, retire.new_extent_units as u32)) * unit_bytes;
        match sub {
            Subregion::Immutable => self.extent.set_ro(bytes),
            Subregion::Mutable => self.extent.set(dual.mut_va_start + bytes),
        }
        Ok(())
    }

    /// Whether a page move `(from, to)` moves between two active VMM aliases of the same physical
    /// segment handle at the identical intra-segment offset (zero-copy repoint).
    pub(crate) fn is_alias_move(
        &self,
        from: &storage::runtime::Page,
        to: &storage::runtime::Page,
        arena_rw: Option<u32>,
        arena_ro: Option<u32>,
    ) -> bool {
        if !self.is_dual() || from.arena != to.arena || from.bytes != to.bytes || from.bytes == 0 {
            return false;
        }
        let sub = if arena_ro == Some(from.arena) {
            Subregion::Immutable
        } else if arena_rw.is_none() || arena_rw == Some(from.arena) {
            Subregion::Mutable
        } else {
            return false;
        };
        let Some(segments) = self.device.as_ref().and_then(|d| d.segments.as_ref()) else {
            return false;
        };
        let Some(dual) = segments.dual.as_ref() else {
            return false;
        };
        if !matches!(
            dual.pool.pending().map(|r| r.kind),
            Some(RetireKind::Relocate(active)) if active == sub
        ) {
            return false;
        }
        let unit_bytes = self.unit_bytes;
        let Some(from_end) = from.offset.checked_add(from.bytes) else {
            return false;
        };
        for &(src_slot, dst_slot) in dual.pool.aliases() {
            let src_start = u64::from(first_unit_of(&segments.segments, src_slot as u32))
                .saturating_mul(unit_bytes);
            let src_end = u64::from(first_unit_of(&segments.segments, (src_slot + 1) as u32))
                .saturating_mul(unit_bytes);
            let dst_start = u64::from(first_unit_of(&segments.segments, dst_slot as u32))
                .saturating_mul(unit_bytes);
            let shift = src_start.saturating_sub(dst_start);
            if from.offset >= src_start
                && from_end <= src_end
                && to.offset.saturating_add(shift) == from.offset
            {
                return true;
            }
        }
        false
    }

    /// Cancels an active two-phase [`DualPool`] retire before VMM commit and restores extents.
    /// A pending `RetireKind::Relocate` is never cancelled (aliases only complete via `Unaliased`).
    pub(crate) fn cancel_dual_retire(&mut self) {
        if let Some(dual) = self
            .device
            .as_mut()
            .and_then(|d| d.segments.as_mut())
            .and_then(|s| s.dual.as_mut())
            && let Some(retire) = dual.pool.pending()
        {
            if matches!(retire.kind, RetireKind::Relocate(_)) {
                return;
            }
            dual.pool.take(DualPoolInput::CancelRetire);
            let _ = dual.pool.next();
        }
        self.sync_extents();
    }

    /// Held segment counts `(ro_held, rw_held)` in `"always"` mode, or `None` in single-arena mode.
    pub(crate) fn dual_held_segments(&self) -> Option<(u32, u32)> {
        let dual = self.device.as_ref()?.segments.as_ref()?.dual.as_ref()?;
        Some((dual.pool.ro_held() as u32, dual.pool.rw_held() as u32))
    }

    /// Bytes currently mapped in `ImmutableArena` (`0` outside `"always"` mode).
    pub(crate) fn immutable_held_bytes(&self) -> u64 {
        if !self.is_dual() {
            return 0;
        }
        match self
            .device
            .as_ref()
            .and_then(|d| d.segments.as_ref())
            .and_then(|s| s.dual.as_ref().map(|dual| (s, dual)))
        {
            Some((segments, dual)) => {
                u64::from(segments.first_unit(dual.pool.ro_held() as u32)) * self.unit_bytes
            }
            None => self.region_bytes(),
        }
    }

    /// Bytes currently mapped in `MutableArena` (`0` outside `"always"` mode).
    pub(crate) fn mutable_held_bytes(&self) -> u64 {
        if !self.is_dual() {
            return 0;
        }
        match self
            .device
            .as_ref()
            .and_then(|d| d.segments.as_ref())
            .and_then(|s| s.dual.as_ref().map(|dual| (s, dual)))
        {
            Some((segments, dual)) => {
                u64::from(segments.first_unit(dual.pool.rw_held() as u32)) * self.unit_bytes
            }
            None => self.region_bytes(),
        }
    }

    /// Bytes mapped in `ImmutableArena` including any active relocation aliases (`0` outside
    /// `"always"` mode).
    pub(crate) fn immutable_mapped_bytes(&self) -> u64 {
        if !self.is_dual() {
            return 0;
        }
        match self
            .device
            .as_ref()
            .and_then(|d| d.segments.as_ref())
            .and_then(|s| s.dual.as_ref().map(|dual| (s, dual)))
        {
            Some((segments, dual)) => {
                let slots = dual.mapped_slots_including_aliases(Subregion::Immutable) as u32;
                u64::from(segments.first_unit(slots)) * self.unit_bytes
            }
            None => self.region_bytes(),
        }
    }

    /// Bytes mapped in `MutableArena` including any active relocation aliases (`0` outside
    /// `"always"` mode).
    pub(crate) fn mutable_mapped_bytes(&self) -> u64 {
        if !self.is_dual() {
            return 0;
        }
        match self
            .device
            .as_ref()
            .and_then(|d| d.segments.as_ref())
            .and_then(|s| s.dual.as_ref().map(|dual| (s, dual)))
        {
            Some((segments, dual)) => {
                let slots = dual.mapped_slots_including_aliases(Subregion::Mutable) as u32;
                u64::from(segments.first_unit(slots)) * self.unit_bytes
            }
            None => self.region_bytes(),
        }
    }

    /// Unified upper extent (`PrepareArgs::bound`) covering every mapped KV page in the arena.
    pub(super) fn unified_extent_bytes(&self) -> u64 {
        if self.is_dual() {
            let rw = self.mutable_held_bytes();
            if rw > 0 {
                self.mut_va_start() + rw
            } else {
                self.immutable_held_bytes()
            }
        } else {
            self.held_bytes()
        }
    }
}

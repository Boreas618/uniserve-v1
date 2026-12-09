//! Dual-arena (`ImmutableArena` / `MutableArena`) control shell and segmented release/restore
//! state transitions over the Verus-verified [`DualPool`] machine.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use hlse_core::dual_pool::{
    DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
    needs_publish_drain, owner_column, retire_source,
};
use hlse_core::machine::Machine;

use super::split::warm_rw_segments;
use super::{Arena, ArenaSubregion, MigrationDirection, first_unit_of};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{CachePlaneRun, CacheSegment};

/// Static Storage Server metadata for one physical segment handle owned by [`DualPool`].
#[derive(Clone, Debug)]
pub(super) struct PoolHandleMeta {
    /// Storage Server segment key `(epoch, ordinal, units)` created under `owner_column(owner)`.
    pub(super) segment: CacheSegment,
    /// Part index in `Segments::parts` whose retained Storage Server key backs this handle.
    pub(super) part_index: usize,
    /// Storage Server plane run retained for this physical handle (if keyed).
    pub(super) run: Option<CachePlaneRun>,
}

/// Pre-detach snapshot retained on [`DualShell`] so [`Arena::reconcile_released`] can reconstruct
/// exact surviving `ro_slots`, `rw_slots`, `free_slots`, and [`PoolHandleMeta`] after a partial
/// [`SplitRelease::run`] failure at any of its stages.
pub(super) struct DetachSnapshot {
    pub(super) subregion: Subregion,
    pub(super) pre_ro: Vec<SlotHandle>,
    pub(super) pre_rw: Vec<SlotHandle>,
    pub(super) pre_free: Vec<SlotHandle>,
    pub(super) post_step2_free: Vec<SlotHandle>,
    pub(super) pre_meta: HashMap<u64, PoolHandleMeta>,
    pub(super) release_parked_indices: Vec<usize>,
    pub(super) park_tail_count: usize,
}

/// Stateless execution shell over the Verus-verified [`DualPool`] machine inside a single
/// contiguous [`platform::DualMapping`] (`[ImmutableArena | GuardPage | MutableArena | StepPages]`).
pub(super) struct DualShell {
    /// Authoritative physical segment slot ownership, pending retire state, and free pool.
    pub(super) pool: DualPool,
    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes`).
    pub(super) mut_va_start: u64,
    /// Static Storage Server key/run metadata per `SlotHandle::handle_id`.
    pub(super) meta: HashMap<u64, PoolHandleMeta>,
    /// Monotonic handle identifier generator for newly seeded/restored physical handles.
    pub(super) next_handle_id: u64,
    /// Derived `CachePlaneRun` slice of `pool.ro_slots()` for `Arena::runs` / `runs_of(Immutable)`.
    pub(super) ro_runs: Vec<CachePlaneRun>,
    /// Derived `CachePlaneRun` slice of `pool.rw_slots()` for `Arena::runs_of(Mutable)`.
    pub(super) rw_runs: Vec<CachePlaneRun>,
    /// Derived segment table slices for `Arena::subregion_segments` (conserving `ro + rw == N`).
    pub(super) ro_table_segments: Vec<CacheSegment>,
    pub(super) rw_table_segments: Vec<CacheSegment>,
    /// Live demand floor (in segments) observed by the scheduler for `MutableArena` (`kv_rw`),
    /// allowing demand-driven `epoch::grow` to fund active `kv_rw` demand directly before filling
    /// `ImmutableArena` (`kv_ro`) without hard-coding a larger cold-start `kv_rw` budget.
    pub(super) rw_demand_segments: u32,
    /// Pre-detach snapshot from the most recent `detach_release_subregion`, used only if its
    /// [`SplitRelease::run`] fails mid-way and triggers [`Arena::reconcile_released`].
    pub(super) last_detach: Option<DetachSnapshot>,
    /// True while a two-phase out-of-lock VMM operation (`DualMapFree` or `DualRetireWork`) is
    /// executing outside `Mutex<KvStorage>`, preventing any overlapping mutation of `self.pool`
    /// before the physical VMM call commits or rolls back.
    pub(super) vmm_in_flight: bool,
}

/// Pure `DualPool::MapFree` preview plan produced by [`DualShell::plan_map_free`] before
/// out-of-lock `DualMapping::map_parked_indices` executes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MapFreePlan {
    pub(super) requested: usize,
    pub(super) dst_start: usize,
    pub(super) parked_indices: Vec<usize>,
}

/// Detached out-of-lock VMM free-pool mapping work packet returned by [`Arena::prepare_map_free`]
/// and committed by [`Arena::commit_map_free`].
pub(crate) struct DualMapFree {
    storage: Arc<Storage>,
    target: Subregion,
    requested: usize,
    dst_start: usize,
    parked_indices: Vec<usize>,
}

impl DualMapFree {
    /// Executes `DualMapping::map_parked_indices` completely outside `Mutex<KvStorage>` so
    /// foreground serving steps never wait on `cuMemMap` / `cuMemSetAccess`.
    pub(crate) fn run(&self) -> Result<()> {
        self.storage
            .map_parked_indices(self.dst_start, &self.parked_indices)
    }
}

/// Exact VMM range remap operation planned by [`DualShell::plan_complete_retire`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DualRetireOp {
    MoveRange {
        src_start: usize,
        dst_start: usize,
        count: usize,
    },
    ParkRange {
        src_start: usize,
        count: usize,
        push_front: bool,
    },
}

/// Detached out-of-lock VMM range move/park work packet returned by
/// [`Arena::prepare_complete_dual_retire`] and committed by [`Arena::commit_dual_retire`].
pub(crate) struct DualRetireWork {
    storage: Arc<Storage>,
    op: DualRetireOp,
}

impl DualRetireWork {
    /// Executes batched `move_segments_range` or `park_range` completely outside
    /// `Mutex<KvStorage>` so foreground serving steps never wait on `cuMemUnmap` / `cuMemMap` /
    /// `cuMemSetAccess`.
    pub(crate) fn run(&self) -> Result<()> {
        match self.op {
            DualRetireOp::MoveRange {
                src_start,
                dst_start,
                count,
            } => self
                .storage
                .move_segments_range(src_start, dst_start, count),
            DualRetireOp::ParkRange {
                src_start,
                count,
                push_front,
            } => self.storage.park_range(src_start, count, push_front, true),
        }
    }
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
        self.meta.insert(
            handle_id,
            PoolHandleMeta {
                segment,
                part_index,
                run,
            },
        );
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
        let used_parts: HashSet<usize> = self.meta.values().map(|m| m.part_index).collect();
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

    /// Rebuilds read-only slice views (`ro_runs`, `ro_table_segments`, `rw_table_segments`)
    /// directly from [`DualPool`]'s authoritative slot vectors.
    pub(super) fn sync_views(&mut self, all_ro: &[CacheSegment], own_epoch: u64) {
        self.ro_runs.clear();
        let mut first = 0_u32;
        for h in self.pool.ro_slots() {
            if let Some(meta) = self.meta.get(&h.handle_id) {
                if let Some(mut run) = meta.run.clone() {
                    run.first = first;
                    run.count = meta.segment.units;
                    self.ro_runs.push(run);
                }
                first += meta.segment.units;
            }
        }
        if self.ro_runs.len() != self.pool.ro_held() {
            self.ro_runs.clear();
        }
        self.rw_runs.clear();
        let mut rw_first = 0_u32;
        for h in self.pool.rw_slots() {
            if let Some(meta) = self.meta.get(&h.handle_id) {
                if let Some(mut run) = meta.run.clone() {
                    run.first = rw_first;
                    run.count = meta.segment.units;
                    self.rw_runs.push(run);
                }
                rw_first += meta.segment.units;
            }
        }
        if self.rw_runs.len() != self.pool.rw_held() {
            self.rw_runs.clear();
        }

        // Physical conservation for `create_fitting` / `whole` / `fitting_segments`:
        // `rw_table_segments.len() + ro_table_segments.len() == pool.capacity() == N`,
        // `rw_owned <= rw_table_segments.len()`, and `ro_owned <= ro_table_segments.len()`.
        let total = self.pool.capacity() as u32;
        let ro_owned = self.pool.owned_count(Subregion::Immutable) as u32;
        let rw_owned = self.pool.owned_count(Subregion::Mutable) as u32;
        let rw_target = warm_rw_segments(total)
            .max(self.rw_demand_segments)
            .max(rw_owned)
            .min(total.saturating_sub(ro_owned));
        let ro_target = total.saturating_sub(rw_target);

        let used_parts: HashSet<usize> = self.meta.values().map(|m| m.part_index).collect();
        // Rebuild `ro_table_segments[0..ro_owned]` across ALL three slot pools (`ro_slots`,
        // `free_slots`, and `rw_slots`) in strictly ascending `handle_id` (chronological creation)
        // order so `RoToRw` borrowing and `AllocateParked(front=true)` never omit borrowed handles
        // or reorder previously granted Storage Server segment ordinals.
        let mut owned_ro: Vec<(u64, CacheSegment)> = self
            .pool
            .ro_slots()
            .iter()
            .chain(self.pool.free_slots())
            .chain(self.pool.rw_slots())
            .filter(|h| h.owner == Subregion::Immutable)
            .filter_map(|h| {
                self.meta
                    .get(&h.handle_id)
                    .map(|m| (h.handle_id, m.segment))
            })
            .collect();
        owned_ro.sort_unstable_by_key(|&(id, _)| id);
        self.ro_table_segments.clear();
        for (_, seg) in owned_ro {
            self.ro_table_segments.push(seg);
        }
        for (idx, &seg) in all_ro.iter().enumerate() {
            if self.ro_table_segments.len() >= ro_target as usize {
                break;
            }
            if !used_parts.contains(&idx) {
                self.ro_table_segments.push(seg);
            }
        }

        self.rw_table_segments.clear();
        for (i, seg) in all_ro.iter().take(rw_target as usize).enumerate() {
            self.rw_table_segments.push(CacheSegment {
                epoch: own_epoch,
                ordinal: i as u32,
                units: seg.units,
            });
        }
    }

    /// Reconciles `self.pool` and `self.meta` with the actual surviving `(ro_held, rw_held,
    /// parked_count)` mapped in `DualMapping` after a failed [`SplitRelease::run`], preserving
    /// every surviving handle's exact `handle_id`, `owner`, `part_index`, `segment`, and `run`
    /// across `ro_slots`, `rw_slots`, and `free_slots`.
    pub(super) fn reconcile_from_observed(
        &mut self,
        ro_held: usize,
        rw_held: usize,
        parked_count: usize,
        all_ro: &[CacheSegment],
        own_epoch: u64,
    ) {
        let cap = self.pool.capacity();
        let (surviving_ro, surviving_rw, surviving_free, source_meta) =
            if let Some(snap) = self.last_detach.take() {
                let mut post_step1_free = snap.pre_free.clone();
                if !snap.release_parked_indices.is_empty() {
                    let mut remove: Vec<usize> = snap
                        .release_parked_indices
                        .iter()
                        .copied()
                        .filter(|&idx| idx < post_step1_free.len())
                        .collect();
                    remove.sort_unstable_by(|a, b| b.cmp(a));
                    remove.dedup();
                    for idx in remove {
                        post_step1_free.remove(idx);
                    }
                }
                let (sub_held, pre_sub_len) = match snap.subregion {
                    Subregion::Immutable => (ro_held, snap.pre_ro.len()),
                    Subregion::Mutable => (rw_held, snap.pre_rw.len()),
                };
                let step2_done = snap.park_tail_count > 0
                    && parked_count == snap.post_step2_free.len()
                    && sub_held <= pre_sub_len.saturating_sub(snap.park_tail_count);
                let step1_done = !snap.release_parked_indices.is_empty()
                    && parked_count == post_step1_free.len();
                let free = if step2_done {
                    snap.post_step2_free
                } else if step1_done {
                    post_step1_free
                } else if parked_count == snap.pre_free.len() {
                    snap.pre_free
                } else {
                    snap.post_step2_free
                        .into_iter()
                        .take(parked_count)
                        .collect()
                };
                let ro = snap.pre_ro.into_iter().take(ro_held).collect::<Vec<_>>();
                let rw = snap.pre_rw.into_iter().take(rw_held).collect::<Vec<_>>();
                (ro, rw, free, snap.pre_meta)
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
        self.vmm_in_flight = false;
        self.sync_views(all_ro, own_epoch);
    }

    /// Previews a `DualPoolInput::MapFree` transition on a cloned [`DualPool`] without advancing
    /// `self.pool`'s live mapped extents, returning `(requested, dst_start, count, parked_indices)`
    /// and marking `vmm_in_flight = true` while the physical VMM remap executes outside
    /// `Mutex<KvStorage>`.
    pub(super) fn plan_map_free(
        &mut self,
        target: Subregion,
        count: u32,
    ) -> Result<Option<MapFreePlan>> {
        if self.vmm_in_flight {
            return Err(Error::State(
                "another dual-arena VMM operation is already in flight",
            ));
        }
        let req = (count as usize).min(self.pool.free_held());
        if req == 0 {
            return Ok(None);
        }
        let mut preview = self.pool.clone();
        preview.take(DualPoolInput::MapFree { target, count: req });
        match preview.next() {
            Some(DualPoolOutput::MapFree {
                dst_start,
                parked_indices,
                ..
            }) => {
                self.vmm_in_flight = true;
                Ok(Some(MapFreePlan {
                    requested: req,
                    dst_start,
                    parked_indices,
                }))
            }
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
        expected_dst: usize,
        expected_parked: &[usize],
        all_ro: &[CacheSegment],
        own_epoch: u64,
    ) -> Result<u32> {
        self.vmm_in_flight = false;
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
                if dst_start != expected_dst || parked_indices.as_slice() != expected_parked {
                    return Err(Error::Invariant(format!(
                        "DualPool MapFree commit diverged from prepared plan: expected \
                         dst={expected_dst} parked={expected_parked:?}, got dst={dst_start} \
                         parked={parked_indices:?}"
                    )));
                }
                self.sync_views(all_ro, own_epoch);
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

    /// Previews `DualPoolInput::CompleteRetire` on a cloned [`DualPool`] without advancing live
    /// `self.pool` (keeping `pending().is_some()` and pre-remap extents intact while physical VMM
    /// unmap/remap runs outside `Mutex<KvStorage>`).
    pub(super) fn plan_complete_retire(&mut self) -> Result<DualRetireOp> {
        if self.vmm_in_flight {
            return Err(Error::State(
                "another dual-arena VMM operation is already in flight",
            ));
        }
        let mut preview = self.pool.clone();
        preview.take(DualPoolInput::CompleteRetire);
        let op = match preview.next() {
            Some(DualPoolOutput::MoveRange {
                src_start,
                dst_start,
                count,
                ..
            }) => DualRetireOp::MoveRange {
                src_start,
                dst_start,
                count,
            },
            Some(DualPoolOutput::ParkRange {
                src_start,
                count,
                push_front,
                ..
            }) => DualRetireOp::ParkRange {
                src_start,
                count,
                push_front,
            },
            Some(DualPoolOutput::Refused { rule }) => {
                return Err(Error::Invalid(format!(
                    "DualPool refused CompleteRetire: {rule:?}"
                )));
            }
            other => {
                return Err(Error::Invariant(format!(
                    "unexpected DualPool output for CompleteRetire: {other:?}"
                )));
            }
        };
        self.vmm_in_flight = true;
        Ok(op)
    }

    /// Commits `DualPoolInput::CompleteRetire` onto live `self.pool` after the physical VMM range
    /// move/park succeeded outside `Mutex<KvStorage>`.
    pub(super) fn commit_complete_retire(
        &mut self,
        all_ro: &[CacheSegment],
        own_epoch: u64,
    ) -> Result<(u32, u32)> {
        self.vmm_in_flight = false;
        self.pool.take(DualPoolInput::CompleteRetire);
        match self.pool.next() {
            Some(DualPoolOutput::MoveRange { .. } | DualPoolOutput::ParkRange { .. }) => {}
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
        self.last_detach = None;
        self.sync_views(all_ro, own_epoch);
        Ok((self.pool.ro_held() as u32, self.pool.rw_held() as u32))
    }

    pub(super) fn subregion_of(subregion: ArenaSubregion) -> Option<Subregion> {
        match subregion {
            ArenaSubregion::Immutable => Some(Subregion::Immutable),
            ArenaSubregion::Mutable => Some(Subregion::Mutable),
            ArenaSubregion::Main => None,
        }
    }

    fn migrate_dir(direction: MigrationDirection) -> MigrateDir {
        match direction {
            MigrationDirection::RoToRw => MigrateDir::RoToRw,
            MigrationDirection::RwToRo => MigrateDir::RwToRo,
        }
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

    /// Authoritative [`DualPool`] ownership/mapping snapshot for `subregion` (`peer_region` filled
    /// by the caller), or `None` outside `"always"` dual-arena mode.
    pub(crate) fn dual_reclaim_info(
        &self,
        subregion: ArenaSubregion,
        peer_region: u8,
    ) -> Option<super::super::info::DualReclaimInfo> {
        let sub = DualShell::subregion_of(subregion)?;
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
        Some(super::super::info::DualReclaimInfo {
            peer_region,
            mapped,
            peer_mapped,
            peer_borrowed: dual.pool.borrowed_by_peer(sub) as u32,
            peer_borrowed_floor: dual.pool.peer_borrowed_floor(sub) as u32,
            parked_owned: dual.pool.parked_owned(sub) as u32,
            peer_parked_owned: dual.pool.parked_owned(peer_sub) as u32,
            borrowed_tail: dual.pool.borrowed_tail_count(sub) as u32,
            owned: dual.pool.owned_count(sub) as u32,
            seg_units,
        })
    }

    /// Plans cold-start / post-grow working-buffer pre-mapping counts `(want_rw, want_ro)` from
    /// [`DualPool`]'s free pool without running any CUDA VMM call: maps `Mutable` up to
    /// `warm_rw_segments(N).max(rw_demand_segments)` first, and only leading `Immutable`-owned
    /// (`column = 0`) parked handles into `Immutable`.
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
        let rw_target = warm_rw_segments(total).max(dual.rw_demand_segments);
        let want_rw = rw_target
            .saturating_sub(dual.pool.rw_held() as u32)
            .min(free);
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
    /// segments from [`DualPool`]'s free pool into `subregion` and returns a detached
    /// [`DualMapFree`] packet for out-of-lock execution.
    pub(crate) fn prepare_map_free(
        &mut self,
        subregion: ArenaSubregion,
        count: u32,
    ) -> Result<Option<DualMapFree>> {
        let Some(target) = DualShell::subregion_of(subregion) else {
            return Ok(None);
        };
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
        let Some(plan) = dual.plan_map_free(target, count)? else {
            return Ok(None);
        };
        Ok(Some(DualMapFree {
            storage: Arc::clone(&device.storage),
            target,
            requested: plan.requested,
            dst_start: plan.dst_start,
            parked_indices: plan.parked_indices,
        }))
    }

    /// Phase 2 (under brief `Mutex<KvStorage>`): commits a completed [`DualMapFree`] into
    /// [`DualPool`] and refreshes arena extents.
    pub(crate) fn commit_map_free(&mut self, work: DualMapFree) -> Result<u32> {
        let mapped = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device: it has no free pool to commit",
            ))?;
            let segments = device
                .segments
                .as_mut()
                .ok_or(Error::State("dual arena must be segmented"))?;
            let own_epoch = segments.own_epoch;
            let all_ro = &segments.segments;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual pool missing"))?;
            dual.commit_map_free(
                work.target,
                work.requested,
                work.dst_start,
                &work.parked_indices,
                all_ro,
                own_epoch,
            )?
        };
        self.sync_extents();
        Ok(mapped)
    }

    /// Clears `vmm_in_flight` if [`DualMapFree::run`] failed outside `Mutex<KvStorage>`, leaving
    /// [`DualPool`] unchanged at its pre-map state.
    pub(crate) fn cancel_map_free(&mut self) {
        if let Some(dual) = self
            .device
            .as_mut()
            .and_then(|d| d.segments.as_mut())
            .and_then(|s| s.dual.as_mut())
        {
            dual.vmm_in_flight = false;
        }
    }

    /// Atomically transfers ownership of every peer-owned handle currently mapped inside
    /// `subregion` to `subregion` via [`DualPoolInput::Rehome`], driving `peer_borrowed(peer)` to
    /// `0` without moving any slot or VMM mapping. Returns the number of handles rehomed.
    pub(crate) fn rehome_dual(&mut self, subregion: ArenaSubregion) -> Result<u32> {
        let Some(target) = DualShell::subregion_of(subregion) else {
            return Ok(0);
        };
        let device = self.device.as_mut().ok_or(Error::State(
            "the arena holds no device for dual-arena ownership transfer",
        ))?;
        let segments = device
            .segments
            .as_mut()
            .ok_or(Error::State("dual arena must be segmented to rehome"))?;
        let own_epoch = segments.own_epoch;
        let all_ro = &segments.segments;
        let dual = segments
            .dual
            .as_mut()
            .ok_or(Error::State("dual pool missing"))?;
        if dual.vmm_in_flight {
            return Err(Error::State(
                "another dual-arena VMM operation is already in flight",
            ));
        }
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
        dual.sync_views(all_ro, own_epoch);
        Ok(rehomed)
    }

    /// Updates the scheduler-observed live `MutableArena` (`kv_rw`) segment demand floor so
    /// demand-driven `epoch::grow` funds active `kv_rw` demand directly before growing `kv_ro`.
    pub(crate) fn set_dual_rw_demand(&mut self, demand_segments: u32) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
        {
            let own_epoch = segments.own_epoch;
            let all_ro = &segments.segments;
            if let Some(dual) = segments.dual.as_mut() {
                dual.rw_demand_segments = demand_segments;
                dual.sync_views(all_ro, own_epoch);
            }
        }
    }

    /// Phase 1 (non-blocking) of a two-phase dual-arena park: asks [`DualPool`] to shrink
    /// `subregion`'s live extent by `count` segments so subsequent launches never address the
    /// retiring tail before parking its handles into `free_slots`.
    pub(crate) fn begin_park_segments(
        &mut self,
        subregion: ArenaSubregion,
        count: u32,
    ) -> Result<()> {
        let Some(sub) = DualShell::subregion_of(subregion) else {
            return Err(Error::State(
                "parking dual segments requires write_protection = \"always\" mode",
            ));
        };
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
        if dual.vmm_in_flight {
            return Err(Error::State(
                "another dual-arena VMM operation is already in flight",
            ));
        }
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
        direction: MigrationDirection,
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
        if dual.vmm_in_flight {
            return Err(Error::State(
                "another dual-arena VMM operation is already in flight",
            ));
        }
        let dir = DualShell::migrate_dir(direction);
        dual.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(dir),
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

    /// Non-blocking drain check for an active [`DualPool`] retire: checks [`Extent`] leases and
    /// feeds [`DualPoolInput::ObserveLeaseDrain`] / [`DualPoolInput::ObservePublishDrain`] into
    /// [`DualPool`], returning whether phase 2 (`complete_dual_retire`) may run.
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
    /// returns a detached [`DualRetireWork`] packet so batched VMM `move_segments_range` /
    /// `park_range` executes outside `Mutex<KvStorage>`.
    pub(crate) fn prepare_complete_dual_retire(&mut self) -> Result<DualRetireWork> {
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
        Ok(DualRetireWork {
            storage: Arc::clone(&device.storage),
            op,
        })
    }

    /// Phase 2b (under brief `Mutex<KvStorage>`): commits a completed [`DualRetireWork`] into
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
            let own_epoch = segments.own_epoch;
            let all_ro = &segments.segments;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual pool missing"))?;
            dual.commit_complete_retire(all_ro, own_epoch)?
        };
        self.sync_extents();
        Ok((ro_held, rw_held))
    }

    /// Convenience single-threaded retire completion for direct GPU unit tests.
    #[cfg(test)]
    pub(crate) fn complete_dual_retire(&mut self) -> Result<(u32, u32)> {
        let work = self.prepare_complete_dual_retire()?;
        if let Err(error) = work.run() {
            self.cancel_dual_retire();
            return Err(error);
        }
        self.commit_dual_retire()
    }

    /// Cancels an active two-phase [`DualPool`] retire before VMM commit and restores extents.
    pub(crate) fn cancel_dual_retire(&mut self) {
        if let Some(dual) = self
            .device
            .as_mut()
            .and_then(|d| d.segments.as_mut())
            .and_then(|s| s.dual.as_mut())
        {
            dual.vmm_in_flight = false;
            if dual.pool.pending().is_some() {
                dual.pool.take(DualPoolInput::CancelRetire);
                let _ = dual.pool.next();
            }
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

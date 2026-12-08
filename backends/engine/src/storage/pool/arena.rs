//! The device arena: the memory of the buffer pool's region of the rank's group, which every page
//! of a request's contexts lies in, and the rank's step pages after it.
//!
//! The arena is one range of device addresses. Its first `units · unit_bytes` bytes are the
//! region's memory, one rank's part of each of its units: the buffer pool's allocator places every
//! page there by byte offset (`storage::runtime::Page`), and the ranks of a group share every
//! offset. The bytes after them are the rank's own step pages ([`super::step`]), which no request
//! holds and the buffer pool never places: a kernel addresses both through one view of the arena
//! (`hlse::context::Field::arena`, `hlse::context::Pages::blocks`).
//!
//! On a device whose arena splits ([`super::segments`]), the region's memory is segments of whole
//! units, each part retained at the Storage Server under the arena's name and the segment's
//! identity, so every epoch that names the region maps the same bytes; the last segments are given
//! back ([`Arena::detach_release`]) and created again at their addresses ([`Arena::prepare_restore`]).
//! The step pages are one more part, keyed by the rank's own epoch: no other epoch maps them. An
//! arena that does not split is one exclusive storage of both.
//!
//! ## Spare segments
//!
//! A runner's step pages are laid out for the shape it opened with. A kernel generation may give
//! the runner a shape that steps through more of them: one that starts speculating, or
//! speculates over more drafts, keeps the recurrent state after more tokens of a step. Such a
//! shape's step pages must lie in the same range of addresses as the pages its kernels address
//! beside them. So a split arena of a model that keeps a recurrent state also reserves
//! [`SPARES`] spare segments after its parts, each the size of its device's memory. They are
//! addresses only: no storage backs them, and no quota counts them. While a shape needs step
//! pages past the arena's, it holds a [`Spare`]: storage of this process alone mapped at the
//! start of a free spare segment, of the bytes the shape's pages take. The storage is freed when
//! the last holder drops it, once nothing addresses it. Nothing retains a spare at the Storage
//! Server, and no other epoch maps one. An epoch that opens with the wider shape lays its step
//! pages out for it at its open. There are two spare segments so that the serving shape's pages
//! and those of the shape a generation prepares beside it can coexist.
//!
//! ## The held extent
//!
//! A page table names pages of the region's memory alone: the buffer pool places no page among
//! the step pages or in a spare segment, and a step reaches its step pages through columns of
//! their own, never through a table entry. Of the region, the arena holds the units of the
//! segments it has not given back: its [`Extent`], the bytes from its start that a table entry
//! may name. Every kernel that turns a table entry into an address checks the entry's page
//! against it when it runs (`hlse::progress::PrepareArgs::bound`), so an entry that names
//! a page the arena gave back, or one past the region, is refused by name instead of reaching
//! unmapped addresses; it is not where the step pages or the spare segments lie, which no entry
//! names, and a segment reserved but not mapped is outside it.
//!
//! The step pages are checked the same way against their own mapped segment: a state ring's
//! spare pages must lie whole inside the step pages its runner's state lies in, the arena's own
//! after the region or a spare segment's storage, which `prepare_inputs` checks into the pages
//! the step's kernels are lent and the host checks when it lends them.
//!
//! The checks cover the entries `prepare_inputs` turns into the step's cache slots, state and
//! checkpoint pages and ring pages, which every kernel that writes a page reads them through.
//! They do not see an address a kernel computes otherwise: an attention kernel that reads a
//! row's pages through its block table itself, or a wild offset a consumer kernel derives from a
//! slot or page it was given, reaches the address unchecked.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use hlse_core::dual_pool::{
    DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
    needs_publish_drain, owner_column, retire_source,
};
use hlse_core::machine::Machine;
use platform::{DeviceId, DeviceRange, Lease, ReadWrite, SegmentKind, Stream};
use proto::config::WriteProtection;
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::layout::MAX_ALIGN;
use super::segments::{self, PlaneSegment};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{
    CachePlaneRun, CacheSegment, ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig,
};

/// Hardware write-protection configuration for an [`Arena`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ArenaProtection {
    pub mode: WriteProtection,
    /// Optional explicit initial `MutableArena` local segment count (supplied by `open_rank` when
    /// `kv_ro` and `kv_rw` segment tables are already partitioned across epochs/relaunch). When
    /// `None`, `Arena::open` partitions `requested_total` via [`initial_dual_seed`].
    pub initial_rw_segments: Option<u32>,
    /// Optional prefix cap on predecessor-owned retained segments mapped immediately during
    /// `Arena::open`. When `Some(prefix)`, segments `prefix..` owned by an earlier epoch stay
    /// unmapped (and therefore unshared on the predecessor) while `step_pages`, `Slots`,
    /// `warm_up`, `instantiate_graphs`, and `reserve_serving` settle, then are zero-copy imported
    /// inside `epoch::settle_warm`.
    pub defer_shared_prefix: Option<u32>,
}

impl Default for ArenaProtection {
    fn default() -> Self {
        Self {
            mode: WriteProtection::Always,
            initial_rw_segments: None,
            defer_shared_prefix: None,
        }
    }
}

/// Logical sub-arena inside [`Arena`] for segmented release/restore and table reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaSubregion {
    /// Single-arena mode (`"off"`).
    Main,
    /// Hardware read-only `ImmutableArena` (`arena_ro`) in `"always"` mode.
    Immutable,
    /// Worker-local writable `MutableArena` (`arena_rw`) in `"always"` mode.
    Mutable,
}

/// Direction of a 2 MiB physical segment migration between `ImmutableArena` and `MutableArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrationDirection {
    /// Shrink `ImmutableArena` by 1 physical segment and grow `MutableArena` by 1 segment.
    RoToRw,
    /// Shrink `MutableArena` by 1 physical segment and grow `ImmutableArena` by 1 segment.
    RwToRo,
}

/// Static Storage Server metadata for one physical segment handle owned by [`DualPool`].
#[derive(Clone, Debug)]
struct PoolHandleMeta {
    /// Storage Server segment key `(epoch, ordinal, units)` created under `owner_column(owner)`.
    segment: CacheSegment,
    /// Part index in `Segments::parts` whose retained Storage Server key backs this handle.
    part_index: usize,
    /// Storage Server plane run retained for this physical handle (if keyed).
    run: Option<CachePlaneRun>,
}

/// Pre-detach snapshot retained on [`DualShell`] so [`Arena::reconcile_released`] can reconstruct
/// exact surviving `ro_slots`, `rw_slots`, `free_slots`, and [`PoolHandleMeta`] after a partial
/// [`SplitRelease::run`] failure at any of its stages.
struct DetachSnapshot {
    subregion: Subregion,
    pre_ro: Vec<SlotHandle>,
    pre_rw: Vec<SlotHandle>,
    pre_free: Vec<SlotHandle>,
    post_step2_free: Vec<SlotHandle>,
    pre_meta: HashMap<u64, PoolHandleMeta>,
    release_parked_indices: Vec<usize>,
    park_tail_count: usize,
}

/// Stateless execution shell over the Verus-verified [`DualPool`] machine inside a single
/// contiguous [`platform::DualMapping`] (`[ImmutableArena | GuardPage | MutableArena | StepPages]`).
struct DualShell {
    /// Authoritative physical segment slot ownership, pending retire state, and free pool.
    pool: DualPool,
    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes`).
    mut_va_start: u64,
    /// Static Storage Server key/run metadata per `SlotHandle::handle_id`.
    meta: HashMap<u64, PoolHandleMeta>,
    /// Monotonic handle identifier generator for newly seeded/restored physical handles.
    next_handle_id: u64,
    /// Derived `CachePlaneRun` slice of `pool.ro_slots()` for `Arena::runs` / `runs_of(Immutable)`.
    ro_runs: Vec<CachePlaneRun>,
    /// Derived `CachePlaneRun` slice of `pool.rw_slots()` for `Arena::runs_of(Mutable)`.
    rw_runs: Vec<CachePlaneRun>,
    /// Derived segment table slices for `Arena::subregion_segments` (conserving `ro + rw == N`).
    ro_table_segments: Vec<CacheSegment>,
    rw_table_segments: Vec<CacheSegment>,
    /// Live demand floor (in segments) observed by the scheduler for `MutableArena` (`kv_rw`),
    /// allowing demand-driven `epoch::grow` to fund active `kv_rw` demand directly before filling
    /// `ImmutableArena` (`kv_ro`) without hard-coding a larger cold-start `kv_rw` budget.
    rw_demand_segments: u32,
    /// Pre-detach snapshot from the most recent `detach_release_subregion`, used only if its
    /// [`SplitRelease::run`] fails mid-way and triggers [`Arena::reconcile_released`].
    last_detach: Option<DetachSnapshot>,
}

impl DualShell {
    fn alloc_handle(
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
    fn plan_restore_parts(&self, sub: Subregion, add: u32) -> (Vec<usize>, Option<bool>) {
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
    fn sync_views(&mut self, all_ro: &[CacheSegment], own_epoch: u64) {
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
    fn reconcile_from_observed(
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
        self.sync_views(all_ro, own_epoch);
    }

    fn subregion_of(subregion: ArenaSubregion) -> Option<Subregion> {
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

/// The name the arena's storage is retained under at the Storage Server, within the rank's scope.
pub(crate) const ARENA: &str = "arena";

/// The spare segments a split arena of a model that keeps a recurrent state reserves (module
/// documentation, "Spare segments"): one for the serving shape's step pages and one for the
/// pages of the shape a generation prepares beside it.
pub(crate) const SPARES: usize = 2;

/// The segments of a split arena and which of them are mapped.
struct Segments {
    /// The region's segments in unit order.
    segments: Vec<CacheSegment>,
    /// Epoch of this rank, used to key newly restored local mutable segments.
    own_epoch: u64,
    /// The first segment given back in single-arena mode; the segment count while none is.
    released_from: u32,
    /// The parts of the storage in address order.
    parts: Vec<SegmentPart>,
    /// The reserved length of each recurrent spare segment, which lie after the parts in address
    /// order (module documentation, "Spare segments"); empty for an arena that reserves none.
    spares: Vec<usize>,
    /// Whether the backing storage is a [`platform::DualMapping`].
    dual_storage: bool,
    /// Stateless execution shell over [`DualPool`] when `write_protection == WriteProtection::Always`.
    dual: Option<DualShell>,
}

/// The first unit of segment `index` in `segments`.
fn first_unit_of(segments: &[CacheSegment], index: u32) -> u32 {
    segments
        .iter()
        .take(index as usize)
        .map(|segment| segment.units)
        .sum()
}

impl Segments {
    fn count(&self) -> u32 {
        self.segments.len() as u32
    }

    /// The first unit of segment `index`.
    fn first_unit(&self, index: u32) -> u32 {
        first_unit_of(&self.segments, index)
    }
}

/// The arena on a device.
struct DeviceArena {
    device: DeviceId,
    /// Other local devices that address the arena: readers there copy pages directly.
    peers: Vec<DeviceId>,
    storage: Arc<Storage>,
    /// The segments of a split arena.
    segments: Option<Segments>,
    /// Where the Storage Server retains every unit's bytes of the primary/immutable arena, run by
    /// run. A split arena holds one run per segment in unit order, of the segments given back too,
    /// whose storage keeps its key when it is created again; [`Arena::runs`] states those of the
    /// segments held.
    runs: Vec<CachePlaneRun>,
    /// Where the Storage Server retains every unit's bytes of `MutableArena` (`column = 3`) in
    /// `"always"` dual-arena mode, in unit order starting at unit 0; empty outside `"always"`
    /// mode or when not retained at a Storage Server.
    runs_rw: Vec<CachePlaneRun>,
}

/// The bytes of the region's memory the arena holds now, from its start (module documentation,
/// "The held extent"): the units of the segments it has not given back, all of them for an arena
/// that does not split. A runner shares it with the arena and states it to every step it stages,
/// so the step reads the extent the arena held when the step was issued.
///
/// It also lends the region to the launches that address it by index ([`Extent::lease`]): a
/// replay or an eager forward leases the held extent as it is issued and returns the lease once
/// the device ran it ([`platform::Issued`]), as does every copy and fill of its pages
/// ([`Arena::range`]), and a give-back waits for every lease that
/// reaches the units it gives back ([`Extent::wait_returned`]) before it unmaps them. A graph does
/// not lease the region for its life: its pages are reached by index, through tables the arena
/// keeps inside the extent, so a launch, not a graph, is what still reaches a unit after the
/// extent shrank.
#[derive(Clone, Debug)]
pub(crate) struct Extent(Arc<Held>);

/// The state an [`Extent`] shares.
#[derive(Debug)]
struct Held {
    /// The held extent, and the ends of the launches' live leases, by end with their count.
    ledger: Mutex<Ledger>,
    /// Signalled when a lease is returned.
    returned: Condvar,
    /// The arena's storage, which a lease keeps; `None` for an arena of no device, whose
    /// launches address nothing.
    storage: Option<Weak<Storage>>,
}

#[derive(Debug, Default)]
struct Ledger {
    bytes: u64,
    ro_bytes: u64,
    live: BTreeMap<u64, usize>,
    ro_live: BTreeMap<u64, usize>,
}

/// A launch's share of the region, returned to the ledger when its lease drops.
struct Launched {
    held: Arc<Held>,
    end: u64,
    ro_end: u64,
    /// Keeps the arena's storage mapped while the launch may run; `None` for an arena of no
    /// device.
    _storage: Option<Arc<Storage>>,
}

impl Drop for Launched {
    fn drop(&mut self) {
        let mut ledger = self
            .held
            .ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = ledger.live.get_mut(&self.end) {
            *count -= 1;
            if *count == 0 {
                ledger.live.remove(&self.end);
            }
        }
        if let Some(count) = ledger.ro_live.get_mut(&self.ro_end) {
            *count -= 1;
            if *count == 0 {
                ledger.ro_live.remove(&self.ro_end);
            }
        }
        drop(ledger);
        self.held.returned.notify_all();
    }
}

impl Extent {
    /// An extent of `bytes` over `storage`.
    fn new(bytes: u64, storage: Option<&Arc<Storage>>) -> Self {
        Self(Arc::new(Held {
            ledger: Mutex::new(Ledger {
                bytes,
                ro_bytes: bytes,
                live: BTreeMap::new(),
                ro_live: BTreeMap::new(),
            }),
            returned: Condvar::new(),
            storage: storage.map(Arc::downgrade),
        }))
    }

    fn ledger(&self) -> std::sync::MutexGuard<'_, Ledger> {
        self.0.ledger.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bytes the arena holds now.
    pub(crate) fn bytes(&self) -> u64 {
        self.ledger().bytes
    }

    /// States that the arena's unified upper extent is `bytes`.
    pub(crate) fn set(&self, bytes: u64) {
        self.ledger().bytes = bytes;
    }

    /// States that the `ImmutableArena` extent is `ro_bytes`.
    pub(crate) fn set_ro(&self, ro_bytes: u64) {
        self.ledger().ro_bytes = ro_bytes;
    }

    /// A launch's lease of the region's held extent as it is now, `[0, bytes)` of the arena:
    /// what a replay or an eager forward that addresses the region by index holds until the
    /// device ran it ([`platform::Issued`]). An arena of no device has no memory to name, so its
    /// lease spans no bytes and only holds the ledger; an arena whose storage was dropped lends
    /// an empty lease.
    ///
    /// # Errors
    ///
    /// The held extent reaches past the arena's storage.
    pub(crate) fn lease(&self) -> Result<Lease> {
        let storage = match &self.0.storage {
            Some(storage) => match storage.upgrade() {
                Some(storage) => Some(storage),
                None => return Ok(Lease::empty()),
            },
            None => None,
        };
        let whole = storage.as_ref().map(|storage| storage.range());

        // The extent is read and the lease counted under one lock, so a give-back that shrinks
        // the extent either precedes this lease or waits for it.
        let mut ledger = self.ledger();
        let end = ledger.bytes;
        let ro_end = ledger.ro_bytes;
        let range = match whole {
            Some(whole) => whole.slice(0, end as usize)?,
            None => DeviceRange::EMPTY,
        };
        *ledger.live.entry(end).or_default() += 1;
        *ledger.ro_live.entry(ro_end).or_default() += 1;
        drop(ledger);
        let launched = Launched {
            held: Arc::clone(&self.0),
            end,
            ro_end,
            _storage: storage,
        };
        // SAFETY: the share keeps the storage, and with it the reservation, alive; the units of
        // `[0, end)` stay mapped while it lives, since a give-back past `end` waits for it
        // (`wait_returned`) before it unmaps them.
        Ok(unsafe { Lease::new(Arc::new(launched), range) })
    }

    /// Non-blocking check: whether zero live launch leases currently reach past byte `from`.
    pub(crate) fn is_returned(&self, from: u64) -> bool {
        let ledger = self.ledger();
        ledger.live.range(from + 1..).all(|(_, &count)| count == 0)
    }

    /// Non-blocking check: whether zero live launch leases issued before `ImmutableArena` shrank
    /// past byte `from` remain active.
    pub(crate) fn is_ro_returned(&self, from: u64) -> bool {
        let ledger = self.ledger();
        ledger
            .ro_live
            .range(from + 1..)
            .all(|(_, &count)| count == 0)
    }

    /// Waits, for at most `bound`, until no launch holds a lease that reaches past byte `from`.
    ///
    /// # Errors
    ///
    /// [`Error::State`]-like refusal naming the leases still live when `bound` passed.
    pub(crate) fn wait_returned(&self, from: u64, bound: Duration) -> Result<()> {
        let deadline = Instant::now() + bound;
        let mut ledger = self.ledger();
        loop {
            let reaching: usize = ledger.live.range(from + 1..).map(|(_, count)| count).sum();
            if reaching == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Invalid(format!(
                    "{reaching} launches in flight still lease the arena past byte {from}: its \
                     segments from there are not given back"
                )));
            }
            ledger = self
                .0
                .returned
                .wait_timeout(ledger, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Waits, for at most `bound`, until no launch issued before `ImmutableArena` shrank past byte
    /// `from` still holds a lease.
    pub(crate) fn wait_ro_returned(&self, from: u64, bound: Duration) -> Result<()> {
        let deadline = Instant::now() + bound;
        let mut ledger = self.ledger();
        loop {
            let reaching: usize = ledger
                .ro_live
                .range(from + 1..)
                .map(|(_, count)| count)
                .sum();
            if reaching == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Invalid(format!(
                    "{reaching} launches in flight still lease ImmutableArena past byte {from}"
                )));
            }
            ledger = self
                .0
                .returned
                .wait_timeout(ledger, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

/// The arena: on one device, or none for an arena that holds no device, whose tensors are meta
/// tensors.
pub(crate) struct Arena {
    /// Units of the region.
    units: u32,
    /// Bytes of one rank's part of a unit.
    unit_bytes: u64,
    /// Bytes of the step pages after the region's memory.
    step_bytes: u64,
    /// Hardware write-protection mode (`"always"` or `"off"`).
    protection: ArenaProtection,
    /// GuardPage length in `"always"` mode (`0` in `"off"`).
    guard_bytes: u64,
    device: Option<DeviceArena>,
    /// The unified upper extent (`PrepareArgs::bound`) and `ImmutableArena` extent, updated on
    /// every segment change.
    extent: Extent,
}

impl Arena {
    /// An arena of `units` units of `unit_bytes` and `step_bytes` of step pages that holds no
    /// storage: every tensor is a meta tensor.
    pub(crate) fn meta(
        units: u32,
        unit_bytes: u64,
        step_bytes: u64,
        protection: ArenaProtection,
    ) -> Result<Self> {
        check(units, unit_bytes)?;
        let region_bytes = u64::from(units) * unit_bytes;
        let guard_bytes = match protection.mode {
            WriteProtection::Always => MAX_ALIGN,
            WriteProtection::Off => 0,
        };
        let unified_extent = match protection.mode {
            WriteProtection::Always => region_bytes + guard_bytes + region_bytes,
            WriteProtection::Off => region_bytes,
        };
        let extent = Extent::new(unified_extent, None);
        extent.set_ro(region_bytes);

        Ok(Self {
            units,
            unit_bytes,
            step_bytes,
            protection,
            guard_bytes,
            device: None,
            extent,
        })
    }

    /// Takes the arena of `units` units of `unit_bytes` and `step_bytes` of step pages on
    /// `device` from `owner`, addressed by `device` and each of `peers`, the region's memory in
    /// `parts` segments when the arena splits, honoring `protection` (`"always"` or `"off"`),
    /// and zeroes what was created for this rank on `stream`, which is synchronized before
    /// returning.
    pub(crate) fn open(
        (units, unit_bytes, step_bytes, spares): (u32, u64, u64, bool),
        parts: Option<&[PlaneSegment]>,
        protection: ArenaProtection,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        check(units, unit_bytes)?;
        let peers = peers.to_vec();
        let region_bytes = u64::from(units) * unit_bytes;
        let granularity = match protection.mode {
            WriteProtection::Off => 0,
            WriteProtection::Always => platform::DualMapping::granularity(device)?,
        };
        let guard_bytes = match protection.mode {
            WriteProtection::Always => granularity as u64,
            WriteProtection::Off => 0,
        };

        // In `"always"` mode, synthesize granularity-aligned segments if the caller passed
        // `parts: None` (e.g., local GPU tests with `LocalStorage`).
        let synthesized: Option<Vec<PlaneSegment>> = match (parts, protection.mode) {
            (None, WriteProtection::Always) => {
                let segs = segments::own(epoch, units, unit_bytes, granularity as u64).ok_or_else(
                    || {
                        Error::Invalid(format!(
                            "write_protection = {:?} requires region bytes ({region_bytes}) to be \
                             a positive multiple of the device VMM granularity ({granularity})",
                            protection.mode
                        ))
                    },
                )?;
                Some(segs)
            }
            _ => None,
        };
        let effective_parts = parts.or(synthesized.as_deref());

        let (storage, segments, runs, runs_rw, created) = match effective_parts {
            None => {
                let config = ExclusiveConfig {
                    name: ARENA,
                    device,
                    bytes: (region_bytes + step_bytes) as usize,
                    access: &peers,
                    epoch: None,
                };
                let runs = owner
                    .key(&config)?
                    .map(|(key, gpu)| {
                        vec![CachePlaneRun {
                            field: format!("{ARENA}/0"),
                            key,
                            gpu,
                            first: 0,
                            count: units,
                            offset: 0,
                            bytes: unit_bytes,
                        }]
                    })
                    .unwrap_or_default();
                let (storage, created) = owner
                    .exclusive(&[config])?
                    .pop()
                    .ok_or_else(|| Error::Invariant("the arena's storage is missing".into()))?;
                let created = match created {
                    true => vec![(0, region_bytes + step_bytes, false)],
                    false => Vec::new(),
                };
                (storage, None, runs, Vec::new(), created)
            }
            Some(parts) => {
                if segments::units(parts) != units {
                    return Err(Error::Invalid(
                        "the arena's segments do not hold its units".into(),
                    ));
                }
                // Each recurrent spare segment can hold step pages of any size the device's memory
                // holds.
                let spare = match spares {
                    true => {
                        let gran = platform::PhysicalAllocation::granularity(device)?;
                        let total = usize::try_from(device.total_memory()?).map_err(|_| {
                            Error::Invalid("the device holds more memory than is addressed".into())
                        })?;
                        total.next_multiple_of(gran)
                    }
                    false => 0,
                };
                split(
                    (parts, unit_bytes, step_bytes, epoch),
                    protection,
                    guard_bytes,
                    (device, &peers, spare),
                    owner,
                )?
            }
        };

        // The memory trace states the reservation's layout, to place a device's fault in it.
        if platform::trace::enabled() {
            let base = storage.address();
            let step_start = match protection.mode {
                WriteProtection::Always => region_bytes + guard_bytes + region_bytes,
                WriteProtection::Off => region_bytes,
            };
            let spares: Vec<(u64, u64)> = segments.as_ref().map_or_else(Vec::new, |segments| {
                let mut at: u64 = segments.parts.iter().map(|part| part.length as u64).sum();
                segments
                    .spares
                    .iter()
                    .map(|&length| {
                        let spare = (base + at, length as u64);
                        at += length as u64;
                        spare
                    })
                    .collect()
            });
            platform::trace::arena(
                device.0,
                (base, unit_bytes),
                base + step_start,
                base + step_start + step_bytes,
                &spares,
            );
        }

        // Zero newly created segments: `DualReadOnly` segments (`ImmutableArena`) MUST be zeroed
        // through the base-private `Lease<ReadWrite>` (`rw_range`), never the hardware-RO kernel VA.
        let mut zeroed = platform::Event::recording(stream);
        for &(offset, bytes, dual_ro) in &created {
            if dual_ro {
                let write = storage.write_lease_at(offset, bytes)?;
                zeroed.join(platform::fill_u8(&write, 0, stream)?)?;
            } else {
                let range = storage.lease().slice(offset, bytes)?;
                zeroed.join(platform::fill_u8(&range, 0, stream)?)?;
            }
        }
        zeroed.wait()?;

        let extent = Extent::new(0, Some(&storage));
        let arena = Self {
            units,
            unit_bytes,
            step_bytes,
            protection,
            guard_bytes,
            device: Some(DeviceArena {
                device,
                peers,
                storage,
                segments,
                runs,
                runs_rw,
            }),
            extent,
        };
        arena.sync_extents();
        Ok(arena)
    }

    /// Synchronizes `self.extent` (`bytes` and `ro_bytes`) with the currently mapped segments.
    fn sync_extents(&self) {
        self.extent.set(self.unified_extent_bytes());
        self.extent.set_ro(self.immutable_held_bytes());
    }

    /// Whether this arena is partitioned into `[ImmutableArena | GuardPage | MutableArena]`.
    pub(crate) fn is_dual(&self) -> bool {
        self.protection.mode == WriteProtection::Always
    }

    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes` in
    /// `"always"` mode, `0` otherwise).
    pub(crate) fn mut_va_start(&self) -> u64 {
        if self.is_dual() {
            self.region_bytes() + self.guard_bytes
        } else {
            0
        }
    }

    /// Unified kernel VA byte offset where `StepPages` begin.
    pub(crate) fn step_va_start(&self) -> u64 {
        self.mut_va_start() + self.region_bytes()
    }

    /// GuardPage length in bytes (`2 MiB` on GB200 in `"always"` mode, `0` otherwise).
    pub(crate) fn guard_bytes(&self) -> u64 {
        self.guard_bytes
    }

    /// Base-private `Lease<ReadWrite>` into `ImmutableArena`'s writable alias (`immut_rw`) for
    /// `[kernel_offset, kernel_offset + bytes)`.
    pub(crate) fn write_lease_at(
        &self,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        let device = self.device()?;
        device.storage.write_lease_at(kernel_offset, bytes)
    }

    /// Validates an `ImmutableArena`-relative range and returns its unified kernel VA offset.
    pub(crate) fn immutable_offset(&self, offset: u64, bytes: u64) -> Result<u64> {
        if !self.is_dual() {
            return Err(Error::State(
                "ImmutableArena is only present in write_protection = \"always\" mode",
            ));
        }
        let held = self.immutable_held_bytes();
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid("ImmutableArena page range overflows u64".into()))?;
        if end > held {
            return Err(Error::Invalid(format!(
                "ImmutableArena range [{offset}, {end}) exceeds held extent {held}"
            )));
        }
        Ok(offset)
    }

    /// Validates a `MutableArena`-relative range and returns its unified kernel VA offset
    /// (`mut_va_start + offset`).
    pub(crate) fn mutable_offset(&self, offset: u64, bytes: u64) -> Result<u64> {
        if !self.is_dual() {
            return Err(Error::State(
                "MutableArena is only present in write_protection = \"always\" mode",
            ));
        }
        let held = self.mutable_held_bytes();
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid("MutableArena page range overflows u64".into()))?;
        if end > held {
            return Err(Error::Invalid(format!(
                "MutableArena range [{offset}, {end}) exceeds held extent {held}"
            )));
        }
        Ok(self.mut_va_start() + offset)
    }

    /// Translates a buffer-pool [`Page`] (whose `arena` is either `arena_rw` or `arena_ro`) into
    /// its unified `VA_ARENA_BASE` byte offset, validating against that sub-arena's held extent.
    pub(crate) fn translate_page(
        &self,
        page: &Page,
        arena_rw: Option<u32>,
        arena_ro: Option<u32>,
    ) -> Result<u64> {
        if self.is_dual() {
            if arena_ro == Some(page.arena) {
                return self.immutable_offset(page.offset, page.bytes);
            }
            if arena_rw.is_none() || arena_rw == Some(page.arena) {
                return self.mutable_offset(page.offset, page.bytes);
            }
            return Err(Error::Invalid(format!(
                "page arena {} is neither MutableArena ({arena_rw:?}) nor ImmutableArena \
                 ({arena_ro:?})",
                page.arena
            )));
        }
        let held = self.held_bytes();
        let end = page
            .offset
            .checked_add(page.bytes)
            .ok_or_else(|| Error::Invalid("page range overflows u64".into()))?;
        if end > held {
            return Err(Error::Invalid(format!(
                "a page of {} bytes at byte {} lies past the arena's held extent of {held} bytes",
                page.bytes, page.offset
            )));
        }
        Ok(page.offset)
    }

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
    ) -> Option<super::info::DualReclaimInfo> {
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
        Some(super::info::DualReclaimInfo {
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

    /// Maps up to `count` parked physical segments from [`DualPool`]'s free pool into `subregion`
    /// in one batched VMM call (`DualMapping::map_parked_indices`), preferring `subregion`-owned
    /// handles first (`OwnerFirstMapFree`). Returns segments mapped.
    pub(crate) fn map_free(&mut self, subregion: ArenaSubregion, count: u32) -> Result<u32> {
        let Some(target) = DualShell::subregion_of(subregion) else {
            return Ok(0);
        };
        let mapped = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device: it has no free pool to map",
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
            let req = (count as usize).min(dual.pool.free_held());
            if req == 0 {
                return Ok(0);
            }
            dual.pool
                .take(DualPoolInput::MapFree { target, count: req });
            match dual.pool.next() {
                Some(DualPoolOutput::MapFree {
                    dst_start,
                    count: n,
                    parked_indices,
                    ..
                }) => {
                    device
                        .storage
                        .map_parked_indices(dst_start, &parked_indices)?;
                    dual.sync_views(all_ro, own_epoch);
                    n as u32
                }
                Some(DualPoolOutput::Refused { rule }) => {
                    return Err(Error::Invalid(format!(
                        "DualPool refused MapFree({target:?}, {req}): {rule:?}"
                    )));
                }
                other => {
                    return Err(Error::Invariant(format!(
                        "unexpected DualPool output for MapFree: {other:?}"
                    )));
                }
            }
        };
        self.sync_extents();
        Ok(mapped)
    }

    /// Cold-start working-buffer pre-mapping: maps any parked free-pool segments into `Mutable`
    /// (up to `warm_rw_segments(N)`) and maps only leading `Immutable`-owned (`column = 0`)
    /// parked handles into `Immutable` in one batched VMM call per subregion. Never pushes
    /// epoch-private `Mutable` (`column = 3`) handles into shared `ImmutableArena` slots.
    pub(crate) fn premap_initial_buffers(&mut self) -> Result<()> {
        let (want_rw, want_ro) = {
            let Some(segments) = self.device.as_ref().and_then(|d| d.segments.as_ref()) else {
                return Ok(());
            };
            let Some(dual) = segments.dual.as_ref() else {
                return Ok(());
            };
            let free = dual.pool.free_held() as u32;
            if free == 0 {
                return Ok(());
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
        };
        if want_rw > 0 {
            let _ = self.map_free(ArenaSubregion::Mutable, want_rw)?;
        }
        if want_ro > 0 {
            let _ = self.map_free(ArenaSubregion::Immutable, want_ro)?;
        }
        Ok(())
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

    /// Phase 2 of a two-phase dual-arena frontier migration: asks [`DualPool`] to complete the
    /// retire and executes the emitted batched VMM `move_segments_range` / `park_range` command.
    pub(crate) fn complete_dual_retire(&mut self) -> Result<(u32, u32)> {
        let (ro_held, rw_held) = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device for dual retire completion",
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
            dual.pool.take(DualPoolInput::CompleteRetire);
            match dual.pool.next() {
                Some(DualPoolOutput::MoveRange {
                    src_start,
                    dst_start,
                    count,
                    ..
                }) => {
                    device
                        .storage
                        .move_segments_range(src_start, dst_start, count)?;
                }
                Some(DualPoolOutput::ParkRange {
                    src_start,
                    count,
                    push_front,
                    ..
                }) => {
                    device
                        .storage
                        .park_range(src_start, count, push_front, true)?;
                }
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
            }
            dual.last_detach = None;
            dual.sync_views(all_ro, own_epoch);
            (dual.pool.ro_held() as u32, dual.pool.rw_held() as u32)
        };
        self.sync_extents();
        Ok((ro_held, rw_held))
    }

    /// Cancels an active two-phase [`DualPool`] retire before VMM remapping and restores extents.
    pub(crate) fn cancel_dual_retire(&mut self) {
        if let Some(dual) = self
            .device
            .as_mut()
            .and_then(|d| d.segments.as_mut())
            .and_then(|s| s.dual.as_mut())
            && dual.pool.pending().is_some()
        {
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

    /// Unified upper extent (`PrepareArgs::bound`) covering every mapped KV page in the arena.
    fn unified_extent_bytes(&self) -> u64 {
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

    /// The device side, or the refusal of an arena that holds no device.
    fn device(&self) -> Result<&DeviceArena> {
        self.device
            .as_ref()
            .ok_or(Error::State("the arena holds no device"))
    }

    /// The arena's device, or `None` for one that holds none.
    pub(crate) fn device_id(&self) -> Option<DeviceId> {
        self.device.as_ref().map(|device| device.device)
    }

    /// The bytes of one rank's part of a unit, which a segment gives back per unit.
    pub(crate) fn unit_bytes(&self) -> u64 {
        self.unit_bytes
    }

    /// The bytes of the region's memory: the offsets the buffer pool places pages at lie below.
    pub(crate) fn region_bytes(&self) -> u64 {
        u64::from(self.units) * self.unit_bytes
    }

    /// The bytes the arena's view spans: the region(s), any GuardPage, and the step pages.
    pub(crate) fn bytes(&self) -> u64 {
        self.step_va_start() + self.step_bytes
    }

    /// Where the Storage Server retains every currently held unit's bytes of `subregion`, run by
    /// run: `[0, ro_held)` for [`ArenaSubregion::Immutable`], `[0, rw_held)` for
    /// [`ArenaSubregion::Mutable`], and `[0, released_from)` for [`ArenaSubregion::Main`].
    pub(crate) fn runs_of(&self, subregion: ArenaSubregion) -> &[CachePlaneRun] {
        let Some(device) = &self.device else {
            return &[];
        };
        match (&device.segments, subregion) {
            (None, ArenaSubregion::Mutable) => &[],
            (None, _) => &device.runs,
            (Some(segments), ArenaSubregion::Mutable) => {
                segments.dual.as_ref().map_or(&[], |dual| &dual.rw_runs)
            }
            (Some(segments), ArenaSubregion::Immutable | ArenaSubregion::Main) => {
                if let Some(dual) = &segments.dual {
                    &dual.ro_runs
                } else {
                    let held = usize::try_from(segments.released_from).unwrap_or(usize::MAX);
                    &device.runs[..held.min(device.runs.len())]
                }
            }
        }
    }

    /// The segments the region's memory is made of, in unit order; `None` for an arena that does
    /// not split.
    pub(crate) fn segments(&self) -> Option<&[CacheSegment]> {
        let segments = self.device.as_ref()?.segments.as_ref()?;
        Some(&segments.segments)
    }

    /// The segments and held count of a specific [`ArenaSubregion`] for `segment_table`: in
    /// `"always"` mode derives each sub-arena's table slice and owned count directly from
    /// [`DualPool`] so `create_fitting` / `whole` conserve exact physical HBM (`ro + rw == N`).
    pub(crate) fn subregion_segments(
        &self,
        subregion: ArenaSubregion,
    ) -> Option<(&[CacheSegment], u32)> {
        let segments = self.device.as_ref()?.segments.as_ref()?;
        match (&segments.dual, subregion) {
            (Some(dual), ArenaSubregion::Immutable) => {
                let held = (dual.pool.owned_count(Subregion::Immutable) as u32)
                    .min(dual.ro_table_segments.len() as u32);
                Some((&dual.ro_table_segments, held))
            }
            (Some(dual), ArenaSubregion::Mutable) => {
                let held = (dual.pool.owned_count(Subregion::Mutable) as u32)
                    .min(dual.rw_table_segments.len() as u32);
                Some((&dual.rw_table_segments, held))
            }
            (Some(dual), ArenaSubregion::Main) => {
                Some((&segments.segments, dual.pool.total_held() as u32))
            }
            (None, _) => Some((&segments.segments, segments.released_from)),
        }
    }

    /// The physical bytes the arena maps on the device; a sleeping rank's segments are not in it.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        match &self.device {
            None => 0,
            Some(_) if self.is_dual() => {
                self.immutable_held_bytes() + self.mutable_held_bytes() + self.step_bytes
            }
            Some(_) => self.held_bytes() + self.step_bytes,
        }
    }

    /// The bytes of the region's memory the arena holds now (module documentation, "The held
    /// extent"): of a single split arena the units of `[0, held)`, of a dual arena the unified
    /// upper extent covering mapped `ImmutableArena` and `MutableArena` pages, and the whole
    /// region of any unsplit arena.
    pub(crate) fn held_bytes(&self) -> u64 {
        if self.is_dual() {
            return self.unified_extent_bytes();
        }
        match self
            .device
            .as_ref()
            .and_then(|device| device.segments.as_ref())
        {
            Some(segments) => {
                u64::from(segments.first_unit(segments.released_from)) * self.unit_bytes
            }
            None => self.region_bytes(),
        }
    }

    /// The arena's [`Extent`], which follows every change of the segments it holds.
    pub(crate) fn extent(&self) -> Extent {
        self.extent.clone()
    }

    /// The device address of byte `offset` of the arena, or `0` for an arena of no device, whose
    /// views are meta tensors and whose addresses are never read.
    pub(crate) fn address(&self, offset: u64) -> u64 {
        self.device
            .as_ref()
            .map_or(0, |device| device.storage.address() + offset)
    }

    /// Pure bounds check used by [`Self::range`]: returns `Some(in_region)` when `[offset,
    /// offset + bytes)` lies wholly inside mapped arena memory (`in_region = true`) or wholly
    /// inside step pages (`in_region = false`), and `None` when it overflows or touches a
    /// `GuardPage` / unmapped gap / out-of-bounds region.
    fn classify_range(&self, offset: u64, bytes: u64) -> Option<bool> {
        let last = offset.checked_add(bytes)?;
        let step_start = self.step_va_start();
        let step_end = step_start.checked_add(self.step_bytes)?;
        if offset >= step_start && last <= step_end {
            return Some(false);
        }
        let in_region = if self.is_dual() {
            let ro_held = self.immutable_held_bytes();
            let mut_start = self.mut_va_start();
            let mut_end = mut_start.checked_add(self.mutable_held_bytes())?;
            last <= ro_held || (offset >= mut_start && last <= mut_end)
        } else {
            last <= self.held_bytes()
        };
        in_region.then_some(true)
    }

    /// A lease of the `bytes` from byte `offset` of the arena, checked to lie in memory the
    /// arena maps: in single-arena mode `[0, held)` or `[region, region + step_bytes)`; in dual
    /// mode `[0, ro_held)`, `[mut_va_start, mut_va_start + rw_held)`, or
    /// `[step_va_start, step_va_start + step_bytes)` — never `GuardPage` or a given-back segment.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Result<Lease> {
        let device = self.device()?;
        let step_start = self.step_va_start();
        let step_end = step_start + self.step_bytes;
        let Some(in_region) = self.classify_range(offset, bytes) else {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside what the arena maps (step pages \
                 [{step_start}, {step_end}))"
            )));
        };
        let lease = if in_region {
            self.extent.lease()?
        } else {
            device.storage.lease()
        };
        Ok(lease.narrow(device.storage.address() + offset, bytes)?)
    }

    /// The `bytes` from the arena's first byte, as its storage states its reserved range: the
    /// region, the step pages after it and the spare segments past them all lie in it.
    ///
    /// # Errors
    ///
    /// An arena of no device, or `bytes` past the reservation.
    pub(crate) fn reserved(&self, bytes: u64) -> Result<DeviceRange> {
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Invalid("a range past the address space".into()))?;
        Ok(self.device()?.storage.range().slice(0, bytes)?)
    }

    /// The arena's view: what a kernel addresses its pages through.
    pub(crate) fn view(&self) -> View {
        View {
            address: self.address(0),
            offset: 0,
            bytes: self.bytes(),
            device: self.device_id(),
            lease: self.device.as_ref().map(|device| device.storage.lease()),
        }
    }

    /// The byte span an appended class's page tables and per-page state address:
    /// `[0, step_va_start())` in `"off"` (single region) and `"always"` (immutable + guard +
    /// mutable regions), excluding step pages so epochs with different step widths share one
    /// per-page shape.
    pub(crate) fn appended_bytes(&self) -> u64 {
        self.step_va_start()
    }

    /// The view of the byte span an appended class's page tables address
    /// ([`Self::appended_bytes`]), which each appended class's blocks are lent
    /// ([`super::Blocks`]).
    pub(crate) fn region_view(&self) -> View {
        View {
            bytes: self.appended_bytes(),
            ..self.view()
        }
    }

    /// The arena's view up to byte `end`, past [`Self::bytes`] when it reaches step pages in a
    /// spare segment ([`Spare`]): what the forwards of a shape whose step pages lie there address
    /// every page through.
    pub(crate) fn view_through(&self, end: u64) -> View {
        View {
            bytes: end.max(self.bytes()),
            ..self.view()
        }
    }

    /// The bytes of storage [`Self::spare`] maps for `bytes` of step pages: whole multiples of
    /// the device's allocation granularity, or `bytes` for an arena of no device.
    ///
    /// # Errors
    ///
    /// The driver's refusal to state the granularity.
    pub(crate) fn spare_bytes(&self, bytes: u64) -> Result<u64> {
        match &self.device {
            Some(device) => {
                let granularity = platform::PhysicalAllocation::granularity(device.device)?;
                Ok(bytes.next_multiple_of(granularity as u64))
            }
            None => Ok(bytes),
        }
    }

    /// Maps `bytes` of storage of this process at the start of a free spare segment (module
    /// documentation, "Spare segments"), for the step pages of a shape past the arena's own,
    /// and returns it: the storage is unmapped and freed when the value drops. Unless `map`, or
    /// on an arena of no device, it maps nothing and states where such pages would lie past the
    /// arena's view: what a shape measured over meta tensors addresses, which reads no byte.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an arena that reserved no spare segment or whose spare
    /// segments are held, or for more bytes than a spare segment reserves; the driver's
    /// refusal of the storage, such as a device out of memory.
    pub(crate) fn spare(&self, bytes: u64, map: bool, tokens: u32) -> Result<Spare> {
        let bytes = self.spare_bytes(bytes)?;
        let device = match &self.device {
            Some(device) if map => device,
            _ => {
                return Ok(Spare {
                    storage: None,
                    index: 0,
                    offset: self.bytes().next_multiple_of(super::layout::MAX_ALIGN),
                    bytes,
                    tokens,
                });
            }
        };
        let segments = device
            .segments
            .as_ref()
            .filter(|segments| !segments.spares.is_empty())
            .ok_or_else(|| {
                Error::Unsupported(
                    "the arena reserved no addresses for step pages past its own".into(),
                )
            })?;

        // The spares lie after the parts, back to back.
        let mut offset: u64 = segments.parts.iter().map(|part| part.length as u64).sum();
        for (spare, &length) in segments.spares.iter().enumerate() {
            let index = segments.parts.len() + spare;
            if device.storage.segment_mapped(index)? {
                offset += length as u64;
                continue;
            }
            if bytes > length as u64 {
                return Err(Error::Unsupported(format!(
                    "step pages of {bytes} bytes past the arena's, more than the {length} its \
                     spare segment reserves"
                )));
            }
            let length = usize::try_from(bytes)
                .map_err(|_| Error::Invalid("step pages larger than memory".into()))?;
            device.storage.create_within(index, length)?;
            platform::trace::spare(
                true,
                device.device.0,
                index,
                (device.storage.address() + offset, bytes),
                tokens,
            );
            tracing::info!(
                device = device.device.0,
                spare,
                bytes,
                "mapped step pages past the arena's in a spare segment"
            );
            return Ok(Spare {
                storage: Some(Arc::clone(&device.storage)),
                index,
                offset,
                bytes,
                tokens,
            });
        }
        Err(Error::Unsupported(format!(
            "the arena's {} spare segments hold the step pages of other shapes",
            segments.spares.len()
        )))
    }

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
        let (
            indices,
            key_parts,
            park_tail,
            park_tail_front,
            release_parked_indices,
            released,
            held,
            wait_ro,
        ) = match (&mut segments.dual, DualShell::subregion_of(subregion)) {
            (Some(dual), Some(sub)) => {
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
                let mut key_parts: Vec<usize> =
                    Vec::with_capacity(release_parked_indices.len() + release_mapped_count);
                for &fi in &release_parked_indices {
                    if let Some(&id) = pre_free_ids.get(fi)
                        && let Some(meta) = dual.meta.get(&id)
                    {
                        key_parts.push(meta.part_index);
                    }
                }
                for offset in 0..release_mapped_count {
                    if let Some(&id) = pre_mapped_ids.get(mapped_after + offset)
                        && let Some(meta) = dual.meta.get(&id)
                    {
                        key_parts.push(meta.part_index);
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
                let indices: Vec<usize> =
                    (release_mapped_start..release_mapped_start + release_mapped_count).collect();
                let park_tail = (park_tail_count > 0).then_some((park_tail_start, park_tail_count));
                let park_tail_front = sub == Subregion::Immutable;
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
                    indices,
                    key_parts,
                    park_tail,
                    park_tail_front,
                    release_parked_indices,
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
                let indices: Vec<usize> = (first..from).map(|index| index as usize).collect();
                let key_parts = indices.clone();
                let released = first_unit_of(seg_list, from) - first_unit_of(seg_list, first);
                segments.released_from = first;
                // The extent shrinks before the segments are unmapped: every step issued from here
                // on refuses an entry of them.
                let held = u64::from(first_unit_of(seg_list, first)) * unit_bytes;
                self.extent.set(held);
                (
                    indices,
                    key_parts,
                    None,
                    false,
                    Vec::new(),
                    released,
                    held,
                    false,
                )
            }
        };

        Ok(Some(SplitRelease {
            device: device.device,
            peers: device.peers.clone(),
            parts: segments.parts.clone(),
            dual_storage: segments.dual_storage,
            storage: Arc::clone(&device.storage),
            indices,
            key_parts,
            park_tail,
            park_tail_front,
            release_parked_indices,
            first,
            units: released,
            extent: self.extent.clone(),
            held,
            wait_ro,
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

        let (from, count, indices, first, bytes, dual_ro, park_into_free) =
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
                    (owned, target, indices, first, bytes, dual_ro, park)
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
                    (from, count, indices, first, bytes, false, None)
                }
            };

        Ok(Some(SplitRestore {
            device: device.device,
            peers: device.peers.clone(),
            parts: segments.parts.clone(),
            dual_storage: segments.dual_storage,
            dual_ro,
            park_into_free,
            storage: Arc::clone(&device.storage),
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

/// Detached segment-release work returned by [`Arena::detach_release_subregion`].
pub(crate) struct SplitRelease {
    device: DeviceId,
    peers: Vec<DeviceId>,
    parts: Vec<SegmentPart>,
    dual_storage: bool,
    storage: Arc<Storage>,
    indices: Vec<usize>,
    /// Exact `parts` indices whose retained Storage Server keys must be dropped (covering both
    /// mapped handles in `indices` and parked handles in `release_parked_indices`).
    key_parts: Vec<usize>,
    /// Borrowed peer tail range `(start, count)` to park back into `DualMapping::parked` before
    /// unmapping owned segments (matches `DualPool::detach` Step 2).
    park_tail: Option<(usize, usize)>,
    park_tail_front: bool,
    /// Parked free-pool indices to release (matches `DualPool::detach` Step 1).
    release_parked_indices: Vec<usize>,
    first: u32,
    units: u32,
    /// The arena's extent, already shrunk to `held` bytes: the launches issued before it shrank
    /// may still lease the units given back.
    extent: Extent,
    held: u64,
    wait_ro: bool,
    /// In-flight GPU publish/fill/copy `Event<Pending>` handles detached from `KvStorage` so
    /// [`Self::run`] awaits and releases their leases outside `KvStorage`'s mutex before
    /// `Extent::wait_returned` / `wait_ro_returned`.
    pending_work: Mutex<Vec<platform::Event<platform::Pending>>>,
}

/// How long a give-back waits for the launches that still lease its units: a replay or an eager
/// forward ends in milliseconds, so one that has not ended by then is stuck, and the give-back is
/// refused rather than unmap memory it may still write.
const RETURN_BOUND: Duration = Duration::from_secs(60);

/// Maximum mapped segments unmapped per chunk inside [`SplitRelease::run`] so concurrent serving
/// steps and in-process `LocalCopy` transfers interleave cleanly through `driver_gate` (matching
/// `reclaim::MAX_RECLAIM_RELEASE_CHUNK`).
const RELEASE_CHUNK_SEGMENTS: usize = 32;

/// Splits `(indices, key_parts)` into bounded chunks of at most `max_segments` mapped segments
/// each, attaching parked-only `key_parts` (indices not in `indices`) to the first chunk so every
/// mapped segment and every Storage Server key is released once without monolithic VMM stalls.
fn partition_release_chunks(
    indices: &[usize],
    key_parts: &[usize],
    max_segments: usize,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let chunk_size = max_segments.max(1);
    if indices.is_empty() {
        return if key_parts.is_empty() {
            Vec::new()
        } else {
            vec![(Vec::new(), key_parts.to_vec())]
        };
    }
    let mapped_set: std::collections::HashSet<usize> = indices.iter().copied().collect();
    let key_set: std::collections::HashSet<usize> = key_parts.iter().copied().collect();
    let parked_only: Vec<usize> = key_parts
        .iter()
        .copied()
        .filter(|idx| !mapped_set.contains(idx))
        .collect();
    let mut chunks = Vec::with_capacity(indices.len().div_ceil(chunk_size));
    for (chunk_idx, seg_chunk) in indices.chunks(chunk_size).enumerate() {
        let mut keys = Vec::with_capacity(
            seg_chunk.len() + if chunk_idx == 0 { parked_only.len() } else { 0 },
        );
        if chunk_idx == 0 {
            keys.extend_from_slice(&parked_only);
        }
        for &idx in seg_chunk {
            if key_set.contains(&idx) {
                keys.push(idx);
            }
        }
        chunks.push((seg_chunk.to_vec(), keys));
    }
    chunks
}

impl SplitRelease {
    /// Attaches in-flight GPU work detached from `KvStorage` so [`Self::run`] awaits and releases
    /// their leases outside `KvStorage`'s mutex before unmapping any retiring segments.
    pub(crate) fn with_pending_work(&mut self, work: Vec<platform::Event<platform::Pending>>) {
        service::lock(&self.pending_work).extend(work);
    }

    /// Executes the linear detach plan emitted by [`DualPool::detach`] (or single-arena release)
    /// once no launch leases the retiring range ([`Extent::wait_returned`] /
    /// [`Extent::wait_ro_returned`]).
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let began = std::time::Instant::now();
        let pending = std::mem::take(&mut *service::lock(&self.pending_work));
        for event in pending {
            event.wait()?;
        }
        if self.wait_ro {
            self.extent.wait_ro_returned(self.held, RETURN_BOUND)?;
        } else {
            self.extent.wait_returned(self.held, RETURN_BOUND)?;
        }
        // Step 1 (matching `DualPool::detach`): release subregion-owned parked handles first.
        if !self.release_parked_indices.is_empty() {
            self.storage
                .release_parked_indices(&self.release_parked_indices)?;
        }
        // Step 2: park borrowed peer tail handles back into `DualMapping::parked`.
        let mut parked_back = 0usize;
        if let Some((start, count)) = self.park_tail {
            self.storage
                .park_range(start, count, self.park_tail_front, true)?;
            parked_back = count;
        }
        // Step 3: unmap subregion-owned mapped tail segments and drop released Storage Server keys
        // in bounded chunks (`RELEASE_CHUNK_SEGMENTS`) so concurrent serving steps and `LocalCopy`
        // transfers interleave through `driver_gate` instead of stalling behind one monolithic
        // unmap.
        let chunks =
            partition_release_chunks(&self.indices, &self.key_parts, RELEASE_CHUNK_SEGMENTS);
        let total_chunks = chunks.len();
        if !chunks.is_empty() {
            let config = SegmentedConfig {
                name: ARENA,
                device: self.device,
                parts: &self.parts,
                access: &self.peers,
                // Releasing or restoring retained parts reserves no addresses.
                spares: &[],
                dual: self.dual_storage,
            };
            for (chunk_idx, (seg_chunk, key_chunk)) in chunks.into_iter().enumerate() {
                owner.release_segments_with_keys(&config, &self.storage, &seg_chunk, &key_chunk)?;
                if chunk_idx + 1 < total_chunks {
                    std::thread::yield_now();
                }
            }
        }

        tracing::info!(
            first = self.first,
            segments = self.indices.len(),
            parked = self.release_parked_indices.len(),
            parked_back,
            units = self.units,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "gave back segments of the arena"
        );
        Ok(())
    }
}

/// Detached segment-restore work returned by [`Arena::prepare_restore_subregion`].
pub(crate) struct SplitRestore {
    device: DeviceId,
    peers: Vec<DeviceId>,
    parts: Vec<SegmentPart>,
    dual_storage: bool,
    dual_ro: bool,
    /// When `Some(front)`, park newly created handles into `DualMapping::parked` right after
    /// creation (`front` selects front/back) instead of leaving them mapped directly.
    park_into_free: Option<bool>,
    storage: Arc<Storage>,
    indices: Vec<usize>,
    from: u32,
    count: u32,
    /// The byte range of the arena the segments hold.
    range: (u64, u64),
}

/// Maximum segments processed per chunk inside [`SplitRestore::run`] so concurrent serving steps
/// interleave cleanly through the single in-process `driver_gate`.
const GROW_CHUNK_SEGMENTS: usize = 8;

impl SplitRestore {
    /// The held-segment count to commit once [`Self::run`] succeeds.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Whether [`Self::run`] parks restored handles into `free_slots` (`Some(front)`) rather than
    /// leaving them mapped directly (`None`).
    pub(crate) fn parked(&self) -> Option<bool> {
        self.park_into_free
    }

    /// Exact `Segments::parts` indices created (and published to Storage Server) by [`Self::run`].
    pub(crate) fn part_indices(&self) -> &[usize] {
        &self.indices
    }

    /// Creates the segments again at their addresses in small [`GROW_CHUNK_SEGMENTS`]-segment
    /// slices (yielding between slices so concurrent live decode never stalls behind a large VMM
    /// batch), then either parks them into the free pool (`park_into_free.is_some()`) or zeroes
    /// them on `stream` and synchronizes it (via `Lease<ReadWrite>` for hardware-RO `DualReadOnly`
    /// segments). Any mid-batch failure atomically rolls back every slice created so far.
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage, stream: &Stream) -> Result<()> {
        let began = std::time::Instant::now();
        let config = SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            // Releasing or restoring retained parts reserves no addresses.
            spares: &[],
            dual: self.dual_storage,
        };

        // Unsegmented dual `kv_rw` restores (`column = 3`, `!self.dual_ro && self.dual_storage`)
        // pass the full batch to `owner.restore_segments` in ONE call so `StorageClient` acquires
        // slabs / submits one `AllocateBatch` in a single round-trip.
        let batch_allocate_whole = self.dual_storage && !self.dual_ro;

        if let Some(park_front) = self.park_into_free {
            let mut created: Vec<usize> = Vec::with_capacity(self.indices.len());
            let mut parked = 0usize;
            if batch_allocate_whole {
                owner.restore_segments(&config, &self.storage, &self.indices)?;
                created.extend_from_slice(&self.indices);
            }
            // When parking at the front (`Immutable`), process chunks in reverse and pass
            // `reverse = true` to `park_range` so `DualMapping::parked` preserves exact ascending
            // `handle_id` order matching `DualPool::free_slots`.
            let chunks: Vec<&[usize]> = if park_front {
                self.indices.chunks(GROW_CHUNK_SEGMENTS).rev().collect()
            } else {
                self.indices.chunks(GROW_CHUNK_SEGMENTS).collect()
            };
            let chunk_count = chunks.len();
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for &index in chunk {
                    match runs.last_mut() {
                        Some((start, len)) if *start + *len == index => *len += 1,
                        _ => runs.push((index, 1)),
                    }
                }
                if park_front {
                    runs.reverse();
                }
                let slice_res: Result<()> = (|| {
                    if !batch_allocate_whole {
                        owner.restore_segments(&config, &self.storage, chunk)?;
                        created.extend_from_slice(chunk);
                    }
                    for &(start, len) in &runs {
                        self.storage
                            .park_range(start, len, park_front, park_front)?;
                        parked += len;
                    }
                    Ok(())
                })();
                if let Err(error) = slice_res {
                    let mut undo_errors = Vec::new();
                    if parked > 0
                        && let Err(undo) = self.storage.release_parked(parked, park_front)
                    {
                        undo_errors.push(format!("release_parked({parked}): {undo}"));
                    }
                    if !created.is_empty()
                        && let Err(undo) = owner.release_segments(&config, &self.storage, &created)
                    {
                        undo_errors.push(format!("release_segments: {undo}"));
                    }
                    if !undo_errors.is_empty() {
                        return Err(Error::Invariant(format!(
                            "a parked wake failed ({error}), and rolling back restored segments \
                             failed too ({})",
                            undo_errors.join("; ")
                        )));
                    }
                    return Err(error);
                }
                if ci + 1 < chunk_count {
                    std::thread::yield_now();
                }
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
        let mut created: Vec<usize> = Vec::with_capacity(self.indices.len());
        if batch_allocate_whole {
            owner.restore_segments(&config, &self.storage, &self.indices)?;
            created.extend_from_slice(&self.indices);
        }
        let mut offset = first;
        let chunk_count = self.indices.len().div_ceil(GROW_CHUNK_SEGMENTS);
        for (ci, chunk) in self.indices.chunks(GROW_CHUNK_SEGMENTS).enumerate() {
            let chunk_start = offset;
            let slice_res: Result<u64> = (|| {
                if !batch_allocate_whole {
                    owner.restore_segments(&config, &self.storage, chunk)?;
                    created.extend_from_slice(chunk);
                }
                // Zero each restored segment in this slice at its mapped base address before yielding.
                let mut filled = platform::Event::recording(stream);
                let mut pos = chunk_start;
                for &index in chunk {
                    let length = self.parts[index].length as u64;
                    if self.dual_ro {
                        let write = self.storage.write_lease_at(pos, length)?;
                        filled.join(platform::fill_u8(&write, 0, stream)?)?;
                    } else {
                        let range = self.storage.lease().slice(pos, length)?;
                        filled.join(platform::fill_u8(&range, 0, stream)?)?;
                    }
                    pos += length;
                }
                filled.wait()?;
                Ok(pos)
            })();
            match slice_res {
                Ok(next_offset) => offset = next_offset,
                Err(error) => {
                    if !created.is_empty() {
                        owner
                            .release_segments(&config, &self.storage, &created)
                            .map_err(|undo| {
                                Error::Invariant(format!(
                                    "a wake failed ({error}), and giving the segments it restored \
                                     back failed too ({undo})"
                                ))
                            })?;
                    }
                    return Err(error);
                }
            }
            if ci + 1 < chunk_count {
                std::thread::yield_now();
            }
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
    /// [`Self::run`] before [`Cache::commit_wake`] is applied, used by [`WeightBinding::create_of`]
    /// when a sibling rank fails mid-round (e.g. `Quota` deferral) so all ranks remain strictly
    /// lockstep in `DualPool` ownership.
    pub(crate) fn rollback(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let config = SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            spares: &[],
            dual: self.dual_storage,
        };
        if let Some(park_front) = self.park_into_free {
            self.storage
                .release_parked(self.indices.len(), park_front)?;
        }
        owner.release_segments(&config, &self.storage, &self.indices)
    }

    /// Zero-copy imports existing retained predecessor segments in `[from, count)` without
    /// allocating new physical memory or zeroing live prefix-cache contents, returning the new
    /// contiguous held segment count (`from + imported`).
    pub(crate) fn run_import(&self, owner: &dyn ExclusiveStorage) -> Result<u32> {
        let began = std::time::Instant::now();
        let config = SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            spares: &[],
            dual: self.dual_storage,
        };
        let imported = owner.import_existing_segments(&config, &self.storage, &self.indices)?;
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

/// Step pages of a shape past the arena's own: storage of this process mapped at the start of
/// a spare segment ([`Arena::spare`]), from byte `offset` of the arena. Dropping it unmaps and
/// frees the storage, so its holders keep it until nothing addresses it: until every graph
/// captured over it is released and the device passed its last replay.
pub(crate) struct Spare {
    /// The arena's storage, which the spare is a segment of; `None` for an arena of no device.
    storage: Option<Arc<Storage>>,
    /// The spare segment's index in the storage.
    index: usize,
    /// The byte of the arena the storage starts at.
    offset: u64,
    /// The bytes mapped there.
    bytes: u64,
    /// The spare pages of the shape the step pages are for, which the memory trace states.
    tokens: u32,
}

impl Spare {
    /// Whether storage is mapped for the spare: `false` for one of an arena of no device or
    /// measured over meta tensors.
    pub(crate) fn mapped(&self) -> bool {
        self.storage.is_some()
    }

    /// The byte of the arena the spare's storage starts at.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// The bytes of storage mapped there.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Spare {
    fn drop(&mut self) {
        let Some(storage) = &self.storage else {
            return;
        };
        platform::trace::spare(
            false,
            storage.device().map_or(-1, |device| device.0),
            self.index,
            (storage.address() + self.offset, self.bytes),
            self.tokens,
        );
        match storage.release_segments(&[self.index]) {
            Ok(()) => tracing::info!(
                bytes = self.bytes,
                "released step pages past the arena's from a spare segment"
            ),
            // The addresses stay reserved, so the storage is freed with the arena's at the
            // latest; the segment is not handed out while it is mapped.
            Err(error) => tracing::error!(%error, "a spare segment's step pages were not released"),
        }
    }
}

impl std::fmt::Debug for Spare {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Spare")
            .field("offset", &self.offset)
            .field("bytes", &self.bytes)
            .finish()
    }
}

/// The range of device addresses an arena's pages lie in, as a forward is lent it: the views a
/// kernel reads and writes pages through are tensors over it, each holding the view's lease.
///
/// The lease keeps the arena's reservation, and for a shape whose step pages lie in a spare
/// segment, that segment ([`Spare`]): a graph captured over the view addresses the arena's base,
/// and keeps them mapped while it can replay. The pages a kernel reaches through a device
/// table's index inside them are the buffer pool's to give out and take back.
#[derive(Clone, Debug)]
pub struct View {
    /// The address of the arena's first byte; `0` for an arena of no device, whose tensors are
    /// meta tensors and whose addresses are never read.
    address: u64,
    /// The byte of the arena its first byte is.
    offset: u64,
    /// The bytes it spans.
    bytes: u64,
    device: Option<DeviceId>,
    /// The lease of the memory the view spans; `None` for an arena of no device.
    lease: Option<Lease>,
}

impl View {
    /// The bytes the view spans.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The byte of the arena the view's first byte is.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// The view of the `bytes` from byte `offset` of this one, which addresses its pages from
    /// that byte, under the same lease.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Self {
        Self {
            address: match self.device {
                Some(_) => self.address + offset,
                None => 0,
            },
            offset: self.offset + offset,
            bytes: bytes.min(self.bytes.saturating_sub(offset)),
            device: self.device,
            lease: self.lease.clone(),
        }
    }

    /// This view under `lease`, which covers it: a shape's view through step pages in a spare
    /// segment, leased from the spare so the segment stays mapped while a graph over the view
    /// can replay.
    pub(crate) fn leased(self, lease: Lease) -> Self {
        Self {
            lease: Some(lease),
            ..self
        }
    }

    /// The tensor of `shape` elements of `dtype` at `address`, `strides` elements apart, over
    /// the view's memory: a tensor of the view's device holding the lease narrowed to the bytes
    /// it spans, or a meta tensor for an arena of no device.
    fn tensor(
        &self,
        address: u64,
        shape: &[usize],
        strides: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        let (Some(device), Some(lease)) = (self.device, &self.lease) else {
            return Ok(ops::meta_strided_at(address, shape, strides, dtype)?);
        };
        let size = ops::abi::bytes(dtype).unwrap_or(1);
        let last: usize = shape
            .iter()
            .zip(strides)
            .map(|(&extent, &stride)| extent.saturating_sub(1) * stride)
            .sum();
        let span = if shape.iter().product::<usize>() == 0 {
            0
        } else {
            (last as u64 + 1) * size
        };
        let window = lease.narrow(address, span)?;
        // A captured graph addresses this window for as long as it can replay.
        platform::trace::view(address, span, self.offset + (address - self.address));
        // SAFETY: the view lies inside the arena's memory, which the window's lease keeps
        // mapped; what writes its pages is ordered by the buffer pool's stamps.
        Ok(unsafe {
            ops::external_strided(
                &window,
                shape,
                strides,
                dtype,
                &ops::cuda(device.0 as usize),
            )
        }?)
    }

    /// The arena as `dtype` elements, `[bytes / size]`: what a recurrent kernel addresses by the
    /// page columns' byte offsets (`hlse::context::Field::arena`).
    ///
    /// # Errors
    ///
    /// An element type of no whole-byte width.
    pub(crate) fn typed(&self, dtype: DType) -> Result<Tensor> {
        let size = ops::abi::bytes(dtype)
            .filter(|size| *size > 0)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "an arena view of {} elements",
                    ops::abi::name(dtype)
                ))
            })?;
        let elements = (self.bytes / size) as usize;
        // Meta views carry a non-null aligned address so planning walks over a meta arena satisfy
        // native `hlse_plan` non-null/alignment checks without reading any address.
        let address = match self.device {
            Some(_) => self.address,
            None => ops::allocator::ALIGNMENT,
        };
        self.tensor(address, &[elements], &[1], dtype)
    }

    /// `shape` elements of `dtype` from byte `offset`, `strides` elements apart: one field of
    /// every page of a class.
    ///
    /// # Errors
    ///
    /// What the tensor library refuses of the view.
    pub(crate) fn strided(
        &self,
        offset: u64,
        shape: &[usize],
        strides: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        // Meta views start at one alignment unit so planning walks over a meta arena satisfy
        // native `hlse_plan` non-null/alignment checks while preserving each field's offset.
        let address = match self.device {
            Some(_) => self.address + offset,
            None => ops::allocator::ALIGNMENT + offset,
        };
        // The caller computed the shape from the view's bytes, so the strides reach no byte past
        // it.
        self.tensor(address, shape, strides, dtype)
    }
}

/// Checks an arena of `units` units of `unit_bytes`: one unit at least, of bytes.
fn check(units: u32, unit_bytes: u64) -> Result<()> {
    if units == 0 || unit_bytes == 0 {
        return Err(Error::Invalid(
            "an arena needs units of bytes to place pages in".into(),
        ));
    }
    Ok(())
}

/// What [`split`] takes: the storage, its segments, the primary/immutable runs, the mutable runs
/// (in `"always"` mode), and the byte ranges created for this rank (`(offset, bytes, is_dual_ro)`).
type Split = (
    Arc<Storage>,
    Option<Segments>,
    Vec<CachePlaneRun>,
    Vec<CachePlaneRun>,
    Vec<(u64, u64, bool)>,
);

/// Warm initial `MutableArena` seed budget for a dual-arena pool of `total` physical segments.
pub(crate) fn warm_rw_segments(total: u32) -> u32 {
    if total == 0 {
        return 0;
    }
    if total == 1 {
        return 1;
    }
    (total / 4).clamp(1, 1024).min(total - 1)
}

/// Computes initial `(target_ro, target_rw)` segment counts summing to `target_total` for a
/// dual-arena (`"always"`) rank whose full region spans `units` segments and currently holds
/// `existing = (existing_ro, existing_rw)` segments in the buffer pool's segment tables.
pub(crate) fn initial_dual_seed(
    units: u32,
    (existing_ro, existing_rw): (u32, u32),
    target_total: u32,
) -> (u32, u32) {
    if target_total == 0 {
        return (0, 0);
    }
    if existing_ro == 0 && existing_rw == 0 {
        let warm_rw = warm_rw_segments(units);
        let rw = if target_total >= 2 {
            (target_total - 1).min(warm_rw)
        } else {
            target_total
        };
        (target_total.saturating_sub(rw), rw)
    } else {
        let warm_rw = warm_rw_segments(target_total);
        let ideal_ro = target_total.saturating_sub(warm_rw);
        let ro = ideal_ro
            .max(existing_ro)
            .min(target_total.saturating_sub(existing_rw));
        (ro, target_total.saturating_sub(ro))
    }
}

/// Takes the arena of `parts` segments of units of `unit_bytes` and `step_bytes` of step pages,
/// keyed by `epoch`, the rank's own, on `device`, which `peers` address, from `owner`, honoring
/// `protection` (`"always"` or `"off"`).
fn split(
    (parts, unit_bytes, step_bytes, epoch): (&[PlaneSegment], u64, u64, u64),
    protection: ArenaProtection,
    guard_bytes: u64,
    (device, peers, spare): (DeviceId, &[DeviceId], usize),
    owner: &dyn ExclusiveStorage,
) -> Result<Split> {
    let count = parts.len();
    let dual_storage = protection.mode == WriteProtection::Always;
    let region_bytes: u64 = parts
        .iter()
        .map(|part| u64::from(part.segment.units) * unit_bytes)
        .sum();

    let requested_total = parts.iter().filter(|p| p.create).count() as u32;
    let ro_create_cap = match (protection.mode, protection.initial_rw_segments) {
        (WriteProtection::Always, Some(_)) => count as u32,
        (WriteProtection::Always, None) => {
            initial_dual_seed(count as u32, (0, 0), requested_total).0
        }
        (WriteProtection::Off, _) => count as u32,
    };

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

    // Step pages: one part keyed by the rank's own epoch, which no other epoch maps.
    if step_bytes > 0 {
        segment_parts.push(SegmentPart {
            length: step_bytes as usize,
            column: 1,
            segment: CacheSegment {
                epoch,
                ordinal: 0,
                units: 1,
            },
            create: true,
            kind: SegmentKind::ReadWrite,
            local: false,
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
        dual: dual_storage,
    };
    // Request exact reclaim for all physical allocations `Arena::open` is about to make across
    // EVERY write-protection mode (`Off`, `Trial`, `Always`): own-epoch retained parts (such as
    // `step_pages` — up to multi-GB at 128K context — or cross-layout segments) plus local
    // `MutableArena` segments in `"always"` mode (recurrent `spares` are VA-only reservations with
    // zero initial physical backing) BEFORE `owner.segmented(&config)` maps any predecessor
    // segments, so the predecessor frees the full exact deficit from unshared tail segments before
    // any segment enters `epochs = [predecessor, successor]`.
    {
        let existing_ro = parts.iter().filter(|p| p.existing).count() as u32;
        let rw_bytes: u64 = if protection.mode == WriteProtection::Always {
            let planned_rw = match protection.initial_rw_segments {
                Some(rw_n) => rw_n.min(count as u32) as usize,
                None => {
                    let planned_ro = existing_ro.max(ro_create_cap.min(requested_total));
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
        // Only count physical allocations this `Arena::open` will actually create: `column == 1`
        // (`step_pages`, always newly created for this epoch) plus `column == 0` segments newly
        // minted by this open (`!existing`). Segments already present in the Storage Server table
        // (`existing == true`) are zero-copy imported even on same-epoch rollback where
        // `part.segment.epoch == epoch`.
        let own_retained_bytes: u64 = segment_parts
            .iter()
            .enumerate()
            .filter(|&(idx, p)| {
                !p.local
                    && p.create
                    && match p.column {
                        1 => true,
                        0 => parts.get(idx).is_some_and(|part| !part.existing),
                        _ => false,
                    }
            })
            .map(|(_, p)| p.length as u64)
            .sum();
        let needed_bytes = rw_bytes.saturating_add(own_retained_bytes);
        if needed_bytes > 0 {
            owner.pre_reclaim(device, needed_bytes)?;
        }
    }
    let (storage, mut made) = owner.segmented(&config)?;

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
            owner.restore_segments(&config, &storage, &rw_indices)?;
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
        let mut shell = DualShell {
            pool: DualPool::new(count),
            mut_va_start: region_bytes + guard_bytes,
            meta: HashMap::new(),
            next_handle_id: 1,
            ro_runs: Vec::new(),
            rw_runs: Vec::new(),
            ro_table_segments: Vec::new(),
            rw_table_segments: Vec::new(),
            rw_demand_segments: 0,
            last_detach: None,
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
        shell.sync_views(&all_ro_segments, epoch);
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

    let segments = Segments {
        segments: all_ro_segments,
        own_epoch: epoch,
        released_from,
        parts: segment_parts,
        spares,
        dual_storage,
        dual,
    };
    Ok((storage, Some(segments), runs, runs_rw, created))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Arena, ArenaProtection, Extent};

    /// A give-back waits for the launches whose lease reaches its units, and only for those: a
    /// launch issued after the extent shrank leases no unit given back. A lease returned on
    /// another thread ends the wait.
    #[test]
    fn a_give_back_waits_for_the_launches_that_lease_its_units() {
        let short = Duration::from_millis(20);
        let extent = Extent::new(64, None);
        let before = extent.lease().unwrap();

        // The arena gives back the units from byte 48: the launch issued before still leases
        // them, one issued after does not.
        extent.set(48);
        let after = extent.lease().unwrap();
        assert!(extent.wait_returned(48, short).is_err());

        let returned = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop(before);
        });
        extent.wait_returned(48, Duration::from_secs(10)).unwrap();
        returned.join().unwrap();

        // The later launch's lease ends at the extent: it holds no unit past it.
        extent.wait_returned(48, short).unwrap();
        assert!(extent.wait_returned(40, short).is_err());
        drop(after);
        extent.wait_returned(0, short).unwrap();
    }

    /// `Arena::classify_range` (the exact bounds check behind `Arena::range`) admits ranges wholly
    /// inside mapped sub-arenas or step pages, and refuses `GuardPage` holes, out-of-bounds
    /// offsets, and overflowing spans in both single-arena and dual-arena modes.
    #[test]
    fn arena_classify_range_enforces_single_and_dual_bounds() {
        use proto::config::WriteProtection;

        // Single-arena mode: 4 units of 16 bytes (`region = 64`), 32 bytes of step pages `[64, 96)`.
        let single = Arena::meta(
            4,
            16,
            32,
            ArenaProtection {
                mode: WriteProtection::Off,
                initial_rw_segments: None,
                defer_shared_prefix: None,
            },
        )
        .unwrap();
        assert_eq!(single.classify_range(0, 64), Some(true));
        assert_eq!(single.classify_range(64, 32), Some(false));
        assert_eq!(single.classify_range(56, 16), None, "straddles region/step");
        assert_eq!(single.classify_range(64, 40), None, "past step pages");
        assert_eq!(single.classify_range(u64::MAX, 2), None, "overflowing span");

        // Dual-arena mode: `[0, region) | GuardPage(guard) | [mut_start, mut_start + region) | step`.
        let dual = Arena::meta(
            4,
            super::super::layout::MAX_ALIGN,
            4096,
            ArenaProtection {
                mode: WriteProtection::Always,
                initial_rw_segments: None,
                defer_shared_prefix: None,
            },
        )
        .unwrap();
        let region = dual.region_bytes();
        let guard = dual.guard_bytes();
        let mut_start = dual.mut_va_start();
        let step_start = dual.step_va_start();
        assert_eq!(dual.classify_range(0, region), Some(true));
        assert_eq!(dual.classify_range(mut_start, region), Some(true));
        assert_eq!(dual.classify_range(step_start, 4096), Some(false));
        assert_eq!(dual.classify_range(region, guard), None, "inside GuardPage");
        assert_eq!(
            dual.classify_range(region - 16, 32),
            None,
            "straddles ImmutableArena into GuardPage"
        );
        assert_eq!(
            dual.classify_range(mut_start - 16, 32),
            None,
            "straddles GuardPage into MutableArena"
        );
        assert_eq!(dual.classify_range(step_start, 4097), None, "past step end");
        assert_eq!(dual.classify_range(u64::MAX, 1), None, "overflowing span");
    }

    /// `initial_dual_seed` conserves exact physical segments (`ro + rw == target_total`), funds
    /// `kv_rw` first on fresh cross-layout opens up to `warm_rw_segments(units)`, and preserves
    /// existing shared tables on same-layout updates.
    #[test]
    fn initial_dual_seed_funds_rw_first_on_fresh_regions_and_preserves_existing() {
        use super::{initial_dual_seed, warm_rw_segments};

        assert_eq!(initial_dual_seed(0, (0, 0), 0), (0, 0));
        assert_eq!(initial_dual_seed(10, (0, 0), 1), (0, 1));
        assert_eq!(warm_rw_segments(7_928), 1_024);
        assert_eq!(initial_dual_seed(7_928, (0, 0), 7_928), (6_904, 1_024));
        assert_eq!(initial_dual_seed(26_900, (0, 0), 991), (1, 990));
        assert_eq!(initial_dual_seed(8_042, (0, 0), 125), (1, 124));
        for total in [2_u32, 3, 4, 8, 10, 64, 1_000] {
            let (ro, rw) = initial_dual_seed(total, (0, 0), total);
            assert_eq!(ro + rw, total, "total={total}");
            assert!(ro >= 1 && rw >= 1, "total={total}");
        }
        assert_eq!(initial_dual_seed(8, (0, 0), 8), (6, 2));
        assert_eq!(initial_dual_seed(10, (0, 0), 10), (8, 2));
        assert_eq!(initial_dual_seed(26_900, (3_400, 958), 4_358), (3_400, 958));
    }

    /// `Extent::wait_ro_returned` drains only launches issued before `ImmutableArena` shrank.
    #[test]
    fn ro_extent_drains_only_pre_shrink_launches() {
        let short = Duration::from_millis(20);
        let extent = Extent::new(128, None);
        extent.set_ro(64);
        let before = extent.lease().unwrap();

        extent.set_ro(48);
        let after = extent.lease().unwrap();
        assert!(extent.wait_ro_returned(48, short).is_err());

        drop(before);
        extent.wait_ro_returned(48, short).unwrap();
        assert!(extent.wait_ro_returned(32, short).is_err());
        drop(after);
        extent.wait_ro_returned(0, short).unwrap();
    }

    /// Regression test for `#711` (`RoToRw` -> `rw_held > rw_owned`) and `#726` (`RwToRo` ->
    /// `ro_held > ro_owned`): across repeated `Grow` rounds that park restored segments into
    /// `free_slots`, `DualShell::plan_restore_parts` skips every `part_index` already retained in
    /// `ro_slots`, `rw_slots`, or `free_slots` so Storage Server `put` never triggers
    /// `ExclusivePutExists`, while keeping direct mapping (`park == None`) when unmigrated.
    #[test]
    fn dual_plan_restore_parts_skips_retained_parked_and_foreign_slots() {
        use std::collections::{HashMap, HashSet};

        use super::{DualShell, PoolHandleMeta};
        use crate::storage::exclusive::CacheSegment;
        use hlse_core::Machine;
        use hlse_core::dual_pool::{DualPool, DualPoolInput, MigrateDir, RetireKind, Subregion};

        let make_shell = |capacity: usize, ro_seed: usize, rw_seed: usize| {
            let mut shell = DualShell {
                pool: DualPool::new(capacity),
                mut_va_start: 1024,
                meta: HashMap::new(),
                next_handle_id: 1,
                ro_runs: Vec::new(),
                rw_runs: Vec::new(),
                ro_table_segments: Vec::new(),
                rw_table_segments: Vec::new(),
                rw_demand_segments: 0,
                last_detach: None,
            };
            let rw_start = shell.pool.rw_start_index();
            for i in 0..ro_seed {
                let seg = CacheSegment {
                    epoch: 2,
                    ordinal: i as u32,
                    units: 1,
                };
                let h = shell.alloc_handle(Subregion::Immutable, seg, i, None);
                shell.pool.take(DualPoolInput::SeedMapped {
                    subregion: Subregion::Immutable,
                    handle: h,
                });
                let _ = shell.pool.next();
            }
            for i in 0..rw_seed {
                let seg = CacheSegment {
                    epoch: 2,
                    ordinal: i as u32,
                    units: 1,
                };
                let h = shell.alloc_handle(Subregion::Mutable, seg, rw_start + i, None);
                shell.pool.take(DualPoolInput::SeedMapped {
                    subregion: Subregion::Mutable,
                    handle: h,
                });
                let _ = shell.pool.next();
            }
            shell
        };

        let park_planned = |shell: &mut DualShell, sub: Subregion, add: u32| -> Vec<usize> {
            let (indices, park) = shell.plan_restore_parts(sub, add);
            let front = park.expect("migrated or parked restore must park into free_slots");
            assert_eq!(front, sub == Subregion::Immutable);
            let rw_start = shell.pool.rw_start_index();
            for &part_index in &indices {
                let slot = match sub {
                    Subregion::Immutable => part_index,
                    Subregion::Mutable => part_index - rw_start,
                };
                let seg = CacheSegment {
                    epoch: 2,
                    ordinal: slot as u32,
                    units: 1,
                };
                let h = shell.alloc_handle(sub, seg, part_index, None);
                shell
                    .pool
                    .take(DualPoolInput::AllocateParked { handle: h, front });
                let _ = shell.pool.next();
            }
            indices
        };

        // Case 1 (`#711`): `RoToRw` moves RO segment 0 into `rw_slots` (`ro_held=0, rw_held=4`,
        // `ro_owned=1, rw_owned=3`). Repeated `Mutable` and `Immutable` restores must never reuse
        // an already-retained `part_index`.
        let mut shell = make_shell(8, 1, 3);
        let rw_start = shell.pool.rw_start_index();
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::CompleteRetire);
        let _ = shell.pool.next();
        assert_eq!((shell.pool.ro_held(), shell.pool.rw_held()), (0, 4));

        assert_eq!(
            park_planned(&mut shell, Subregion::Mutable, 1),
            vec![rw_start + 4]
        );
        assert_eq!(
            park_planned(&mut shell, Subregion::Mutable, 2),
            vec![rw_start + 5, rw_start + 6]
        );
        // `part_index = 0` is still retained inside `rw_slots`, so `Immutable` starts at `1`.
        assert_eq!(park_planned(&mut shell, Subregion::Immutable, 1), vec![1]);
        let unique: HashSet<usize> = shell
            .meta
            .values()
            .map(|m: &PoolHandleMeta| m.part_index)
            .collect();
        assert_eq!(
            unique.len(),
            shell.meta.len(),
            "every live handle must retain a distinct Storage Server part_index"
        );

        // Case 2 (`#726`): `RwToRo` moves 3 RW segments into `ro_slots` (`ro_held=4, ro_owned=1`).
        // Consecutive `Immutable` grow rounds must advance `part_index` past parked handles.
        let mut shell = make_shell(8, 1, 4);
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RwToRo),
            count: 3,
        });
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::CompleteRetire);
        let _ = shell.pool.next();
        assert_eq!((shell.pool.ro_held(), shell.pool.rw_held()), (4, 1));

        assert_eq!(park_planned(&mut shell, Subregion::Immutable, 1), vec![4]);
        assert_eq!(
            park_planned(&mut shell, Subregion::Immutable, 2),
            vec![5, 6]
        );
        let unique: HashSet<usize> = shell.meta.values().map(|m| m.part_index).collect();
        assert_eq!(unique.len(), shell.meta.len());

        // Case 3: Unmigrated `DualPool` (`!has_foreign && mapped == owned`) keeps the direct
        // mapping fast path (`park == None`).
        let shell = make_shell(8, 2, 2);
        let rw_start = shell.pool.rw_start_index();
        assert_eq!(
            shell.plan_restore_parts(Subregion::Immutable, 2),
            (vec![2, 3], None)
        );
        assert_eq!(
            shell.plan_restore_parts(Subregion::Mutable, 2),
            (vec![rw_start + 2, rw_start + 3], None)
        );

        // Case 4 (`#746` Stage 5): after `RoToRw` migrates an `Immutable`-owned segment into
        // `rw_slots`, parked `Mutable`-owned handles in `free_slots` must never be counted as
        // `Immutable`-owned for `premap_initial_buffers`, while `Immutable`-owned handles pushed
        // to the front ARE counted.
        let mut shell = make_shell(8, 1, 2);
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::CompleteRetire);
        let _ = shell.pool.next();
        let _ = park_planned(&mut shell, Subregion::Mutable, 2);
        let ro_front_mutable_only = shell
            .pool
            .free_slots()
            .iter()
            .take_while(|h| h.owner == Subregion::Immutable)
            .count();
        assert_eq!(ro_front_mutable_only, 0);
        let _ = park_planned(&mut shell, Subregion::Immutable, 2);
        let ro_front_with_ro = shell
            .pool
            .free_slots()
            .iter()
            .take_while(|h| h.owner == Subregion::Immutable)
            .count();
        assert_eq!(ro_front_with_ro, 2);

        // Case 5 (`#794` wrap-around + `Rehome` + live `rw_demand_segments`):
        // After `RoToRw` migrates high `part_index`es `[4, 5]` into `rw_slots` and `Rehome`
        // transfers their ownership to `Mutable`, `plan_restore_parts(Immutable, add)` wraps
        // around `[0..mapped)` when needed, `ro_table_segments` matches actual `ro_slots`
        // `meta.segment` entries, and `rw_demand_segments` expands `rw_table_segments` while
        // conserving `ro_table_segments.len() + rw_table_segments.len() == capacity`.
        let all_ro: Vec<CacheSegment> = (0..8u32)
            .map(|ordinal| CacheSegment {
                epoch: 2,
                ordinal,
                units: 1,
            })
            .collect();
        let mut shell = make_shell(8, 6, 1);
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 2,
        });
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::CompleteRetire);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::Rehome {
            target: Subregion::Mutable,
        });
        let _ = shell.pool.next();
        assert_eq!(shell.pool.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(shell.pool.owned_count(Subregion::Immutable), 4);
        assert_eq!(shell.pool.owned_count(Subregion::Mutable), 3);

        // Detach `ro_slots[2..4]` (`part_index`es `2, 3`) and restore 2 new `Immutable` parts:
        // `[4, 5]` are retained by rehomed `Mutable` handles, so `plan_restore_parts` skips them
        // and picks `[2, 3]` (never colliding with `[4, 5]`).
        shell.pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 2,
            bounded_mapped: 2,
            lease_drained: true,
            publish_drained: true,
        });
        let _ = shell.pool.next();
        let live_ids: HashSet<u64> = shell
            .pool
            .ro_slots()
            .iter()
            .chain(shell.pool.rw_slots())
            .chain(shell.pool.free_slots())
            .map(|h| h.handle_id)
            .collect();
        shell.meta.retain(|id, _| live_ids.contains(id));
        let (planned, park) = shell.plan_restore_parts(Subregion::Immutable, 3);
        assert_eq!(planned.len(), 3, "must find all 3 unused RO part_indices");
        assert!(park.is_some());
        assert!(!planned.contains(&4) && !planned.contains(&5));

        // Raising `rw_demand_segments` past `warm_rw_segments(8) == 2` funds `rw_table_segments`
        // directly up to `capacity - ro_owned == 6` while conserving `ro + rw == 8`.
        shell.rw_demand_segments = 5;
        shell.sync_views(&all_ro, 2);
        assert_eq!(shell.rw_table_segments.len(), 5);
        assert_eq!(shell.ro_table_segments.len(), 3);
        assert_eq!(
            shell.ro_table_segments.len() + shell.rw_table_segments.len(),
            8
        );
        assert_eq!(shell.ro_table_segments[0].ordinal, 0);
        assert_eq!(shell.ro_table_segments[1].ordinal, 1);

        // Case 6 (Defect B regression): `sync_views` MUST retain borrowed `Immutable` handles
        // residing in `rw_slots` AND preserve strict append-only creation order across multiple
        // `AllocateParked { front: true }` grow rounds so `grant_held` never shifts or duplicates
        // previously granted Storage Server segment ordinals.
        let all_ro10: Vec<CacheSegment> = (0..10u32)
            .map(|ordinal| CacheSegment {
                epoch: 3,
                ordinal,
                units: 1,
            })
            .collect();
        let mut shell = make_shell(10, 4, 1);
        shell.sync_views(&all_ro10, 3);
        let initial_ordinals: Vec<u32> = shell
            .ro_table_segments
            .iter()
            .take(4)
            .map(|s| s.ordinal)
            .collect();
        assert_eq!(initial_ordinals, vec![0, 1, 2, 3]);

        // Migrate 2 Immutable segments (`[3, 2]`) into `rw_slots` without rehoming: `ro_owned` is
        // still 4, and `ro_table_segments[0..4]` MUST remain `[0, 1, 2, 3]` (not omit `2, 3`).
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 2,
        });
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::CompleteRetire);
        let _ = shell.pool.next();
        shell.sync_views(&all_ro10, 3);
        let after_borrow: Vec<u32> = shell
            .ro_table_segments
            .iter()
            .take(shell.pool.owned_count(Subregion::Immutable))
            .map(|s| s.ordinal)
            .collect();
        assert_eq!(after_borrow, vec![0, 1, 2, 3]);

        // Two successive `AllocateParked { front: true }` grow rounds (segments `4..6`, then
        // `6..8`) MUST strictly append `[4, 5]` and `[6, 7]` at indices `4..8` without shifting or
        // reversing `[0, 1, 2, 3]`.
        for batch in [&[4usize, 5][..], &[6usize, 7][..]] {
            let handles: Vec<_> = batch
                .iter()
                .map(|&idx| shell.alloc_handle(Subregion::Immutable, all_ro10[idx], idx, None))
                .collect();
            for handle in handles.into_iter().rev() {
                shell.pool.take(DualPoolInput::AllocateParked {
                    handle,
                    front: true,
                });
                let _ = shell.pool.next();
            }
            shell.sync_views(&all_ro10, 3);
        }
        let after_grows: Vec<u32> = shell
            .ro_table_segments
            .iter()
            .take(shell.pool.owned_count(Subregion::Immutable))
            .map(|s| s.ordinal)
            .collect();
        assert_eq!(after_grows, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn split_release_chunks_segments_and_preserves_parked_keys() {
        let indices: Vec<usize> = (10..90).collect(); // 80 mapped segments
        let mut key_parts: Vec<usize> = vec![1, 2, 3, 4, 5]; // 5 parked-only keys
        key_parts.extend_from_slice(&indices);

        let chunks =
            super::partition_release_chunks(&indices, &key_parts, super::RELEASE_CHUNK_SEGMENTS);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0.len(), 32);
        assert_eq!(chunks[1].0.len(), 32);
        assert_eq!(chunks[2].0.len(), 16);
        assert_eq!(
            chunks[0].1.len(),
            37,
            "first chunk carries parked-only keys"
        );
        assert_eq!(chunks[1].1.len(), 32);
        assert_eq!(chunks[2].1.len(), 16);

        let flat_segs: Vec<usize> = chunks.iter().flat_map(|(s, _)| s.iter().copied()).collect();
        let flat_keys: Vec<usize> = chunks.iter().flat_map(|(_, k)| k.iter().copied()).collect();
        assert_eq!(flat_segs, indices);
        assert_eq!(flat_keys, key_parts);

        // Parked-only release with zero mapped segments still produces one key-only chunk.
        let parked_only =
            super::partition_release_chunks(&[], &[7, 8], super::RELEASE_CHUNK_SEGMENTS);
        assert_eq!(parked_only, vec![(Vec::new(), vec![7, 8])]);
        assert!(
            super::partition_release_chunks(&[], &[], super::RELEASE_CHUNK_SEGMENTS).is_empty()
        );
    }

    /// Partial `SplitRelease::run` failures at Step 0 (before parked release), Step 1 (after
    /// parked release), and Step 2/3 (after parking borrowed peer tail + partial chunk unmap)
    /// reconcile `DualShell` without losing `free_slots`, `part_index`, or `runs_rw` even after
    /// `RoToRw` migrations.
    #[test]
    fn dual_reconcile_preserves_free_slots_and_metadata_across_partial_release_failures() {
        use std::collections::HashMap;

        use super::{DetachSnapshot, DualShell};
        use crate::storage::exclusive::{CachePlaneRun, CacheSegment};
        use hlse_core::Machine;
        use hlse_core::dual_pool::{
            DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, Subregion,
        };

        let all_ro: Vec<CacheSegment> = (0..6)
            .map(|ordinal| CacheSegment {
                epoch: 1,
                ordinal,
                units: 32,
            })
            .collect();
        let make_run = |id: u8| CachePlaneRun {
            field: "arena".to_owned(),
            key: storage::Key([id; 32]),
            gpu: [id; 16],
            first: 0,
            count: 32,
            offset: 0,
            bytes: 32 * 65536,
        };

        // Build a shell with:
        // - 3 Immutable handles in `ro_slots` (part_index 0..3, runs 10..13)
        // - 2 Mutable handles in `rw_slots` (part_index 7..9, runs 20..22)
        // - 1 Immutable handle migrated `RoToRw` onto the tail of `rw_slots` (borrowed peer tail!)
        // - 1 Mutable handle parked in `free_slots` (part_index 11, run 30)
        let build_pre_detach = || {
            let mut shell = DualShell {
                pool: DualPool::new(6),
                mut_va_start: 1 << 30,
                meta: HashMap::new(),
                next_handle_id: 1,
                ro_runs: Vec::new(),
                rw_runs: Vec::new(),
                ro_table_segments: Vec::new(),
                rw_table_segments: Vec::new(),
                rw_demand_segments: 0,
                last_detach: None,
            };
            let rw_start = shell.pool.rw_start_index();
            for (i, &seg) in all_ro.iter().take(4).enumerate() {
                let h =
                    shell.alloc_handle(Subregion::Immutable, seg, i, Some(make_run(10 + i as u8)));
                shell.pool.take(DualPoolInput::SeedMapped {
                    subregion: Subregion::Immutable,
                    handle: h,
                });
                let _ = shell.pool.next();
            }
            let rw_seg = CacheSegment {
                epoch: 2,
                ordinal: 0,
                units: 32,
            };
            let h = shell.alloc_handle(Subregion::Mutable, rw_seg, rw_start, Some(make_run(20)));
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: h,
            });
            let _ = shell.pool.next();
            // Add one parked Mutable handle at part_index = rw_start + 3.
            let parked_seg = CacheSegment {
                epoch: 2,
                ordinal: 3,
                units: 32,
            };
            let h_parked = shell.alloc_handle(
                Subregion::Mutable,
                parked_seg,
                rw_start + 3,
                Some(make_run(30)),
            );
            shell.pool.take(DualPoolInput::AllocateParked {
                handle: h_parked,
                front: false,
            });
            let _ = shell.pool.next();

            // Migrate 1 Immutable handle RoToRw so `rw_slots` ends with a borrowed Immutable tail!
            shell.pool.take(DualPoolInput::BeginRetire {
                kind: RetireKind::Migrate(MigrateDir::RoToRw),
                count: 1,
            });
            let _ = shell.pool.next();
            shell.pool.take(DualPoolInput::ObserveLeaseDrain);
            let _ = shell.pool.next();
            shell.pool.take(DualPoolInput::ObservePublishDrain);
            let _ = shell.pool.next();
            shell.pool.take(DualPoolInput::CompleteRetire);
            let _ = shell.pool.next();
            shell.sync_views(&all_ro, 2);

            // Detach Mutable down to 0 owned: Step 1 releases parked Mutable, Step 2 parks
            // borrowed Immutable tail from `rw_slots`, Step 3 unmaps Mutable slot 0.
            let pre_ro = shell.pool.ro_slots().to_vec();
            let pre_rw = shell.pool.rw_slots().to_vec();
            let pre_free = shell.pool.free_slots().to_vec();
            let pre_meta = shell.meta.clone();
            shell.pool.take(DualPoolInput::Detach {
                subregion: Subregion::Mutable,
                keep_owned: 0,
                bounded_mapped: 0,
                lease_drained: true,
                publish_drained: true,
            });
            let (release_parked_indices, park_tail_count) = match shell.pool.next() {
                Some(DualPoolOutput::Detached {
                    release_parked_indices,
                    park_tail_count,
                    ..
                }) => (release_parked_indices, park_tail_count),
                other => panic!("expected Detached, got {other:?}"),
            };
            assert_eq!(release_parked_indices.len(), 1);
            assert_eq!(park_tail_count, 1);
            shell.last_detach = Some(DetachSnapshot {
                subregion: Subregion::Mutable,
                pre_ro: pre_ro.clone(),
                pre_rw: pre_rw.clone(),
                pre_free: pre_free.clone(),
                post_step2_free: shell.pool.free_slots().to_vec(),
                pre_meta: pre_meta.clone(),
                release_parked_indices,
                park_tail_count,
            });
            (shell, pre_ro, pre_rw, pre_free)
        };

        // Case 1: failure BEFORE Step 1 (e.g. `wait_returned` timeout): all 3 ro, 2 rw, 1 free intact.
        let (mut shell, pre_ro, pre_rw, pre_free) = build_pre_detach();
        shell.reconcile_from_observed(3, 2, 1, &all_ro, 2);
        assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
        assert_eq!(shell.pool.rw_slots(), pre_rw.as_slice());
        assert_eq!(shell.pool.free_slots(), pre_free.as_slice());
        assert_eq!(shell.rw_runs.len(), 2, "runs_rw must be preserved intact");

        // Case 2: failure AFTER Step 1 (parked Mutable released, Step 2 park_tail not yet run).
        let (mut shell, pre_ro, pre_rw, _) = build_pre_detach();
        shell.reconcile_from_observed(3, 2, 0, &all_ro, 2);
        assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
        assert_eq!(shell.pool.rw_slots(), pre_rw.as_slice());
        assert!(shell.pool.free_slots().is_empty());

        // Case 3: failure AFTER Step 2 (borrowed Immutable tail parked in `free_slots`, Step 3
        // failed before unmapping Mutable slot 0).
        let (mut shell, pre_ro, pre_rw, _) = build_pre_detach();
        shell.reconcile_from_observed(3, 1, 1, &all_ro, 2);
        assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
        assert_eq!(shell.pool.rw_slots(), &pre_rw[..1]);
        assert_eq!(shell.pool.free_slots().len(), 1);
        assert_eq!(
            shell.pool.free_slots()[0].owner,
            Subregion::Immutable,
            "borrowed Immutable handle must survive in free_slots with exact metadata"
        );
        assert_eq!(
            shell.meta[&shell.pool.free_slots()[0].handle_id].part_index,
            3
        );
        assert_eq!(
            shell.meta[&shell.pool.rw_slots()[0].handle_id]
                .run
                .as_ref()
                .unwrap()
                .key,
            make_run(20).key
        );
    }
}

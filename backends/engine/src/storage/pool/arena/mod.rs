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
//! Server, and no other epoch maps one.
//!
//! The bytes of a spare count in the device's quota from before it is mapped: whoever prepares
//! the shape books them ([`platform::private::reserve`]) while the rank still serves, and
//! [`Arena::spare`] maps storage over that reservation. A raise of the quota that finds no room
//! waits until the holders of the device give memory back, this rank's own region among them,
//! which a rank held at a batch boundary cannot do; so the mapping itself states nothing to the
//! Storage Server. An epoch that opens with the wider shape lays its step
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

mod dual;
mod extent;
mod reclaim;
mod split;
#[cfg(test)]
mod tests;
mod view;

use std::sync::{Arc, Mutex};

use hlse_core::dual_pool::{SegmentRange, Subregion};
use platform::private::PrivateReservation;
use platform::{Background, DeviceId, DeviceRange, Lease, ReadWrite, SegmentKind, Stream};
use proto::config::WriteProtection;
use storage::runtime::Page;

pub(super) use extent::{EventWaiters, wait_state_or_cancel};
pub(crate) use extent::{Extent, InFlightWork, InFlightWorkGuard};
#[cfg(test)]
pub(crate) use split::max_dual_rw_segments;
pub(super) use split::{CommittedSubregionRelease, PlannedSubregionRelease};
pub(crate) use split::{
    RestoreKind, SplitRelease, SplitRestore, StepChunkState, StepGrowHandle, StepLayout,
    dual_rw_working_segments, dual_segment_budget,
};
pub(crate) use view::Spare;
pub use view::View;

use dual::DualShell;
use split::split;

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
    /// `None`, `Arena::open` partitions `requested_total` using `rw_warm_segments`.
    pub initial_rw_segments: Option<u32>,
    /// Optional layout-derived steady working-set target (in segments) for `MutableArena`
    /// (`kv_rw`). When `None` (synthetic tests without a `CacheLayout`), falls back to
    /// `max_dual_rw_segments(total_segments)` (no hardcoded 50% cap).
    pub rw_warm_segments: Option<u32>,
    /// Optional prefix cap on predecessor-owned retained segments mapped immediately during
    /// `Arena::open`. When `Some(prefix)`, segments `prefix..` owned by an earlier epoch stay
    /// unmapped (and therefore unshared on the predecessor) while `step_pages`, `Slots`,
    /// `warm_up`, `instantiate_graphs`, and `reserve_serving` settle, then are zero-copy imported
    /// inside `epoch::settle_warm`.
    pub defer_shared_prefix: Option<u32>,
    /// Largest page alignment among E4M3 scaled appended classes (`0` for unscaled layouts).
    /// When positive in `WriteProtection::Always` mode, `guard_bytes` aligns `mut_va_start` to
    /// `(granularity / 4) * max_scaled_align` (a pure unmapped VA gap costing 0 physical bytes) so
    /// every E4M3 scale plane splits shared `ImmutableArena` and epoch-private `MutableArena` on
    /// an exact CUDA VMM `granularity` boundary.
    pub max_scaled_align: u64,
}

impl Default for ArenaProtection {
    fn default() -> Self {
        Self {
            mode: WriteProtection::Always,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
            max_scaled_align: 0,
        }
    }
}

/// Computes the `SegmentKind::Guard` virtual gap length between `ImmutableArena` and
/// `MutableArena` in bytes (always `0` in `WriteProtection::Off`, and a positive multiple of
/// `granularity` in `WriteProtection::Always`).
fn guard_bytes_for(region_bytes: u64, granularity: u64, protection: ArenaProtection) -> u64 {
    match protection.mode {
        WriteProtection::Off => 0,
        WriteProtection::Always => {
            let base = region_bytes.saturating_add(granularity);
            let mut_va_start = if protection.max_scaled_align > 0 {
                let scale_quantum = (granularity / 4)
                    .max(1)
                    .saturating_mul(protection.max_scaled_align);
                base.next_multiple_of(scale_quantum)
            } else {
                base
            };
            mut_va_start - region_bytes
        }
    }
}

/// Storage Server tensor key and owning GPU UUID for one retained cache segment part.
pub(crate) type SegmentKey = (storage::Key, [u8; 16]);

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
    /// Authoritative contiguous mapped prefix `[0, mapped)` in single-arena mode (`dual = None`),
    /// driven exclusively through [`hlse_core::machine::Machine::take`].
    range: SegmentRange,
    /// The parts of the storage in address order.
    parts: Vec<SegmentPart>,
    /// The reserved length of each recurrent spare segment, which lie after the parts in address
    /// order (module documentation, "Spare segments"); empty for an arena that reserves none.
    spares: Vec<usize>,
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

    /// Collects every `column == 0` segment ordinal currently live under `self.own_epoch`
    /// (whether mapped in `ro_slots`, parked in `free_slots`, or borrowed/rehomed in `rw_slots`
    /// for dual-arena mode, or within `[0..mapped)` for single-arena mode).
    pub(super) fn live_own_ro_ordinals(&self) -> std::collections::HashSet<u32> {
        let mut used = std::collections::HashSet::new();
        match &self.dual {
            Some(dual) => {
                for &(seg, part_idx, _) in dual.meta.values() {
                    if seg.epoch == self.own_epoch
                        && self.parts.get(part_idx).is_some_and(|p| p.column == 0)
                    {
                        used.insert(seg.ordinal);
                    }
                }
            }
            None => {
                let mapped = self.range.mapped() as usize;
                for seg in self.segments.iter().take(mapped) {
                    if seg.epoch == self.own_epoch {
                        used.insert(seg.ordinal);
                    }
                }
            }
        }
        used
    }

    /// Deterministically assigns a collision-free `self.own_epoch` ordinal for each planned
    /// `part_idx` in `indices` during `RestoreKind::Create`:
    ///
    /// - For `column == 0` (`ImmutableArena` / single-arena): prefers `part_idx as u32` whenever
    ///   it is not already held by any live `own_epoch` `column == 0` handle (nor already assigned
    ///   earlier in this batch), and otherwise allocates the smallest unused ordinal starting at
    ///   `self.segments.len() as u32` so it never collides with live handles, sibling parts in
    ///   this batch, or future unmapped `0..count` slots.
    /// - For `column != 0` (`MutableArena` `column == 3`): retains the part's own epoch-private
    ///   ordinal (`part.segment.ordinal`, bijective with `part_idx - rw_start_index`).
    ///
    /// Purely a function of `(self, indices)`, so every rank in a worker group assigns identical
    /// ordinals in lockstep (`agreed(&tables)`).
    pub(super) fn plan_create_ordinals(&self, indices: &[usize]) -> Result<Vec<u32>> {
        let mut used_ro = self.live_own_ro_ordinals();
        let mut next_overflow = u32::try_from(self.segments.len())
            .map_err(|_| Error::Invariant("segment table length exceeds u32".into()))?;
        let mut ordinals = Vec::with_capacity(indices.len());
        for &part_idx in indices {
            let part = self.parts.get(part_idx).ok_or_else(|| {
                Error::Invariant(format!(
                    "planned restore part index {part_idx} exceeds part table length {}",
                    self.parts.len()
                ))
            })?;
            let ordinal = if part.column == 0 {
                let preferred = u32::try_from(part_idx).map_err(|_| {
                    Error::Invariant(format!("restored part index {part_idx} exceeds u32"))
                })?;
                if used_ro.insert(preferred) {
                    preferred
                } else {
                    while used_ro.contains(&next_overflow) {
                        next_overflow = next_overflow.checked_add(1).ok_or_else(|| {
                            Error::Invariant("own-epoch segment ordinal space exhausted".into())
                        })?;
                    }
                    used_ro.insert(next_overflow);
                    let chosen = next_overflow;
                    next_overflow = next_overflow.saturating_add(1);
                    chosen
                }
            } else {
                part.segment.ordinal
            };
            ordinals.push(ordinal);
        }
        Ok(ordinals)
    }
}

/// Reserved spare segments at the end of an arena's virtual range, for the step pages of a
/// shape past the arena's own ([`Arena::spare`]).
struct Spares {
    /// Byte offset of the first spare segment from the arena's base address.
    base_offset: u64,
    /// Segment index of the first spare segment inside `DeviceArena::storage`.
    first_index: usize,
    /// Reserved byte length of each spare segment in address order.
    lengths: Vec<usize>,
}

/// The arena on a device.
struct DeviceArena {
    device: DeviceId,
    /// Other local devices that address the arena: readers there copy pages directly.
    peers: Vec<DeviceId>,
    storage: Arc<Storage>,
    /// The segments of a split arena.
    segments: Option<Segments>,
    /// Spare segments reserved after the arena's own pages for shapes that need more step pages
    /// than the arena opened with (both split arenas and unsplit local arenas with `spares`).
    spares: Option<Spares>,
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

/// The arena: on one device, or none for an arena that holds no device, whose tensors are meta
/// tensors.
pub(crate) struct Arena {
    /// Units of the region.
    units: u32,
    /// Bytes of one rank's part of a unit.
    unit_bytes: u64,
    /// Total reserved bytes of the step pages after the region's memory.
    step_bytes: u64,
    /// Optional lock-free chunked step-page grow/demand-paging handle (present for split device
    /// arenas with step pages and for meta arenas explicitly seeded with partial step chunks).
    step_grow: Option<StepGrowHandle>,
    /// Hardware write-protection mode (`"always"` or `"off"`).
    protection: ArenaProtection,
    /// GuardPage length in `"always"` mode (`0` in `"off"`).
    guard_bytes: u64,
    device: Option<DeviceArena>,
    /// The unified upper extent (`PrepareArgs::bound`) and `ImmutableArena` extent, updated on
    /// every segment change.
    extent: Extent,
    /// Per-rank serialization gate acquired outside `Mutex<KvStorage>` around every multi-phase
    /// VMM transition (`MapFree`, `MoveRange`, `ParkRange`, `SplitRelease`, `create_of`,
    /// `import_of`), serializing concurrent growth, reclaim, and epoch switches without spurious
    /// "in flight" contention errors.
    ///
    /// Acyclic lock order: `vmm_gate[0] < ... < vmm_gate[N-1] < (Worker | Extent | Mutex<KvStorage>) < Mutex<DualMapping>`.
    vmm_gate: Arc<Mutex<()>>,
}

impl Arena {
    /// An arena of `units` units of `unit_bytes` and `step_bytes` of step pages that holds no
    /// storage: every tensor is a meta tensor.
    #[cfg(test)]
    pub(crate) fn meta(
        units: u32,
        unit_bytes: u64,
        step_bytes: u64,
        protection: ArenaProtection,
    ) -> Result<Self> {
        Self::meta_with_step_layout(
            units,
            unit_bytes,
            &StepLayout {
                total_bytes: step_bytes,
                chunk_lengths: if step_bytes > 0 {
                    vec![step_bytes]
                } else {
                    Vec::new()
                },
                initial_chunks: None,
            },
            protection,
        )
    }

    /// Meta arena with an explicit chunked [`StepLayout`], allowing pure-CPU tests to exercise
    /// partial step-page mapping, `classify_range`, `Extent::step_end`, and demand-paging
    /// transitions without CUDA hardware.
    pub(crate) fn meta_with_step_layout(
        units: u32,
        unit_bytes: u64,
        step_layout: &StepLayout,
        protection: ArenaProtection,
    ) -> Result<Self> {
        check(units, unit_bytes)?;
        let region_bytes = u64::from(units) * unit_bytes;
        let guard_bytes = guard_bytes_for(region_bytes, MAX_ALIGN, protection);
        let unified_extent = match protection.mode {
            WriteProtection::Always => region_bytes + guard_bytes + region_bytes,
            WriteProtection::Off => region_bytes,
        };
        let step_va_start = match protection.mode {
            WriteProtection::Always => region_bytes + guard_bytes + region_bytes,
            WriteProtection::Off => region_bytes,
        };
        let extent = Extent::new(unified_extent, None, None);
        extent.set_ro(region_bytes);

        let step_grow = if !step_layout.chunk_lengths.is_empty() {
            let total_chunks = step_layout.chunk_lengths.len();
            let initial_mapped = step_layout
                .initial_chunks
                .map_or(total_chunks, |n| n.min(total_chunks));
            let state = Arc::new(StepChunkState::new(total_chunks, |chunk| {
                chunk < initial_mapped
            }));
            let chunk_lengths: Arc<[u64]> = step_layout.chunk_lengths.as_slice().into();
            Some(StepGrowHandle::new(
                None,
                (0, step_va_start, chunk_lengths),
                (state, extent.clone()),
                0,
            ))
        } else {
            None
        };
        let step_end = step_grow.as_ref().map_or(
            step_va_start + step_layout.total_bytes,
            |handle: &StepGrowHandle| {
                handle.mapped().last().map_or(step_va_start, |&chunk| {
                    step_va_start + handle.chunk_lengths()[..=chunk].iter().sum::<u64>()
                })
            },
        );
        extent.set_step_end(step_end);

        Ok(Self {
            units,
            unit_bytes,
            step_bytes: step_layout.total_bytes,
            step_grow,
            protection,
            guard_bytes,
            device: None,
            extent,
            vmm_gate: Arc::new(Mutex::new(())),
        })
    }

    /// Takes the arena of `units` units of `unit_bytes` and chunked `step_layout` of step pages on
    /// `device` from `owner`, addressed by `device` and each of `peers`, the region's memory in
    /// `parts` segments when the arena splits, honoring `protection` (`"always"` or `"off"`),
    /// and zeroes what was created for this rank on `stream`, which is synchronized before
    /// returning.
    pub(crate) fn open(
        background: &Background,
        (units, unit_bytes, step_layout, spares): (u32, u64, &StepLayout, bool),
        parts: Option<&[PlaneSegment]>,
        protection: ArenaProtection,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        check(units, unit_bytes)?;
        let peers = peers.to_vec();
        let region_bytes = u64::from(units) * unit_bytes;
        let step_bytes = step_layout.total_bytes;
        let granularity = match protection.mode {
            WriteProtection::Off => 0,
            WriteProtection::Always => platform::DualMapping::granularity(background, device)?,
        };
        let guard_bytes = guard_bytes_for(region_bytes, granularity as u64, protection);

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

        let (storage, segments, reserved_spares, runs, runs_rw, created, step_meta) =
            match effective_parts {
                None if spares && owner.is_local() => {
                    // An unsplit local arena of a recurrent-state model (such as a sanitizer's
                    // `PoisonPool`) still reserves `SPARES` unmapped virtual spare segments after
                    // its granularity-aligned backing so a shadow shape of wider stride can map
                    // temporary step pages in the same arena address range (`Arena::spare`).
                    let gran = platform::PhysicalAllocation::granularity(background, device)?;
                    let main_len = usize::try_from(region_bytes + step_bytes)
                        .map_err(|_| Error::Invalid("the arena exceeds addressable memory".into()))?
                        .next_multiple_of(gran);
                    let spare_len = usize::try_from(device.total_memory()?)
                        .map_err(|_| {
                            Error::Invalid("the device holds more memory than is addressed".into())
                        })?
                        .next_multiple_of(gran);
                    let part = SegmentPart {
                        length: main_len,
                        column: 0,
                        segment: CacheSegment {
                            epoch,
                            ordinal: 0,
                            units,
                        },
                        create: true,
                        kind: SegmentKind::ReadWrite,
                        local: true,
                    };
                    let spare_lengths = vec![spare_len; SPARES];
                    let (storage, created_parts) = owner.segmented(
                        background,
                        &SegmentedConfig {
                            name: ARENA,
                            device,
                            parts: &[part],
                            access: &peers,
                            spares: &spare_lengths,
                        },
                    )?;
                    let created = match created_parts.first().copied().unwrap_or(false) {
                        true => vec![(0, region_bytes + step_bytes, false)],
                        false => Vec::new(),
                    };
                    let reserved_spares = Some(Spares {
                        base_offset: main_len as u64,
                        first_index: 1,
                        lengths: spare_lengths,
                    });
                    (
                        storage,
                        None,
                        reserved_spares,
                        Vec::new(),
                        Vec::new(),
                        created,
                        None,
                    )
                }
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
                        .exclusive(background, &[config])?
                        .pop()
                        .ok_or_else(|| Error::Invariant("the arena's storage is missing".into()))?;
                    let created = match created {
                        true => vec![(0, region_bytes + step_bytes, false)],
                        false => Vec::new(),
                    };
                    (storage, None, None, runs, Vec::new(), created, None)
                }
                Some(parts) => {
                    if segments::units(parts) != units {
                        return Err(Error::Invalid(
                            "the arena's segments do not hold its units".into(),
                        ));
                    }
                    // Each recurrent spare segment can hold step pages of any size the device's
                    // memory holds.
                    let spare = match spares {
                        true => {
                            let gran =
                                platform::PhysicalAllocation::granularity(background, device)?;
                            let total = usize::try_from(device.total_memory()?).map_err(|_| {
                                Error::Invalid(
                                    "the device holds more memory than is addressed".into(),
                                )
                            })?;
                            total.next_multiple_of(gran)
                        }
                        false => 0,
                    };
                    let (storage, segments, runs, runs_rw, created, step_meta) = split(
                        background,
                        (parts, unit_bytes, step_layout, epoch),
                        protection,
                        guard_bytes,
                        (device, &peers, spare),
                        owner,
                    )?;
                    let reserved_spares = segments
                        .as_ref()
                        .filter(|segments| !segments.spares.is_empty())
                        .map(|segments| Spares {
                            base_offset: segments.parts.iter().map(|part| part.length as u64).sum(),
                            first_index: segments.parts.len(),
                            lengths: segments.spares.clone(),
                        });
                    (
                        storage,
                        segments,
                        reserved_spares,
                        runs,
                        runs_rw,
                        created,
                        Some(step_meta),
                    )
                }
            };

        // The memory trace states the reservation's layout, to place a device's fault in it.
        let step_va_start = match protection.mode {
            WriteProtection::Always => region_bytes + guard_bytes + region_bytes,
            WriteProtection::Off => region_bytes,
        };
        if platform::trace::enabled() {
            let base = storage.address();
            let spares: Vec<(u64, u64)> =
                reserved_spares.as_ref().map_or_else(Vec::new, |spares| {
                    let mut at = spares.base_offset;
                    spares
                        .lengths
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
                base + step_va_start,
                base + step_va_start + step_bytes,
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

        let extent = Extent::new(0, Some(&storage), None);
        let step_grow = match step_meta {
            Some((step_part_start, mapped_step_chunks))
                if !step_layout.chunk_lengths.is_empty() =>
            {
                let total = step_layout.chunk_lengths.len();
                let state = Arc::new(StepChunkState::new(total, |chunk| {
                    mapped_step_chunks.contains(&chunk)
                }));
                let chunk_lengths: Arc<[u64]> = step_layout.chunk_lengths.as_slice().into();
                Some(StepGrowHandle::new(
                    Some(Arc::clone(&storage)),
                    (step_part_start, step_va_start, chunk_lengths),
                    (state, extent.clone()),
                    epoch,
                ))
            }
            _ => None,
        };
        let arena = Self {
            units,
            unit_bytes,
            step_bytes,
            step_grow,
            protection,
            guard_bytes,
            device: Some(DeviceArena {
                device,
                peers,
                storage,
                segments,
                spares: reserved_spares,
                runs,
                runs_rw,
            }),
            extent,
            vmm_gate: Arc::new(Mutex::new(())),
        };
        arena.sync_extents();
        Ok(arena)
    }

    /// Per-rank VMM serialization gate acquired outside `Mutex<KvStorage>` so concurrent growth,
    /// reclaim, and switches serialize cleanly without overlapping VMM transitions.
    pub(crate) fn vmm_gate(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.vmm_gate)
    }

    /// Synchronizes `self.extent` (`bytes`, `ro_bytes`, and `step_end`) with currently mapped
    /// segments and step-page chunks.
    fn sync_extents(&self) {
        self.extent.set(self.unified_extent_bytes());
        self.extent.set_ro(self.immutable_held_bytes());
        self.extent.set_step_end(self.step_bound_end());
    }

    /// The exclusive end of the step pages a step may address: the end of the highest mapped
    /// chunk when backed by chunked step pages, or of all `step_bytes` for unchunked arenas.
    fn step_bound_end(&self) -> u64 {
        let start = self.step_va_start();
        match &self.step_grow {
            Some(handle) => handle.mapped().last().map_or(start, |&chunk| {
                start + handle.chunk_lengths()[..=chunk].iter().sum::<u64>()
            }),
            None => start + self.step_bytes,
        }
    }

    /// Physical bytes currently mapped for `column = 1` step pages on the device (`0` on meta).
    pub(crate) fn step_mapped_bytes(&self) -> u64 {
        match &self.device {
            None => 0,
            Some(_) => self
                .step_grow
                .as_ref()
                .map_or(self.step_bytes, StepGrowHandle::mapped_bytes),
        }
    }

    /// Whether `[offset, offset + bytes)` lies in mapped step pages: inside one mapped chunk, or
    /// inside the step pages of an arena that does not chunk them.
    fn step_covers(&self, offset: u64, bytes: u64) -> bool {
        match &self.step_grow {
            Some(handle) => handle.covers(offset, bytes),
            None => {
                let start = self.step_va_start();
                offset >= start
                    && offset
                        .checked_add(bytes)
                        .is_some_and(|last| last <= start + self.step_bytes)
            }
        }
    }

    /// Whether step-page chunk `chunk` is mapped; every chunk of an arena that does not chunk its
    /// step pages is. A lock-free read for the worker thread.
    pub(crate) fn step_chunk_mapped(&self, chunk: usize) -> bool {
        self.step_grow
            .as_ref()
            .is_none_or(|handle| handle.is_mapped(chunk))
    }

    /// Lock-free chunked step-page growth handle, if this arena maps step pages in chunks.
    pub(crate) fn step_grow_handle(&self) -> Option<StepGrowHandle> {
        self.step_grow.clone()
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

    /// GuardPage length in bytes (one device VMM granularity in `"always"` mode, `0` otherwise).
    pub(crate) fn guard_bytes(&self) -> u64 {
        self.guard_bytes
    }

    /// Base-private `Lease<ReadWrite>` into `ImmutableArena`'s writable alias (`immut_rw`) for
    /// `[kernel_offset, kernel_offset + bytes)`, tracked by [`Extent`] so `wait_ro_returned`
    /// observes every in-flight host-to-RO copy, block clear, and publish before VMM unmap.
    pub(crate) fn write_lease_at(
        &self,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        let _ = self.device()?;
        self.extent.write_lease_at(kernel_offset, bytes)
    }

    /// Validates an `ImmutableArena`-relative range and returns its unified kernel VA offset.
    pub(crate) fn immutable_offset(&self, offset: u64, bytes: u64) -> Result<u64> {
        if !self.is_dual() {
            return Err(Error::State(
                "ImmutableArena is only present in write_protection = \"always\" mode",
            ));
        }
        let held = self.immutable_mapped_bytes();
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
        let held = self.mutable_mapped_bytes();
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

    /// The arena-relative byte offset of the unit containing `translated_offset` (an arena VA byte
    /// offset already translated by [`Self::translate_page`]).
    ///
    /// In dual-arena mode (`write_protection = "always"`), `MutableArena` begins after the
    /// `GuardPage` at `mut_va_start` (which need not be a multiple of `unit_bytes`), so offsets in
    /// `[mut_va_start, mut_va_start + region_bytes)` align relative to `mut_va_start` rather than
    /// byte 0 — matching the exact segment offsets `DualMapping` maps and unmaps.
    pub(crate) fn unit_offset(&self, translated_offset: u64) -> u64 {
        let mut_start = self.mut_va_start();
        let sub_base = if self.is_dual() && translated_offset >= mut_start {
            mut_start
        } else {
            0
        };
        sub_base + ((translated_offset - sub_base) / self.unit_bytes) * self.unit_bytes
    }

    /// The device address of the unit containing `translated_offset` (`0` for a meta arena).
    pub(crate) fn unit_address(&self, translated_offset: u64) -> u64 {
        self.address(self.unit_offset(translated_offset))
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
    /// run: `[0, ro_held)` for `Some(Subregion::Immutable)`, `[0, rw_held)` for
    /// `Some(Subregion::Mutable)`, and `[0, released_from)` for `None` (single-arena mode).
    pub(crate) fn runs_of(
        &self,
        subregion: Option<Subregion>,
    ) -> std::borrow::Cow<'_, [CachePlaneRun]> {
        use std::borrow::Cow;

        let Some(device) = &self.device else {
            return Cow::Borrowed(&[]);
        };
        match (&device.segments, subregion) {
            (None, Some(Subregion::Mutable)) => Cow::Borrowed(&[]),
            (None, _) => Cow::Borrowed(&device.runs),
            (Some(segments), Some(Subregion::Mutable)) => match &segments.dual {
                Some(dual) => Cow::Owned(dual.runs_for(Subregion::Mutable)),
                None => Cow::Borrowed(&[]),
            },
            (Some(segments), Some(Subregion::Immutable) | None) => {
                if let Some(dual) = &segments.dual {
                    Cow::Owned(dual.runs_for(Subregion::Immutable))
                } else {
                    let held = usize::try_from(segments.range.mapped()).unwrap_or(usize::MAX);
                    Cow::Borrowed(&device.runs[..held.min(device.runs.len())])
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

    /// The segments and held count of a specific subregion (`Some(Subregion)` in `"always"` mode,
    /// `None` in single-arena mode) for `segment_table`: in `"always"` mode derives each
    /// sub-arena's table slice, owned count, and mapped count directly from [`DualPool`] so
    /// `create_fitting` / `whole` conserve exact physical HBM (`ro + rw == N`) while
    /// `grant_held_with_blocked` / `sync_mapped_tables` operate strictly on mapped VA segments.
    pub(crate) fn subregion_segments(
        &self,
        subregion: Option<Subregion>,
    ) -> Option<(std::borrow::Cow<'_, [CacheSegment]>, u32, u32)> {
        use std::borrow::Cow;

        let segments = self.device.as_ref()?.segments.as_ref()?;
        match (&segments.dual, subregion) {
            (Some(dual), Some(Subregion::Immutable)) => {
                let table = dual.table_segments_for(
                    Subregion::Immutable,
                    &segments.segments,
                    segments.own_epoch,
                );
                let len = table.len() as u32;
                let held = (dual.pool.owned_count(Subregion::Immutable) as u32).min(len);
                let mapped = dual.mapped_immutable_count().min(held);
                Some((Cow::Owned(table), held, mapped))
            }
            (Some(dual), Some(Subregion::Mutable)) => {
                let table = dual.table_segments_for(
                    Subregion::Mutable,
                    &segments.segments,
                    segments.own_epoch,
                );
                let len = table.len() as u32;
                let held = (dual.pool.owned_count(Subregion::Mutable) as u32).min(len);
                let mapped = (dual.pool.rw_held() as u32).min(len);
                Some((Cow::Owned(table), held, mapped))
            }
            (Some(dual), None) => {
                let total = dual.pool.total_held() as u32;
                Some((Cow::Borrowed(&segments.segments), total, total))
            }
            (None, _) => {
                let mapped = segments.range.mapped();
                Some((Cow::Borrowed(&segments.segments), mapped, mapped))
            }
        }
    }

    /// The physical bytes the arena maps on the device; a sleeping rank's segments and unmapped
    /// trailing step-page chunks are not in it.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        match &self.device {
            None => 0,
            Some(_) if self.is_dual() => {
                self.immutable_held_bytes() + self.mutable_held_bytes() + self.step_mapped_bytes()
            }
            Some(_) => self.held_bytes() + self.step_mapped_bytes(),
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
                u64::from(segments.first_unit(segments.range.mapped())) * self.unit_bytes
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
    /// inside currently mapped step-page chunks (`in_region = false`), and `None` when it
    /// overflows or touches a `GuardPage` / unmapped gap / unmapped step-page tail / out-of-bounds
    /// region.
    fn classify_range(&self, offset: u64, bytes: u64) -> Option<bool> {
        let last = offset.checked_add(bytes)?;
        if self.step_covers(offset, bytes) {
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
        let Some(in_region) = self.classify_range(offset, bytes) else {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside what the arena maps (step pages \
                 from {} mapped by chunk)",
                self.step_va_start()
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
    pub(crate) fn spare_bytes(&self, background: &Background, bytes: u64) -> Result<u64> {
        match &self.device {
            Some(device) => {
                let granularity =
                    platform::PhysicalAllocation::granularity(background, device.device)?;
                Ok(bytes.next_multiple_of(granularity as u64))
            }
            None => Ok(bytes),
        }
    }

    /// Maps `bytes` of storage of this process at the start of a free spare segment (module
    /// documentation, "Spare segments"), for the step pages of a shape past the arena's own,
    /// and returns it: the storage is unmapped and freed when the value drops. The storage is
    /// `reserved`, the bytes ([`Self::spare_bytes`]) the shape's preparation booked on the
    /// arena's device, so mapping them never waits for memory. Unless `map`, or on an arena of
    /// no device, it maps nothing and states where such pages would lie past the arena's view:
    /// what a shape measured over meta tensors addresses, which reads no byte.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an arena that reserved no spare segment or whose spare
    /// segments are held, or for more bytes than a spare segment reserves;
    /// [`Error::Invariant`] for pages mapped with no storage reserved for them or with other
    /// bytes than they take; the driver's refusal of the storage.
    pub(crate) fn spare(
        &self,
        background: &Background,
        bytes: u64,
        map: bool,
        reserved: Option<PrivateReservation>,
        tokens: u32,
    ) -> Result<Spare> {
        let bytes = self.spare_bytes(background, bytes)?;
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
        let spares = device
            .spares
            .as_ref()
            .filter(|spares| !spares.lengths.is_empty())
            .ok_or_else(|| {
                Error::Unsupported(
                    "the arena reserved no addresses for step pages past its own".into(),
                )
            })?;

        // The spares lie after the arena's own parts, back to back.
        let mut offset = spares.base_offset;
        for (spare, &length) in spares.lengths.iter().enumerate() {
            let index = spares.first_index + spare;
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
            let reserved = reserved.ok_or_else(|| {
                Error::Invariant(format!(
                    "step pages of {bytes} bytes past the arena's are mapped with no storage \
                     reserved for them"
                ))
            })?;
            if reserved.bytes() != bytes {
                return Err(Error::Invariant(format!(
                    "step pages of {bytes} bytes past the arena's are mapped over {} reserved \
                     bytes",
                    reserved.bytes()
                )));
            }
            device.storage.create_within(background, index, reserved)?;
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
            spares.lengths.len()
        )))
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

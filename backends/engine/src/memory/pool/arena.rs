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

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use platform::{DeviceId, DeviceRange, Lease, Protection, SegmentKind, Stream, WriteLease};
use proto::config::{DEFAULT_MUTABLE_FRACTION, WriteProtection};
use storage::runtime::Page;
use tensor::{DType, Tensor};

use super::layout::MAX_ALIGN;
use super::segments::{self, PlaneSegment};
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::exclusive::{
    CachePlaneRun, CacheSegment, ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig,
};

/// Hardware write-protection configuration for an [`Arena`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ArenaProtection {
    pub mode: WriteProtection,
    pub mutable_fraction: f64,
    /// Optional explicit initial `MutableArena` local segment count (supplied by `open_rank` when
    /// `kv_ro` and `kv_rw` segment tables are already partitioned across epochs/relaunch). When
    /// `None`, `Arena::open` partitions `requested_total` via [`initial_dual_split`].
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
            mutable_fraction: DEFAULT_MUTABLE_FRACTION,
            initial_rw_segments: None,
            defer_shared_prefix: None,
        }
    }
}

/// Logical sub-arena inside [`Arena`] for segmented release/restore and table reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaSubregion {
    /// Single-arena mode (`"off"` or `"trial"`).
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

/// Dual-arena partition metadata inside a single contiguous [`platform::DualMapping`]
/// (`[ImmutableArena | GuardHole | MutableArena | StepPages | Spares]`).
struct DualLayout {
    /// Reserved segments for `ImmutableArena` (part indices `0..ro_count`).
    ro_count: u32,
    /// Currently mapped segments in `ImmutableArena` (`0..ro_held`).
    ro_held: u32,
    /// Current physical segment budget assigned to `ImmutableArena` (`ro_budget + rw_budget == N`).
    ro_budget: u32,
    /// First part index of `MutableArena` (`ro_count + 1`, right after the unmapped `GuardHole`).
    rw_start_index: usize,
    /// Reserved segments for `MutableArena` (`== ro_count`).
    rw_count: u32,
    /// Currently mapped segments in `MutableArena` (`rw_start_index..rw_start_index + rw_held`).
    rw_held: u32,
    /// Current physical segment budget assigned to `MutableArena`.
    rw_budget: u32,
    /// Unified kernel VA byte offset where `MutableArena` begins (`region_bytes + guard_bytes`).
    mut_va_start: u64,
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
    /// The first segment given back in single-arena mode; the segment count while none is.
    released_from: u32,
    /// The parts of the storage in address order.
    parts: Vec<SegmentPart>,
    /// The reserved length of each recurrent spare segment, which lie after the parts in address
    /// order (module documentation, "Spare segments"); empty for an arena that reserves none.
    spares: Vec<usize>,
    /// Whether the backing storage is a [`platform::DualMapping`].
    dual_storage: bool,
    /// Dual-arena partition metadata when `write_protection == WriteProtection::Always`.
    dual: Option<DualLayout>,
    /// Dedicated lazy-mapped evacuation spare `(part_index, va_offset, reserved_bytes)` when
    /// `write_protection == WriteProtection::Trial`.
    trial_spare: Option<(usize, u64, usize)>,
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
    /// Hardware write-protection mode (`"always"`, `"trial"`, `"off"`).
    protection: ArenaProtection,
    /// GuardHole length in `"always"` mode (`0` in `"trial"`/`"off"`).
    guard_bytes: u64,
    /// Reserved VA length of the lazy-mapped `"trial"` evacuation spare (`0` outside `"trial"`).
    trial_spare_reserved: u64,
    device: Option<DeviceArena>,
    /// The unified upper extent (`PrepareArgs::bound`) and `ImmutableArena` extent, updated on
    /// every segment change or trial evacuation.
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
            WriteProtection::Trial | WriteProtection::Off => 0,
        };
        let trial_spare_reserved = match protection.mode {
            WriteProtection::Trial => region_bytes.next_multiple_of(MAX_ALIGN),
            WriteProtection::Always | WriteProtection::Off => 0,
        };
        let unified_extent = match protection.mode {
            WriteProtection::Always => region_bytes + guard_bytes + region_bytes,
            WriteProtection::Trial | WriteProtection::Off => region_bytes,
        };
        let extent = Extent::new(unified_extent, None);
        extent.set_ro(region_bytes);

        Ok(Self {
            units,
            unit_bytes,
            step_bytes,
            protection,
            guard_bytes,
            trial_spare_reserved,
            device: None,
            extent,
        })
    }

    /// Takes the arena of `units` units of `unit_bytes` and `step_bytes` of step pages on
    /// `device` from `owner`, addressed by `device` and each of `peers`, the region's memory in
    /// `parts` segments when the arena splits, honoring `protection` (`"always"`, `"trial"`, or
    /// `"off"`), and zeroes what was created for this rank on `stream`, which is synchronized
    /// before returning.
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
            WriteProtection::Always | WriteProtection::Trial => {
                platform::DualMapping::granularity(device)?
            }
        };
        let guard_bytes = match protection.mode {
            WriteProtection::Always => granularity as u64,
            WriteProtection::Trial | WriteProtection::Off => 0,
        };
        let trial_spare_reserved = match protection.mode {
            WriteProtection::Trial => region_bytes.next_multiple_of(granularity as u64),
            WriteProtection::Always | WriteProtection::Off => 0,
        };

        // In `"always"` or `"trial"` mode, synthesize granularity-aligned segments if the caller
        // passed `parts: None` (e.g., local GPU tests with `LocalStorage`).
        let synthesized: Option<Vec<PlaneSegment>> = match (parts, protection.mode) {
            (None, WriteProtection::Always | WriteProtection::Trial) => {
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
                    (guard_bytes, trial_spare_reserved),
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
                WriteProtection::Trial | WriteProtection::Off => region_bytes,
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
        // through the base-private `WriteLease` (`rw_range`), never the hardware-RO kernel VA.
        let mut zeroed = platform::Issued::new(stream);
        for &(offset, bytes, dual_ro) in &created {
            if dual_ro {
                let write = storage.write_lease_at(offset, bytes)?;
                zeroed.join(platform::write_fill_u8(&write, 0, stream)?)?;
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
            trial_spare_reserved,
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

    /// Whether this arena is partitioned into `[ImmutableArena | GuardHole | MutableArena]`.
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

    /// GuardHole length in bytes (`2 MiB` on GB200 in `"always"` mode, `0` otherwise).
    pub(crate) fn guard_bytes(&self) -> u64 {
        self.guard_bytes
    }

    /// Offset and reserved length of the `"trial"` evacuation spare, if configured.
    pub(crate) fn trial_spare_info(&self) -> Option<(usize, u64, usize)> {
        self.device
            .as_ref()
            .and_then(|d| d.segments.as_ref())
            .and_then(|s| s.trial_spare)
    }

    /// Maps `bytes` (rounded up to VMM granularity) into the `"trial"` evacuation spare segment,
    /// returning an RAII [`TrialSpare`] that unmaps the temporary physical storage on drop.
    pub(crate) fn map_trial_spare(&self, bytes: u64) -> Result<TrialSpare> {
        let mapped_bytes = self.spare_bytes(bytes.max(1))?;
        let Some(device) = &self.device else {
            return Ok(TrialSpare {
                storage: None,
                index: 0,
                offset: self.step_va_start() + self.step_bytes,
                bytes: mapped_bytes,
            });
        };
        let (index, offset, reserved) = self.trial_spare_info().ok_or_else(|| {
            Error::Unsupported(
                "trial evacuation spare is only reserved in write_protection = \"trial\" mode"
                    .into(),
            )
        })?;
        if mapped_bytes > reserved as u64 {
            return Err(Error::Invalid(format!(
                "trial evacuation needs {mapped_bytes} bytes, exceeding reserved spare {reserved}"
            )));
        }
        let len = usize::try_from(mapped_bytes)
            .map_err(|_| Error::Invalid("trial spare bytes exceed usize".into()))?;
        device.storage.create_within(index, len)?;
        Ok(TrialSpare {
            storage: Some(Arc::clone(&device.storage)),
            index,
            offset,
            bytes: mapped_bytes,
        })
    }

    /// Changes kernel-facing access protection of all currently mapped main-arena segments
    /// (`[0..released_from)`) in place (`cuMemSetAccess`, coalesced across contiguous runs) for
    /// `"trial"` mode freeze (`Protection::ReadOnly`) and thaw (`Protection::ReadWrite`).
    pub(crate) fn protect_main(&self, protection: Protection) -> Result<()> {
        if self.protection.mode != WriteProtection::Trial {
            return Err(Error::State(
                "protect_main is only valid in write_protection = \"trial\" mode",
            ));
        }
        let Some(device) = &self.device else {
            return Ok(());
        };
        let Some(segments) = &device.segments else {
            return Err(Error::State("trial arena must be segmented"));
        };
        let indices: Vec<usize> = (0..segments.released_from as usize).collect();
        let quiet = platform::quiesce(device.device)?;
        device
            .storage
            .protect_segments(&indices, protection, &quiet)
    }

    /// Base-private [`WriteLease`] into `ImmutableArena`'s writable alias (`immut_rw`) for
    /// `[kernel_offset, kernel_offset + bytes)`.
    pub(crate) fn write_lease_at(&self, kernel_offset: u64, bytes: u64) -> Result<WriteLease> {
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

    /// Migrates one physical segment directly between `ImmutableArena` and `MutableArena` using
    /// [`Storage::move_segment`] (zero HBM allocation/deallocation churn) after draining every
    /// in-flight launch lease covering the retiring segment.
    ///
    /// If `stream` is provided, zeroes the newly migrated segment via `write_fill_u8` (`RwToRo`)
    /// or `fill_u8` (`RoToRw`) and synchronizes `stream`.
    pub(crate) fn migrate_segment(
        &mut self,
        direction: MigrationDirection,
        stream: Option<&Stream>,
    ) -> Result<(u32, u32)> {
        if !self.is_dual() {
            return Err(Error::State(
                "segment migration requires write_protection = \"always\" mode",
            ));
        }
        let unit_bytes = self.unit_bytes;
        let (src_idx, dst_idx, new_ro_held, new_rw_held, dst_offset, seg_bytes, dual_ro_dst) = {
            let device = self.device.as_mut().ok_or(Error::State(
                "the arena holds no device: it has no physical segment to migrate",
            ))?;
            let segments = device
                .segments
                .as_mut()
                .ok_or(Error::State("dual arena must be segmented to migrate"))?;
            let seg_list = &segments.segments;
            let parts = &segments.parts;
            let dual = segments
                .dual
                .as_mut()
                .ok_or(Error::State("dual layout missing"))?;

            match direction {
                MigrationDirection::RoToRw => {
                    if dual.ro_held == 0 || dual.rw_held >= dual.rw_count {
                        return Err(Error::Invalid(format!(
                            "cannot migrate RoToRw with ro_held={}, rw_held={}/{}",
                            dual.ro_held, dual.rw_held, dual.rw_count
                        )));
                    }
                    let src_seg = dual.ro_held - 1;
                    let dst_seg = dual.rw_held;
                    let new_ro_bytes = u64::from(first_unit_of(seg_list, src_seg)) * unit_bytes;
                    // Shrink RO extent first so launches issued from here on do not cover `src_seg`.
                    self.extent.set_ro(new_ro_bytes);
                    self.extent.wait_ro_returned(new_ro_bytes, RETURN_BOUND)?;

                    let src_idx = src_seg as usize;
                    let dst_idx = dual.rw_start_index + dst_seg as usize;
                    let seg_bytes = parts[src_idx].length as u64;
                    let dst_offset = dual.mut_va_start
                        + u64::from(first_unit_of(seg_list, dst_seg)) * unit_bytes;
                    device.storage.move_segment(src_idx, dst_idx)?;
                    dual.ro_held -= 1;
                    dual.rw_held += 1;
                    dual.ro_budget = dual.ro_budget.saturating_sub(1);
                    dual.rw_budget = (dual.rw_budget + 1).min(dual.rw_count);
                    (
                        src_idx,
                        dst_idx,
                        dual.ro_held,
                        dual.rw_held,
                        dst_offset,
                        seg_bytes,
                        false,
                    )
                }
                MigrationDirection::RwToRo => {
                    if dual.rw_held == 0 || dual.ro_held >= dual.ro_count {
                        return Err(Error::Invalid(format!(
                            "cannot migrate RwToRo with ro_held={}/{}, rw_held={}",
                            dual.ro_held, dual.ro_count, dual.rw_held
                        )));
                    }
                    let src_seg = dual.rw_held - 1;
                    let dst_seg = dual.ro_held;
                    let new_rw_bytes = u64::from(first_unit_of(seg_list, src_seg)) * unit_bytes;
                    let new_unified = dual.mut_va_start + new_rw_bytes;
                    // Shrink unified extent past `src_seg` before draining launches.
                    self.extent.set(new_unified);
                    self.extent.wait_returned(new_unified, RETURN_BOUND)?;

                    let src_idx = dual.rw_start_index + src_seg as usize;
                    let dst_idx = dst_seg as usize;
                    let seg_bytes = parts[src_idx].length as u64;
                    let dst_offset = u64::from(first_unit_of(seg_list, dst_seg)) * unit_bytes;
                    device.storage.move_segment(src_idx, dst_idx)?;
                    dual.rw_held -= 1;
                    dual.ro_held += 1;
                    dual.rw_budget = dual.rw_budget.saturating_sub(1);
                    dual.ro_budget = (dual.ro_budget + 1).min(dual.ro_count);
                    (
                        src_idx,
                        dst_idx,
                        dual.ro_held,
                        dual.rw_held,
                        dst_offset,
                        seg_bytes,
                        true,
                    )
                }
            }
        };

        if let Some(stream) = stream {
            let device = self.device()?;
            if dual_ro_dst {
                let write = device.storage.write_lease_at(dst_offset, seg_bytes)?;
                platform::write_fill_u8(&write, 0, stream)?.wait()?;
            } else {
                let range = device.storage.lease().slice(dst_offset, seg_bytes)?;
                platform::fill_u8(&range, 0, stream)?.wait()?;
            }
        }
        self.sync_extents();
        tracing::info!(
            ?direction,
            src_idx,
            dst_idx,
            ro_held = new_ro_held,
            rw_held = new_rw_held,
            "migrated physical segment between ImmutableArena and MutableArena"
        );
        Ok((new_ro_held, new_rw_held))
    }

    /// Held segment counts `(ro_held, rw_held)` in `"always"` mode, or `None` in single-arena mode.
    pub(crate) fn dual_held_segments(&self) -> Option<(u32, u32)> {
        let dual = self.device.as_ref()?.segments.as_ref()?.dual.as_ref()?;
        Some((dual.ro_held, dual.rw_held))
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
                u64::from(segments.first_unit(dual.ro_held)) * self.unit_bytes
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
                u64::from(segments.first_unit(dual.rw_held)) * self.unit_bytes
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

    /// The bytes the arena's view spans: the region(s), any GuardHole, the step pages, and any
    /// reserved `"trial"` evacuation spare (0 physical HBM at steady state, included in `View` and
    /// `PerPage` so static CUDA graphs require zero re-capture during `"trial"` evacuation).
    pub(crate) fn bytes(&self) -> u64 {
        self.step_va_start() + self.step_bytes + self.trial_spare_reserved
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
                let Some(dual) = &segments.dual else {
                    return &[];
                };
                let held = usize::try_from(dual.rw_held).unwrap_or(usize::MAX);
                &device.runs_rw[..held.min(device.runs_rw.len())]
            }
            (Some(segments), ArenaSubregion::Immutable) => {
                let held_count = segments
                    .dual
                    .as_ref()
                    .map_or(segments.released_from, |dual| dual.ro_held);
                let held = usize::try_from(held_count).unwrap_or(usize::MAX);
                &device.runs[..held.min(device.runs.len())]
            }
            (Some(segments), ArenaSubregion::Main) => {
                let held_count = segments
                    .dual
                    .as_ref()
                    .map_or(segments.released_from, |dual| dual.ro_held);
                let held = usize::try_from(held_count).unwrap_or(usize::MAX);
                &device.runs[..held.min(device.runs.len())]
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
    /// `"always"` mode returns each sub-arena's physical budget slice (`ro_budget` / `rw_budget`,
    /// summing to `N`) and mapped count (`ro_held` / `rw_held`) so `create_fitting` / `whole`
    /// never double-count physical HBM.
    pub(crate) fn subregion_segments(
        &self,
        subregion: ArenaSubregion,
    ) -> Option<(&[CacheSegment], u32)> {
        let segments = self.device.as_ref()?.segments.as_ref()?;
        match (&segments.dual, subregion) {
            (Some(dual), ArenaSubregion::Immutable) => {
                let len = (dual.ro_budget as usize).min(segments.segments.len());
                Some((&segments.segments[..len], dual.ro_held.min(len as u32)))
            }
            (Some(dual), ArenaSubregion::Mutable) => {
                let len = (dual.rw_budget as usize).min(segments.segments.len());
                Some((&segments.segments[..len], dual.rw_held.min(len as u32)))
            }
            (Some(_), ArenaSubregion::Main) => Some((&segments.segments, segments.released_from)),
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

    /// A lease of the `bytes` from byte `offset` of the arena, checked to lie in memory the
    /// arena maps: in single-arena mode `[0, held)` or `[region, region + step_bytes)`; in dual
    /// mode `[0, ro_held)`, `[mut_va_start, mut_va_start + rw_held)`, or
    /// `[step_va_start, step_va_start + step_bytes)` — never `GuardHole` or a given-back segment.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Result<Lease> {
        let device = self.device()?;
        let step_start = self.step_va_start();
        let step_end = step_start + self.step_bytes;
        let Some(last) = offset.checked_add(bytes) else {
            return Err(Error::Invalid("arena range overflows u64".into()));
        };

        let in_step = offset >= step_start && last <= step_end;
        let in_region = if self.is_dual() {
            let ro_held = self.immutable_held_bytes();
            let mut_start = self.mut_va_start();
            let mut_end = mut_start + self.mutable_held_bytes();
            last <= ro_held || (offset >= mut_start && last <= mut_end)
        } else {
            last <= self.held_bytes()
        };

        if !in_region && !in_step {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside what the arena maps (step pages \
                 [{step_start}, {step_end}))"
            )));
        }
        let lease = if in_region {
            self.extent.lease()?
        } else {
            device.storage.lease()
        };
        Ok(lease.narrow(device.storage.address() + offset, bytes)?)
    }

    /// A lease inside a currently mapped [`TrialSpare`] during `"trial"` evacuation/commit.
    pub(crate) fn trial_spare_range(
        &self,
        spare: &TrialSpare,
        offset: u64,
        bytes: u64,
    ) -> Result<Lease> {
        let device = self.device()?;
        let Some(last) = offset.checked_add(bytes) else {
            return Err(Error::Invalid("trial spare range overflows u64".into()));
        };
        if offset < spare.offset || last > spare.offset + spare.bytes {
            return Err(Error::Invalid(format!(
                "trial spare range [{offset}, {last}) lies outside mapped spare [{}, {})",
                spare.offset,
                spare.offset + spare.bytes
            )));
        }
        Ok(device.storage.lease().slice(offset, bytes)?)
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
    /// per-page shape; in `"trial"` mode, through the reserved evacuation spare (`bytes()`) so
    /// static CUDA graphs need no recapture during evacuation.
    pub(crate) fn appended_bytes(&self) -> u64 {
        if self.trial_spare_reserved > 0 {
            self.bytes()
        } else {
            self.step_va_start()
        }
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

    /// Marks the segments from `first` on of `subregion` as given back and returns the unmap and
    /// Storage-Server release work, for the caller to run off the worker thread and outside the
    /// cache's lock.
    pub(crate) fn detach_release_subregion(
        &mut self,
        subregion: ArenaSubregion,
        first: u32,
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

        let seg_list = &segments.segments;
        let (indices, from, released, held, wait_ro) = match (&mut segments.dual, subregion) {
            (Some(dual), ArenaSubregion::Immutable) => {
                let from = dual.ro_held;
                if first >= from {
                    return Ok(None);
                }
                let indices = (first..from).map(|i| i as usize).collect();
                let released = first_unit_of(seg_list, from) - first_unit_of(seg_list, first);
                dual.ro_held = first;
                let held = u64::from(first_unit_of(seg_list, first)) * unit_bytes;
                self.extent.set_ro(held);
                (indices, from, released, held, true)
            }
            (Some(dual), ArenaSubregion::Mutable) => {
                let from = dual.rw_held;
                if first >= from {
                    return Ok(None);
                }
                let indices = (first..from)
                    .map(|i| dual.rw_start_index + i as usize)
                    .collect();
                let released = first_unit_of(seg_list, from) - first_unit_of(seg_list, first);
                dual.rw_held = first;
                let rw_bytes = u64::from(first_unit_of(seg_list, first)) * unit_bytes;
                let held = dual.mut_va_start + rw_bytes;
                self.extent.set(held);
                (indices, from, released, held, false)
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
                let indices = (first..from).map(|index| index as usize).collect();
                let released = first_unit_of(seg_list, from) - first_unit_of(seg_list, first);
                segments.released_from = first;
                // The extent shrinks before the segments are unmapped: every step issued from here
                // on refuses an entry of them.
                let held = u64::from(first_unit_of(seg_list, first)) * unit_bytes;
                self.extent.set(held);
                (indices, from, released, held, false)
            }
        };

        Ok(Some(SplitRelease {
            device: device.device,
            peers: device.peers.clone(),
            parts: segments.parts.clone(),
            dual_storage: segments.dual_storage,
            storage: Arc::clone(&device.storage),
            indices,
            first,
            from,
            units: released,
            extent: self.extent.clone(),
            held,
            wait_ro,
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
            let mut ro_held = 0;
            for seg in 0..dual.ro_count {
                if !device.storage.segment_mapped(seg as usize)? {
                    break;
                }
                ro_held = seg + 1;
            }
            let mut rw_held = 0;
            for seg in 0..dual.rw_count {
                if !device
                    .storage
                    .segment_mapped(dual.rw_start_index + seg as usize)?
                {
                    break;
                }
                rw_held = seg + 1;
            }
            dual.ro_held = ro_held;
            dual.rw_held = rw_held;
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
    /// the subregion's physical budget for `None`), for the caller to create outside the cache's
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

        let (from, count, indices, first, bytes, dual_ro) = match (&segments.dual, subregion) {
            (Some(dual), ArenaSubregion::Immutable) => {
                let from = dual.ro_held;
                let count = to.map_or(dual.ro_budget, |to| to.min(dual.ro_count));
                if count <= from {
                    return Ok(None);
                }
                let first = u64::from(segments.first_unit(from)) * self.unit_bytes;
                let bytes = u64::from(segments.first_unit(count)) * self.unit_bytes - first;
                let indices = (from..count).map(|i| i as usize).collect();
                (from, count, indices, first, bytes, true)
            }
            (Some(dual), ArenaSubregion::Mutable) => {
                let from = dual.rw_held;
                let count = to.map_or(dual.rw_budget, |to| to.min(dual.rw_count));
                if count <= from {
                    return Ok(None);
                }
                let first =
                    dual.mut_va_start + u64::from(segments.first_unit(from)) * self.unit_bytes;
                let bytes = u64::from(segments.first_unit(count)) * self.unit_bytes
                    - u64::from(segments.first_unit(from)) * self.unit_bytes;
                let indices = (from..count)
                    .map(|i| dual.rw_start_index + i as usize)
                    .collect();
                (from, count, indices, first, bytes, false)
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
                (from, count, indices, first, bytes, false)
            }
        };

        Ok(Some(SplitRestore {
            device: device.device,
            peers: device.peers.clone(),
            parts: segments.parts.clone(),
            dual_storage: segments.dual_storage,
            dual_ro,
            storage: Arc::clone(&device.storage),
            indices,
            from,
            count,
            range: (first, bytes),
        }))
    }

    /// Records the segments `[0, held)` of `subregion` as held once a [`SplitRestore`] completed:
    /// the extent grows only once they are mapped again.
    pub(crate) fn commit_restore_subregion(&mut self, subregion: ArenaSubregion, held: u32) {
        if let Some(segments) = self
            .device
            .as_mut()
            .and_then(|device| device.segments.as_mut())
        {
            match (&mut segments.dual, subregion) {
                (Some(dual), ArenaSubregion::Immutable) => {
                    dual.ro_held = held;
                    dual.ro_budget = dual.ro_budget.max(held);
                }
                (Some(dual), ArenaSubregion::Mutable) => {
                    dual.rw_held = held;
                    dual.rw_budget = dual.rw_budget.max(held);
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
    first: u32,
    from: u32,
    units: u32,
    /// The arena's extent, already shrunk to `held` bytes: the launches issued before it shrank
    /// may still lease the units given back.
    extent: Extent,
    held: u64,
    wait_ro: bool,
}

/// How long a give-back waits for the launches that still lease its units: a replay or an eager
/// forward ends in milliseconds, so one that has not ended by then is stuck, and the give-back is
/// refused rather than unmap memory it may still write.
const RETURN_BOUND: Duration = Duration::from_secs(60);

impl SplitRelease {
    /// Unmaps the detached segments and drops their keys at `owner`, once no launch leases them
    /// any more ([`Extent::wait_returned`] / [`Extent::wait_ro_returned`]).
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let began = std::time::Instant::now();
        if self.wait_ro {
            self.extent.wait_ro_returned(self.held, RETURN_BOUND)?;
        } else {
            self.extent.wait_returned(self.held, RETURN_BOUND)?;
        }
        let config = SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            // Releasing or restoring retained parts reserves no addresses.
            spares: &[],
            dual: self.dual_storage,
        };
        owner.release_segments(&config, &self.storage, &self.indices)?;

        tracing::info!(
            first = self.first,
            segments = self.from - self.first,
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
    storage: Arc<Storage>,
    indices: Vec<usize>,
    from: u32,
    count: u32,
    /// The byte range of the arena the segments hold.
    range: (u64, u64),
}

impl SplitRestore {
    /// The held-segment count to commit once [`Self::run`] succeeds.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Creates the segments again at their addresses, then zeroes them on `stream` and
    /// synchronizes it (via `write_fill_u8` for hardware-RO `DualReadOnly` segments). A failed
    /// zeroing gives the segments back.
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
        owner.restore_segments(&config, &self.storage, &self.indices)?;

        let (first, _bytes) = self.range;
        // Zero each restored segment at its own mapped base address inside one `Issued` so every
        // restored segment receives a direct filling write before waiting on a single point.
        let zeroed: Result<()> = (|| {
            let mut filled = platform::Issued::new(stream);
            let mut offset = first;
            for &index in &self.indices {
                let length = self.parts[index].length as u64;
                if self.dual_ro {
                    let write = self.storage.write_lease_at(offset, length)?;
                    filled.join(platform::write_fill_u8(&write, 0, stream)?)?;
                } else {
                    let range = self.storage.lease().slice(offset, length)?;
                    filled.join(platform::fill_u8(&range, 0, stream)?)?;
                }
                offset += length;
            }
            filled.wait()?;
            Ok(())
        })();
        if let Err(error) = zeroed {
            owner
                .release_segments(&config, &self.storage, &self.indices)
                .map_err(|undo| {
                    Error::Invariant(format!(
                        "a wake failed ({error}), and giving the segments it restored back \
                         failed too ({undo})"
                    ))
                })?;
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

/// Temporarily mapped evacuation storage for `"trial"` mode (`write_protection = "trial"`).
/// Dropping unmaps and frees the physical pages immediately so steady-state overhead stays zero.
pub(crate) struct TrialSpare {
    storage: Option<Arc<Storage>>,
    index: usize,
    offset: u64,
    bytes: u64,
}

impl TrialSpare {
    /// Unified arena byte offset where the mapped trial evacuation spare starts.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// Exact granularity-aligned bytes currently mapped.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for TrialSpare {
    fn drop(&mut self) {
        let Some(storage) = &self.storage else {
            return;
        };
        if let Err(error) = storage.release_segments(&[self.index]) {
            tracing::error!(%error, "trial evacuation spare segment was not released");
        }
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

/// Computes initial `(ro_budget, rw_budget)` summing to `total` physical segments from
/// `mutable_fraction` (`(0, 1)`). With `total >= 2`, both arenas get at least 1 segment; with
/// `total == 1`, `MutableArena` gets 1 and `ImmutableArena` gets 0.
pub(crate) fn initial_dual_split(total: u32, mutable_fraction: f64) -> (u32, u32) {
    if total == 0 {
        return (0, 0);
    }
    if total == 1 {
        return (0, 1);
    }
    let rw = ((f64::from(total)) * mutable_fraction)
        .round()
        .clamp(1.0, f64::from(total - 1)) as u32;
    (total - rw, rw)
}

/// Computes initial `(target_ro, target_rw)` segment counts summing to `target_total` for a
/// dual-arena (`"always"`) rank whose full region spans `units` segments and currently holds
/// `existing = (existing_ro, existing_rw)` segments in the buffer pool's segment tables.
///
/// On a fresh region (`existing == (0, 0)`), funds `MutableArena` (`kv_rw`) first up to the full
/// arena's `rw_budget`, leaving 1 segment for `ImmutableArena` (`kv_ro`) when `target_total >= 2`.
/// `precopy` and switch `Import` allocate destination pages in `kv_rw` before publishing to
/// `kv_ro`, so funding `kv_rw` up front avoids starving imports behind an empty `kv_ro` while
/// keeping total physical HBM identical (`target_ro + target_rw == target_total`). When
/// `target_total == units`, this reduces identically to `initial_dual_split(units, rw_share)`.
pub(crate) fn initial_dual_targets(
    units: u32,
    (existing_ro, existing_rw): (u32, u32),
    target_total: u32,
    rw_share: f64,
) -> (u32, u32) {
    if existing_ro == 0 && existing_rw == 0 && target_total > 0 {
        let (_, full_rw_budget) = initial_dual_split(units, rw_share);
        let rw = if target_total >= 2 {
            (target_total - 1).min(full_rw_budget)
        } else {
            target_total
        };
        (target_total.saturating_sub(rw), rw)
    } else {
        let (ideal_ro, _) = initial_dual_split(target_total, rw_share);
        let ro = ideal_ro
            .max(existing_ro)
            .min(target_total.saturating_sub(existing_rw));
        (ro, target_total.saturating_sub(ro))
    }
}

/// Takes the arena of `parts` segments of units of `unit_bytes` and `step_bytes` of step pages,
/// keyed by `epoch`, the rank's own, on `device`, which `peers` address, from `owner`, honoring
/// `protection` (`"always"`, `"trial"`, or `"off"`).
fn split(
    (parts, unit_bytes, step_bytes, epoch): (&[PlaneSegment], u64, u64, u64),
    protection: ArenaProtection,
    (guard_bytes, trial_spare_reserved): (u64, u64),
    (device, peers, spare): (DeviceId, &[DeviceId], usize),
    owner: &dyn ExclusiveStorage,
) -> Result<Split> {
    let count = parts.len();
    let dual_storage = protection.mode != WriteProtection::Off;
    let region_bytes: u64 = parts
        .iter()
        .map(|part| u64::from(part.segment.units) * unit_bytes)
        .sum();

    let (ro_budget, _rw_budget) = match protection.mode {
        WriteProtection::Always => initial_dual_split(count as u32, protection.mutable_fraction),
        WriteProtection::Trial | WriteProtection::Off => (0, 0),
    };
    let requested_total = parts.iter().filter(|p| p.create).count() as u32;
    let ro_create_cap = match (protection.mode, protection.initial_rw_segments) {
        (WriteProtection::Always, Some(_)) => count as u32,
        (WriteProtection::Always, None) => {
            initial_dual_split(requested_total, protection.mutable_fraction).0
        }
        (WriteProtection::Trial | WriteProtection::Off, _) => count as u32,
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
            // [ImmutableArena (N DualReadOnly, retained) | GuardHole (Guard) | MutableArena (N ReadWrite, local)]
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
        WriteProtection::Trial | WriteProtection::Off => {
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

    // Dedicated lazy-mapped evacuation spare in `"trial"` mode (0 physical HBM at steady state).
    let trial_spare = if protection.mode == WriteProtection::Trial && trial_spare_reserved > 0 {
        let va_offset: u64 = segment_parts.iter().map(|p| p.length as u64).sum();
        let index = segment_parts.len();
        segment_parts.push(SegmentPart {
            length: trial_spare_reserved as usize,
            column: 4,
            segment: CacheSegment {
                epoch,
                ordinal: 0,
                units: 0,
            },
            create: false,
            kind: SegmentKind::ReadWrite,
            local: true,
        });
        Some((index, va_offset, trial_spare_reserved as usize))
    } else {
        None
    };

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
    let dual = if protection.mode == WriteProtection::Always {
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
        let eff_ro_budget = ro_held
            .max(ro_budget)
            .min((count as u32).saturating_sub(rw_target));
        let eff_rw_budget = (count as u32).saturating_sub(eff_ro_budget);
        Some(DualLayout {
            ro_count: count as u32,
            ro_held,
            ro_budget: eff_ro_budget,
            rw_start_index,
            rw_count: count as u32,
            rw_held: rw_target,
            rw_budget: eff_rw_budget,
            mut_va_start: region_bytes + guard_bytes,
        })
    } else {
        None
    };

    // Every retained segment's run, mapped or given back: a segment created again later keeps its
    // key, so the runs of the segments held at any time are the first ones (`Arena::runs_of`).
    let mut runs = Vec::with_capacity(count);
    let mut keyed = true;
    let mut runs_rw = Vec::with_capacity(if dual.is_some() { count } else { 0 });
    let mut keyed_rw = dual.is_some();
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
        } else if dual.is_some() && index >= rw_start_index && index < rw_start_index + count {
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

    let released_from = if let Some(dual) = &dual {
        dual.ro_held + dual.rw_held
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

    if !keyed {
        runs.clear();
    }
    if !keyed_rw {
        runs_rw.clear();
    }

    let segments = Segments {
        segments: parts.iter().map(|part| part.segment).collect(),
        released_from,
        parts: segment_parts,
        spares,
        dual_storage,
        dual,
        trial_spare,
    };
    Ok((storage, Some(segments), runs, runs_rw, created))
}

#[cfg(test)]
/// Whether the `bytes` from byte `offset` lie whole in memory an arena maps, the arena stated as
/// `(held, region, end)`: its region's held extent `[0, held)` or its step pages
/// `[region, end)`. A range that reaches into the units between, which the arena gave back, or
/// past `end` is not.
fn addressable((held, region, end): (u64, u64, u64), offset: u64, bytes: u64) -> bool {
    let Some(last) = offset.checked_add(bytes) else {
        return false;
    };
    last <= held || (offset >= region && last <= end)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Extent, addressable};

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

    /// A range is addressable whole inside the held extent or whole inside the step pages, and
    /// in no unit the arena gave back between them.
    #[test]
    fn a_range_of_a_given_back_unit_is_not_addressable() {
        // A region of 4 units of 16 bytes, the last given back, then 32 bytes of step pages.
        let arena = (48, 64, 96);
        assert!(addressable(arena, 0, 48));
        assert!(addressable(arena, 64, 32));
        assert!(!addressable(arena, 40, 16), "into the given-back unit");
        assert!(!addressable(arena, 48, 16), "the given-back unit");
        assert!(
            !addressable(arena, 56, 16),
            "from the given-back unit into the step pages"
        );
        assert!(!addressable(arena, 64, 40), "past the step pages");
        assert!(!addressable(arena, u64::MAX, 2), "an overflowing range");
    }

    /// `initial_dual_split` conserves exact physical segments (`ro + rw == total`) and gives both
    /// arenas at least 1 segment whenever `total >= 2`.
    #[test]
    fn initial_dual_split_conserves_physical_segments() {
        use super::initial_dual_split;

        assert_eq!(initial_dual_split(0, 0.15), (0, 0));
        assert_eq!(initial_dual_split(1, 0.15), (0, 1));
        for total in [2_u32, 4, 8, 10, 64] {
            for frac in [0.01, 0.15, 0.25, 0.5, 0.99] {
                let (ro, rw) = initial_dual_split(total, frac);
                assert_eq!(ro + rw, total, "total={total}, frac={frac}");
                assert!(ro >= 1 && rw >= 1, "total={total}, frac={frac}");
            }
        }
        assert_eq!(initial_dual_split(8, 0.25), (6, 2));
        assert_eq!(initial_dual_split(10, 0.15), (8, 2));
    }

    /// `initial_dual_targets` funds `kv_rw` up to the full arena's `rw_budget` on fresh regions
    /// (keeping 1 segment for `kv_ro` when `target_total >= 2`), matches `initial_dual_split`
    /// identically when `target_total == units`, and preserves existing shared tables on
    /// same-layout updates.
    #[test]
    fn initial_dual_targets_funds_rw_first_on_fresh_regions_and_preserves_existing() {
        use super::{initial_dual_split, initial_dual_targets};

        // Fresh cross-layout TP2 (26,900 units, rw_budget=4,035, initial target=991):
        assert_eq!(initial_dual_targets(26_900, (0, 0), 991, 0.15), (1, 990));
        // Fresh cross-layout TP4 (8,042 units, rw_budget=1,206, initial target=125):
        assert_eq!(initial_dual_targets(8_042, (0, 0), 125, 0.15), (1, 124));
        // Fresh single-segment open:
        assert_eq!(initial_dual_targets(10, (0, 0), 1, 0.15), (0, 1));
        // Fresh full-arena open reduces identically to `initial_dual_split`:
        for total in [2_u32, 8, 10, 64, 1_000] {
            assert_eq!(
                initial_dual_targets(total, (0, 0), total, 0.15),
                initial_dual_split(total, 0.15)
            );
        }
        // Same-layout update beside existing tables preserves `(existing_ro, existing_rw)`:
        assert_eq!(
            initial_dual_targets(26_900, (3_400, 958), 4_358, 0.15),
            (3_400, 958)
        );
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
}

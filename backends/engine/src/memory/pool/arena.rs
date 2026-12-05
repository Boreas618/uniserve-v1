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

use platform::{DeviceId, DevicePtr, DeviceRange, Lease, Stream};
use tensor::{DType, Tensor};

use super::segments::{self, PlaneSegment};
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::exclusive::{
    CachePlaneRun, CacheSegment, ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig,
};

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
    /// The first segment given back; the segment count while none is.
    released_from: u32,
    /// The parts of the storage in address order: one per segment, then the step pages' part.
    parts: Vec<SegmentPart>,
    /// The reserved length of each spare segment, which lie after the parts in address order
    /// (module documentation, "Spare segments"); empty for an arena that reserves none.
    spares: Vec<usize>,
}

impl Segments {
    fn count(&self) -> u32 {
        self.segments.len() as u32
    }

    /// The first unit of segment `index`.
    fn first_unit(&self, index: u32) -> u32 {
        self.segments
            .iter()
            .take(index as usize)
            .map(|segment| segment.units)
            .sum()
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
    /// Where the Storage Server retains every unit's bytes, run by run. A split arena holds one
    /// run per segment in unit order, of the segments given back too, whose storage keeps its key
    /// when it is created again; [`Arena::runs`] states those of the segments held.
    runs: Vec<CachePlaneRun>,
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
    live: BTreeMap<u64, usize>,
}

/// A launch's share of the region, returned to the ledger when its lease drops.
struct Launched {
    held: Arc<Held>,
    end: u64,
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
                live: BTreeMap::new(),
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

    /// States that the arena holds `bytes`.
    fn set(&self, bytes: u64) {
        self.ledger().bytes = bytes;
    }

    /// A launch's lease of the region's held extent as it is now, `[0, bytes)` of the arena:
    /// what a replay or an eager forward that addresses the region by index holds until the
    /// device ran it ([`platform::Issued`]). An arena of no device lends a range at address
    /// zero, which no launch reads; an arena whose storage was dropped lends an empty lease.
    pub(crate) fn lease(&self) -> Lease {
        let storage = match &self.0.storage {
            Some(storage) => match storage.upgrade() {
                Some(storage) => Some(storage),
                None => return Lease::empty(),
            },
            None => None,
        };
        let mut ledger = self.ledger();
        let end = ledger.bytes;
        *ledger.live.entry(end).or_default() += 1;
        drop(ledger);

        let address = storage.as_ref().map_or(0, |storage| storage.address());
        #[expect(
            clippy::disallowed_methods,
            reason = "an owner states the range of its own memory to mint its lease"
        )]
        let range = DeviceRange::new(DevicePtr::from_address(address), end as usize);
        let launched = Launched {
            held: Arc::clone(&self.0),
            end,
            _storage: storage,
        };
        // SAFETY: the share keeps the storage, and with it the reservation, alive; the units of
        // `[0, end)` stay mapped while it lives, since a give-back past `end` waits for it
        // (`wait_returned`) before it unmaps them.
        unsafe { Lease::new(Arc::new(launched), range) }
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
    device: Option<DeviceArena>,
    /// The bytes of the region the arena holds, which every change of its segments restates.
    extent: Extent,
}

impl Arena {
    /// An arena of `units` units of `unit_bytes` and `step_bytes` of step pages that holds no
    /// storage: every tensor is a meta tensor.
    pub(crate) fn meta(units: u32, unit_bytes: u64, step_bytes: u64) -> Result<Self> {
        check(units, unit_bytes)?;

        Ok(Self {
            units,
            unit_bytes,
            step_bytes,
            device: None,
            extent: Extent::new(u64::from(units) * unit_bytes, None),
        })
    }

    /// Takes the arena of `units` units of `unit_bytes` and `step_bytes` of step pages on
    /// `device` from `owner`, addressed by `device` and each of `peers`, the region's memory in
    /// `parts` segments when the arena splits, and zeroes what was created for this rank on
    /// `stream`, which is synchronized before returning. An arena that exists keeps its bytes:
    /// another epoch that names the region serves the pages it published from them. A split
    /// arena whose step pages may grow (`spares`, a model that keeps a recurrent state) reserves
    /// its spare segments (module documentation, "Spare segments").
    ///
    /// # Errors
    ///
    /// Segments that do not hold `units` units, the segments given back not being the last ones,
    /// or a storage `owner` refuses.
    pub(crate) fn open(
        (units, unit_bytes, step_bytes, spares): (u32, u64, u64, bool),
        parts: Option<&[PlaneSegment]>,
        (device, peers, epoch): (DeviceId, &[DeviceId], u64),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        check(units, unit_bytes)?;
        let peers = peers.to_vec();
        let region_bytes = u64::from(units) * unit_bytes;

        let (storage, segments, runs, created) = match parts {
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
                    true => vec![(0, region_bytes + step_bytes)],
                    false => Vec::new(),
                };
                (storage, None, runs, created)
            }
            Some(parts) => {
                if segments::units(parts) != units {
                    return Err(Error::Invalid(
                        "the arena's segments do not hold its units".into(),
                    ));
                }
                // Each spare segment can hold step pages of any size the device's memory holds.
                let spare = match spares {
                    true => {
                        let granularity = platform::PhysicalAllocation::granularity(device)?;
                        let total = usize::try_from(device.total_memory()?).map_err(|_| {
                            Error::Invalid("the device holds more memory than is addressed".into())
                        })?;
                        total.next_multiple_of(granularity)
                    }
                    false => 0,
                };
                split(
                    (parts, unit_bytes, step_bytes, epoch),
                    (device, &peers, spare),
                    owner,
                )?
            }
        };

        // The memory trace states the reservation's layout, to place a device's fault in it.
        if platform::trace::enabled() {
            let base = storage.address();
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
                base + region_bytes,
                base + region_bytes + step_bytes,
                &spares,
            );
        }

        // Each range lies in the storage just taken, mapped since it was created for this rank.
        let mut zeroed = platform::Issued::new(stream);
        for (offset, bytes) in &created {
            let range = storage.lease().slice(*offset, *bytes)?;
            zeroed.join(platform::fill_u8(&range, 0, stream)?)?;
        }
        zeroed.wait()?;

        let extent = Extent::new(0, Some(&storage));
        let arena = Self {
            units,
            unit_bytes,
            step_bytes,
            device: Some(DeviceArena {
                device,
                peers,
                storage,
                segments,
                runs,
            }),
            extent,
        };
        arena.extent.set(arena.held_bytes());
        Ok(arena)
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

    /// The bytes the arena's view spans: the region's memory and the step pages.
    pub(crate) fn bytes(&self) -> u64 {
        self.region_bytes() + self.step_bytes
    }

    /// Where the Storage Server retains every unit's bytes, run by run: of a split arena, the
    /// runs of the segments it holds now, `[0, held)`, which a release and a restore move; empty
    /// for an arena of no device or not retained at a Storage Server.
    pub(crate) fn runs(&self) -> &[CachePlaneRun] {
        let Some(device) = &self.device else {
            return &[];
        };
        match &device.segments {
            None => &device.runs,
            Some(segments) => {
                let held = usize::try_from(segments.released_from).unwrap_or(usize::MAX);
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

    /// The segments the arena holds, `[0, held)`: all of them for an arena that does not split.
    pub(crate) fn held_segments(&self) -> u32 {
        self.device
            .as_ref()
            .and_then(|device| device.segments.as_ref())
            .map_or(0, |segments| segments.released_from)
    }

    /// The bytes the arena maps on the device; a sleeping rank's segments are not in it.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        match &self.device {
            None => 0,
            Some(_) => self.held_bytes() + self.step_bytes,
        }
    }

    /// The bytes of the region's memory the arena holds now (module documentation, "The held
    /// extent"): of a split arena the units of the segments `[0, held)`, the whole region of any
    /// other.
    pub(crate) fn held_bytes(&self) -> u64 {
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
    /// arena maps: the region's held extent or the step pages after the region
    /// ([`addressable`]), never a unit of a segment the arena gave back. A range of the held
    /// extent is leased from the extent's ledger ([`Extent::lease`]), so a give-back of its units
    /// waits until the device passed the copy or fill that holds the lease; the step pages, which
    /// the arena maps for its life, are leased from its storage.
    ///
    /// # Errors
    ///
    /// A range that reaches a given-back unit or past the arena's view, or an arena of no
    /// device.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Result<Lease> {
        let device = self.device()?;
        let held = self.held_bytes();
        if !addressable((held, self.region_bytes(), self.bytes()), offset, bytes) {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside what the arena maps: its region's \
                 held extent of {held} bytes and its step pages from byte {} to {}",
                self.region_bytes(),
                self.bytes()
            )));
        }
        let lease = match offset + bytes <= held {
            true => self.extent.lease(),
            false => device.storage.lease(),
        };
        Ok(lease.narrow(device.storage.address() + offset, bytes)?)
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

    /// Marks the segments from `first` on as given back and returns the unmap and Storage-Server
    /// release work, for the caller to run off the worker thread and outside the cache's lock.
    pub(crate) fn detach_release(&mut self, first: u32) -> Result<Option<SplitRelease>> {
        let units = self.units;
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
        let released = segments.first_unit(from) - segments.first_unit(first);
        segments.released_from = first;
        // The extent shrinks before the segments are unmapped: every step issued from here on
        // refuses an entry of them.
        let held = u64::from(segments.first_unit(first)) * self.unit_bytes;
        self.extent.set(held);

        Ok(Some(SplitRelease {
            device: device.device,
            peers: device.peers.clone(),
            parts: segments.parts.clone(),
            storage: Arc::clone(&device.storage),
            indices,
            first,
            from,
            units: released,
            extent: self.extent.clone(),
            held,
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

        let mut held = 0;
        for segment in 0..segments.count() {
            if !device.storage.segment_mapped(segment as usize)? {
                break;
            }
            held = segment + 1;
        }
        segments.released_from = held;
        let held = u64::from(segments.first_unit(held)) * self.unit_bytes;
        self.extent.set(held);
        Ok(())
    }

    /// The given-back segments to create again, those before segment `to` (every one for
    /// `None`), for the caller to create outside the cache's lock and the worker thread, then
    /// [`Self::commit_restore`]. `to` counts segments from the arena's first, not from those
    /// held, so every rank of a region asked for the same `to` ends holding the same segments
    /// whatever each held before; none when the arena holds segment `to` already.
    pub(crate) fn prepare_restore(&self, to: Option<u32>) -> Result<Option<SplitRestore>> {
        let device = self.device()?;
        let Some(segments) = device.segments.as_ref() else {
            return Err(Error::Invalid(format!(
                "the arena of {} units is not split into segments, which is what gives storage \
                 back",
                self.units
            )));
        };

        let from = segments.released_from;
        let count = to.map_or(segments.count(), |to| to.min(segments.count()));
        if count <= from {
            return Ok(None);
        }
        let first = u64::from(segments.first_unit(from)) * self.unit_bytes;
        let bytes = u64::from(segments.first_unit(count)) * self.unit_bytes - first;

        Ok(Some(SplitRestore {
            device: device.device,
            peers: device.peers.clone(),
            parts: segments.parts.clone(),
            storage: Arc::clone(&device.storage),
            indices: (from..count).map(|index| index as usize).collect(),
            from,
            count,
            range: (first, bytes),
        }))
    }

    /// Records the segments `[0, held)` as held once a [`SplitRestore`] completed: the extent
    /// grows only once they are mapped again.
    pub(crate) fn commit_restore(&mut self, held: u32) {
        if let Some(segments) = self
            .device
            .as_mut()
            .and_then(|device| device.segments.as_mut())
        {
            segments.released_from = held;
        }
        self.extent.set(self.held_bytes());
    }
}

/// Detached segment-release work returned by [`Arena::detach_release`].
pub(crate) struct SplitRelease {
    device: DeviceId,
    peers: Vec<DeviceId>,
    parts: Vec<SegmentPart>,
    storage: Arc<Storage>,
    indices: Vec<usize>,
    first: u32,
    from: u32,
    units: u32,
    /// The arena's extent, already shrunk to `held` bytes: the launches issued before it shrank
    /// may still lease the units given back.
    extent: Extent,
    held: u64,
}

/// How long a give-back waits for the launches that still lease its units: a replay or an eager
/// forward ends in milliseconds, so one that has not ended by then is stuck, and the give-back is
/// refused rather than unmap memory it may still write.
const RETURN_BOUND: Duration = Duration::from_secs(60);

impl SplitRelease {
    /// Unmaps the detached segments and drops their keys at `owner`, once no launch leases them
    /// any more ([`Extent::wait_returned`]).
    ///
    /// # Errors
    ///
    /// A launch that still leases the segments after [`RETURN_BOUND`]: nothing is unmapped, and
    /// the caller restates the segments held (`Arena::reconcile_released`); what `owner`
    /// refuses.
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let began = std::time::Instant::now();
        self.extent.wait_returned(self.held, RETURN_BOUND)?;
        let config = SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            // Releasing or restoring retained parts reserves no addresses.
            spares: &[],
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

/// Detached segment-restore work returned by [`Arena::prepare_restore`].
pub(crate) struct SplitRestore {
    device: DeviceId,
    peers: Vec<DeviceId>,
    parts: Vec<SegmentPart>,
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
    /// synchronizes it. A failed zeroing gives the segments back.
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage, stream: &Stream) -> Result<()> {
        let began = std::time::Instant::now();
        let config = SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            // Releasing or restoring retained parts reserves no addresses.
            spares: &[],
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
                let range = self.storage.lease().slice(offset, length)?;
                filled.join(platform::fill_u8(&range, 0, stream)?)?;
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

/// What [`split`] takes: the storage, its segments, the runs it retains and the byte ranges
/// created for this rank.
type Split = (
    Arc<Storage>,
    Option<Segments>,
    Vec<CachePlaneRun>,
    Vec<(u64, u64)>,
);

/// Takes the arena of `parts` segments of units of `unit_bytes` and `step_bytes` of step pages,
/// keyed by `epoch`, the rank's own, on `device`, which `peers` address, from `owner`, with
/// [`SPARES`] spare segments of `spare` bytes after them (none for zero).
///
/// # Errors
///
/// When `owner` refuses the storage, or the segments given back are not the last ones.
fn split(
    (parts, unit_bytes, step_bytes, epoch): (&[PlaneSegment], u64, u64, u64),
    (device, peers, spare): (DeviceId, &[DeviceId], usize),
    owner: &dyn ExclusiveStorage,
) -> Result<Split> {
    let count = parts.len();
    let mut segment_parts: Vec<SegmentPart> = parts
        .iter()
        .map(|part| SegmentPart {
            length: (u64::from(part.segment.units) * unit_bytes) as usize,
            column: 0,
            segment: part.segment,
            create: part.create,
        })
        .collect();
    // The step pages: one part keyed by the rank's own epoch, which no other epoch maps.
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
    let (storage, made) = owner.segmented(&config)?;

    // Every segment's run, mapped or given back: a segment created again later keeps its key, so
    // the runs of the segments held at any time are the first ones (`Arena::runs`). Storage local
    // to the process has no key, and no run is stated of it.
    let mut runs = Vec::with_capacity(count);
    let mut keyed = true;
    let mut created = Vec::new();
    let mut first = 0;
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
        }
        if made.get(index).copied().unwrap_or(false) {
            created.push((offset, part.length as u64));
        }
        first += part.segment.units;
        offset += part.length as u64;
    }

    // The segments given back, which no rank of the region holds, are the last ones.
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

    if !keyed {
        runs.clear();
    }

    let segments = Segments {
        segments: parts.iter().map(|part| part.segment).collect(),
        released_from,
        parts: segment_parts,
        spares,
    };
    Ok((storage, Some(segments), runs, created))
}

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
        let before = extent.lease();
        assert_eq!(before.bytes(), 64);

        // The arena gives back the units from byte 48: the launch issued before still leases
        // them, one issued after does not.
        extent.set(48);
        let after = extent.lease();
        assert_eq!(after.bytes(), 48);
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
}

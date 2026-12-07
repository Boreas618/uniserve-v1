//! One allocation the worker owns or maps.
//!
//! A [`Storage`] is one allocation: device storage this process created, or a mapping of storage
//! the host's Storage Server retains (a weight's allocation, a cache plane, a rank's part of a
//! host region). Dropping the last reference releases the allocation
//! or the mapping without waiting for device work, so an owner retires every device access to a
//! storage before it drops it.
//!
//! A forward reads and writes a storage through a tensor: [`Storage::external`] gives the tensor
//! over a window of a device allocation, which execution lends for the duration of a call
//! (`ops::external`). The tensor holds the storage's lease ([`Storage::lease`]), and so does a
//! graph captured over it, so the storage is released only once both are gone.

use std::os::fd::OwnedFd;
use std::sync::{Arc, Mutex};

use platform::private::{self, PrivateAllocation};
use platform::{
    DeviceAllocation, DeviceId, DeviceRange, DualMapping, HostRegistration, Lease, PeerMapping,
    Protection, Quiet, ReadWrite, SegmentKind, SegmentedMapping,
};
use tensor::{DType, Shape, Tensor};

use crate::error::{Error, Result};

use service::lock;

/// One allocation owned by the worker: device storage, or a mapping of storage another process
/// created.
pub struct Storage {
    kind: Kind,
}

/// What a [`Storage`] holds.
enum Kind {
    /// Process-private device storage carved from `platform::private` (pre-booked in
    /// `Item::Private` or `Item::Shadow` before `cuMemCreate`).
    Private(PrivateAllocation),
    /// Exportable device storage this process created and holds (standalone local storage).
    Device(DeviceAllocation),
    /// A device allocation the Storage Server retains, mapped into this process through its
    /// descriptor. Behind a lock because an expert commit replaces the physical allocation
    /// under the mapping's address ([`Storage::rebind`]).
    Mapped(Mutex<PeerMapping>),
    /// Host storage the Storage Server keeps: a memfd mapped into this process and registered
    /// for device copies.
    HostMapped(HostMapping),
    /// Device storage in segments mapped back to back in one reserved address range, each a
    /// physical allocation of its own that the Storage Server retains by its descriptor,
    /// released and mapped again at its place: a KV cache plane that gives part of its storage
    /// back while every address stays valid.
    Segmented {
        device: DeviceId,
        /// The reserved range, mapped or not, as the mapping stated it at its reservation; the
        /// reservation never moves, so it is read without the mapping's lock.
        range: DeviceRange,
        mapping: Mutex<SegmentedMapping>,
    },
    /// Same-process single-handle VMM dual mapping with inline `Guard` holes and base-private
    /// `Lease<ReadWrite>` alias for hardware read-only `ImmutableArena` segments (`"always"` mode)
    /// and in-place `ReadWrite` <-> `ReadOnly` segment protection (`"trial"` mode).
    DualSegmented {
        device: DeviceId,
        /// The reserved kernel-facing range (including guard holes), as the mapping stated it at
        /// its reservation; the reservation never moves, so it is read without the mapping's lock.
        range: DeviceRange,
        mapping: Mutex<DualMapping>,
    },
}

/// Maximum bytes pinned in a single `cuMemHostRegister` call for unit-indexed host KV parts.
///
/// Bounding each registration slice to <= 64 MiB (or one exact LCM quantum of `unit_bytes` and
/// the OS page size when larger, e.g. 122.8 MiB for 16,097,280 B GDN units on 64 KiB pages)
/// prevents a single `cuMemHostRegister` call from holding Linux `mmap_lock` and `driver_gate`
/// for tens of milliseconds during live switch-time host attachment.
const HOST_REGISTER_CHUNK_BYTES: usize = 64 << 20;

/// Process-local gate serializing individual `cuMemHostRegister` slices across local rank threads
/// and enforcing closed-loop `<= 20%` aggregate duty-cycle pacing (`4 * dt`, capped at 40 ms)
/// whenever [`platform::live_release_pacing_active`] is true (switch-time live host attachment),
/// while running at 100% full speed with zero sleep during cold start.
///
/// Lock order: `extend_lock < HOST_REGISTER_GATE < driver_gate < CUDA driver locks`.
static HOST_REGISTER_GATE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Runs one `cuMemHostRegister` slice under `HOST_REGISTER_GATE`, enforcing the process-wide
/// `<= 20%` aggregate duty cycle whenever live-release pacing is active. Never holds any lock
/// while sleeping.
fn run_paced_host_register<R>(op: impl FnOnce() -> R) -> R {
    let mut next_allowed = loop {
        let guard = lock(&HOST_REGISTER_GATE);
        if platform::live_release_pacing_active()
            && let Some(until) = *guard
        {
            let now = std::time::Instant::now();
            if until > now {
                let wait = until - now;
                drop(guard);
                std::thread::sleep(wait);
                continue;
            }
        }
        break guard;
    };
    let started = std::time::Instant::now();
    let out = op();
    if platform::live_release_pacing_active() {
        let delay = platform::live_release_pace_delay(started.elapsed());
        *next_allowed = (!delay.is_zero()).then(|| std::time::Instant::now() + delay);
    } else {
        *next_allowed = None;
    }
    out
}

/// Non-destructively faults physical pages and installs page-table entries for
/// `[pointer, pointer + len)` on the calling thread's NUMA node BEFORE entering
/// `HOST_REGISTER_GATE` and `driver_gate` for `cuMemHostRegister_v2`.
///
/// On Linux `memfd`, newly extended tail pages are sparse holes until first fault; moving kernel
/// page allocation and zero-fill out of `cuMemHostRegister_v2` avoids holding `driver_gate`
/// (which blocks live collective decode launches) across tens of milliseconds of page faults.
fn prefault_host_slice(pointer: *mut u8, len: usize, writable: bool) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        // Linux 5.14+ ABI constants (`<asm-generic/mman-common.h>`): non-destructively populates
        // read or write page-table entries without modifying existing bytes in the shared memfd.
        const MADV_POPULATE_READ: libc::c_int = 22;
        const MADV_POPULATE_WRITE: libc::c_int = 23;
        let advice = if writable {
            MADV_POPULATE_WRITE
        } else {
            MADV_POPULATE_READ
        };
        // SAFETY: `[pointer, pointer + len)` is a live `mmap` range owned by the caller; `madvise`
        // with `MADV_POPULATE_*` is strictly non-destructive and best-effort (ignores `EINVAL` on
        // older kernels).
        unsafe {
            let _ = libc::madvise(pointer.cast(), len, advice);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pointer, len, writable);
    }
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

/// Computes the largest byte quantum `<= max_chunk_bytes` that is an exact multiple of both
/// `unit_bytes` and `page_size` (falling back to one aligned quantum when the least common
/// multiple exceeds `max_chunk_bytes`).
///
/// Every non-final `cuMemHostRegister` slice boundary placed at a multiple of this quantum is
/// simultaneously OS-page-aligned and unit-aligned so individual unit transfers never straddle two
/// registrations. Returns `usize::MAX` when `unit_bytes == 0` (monolithic host mappings that
/// expose a single [`HostMapping::primary_range`]).
pub(crate) fn host_register_chunk_bytes(
    unit_bytes: usize,
    page_size: usize,
    max_chunk_bytes: usize,
) -> usize {
    if unit_bytes == 0 {
        return usize::MAX;
    }
    let page = page_size.max(1);
    let stride_units = page / gcd_usize(unit_bytes, page);
    let align_bytes = stride_units.saturating_mul(unit_bytes).max(unit_bytes);
    if align_bytes >= max_chunk_bytes {
        align_bytes
    } else {
        (max_chunk_bytes / align_bytes) * align_bytes
    }
}

/// A shared mapping of a host memfd, registered incrementally in page-aligned contiguous prefix
/// slices with CUDA so device copies read and write it directly without pinning unused tail pages.
struct HostMapping {
    /// Registered contiguous slices covering `[0, registered_bytes)` of `memory`. Fields drop in
    /// declaration order, so every registration unregisters before `memory` unmaps the range.
    registrations: Mutex<HostRegistrations>,
    /// Serializes incremental registration growth in [`Self::register_through`] so `cuMemHostRegister`
    /// runs outside [`Self::registrations`] and never blocks concurrent [`Self::slice_range`]
    /// readers on live decode or offload paths.
    extend_lock: Mutex<()>,
    /// Base virtual address of `memory` (immutable for the lifetime of this mapping).
    address: u64,
    /// Total virtual length of `memory` in bytes.
    total_bytes: usize,
    /// Maximum bytes registered per `cuMemHostRegister` slice (`usize::MAX` for monolithic
    /// mappings; unit- and page-aligned <= 256 MiB for unit-indexed KV host parts).
    chunk_bytes: usize,
    _memory: SharedMap,
}

/// Incremental CUDA host-registration state for [`HostMapping`].
struct HostRegistrations {
    device: DeviceId,
    read_only: bool,
    /// Total bytes registered from byte 0 across `slices`.
    registered_bytes: usize,
    /// Contiguous non-overlapping registrations `(start_offset, registration)` sorted by
    /// `start_offset`.
    slices: Vec<(usize, HostRegistration)>,
}

/// A shared mapping of a memfd into this process, unmapped when dropped.
struct SharedMap {
    address: usize,
    bytes: usize,
}

impl Drop for HostMapping {
    fn drop(&mut self) {
        // Drain registered slices explicitly BEFORE `_memory` (`SharedMap`) drops and unmaps
        // the virtual address range. Multi-slice host KV mappings (up to 147 GiB across 4 ranks)
        // unregister each <= 64 MiB / 122.8 MiB slice through `HOST_REGISTER_GATE` with
        // closed-loop `4 * dt` pacing (<= 20% aggregate RM duty cycle) so switch teardown on a
        // retiring predecessor never locks out the newly promoted live engine's CUDA driver.
        let slices = {
            let mut state = lock(&self.registrations);
            state.registered_bytes = 0;
            std::mem::take(&mut state.slices)
        };
        let slice_count = slices.len();
        let multi_slice = slice_count > 1;
        for (idx, (_, registration)) in slices.into_iter().enumerate() {
            if multi_slice {
                run_paced_host_unregister(|| drop(registration));
                if idx + 1 < slice_count {
                    std::thread::yield_now();
                }
            } else {
                drop(registration);
            }
        }
    }
}

/// Runs one `cuMemHostUnregister` slice under `HOST_REGISTER_GATE` with closed-loop `4 * dt`
/// pacing (capped at 40 ms) unconditionally for multi-slice KV host regions, because a retiring
/// predecessor process tears down its temporary host regions right alongside the newly promoted
/// live engine sharing the same GPUs and kernel RM lock.
fn run_paced_host_unregister(op: impl FnOnce()) {
    let mut next_allowed = loop {
        let guard = lock(&HOST_REGISTER_GATE);
        if let Some(until) = *guard {
            let now = std::time::Instant::now();
            if until > now {
                let wait = until - now;
                drop(guard);
                std::thread::sleep(wait);
                continue;
            }
        }
        break guard;
    };
    let started = std::time::Instant::now();
    op();
    let delay = platform::live_release_pace_delay(started.elapsed());
    *next_allowed = (!delay.is_zero()).then(|| std::time::Instant::now() + delay);
}

impl Drop for SharedMap {
    fn drop(&mut self) {
        // SAFETY: the last owner of this live mapping; no registration of it outlives it.
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.bytes) };
    }
}

impl HostMapping {
    /// Maps `total_bytes` of `descriptor` from its start, writable or read-only, and pins only
    /// `[0, initial_register_bytes)` in `device`'s context (`cuMemHostRegister_v2`). Additional
    /// prefix bytes up to `total_bytes` can later be pinned on demand via
    /// [`HostMapping::register_through`]. When `unit_bytes > 0`, registration is split into
    /// unit- and OS-page-aligned slices of at most [`HOST_REGISTER_CHUNK_BYTES`].
    fn map_prefix(
        descriptor: &OwnedFd,
        total_bytes: usize,
        initial_register_bytes: usize,
        unit_bytes: usize,
        device: DeviceId,
        writable: bool,
    ) -> Result<Self> {
        use std::os::fd::AsRawFd;

        let register_len = initial_register_bytes.min(total_bytes);
        if register_len == 0 {
            return Err(Error::Invalid(
                "host mapping initial registration must cover at least one byte".into(),
            ));
        }
        let protection = if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };

        // SAFETY: a new shared mapping of a descriptor this call borrows; the mapping keeps the
        // storage alive after the descriptor closes.
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_bytes,
                protection,
                libc::MAP_SHARED,
                descriptor.as_raw_fd(),
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(Error::transport_source(
                "mapping host storage of the storage server",
                std::io::Error::last_os_error(),
            ));
        }

        // The mapping exists from here on, so a refused registration unmaps it on the way out.
        let memory = SharedMap {
            address: address as usize,
            bytes: total_bytes,
        };
        let pointer = address.cast::<u8>();

        // A read-only mapping registers for reads alone where the device supports it; elsewhere
        // (GB200 reports no support) a plain registration is the only one it takes, and the
        // engine's devices still only read it, since it maps no write access.
        let read_only = !writable && HostRegistration::read_only_supported(device)?;
        let chunk_bytes = host_register_chunk_bytes(
            unit_bytes,
            crate::storage::pool::host_pages::os_page_size() as usize,
            HOST_REGISTER_CHUNK_BYTES,
        );
        let mut slices = Vec::new();
        let mut cursor = 0usize;
        while cursor < register_len {
            let slice_len = (register_len - cursor).min(chunk_bytes);
            let slice_ptr = pointer.wrapping_add(cursor);
            // Pre-fault backing memfd pages outside `HOST_REGISTER_GATE` and `driver_gate` so
            // kernel page allocation and zero-fill never block live collective decode.
            prefault_host_slice(slice_ptr, slice_len, writable);
            let registration = run_paced_host_register(|| {
                // SAFETY: `[cursor, cursor + slice_len)` lies within `memory`, which outlives
                // every registration because `registrations` is declared before `_memory` and
                // drops first, and slices are strictly disjoint.
                unsafe {
                    if read_only {
                        HostRegistration::read_only(device, slice_ptr, slice_len)
                    } else {
                        HostRegistration::new(device, slice_ptr, slice_len)
                    }
                }
            })?;
            slices.push((cursor, registration));
            cursor += slice_len;
            if cursor < register_len {
                std::thread::yield_now();
            }
        }
        let base_address = slices
            .first()
            .map_or(address as u64, |(_, reg)| reg.address());

        Ok(Self {
            address: base_address,
            total_bytes,
            chunk_bytes,
            extend_lock: Mutex::new(()),
            registrations: Mutex::new(HostRegistrations {
                device,
                read_only,
                registered_bytes: register_len,
                slices,
            }),
            _memory: memory,
        })
    }

    /// Extends page-locked CUDA registration through `target_bytes` (`<= total_bytes`), pinning
    /// only the newly added suffix `[registered_bytes, target_bytes)` in unit- and page-aligned
    /// slices outside [`Self::registrations`] so concurrent [`Self::slice_range`] readers never
    /// stall on `cuMemHostRegister`.
    fn register_through(&self, target_bytes: usize) -> Result<()> {
        let clamped = target_bytes.min(self.total_bytes);
        let _extend = lock(&self.extend_lock);
        let (device, read_only, mut cursor) = {
            let state = lock(&self.registrations);
            if clamped <= state.registered_bytes {
                return Ok(());
            }
            (state.device, state.read_only, state.registered_bytes)
        };
        while cursor < clamped {
            let slice_len = (clamped - cursor).min(self.chunk_bytes);
            let pointer = (self.address as *mut u8).wrapping_add(cursor);
            // Pre-fault backing memfd pages outside `HOST_REGISTER_GATE` and `driver_gate` so
            // kernel page allocation and zero-fill never block live collective decode.
            prefault_host_slice(pointer, slice_len, !read_only);
            let registration = run_paced_host_register(|| {
                // SAFETY: `cursor + slice_len <= self.total_bytes`, so
                // `[base + cursor, base + cursor + slice_len)` lies strictly inside `_memory`,
                // outlives this registration (`registrations` drops before `_memory`), and does
                // not overlap any earlier slice in `state.slices` because `extend_lock` serializes
                // growth.
                unsafe {
                    if read_only {
                        HostRegistration::read_only(device, pointer, slice_len)
                    } else {
                        HostRegistration::new(device, pointer, slice_len)
                    }
                }
            })?;
            let next_cursor = cursor + slice_len;
            {
                let mut state = lock(&self.registrations);
                state.slices.push((cursor, registration));
                state.registered_bytes = next_cursor;
            }
            cursor = next_cursor;
            if cursor < clamped {
                std::thread::yield_now();
            }
        }
        Ok(())
    }

    /// Resolves `[offset, offset + bytes)` within a single registered slice, failing if the range
    /// reaches past the currently registered prefix or spans two separate registrations.
    fn slice_range(&self, offset: usize, bytes: usize) -> Result<DeviceRange> {
        let end = offset.checked_add(bytes).ok_or_else(|| {
            Error::Invalid("host range offset + bytes overflows address space".into())
        })?;
        let state = lock(&self.registrations);
        if end > state.registered_bytes {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} reach past the registered {} bytes of host \
                 mapping",
                state.registered_bytes
            )));
        }
        let idx = state
            .slices
            .partition_point(|(start, _)| *start <= offset)
            .checked_sub(1)
            .ok_or_else(|| Error::Invalid("host mapping holds no registered slice".into()))?;
        let (start, reg) = &state.slices[idx];
        let local_offset = offset - start;
        Ok(DeviceRange::from(reg).slice(local_offset, bytes)?)
    }

    /// Total bytes registered from byte 0 so far.
    fn registered_bytes(&self) -> usize {
        lock(&self.registrations).registered_bytes
    }

    /// Range of the first registered slice (equals the whole mapping for full-range mappings).
    fn primary_range(&self) -> DeviceRange {
        let state = lock(&self.registrations);
        state
            .slices
            .first()
            .map_or(DeviceRange::EMPTY, |(_, reg)| DeviceRange::from(reg))
    }
}

impl Storage {
    /// Ledger-backed process-private device storage on `device`, carved from `platform::private`
    /// (`Item::Private` for serving ranks, `Item::Shadow` for the shadow sandbox). Contents are
    /// uninitialized.
    pub(crate) fn linear(device: DeviceId, bytes: usize) -> Result<Arc<Self>> {
        let allocation = private::allocate(device, bytes)?;

        Ok(Arc::new(Self {
            kind: Kind::Private(allocation),
        }))
    }

    /// Device storage that other processes and devices can map in place, with read-write access
    /// for `device` and every device in `access`. The length is rounded up to the allocation
    /// granularity. Contents are uninitialized.
    pub(crate) fn exportable(
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Arc<Self>> {
        let allocation = DeviceAllocation::exportable(device, bytes, access)?;

        Ok(Arc::new(Self {
            kind: Kind::Device(allocation),
        }))
    }

    /// The devices of `served`, the CUDA devices this process serves (`EngineArgs::devices`),
    /// other than `device` that can address `device`'s storage: the devices a rank's storage
    /// grants access to, so readers on those devices in this process copy from it.
    ///
    /// A grant costs the driver state of every mapping on the device it is given to, which a
    /// mapping of a GPU's whole KV cache makes a share of that device's storage that no quota
    /// counts. A device the process does not serve reads nothing of its ranks, and may serve
    /// another deployment, so it is granted nothing whether the process can see it or not.
    pub(crate) fn peers(device: DeviceId, served: &[DeviceId]) -> Result<Vec<DeviceId>> {
        let mut peers = Vec::new();

        for &peer in served {
            if peer != device && !peers.contains(&peer) && peer.can_access_peer(device)? {
                peers.push(peer);
            }
        }
        Ok(peers)
    }

    /// Device storage of segments of `lengths` bytes back to back, each a multiple of the
    /// allocation granularity, none mapped yet ([`Storage::create_segment`],
    /// [`Storage::import_segments`]), addressed by `device` and every device in `access` once
    /// mapped. Another process maps each segment by its own descriptor, never the storage as one
    /// allocation.
    pub(crate) fn segmented(
        device: DeviceId,
        lengths: &[usize],
        access: &[DeviceId],
    ) -> Result<Arc<Self>> {
        let mapping = SegmentedMapping::reserve(device, lengths, access)?;
        let range = DeviceRange::from(&mapping);

        Ok(Arc::new(Self {
            kind: Kind::Segmented {
                device,
                range,
                mapping: Mutex::new(mapping),
            },
        }))
    }

    /// Device storage partitioned into a single contiguous VMM [`DualMapping`] according to
    /// `segments` (`DualReadOnly`, `Guard`, `ReadWrite`), none mapped yet.
    pub(crate) fn dual_segmented(
        device: DeviceId,
        segments: &[(usize, SegmentKind)],
        access: &[DeviceId],
    ) -> Result<Arc<Self>> {
        let mapping = DualMapping::reserve(device, segments, access)?;
        let range = DeviceRange::from(&mapping);

        Ok(Arc::new(Self {
            kind: Kind::DualSegmented {
                device,
                range,
                mapping: Mutex::new(mapping),
            },
        }))
    }

    /// Creates the storage of segment `index`, this process's own, and returns its descriptor.
    /// Contents are uninitialized. Retained segments are created by the Storage Server instead
    /// and mapped through [`Storage::import_segments`].
    pub(crate) fn create_segment(&self, index: usize) -> Result<OwnedFd> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).create(index)?),
            Kind::DualSegmented { mapping, .. } => Ok(lock(mapping).create_segment(index)?),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Creates process-local (non-exported) physical storage for segment `index` inside a dual
    /// mapping (e.g., ephemeral `MutableArena` segments that are never retained at StorageServer).
    pub(crate) fn create_segment_local(&self, index: usize) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => Ok(lock(mapping).create_segment_local(index)?),
            _ => Err(Error::Invariant(
                "local segment allocation requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Creates `bytes` of storage of this process alone at the start of segment `index`, whose
    /// reserved length holds them (`SegmentedMapping::create_within` /
    /// `DualMapping::create_segment_within`): addresses a segmented storage reserves past its
    /// retained parts, which its owner maps only while it needs them. Released by
    /// [`Storage::release_segments`], as a retained segment is.
    pub(crate) fn create_within(&self, index: usize, bytes: usize) -> Result<()> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).create_within(index, bytes)?),
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).create_segment_within(index, bytes)?)
            }
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Maps each segment of `imports`, an `(index, descriptor)` of storage another process created
    /// and the Storage Server retains, under one entry of the device's context and with one access
    /// grant per run of segments that lie back to back (`SegmentedMapping::import_many` /
    /// `DualMapping::import_segments`).
    pub(crate) fn import_segments(&self, imports: &[(usize, &OwnedFd)]) -> Result<()> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).import_many(imports)?),
            Kind::DualSegmented { mapping, .. } => Ok(lock(mapping).import_segments(imports)?),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Unmaps every segment in `indices` in one context entry using coalesced `cuMemUnmap` runs,
    /// then releases their physical handles outside the mapping mutex. The caller has retired
    /// every device access to them.
    pub(crate) fn release_segments(&self, indices: &[usize]) -> Result<()> {
        let released = match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping).take_release_many(indices)?,
            Kind::DualSegmented { mapping, .. } => lock(mapping).take_release_segments(indices)?,
            _ => return Err(Error::Invariant("the storage is not segmented".into())),
        };
        Ok(released.release()?)
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order in one batched VMM
    /// call (`DualMapping::move_segments_range`).
    pub(crate) fn move_segments_range(
        &self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).move_segments_range(src_start, dst_start, count)?)
            }
            _ => Err(Error::Invariant(
                "segment range migration requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one batched VMM call
    /// and parks their physical handles in the [`DualMapping`] shared free pool.
    pub(crate) fn park_range(
        &self,
        start: usize,
        count: usize,
        front: bool,
        reverse: bool,
    ) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).park_range(start, count, front, reverse)?)
            }
            _ => Err(Error::Invariant(
                "segment parking requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Maps parked physical handles at `parked_indices` (pre-operation indices into the
    /// [`DualMapping`] shared free pool, in exact mapping order) into unmapped contiguous segments
    /// `[start, start + parked_indices.len())` in one batched VMM call.
    pub(crate) fn map_parked_indices(&self, start: usize, parked_indices: &[usize]) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).map_parked_indices(start, parked_indices)?)
            }
            _ => Err(Error::Invariant(
                "free-pool mapping requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Releases up to `count` parked physical handles from the [`DualMapping`] shared free pool
    /// (`front = false` pops from the back first) outside the mapping mutex and returns how many
    /// handles were released.
    pub(crate) fn release_parked(&self, count: usize, front: bool) -> Result<usize> {
        let (released, batch) = match &self.kind {
            Kind::DualSegmented { mapping, .. } => lock(mapping).take_release_parked(count, front),
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        batch.release()?;
        Ok(released)
    }

    /// Releases parked physical handles at the given indices in the [`DualMapping`] shared free
    /// pool outside the mapping mutex and returns how many handles were released.
    pub(crate) fn release_parked_indices(&self, indices: &[usize]) -> Result<usize> {
        let (released, batch) = match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                lock(mapping).take_release_parked_indices(indices)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        batch.release()?;
        Ok(released)
    }

    /// Base-private `Lease<ReadWrite>` corresponding to kernel-range span
    /// `[kernel_offset, kernel_offset + bytes)` inside mapped contiguous `DualReadOnly` segments.
    pub(crate) fn write_lease_at(
        self: &Arc<Self>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                // SAFETY: `Arc<Self>` keeps `DualMapping` and both of its VA reservations alive
                // until every write lease drops.
                Ok(unsafe {
                    lock(mapping).write_lease_at_with(Arc::clone(self), kernel_offset, bytes)
                }?)
            }
            _ => Err(Error::State(
                "the storage has no base-private dual write alias",
            )),
        }
    }

    /// Whether segment `index` is mapped: one that is not was given back, or was never created.
    pub(crate) fn segment_mapped(&self, index: usize) -> Result<bool> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).is_mapped(index)),
            Kind::DualSegmented { mapping, .. } => Ok(lock(mapping).is_mapped(index)),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Maps a **device** allocation the Storage Server retains, `bytes` long, through its
    /// `descriptor`, with `protection` for `device` and every device in `access`.
    ///
    /// The descriptor is one `cuMemExportToShareableHandle` produced from a `cuMemCreate`
    /// allocation, which is what the record of a device location carries. The storage of a host
    /// location is a memfd, which [`Storage::map_host`] maps and registers; the record's
    /// location decides between the two.
    pub(crate) fn map_device(
        descriptor: &OwnedFd,
        bytes: usize,
        device: DeviceId,
        access: &[DeviceId],
        protection: Protection,
    ) -> Result<Arc<Self>> {
        let mapping = PeerMapping::import_retained(device, descriptor, bytes, access, protection)?;

        Ok(Arc::new(Self {
            kind: Kind::Mapped(Mutex::new(mapping)),
        }))
    }

    /// Unmaps a mapping of a retained device allocation ([`Storage::map_device`]) and releases
    /// this process's references to its physical storage on the calling thread, not through the
    /// reclaimer: once this returns, the allocation leaves its GPU as soon as the Storage Server
    /// frees it, which a load relies on before it ends its retention of a record it read once.
    /// The caller holds the storage's only handle and has observed the completion of every
    /// device access to it.
    ///
    /// # Errors
    ///
    /// [`Error::State`] when another handle or lease of the storage is held, or it is not a
    /// mapping of a retained device allocation; the driver's refusal.
    pub(crate) fn release_mapping(self: Arc<Self>) -> Result<()> {
        let storage = Arc::try_unwrap(self).map_err(|_| {
            Error::State("a mapping released at once is held by another handle or lease")
        })?;
        match storage.kind {
            Kind::Mapped(mapping) => Ok(mapping
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .release()?),
            _ => Err(Error::State(
                "only a mapping of a retained device allocation is released at once",
            )),
        }
    }

    /// Maps host storage the Storage Server keeps, `bytes` long, through its `descriptor`,
    /// writable or read-only, registered in `device`'s context: a rank's part of a host region,
    /// which the rank's copies write and read.
    pub(crate) fn map_host(
        descriptor: OwnedFd,
        bytes: usize,
        device: DeviceId,
        writable: bool,
    ) -> Result<Arc<Self>> {
        Self::map_host_prefix(&descriptor, bytes, bytes, 0, device, writable)
    }

    /// Maps `total_bytes` of host storage `descriptor` while pinning only the initial prefix
    /// `[0, initial_register_bytes)` with `cuMemHostRegister_v2`, allowing temporary switch host
    /// regions to grow registration incrementally via [`Storage::register_host_through`].
    /// When `unit_bytes > 0`, registration splits into unit- and OS-page-aligned slices of at most
    /// [`HOST_REGISTER_CHUNK_BYTES`].
    pub(crate) fn map_host_prefix(
        descriptor: &OwnedFd,
        total_bytes: usize,
        initial_register_bytes: usize,
        unit_bytes: usize,
        device: DeviceId,
        writable: bool,
    ) -> Result<Arc<Self>> {
        let mapping = HostMapping::map_prefix(
            descriptor,
            total_bytes,
            initial_register_bytes,
            unit_bytes,
            device,
            writable,
        )?;

        Ok(Arc::new(Self {
            kind: Kind::HostMapped(mapping),
        }))
    }

    /// Extends page-locked registration on a [`Storage::map_host_prefix`] mapping through
    /// `target_bytes`, pinning only the newly added suffix.
    pub(crate) fn register_host_through(&self, target_bytes: usize) -> Result<()> {
        match &self.kind {
            Kind::HostMapped(mapping) => mapping.register_through(target_bytes),
            _ => Err(Error::State(
                "only host-mapped storage supports incremental host registration",
            )),
        }
    }

    /// Returns a page-locked [`Lease`] over `[offset, offset + bytes)` of a host-mapped storage,
    /// verifying that the slice lies strictly within one live CUDA host registration.
    pub(crate) fn host_lease(self: &Arc<Self>, offset: u64, bytes: u64) -> Result<Lease> {
        let Kind::HostMapped(mapping) = &self.kind else {
            return Err(Error::State("host_lease requires host-mapped storage"));
        };
        let off = usize::try_from(offset)
            .map_err(|_| Error::Invalid("host lease offset exceeds usize".into()))?;
        let len = usize::try_from(bytes)
            .map_err(|_| Error::Invalid("host lease length exceeds usize".into()))?;
        let range = mapping.slice_range(off, len)?;
        // SAFETY: `range` lies inside a live `HostRegistration` owned by `self`, and `Lease` holds
        // an `Arc<Storage>` keeping both the registration and its underlying `SharedMap` alive.
        Ok(unsafe { Lease::page_locked(Arc::clone(self), range) })
    }

    /// Puts the physical allocation `source` maps at this storage's address, read-only: a
    /// retained weight takes another retained allocation's bytes while every pointer to it, a
    /// captured graph's and a weight tensor's among them, stays what it is. `source` keeps its
    /// own mapping until its owner drops it.
    ///
    /// `quiet` states that the device ran every use it was given, which the region permission
    /// map requires before it grants the replacement. A failure after the driver unmapped the
    /// allocation this storage held leaves the address unusable, and the caller retires the
    /// rank.
    ///
    /// # Errors
    ///
    /// [`Error::State`] unless both storages are mappings of retained device allocations, and
    /// two different ones; the permission map's refusal, before anything changed; the driver's
    /// refusal.
    pub(crate) fn rebind(&self, source: &Self, quiet: &Quiet) -> Result<()> {
        let (Kind::Mapped(target), Kind::Mapped(replacement)) = (&self.kind, &source.kind) else {
            return Err(Error::State(
                "only a retained device mapping takes another retained allocation",
            ));
        };
        if std::ptr::eq(self, source) {
            return Err(Error::State(
                "a retained mapping does not replace its own allocation",
            ));
        }

        lock(target).remap_from(&lock(replacement), Protection::ReadOnly, quiet)?;
        Ok(())
    }

    /// The device the allocation is on; `None` for host storage.
    pub(crate) fn device(&self) -> Option<DeviceId> {
        match &self.kind {
            Kind::Private(allocation) => Some(allocation.device()),
            Kind::Device(allocation) => Some(allocation.device()),
            Kind::Mapped(mapping) => Some(lock(mapping).device()),
            Kind::Segmented { device, .. } | Kind::DualSegmented { device, .. } => Some(*device),
            Kind::HostMapped(_) => None,
        }
    }

    /// The address of the first byte: a device pointer for device storage, a host pointer
    /// otherwise.
    pub(crate) fn address(&self) -> u64 {
        match &self.kind {
            Kind::Private(allocation) => allocation.address(),
            Kind::Device(allocation) => allocation.address(),
            Kind::Mapped(mapping) => lock(mapping).address(),
            Kind::Segmented { range, .. } | Kind::DualSegmented { range, .. } => {
                range.ptr().address()
            }
            Kind::HostMapped(mapping) => mapping.address,
        }
    }

    /// A lease of the whole allocation, which shares the storage: device memory, or page-locked
    /// host memory for host storage. Its memory is unmapped and
    /// freed only once the last handle and the last lease of it are gone, so a tensor over it, or
    /// a graph captured over such a tensor, keeps it (`platform::Lease`).
    ///
    /// For segmented storage the lease keeps the reservation and the storage's own segments
    /// mapped until the storage drops; a segment its owner gives back while the storage lives
    /// ([`Storage::release_segments`]) holds pages a kernel reaches through a device table's
    /// index, which the buffer pool's rules govern, not a lease.
    pub(crate) fn lease(self: &Arc<Self>) -> Lease {
        if let Kind::Private(allocation) = &self.kind {
            return allocation.lease();
        }
        let range = self.range();
        // SAFETY: a storage unmaps and frees its memory in its drop, which the shared handle
        // defers until the lease's last copy is gone; the segments released before are the
        // index-addressed pages the documentation above excepts. Host storage is registered
        // with the driver, page-locked, until the same drop.
        unsafe {
            match &self.kind {
                Kind::HostMapped(_) => Lease::page_locked(Arc::clone(self), range),
                _ => Lease::new(Arc::clone(self), range),
            }
        }
    }

    /// The range of the whole allocation, as its owner states it: the device allocation, the
    /// peer or segmented mapping, or the host registration.
    pub(crate) fn range(&self) -> DeviceRange {
        match &self.kind {
            Kind::Private(allocation) => allocation.range(),
            Kind::Device(allocation) => DeviceRange::from(allocation),
            Kind::Mapped(mapping) => DeviceRange::from(&*lock(mapping)),
            Kind::Segmented { range, .. } | Kind::DualSegmented { range, .. } => *range,
            Kind::HostMapped(mapping) => mapping.primary_range(),
        }
    }

    /// The length of the allocation in bytes.
    pub(crate) fn bytes(&self) -> usize {
        match &self.kind {
            Kind::Private(allocation) => allocation.bytes(),
            Kind::Device(allocation) => allocation.len(),
            Kind::Mapped(mapping) => lock(mapping).len(),
            Kind::Segmented { range, .. } | Kind::DualSegmented { range, .. } => range.bytes(),
            Kind::HostMapped(mapping) => mapping.registered_bytes(),
        }
    }

    /// The tensor of `shape` elements of `dtype` whose first element lies `offset` bytes into
    /// this allocation: memory execution owns and lends to a forward (`ops::external`). A
    /// strided window is a view of the tensor this returns.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] when the elements reach past the allocation; [`Error::Unsupported`]
    /// for host storage, which no kernel addresses, and for an element narrower than a byte,
    /// whose plane is stated as the bytes that hold it.
    ///
    /// The tensor holds the storage's lease ([`Storage::lease`]).
    ///
    /// # Safety
    ///
    /// The caller keeps the window's bytes unwritten by anything but the kernels launched on the
    /// tensor until the stream work issued on it, including the replays of a graph captured over
    /// it, has completed.
    pub(crate) unsafe fn external(
        self: &Arc<Self>,
        offset: usize,
        shape: impl Into<Shape>,
        dtype: DType,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let element = ops::abi::bytes(dtype).ok_or_else(|| {
            Error::Unsupported(format!(
                "{} has no whole-byte element: its plane is stated as the bytes that hold it",
                ops::abi::name(dtype)
            ))
        })?;

        let end = (shape.elem_count() as u64)
            .checked_mul(element)
            .and_then(|bytes| bytes.checked_add(offset as u64));
        if end.is_none_or(|end| end > self.bytes() as u64) {
            return Err(Error::Invariant(format!(
                "{:?} elements of {} at byte {offset} reach past an allocation of {} bytes",
                shape.dims(),
                ops::abi::name(dtype),
                self.bytes()
            )));
        }

        let Some(device) = self.device() else {
            return Err(Error::Unsupported(
                "host storage is no tensor of a device: a kernel addresses device storage".into(),
            ));
        };

        let bytes = shape.elem_count() as u64 * element;
        let window = self.lease().narrow(self.address() + offset as u64, bytes)?;
        // SAFETY: the window lies inside this allocation, as checked above, the tensor holds
        // its lease, and the caller keeps it unwritten for as long as the tensor's work may read
        // it.
        let tensor =
            unsafe { ops::external(&window, shape, dtype, &ops::cuda(device.0 as usize)) }?;
        Ok(tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::{HOST_REGISTER_CHUNK_BYTES, host_register_chunk_bytes};

    #[test]
    fn host_register_chunk_bytes_respects_unit_and_page_alignment() {
        // Monolithic mapping (unit_bytes == 0) keeps one single slice.
        assert_eq!(
            host_register_chunk_bytes(0, 65_536, HOST_REGISTER_CHUNK_BYTES),
            usize::MAX
        );

        // Non-power-of-two GDN unit bytes (16,097,280 B) on 64 KiB ARM64 pages:
        // gcd(16_097_280, 65_536) = 8_192 -> stride = 8 units (128,778,240 B).
        // One stride (122.8 MiB) exceeds the 64 MiB cap, so returns exactly one aligned stride.
        let gdn_unit = 16_097_280usize;
        let page = 65_536usize;
        let chunk = host_register_chunk_bytes(gdn_unit, page, HOST_REGISTER_CHUNK_BYTES);
        assert_eq!(chunk % gdn_unit, 0);
        assert_eq!(chunk % page, 0);
        assert_eq!(chunk, 8 * gdn_unit);

        // Standard 2 MiB attention unit bytes on 64 KiB pages -> exact 64 MiB chunk.
        let attn_unit = 2usize << 20;
        let attn_chunk = host_register_chunk_bytes(attn_unit, page, HOST_REGISTER_CHUNK_BYTES);
        assert_eq!(attn_chunk, HOST_REGISTER_CHUNK_BYTES);
        assert_eq!(attn_chunk % attn_unit, 0);
        assert_eq!(attn_chunk % page, 0);

        // When a single aligned quantum exceeds max_chunk_bytes, returns that aligned quantum.
        let huge_unit = 300usize << 20;
        let huge_chunk = host_register_chunk_bytes(huge_unit, page, HOST_REGISTER_CHUNK_BYTES);
        assert_eq!(huge_chunk, huge_unit);
        assert_eq!(huge_chunk % page, 0);
    }

    #[test]
    fn prefault_host_slice_is_non_destructive_on_mapped_memory() {
        let len = 131_072usize;
        // SAFETY: anonymous private mapping for unit test; unmapped before return.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        // Write sentinel bytes across two 64 KiB pages and verify prefaulting preserves them.
        // SAFETY: `ptr` points to `len` writable bytes.
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), len);
            slice[0] = 0x5A;
            slice[65_536] = 0xA5;
            super::prefault_host_slice(ptr.cast::<u8>(), len, true);
            assert_eq!(slice[0], 0x5A);
            assert_eq!(slice[65_536], 0xA5);
            super::prefault_host_slice(ptr.cast::<u8>(), len, false);
            assert_eq!(slice[0], 0x5A);
            assert_eq!(slice[65_536], 0xA5);
            libc::munmap(ptr, len);
        }
    }
}

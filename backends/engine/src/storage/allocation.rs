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

use std::collections::VecDeque;
use std::os::fd::OwnedFd;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use platform::private::{self, PrivateAllocation, PrivateReservation};
use platform::runtime::{EpochId, SlabLease};
use platform::{
    DeviceAllocation, DeviceId, DeviceRange, DualMapping, DualView, HostRegistration, Lease,
    PeerMapping, Protection, Quiet, ReadWrite, SegmentKind, SegmentedMapping,
};
use storage::Key;
use tensor::{DType, Shape, Tensor};

use crate::error::{Error, Result};
use crate::storage::pool::local_copy::{
    BufferRegistration, COPY_DRAIN_BOUND, DeviceBufferRegistry, LiveDeviceBuffer,
    PendingBufferDrain,
};

use service::lock;

/// Immutable per-slot virtual-address layout computed once when a segmented [`Storage`] reserves
/// its address space.
#[derive(Clone, Copy, Debug)]
struct SegmentLayout {
    offset: u64,
    length: u64,
    dual_ro: bool,
}

/// Identity and active [`BufferRegistration`] attached to one physical segment handle inside a
/// segmented [`Storage`].
///
/// Follows the physical handle across every VMM slot transition (`park_range`,
/// `move_segments_range`, `map_parked_indices`, `release_segments`, `release_parked*`) so
/// `DeviceBufferRegistry` never exposes an unmapped or relocated virtual address.
struct SegmentBufferBinding {
    registry: Arc<DeviceBufferRegistry>,
    key: Key,
    gpu: [u8; 16],
    bytes: u64,
    registration: Option<BufferRegistration>,
}

/// Metadata tuple returned after VMM slot relocation so the caller can re-register the handle at
/// its new slot's exact virtual address outside the mapping mutex.
type PendingReregister = (usize, Arc<DeviceBufferRegistry>, Key, [u8; 16], u64);

/// Per-segment and parked-pool [`SegmentBufferBinding`] table maintained in exact lockstep with
/// `SegmentedMapping` / `DualMapping` slot vectors.
struct SegmentBufferTable {
    segment_buffers: Vec<Option<SegmentBufferBinding>>,
    parked_buffers: VecDeque<Option<SegmentBufferBinding>>,
}

impl SegmentBufferTable {
    fn new(segment_count: usize) -> Self {
        let mut segment_buffers = Vec::with_capacity(segment_count);
        segment_buffers.resize_with(segment_count, || None);
        Self {
            segment_buffers,
            parked_buffers: VecDeque::new(),
        }
    }

    /// Replaces the binding at `index` and returns any prior binding for out-of-lock drop.
    fn replace(
        &mut self,
        index: usize,
        binding: SegmentBufferBinding,
    ) -> Option<SegmentBufferBinding> {
        self.segment_buffers
            .get_mut(index)
            .and_then(|slot| slot.replace(binding))
    }

    /// Extracts active [`BufferRegistration`] handles for `indices` so they can be detached and
    /// drained outside the mapping mutex BEFORE `cuMemUnmap`.
    ///
    /// When `remove_bindings` is true (`release_segments`), clears the slot's binding completely;
    /// when false (`park_range` / `move_segments_range`), leaves `(registry, key, gpu, bytes)`
    /// attached to the physical handle with `registration = None` so subsequent remapping can
    /// re-register it at its new virtual address.
    fn take_registrations(
        &mut self,
        indices: &[usize],
        remove_bindings: bool,
    ) -> Vec<BufferRegistration> {
        let mut regs = Vec::new();
        for &idx in indices {
            if let Some(slot) = self.segment_buffers.get_mut(idx) {
                let reg = if remove_bindings {
                    slot.take().and_then(|mut b| b.registration.take())
                } else {
                    slot.as_mut().and_then(|b| b.registration.take())
                };
                if let Some(reg) = reg {
                    regs.push(reg);
                }
            }
        }
        regs
    }

    /// Extracts every active [`BufferRegistration`] across all mapped slots for out-of-lock
    /// unregistration on client teardown.
    fn take_all_registrations(&mut self) -> Vec<BufferRegistration> {
        let mut regs = Vec::new();
        for slot in &mut self.segment_buffers {
            if let Some(binding) = slot.as_mut()
                && let Some(reg) = binding.registration.take()
            {
                regs.push(reg);
            }
        }
        regs
    }

    /// Mirrors `DualMapping::park_range(start, count, front, reverse)` on `segment_buffers` and
    /// `parked_buffers` (callers must have already drained `[start, start + count)`).
    fn park_range(&mut self, start: usize, count: usize, front: bool, reverse: bool) {
        let mut moved: Vec<Option<SegmentBufferBinding>> = (start..start + count)
            .map(|idx| self.segment_buffers[idx].take())
            .collect();
        if reverse {
            moved.reverse();
        }
        for item in moved {
            if front {
                self.parked_buffers.push_front(item);
            } else {
                self.parked_buffers.push_back(item);
            }
        }
    }

    /// Mirrors `DualMapping::move_segments_range(src_start, dst_start, count)` in LIFO tail order
    /// and returns every moved binding that should be re-registered at its new destination slot.
    fn move_range(
        &mut self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Vec<PendingReregister> {
        let mut reregister = Vec::new();
        for k in 0..count {
            let src_idx = src_start + count - 1 - k;
            let dst_idx = dst_start + k;
            self.segment_buffers[dst_idx] = self.segment_buffers[src_idx].take();
            if let Some(binding) = self.segment_buffers[dst_idx].as_ref() {
                reregister.push((
                    dst_idx,
                    Arc::clone(&binding.registry),
                    binding.key,
                    binding.gpu,
                    binding.bytes,
                ));
            }
        }
        reregister
    }

    /// Mirrors `DualMapping::map_parked_indices(start, parked_indices)` and returns every mapped
    /// binding that should be re-registered at its new destination slot.
    fn map_parked_indices(
        &mut self,
        start: usize,
        parked_indices: &[usize],
    ) -> Vec<PendingReregister> {
        let mut reregister = Vec::new();
        let mut slots: Vec<Option<Option<SegmentBufferBinding>>> =
            self.parked_buffers.drain(..).map(Some).collect();
        for (k, &parked_idx) in parked_indices.iter().enumerate() {
            let dst_idx = start + k;
            if let Some(entry) = slots.get_mut(parked_idx).and_then(Option::take) {
                if let Some(binding) = entry.as_ref() {
                    reregister.push((
                        dst_idx,
                        Arc::clone(&binding.registry),
                        binding.key,
                        binding.gpu,
                        binding.bytes,
                    ));
                }
                self.segment_buffers[dst_idx] = entry;
            }
        }
        for remaining in slots.into_iter().flatten() {
            self.parked_buffers.push_back(remaining);
        }
        reregister
    }

    /// Mirrors `DualMapping::take_release_parked(count, front)` and returns removed bindings for
    /// out-of-lock drop.
    fn release_parked(&mut self, count: usize, front: bool) -> Vec<SegmentBufferBinding> {
        let mut dropped = Vec::new();
        for _ in 0..count {
            let popped = if front {
                self.parked_buffers.pop_front()
            } else {
                self.parked_buffers.pop_back()
            };
            if let Some(Some(entry)) = popped {
                dropped.push(entry);
            }
        }
        dropped
    }

    /// Mirrors `DualMapping::take_release_parked_indices(sorted_desc)` and returns removed bindings
    /// for out-of-lock drop.
    fn release_parked_indices(&mut self, sorted_desc: &[usize]) -> Vec<SegmentBufferBinding> {
        let mut dropped = Vec::new();
        for &idx in sorted_desc {
            if idx < self.parked_buffers.len()
                && let Some(Some(entry)) = self.parked_buffers.remove(idx)
            {
                dropped.push(entry);
            }
        }
        dropped
    }

    /// Installs a freshly created [`BufferRegistration`] onto `index` if the slot still holds the
    /// matching unregistered `(key, gpu)` binding; otherwise returns the registration for
    /// out-of-lock drop.
    fn install_registration(
        &mut self,
        index: usize,
        key: Key,
        gpu: [u8; 16],
        reg: BufferRegistration,
    ) -> Option<BufferRegistration> {
        if let Some(Some(binding)) = self.segment_buffers.get_mut(index)
            && binding.key == key
            && binding.gpu == gpu
            && binding.registration.is_none()
        {
            binding.registration = Some(reg);
            None
        } else {
            Some(reg)
        }
    }
}

/// Detaches every registration in `regs` from `DeviceBufferRegistry` in one batch and blocks
/// OUTSIDE any storage or registry mutex until all active in-process copies referencing them have
/// completed, up to `bound`.
fn drain_registrations(regs: Vec<BufferRegistration>, bound: Duration) -> Result<Duration> {
    if regs.is_empty() {
        return Ok(Duration::ZERO);
    }
    let mut drain = PendingBufferDrain::empty();
    for reg in &regs {
        drain.extend(reg.detach());
    }
    drop(regs);
    let began = Instant::now();
    drain.wait(bound).map_err(|active| {
        Error::Invalid(format!(
            "{active} active in-process copies still lease segments being unmapped; refusing \
             cuMemUnmap"
        ))
    })?;
    Ok(began.elapsed())
}

/// Owns a [`SegmentedMapping`] alongside per-segment [`DeviceBufferRegistry`] registrations.
///
/// Field drop order is load-bearing: `buffers` drops FIRST (unregistering any surviving
/// `DeviceBufferRegistry` entries) before `mapping` unmaps the reservation.
struct SegmentedState {
    buffers: SegmentBufferTable,
    mapping: SegmentedMapping,
}

impl SegmentedState {
    fn new(mapping: SegmentedMapping, segment_count: usize) -> Self {
        Self {
            buffers: SegmentBufferTable::new(segment_count),
            mapping,
        }
    }
}

/// Owns a [`DualMapping`] alongside per-segment [`DeviceBufferRegistry`] registrations and
/// per-segment/parked [`SlabLease`] + [`PrivateReservation`] guards for process-local segments
/// backed by the resident host's [`platform::runtime::SlabPool`].
///
/// Field drop order is load-bearing: `buffers` drops FIRST (removing any surviving
/// `DeviceBufferRegistry` entries), then `mapping` drops (running `cuMemUnmap` and dropping its
/// `Arc<PhysicalAllocation>` clones while `SlabLease` keeps the pool's `Arc` refcount `>= 1`,
/// avoiding `cuMemRelease`), and finally `segment_slabs` / `parked_slabs` return every slab to
/// `SlabPool`'s free list and release exact `Item::Private` reservations.
struct DualMappingState {
    buffers: SegmentBufferTable,
    mapping: DualMapping,
    segment_slabs: Vec<Option<(SlabLease, PrivateReservation)>>,
    parked_slabs: VecDeque<Option<(SlabLease, PrivateReservation)>>,
}

impl DualMappingState {
    fn new(mapping: DualMapping, segment_count: usize) -> Self {
        let mut segment_slabs = Vec::with_capacity(segment_count);
        segment_slabs.resize_with(segment_count, || None);
        Self {
            buffers: SegmentBufferTable::new(segment_count),
            mapping,
            segment_slabs,
            parked_slabs: VecDeque::new(),
        }
    }
}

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
        /// Immutable per-slot offsets and lengths in reservation order.
        layout: Vec<SegmentLayout>,
        mapping: Mutex<SegmentedState>,
    },
    /// Same-process single-handle VMM dual mapping with inline `Guard` holes and base-private
    /// `Lease<ReadWrite>` alias for hardware read-only `ImmutableArena` segments (`"always"` mode)
    /// and in-place `ReadWrite` <-> `ReadOnly` segment protection (`"trial"` mode).
    DualSegmented {
        device: DeviceId,
        /// The reserved kernel-facing range (including guard holes), as the mapping stated it at
        /// its reservation; the reservation never moves, so it is read without the mapping's lock.
        range: DeviceRange,
        /// Immutable per-slot offsets, lengths, and `DualReadOnly` flags in reservation order.
        layout: Vec<SegmentLayout>,
        /// Lock-free read view of immutable VA layout and atomic per-segment residency so
        /// foreground `write_lease_at` and `segment_mapped` never block behind background VMM
        /// calls holding `mapping`.
        view: DualView,
        mapping: Mutex<DualMappingState>,
    },
}

/// Maximum bytes pinned in a single `cuMemHostRegister` call for unit-indexed host KV parts.
///
/// Bounding each registration slice to <= 64 MiB (or one exact LCM quantum of `unit_bytes` and
/// the OS page size when larger, e.g. 122.8 MiB for 16,097,280 B GDN units on 64 KiB pages)
/// keeps each `cuMemHostRegister` call brief under the in-process `driver_gate`.
const HOST_REGISTER_CHUNK_BYTES: usize = 64 << 20;

/// Non-destructively faults physical pages and installs page-table entries for
/// `[pointer, pointer + len)` on the calling thread's NUMA node BEFORE entering
/// `driver_gate` for `cuMemHostRegister_v2`.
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
        let advice = if writable {
            libc::MADV_POPULATE_WRITE
        } else {
            libc::MADV_POPULATE_READ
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

/// Pre-faults `[pointer, pointer + len)` outside `driver_gate` and registers it with CUDA.
///
/// # Safety
/// `[pointer, pointer + len)` must lie within a live mapping that outlives the returned
/// [`HostRegistration`] and must not overlap any active registration on `device`.
unsafe fn register_host_slice(
    device: DeviceId,
    read_only: bool,
    writable: bool,
    pointer: *mut u8,
    len: usize,
) -> Result<HostRegistration> {
    // Pre-fault backing memfd pages outside `driver_gate` so kernel page allocation and
    // zero-fill never block live collective decode.
    prefault_host_slice(pointer, len, writable);
    // SAFETY: caller guarantees `[pointer, pointer + len)` is live, disjoint, and outlives the
    // registration.
    let registration = unsafe {
        if read_only {
            HostRegistration::read_only(device, pointer, len)
        } else {
            HostRegistration::new(device, pointer, len)
        }
    }?;
    Ok(registration)
}

pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

fn gcd_usize(a: usize, b: usize) -> usize {
    gcd_u64(a as u64, b as u64) as usize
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
    writable: bool,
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
        // the virtual address range.
        let slices = {
            let mut state = lock(&self.registrations);
            state.registered_bytes = 0;
            std::mem::take(&mut state.slices)
        };
        for (_, registration) in slices {
            drop(registration);
        }
    }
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
            // SAFETY: `[cursor, cursor + slice_len)` lies within `memory`, which outlives
            // every registration because `registrations` is declared before `_memory` and
            // drops first, and slices are strictly disjoint.
            let registration =
                unsafe { register_host_slice(device, read_only, writable, slice_ptr, slice_len) }?;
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
                writable,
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
        let (device, read_only, writable, mut cursor) = {
            let state = lock(&self.registrations);
            if clamped <= state.registered_bytes {
                return Ok(());
            }
            (
                state.device,
                state.read_only,
                state.writable,
                state.registered_bytes,
            )
        };
        while cursor < clamped {
            let slice_len = (clamped - cursor).min(self.chunk_bytes);
            let pointer = (self.address as *mut u8).wrapping_add(cursor);
            // SAFETY: `cursor + slice_len <= self.total_bytes`, so
            // `[base + cursor, base + cursor + slice_len)` lies strictly inside `_memory`,
            // outlives this registration (`registrations` drops before `_memory`), and does
            // not overlap any earlier slice in `state.slices` because `extend_lock` serializes
            // growth.
            let registration =
                unsafe { register_host_slice(device, read_only, writable, pointer, slice_len) }?;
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
        let mut offset = 0u64;
        let layout = lengths
            .iter()
            .map(|&len| {
                let slot = SegmentLayout {
                    offset,
                    length: len as u64,
                    dual_ro: false,
                };
                offset = offset.saturating_add(len as u64);
                slot
            })
            .collect();

        Ok(Arc::new(Self {
            kind: Kind::Segmented {
                device,
                range,
                layout,
                mapping: Mutex::new(SegmentedState::new(mapping, lengths.len())),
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
        let view = mapping.view();
        let mut offset = 0u64;
        let layout = segments
            .iter()
            .map(|&(len, kind)| {
                let slot = SegmentLayout {
                    offset,
                    length: len as u64,
                    dual_ro: kind == SegmentKind::DualReadOnly,
                };
                offset = offset.saturating_add(len as u64);
                slot
            })
            .collect();

        Ok(Arc::new(Self {
            kind: Kind::DualSegmented {
                device,
                range,
                layout,
                view,
                mapping: Mutex::new(DualMappingState::new(mapping, segments.len())),
            },
        }))
    }

    fn segment_slot_layout(&self, index: usize) -> Option<(DeviceId, SegmentLayout)> {
        match &self.kind {
            Kind::Segmented { device, layout, .. } | Kind::DualSegmented { device, layout, .. } => {
                layout.get(index).copied().map(|slot| (*device, slot))
            }
            _ => None,
        }
    }

    fn write_alias_address(self: &Arc<Self>, offset: u64, bytes: u64) -> Option<u64> {
        self.write_lease_at(offset, bytes).ok().map(|lease| {
            #[expect(
                clippy::disallowed_methods,
                reason = "base-private CopyEngine destination for in-process LocalCopy; \
                          never exposed to ops tensors or package handles"
            )]
            // SAFETY: `LiveDeviceBuffer` upgrades `Weak<Storage>` into an `Arc<Storage>` keepalive
            // alongside an active `BufferLeaseGuard` before any copy submits, keeping both the VA
            // reservation and this segment's mapping alive until `CopyTicket::wait()` completes.
            unsafe {
                lease.launch_address()
            }
        })
    }

    fn register_slot_in(
        self: &Arc<Self>,
        registry: &Arc<DeviceBufferRegistry>,
        device: DeviceId,
        slot: SegmentLayout,
        key: Key,
        gpu: [u8; 16],
        bytes: u64,
    ) -> Option<BufferRegistration> {
        if bytes == 0 {
            return None;
        }
        let read_ptr = self.address().saturating_add(slot.offset);
        // Never expose a hardware read-only (`DualReadOnly`) segment without its writable alias;
        // if the alias cannot be resolved, omit the registration so `LocalCopy` falls back cleanly.
        let write_ptr = if slot.dual_ro {
            Some(self.write_alias_address(slot.offset, bytes)?)
        } else {
            None
        };
        let keepalive: Weak<dyn std::any::Any + Send + Sync> =
            Arc::downgrade(self) as Weak<dyn std::any::Any + Send + Sync>;
        Some(registry.register(
            key,
            LiveDeviceBuffer::new_weak(device, gpu, read_ptr, write_ptr, bytes, keepalive),
        ))
    }

    /// Registers mapped segment `index` in `registry` under `(key, gpu)` for same-PID zero-IPC
    /// `LocalCopy` transfers.
    ///
    /// The registration stays attached to segment `index`'s physical handle across `park_range`,
    /// `move_segments_range`, `map_parked_indices`, and `release_segments`, guaranteeing every
    /// VMM unmap detaches the registration and drains all in-flight copies BEFORE `cuMemUnmap`.
    pub(crate) fn register_segment_buffer(
        self: &Arc<Self>,
        registry: &Arc<DeviceBufferRegistry>,
        index: usize,
        key: Key,
        gpu: [u8; 16],
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let Some((device, slot)) = self.segment_slot_layout(index) else {
            return;
        };
        let effective_len = bytes.min(slot.length);
        let Some(reg) = self.register_slot_in(registry, device, slot, key, gpu, effective_len)
        else {
            return;
        };
        let binding = SegmentBufferBinding {
            registry: Arc::clone(registry),
            key,
            gpu,
            bytes: effective_len,
            registration: Some(reg),
        };
        let replaced = match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping).buffers.replace(index, binding),
            Kind::DualSegmented { mapping, .. } => lock(mapping).buffers.replace(index, binding),
            _ => None,
        };
        drop(replaced);
    }

    /// Unregisters every segment buffer from `DeviceBufferRegistry` without blocking (used on
    /// `StorageClient` teardown, where any active copy still pins `Arc<Storage>` until finished).
    pub(crate) fn unregister_all_buffers(&self) {
        let regs = match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping).buffers.take_all_registrations(),
            Kind::DualSegmented { mapping, .. } => lock(mapping).buffers.take_all_registrations(),
            _ => return,
        };
        drop(regs);
    }

    /// Detaches `DeviceBufferRegistry` registrations for `indices` and blocks OUTSIDE all storage
    /// and registry mutexes until every in-flight in-process copy referencing them has completed
    /// (`CopyTicket::wait()` + lease drop).
    ///
    /// Called unconditionally by [`Self::release_segments`], [`Self::park_range`], and
    /// [`Self::move_segments_range`] before `cuMemUnmap`, and may also be called ahead of a paced
    /// chunk gate so waiting on an active copy never holds that gate.
    pub(crate) fn prepare_unmap_segments(
        &self,
        indices: &[usize],
        remove_bindings: bool,
    ) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let regs = match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping)
                .buffers
                .take_registrations(indices, remove_bindings),
            Kind::DualSegmented { mapping, .. } => lock(mapping)
                .buffers
                .take_registrations(indices, remove_bindings),
            _ => return Ok(()),
        };
        let count = regs.len();
        let waited = drain_registrations(regs, COPY_DRAIN_BOUND)?;
        let drain_ms = waited.as_millis() as u64;
        if drain_ms > 0 {
            tracing::info!(
                segments = count,
                drain_ms,
                "drained active in-process LocalCopy leases before VMM unmap"
            );
        }
        Ok(())
    }

    fn reregister_moved_slots(self: &Arc<Self>, pending: Vec<PendingReregister>) {
        if pending.is_empty() {
            return;
        }
        let mut created = Vec::with_capacity(pending.len());
        for (dst_idx, registry, key, gpu, bytes) in pending {
            if let Some((device, slot)) = self.segment_slot_layout(dst_idx)
                && let Some(reg) = self.register_slot_in(&registry, device, slot, key, gpu, bytes)
            {
                created.push((dst_idx, key, gpu, reg));
            }
        }
        if created.is_empty() {
            return;
        }
        let rejected: Vec<BufferRegistration> = match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                created
                    .into_iter()
                    .filter_map(|(dst_idx, key, gpu, reg)| {
                        state.buffers.install_registration(dst_idx, key, gpu, reg)
                    })
                    .collect()
            }
            _ => created.into_iter().map(|(_, _, _, reg)| reg).collect(),
        };
        drop(rejected);
    }

    /// Creates the storage of segment `index`, this process's own, and returns its descriptor.
    /// Contents are uninitialized. Retained segments are created by the Storage Server instead
    /// and mapped through [`Storage::import_segments`].
    pub(crate) fn create_segment(&self, index: usize) -> Result<OwnedFd> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).mapping.create(index)?),
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).mapping.create_segment(index)?)
            }
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Creates process-local (non-exported) physical storage for segment `index` inside a dual
    /// mapping (e.g., ephemeral `MutableArena` segments that are never retained at StorageServer).
    pub(crate) fn create_segment_local(&self, index: usize) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).mapping.create_segment_local(index)?)
            }
            _ => Err(Error::Invariant(
                "local segment allocation requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Maps process-local physical slabs from the resident host's [`platform::runtime::SlabPool`]
    /// into segment `index` at `offset = 0` (`DualMapping::map_allocation_segments`) when a
    /// `DeviceRuntime` with physical VMM slabs is active, eliminating `cuMemCreate` /
    /// `cuMemRelease` churn across epoch handoffs; falls back to [`Self::create_segment_local`]
    /// otherwise.
    pub(crate) fn create_segment_local_pooled(
        &self,
        index: usize,
        epoch: u64,
        bytes: usize,
    ) -> Result<()> {
        let Kind::DualSegmented {
            device, mapping, ..
        } = &self.kind
        else {
            return Err(Error::Invariant(
                "local segment allocation requires a dual-segmented storage".into(),
            ));
        };
        if bytes > 0
            && let Some(runtime) = crate::process::control::host::current_runtime()
        {
            let pool = runtime.slab_pool();
            let lease = match pool.slab_bytes(*device) {
                Ok(slab_bytes) if slab_bytes > 0 && bytes.is_multiple_of(slab_bytes) => {
                    pool.acquire_slabs(EpochId(epoch), *device, bytes / slab_bytes)?
                }
                _ => pool.acquire_sized(EpochId(epoch), *device, bytes, 1)?,
            };
            let allocs: Option<Vec<Arc<platform::PhysicalAllocation>>> = lease
                .slabs()
                .iter()
                .map(|slab| slab.physical_allocation())
                .collect();
            if let Some(allocs) = allocs {
                // Pre-book exact `Item::Private` bytes OUTSIDE `mapping` mutex because accounting
                // re-enters `StorageClient`. `CudaSlabAllocator` uses `PhysicalAllocation::create`
                // (counted in `platform::created_bytes`), so `NvmlPresence::Excluded` prevents
                // double-counting against NVML diffs.
                let reservation =
                    private::reserve(*device, bytes as u64, private::NvmlPresence::Excluded)?;
                let mut state = lock(mapping);
                state.mapping.map_allocation_segments(&[(index, allocs)])?;
                if let Some(slot) = state.segment_slabs.get_mut(index) {
                    *slot = Some((lease, reservation));
                }
                return Ok(());
            }
        }
        self.create_segment_local(index)
    }

    /// Creates `bytes` of storage of this process alone at the start of segment `index`, whose
    /// reserved length holds them (`SegmentedMapping::create_within` /
    /// `DualMapping::create_segment_within`): addresses a segmented storage reserves past its
    /// retained parts, which its owner maps only while it needs them. Released by
    /// [`Storage::release_segments`], as a retained segment is.
    pub(crate) fn create_within(&self, index: usize, bytes: usize) -> Result<()> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => {
                Ok(lock(mapping).mapping.create_within(index, bytes)?)
            }
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).mapping.create_segment_within(index, bytes)?)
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
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).mapping.import_many(imports)?),
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).mapping.import_segments(imports)?)
            }
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Unmaps every segment in `indices` in one context entry using coalesced `cuMemUnmap` runs,
    /// then releases their physical handles outside the mapping mutex.
    ///
    /// First detaches every matching `DeviceBufferRegistry` registration and drains all in-flight
    /// in-process `LocalCopy` leases OUTSIDE all locks so no concurrent copy can access unmapping
    /// virtual addresses.
    pub(crate) fn release_segments(&self, indices: &[usize]) -> Result<()> {
        self.prepare_unmap_segments(indices, true)?;
        let (released, released_slabs) = match &self.kind {
            Kind::Segmented { mapping, .. } => (
                lock(mapping).mapping.take_release_many(indices)?,
                Vec::new(),
            ),
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                let batch = state.mapping.take_release_segments(indices)?;
                let mut slabs = Vec::new();
                for &idx in indices {
                    if let Some(entry) = state.segment_slabs.get_mut(idx).and_then(Option::take) {
                        slabs.push(entry);
                    }
                }
                (batch, slabs)
            }
            _ => return Err(Error::Invariant("the storage is not segmented".into())),
        };
        // Release `DualMapping`'s `Arc<PhysicalAllocation>` clones BEFORE dropping `released_slabs`
        // so slab-backed segments stay refcount >= 1 in `SlabPool` (0 `cuMemRelease`), then drop
        // `SlabLease` + `PrivateReservation` outside any mapping mutex.
        let result = released.release();
        drop(released_slabs);
        Ok(result?)
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order in one batched VMM
    /// call (`DualMapping::move_segments_range`).
    ///
    /// Detaches and drains all in-flight `LocalCopy` leases referencing `[src_start, src_start +
    /// count)` BEFORE `cuMemUnmap`, then re-registers moved handles at their exact destination
    /// slot virtual addresses.
    pub(crate) fn move_segments_range(
        self: &Arc<Self>,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let src_indices: Vec<usize> = (src_start..src_start.saturating_add(count)).collect();
        self.prepare_unmap_segments(&src_indices, false)?;
        let pending = match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                state
                    .mapping
                    .move_segments_range(src_start, dst_start, count)?;
                for k in 0..count {
                    let src_idx = src_start + count - 1 - k;
                    let dst_idx = dst_start + k;
                    state.segment_slabs[dst_idx] = state.segment_slabs[src_idx].take();
                }
                state.buffers.move_range(src_start, dst_start, count)
            }
            _ => {
                return Err(Error::Invariant(
                    "segment range migration requires a dual-segmented storage".into(),
                ));
            }
        };
        self.reregister_moved_slots(pending);
        Ok(())
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one batched VMM call
    /// and parks their physical handles in the [`DualMapping`] shared free pool.
    ///
    /// Detaches and drains all in-flight `LocalCopy` leases referencing `[start, start + count)`
    /// BEFORE `cuMemUnmap`, preserving each handle's `(key, gpu)` metadata on the parked entry so
    /// [`Self::map_parked_indices`] can re-register it at its next mapped VA slot.
    pub(crate) fn park_range(
        &self,
        start: usize,
        count: usize,
        front: bool,
        reverse: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let indices: Vec<usize> = (start..start.saturating_add(count)).collect();
        self.prepare_unmap_segments(&indices, false)?;
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                state.mapping.park_range(start, count, front, reverse)?;
                let mut moved: Vec<Option<(SlabLease, PrivateReservation)>> = (start
                    ..start + count)
                    .map(|idx| state.segment_slabs[idx].take())
                    .collect();
                if reverse {
                    moved.reverse();
                }
                for item in moved {
                    if front {
                        state.parked_slabs.push_front(item);
                    } else {
                        state.parked_slabs.push_back(item);
                    }
                }
                state.buffers.park_range(start, count, front, reverse);
                Ok(())
            }
            _ => Err(Error::Invariant(
                "segment parking requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Maps parked physical handles at `parked_indices` (pre-operation indices into the
    /// [`DualMapping`] shared free pool, in exact mapping order) into unmapped contiguous segments
    /// `[start, start + parked_indices.len())` in one batched VMM call, and re-registers any
    /// retained handle in `DeviceBufferRegistry` at its new destination slot virtual address.
    pub(crate) fn map_parked_indices(
        self: &Arc<Self>,
        start: usize,
        parked_indices: &[usize],
    ) -> Result<()> {
        let pending = match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                state.mapping.map_parked_indices(start, parked_indices)?;
                let mut slots: Vec<Option<Option<(SlabLease, PrivateReservation)>>> =
                    state.parked_slabs.drain(..).map(Some).collect();
                for (k, &parked_idx) in parked_indices.iter().enumerate() {
                    if let Some(entry) = slots.get_mut(parked_idx).and_then(Option::take) {
                        state.segment_slabs[start + k] = entry;
                    }
                }
                for remaining in slots.into_iter().flatten() {
                    state.parked_slabs.push_back(remaining);
                }
                state.buffers.map_parked_indices(start, parked_indices)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool mapping requires a dual-segmented storage".into(),
                ));
            }
        };
        self.reregister_moved_slots(pending);
        Ok(())
    }

    /// Number of physical segments currently parked in `DualMapping::parked` (`0` outside
    /// `DualSegmented` storage).
    pub(crate) fn parked_count(&self) -> usize {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => lock(mapping).mapping.parked_count(),
            _ => 0,
        }
    }

    /// Releases up to `count` parked physical handles from the [`DualMapping`] shared free pool
    /// (`front = false` pops from the back first) outside the mapping mutex and returns how many
    /// handles were released.
    pub(crate) fn release_parked(&self, count: usize, front: bool) -> Result<usize> {
        let (released, batch, released_slabs, released_buffers) = match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                let (released, batch) = state.mapping.take_release_parked(count, front);
                let mut slabs = Vec::new();
                for _ in 0..released {
                    let popped = if front {
                        state.parked_slabs.pop_front()
                    } else {
                        state.parked_slabs.pop_back()
                    };
                    if let Some(Some(entry)) = popped {
                        slabs.push(entry);
                    }
                }
                let buffers = state.buffers.release_parked(released, front);
                (released, batch, slabs, buffers)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        let res = batch.release();
        drop(released_buffers);
        drop(released_slabs);
        res?;
        Ok(released)
    }

    /// Releases parked physical handles at the given indices in the [`DualMapping`] shared free
    /// pool outside the mapping mutex and returns how many handles were released.
    pub(crate) fn release_parked_indices(&self, indices: &[usize]) -> Result<usize> {
        let (released, batch, released_slabs, released_buffers) = match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                let mut state = lock(mapping);
                let mut sorted: Vec<usize> = indices
                    .iter()
                    .copied()
                    .filter(|&idx| idx < state.parked_slabs.len())
                    .collect();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                sorted.dedup();
                let (released, batch) = state.mapping.take_release_parked_indices(&sorted);
                let mut slabs = Vec::new();
                for &idx in &sorted {
                    if let Some(Some(entry)) = state.parked_slabs.remove(idx) {
                        slabs.push(entry);
                    }
                }
                let buffers = state.buffers.release_parked_indices(&sorted);
                (released, batch, slabs, buffers)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        let res = batch.release();
        drop(released_buffers);
        drop(released_slabs);
        res?;
        Ok(released)
    }

    /// Base-private `Lease<ReadWrite>` corresponding to kernel-range span
    /// `[kernel_offset, kernel_offset + bytes)` inside mapped contiguous `DualReadOnly` segments.
    ///
    /// Resolves lock-free through [`DualView`] so foreground `worker.execute` publish copies never
    /// contend with background VMM driver calls holding `mapping`.
    pub(crate) fn write_lease_at(
        self: &Arc<Self>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        match &self.kind {
            Kind::DualSegmented { view, .. } => {
                // SAFETY: `Arc<Self>` keeps `DualMapping` and both of its VA reservations alive
                // until every write lease drops.
                Ok(unsafe { view.write_lease_at_with(Arc::clone(self), kernel_offset, bytes) }?)
            }
            _ => Err(Error::State(
                "the storage has no base-private dual write alias",
            )),
        }
    }

    /// Whether segment `index` is mapped: one that is not was given back, or was never created.
    pub(crate) fn segment_mapped(&self, index: usize) -> Result<bool> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).mapping.is_mapped(index)),
            Kind::DualSegmented { view, .. } => Ok(view.is_mapped(index)),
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

        // Lock both peer mappings in canonical pointer-address order so concurrent `(A, B)` and
        // `(B, A)` rebinds cannot AB-BA deadlock.
        let target_addr = std::ptr::from_ref(target) as usize;
        let replacement_addr = std::ptr::from_ref(replacement) as usize;
        if target_addr < replacement_addr {
            let mut dst = lock(target);
            let src = lock(replacement);
            dst.remap_from(&src, Protection::ReadOnly, quiet)?;
        } else {
            let src = lock(replacement);
            let mut dst = lock(target);
            dst.remap_from(&src, Protection::ReadOnly, quiet)?;
        }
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
    use super::{
        HOST_REGISTER_CHUNK_BYTES, SegmentBufferBinding, SegmentBufferTable, drain_registrations,
        host_register_chunk_bytes,
    };

    #[test]
    fn segment_buffer_table_drains_before_park_move_and_release_and_tracks_relocations() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        use platform::DeviceId;
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        use crate::storage::pool::local_copy::{
            COPY_DRAIN_BOUND, DeviceBufferRegistry, LiveDeviceBuffer,
        };

        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0xA1; 16];
        let gpu1 = [0xA2; 16];
        let k0 = Key([0x01; 32]);
        let k1 = Key([0x02; 32]);
        let k2 = Key([0x03; 32]);
        let k_dst = Key([0xFF; 32]);

        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(42u64);
        let _r_dst = reg.register(
            k_dst,
            LiveDeviceBuffer::new_weak(
                DeviceId(1),
                gpu1,
                0x5000_0000,
                Some(0x6000_0000),
                4096,
                Arc::downgrade(&owner),
            ),
        );

        let make_span = |src_key: Key| Span {
            source: Region::Tensor {
                key: src_key,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 64,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };

        // Simulated 8-slot DualMapping: slots 0..3 = ImmutableArena, slot 3 = Guard, slots 4..7 = MutableArena.
        let slot_addr = |slot: usize| 0x1000_0000u64 + (slot as u64) * 0x1000;
        let mut table = SegmentBufferTable::new(8);
        for (slot, key) in [(0, k0), (1, k1), (2, k2)] {
            let registration = reg.register(
                key,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu0,
                    slot_addr(slot),
                    Some(slot_addr(slot) + 0x1000_0000),
                    4096,
                    Arc::downgrade(&owner),
                ),
            );
            table.replace(
                slot,
                SegmentBufferBinding {
                    registry: Arc::clone(&reg),
                    key,
                    gpu: gpu0,
                    bytes: 4096,
                    registration: Some(registration),
                },
            );
        }

        // Hold an active copy plan referencing slot 1 (`k1`), then prepare `park_range(1, 2, front=true, reverse=true)`.
        let active_plan = reg
            .resolve_spans(&[make_span(k1)])
            .expect("slot 1 resolves before park");
        assert_eq!(active_plan.ops[0].src_ptr, slot_addr(1));

        let park_regs = table.take_registrations(&[1, 2], false);
        assert_eq!(park_regs.len(), 2);

        let barrier = Arc::new(Barrier::new(2));
        let drained = Arc::new(AtomicBool::new(false));
        let barrier_bg = Arc::clone(&barrier);
        let drained_bg = Arc::clone(&drained);

        let drain_thread = std::thread::spawn(move || {
            let mut pending = crate::storage::pool::local_copy::PendingBufferDrain::empty();
            for r in &park_regs {
                pending.extend(r.detach());
            }
            drop(park_regs);
            barrier_bg.wait();
            pending.wait(COPY_DRAIN_BOUND).expect("park drain succeeds");
            drained_bg.store(true, Ordering::Release);
        });

        barrier.wait();
        // Both slots 1 and 2 are immediately unregistered (no dangling VA while draining/parked).
        assert!(reg.resolve_spans(&[make_span(k1)]).is_none());
        assert!(reg.resolve_spans(&[make_span(k2)]).is_none());
        assert!(!drained.load(Ordering::Acquire));

        drop(active_plan);
        drain_thread.join().expect("drain thread joins");
        assert!(drained.load(Ordering::Acquire));

        // Park slots [1, 2] to front (reversed -> deque order [k1, k2]).
        table.park_range(1, 2, true, true);
        assert_eq!(table.parked_buffers.len(), 2);

        // Map parked [0, 1] into MutableArena slots [4, 5]; both bindings relocate and re-register
        // at their exact new destination VAs (`slot_addr(4)`, `slot_addr(5)`).
        let pending_map = table.map_parked_indices(4, &[0, 1]);
        assert_eq!(pending_map.len(), 2);
        assert_eq!((pending_map[0].0, pending_map[0].2), (4, k1));
        assert_eq!((pending_map[1].0, pending_map[1].2), (5, k2));
        for (dst_idx, registry, key, gpu, bytes) in pending_map {
            let registration = registry.register(
                key,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu,
                    slot_addr(dst_idx),
                    None,
                    bytes,
                    Arc::downgrade(&owner),
                ),
            );
            assert!(
                table
                    .install_registration(dst_idx, key, gpu, registration)
                    .is_none()
            );
        }

        let plan_k1 = reg.resolve_spans(&[make_span(k1)]).expect("k1 at slot 4");
        assert_eq!(plan_k1.ops[0].src_ptr, slot_addr(4));
        drop(plan_k1);
        let plan_k2 = reg.resolve_spans(&[make_span(k2)]).expect("k2 at slot 5");
        assert_eq!(plan_k2.ops[0].src_ptr, slot_addr(5));
        drop(plan_k2);

        // Move [4, 5] back into ImmutableArena [1, 2] in LIFO order: 5 (`k2`) -> 1, 4 (`k1`) -> 2.
        let move_regs = table.take_registrations(&[4, 5], false);
        drain_registrations(move_regs, COPY_DRAIN_BOUND).expect("move drain succeeds");
        assert!(reg.resolve_spans(&[make_span(k1)]).is_none());
        assert!(reg.resolve_spans(&[make_span(k2)]).is_none());

        let pending_move = table.move_range(4, 1, 2);
        assert_eq!((pending_move[0].0, pending_move[0].2), (1, k2));
        assert_eq!((pending_move[1].0, pending_move[1].2), (2, k1));
        for (dst_idx, registry, key, gpu, bytes) in pending_move {
            let registration = registry.register(
                key,
                LiveDeviceBuffer::new_weak(
                    DeviceId(0),
                    gpu,
                    slot_addr(dst_idx),
                    Some(slot_addr(dst_idx) + 0x1000_0000),
                    bytes,
                    Arc::downgrade(&owner),
                ),
            );
            assert!(
                table
                    .install_registration(dst_idx, key, gpu, registration)
                    .is_none()
            );
        }

        let moved_k2 = reg.resolve_spans(&[make_span(k2)]).expect("k2 at slot 1");
        assert_eq!(moved_k2.ops[0].src_ptr, slot_addr(1));
        drop(moved_k2);
        let moved_k1 = reg.resolve_spans(&[make_span(k1)]).expect("k1 at slot 2");
        assert_eq!(moved_k1.ops[0].src_ptr, slot_addr(2));
        drop(moved_k1);

        // Final release clears all three slots and leaves only `k_dst` registered.
        let release_regs = table.take_registrations(&[0, 1, 2], true);
        assert_eq!(release_regs.len(), 3);
        drain_registrations(release_regs, COPY_DRAIN_BOUND).expect("release drain succeeds");
        assert_eq!(reg.len(), 1);
    }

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

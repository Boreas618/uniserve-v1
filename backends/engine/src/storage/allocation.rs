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
use std::time::{Duration, Instant};

use platform::private::{self, PrivateAllocation, PrivateReservation};
use platform::runtime::{EpochId, SlabLease};
use platform::{
    DeviceAllocation, DeviceId, DeviceRange, DualMapping, DualView, HostRegistration, Lease,
    PeerMapping, Protection, Quiet, ReadWrite, SegmentKind,
};
use storage::Key;
use tensor::{DType, Shape, Tensor};

use crate::error::{Error, Result};
use crate::storage::pool::local_copy::{
    BufferRegistration, DeviceBufferRegistry, LiveDeviceBuffer, PendingBufferDrain,
};

use service::lock;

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

/// Caller-owned resources coupled 1:1 with one physical segment handle inside a [`DualMapping`].
///
/// Carried directly by `DualMapping<SegmentPayload>` across map, park, move, remap, rollback,
/// release, and drop so slab leases, private reservations, and `DeviceBufferRegistry` bindings
/// can never drift out of sync with the VMM slot table.
#[derive(Default)]
struct SegmentPayload {
    _slab: Option<(SlabLease, PrivateReservation)>,
    buffer: Option<SegmentBufferBinding>,
}

/// Collects re-registration entries for every slot in `indices` that currently carries an
/// unregistered `(key, gpu)` binding on its physical segment payload.
fn pending_reregister_for(
    mapping: &DualMapping<SegmentPayload>,
    indices: &[usize],
) -> Vec<PendingReregister> {
    let mut reregister = Vec::new();
    for &idx in indices {
        if let Some(payload) = mapping.payload(idx)
            && let Some(binding) = payload.buffer.as_ref()
            && binding.registration.is_none()
        {
            reregister.push((
                idx,
                Arc::clone(&binding.registry),
                binding.key,
                binding.gpu,
                binding.bytes,
            ));
        }
    }
    reregister
}

/// Installs a freshly created [`BufferRegistration`] onto `index`'s segment payload when the slot
/// still carries the matching unregistered `(key, gpu)` binding; otherwise returns the
/// registration for out-of-lock drop.
fn install_registration(
    mapping: &mut DualMapping<SegmentPayload>,
    index: usize,
    key: Key,
    gpu: [u8; 16],
    reg: BufferRegistration,
) -> Option<BufferRegistration> {
    if let Some(payload) = mapping.payload_mut(index)
        && let Some(binding) = payload.buffer.as_mut()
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

/// Detaches every registration in `regs` from `DeviceBufferRegistry` in one batch and blocks
/// OUTSIDE any storage or registry mutex until all active in-process copies referencing them have
/// completed or the current epoch cancels.
fn drain_registrations(regs: Vec<BufferRegistration>) -> Result<Duration> {
    if regs.is_empty() {
        return Ok(Duration::ZERO);
    }
    let mut drain = PendingBufferDrain::empty();
    for reg in &regs {
        drain.extend(reg.detach());
    }
    drop(regs);
    let began = Instant::now();
    drain.wait().map_err(|active| {
        Error::Invalid(format!(
            "{active} active in-process copies still lease segments being unmapped; refusing \
             cuMemUnmap"
        ))
    })?;
    Ok(began.elapsed())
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
    /// Same-process single-handle VMM [`DualMapping`] partitioning one contiguous VA reservation
    /// into [`SegmentKind::DualReadOnly`] (with a base-private `Lease<ReadWrite>` alias),
    /// [`SegmentKind::Guard`], and [`SegmentKind::ReadWrite`] segments.
    Segmented {
        device: DeviceId,
        /// The reserved kernel-facing range (including any guard holes), as the mapping stated it
        /// at its reservation; the reservation never moves, so it is read without the mapping's
        /// lock.
        range: DeviceRange,
        /// Lock-free read view of immutable VA layout and atomic per-segment residency so
        /// foreground `write_lease_at`, `segment_mapped`, and buffer registration never block
        /// behind VMM transitions.
        view: DualView,
        /// VMM slot table carrying per-segment [`SegmentPayload`] (slab leases, private
        /// reservations, and `DeviceBufferRegistry` bindings) directly on each physical handle.
        mapping: Box<Mutex<DualMapping<SegmentPayload>>>,
    },
}

/// Non-destructively faults physical pages and installs page-table entries for
/// `[pointer, pointer + len)` on the calling thread's NUMA node BEFORE entering
/// `driver_gate` for `cuMemHostRegister_v2`.
///
/// On Linux `memfd`, newly extended tail pages are sparse holes until first fault; moving kernel
/// page allocation and zero-fill out of `cuMemHostRegister_v2` avoids holding `driver_gate`
/// (which blocks live collective decode launches) across page faults.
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

/// A shared mapping of a host memfd, registered once with CUDA so device copies read and write it
/// directly. Field drop order is load-bearing: `registration` unregisters before `_memory` unmaps.
struct HostMapping {
    registration: HostRegistration,
    address: u64,
    bytes: usize,
    _memory: SharedMap,
}

/// A shared mapping of a memfd into this process, unmapped when dropped.
struct SharedMap {
    address: usize,
    bytes: usize,
}

impl Drop for SharedMap {
    fn drop(&mut self) {
        // SAFETY: the last owner of this live mapping; no registration of it outlives it.
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.bytes) };
    }
}

impl HostMapping {
    /// Maps `total_bytes` of `descriptor` from its start, writable or read-only, and pins the full
    /// range in `device`'s context (`cuMemHostRegister_v2`).
    fn map(
        descriptor: &OwnedFd,
        total_bytes: usize,
        device: DeviceId,
        writable: bool,
    ) -> Result<Self> {
        use std::os::fd::AsRawFd;

        if total_bytes == 0 {
            return Err(Error::Invalid(
                "host mapping must cover at least one byte".into(),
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

        // A read-only mapping registers for reads alone where the device supports it; elsewhere a
        // plain registration is used while the mmap itself remains `PROT_READ`.
        let read_only = !writable && HostRegistration::read_only_supported(device)?;
        // SAFETY: `[pointer, pointer + total_bytes)` lies strictly inside `memory`, which outlives
        // `registration` by struct field drop order.
        let registration =
            unsafe { register_host_slice(device, read_only, writable, pointer, total_bytes) }?;
        let base_address = registration.address();

        Ok(Self {
            registration,
            address: base_address,
            bytes: total_bytes,
            _memory: memory,
        })
    }

    /// Resolves `[offset, offset + bytes)` within the host registration.
    fn slice_range(&self, offset: usize, bytes: usize) -> Result<DeviceRange> {
        Ok(DeviceRange::from(&self.registration).slice(offset, bytes)?)
    }

    fn registered_bytes(&self) -> usize {
        self.bytes
    }

    fn primary_range(&self) -> DeviceRange {
        DeviceRange::from(&self.registration)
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

    /// Device storage partitioned into a single contiguous VMM [`DualMapping`] according to
    /// `segments` (`DualReadOnly`, `Guard`, `ReadWrite`), none mapped yet, addressed by `device`
    /// and every device in `access` once mapped.
    pub(crate) fn segmented(
        device: DeviceId,
        segments: &[(usize, SegmentKind)],
        access: &[DeviceId],
    ) -> Result<Arc<Self>> {
        let mapping = DualMapping::<SegmentPayload>::reserve_carrying(device, segments, access)?;
        let range = DeviceRange::from(&mapping);
        let view = mapping.view();

        Ok(Arc::new(Self {
            kind: Kind::Segmented {
                device,
                range,
                view,
                mapping: Box::new(Mutex::new(mapping)),
            },
        }))
    }

    fn segment_slot_info(&self, index: usize) -> Option<(DeviceId, u64, u64, SegmentKind)> {
        match &self.kind {
            Kind::Segmented { device, view, .. } => Some((
                *device,
                view.segment_offset(index)? as u64,
                view.segment_reserved(index)? as u64,
                view.segment_kind(index)?,
            )),
            _ => None,
        }
    }

    fn register_slot_in(
        self: &Arc<Self>,
        registry: &Arc<DeviceBufferRegistry>,
        device: DeviceId,
        (offset, bytes): (u64, u64),
        kind: SegmentKind,
        key: Key,
        gpu: [u8; 16],
    ) -> Option<BufferRegistration> {
        if bytes == 0 || kind == SegmentKind::Guard {
            return None;
        }
        Some(registry.register(
            key,
            LiveDeviceBuffer::from_storage(
                device,
                gpu,
                Arc::downgrade(self),
                offset,
                bytes,
                kind == SegmentKind::DualReadOnly,
                true,
            ),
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
        let Some((device, offset, reserved, kind)) = self.segment_slot_info(index) else {
            return;
        };
        let effective_len = bytes.min(reserved);
        let Some(reg) =
            self.register_slot_in(registry, device, (offset, effective_len), kind, key, gpu)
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
        let dropped = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                if let Some(payload) = guard.payload_or_default_mut(index) {
                    payload.buffer.replace(binding)
                } else {
                    Some(binding)
                }
            }
            _ => Some(binding),
        };
        drop(dropped);
    }

    /// Unregisters every segment buffer from `DeviceBufferRegistry` without blocking (used on
    /// `StorageClient` teardown, where any active copy still pins `Arc<Storage>` until finished).
    pub(crate) fn unregister_all_buffers(&self) {
        let regs: Vec<BufferRegistration> = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                guard
                    .payloads_mut()
                    .filter_map(|(_, payload)| {
                        payload.buffer.as_mut().and_then(|b| b.registration.take())
                    })
                    .collect()
            }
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
        let (regs, dropped_bindings) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                let mut regs = Vec::new();
                let mut dropped = Vec::new();
                for &idx in indices {
                    if let Some(payload) = guard.payload_mut(idx) {
                        if remove_bindings {
                            if let Some(mut binding) = payload.buffer.take() {
                                if let Some(reg) = binding.registration.take() {
                                    regs.push(reg);
                                }
                                dropped.push(binding);
                            }
                        } else if let Some(reg) =
                            payload.buffer.as_mut().and_then(|b| b.registration.take())
                        {
                            regs.push(reg);
                        }
                    }
                }
                (regs, dropped)
            }
            _ => return Ok(()),
        };
        drop(dropped_bindings);
        let count = regs.len();
        let waited = drain_registrations(regs)?;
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
            if let Some((device, offset, _reserved, kind)) = self.segment_slot_info(dst_idx)
                && let Some(reg) =
                    self.register_slot_in(&registry, device, (offset, bytes), kind, key, gpu)
            {
                created.push((dst_idx, key, gpu, reg));
            }
        }
        if created.is_empty() {
            return;
        }
        let rejected: Vec<BufferRegistration> = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                created
                    .into_iter()
                    .filter_map(|(dst_idx, key, gpu, reg)| {
                        install_registration(&mut guard, dst_idx, key, gpu, reg)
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
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).create_segment(index)?),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Shared local-segment creation helper that books `Item::Private` bytes OUTSIDE `mapping`
    /// mutex (because quota accounting may re-enter `StorageClient`) and drops the reservation
    /// outside the mutex if mapping fails.
    fn create_segment_local_bytes(&self, index: usize, requested: Option<usize>) -> Result<()> {
        let Kind::Segmented {
            device,
            view,
            mapping,
            ..
        } = &self.kind
        else {
            return Err(Error::Invariant(
                "local segment allocation requires segmented storage".into(),
            ));
        };
        let Some(reserved) = view.segment_reserved(index) else {
            return Err(Error::Invalid(format!("segment {index} does not exist")));
        };
        if view.segment_kind(index) == Some(SegmentKind::Guard) {
            return Err(Error::Invalid(format!(
                "segment {index} is a Guard hole and cannot be mapped"
            )));
        }
        let bytes = requested.unwrap_or(reserved);
        if bytes == 0 || bytes > reserved {
            return Err(Error::Invalid(format!(
                "segment {index} cannot map {bytes} bytes within {reserved} reserved bytes"
            )));
        }
        let reservation = private::reserve(*device, bytes as u64, private::NvmlPresence::Counted)
            .map_err(map_private_reserve_error)?;
        match lock(mapping).create_segment_local_reserved(index, requested, reservation) {
            Ok(()) => Ok(()),
            Err((error, reservation)) => {
                drop(reservation);
                Err(map_private_reserve_error(error))
            }
        }
    }

    /// Creates process-local (non-exported) physical storage for segment `index` inside a
    /// segmented mapping (e.g., ephemeral `MutableArena` or step-page segments that are never
    /// retained at StorageServer).
    pub(crate) fn create_segment_local(&self, index: usize) -> Result<()> {
        self.create_segment_local_bytes(index, None)
    }

    /// Maps process-local physical slabs from the resident host's [`platform::runtime::SlabPool`]
    /// into segment `index` at `offset = 0` when a `DeviceRuntime` with physical VMM slabs is
    /// active, eliminating `cuMemCreate` / `cuMemRelease` churn across epoch handoffs; falls back
    /// to [`Self::create_segment_local`] otherwise.
    ///
    /// Executes slab acquisition and `private::reserve` outside `mapping` mutex and attaches the
    /// `(SlabLease, PrivateReservation)` directly to the physical segment's [`SegmentPayload`].
    pub(crate) fn create_segment_local_pooled(
        &self,
        index: usize,
        epoch: u64,
        bytes: usize,
    ) -> Result<()> {
        let Kind::Segmented {
            device, mapping, ..
        } = &self.kind
        else {
            return Err(Error::Invariant(
                "local segment allocation requires segmented storage".into(),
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
                    private::reserve(*device, bytes as u64, private::NvmlPresence::Excluded)
                        .map_err(map_private_reserve_error)?;
                let payload = SegmentPayload {
                    _slab: Some((lease, reservation)),
                    buffer: None,
                };
                return match lock(mapping).map_allocation_segments_with(vec![(
                    index,
                    allocs,
                    Some(payload),
                )]) {
                    Ok(()) => Ok(()),
                    Err((error, returned_payloads)) => {
                        drop(returned_payloads);
                        Err(error.into())
                    }
                };
            }
        }
        self.create_segment_local(index)
    }

    /// Creates `bytes` of storage of this process alone at the start of segment `index`, whose
    /// reserved length holds them (`DualMapping::create_segment_within`): addresses a segmented
    /// storage reserves past its retained parts, which its owner maps only while it needs them.
    /// Released by [`Storage::release_segments`], as a retained segment is.
    pub(crate) fn create_within(&self, index: usize, bytes: usize) -> Result<()> {
        self.create_segment_local_bytes(index, Some(bytes))
    }

    /// Maps each segment of `imports`, an `(index, descriptor)` of storage another process created
    /// and the Storage Server retains, under one entry of the device's context
    /// (`DualMapping::import_segments`).
    pub(crate) fn import_segments(&self, imports: &[(usize, &OwnedFd)]) -> Result<()> {
        if imports.is_empty() {
            return Ok(());
        }
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).import_segments(imports)?),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Unmaps every segment in `indices` in one context entry, then releases their physical
    /// handles and drops detached [`SegmentPayload`]s outside the mapping mutex.
    ///
    /// First detaches every matching `DeviceBufferRegistry` registration and drains all in-flight
    /// in-process `LocalCopy` leases OUTSIDE all locks so no concurrent copy can access unmapping
    /// virtual addresses.
    pub(crate) fn release_segments(&self, indices: &[usize]) -> Result<()> {
        self.prepare_unmap_segments(indices, true)?;
        let (released, payloads) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                lock(mapping).take_release_segments_with_payloads(indices)?
            }
            _ => return Err(Error::Invariant("the storage is not segmented".into())),
        };
        // Release `DualMapping`'s `Arc<PhysicalAllocation>` clones BEFORE dropping `payloads`
        // so slab-backed segments stay refcount >= 1 in `SlabPool` (0 `cuMemRelease`), then drop
        // `SlabLease`, `PrivateReservation`, and any `SegmentBufferBinding` outside `mapping`.
        let result = released.release();
        drop(payloads);
        Ok(result?)
    }

    /// Executes a verified [`hlse_core::dual_pool::DualPoolOutput`] VMM remap (`MapFree`,
    /// `MoveRange`, or `ParkRange`) directly outside `Mutex<KvStorage>`.
    pub(crate) fn apply_dual_pool_output(
        self: &Arc<Self>,
        output: &hlse_core::dual_pool::DualPoolOutput,
    ) -> Result<()> {
        use hlse_core::dual_pool::DualPoolOutput;
        match output {
            DualPoolOutput::MapFree {
                dst_start,
                parked_indices,
                ..
            } => self.map_parked_indices(*dst_start, parked_indices),
            DualPoolOutput::MoveRange {
                src_start,
                dst_start,
                count,
                ..
            } => self.move_segments_range(*src_start, *dst_start, *count),
            DualPoolOutput::ParkRange {
                src_start,
                count,
                push_front,
                ..
            } => self.park_range(*src_start, *count, *push_front, true),
            other => Err(Error::Invariant(format!(
                "DualPoolOutput {other:?} is not a VMM remap operation"
            ))),
        }
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order in one batched VMM
    /// call.
    ///
    /// Detaches and drains all in-flight `LocalCopy` leases referencing `[src_start, src_start +
    /// count)` BEFORE `cuMemUnmap`, then re-registers moved handles (or surviving intact handles
    /// on failure) at their exact slot virtual addresses outside the mapping mutex.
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
        let (commit, pending) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                let commit = guard.move_segments_range_commit(src_start, dst_start, count);
                let reregister_indices: Vec<usize> = if commit.result.is_ok() {
                    (dst_start..dst_start.saturating_add(count)).collect()
                } else {
                    commit.intact_indices.clone()
                };
                let pending = pending_reregister_for(&guard, &reregister_indices);
                (commit, pending)
            }
            _ => {
                return Err(Error::Invariant(
                    "segment range migration requires a dual-segmented storage".into(),
                ));
            }
        };
        // Release orphaned `DualMapping` handles FIRST so slab-backed segments stay refcount >= 1
        // in `SlabPool`, then drop detached caller payloads (`SlabLease`, `PrivateReservation`,
        // `SegmentBufferBinding`) outside the mapping mutex, and re-register moved or intact slots.
        let _ = commit.orphaned.release();
        drop(commit.detached_payloads);
        self.reregister_moved_slots(pending);
        Ok(commit.result?)
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one batched VMM call
    /// and parks their physical handles (with their [`SegmentPayload`]s) in the [`DualMapping`]
    /// shared free pool.
    ///
    /// Detaches and drains all in-flight `LocalCopy` leases referencing `[start, start + count)`
    /// BEFORE `cuMemUnmap`, preserving each handle's `(key, gpu)` metadata on the parked entry so
    /// [`Self::map_parked_indices`] can re-register it at its next mapped VA slot.
    pub(crate) fn park_range(
        self: &Arc<Self>,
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
        let (commit, pending) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                let commit = guard.park_range_commit(start, count, front, reverse);
                let pending = if commit.result.is_ok() {
                    Vec::new()
                } else {
                    pending_reregister_for(&guard, &commit.intact_indices)
                };
                (commit, pending)
            }
            _ => {
                return Err(Error::Invariant(
                    "segment parking requires a dual-segmented storage".into(),
                ));
            }
        };
        // Release orphaned `DualMapping` handles FIRST so slab-backed segments stay refcount >= 1
        // in `SlabPool`, then drop detached caller payloads outside the mapping mutex, and restore
        // `DeviceBufferRegistry` registrations on any slots that stayed fully mapped.
        let _ = commit.orphaned.release();
        drop(commit.detached_payloads);
        self.reregister_moved_slots(pending);
        Ok(commit.result?)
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
        if parked_indices.is_empty() {
            return Ok(());
        }
        let pending = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                let mut guard = lock(mapping);
                guard.map_parked_indices(start, parked_indices)?;
                let dst_indices: Vec<usize> =
                    (start..start.saturating_add(parked_indices.len())).collect();
                pending_reregister_for(&guard, &dst_indices)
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
    /// segmented storage).
    pub(crate) fn parked_count(&self) -> usize {
        match &self.kind {
            Kind::Segmented { mapping, .. } => lock(mapping).parked_count(),
            _ => 0,
        }
    }

    /// Releases up to `count` parked physical handles from the [`DualMapping`] shared free pool
    /// (`front = false` pops from the back first) outside the mapping mutex and returns how many
    /// handles were released.
    pub(crate) fn release_parked(&self, count: usize, front: bool) -> Result<usize> {
        let (released, batch, payloads) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                lock(mapping).take_release_parked_with_payloads(count, front)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        let res = batch.release();
        drop(payloads);
        res?;
        Ok(released)
    }

    /// Releases parked physical handles at the given indices in the [`DualMapping`] shared free
    /// pool outside the mapping mutex and returns how many handles were released.
    pub(crate) fn release_parked_indices(&self, indices: &[usize]) -> Result<usize> {
        let (released, batch, payloads) = match &self.kind {
            Kind::Segmented { mapping, .. } => {
                lock(mapping).take_release_parked_indices_with_payloads(indices)
            }
            _ => {
                return Err(Error::Invariant(
                    "free-pool release requires a dual-segmented storage".into(),
                ));
            }
        };
        let res = batch.release();
        drop(payloads);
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
            Kind::Segmented { view, .. } => {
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
            Kind::Segmented { view, .. } => Ok(view.is_mapped(index)),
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
        let mapping = HostMapping::map(&descriptor, bytes, device, writable)?;
        Ok(Arc::new(Self {
            kind: Kind::HostMapped(mapping),
        }))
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
            Kind::Segmented { device, .. } => Some(*device),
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
            Kind::Segmented { range, .. } => range.ptr().address(),
            Kind::HostMapped(mapping) => mapping.address,
        }
    }

    /// Whether this storage is backed by a segmented [`DualMapping`] whose individual segments
    /// are mapped, unmapped, parked, and moved independently inside one VA reservation.
    pub(crate) fn is_segmented(&self) -> bool {
        matches!(self.kind, Kind::Segmented { .. })
    }

    /// A lease of the whole allocation, which shares the storage: device memory, or page-locked
    /// host memory for host storage. Its memory is unmapped and
    /// freed only once the last handle and the last lease of it are gone, so a tensor over it, or
    /// a graph captured over such a tensor, keeps it (`platform::Lease`).
    ///
    /// For segmented storage, mints a reservation lease ([`Lease::reservation`]) so keeping the
    /// VA reservation alive never claims a direct-mapping `DeviceModel` lease on segment 0 (which
    /// may start unmapped when `ro_held == 0` or be unmapped, parked, and moved while captured
    /// graphs live). Narrowing via [`Lease::slice`] / [`Lease::narrow`] for direct copies or fills
    /// still mints a live `DeviceModel` trace lease at the narrowed mapped slice.
    pub(crate) fn lease(self: &Arc<Self>) -> Lease {
        if let Kind::Private(allocation) = &self.kind {
            return allocation.lease();
        }
        let range = self.range();
        // SAFETY: a storage unmaps and frees its memory or VA reservation in its drop, which the
        // shared handle defers until the lease's last copy is gone. For `Kind::Segmented`,
        // individual segments are mapped/unmapped under buffer-pool and extent rules while the
        // reservation stays valid, matching `Lease::reservation`. Host storage stays page-locked
        // until the same drop.
        unsafe {
            match &self.kind {
                Kind::HostMapped(_) => Lease::page_locked(Arc::clone(self), range),
                Kind::Segmented { .. } => Lease::reservation(Arc::clone(self), range),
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
            Kind::Segmented { range, .. } => *range,
            Kind::HostMapped(mapping) => mapping.primary_range(),
        }
    }

    /// The length of the allocation in bytes.
    pub(crate) fn bytes(&self) -> usize {
        match &self.kind {
            Kind::Private(allocation) => allocation.bytes(),
            Kind::Device(allocation) => allocation.len(),
            Kind::Mapped(mapping) => lock(mapping).len(),
            Kind::Segmented { range, .. } => range.bytes(),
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

fn map_private_reserve_error(error: platform::Error) -> Error {
    match error {
        platform::Error::Quota(message) => Error::transport_source(
            "quota refused local segment storage",
            storage::Error::Server {
                kind: storage::protocol::ErrorKind::Quota,
                message,
            },
        ),
        other => Error::from(other),
    }
}

#[cfg(test)]
mod tests {
    use super::drain_registrations;

    #[test]
    fn drain_registrations_detaches_immediately_and_blocks_until_active_copy_finishes() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        use platform::DeviceId;
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        use crate::process::control::host::{CancelSignal, EpochContext};
        use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};

        let reg = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0xA1; 16];
        let gpu1 = [0xA2; 16];
        let k0 = Key([0x01; 32]);
        let k1 = Key([0x02; 32]);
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
        let r0 = reg.register(
            k0,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                Some(0x2000_0000),
                4096,
                Arc::downgrade(&owner),
            ),
        );
        let r1 = reg.register(
            k1,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_1000,
                Some(0x2000_1000),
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

        // Hold an active in-process copy lease referencing `k0`, then drain `[r0, r1]`.
        let active_plan = reg
            .resolve_spans(&[make_span(k0)])
            .expect("k0 resolves before drain");
        assert_eq!(active_plan.ops[0].2.source.address(), 0x1000_0000);

        let barrier = Arc::new(Barrier::new(2));
        let drained = Arc::new(AtomicBool::new(false));
        let barrier_bg = Arc::clone(&barrier);
        let drained_bg = Arc::clone(&drained);

        let drain_thread = std::thread::spawn(move || {
            let mut pending = crate::storage::pool::local_copy::PendingBufferDrain::empty();
            for r in &[r0, r1] {
                pending.extend(r.detach());
            }
            barrier_bg.wait();
            pending.wait().expect("drain completes");
            drained_bg.store(true, Ordering::Release);
        });

        barrier.wait();
        // Both registrations are immediately detached before drain finishes.
        assert!(reg.resolve_spans(&[make_span(k0)]).is_none());
        assert!(reg.resolve_spans(&[make_span(k1)]).is_none());
        assert!(!drained.load(Ordering::Acquire));

        drop(active_plan);
        drain_thread.join().expect("drain thread joins");
        assert!(drained.load(Ordering::Acquire));

        // A lease that remains active when the epoch cancels causes `drain_registrations` to
        // refuse `cuMemUnmap`.
        let r_stuck = reg.register(
            k0,
            LiveDeviceBuffer::new_weak(
                DeviceId(0),
                gpu0,
                0x1000_0000,
                None,
                4096,
                Arc::downgrade(&owner),
            ),
        );
        let stuck_plan = reg
            .resolve_spans(&[make_span(k0)])
            .expect("k0 resolves before cancellation check");
        let cancel = Arc::new(CancelSignal::default());
        cancel.trigger();
        let mut ctx = EpochContext::current();
        ctx.cancel = Some(cancel);
        let err = {
            let _guard = ctx.enter();
            drain_registrations(vec![r_stuck])
                .expect_err("active copy on cancelled epoch must refuse cuMemUnmap")
        };
        assert!(err.to_string().contains("refusing cuMemUnmap"));
        drop(stuck_plan);
        assert_eq!(reg.len(), 1);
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

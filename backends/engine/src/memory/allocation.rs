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

use platform::{
    DeviceAllocation, DeviceId, DeviceRange, DualMapping, HostRegistration, Lease, PeerMapping,
    Protection, Quiet, SegmentKind, SegmentedMapping, WriteLease,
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
    /// Device storage this process created and holds.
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
    /// `WriteLease` alias for hardware read-only `ImmutableArena` segments (`"always"` mode) and
    /// in-place `ReadWrite` <-> `ReadOnly` segment protection (`"trial"` mode).
    DualSegmented {
        device: DeviceId,
        /// The reserved kernel-facing range (including guard holes), as the mapping stated it at
        /// its reservation; the reservation never moves, so it is read without the mapping's lock.
        range: DeviceRange,
        mapping: Mutex<DualMapping>,
    },
}

/// A shared mapping of a host memfd, registered with CUDA so device copies read and write it
/// directly. The registration states the mapped range.
struct HostMapping {
    /// The registration of the mapped range. Fields drop in declaration order, so the
    /// registration ends before `memory` unmaps the range.
    registration: HostRegistration,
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
    /// Maps `bytes` of `descriptor` from its start, writable or read-only, and registers the
    /// mapping in `device`'s context.
    fn map(descriptor: &OwnedFd, bytes: usize, device: DeviceId, writable: bool) -> Result<Self> {
        use std::os::fd::AsRawFd;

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
                bytes,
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
            bytes,
        };
        let pointer = address.cast::<u8>();

        // A read-only mapping registers for reads alone where the device supports it; elsewhere
        // (GB200 reports no support) a plain registration is the only one it takes, and the
        // engine's devices still only read it, since it maps no write access.
        let read_only = !writable && HostRegistration::read_only_supported(device)?;
        // SAFETY: the range is `memory`, which outlives the registration: the registration is
        // the mapping's first field and so ends before `memory` unmaps the range.
        let registration = unsafe {
            if read_only {
                HostRegistration::read_only(device, pointer, bytes)
            } else {
                HostRegistration::new(device, pointer, bytes)
            }
        }?;

        Ok(Self {
            registration,
            _memory: memory,
        })
    }
}

impl Storage {
    /// Linear device storage on `device`. Contents are uninitialized.
    pub(crate) fn linear(device: DeviceId, bytes: usize) -> Result<Arc<Self>> {
        let allocation = DeviceAllocation::linear(device, bytes)?;

        Ok(Arc::new(Self {
            kind: Kind::Device(allocation),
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

    /// Device storage this process creates and holds, of the kind a Storage Server can retain
    /// through a POSIX descriptor: a table a model writes after its load, which lives as long as
    /// this process. The length is rounded up to the allocation granularity. Contents are
    /// uninitialized.
    pub(crate) fn retainable(device: DeviceId, bytes: usize) -> Result<Arc<Self>> {
        let allocation = DeviceAllocation::retainable(device, bytes, &[])?;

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

    /// Unmaps every segment in `indices` in one context entry, as their storage is given back.
    /// The caller has retired every device access to them.
    pub(crate) fn release_segments(&self, indices: &[usize]) -> Result<()> {
        match &self.kind {
            Kind::Segmented { mapping, .. } => Ok(lock(mapping).release_many(indices)?),
            Kind::DualSegmented { mapping, .. } => Ok(lock(mapping).release_segments(indices)?),
            _ => Err(Error::Invariant("the storage is not segmented".into())),
        }
    }

    /// Migrates the physical handle of mapped segment `from` directly into unmapped segment `to`
    /// of identical byte length inside a [`DualMapping`] without freeing or reallocating HBM.
    pub(crate) fn move_segment(&self, from: usize, to: usize) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => Ok(lock(mapping).move_segment(from, to)?),
            _ => Err(Error::Invariant(
                "segment migration requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Changes the kernel-facing access protection of mapped `ReadWrite` segments `indices` in
    /// place (`cuMemSetAccess`), coalesced across contiguous runs for `"trial"` mode freeze/thaw.
    /// `quiet` states that the device ran every use it was given (`platform::quiesce`), which the
    /// region permission map checks before changing segment access in place.
    pub(crate) fn protect_segments(
        &self,
        indices: &[usize],
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        match &self.kind {
            Kind::DualSegmented { mapping, .. } => {
                Ok(lock(mapping).protect_segments(indices, protection, quiet)?)
            }
            _ => Err(Error::Invariant(
                "in-place segment protection requires a dual-segmented storage".into(),
            )),
        }
    }

    /// Base-private [`WriteLease`] corresponding to kernel-range span
    /// `[kernel_offset, kernel_offset + bytes)` inside mapped contiguous `DualReadOnly` segments.
    pub(crate) fn write_lease_at(
        self: &Arc<Self>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<WriteLease> {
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
        let mapping = HostMapping::map(&descriptor, bytes, device, writable)?;

        Ok(Arc::new(Self {
            kind: Kind::HostMapped(mapping),
        }))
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
            Kind::Device(allocation) => allocation.address(),
            Kind::Mapped(mapping) => lock(mapping).address(),
            Kind::Segmented { range, .. } | Kind::DualSegmented { range, .. } => {
                range.ptr().address()
            }
            Kind::HostMapped(mapping) => mapping.registration.address(),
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
            Kind::Device(allocation) => DeviceRange::from(allocation),
            Kind::Mapped(mapping) => DeviceRange::from(&*lock(mapping)),
            Kind::Segmented { range, .. } | Kind::DualSegmented { range, .. } => *range,
            Kind::HostMapped(mapping) => DeviceRange::from(&mapping.registration),
        }
    }

    /// The length of the allocation in bytes.
    pub(crate) fn bytes(&self) -> usize {
        match &self.kind {
            Kind::Device(allocation) => allocation.len(),
            Kind::Mapped(mapping) => lock(mapping).len(),
            Kind::Segmented { range, .. } | Kind::DualSegmented { range, .. } => range.bytes(),
            Kind::HostMapped(mapping) => mapping.registration.len(),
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

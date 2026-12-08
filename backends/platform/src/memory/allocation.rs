//! Device allocations, pinned host buffers and host registrations.

use std::ffi::c_void;
use std::os::fd::{AsFd as _, OwnedFd};
use std::ptr::NonNull;

use super::vmm::{Protection, VirtualRange, import_descriptor};
use crate::driver::{driver, in_context};
use crate::regions::Region;
use crate::sys::cuda as sys;
use crate::{
    DeviceId, DevicePtr, DeviceRange, Error, HandleType, PrimaryContext, Quiet, Result,
    ShareableHandle, reclaim,
};

/// Device storage owned by the worker.
///
/// Two kinds exist:
///
/// - **linear** (`cuMemAlloc`): cheapest, not exportable;
/// - **exportable** (`cuMemCreate` + reserve + map): a physical allocation
///   created with the device's [`HandleType`], so it can be shared in place
///   with [`DeviceAllocation::export`] and aliased with
///   [`crate::PeerMapping::alias`]. Its length is rounded up to the
///   allocation granularity.
///
/// Dropping never calls CUDA on the dropping thread: the release is queued to
/// the [`crate::reclaim`]er once the region permission map granted the unmap.
/// Every lease of the storage shares its owner, so no use leased from it is
/// held when the last reference drops.
///
/// `Send + Sync` follow from the fields: the type holds only addresses,
/// driver handles behind thread-safe owners, and no host-side views.
pub struct DeviceAllocation {
    device: DeviceId,
    address: u64,
    bytes: usize,
    kind: Kind,
}

enum Kind {
    Linear {
        _storage: LinearMemory,
    },
    Exportable {
        handle: u64,
        handle_type: HandleType,
        /// Whether the allocation also exports a POSIX descriptor, which a
        /// Storage Server retains.
        retainable: bool,
        /// The devices granted access, which a change of protection names
        /// again.
        access: Vec<DeviceId>,
        range: VirtualRange,
    },
}

/// A `cuMemAlloc` allocation; freed by the reclaimer on drop, once the region permission map
/// granted it.
struct LinearMemory {
    context: PrimaryContext,
    address: u64,
    /// The allocation's region in the permission map; `None` only while the allocation is made.
    region: Option<Region>,
}

impl Drop for LinearMemory {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        // Every lease of the allocation shares its owner, so none is held once it drops. A
        // refused unmap leaks the allocation rather than free memory a use may still address.
        if let Some(region) = self.region.take()
            && let Err((region, _)) = region.release_owned()
        {
            region.leak();
            return;
        }
        let (context, address) = (self.context.clone(), self.address);
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let _gate = crate::driver_gate::enter_driver_op("cuMemFree_v2");
            in_context(context.raw(), |driver| {
                // SAFETY: the allocation is owned and freed once.
                driver.check(unsafe { driver.mem_free(address) }, "cuMemFree_v2")
            })
        });
    }
}

fn require_bytes(bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Err(Error::invalid("an allocation needs a positive length"));
    }
    Ok(())
}

impl DeviceAllocation {
    /// Allocates `bytes` of linear device storage (`cuMemAlloc`, 256-byte aligned).
    pub fn linear(device: DeviceId, bytes: usize) -> Result<Self> {
        require_bytes(bytes)?;
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut address = 0;
        {
            let _gate = crate::driver_gate::enter_driver_op("cuMemAlloc_v2");
            driver.check(
                // SAFETY: the driver writes the base of a new allocation to the local
                // `address`, in the context the guard made current.
                unsafe { driver.mem_alloc(&mut address, bytes) },
                "cuMemAlloc_v2",
            )?;
        }
        // The allocation is freed by its drop from here on, the region granted or not.
        let mut storage = LinearMemory {
            context,
            address,
            region: None,
        };
        storage.region = Some(Region::map(device, address, bytes)?);

        Ok(Self {
            device,
            address,
            bytes,
            kind: Kind::Linear { _storage: storage },
        })
    }

    /// Allocates exportable device storage of at least `bytes`, rounded up to
    /// [`DeviceAllocation::granularity`], with read-write access for `device`
    /// and every device in `access` (other local GPUs that address it).
    pub fn exportable(device: DeviceId, bytes: usize, access: &[DeviceId]) -> Result<Self> {
        Self::create_exportable(device, bytes, access, false)
    }

    /// Allocates exportable device storage, as [`DeviceAllocation::exportable`],
    /// that also exports a POSIX descriptor ([`Self::export_descriptor`]),
    /// which a Storage Server holds to retain the storage after this process
    /// releases it.
    pub fn retainable(device: DeviceId, bytes: usize, access: &[DeviceId]) -> Result<Self> {
        Self::create_exportable(device, bytes, access, true)
    }

    fn create_exportable(
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
        retainable: bool,
    ) -> Result<Self> {
        require_bytes(bytes)?;
        let handle_type = HandleType::probe(device)?;
        let granularity = handle_type.granularity(device)?;
        let rounded = bytes
            .checked_next_multiple_of(granularity)
            .ok_or_else(|| Error::invalid("the allocation size overflows"))?;

        let mut devices = vec![device];
        devices.extend(access.iter().filter(|peer| **peer != device));

        let mut private_reservation = if retainable {
            None
        } else {
            // Non-retained exportable VMM allocations (e.g. shadow sandbox local KV planes) are
            // not owned by the Storage Server, so pre-book them in the device's private/shadow
            // ledger before `cuMemCreate`.
            Some(crate::private::reserve(
                device,
                rounded as u64,
                crate::private::NvmlPresence::Counted,
            )?)
        };
        let _window = (!retainable).then(|| crate::private::lock_device_window(device));

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context.clone());
        let mut handle_types = handle_type.raw();
        if retainable {
            handle_types |= sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        }
        let properties = sys::CUmemAllocationProp::device(device.handle()?, handle_types);
        let handle = range.create(rounded, &properties)?;
        if let Some(reservation) = private_reservation.take() {
            reservation.mark_nvml_live();
            range.defer_private_reservation(reservation);
        }
        range.reserve(rounded, granularity)?;
        range.map(0, rounded, handle)?;
        range.grant(&devices, Protection::ReadWrite)?;

        if retainable {
            // Storage Server records account these physical pages. NVML also
            // attributes them to their creator until `cuMemRelease` runs in
            // `VirtualRange`'s teardown closure.
            range.track_created(rounded);
            crate::memory::vmm::count_created(device, rounded, true);
        }

        Ok(Self {
            device,
            address: range.address(),
            bytes: rounded,
            kind: Kind::Exportable {
                handle,
                handle_type,
                retainable,
                access: devices,
                range,
            },
        })
    }

    /// The size and alignment unit of exportable allocations on `device`.
    pub fn granularity(device: DeviceId) -> Result<usize> {
        HandleType::probe(device)?.granularity(device)
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// The device address of byte 0.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The usable length in bytes (rounded up for exportable allocations).
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the region holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The handle type of an exportable allocation; `None` for linear storage.
    pub fn handle_type(&self) -> Option<HandleType> {
        match &self.kind {
            Kind::Linear { .. } => None,
            Kind::Exportable { handle_type, .. } => Some(*handle_type),
        }
    }

    /// Exports the whole physical allocation for another process. `None` for
    /// linear storage, which cannot be shared in place.
    pub fn export(&self) -> Result<Option<ShareableHandle>> {
        match &self.kind {
            Kind::Linear { .. } => Ok(None),
            Kind::Exportable {
                handle,
                handle_type,
                ..
            } => ShareableHandle::export(*handle, *handle_type).map(Some),
        }
    }

    /// Exports the physical allocation as a POSIX descriptor for a Storage
    /// Server to retain. `None` for an allocation that is not retainable.
    pub fn export_descriptor(&self) -> Result<Option<std::os::fd::OwnedFd>> {
        match &self.kind {
            Kind::Exportable {
                handle,
                retainable: true,
                ..
            } => match ShareableHandle::export(*handle, HandleType::Descriptor)? {
                ShareableHandle::Descriptor(descriptor) => Ok(Some(descriptor)),
                ShareableHandle::Fabric(_) => Err(Error::invalid(
                    "a descriptor export returned a fabric handle",
                )),
            },
            _ => Ok(None),
        }
    }

    /// Change the allocation's access in place, at an unchanged address, once the
    /// permission map authorizes the rebind under `quiet`. Fails for linear storage,
    /// whose access is fixed.
    pub fn protect(&self, quiet: &Quiet, protection: Protection) -> Result<()> {
        match &self.kind {
            Kind::Linear { .. } => {
                Err(Error::invalid("the access of linear storage cannot change"))
            }
            Kind::Exportable { access, range, .. } => {
                let context = PrimaryContext::retain(self.device)?;
                let _guard = context.enter()?;
                range.rebind_access(quiet, access, protection)
            }
        }
    }
}

/// Page-locked host storage (`cuMemHostAlloc`, portable and device-mapped across contexts).
///
/// The buffer is addressable both by DMA copies and directly by device kernels via
/// [`Self::device_address`]. Its owner drains every copy or kernel that reads or writes it before
/// reading it on the host, resizing or dropping it. Dropping queues `cuMemFreeHost` to the
/// [`crate::reclaim`]er.
pub struct PinnedBuffer {
    context: PrimaryContext,
    pointer: NonNull<u8>,
    device_address: u64,
    bytes: usize,
}

// SAFETY: the buffer is plain host storage owned by this value. Shared access
// exposes only its address and unsafe views whose callers exclude DMA races.
unsafe impl Send for PinnedBuffer {}
// SAFETY: as for Send above; safe methods of a shared reference only read the
// address and length, and the host views are unsafe for the same reason.
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    /// Allocates `bytes` of device-mapped pinned host storage. `device`'s primary context
    /// performs the allocation and is retained until the buffer is freed.
    pub fn new(device: DeviceId, bytes: usize) -> Result<Self> {
        require_bytes(bytes)?;
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut pointer = std::ptr::null_mut();
        {
            let _gate = crate::driver_gate::enter_driver_op("cuMemHostAlloc");
            driver.check(
                // SAFETY: the driver writes the base of a new host allocation to the
                // local `pointer`.
                unsafe {
                    driver.mem_host_alloc(
                        &mut pointer,
                        bytes,
                        sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
                    )
                },
                "cuMemHostAlloc",
            )?;
        }
        let pointer = NonNull::new(pointer.cast::<u8>())
            .ok_or_else(|| Error::invalid("cuMemHostAlloc returned a null pointer"))?;

        let mut device_address = 0_u64;
        if let Err(error) = driver.check(
            // SAFETY: `pointer` is a valid `CU_MEMHOSTALLOC_DEVICEMAP` allocation in `context`.
            unsafe {
                (driver.mem_host_get_device_pointer)(
                    &mut device_address,
                    pointer.as_ptr().cast(),
                    0,
                )
            },
            "cuMemHostGetDevicePointer_v2",
        ) {
            let _gate = crate::driver_gate::enter_driver_op("cuMemFreeHost");
            // SAFETY: release the allocation we just created before propagating the error.
            let _ = unsafe { driver.mem_free_host(pointer.as_ptr().cast()) };
            return Err(error);
        }

        Ok(Self {
            context,
            pointer,
            device_address,
            bytes,
        })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }

    /// The host-side address as DMA copy operands take it.
    pub fn address(&self) -> u64 {
        self.pointer.as_ptr() as u64
    }

    /// The device-mapped address (`cuMemHostGetDevicePointer_v2`) directly readable by GPU
    /// kernels without an intermediate host-to-device copy.
    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the region holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Views the buffer on the host.
    ///
    /// # Safety
    /// No device copy that writes the buffer may be pending.
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: the allocation spans `bytes` bytes; the caller excludes DMA.
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.bytes) }
    }

    /// Views the buffer mutably on the host.
    ///
    /// # Safety
    /// No device copy that reads or writes the buffer may be pending.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation spans `bytes` bytes; the caller excludes DMA.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.bytes) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let context = self.context.clone();
        let address = self.pointer.as_ptr() as usize;
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let _gate = crate::driver_gate::enter_driver_op("cuMemFreeHost");
            in_context(context.raw(), |driver| {
                // SAFETY: the allocation is owned and freed once.
                driver.check(
                    unsafe { driver.mem_free_host(address as *mut _) },
                    "cuMemFreeHost",
                )
            })
        });
    }
}

/// Maximum bytes registered or unregistered per `cuMemHostRegister_v2` / `cuMemHostUnregister`
/// call (`64 MiB`), bounding each `driver_gate` + `background_lane` hold inside `platform` so no
/// caller can submit an unchunked multi-GiB host pin/unpin storm.
const HOST_REGISTER_CHUNK_BYTES: usize = 64 << 20;

fn os_page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no memory preconditions.
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if raw > 0 { raw as usize } else { 4096 }
    })
}

/// Splits `[ptr, ptr + bytes)` into contiguous chunks of at most `max_chunk_bytes` whose OS-page
/// intervals `[align_down(start, page), align_up(end, page))` are strictly disjoint (safe on both
/// 4 KiB x86_64 and 64 KiB aarch64 GB200 pages, including unaligned pointers).
fn host_register_chunks(
    ptr: usize,
    bytes: usize,
    page_size: usize,
    max_chunk_bytes: usize,
) -> Vec<(usize, usize)> {
    let page = page_size.max(1);
    let step = if max_chunk_bytes >= page {
        (max_chunk_bytes / page) * page
    } else {
        page
    };
    let end = ptr.saturating_add(bytes);
    let mut chunks = Vec::new();
    let mut cursor = ptr;
    while cursor < end {
        let remaining = end - cursor;
        let next = if remaining <= step {
            end
        } else {
            // Land strictly on an OS page boundary so consecutive chunks never share a host page
            // (which would fail with `CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED`).
            let raw_end = cursor.saturating_add(step);
            let aligned_end = (raw_end / page) * page;
            if aligned_end > cursor {
                aligned_end
            } else {
                // Unaligned start within one page of `raw_end`: advance to the next page boundary.
                ((cursor / page) + 1).saturating_mul(page).min(end)
            }
        };
        chunks.push((cursor, next - cursor));
        cursor = next;
    }
    chunks
}

/// A page-locked registration of existing host storage (`cuMemHostRegister_v2`,
/// portable), for example a POSIX shared-memory mapping used as a DMA source
/// or destination.
///
/// Internally chunks registration and unregistration at [`HOST_REGISTER_CHUNK_BYTES`] (`64 MiB`)
/// on disjoint OS page boundaries and yields through [`crate::driver_gate::enter_background`]
/// between chunks so live serving collectives retain strict priority.
///
/// Unregistration is synchronous, on the dropping thread, because the owner
/// unmaps the storage right after: a deferred unregister could run after the
/// mapping disappeared; a failed unregistration is not reported. The owner
/// drains all device copies that use the range first.
pub struct HostRegistration {
    context: PrimaryContext,
    pointer: NonNull<u8>,
    bytes: usize,
    /// Exact start pointer of every registered `<= 64 MiB` chunk (`cuMemHostUnregister` requires
    /// each base pointer originally passed to `cuMemHostRegister_v2`).
    chunks: Vec<NonNull<u8>>,
}

// SAFETY: the registration only stores the address to unregister; it grants
// no host access to the storage.
unsafe impl Send for HostRegistration {}
// SAFETY: as for Send above; shared references only read the address and
// length, and unregistering needs exclusive access.
unsafe impl Sync for HostRegistration {}

impl HostRegistration {
    /// Registers `[pointer, pointer + bytes)` in `device`'s primary context.
    ///
    /// # Safety
    /// The range must be mapped and stay mapped until the registration is
    /// dropped.
    pub unsafe fn new(device: DeviceId, pointer: *mut u8, bytes: usize) -> Result<Self> {
        // SAFETY: forwarded from the caller.
        unsafe { Self::register(device, pointer, bytes, sys::CU_MEMHOSTREGISTER_PORTABLE) }
    }

    /// Registers `[pointer, pointer + bytes)` in `device`'s primary context
    /// as storage devices only read (`CU_MEMHOSTREGISTER_READ_ONLY`), such as
    /// a read-only mapping of retained host storage.
    ///
    /// The flag is a device capability
    /// ([`HostRegistration::read_only_supported`]); a device without it
    /// refuses the registration with the driver's error. A caller that holds
    /// a read-only mapping decides what to do on such a device — a plain
    /// [`HostRegistration::new`] is the only registration a read-only
    /// mapping then takes — rather than this call deciding for it.
    ///
    /// # Safety
    /// As for [`HostRegistration::new`].
    pub unsafe fn read_only(device: DeviceId, pointer: *mut u8, bytes: usize) -> Result<Self> {
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_READ_ONLY;
        // SAFETY: forwarded from the caller.
        unsafe { Self::register(device, pointer, bytes, flags) }
    }

    /// Whether `device` registers host storage for reads alone
    /// ([`HostRegistration::read_only`]); GB200 reports that it does not.
    pub fn read_only_supported(device: DeviceId) -> Result<bool> {
        Ok(device.attribute(crate::DeviceAttribute::ReadOnlyHostRegisterSupported)? != 0)
    }

    /// # Safety
    /// As for [`HostRegistration::new`].
    unsafe fn register(
        device: DeviceId,
        pointer: *mut u8,
        bytes: usize,
        flags: u32,
    ) -> Result<Self> {
        require_bytes(bytes)?;
        let pointer = NonNull::new(pointer)
            .ok_or_else(|| Error::invalid("cannot register a null host range"))?;
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let planned = host_register_chunks(
            pointer.as_ptr() as usize,
            bytes,
            os_page_size(),
            HOST_REGISTER_CHUNK_BYTES,
        );
        let mut registered = Vec::with_capacity(planned.len());
        for (chunk_addr, chunk_len) in planned {
            let Some(chunk_ptr) = NonNull::new(chunk_addr as *mut u8) else {
                continue;
            };
            let result = {
                let _bg = crate::driver_gate::enter_background("cuMemHostRegister_v2");
                let _gate = crate::driver_gate::enter_driver_op("cuMemHostRegister_v2");
                driver.check(
                    // SAFETY: the caller guarantees `[pointer, pointer + bytes)` is mapped and
                    // stays mapped until unregistered, and chunks cover disjoint OS page ranges.
                    unsafe {
                        driver.mem_host_register(chunk_ptr.as_ptr().cast(), chunk_len, flags)
                    },
                    "cuMemHostRegister_v2",
                )
            };
            match result {
                Ok(()) => registered.push(chunk_ptr),
                Err(error) => {
                    // Roll back chunks already pinned before propagating the error.
                    for prev in registered.into_iter().rev() {
                        let _bg = crate::driver_gate::enter_background("cuMemHostUnregister");
                        let _gate = crate::driver_gate::enter_driver_op("cuMemHostUnregister");
                        // SAFETY: `prev` was registered in the loop above and is still mapped.
                        let _ = unsafe { driver.mem_host_unregister(prev.as_ptr().cast()) };
                    }
                    return Err(error);
                }
            }
        }

        Ok(Self {
            context,
            pointer,
            bytes,
            chunks: registered,
        })
    }

    pub fn address(&self) -> u64 {
        self.pointer.as_ptr() as u64
    }

    /// The registered length in bytes.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the registration holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl Drop for HostRegistration {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        for chunk in self.chunks.iter().rev() {
            let pointer = chunk.as_ptr();
            let _bg = crate::driver_gate::enter_background("cuMemHostUnregister");
            let _gate = crate::driver_gate::enter_driver_op("cuMemHostUnregister");
            let _ = in_context(self.context.raw(), |driver| {
                // SAFETY: each chunk was registered by this owner and is still mapped.
                driver.check(
                    unsafe { driver.mem_host_unregister(pointer.cast()) },
                    "cuMemHostUnregister",
                )
            });
        }
    }
}

/// Another allocation (or several) mapped into this process on one device.
///
/// The mapping holds its own references to the physical storage, so it stays
/// valid after the exporter or the aliased allocations release theirs.
/// Every lease of the mapping shares its owner, so it drops or releases only once no lease
/// is held: the region permission map then grants its unmap. Dropping queues unmap, address
/// free and release to the reclaimer; [`Self::release`] does them at once. Either way the
/// owner guarantees that no device work still reads or writes the mapping.
pub struct PeerMapping {
    device: DeviceId,
    address: u64,
    bytes: usize,
    /// The devices granted access, which a change of protection names
    /// again.
    access: Vec<DeviceId>,
    // Declared last so that the fields above stay valid until teardown.
    range: VirtualRange,
}

impl PeerMapping {
    /// Unmaps the mapping and releases this process's references to its physical storage on
    /// the calling thread, rather than through the reclaimer: once this returns, the storage
    /// leaves its GPU as soon as no other process maps it and its retainer released it. The
    /// owner guarantees, as for a drop, that no queued or replayable device work still reads
    /// or writes the mapping.
    ///
    /// # Errors
    ///
    /// The driver's first refusal; every step runs whatever an earlier one reported.
    pub fn release(self) -> Result<()> {
        self.range.release()
    }

    /// Maps one exported allocation of `bytes` (the exporter's allocation
    /// size, a multiple of the granularity) with read-write access for
    /// `device`.
    pub fn import(device: DeviceId, handle: &ShareableHandle, bytes: usize) -> Result<Self> {
        Self::peers(device, std::slice::from_ref(handle), bytes)
    }

    /// Maps each exported allocation, `bytes_each` long, back to back in
    /// `handles` order, so that segment `i` starts at `i * bytes_each`.
    ///
    /// The exporters keep their allocations importable until every peer has
    /// mapped them (a fabric export stays importable only while its source
    /// allocation exists).
    pub fn peers(device: DeviceId, handles: &[ShareableHandle], bytes_each: usize) -> Result<Self> {
        let Some(first) = handles.first() else {
            return Err(Error::invalid("a peer mapping needs at least one handle"));
        };
        let handle_type = first.handle_type();
        if handles
            .iter()
            .any(|handle| handle.handle_type() != handle_type)
        {
            return Err(Error::invalid("peer handles must share one handle type"));
        }
        let granularity = handle_type.granularity(device)?;
        if bytes_each == 0 || !bytes_each.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "a peer allocation of {bytes_each} bytes is not a positive multiple of \
                 the {granularity}-byte granularity"
            )));
        }
        let total = bytes_each
            .checked_mul(handles.len())
            .ok_or_else(|| Error::invalid("the peer mapping size overflows"))?;

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context.clone());
        let imported = handles
            .iter()
            .map(|handle| Ok(range.adopt_owned(handle.import()?)))
            .collect::<Result<Vec<_>>>()?;

        range.reserve(total, granularity)?;
        for (index, handle) in imported.into_iter().enumerate() {
            range.map(index * bytes_each, bytes_each, handle)?;
        }
        range.grant(&[device], Protection::ReadWrite)?;

        Ok(Self {
            device,
            address: range.address(),
            bytes: total,
            access: vec![device],
            range,
        })
    }

    /// Maps a physical allocation a Storage Server retains, through its
    /// POSIX descriptor, with `protection` for `device` and every device in
    /// `access`. `bytes` is the allocation's size, a multiple of the
    /// granularity.
    ///
    /// The mapping holds its own reference to the physical storage, which
    /// lives while any process maps it or the server holds its descriptor.
    /// An imported allocation exports no handle of its own: other processes
    /// on the host map the same descriptor, and a fabric handle of the
    /// allocation is its creator's, which imports only while the creator
    /// holds its creating handle ([`crate::PhysicalAllocation`]).
    pub fn import_retained(
        device: DeviceId,
        descriptor: &OwnedFd,
        bytes: usize,
        access: &[DeviceId],
        protection: Protection,
    ) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "a retained allocation of {bytes} bytes is not a positive multiple of \
                 the {granularity}-byte granularity"
            )));
        }
        let mut devices = vec![device];
        devices.extend(access.iter().filter(|peer| **peer != device));
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context.clone());
        let imported = range.adopt_owned(import_descriptor(descriptor.as_fd())?);
        range.reserve(bytes, granularity)?;
        range.map(0, bytes, imported)?;
        range.grant(&devices, protection)?;

        Ok(Self {
            device,
            address: range.address(),
            bytes,
            access: devices,
            range,
        })
    }

    /// Change the mapping's access in place, at an unchanged address, once the
    /// permission map authorizes the rebind under `quiet`, so that pointers into it
    /// (captured graphs among them) stay valid.
    pub fn protect(&self, quiet: &Quiet, protection: Protection) -> Result<()> {
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        self.range.rebind_access(quiet, &self.access, protection)
    }

    /// Replace this mapping's backing with another mapping's physical pages.
    ///
    /// Both ranges must have the same device and byte extent. The destination
    /// keeps its virtual address, including pointers captured by CUDA graphs.
    /// `quiet` states that the device ran every use it was given, which the
    /// region permission map requires before it grants the replacement; the
    /// caller issues no use of the mapping until this returns. Source mappings
    /// and their creating allocations remain owned independently.
    ///
    /// A driver failure after unmapping leaves the destination unusable; its
    /// execution owner must retire it rather than resume numerical work.
    ///
    /// `protection` is what the destination grants afterwards: a retained
    /// weight stays read-only through the replacement, so no kernel can write
    /// the storage the Storage Server shares.
    pub fn remap_from(
        &mut self,
        source: &Self,
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        if self.device != source.device || self.bytes != source.bytes {
            return Err(Error::invalid(
                "alias replacement requires one device and byte extent",
            ));
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        self.range.remap_from(
            &source.range,
            source.address,
            &self.access,
            protection,
            quiet,
        )
    }

    /// Maps whole exportable allocations of one device contiguously, without
    /// copying, so that `parts[i]` starts at the sum of the preceding lengths.
    pub fn alias(parts: &[&DeviceAllocation]) -> Result<Self> {
        let Some(first) = parts.first() else {
            return Err(Error::invalid("an alias needs at least one allocation"));
        };
        let device = first.device();
        let Some(handle_type) = first.handle_type() else {
            return Err(Error::invalid("only exportable allocations can be aliased"));
        };
        if parts
            .iter()
            .any(|part| part.device() != device || part.handle_type() != Some(handle_type))
        {
            return Err(Error::invalid(
                "aliased allocations must be exportable allocations of one device and handle type",
            ));
        }
        let total = parts
            .iter()
            .try_fold(0_usize, |total, part| total.checked_add(part.len()))
            .ok_or_else(|| Error::invalid("the alias size overflows"))?;
        let granularity = handle_type.granularity(device)?;

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let mut range = VirtualRange::new(context.clone());
        let mut handles = Vec::with_capacity(parts.len());
        for part in parts {
            let mut handle = 0;
            driver.check(
                // SAFETY: the part's base address is a live VMM mapping; the
                // driver writes one new reference to its physical allocation.
                unsafe {
                    (driver.mem_retain_allocation_handle)(
                        &mut handle,
                        part.address() as *mut c_void,
                    )
                },
                "cuMemRetainAllocationHandle",
            )?;
            range.adopt(handle);
            handles.push((handle, part.len()));
        }

        range.reserve(total, granularity)?;
        let mut offset = 0;
        for (handle, bytes) in handles {
            range.map(offset, bytes, handle)?;
            offset += bytes;
        }
        range.grant(&[device], Protection::ReadWrite)?;

        Ok(Self {
            device,
            address: range.address(),
            bytes: total,
            access: vec![device],
            range,
        })
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    pub fn address(&self) -> u64 {
        self.address
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the region holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// The range each owner states of its own memory: what it mints its leases over, and what an owner
// built on it (a storage of the engine, a staging chunk) states of the memory it holds. A range
// owns nothing; the device work that addresses it takes the lease ([`crate::Lease`]).

impl From<&DeviceAllocation> for DeviceRange {
    fn from(allocation: &DeviceAllocation) -> Self {
        Self::new(
            DevicePtr::from_address(allocation.address()),
            allocation.len(),
        )
    }
}

impl From<&PinnedBuffer> for DeviceRange {
    /// The buffer at its unified address, which copies on a stream take.
    fn from(buffer: &PinnedBuffer) -> Self {
        Self::new(DevicePtr::from_address(buffer.address()), buffer.len())
    }
}

impl From<&HostRegistration> for DeviceRange {
    /// The registered host range at its unified address, which copies on a stream take.
    fn from(registration: &HostRegistration) -> Self {
        Self::new(
            DevicePtr::from_address(registration.address()),
            registration.len(),
        )
    }
}

impl From<&PeerMapping> for DeviceRange {
    fn from(mapping: &PeerMapping) -> Self {
        Self::new(DevicePtr::from_address(mapping.address()), mapping.len())
    }
}

#[cfg(test)]
mod host_register_chunk_tests {
    use super::{HOST_REGISTER_CHUNK_BYTES, host_register_chunks};

    #[test]
    fn host_register_chunks_cover_exact_range_with_disjoint_os_pages() {
        for page in [4096_usize, 65_536_usize] {
            for (ptr, bytes) in [
                (0x1_0000_0000_usize, 1024),
                (0x1_0000_0000, HOST_REGISTER_CHUNK_BYTES),
                (0x1_0000_0000, HOST_REGISTER_CHUNK_BYTES * 3 + 123_456),
                (0x1_0000_0123, HOST_REGISTER_CHUNK_BYTES * 2 + 7_777),
                (0x1_0000_FF00, HOST_REGISTER_CHUNK_BYTES + 17),
            ] {
                let chunks = host_register_chunks(ptr, bytes, page, HOST_REGISTER_CHUNK_BYTES);
                assert!(!chunks.is_empty());
                let mut cursor = ptr;
                let mut prev_last_page: Option<usize> = None;
                for &(start, len) in &chunks {
                    assert_eq!(start, cursor, "chunks must be contiguous");
                    assert!(len > 0 && len <= HOST_REGISTER_CHUNK_BYTES);
                    let first_page = start / page;
                    let last_page = (start + len - 1) / page;
                    if let Some(prev) = prev_last_page {
                        assert!(
                            first_page > prev,
                            "chunks share OS page {first_page} (prev={prev}, page={page}, ptr={ptr:#x})"
                        );
                    }
                    prev_last_page = Some(last_page);
                    cursor += len;
                }
                assert_eq!(cursor, ptr + bytes);
            }
        }
    }
}

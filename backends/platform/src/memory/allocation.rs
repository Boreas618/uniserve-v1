//! Device allocations, pinned host buffers and host registrations.

use std::ffi::c_void;
use std::os::fd::{AsFd as _, OwnedFd};
use std::ptr::NonNull;

use super::vmm::{Protection, VirtualRange, import_descriptor};
use crate::Background;
use crate::driver::{driver, in_context};
use crate::regions::{Region, RegionAccess, region_access};
use crate::sys::cuda as sys;
use crate::{
    DeviceId, DevicePtr, DeviceRange, Error, HandleType, PrimaryContext, Quiet, Result,
    ShareableHandle, reclaim,
};

/// Non-destructively faults physical pages and installs PTEs for `[pointer, pointer + len)`
/// BEFORE entering `driver_gate`, chunked into `chunk_bytes` slices so each `madvise` syscall
/// releases Linux `mm->mmap_lock` promptly instead of stalling concurrent `cuMemHostRegister_v2`
/// calls across a multi-hundred-MiB segment.
///
/// Checks `should_abort()` before every chunk so a cancelled preparation or sibling failure halts
/// within one chunk (`DeviceAllocation::granularity`, 2 MiB on Hopper/Blackwell), and propagates
/// kernel `ENOMEM` immediately as [`Error::HostMemory`] instead of plowing into
/// `cuMemHostRegister_v2`.
fn prefault_host_range_chunked(
    pointer: *mut u8,
    len: usize,
    read_only: bool,
    chunk_bytes: usize,
    should_abort: &dyn Fn() -> bool,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let step = chunk_bytes.max(1);
    let mut offset = 0usize;
    while offset < len {
        if should_abort() {
            return Err(Error::Cancelled("host memory prefault"));
        }
        let slice = (len - offset).min(step);
        // SAFETY: `[pointer + offset, pointer + offset + slice)` is a subslice of the
        // caller-owned live mapping `[pointer, pointer + len)`.
        prefault_host_range(unsafe { pointer.add(offset) }, slice, read_only)?;
        offset += slice;
    }
    Ok(())
}

/// Non-destructively faults physical pages and installs PTEs for `[pointer, pointer + len)`
/// BEFORE entering `driver_gate`.
///
/// On Linux `memfd` mappings (e.g. `TransferServer` host transfers or calibration), newly extended
/// pages are sparse holes until first fault; faulting them outside `driver_gate` prevents kernel
/// page allocation and zero-fill from holding `driver_gate` across tens of milliseconds.
/// When `read_only` is false, tries `MADV_POPULATE_WRITE` first so writable `memfd` pages allocate
/// on the caller's NUMA node, falling back to `MADV_POPULATE_READ` when the underlying `mmap` is
/// `PROT_READ` (`EACCES`, e.g. read-only mappings registered via [`HostRegistration::new`] on GPUs
/// whose driver reports `ReadOnlyHostRegisterSupported == 0`).
///
/// Kernel `ENOMEM` is returned immediately as [`Error::HostMemory`] so callers never enter
/// `cuMemHostRegister_v2` on a range the kernel already failed to fault; `EINVAL` / `ENOSYS`
/// (older kernels lacking `MADV_POPULATE_*`) are ignored as best-effort.
fn prefault_host_range(pointer: *mut u8, len: usize, read_only: bool) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        let classify = |advice: &'static str, err: std::io::Error| -> Result<()> {
            match err.raw_os_error() {
                Some(libc::ENOMEM) => Err(Error::HostMemory(format!(
                    "madvise({advice}, {len} bytes) failed with ENOMEM: host memory exhausted"
                ))),
                // Older kernels (< 5.14) without `MADV_POPULATE_*` return EINVAL/ENOSYS.
                Some(libc::EINVAL | libc::ENOSYS) => Ok(()),
                _ => Ok(()),
            }
        };
        if read_only {
            // SAFETY: `[pointer, pointer + len)` is a live mapping owned by the caller;
            // `MADV_POPULATE_READ` is non-destructive.
            let status = unsafe { libc::madvise(pointer.cast(), len, libc::MADV_POPULATE_READ) };
            if status != 0 {
                return classify("MADV_POPULATE_READ", std::io::Error::last_os_error());
            }
        } else {
            // SAFETY: `[pointer, pointer + len)` is a live mapping owned by the caller;
            // `MADV_POPULATE_WRITE` is non-destructive and falls back to `MADV_POPULATE_READ`
            // when the mapping is `PROT_READ`.
            let status = unsafe { libc::madvise(pointer.cast(), len, libc::MADV_POPULATE_WRITE) };
            if status != 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENOMEM) {
                    return Err(Error::HostMemory(format!(
                        "madvise(MADV_POPULATE_WRITE, {len} bytes) failed with ENOMEM: \
                         host memory exhausted"
                    )));
                }
                if err.raw_os_error() == Some(libc::EINVAL)
                    || err.raw_os_error() == Some(libc::ENOSYS)
                {
                    return Ok(());
                }
                // SAFETY: same live range; `MADV_POPULATE_READ` is non-destructive.
                let ro_status =
                    unsafe { libc::madvise(pointer.cast(), len, libc::MADV_POPULATE_READ) };
                if ro_status != 0 {
                    return classify("MADV_POPULATE_READ", std::io::Error::last_os_error());
                }
            }
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pointer, len, read_only);
        Ok(())
    }
}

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
        if let Some(region) = self.region.take() {
            if let Err((region, _)) = region.retire_and_unmap() {
                region.leak();
                return;
            }
            let range = crate::trace::Range::Address(self.address);
            crate::trace::release(range);
            crate::trace::unmap(range);
        }
        let (context, address) = (self.context.clone(), self.address);
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            in_context(context.raw(), |driver| {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemFree_v2");
                // SAFETY: the allocation is owned and freed once.
                driver.check(unsafe { driver.mem_free(&gate, address) }, "cuMemFree_v2")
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
    pub fn linear(background: &Background, device: DeviceId, bytes: usize) -> Result<Self> {
        require_bytes(bytes)?;
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut address = 0;
        {
            let gate = crate::driver_gate::enter_driver_op(background, "cuMemAlloc_v2");
            driver.check(
                // SAFETY: the driver writes the base of a new allocation to the local
                // `address`, in the context the guard made current.
                unsafe { driver.mem_alloc(&gate, &mut address, bytes) },
                "cuMemAlloc_v2",
            )?;
        }
        // The allocation is freed by its drop from here on, the region granted or not.
        let mut storage = LinearMemory {
            context,
            address,
            region: None,
        };
        storage.region = Some(Region::map(
            device,
            address,
            bytes,
            RegionAccess::ReadWrite,
        )?);
        crate::trace::map_range(
            crate::trace::Range::Address(address),
            bytes as u64,
            RegionAccess::ReadWrite,
        );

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
    pub fn exportable(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Self> {
        Self::create_exportable(background, device, bytes, access, false)
    }

    /// Allocates exportable device storage, as [`DeviceAllocation::exportable`],
    /// that also exports a POSIX descriptor ([`Self::export_descriptor`]),
    /// which a Storage Server holds to retain the storage after this process
    /// releases it.
    pub fn retainable(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Self> {
        Self::create_exportable(background, device, bytes, access, true)
    }

    fn create_exportable(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
        retainable: bool,
    ) -> Result<Self> {
        require_bytes(bytes)?;
        let handle_type = HandleType::probe(background, device)?;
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
        let _window = (!retainable).then(|| crate::private::lock_device_window(background, device));

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context.clone());
        let mut handle_types = handle_type.raw();
        if retainable {
            handle_types |= sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        }
        let properties = sys::CUmemAllocationProp::device(device.handle()?, handle_types);
        let handle = range.create(background, rounded, &properties)?;
        if let Some(reservation) = private_reservation.take() {
            reservation.mark_nvml_live();
            range.defer_private_reservation(reservation);
        }
        range.reserve(background, rounded, granularity)?;
        range.map(background, 0, rounded, handle)?;
        range.grant(background, &devices, Protection::ReadWrite)?;

        if retainable {
            // Storage Server records account these physical pages. NVML also
            // attributes them to their creator until `cuMemRelease` runs in
            // `VirtualRange`'s teardown closure.
            range.track_created(rounded);
            context.state().add_created_bytes(rounded);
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
    pub fn granularity(background: &Background, device: DeviceId) -> Result<usize> {
        HandleType::probe(background, device)?.granularity(device)
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Devices granted VMM access to this allocation (`cuMemSetAccess`), or `&[self.device]` for
    /// linear `cuMemAlloc` storage.
    pub fn access(&self) -> &[DeviceId] {
        match &self.kind {
            Kind::Linear { .. } => std::slice::from_ref(&self.device),
            Kind::Exportable { access, .. } => access,
        }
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
    pub fn export(&self, background: &Background) -> Result<Option<ShareableHandle>> {
        match &self.kind {
            Kind::Linear { .. } => Ok(None),
            Kind::Exportable {
                handle,
                handle_type,
                ..
            } => ShareableHandle::export(background, *handle, *handle_type).map(Some),
        }
    }

    /// Exports the physical allocation as a POSIX descriptor for a Storage
    /// Server to retain. `None` for an allocation that is not retainable.
    pub fn export_descriptor(
        &self,
        background: &Background,
    ) -> Result<Option<std::os::fd::OwnedFd>> {
        match &self.kind {
            Kind::Exportable {
                handle,
                retainable: true,
                ..
            } => match ShareableHandle::export(background, *handle, HandleType::Descriptor)? {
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
    pub fn protect(
        &self,
        background: &Background,
        quiet: &Quiet,
        protection: Protection,
    ) -> Result<()> {
        match &self.kind {
            Kind::Linear { .. } => {
                Err(Error::invalid("the access of linear storage cannot change"))
            }
            Kind::Exportable { access, range, .. } => {
                let context = PrimaryContext::retain(self.device)?;
                let _guard = context.enter()?;
                range.rebind_access(background, quiet, access, protection)
            }
        }
    }
}

/// A page-locked registration of existing host storage (`cuMemHostRegister_v2`,
/// portable), for example a POSIX shared-memory mapping used as a DMA source
/// or destination.
///
/// The entire `[pointer, pointer + bytes)` range is pinned in a single `cuMemHostRegister_v2`
/// call so the resulting [`DeviceRange`] maps to one CUDA UVA allocation: CUDA forbids any single
/// `cuMemcpyAsync`, `cuMemcpy2DAsync_v2`, or `cuMemcpyBatchAsync_v2` from crossing the boundary
/// between two separate `cuMemHostRegister_v2` calls (`CUDA_ERROR_INVALID_VALUE`). Callers that
/// know their transfer unit boundaries (such as unit-indexed KV host parts) must slice into
/// multiple `HostRegistration` owners at unit- and OS-page-aligned boundaries themselves.
///
/// Registration and unregistration both pass through [`crate::driver_gate::enter_driver_op`] so
/// host-memory pinning never races active collective submissions.
///
/// The registration holds what keeps the range mapped (its `mapping`, for example the shared
/// mapping's owner) and drops it only after the range was unregistered. So dropping a
/// registration queues the unregistration to the release thread ([`crate::reclaim`]), where it
/// holds the driver's resource lock off every thread that serves steps, and the range stays mapped
/// until then whatever its owner does meanwhile. A failed unregistration is recorded for
/// [`crate::reclaim::flush`]. The owner drains all device copies that use the range first.
pub struct HostRegistration {
    context: PrimaryContext,
    pointer: NonNull<u8>,
    /// Device-accessible address returned by `cuMemHostGetDevicePointer_v2` when registered with
    /// `CU_MEMHOSTREGISTER_DEVICEMAP`, or `pointer as u64` for copy-only host registrations.
    device_address: u64,
    bytes: usize,
    /// What keeps `[pointer, pointer + bytes)` mapped, dropped after the unregistration.
    mapping: Option<Box<dyn std::any::Any + Send + Sync>>,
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
    /// The range must lie inside storage that `mapping` keeps mapped for as long as `mapping`
    /// lives.
    pub unsafe fn new(
        background: &Background,
        device: DeviceId,
        mapping: impl Send + Sync + 'static,
        pointer: *mut u8,
        bytes: usize,
    ) -> Result<Self> {
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE;
        // SAFETY: forwarded from the caller.
        unsafe {
            Self::register(
                background,
                device,
                Box::new(mapping),
                pointer,
                bytes,
                flags,
                RegionAccess::ReadWrite,
                true,
            )
        }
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
    pub unsafe fn read_only(
        background: &Background,
        device: DeviceId,
        mapping: impl Send + Sync + 'static,
        pointer: *mut u8,
        bytes: usize,
    ) -> Result<Self> {
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_READ_ONLY;
        // SAFETY: forwarded from the caller.
        unsafe {
            Self::register(
                background,
                device,
                Box::new(mapping),
                pointer,
                bytes,
                flags,
                RegionAccess::ReadOnly,
                true,
            )
        }
    }

    /// Registers `[pointer, pointer + bytes)` in `device`'s primary context for zero-copy
    /// read-only GPU kernel access (`CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP`,
    /// plus `CU_MEMHOSTREGISTER_READ_ONLY` when supported by `device`), queries its device-visible
    /// address via `cuMemHostGetDevicePointer_v2`, and unconditionally records the mapped range as
    /// [`RegionAccess::ReadOnly`] in the process memory trace and live device ledger.
    ///
    /// Pages are prefaulted read-only in `DeviceAllocation::granularity` chunks outside
    /// `driver_gate` before `cuMemHostRegister_v2`, preserving the underlying mapping's NUMA
    /// placement policy (for example, a Storage Server `memfd` bound via `mbind`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when `device` reports
    /// `CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY == 0`, [`Error::HostMemory`] when prefaulting
    /// exhausts host memory, or the CUDA driver's error when registration or device-pointer lookup
    /// fails.
    ///
    /// # Safety
    ///
    /// `[pointer, pointer + bytes)` must lie inside storage that `mapping` keeps mapped until
    /// after unregistration, and must not overlap any active registration on `device`.
    pub unsafe fn device_mapped_read_only(
        background: &Background,
        device: DeviceId,
        mapping: impl Send + Sync + 'static,
        pointer: *mut u8,
        bytes: usize,
    ) -> Result<Self> {
        if !Self::can_map_host_memory(device)? {
            return Err(Error::invalid(format!(
                "{device} does not support device-mapped host memory \
                 (CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY == 0)"
            )));
        }
        let mut flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
        if Self::read_only_supported(device)? {
            flags |= sys::CU_MEMHOSTREGISTER_READ_ONLY;
        }
        // SAFETY: forwarded from the caller.
        unsafe {
            Self::register(
                background,
                device,
                Box::new(mapping),
                pointer,
                bytes,
                flags,
                RegionAccess::ReadOnly,
                true,
            )
        }
    }

    /// Non-destructively prefaults host pages covering `[pointer, pointer + bytes)` in
    /// `chunk_bytes`-sized `madvise` slices so a caller can fault sparse `memfd` mappings outside
    /// per-segment initialization locks without holding Linux `mm->mmap_lock` across an entire
    /// segment while sibling threads run `cuMemHostRegister_v2`.
    ///
    /// Checks `should_abort()` before every chunk and returns [`Error::Cancelled`] on abort or
    /// [`Error::HostMemory`] if the kernel returns `ENOMEM`.
    ///
    /// # Safety
    /// `[pointer, pointer + bytes)` must be a live mapping owned by the caller for the duration
    /// of the call.
    pub unsafe fn prefault_range_chunked(
        pointer: *mut u8,
        bytes: usize,
        read_only: bool,
        chunk_bytes: usize,
        should_abort: &dyn Fn() -> bool,
    ) -> Result<()> {
        prefault_host_range_chunked(pointer, bytes, read_only, chunk_bytes, should_abort)
    }

    /// Registers `[pointer, pointer + bytes)` whose pages were already prefaulted by
    /// [`HostRegistration::prefault_range_chunked`], skipping the redundant `madvise` walk inside
    /// the caller's registration lock.
    ///
    /// # Safety
    /// As for [`HostRegistration::new`].
    pub unsafe fn register_prefaulted(
        background: &Background,
        device: DeviceId,
        mapping: impl Send + Sync + 'static,
        pointer: *mut u8,
        bytes: usize,
        read_only: bool,
    ) -> Result<Self> {
        let (flags, access) = if read_only {
            (
                sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_READ_ONLY,
                RegionAccess::ReadOnly,
            )
        } else {
            (sys::CU_MEMHOSTREGISTER_PORTABLE, RegionAccess::ReadWrite)
        };
        // SAFETY: forwarded from the caller.
        unsafe {
            Self::register(
                background,
                device,
                Box::new(mapping),
                pointer,
                bytes,
                flags,
                access,
                false,
            )
        }
    }

    /// Whether `device` can map registered host memory into its device address space
    /// ([`HostRegistration::device_mapped_read_only`]); queried directly from
    /// `CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY`.
    pub fn can_map_host_memory(device: DeviceId) -> Result<bool> {
        Ok(device.attribute(crate::DeviceAttribute::CanMapHostMemory)? != 0)
    }

    /// Whether `device` supports read-only host memory registration
    /// ([`HostRegistration::read_only`]); queried directly from the device attribute.
    pub fn read_only_supported(device: DeviceId) -> Result<bool> {
        Ok(device.attribute(crate::DeviceAttribute::ReadOnlyHostRegisterSupported)? != 0)
    }

    /// # Safety
    /// As for [`HostRegistration::new`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn register(
        background: &Background,
        device: DeviceId,
        mapping: Box<dyn std::any::Any + Send + Sync>,
        pointer: *mut u8,
        bytes: usize,
        flags: u32,
        access: RegionAccess,
        prefault: bool,
    ) -> Result<Self> {
        require_bytes(bytes)?;
        let pointer = NonNull::new(pointer)
            .ok_or_else(|| Error::invalid("cannot register a null host range"))?;
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        if prefault {
            let read_only = access == RegionAccess::ReadOnly
                || (flags & sys::CU_MEMHOSTREGISTER_READ_ONLY) != 0;
            let chunk = DeviceAllocation::granularity(background, device)
                .ok()
                .filter(|&g| g > 0)
                .unwrap_or(bytes);
            prefault_host_range_chunked(pointer.as_ptr(), bytes, read_only, chunk, &|| false)?;
        }

        {
            let gate =
                crate::driver_gate::enter_serialized_driver_op(background, "cuMemHostRegister_v2");
            driver.check(
                // SAFETY: the caller guarantees `[pointer, pointer + bytes)` is mapped and stays
                // mapped until unregistered. Pinning the whole range in one `cuMemHostRegister_v2`
                // call preserves the single-UVA-allocation contract of `DeviceRange`.
                unsafe { driver.mem_host_register(&gate, pointer.as_ptr().cast(), bytes, flags) },
                "cuMemHostRegister_v2",
            )?;
        }

        let device_address = if (flags & sys::CU_MEMHOSTREGISTER_DEVICEMAP) != 0 {
            let mut address = 0_u64;
            if let Err(error) = driver.check(
                // SAFETY: `pointer` is a live `CU_MEMHOSTREGISTER_DEVICEMAP` registration in
                // `context`.
                unsafe {
                    (driver.mem_host_get_device_pointer)(&mut address, pointer.as_ptr().cast(), 0)
                },
                "cuMemHostGetDevicePointer_v2",
            ) {
                let gate = crate::driver_gate::enter_serialized_driver_op(
                    background,
                    "cuMemHostUnregister",
                );
                // SAFETY: undo the registration just made before returning the error.
                let _ = unsafe { driver.mem_host_unregister(&gate, pointer.as_ptr().cast()) };
                return Err(error);
            }
            address
        } else {
            pointer.as_ptr() as u64
        };

        crate::trace::map_range(
            crate::trace::Range::Address(device_address),
            bytes as u64,
            access,
        );

        Ok(Self {
            context,
            pointer,
            device_address,
            bytes,
            mapping: Some(mapping),
        })
    }

    /// The host-side address of the registered mapping.
    pub fn address(&self) -> u64 {
        self.pointer.as_ptr() as u64
    }

    /// The device-accessible address (`cuMemHostGetDevicePointer_v2` for
    /// [`HostRegistration::device_mapped_read_only`], or [`Self::address`] for copy-only
    /// registrations).
    pub fn device_address(&self) -> u64 {
        self.device_address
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
        let mapping = self.mapping.take();
        if reclaim::discarding() {
            return;
        }
        let range = crate::trace::Range::Address(self.device_address);
        crate::trace::release(range);
        crate::trace::unmap(range);
        let (context, pointer) = (self.context.clone(), self.pointer.as_ptr() as usize);
        reclaim::defer_host(move |background| {
            let unregistered = in_context(context.raw(), |driver| {
                let gate = crate::driver_gate::enter_serialized_driver_op(
                    background,
                    "cuMemHostUnregister",
                );
                // SAFETY: `pointer` was registered by this owner, and `mapping` keeps it mapped
                // until after this call.
                driver.check(
                    unsafe { driver.mem_host_unregister(&gate, pointer as *mut c_void) },
                    "cuMemHostUnregister",
                )
            });
            drop(mapping);
            unregistered
        });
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
    pub fn release(self, background: &Background) -> Result<()> {
        self.range.release(background)
    }

    /// Maps one exported allocation of `bytes` (the exporter's allocation
    /// size, a multiple of the granularity) with read-write access for
    /// `device`.
    pub fn import(
        background: &Background,
        device: DeviceId,
        handle: &ShareableHandle,
        bytes: usize,
    ) -> Result<Self> {
        Self::peers(background, device, std::slice::from_ref(handle), bytes)
    }

    /// Maps each exported allocation, `bytes_each` long, back to back in
    /// `handles` order, so that segment `i` starts at `i * bytes_each`.
    ///
    /// The exporters keep their allocations importable until every peer has
    /// mapped them (a fabric export stays importable only while its source
    /// allocation exists).
    pub fn peers(
        background: &Background,
        device: DeviceId,
        handles: &[ShareableHandle],
        bytes_each: usize,
    ) -> Result<Self> {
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
            .map(|handle| Ok(range.adopt_owned(handle.import(background)?)))
            .collect::<Result<Vec<_>>>()?;

        range.reserve(background, total, granularity)?;
        for (index, handle) in imported.into_iter().enumerate() {
            range.map(background, index * bytes_each, bytes_each, handle)?;
        }
        range.grant(background, &[device], Protection::ReadWrite)?;

        Ok(Self {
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
        background: &Background,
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
        let imported = range.adopt_owned(import_descriptor(background, descriptor.as_fd())?);
        range.reserve_access(background, bytes, granularity, region_access(protection))?;
        range.map(background, 0, bytes, imported)?;
        range.grant(background, &devices, protection)?;

        Ok(Self {
            access: devices,
            range,
        })
    }

    /// Change the mapping's access in place, at an unchanged address, once the
    /// permission map authorizes the rebind under `quiet`, so that pointers into it
    /// (captured graphs among them) stay valid.
    pub fn protect(
        &self,
        background: &Background,
        quiet: &Quiet,
        protection: Protection,
    ) -> Result<()> {
        let context = PrimaryContext::retain(self.device())?;
        let _guard = context.enter()?;
        self.range
            .rebind_access(background, quiet, &self.access, protection)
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
        background: &Background,
        source: &Self,
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        if self.device() != source.device() || self.len() != source.len() {
            return Err(Error::invalid(
                "alias replacement requires one device and byte extent",
            ));
        }
        let context = PrimaryContext::retain(self.device())?;
        let _guard = context.enter()?;
        self.range.remap_from(
            background,
            &source.range,
            source.address(),
            &self.access,
            protection,
            quiet,
        )
    }

    /// Maps whole exportable allocations of one device contiguously, without
    /// copying, so that `parts[i]` starts at the sum of the preceding lengths.
    pub fn alias(background: &Background, parts: &[&DeviceAllocation]) -> Result<Self> {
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
            {
                let _op =
                    crate::driver_gate::enter_driver_op(background, "cuMemRetainAllocationHandle");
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
            }
            range.adopt(handle);
            handles.push((handle, part.len()));
        }

        range.reserve(background, total, granularity)?;
        let mut offset = 0;
        for (handle, bytes) in handles {
            range.map(background, offset, bytes, handle)?;
            offset += bytes;
        }
        range.grant(background, &[device], Protection::ReadWrite)?;

        Ok(Self {
            access: vec![device],
            range,
        })
    }

    pub fn device(&self) -> DeviceId {
        self.range.device()
    }

    /// Devices granted VMM access to this mapping (`cuMemSetAccess`).
    pub fn access(&self) -> &[DeviceId] {
        &self.access
    }

    pub fn address(&self) -> u64 {
        self.range.address()
    }

    pub fn len(&self) -> usize {
        self.range.reserved()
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

impl From<&crate::PinnedBuffer> for DeviceRange {
    /// The buffer at its unified address, which copies on a stream take.
    fn from(buffer: &crate::PinnedBuffer) -> Self {
        Self::new(DevicePtr::from_address(buffer.address()), buffer.len())
    }
}

impl From<&HostRegistration> for DeviceRange {
    /// The registered host range at its device-accessible address (or unified host address for
    /// copy-only registrations), which streams and kernels take.
    fn from(registration: &HostRegistration) -> Self {
        Self::new(
            DevicePtr::from_address(registration.device_address()),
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
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{prefault_host_range, prefault_host_range_chunked};
    use crate::Error;

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_host_range_handles_writable_and_read_only_mappings() {
        let len = 64 * 1024;
        // SAFETY: anonymous private mapping owned solely by this test and unmapped below.
        let rw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(rw, libc::MAP_FAILED);
        prefault_host_range(rw.cast::<u8>(), len, false).unwrap();
        prefault_host_range(rw.cast::<u8>(), len, true).unwrap();
        // SAFETY: `rw` was mapped with length `len` above.
        unsafe {
            assert_eq!(libc::mprotect(rw, len, libc::PROT_READ), 0);
        }
        // Must fall back cleanly from `MADV_POPULATE_WRITE` to `MADV_POPULATE_READ` on `PROT_READ`.
        prefault_host_range(rw.cast::<u8>(), len, false).unwrap();

        // Aborting after 2 chunks stops before touching the remaining chunks.
        let checks = AtomicUsize::new(0);
        let err = prefault_host_range_chunked(rw.cast::<u8>(), len, true, 16 * 1024, &|| {
            checks.fetch_add(1, Ordering::Relaxed) >= 2
        })
        .unwrap_err();
        assert!(matches!(err, Error::Cancelled(_)), "{err:?}");
        assert_eq!(checks.load(Ordering::Relaxed), 3);

        // SAFETY: `rw` was mapped with length `len` above.
        unsafe {
            assert_eq!(libc::munmap(rw, len), 0);
        }
    }

    #[test]
    fn device_mapped_host_registration_constants_and_read_only_ledger_lifecycle() {
        assert_eq!(crate::sys::cuda::CU_MEMHOSTREGISTER_DEVICEMAP, 0x02);
        assert_eq!(
            crate::DeviceAttribute::CanMapHostMemory as u32,
            crate::sys::cuda::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY
        );

        const CHILD_ENV: &str = "HLSE_TEST_DEVICE_MAPPED_RO_HOST_LEDGER";
        if std::env::var_os(CHILD_ENV).is_none() {
            let exe = std::env::current_exe().expect("current test binary");
            let output = std::process::Command::new(exe)
                .arg("--exact")
                .arg("memory::allocation::tests::device_mapped_host_registration_constants_and_read_only_ledger_lifecycle")
                .arg("--nocapture")
                .env(CHILD_ENV, "1")
                .env("HLSE_DEVICE_LEDGER", "1")
                .env("CUDA_VISIBLE_DEVICES", "")
                .output()
                .expect("spawn child with HLSE_DEVICE_LEDGER=1");
            assert!(
                output.status.success(),
                "child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        use std::sync::Arc;

        use crate::ledger::{DeviceRuleError, Rule};
        use crate::regions::RegionAccess;
        use crate::trace::{self, Range};
        use crate::{DevicePtr, DeviceRange, Lease};

        let stream_raw = 0x7777_0001usize;
        let device_address = 0x07a0_0000_0000_u64;
        let bytes = 0x20_0000usize;
        let owner = Arc::new(());

        // Mirrors `HostRegistration::device_mapped_read_only` -> `Storage::lease()` -> `ops::lent`.
        trace::map_range(
            Range::Address(device_address),
            bytes as u64,
            RegionAccess::ReadOnly,
        );
        // SAFETY: synthetic pure-CPU device-mapped host address; never dereferenced.
        let root_lease = unsafe {
            Lease::page_locked(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(device_address), bytes),
            )
        };
        let operand_lease = root_lease
            .narrow_reservation(device_address + 0x1000, 0x4000)
            .expect("narrow page-locked read-only host weight");
        assert_ne!(root_lease.trace_id(), 0);
        assert_ne!(operand_lease.trace_id(), 0);

        // GPU kernel read succeeds with 0 DeviceModel refusals.
        trace::try_issue(
            stream_raw,
            Range::Address(device_address + 0x1000),
            (false, false),
            false,
            operand_lease.trace_id(),
        )
        .expect("read-only GPU kernel read of device-mapped host weight must pass");
        let point = trace::try_record(stream_raw).expect("record point");
        trace::try_observe(point).expect("observe read point");

        let conformance = trace::conformance();
        let dm = conformance
            .iter()
            .find(|c| c.checker == "device_model")
            .expect("device_model active");
        assert_eq!(
            dm.refusals, 0,
            "valid read-only host-mapped weight access must incur 0 refusals: {:?}",
            dm.refused
        );

        // A stray write to the read-only host-mapped weight is caught immediately (`Rule::ReadOnly`).
        let write_err = trace::try_issue(
            stream_raw,
            Range::Address(device_address + 0x1000),
            (true, false),
            false,
            operand_lease.trace_id(),
        )
        .expect_err("write to read-only device-mapped host weight must be refused");
        assert!(
            matches!(
                write_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly, got {write_err:?}"
        );

        // Dropping leases returns both grants, allowing `HostRegistration::drop` release + unmap.
        drop(operand_lease);
        drop(root_lease);
        trace::release(Range::Address(device_address));
        trace::unmap(Range::Address(device_address));

        let final_conformance = trace::conformance();
        let final_dm = final_conformance
            .iter()
            .find(|c| c.checker == "device_model")
            .expect("device_model active");
        assert_eq!(
            final_dm.refusals, 1,
            "only the deliberate Rule::ReadOnly probe should have refused: {:?}",
            final_dm.refused
        );
    }
}

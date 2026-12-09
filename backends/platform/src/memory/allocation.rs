//! Device allocations, pinned host buffers and host registrations.

use std::ffi::c_void;
use std::os::fd::{AsFd as _, OwnedFd};
use std::ptr::NonNull;
use std::sync::Mutex;

use super::vmm::{Protection, VirtualRange, import_descriptor};
use crate::driver::{driver, in_context};
use crate::regions::Region;
use crate::sys::cuda as sys;
use crate::{
    DeviceId, DevicePtr, DeviceRange, Error, HandleType, PrimaryContext, Quiet, Result,
    ShareableHandle, reclaim,
};

/// Process-wide leaf serializer for host page-pinning CUDA calls (`cuMemHostRegister_v2`,
/// `cuMemHostUnregister`, `cuMemHostAlloc`, `cuMemFreeHost`).
///
/// Lock order is strictly acyclic:
/// `background_lane < capture_plan_gate < private::lock_device_window(device) < HOST_PIN_DRIVER_LOCK < driver_gate < CUDA driver locks`.
///
/// Unregistration and `cuMemFreeHost` never acquire `background_lane` (preventing allocation-vs-reclaim
/// AB-BA deadlocks), while sharing `HOST_PIN_DRIVER_LOCK` outside `driver_gate` prevents multiple
/// ranks dropping host slices simultaneously from piling up on Linux `mm->mmap_lock` + NVIDIA RM
/// inside `driver_gate` (`active_b > 1`) and stalling foreground `collective_submit`.
static HOST_PIN_DRIVER_LOCK: Mutex<()> = Mutex::new(());

#[track_caller]
fn enter_host_pin_op(tag: &'static str) -> impl Drop {
    VirtualRange::enter_serialized(&HOST_PIN_DRIVER_LOCK, tag)
}

#[track_caller]
fn enter_host_pin_op_defer_heavy(tag: &'static str) -> impl Drop {
    crate::driver_gate::enter_serialized_defer_heavy(&HOST_PIN_DRIVER_LOCK, tag)
}

/// Non-destructively faults physical pages and installs PTEs for `[pointer, pointer + len)`
/// BEFORE entering `background_lane`, `HOST_PIN_DRIVER_LOCK`, or `driver_gate`.
///
/// On Linux `memfd` mappings (e.g. `TransferServer` host transfers or calibration), newly extended
/// pages are sparse holes until first fault; faulting them outside `driver_gate` prevents kernel
/// page allocation and zero-fill from holding `driver_gate` across tens of milliseconds.
/// When `read_only` is false, tries `MADV_POPULATE_WRITE` first so writable `memfd` pages allocate
/// on the caller's NUMA node, falling back to `MADV_POPULATE_READ` when the underlying `mmap` is
/// `PROT_READ` (e.g. read-only mappings registered via [`HostRegistration::new`] on GPUs whose
/// driver reports `ReadOnlyHostRegisterSupported == 0`).
fn prefault_host_range(pointer: *mut u8, len: usize, read_only: bool) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        if read_only {
            // SAFETY: `[pointer, pointer + len)` is a live mapping owned by the caller;
            // `MADV_POPULATE_READ` is non-destructive and best-effort.
            unsafe {
                let _ = libc::madvise(pointer.cast(), len, libc::MADV_POPULATE_READ);
            }
        } else {
            // SAFETY: `[pointer, pointer + len)` is a live mapping owned by the caller;
            // `MADV_POPULATE_WRITE` is non-destructive and falls back to `MADV_POPULATE_READ`
            // if the mapping is `PROT_READ`.
            let status = unsafe { libc::madvise(pointer.cast(), len, libc::MADV_POPULATE_WRITE) };
            if status != 0 {
                // SAFETY: same live range; `MADV_POPULATE_READ` is non-destructive and best-effort.
                unsafe {
                    let _ = libc::madvise(pointer.cast(), len, libc::MADV_POPULATE_READ);
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pointer, len, read_only);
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
            // Defer `cuMemFree_v2` (which implicitly synchronizes in-flight GPU work inside
            // `libcuda.so`) outside `VMM_DRIVER_LOCK` and `driver_gate` across heavy GPU steps.
            crate::driver_gate::wait_heavy_step_idle(context.device());
            if reclaim::discarding() {
                return Ok(());
            }
            let result = in_context(context.raw(), |driver| {
                let _op = VirtualRange::enter_vmm_op("cuMemFree_v2");
                // SAFETY: the allocation is owned and freed once.
                driver.check(unsafe { driver.mem_free(address) }, "cuMemFree_v2")
            });
            std::thread::yield_now();
            result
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
            let _op = VirtualRange::enter_vmm_op("cuMemAlloc_v2");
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
            let _op = enter_host_pin_op_defer_heavy("cuMemHostAlloc");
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
            let _op = enter_host_pin_op("cuMemFreeHost");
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

/// Provenance-preserving `Send` wrapper for deferring `cuMemFreeHost` on a live host allocation.
struct SendHostPtr(NonNull<u8>);

// SAFETY: ownership of the allocation moves exclusively to the reclaimer closure, which frees it
// once via `cuMemFreeHost`.
unsafe impl Send for SendHostPtr {}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let context = self.context.clone();
        let pointer = SendHostPtr(self.pointer);
        reclaim::defer(move || {
            let pointer = pointer;
            if reclaim::discarding() {
                return Ok(());
            }
            // Defer `cuMemFreeHost` (`CU_MEMHOSTALLOC_PORTABLE`, which implicitly synchronizes
            // across CUDA contexts inside `libcuda.so`) outside `HOST_PIN_DRIVER_LOCK` and
            // `driver_gate` while any heavy GPU step is executing in this process.
            crate::driver_gate::wait_heavy_step_idle(context.device());
            if reclaim::discarding() {
                return Ok(());
            }
            let result = in_context(context.raw(), |driver| {
                let _op = enter_host_pin_op_defer_heavy("cuMemFreeHost");
                // SAFETY: `pointer.0` is owned and freed once without stripping pointer provenance.
                driver.check(
                    unsafe { driver.mem_free_host(pointer.0.as_ptr().cast()) },
                    "cuMemFreeHost",
                )
            });
            std::thread::yield_now();
            result
        });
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
/// Registration serializes through [`crate::driver_gate::enter_background`] and
/// [`crate::driver_gate::enter_driver_op`], while unregistration defers to live serving
/// collectives via [`crate::driver_gate::enter_driver_op`] alone so host-region teardown during
/// reclaim never blocks behind `BACKGROUND_LANE`.
///
/// Unregistration is synchronous, on the dropping thread, because the owner
/// unmaps the storage right after: a deferred unregister could run after the
/// mapping disappeared; a failed unregistration is not reported. The owner
/// drains all device copies that use the range first.
pub struct HostRegistration {
    context: PrimaryContext,
    pointer: NonNull<u8>,
    bytes: usize,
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

        let read_only = (flags & sys::CU_MEMHOSTREGISTER_READ_ONLY) != 0;
        // Pre-fault backing host pages outside `background_lane`, `HOST_PIN_DRIVER_LOCK`, and
        // `driver_gate` so sparse memfd allocations never hold `driver_gate` across OS page faults.
        prefault_host_range(pointer.as_ptr(), bytes, read_only);

        // Defer `cuMemHostRegister_v2` (`CU_MEMHOSTREGISTER_PORTABLE`) across process-wide heavy
        // GPU steps while releasing both `HOST_PIN_DRIVER_LOCK` and `BACKGROUND_LANE` on retry so
        // live prefills on any device never turn host-region registration into ~50-60 ms stalls.
        {
            let _op = crate::driver_gate::enter_background_serialized_defer_heavy(
                "cuMemHostRegister_v2",
                &HOST_PIN_DRIVER_LOCK,
                "cuMemHostRegister_v2",
            );
            driver.check(
                // SAFETY: the caller guarantees `[pointer, pointer + bytes)` is mapped and stays
                // mapped until unregistered. Pinning the whole range in one `cuMemHostRegister_v2`
                // call preserves the single-UVA-allocation contract of `DeviceRange` (CUDA refuses
                // single `cuMemcpy*Async` calls spanning separate host registrations).
                unsafe { driver.mem_host_register(pointer.as_ptr().cast(), bytes, flags) },
                "cuMemHostRegister_v2",
            )?;
        }
        // Cooperatively yield after releasing `driver_gate`, `HOST_PIN_DRIVER_LOCK`, and
        // `BACKGROUND_LANE` so multi-slice host registrations interleave cleanly with serving.
        std::thread::yield_now();

        Ok(Self {
            context,
            pointer,
            bytes,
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
        // Defer `cuMemHostUnregister` (`CU_MEMHOSTREGISTER_PORTABLE`, which holds `libcuda.so`
        // context locks while implicitly synchronizing across devices) outside
        // `HOST_PIN_DRIVER_LOCK` and `driver_gate` while any heavy GPU step is active in this
        // process, re-checking atomically before committing `driver_gate` Side B.
        crate::driver_gate::wait_heavy_step_idle(self.context.device());
        if reclaim::discarding() {
            return;
        }
        let pointer = self.pointer.as_ptr();
        let _ = in_context(self.context.raw(), |driver| {
            let _op = enter_host_pin_op_defer_heavy("cuMemHostUnregister");
            // SAFETY: `pointer` was registered by this owner and is still mapped.
            driver.check(
                unsafe { driver.mem_host_unregister(pointer.cast()) },
                "cuMemHostUnregister",
            )
        });
        // Cooperatively yield after releasing `driver_gate` and `HOST_PIN_DRIVER_LOCK` so tight
        // slice-teardown loops (`HostMapping::drop`) let waiting collectives run between slices.
        std::thread::yield_now();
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
            {
                let _op = VirtualRange::enter_vmm_op("cuMemRetainAllocationHandle");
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
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{enter_host_pin_op, prefault_host_range};

    #[test]
    fn host_pin_driver_op_serializes_concurrent_pin_and_unpin_ops() {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::new();
        for _ in 0..4 {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            workers.push(std::thread::spawn(move || {
                for _ in 0..40 {
                    let _op = enter_host_pin_op("cuMemHostUnregister");
                    let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                    peak.fetch_max(now, Ordering::AcqRel);
                    std::thread::yield_now();
                    active.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for w in workers {
            w.join().ok();
        }
        assert_eq!(peak.load(Ordering::Acquire), 1);
    }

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
        prefault_host_range(rw.cast::<u8>(), len, false);
        prefault_host_range(rw.cast::<u8>(), len, true);
        // SAFETY: `rw` was mapped with length `len` above.
        unsafe {
            assert_eq!(libc::mprotect(rw, len, libc::PROT_READ), 0);
        }
        // Must fall back cleanly from `MADV_POPULATE_WRITE` to `MADV_POPULATE_READ` on `PROT_READ`.
        prefault_host_range(rw.cast::<u8>(), len, false);
        // SAFETY: `rw` was mapped with length `len` above.
        unsafe {
            assert_eq!(libc::munmap(rw, len), 0);
        }
    }
}

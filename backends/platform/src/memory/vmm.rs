//! Virtual memory management: shareable physical allocations, their handles,
//! and mappings of other allocations into this process.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use crate::driver::{Driver, driver, in_context, reserve_addresses};
use crate::sys::cuda as sys;
use crate::{DeviceGuard, DeviceId, Error, PrimaryContext, Result, lock, reclaim};

/// One owned reference to a CUDA VMM physical allocation (`CUmemGenericAllocationHandle`).
///
/// Dropping it without transferring ownership via [`Self::into_raw`] releases the handle via
/// `cuMemRelease` (which requires no current context), preventing physical memory leaks on early
/// error returns or unwinds.
pub(crate) struct OwnedAllocationHandle(u64);

impl OwnedAllocationHandle {
    /// Takes ownership of a newly created or imported `CUmemGenericAllocationHandle`.
    ///
    /// # Safety
    ///
    /// `raw` must be a valid handle reference owned exclusively by this wrapper.
    pub(crate) const unsafe fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    pub(crate) const fn raw(&self) -> u64 {
        self.0
    }

    /// Transfers ownership out as a raw handle without running `cuMemRelease`.
    pub(crate) fn into_raw(mut self) -> u64 {
        let raw = self.0;
        self.0 = 0;
        raw
    }
}

impl Drop for OwnedAllocationHandle {
    fn drop(&mut self) {
        if self.0 == 0 || reclaim::discarding() {
            return;
        }
        let raw = self.0;
        self.0 = 0;
        if let Ok(driver) = driver() {
            // SAFETY: this wrapper owns one `cuMemRelease` reference exclusively, and
            // `cuMemRelease` requires no current context.
            let _ = unsafe { (driver.mem_release)(raw) };
        }
    }
}

/// A reserved CUDA virtual address range (`cuMemAddressReserve`) owned until transferred via
/// [`Self::into_raw`]. Dropping an uncommitted reservation calls `cuMemAddressFree`.
pub(crate) struct ReservedAddress {
    address: u64,
    bytes: usize,
}

impl ReservedAddress {
    pub(crate) fn reserve(driver: &Driver, bytes: usize, alignment: usize) -> Result<Self> {
        let address = reserve_addresses(driver, bytes, alignment)?;
        Ok(Self { address, bytes })
    }

    pub(crate) const fn address(&self) -> u64 {
        self.address
    }

    /// Transfers ownership of the reservation out without freeing it.
    pub(crate) fn into_raw(mut self) -> u64 {
        let address = self.address;
        self.address = 0;
        address
    }
}

impl Drop for ReservedAddress {
    fn drop(&mut self) {
        if self.address == 0 || reclaim::discarding() {
            return;
        }
        let address = self.address;
        self.address = 0;
        if let Ok(driver) = driver() {
            // SAFETY: this reservation was never mapped or was unmapped before dropping.
            let _ = unsafe { (driver.mem_address_free)(address, self.bytes) };
        }
    }
}

/// How a physical allocation is shared with other processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleType {
    /// A 64-byte fabric handle, importable by processes on other hosts of the
    /// same NVLink fabric (multi-node NVLink with IMEX).
    Fabric,
    /// A POSIX file descriptor, importable only by processes on this host
    /// after it is passed over a Unix socket.
    Descriptor,
}

impl HandleType {
    pub(crate) fn raw(self) -> sys::CUmemAllocationHandleType {
        match self {
            Self::Fabric => sys::CU_MEM_HANDLE_TYPE_FABRIC,
            Self::Descriptor => sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        }
    }

    /// The handle type exportable allocations on `device` use: fabric if the
    /// driver can create a fabric-exportable allocation there, otherwise a
    /// file descriptor.
    ///
    /// The probe creates and releases one granularity-sized allocation, since
    /// device attributes alone do not establish that fabric export works (it
    /// also needs an IMEX channel). The result is cached per device.
    pub fn probe(device: DeviceId) -> Result<Self> {
        static PROBED: Mutex<BTreeMap<i32, HandleType>> = Mutex::new(BTreeMap::new());

        let mut probed = lock(&PROBED);
        if let Some(handle_type) = probed.get(&device.0) {
            return Ok(*handle_type);
        }

        let _guard = DeviceGuard::new(device)?;
        let handle_type = if fabric_usable(device)? {
            Self::Fabric
        } else {
            Self::Descriptor
        };
        probed.insert(device.0, handle_type);
        Ok(handle_type)
    }

    /// The minimum size and alignment of allocations of this type on `device`.
    pub fn granularity(self, device: DeviceId) -> Result<usize> {
        let driver = driver()?;
        let properties = sys::CUmemAllocationProp::device(device.handle()?, self.raw());
        let mut granularity = 0;
        driver.check(
            // SAFETY: the driver reads the local `properties` and writes one size_t
            // to the local `granularity`.
            unsafe {
                (driver.mem_get_allocation_granularity)(
                    &mut granularity,
                    &properties,
                    sys::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            },
            "cuMemGetAllocationGranularity",
        )?;
        if granularity == 0 {
            return Err(Error::invalid(format!(
                "{device} reports no allocation granularity for {self:?} handles"
            )));
        }
        Ok(granularity)
    }
}

/// Whether a CUDA driver status from a fabric-handle probe means the device or
/// driver permanently lacks fabric handle support (as opposed to a transient
/// failure such as `CUDA_ERROR_OUT_OF_MEMORY`).
fn is_fabric_unsupported_status(status: sys::CUresult) -> bool {
    matches!(
        status,
        sys::CUDA_ERROR_NOT_SUPPORTED | sys::CUDA_ERROR_INVALID_VALUE
    )
}

fn is_fabric_unsupported_error(error: &Error) -> bool {
    matches!(
        error,
        Error::Driver { code, .. }
            if u32::try_from(*code).is_ok_and(is_fabric_unsupported_status)
    )
}

/// Attempts a fabric-exportable allocation in the current context.
///
/// Returns `Ok(false)` only when the driver reports permanent lack of support
/// (`CUDA_ERROR_NOT_SUPPORTED` / `CUDA_ERROR_INVALID_VALUE`). Transient errors
/// such as `CUDA_ERROR_OUT_OF_MEMORY` propagate as `Err` so [`HandleType::probe`]
/// does not permanently cache [`HandleType::Descriptor`] on a fabric-capable GPU.
fn fabric_usable(device: DeviceId) -> Result<bool> {
    let granularity = match HandleType::Fabric.granularity(device) {
        Ok(granularity) => granularity,
        Err(error) if is_fabric_unsupported_error(&error) => return Ok(false),
        Err(error) => return Err(error),
    };
    let driver = driver()?;
    let properties =
        sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_FABRIC);
    let mut handle = 0;

    // SAFETY: the driver reads the properties and writes one handle.
    let status = unsafe { (driver.mem_create)(&mut handle, granularity, &properties, 0) };
    if status != sys::CUDA_SUCCESS {
        if is_fabric_unsupported_status(status) {
            return Ok(false);
        }
        driver.check(status, "cuMemCreate")?;
    }
    // SAFETY: `cuMemCreate` created a fresh unmapped probe allocation owned solely here.
    let owned = unsafe { OwnedAllocationHandle::from_raw(handle) };
    driver.check(
        // SAFETY: transfers ownership of the unmapped probe allocation to `cuMemRelease`.
        unsafe { (driver.mem_release)(owned.into_raw()) },
        "cuMemRelease",
    )?;
    Ok(true)
}

/// What the devices granted access to a mapping may do with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    /// Reads only: a kernel that writes the mapping fails its context with
    /// an illegal address and leaves the bytes unchanged.
    ReadOnly,
    ReadWrite,
}

impl Protection {
    pub(crate) fn flags(self) -> sys::CUmemAccess_flags {
        match self {
            Self::ReadOnly => sys::CU_MEM_ACCESS_FLAGS_PROT_READ,
            Self::ReadWrite => sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        }
    }
}

/// An exported allocation handle, owned by the holder.
#[derive(Debug)]
pub enum ShareableHandle {
    Fabric([u8; 64]),
    /// Closing the descriptor does not affect allocations or mappings already
    /// made from it.
    Descriptor(OwnedFd),
}

impl ShareableHandle {
    pub fn handle_type(&self) -> HandleType {
        match self {
            Self::Fabric(_) => HandleType::Fabric,
            Self::Descriptor(_) => HandleType::Descriptor,
        }
    }

    /// Exports one reference of `handle`, a `CUmemGenericAllocationHandle`.
    pub(crate) fn export(handle: u64, handle_type: HandleType) -> Result<Self> {
        let driver = driver()?;
        match handle_type {
            HandleType::Fabric => {
                let mut bytes = [0_u8; 64];
                driver.check(
                    // SAFETY: a fabric handle is a 64-byte CUmemFabricHandle, which
                    // the driver writes to the local `bytes`.
                    unsafe {
                        (driver.mem_export_to_shareable_handle)(
                            bytes.as_mut_ptr().cast(),
                            handle,
                            sys::CU_MEM_HANDLE_TYPE_FABRIC,
                            0,
                        )
                    },
                    "cuMemExportToShareableHandle",
                )?;
                Ok(Self::Fabric(bytes))
            }
            HandleType::Descriptor => {
                let mut fd: i32 = -1;
                driver.check(
                    // SAFETY: a POSIX handle is written as one int, to the local `fd`.
                    unsafe {
                        (driver.mem_export_to_shareable_handle)(
                            (&raw mut fd).cast(),
                            handle,
                            sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                            0,
                        )
                    },
                    "cuMemExportToShareableHandle",
                )?;
                // SAFETY: the driver returned a new descriptor owned by us.
                Ok(Self::Descriptor(unsafe { OwnedFd::from_raw_fd(fd) }))
            }
        }
    }

    /// Imports a new reference to the exported physical allocation.
    pub(super) fn import(&self) -> Result<OwnedAllocationHandle> {
        match self {
            Self::Fabric(bytes) => {
                let driver = driver()?;
                let mut handle = 0;
                driver.check(
                    // SAFETY: the driver reads the 64 handle bytes, live for the call, through the
                    // pointer and writes one handle to the local `handle`.
                    unsafe {
                        (driver.mem_import_from_shareable_handle)(
                            &mut handle,
                            bytes.as_ptr().cast_mut().cast(),
                            sys::CU_MEM_HANDLE_TYPE_FABRIC,
                        )
                    },
                    "cuMemImportFromShareableHandle",
                )?;
                // SAFETY: `cuMemImportFromShareableHandle` returned a fresh owned reference.
                Ok(unsafe { OwnedAllocationHandle::from_raw(handle) })
            }
            Self::Descriptor(fd) => import_descriptor(fd.as_fd()),
        }
    }
}

/// Imports a new reference to the physical allocation `descriptor` exports, a POSIX descriptor
/// the caller keeps: the driver reads the descriptor during the call and keeps nothing of it, so
/// a descriptor a Storage Server lent is imported as it is, without a duplicate.
pub(super) fn import_descriptor(descriptor: BorrowedFd<'_>) -> Result<OwnedAllocationHandle> {
    let driver = driver()?;
    let mut handle = 0;
    driver.check(
        // SAFETY: the descriptor is open for the call and travels by value in the pointer
        // argument; the driver writes one handle to the local `handle`.
        unsafe {
            (driver.mem_import_from_shareable_handle)(
                &mut handle,
                descriptor.as_raw_fd() as isize as *mut c_void,
                sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            )
        },
        "cuMemImportFromShareableHandle",
    )?;
    // SAFETY: `cuMemImportFromShareableHandle` returned a fresh owned reference.
    Ok(unsafe { OwnedAllocationHandle::from_raw(handle) })
}

/// A reserved virtual address range, the segments mapped into it and the
/// physical allocation references that back them.
///
/// Dropping the range (including a partially built one) queues teardown to
/// the reclaimer: unmap each segment, free the address range, release each
/// handle. Teardown issues no synchronization; see [`crate::reclaim`].
pub(crate) struct VirtualRange {
    context: PrimaryContext,
    address: u64,
    reserved: usize,
    mapped: Vec<(u64, usize)>,
    handles: Vec<u64>,
    /// Bytes of [`CREATED`] accounted to `context.device()` whose creating
    /// handles are owned by this range; decremented in the reclaimer closure
    /// after `cuMemRelease` runs so [`created_bytes`] stays aligned with NVML.
    created_bytes: usize,
}

impl VirtualRange {
    /// An empty range. Construction methods run with `context` current.
    pub(crate) fn new(context: PrimaryContext) -> Self {
        Self {
            context,
            address: 0,
            reserved: 0,
            mapped: Vec::new(),
            handles: Vec::new(),
            created_bytes: 0,
        }
    }

    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    /// Creates a physical allocation owned by this range and returns its handle.
    pub(crate) fn create(
        &mut self,
        bytes: usize,
        properties: &sys::CUmemAllocationProp,
    ) -> Result<u64> {
        let driver = driver()?;
        let mut handle = 0;
        driver.check(
            // SAFETY: the driver reads the borrowed properties and writes one handle
            // to the local `handle`.
            unsafe { (driver.mem_create)(&mut handle, bytes, properties, 0) },
            "cuMemCreate",
        )?;
        self.handles.push(handle);
        Ok(handle)
    }

    /// Takes ownership of one reference to a physical allocation.
    pub(crate) fn adopt(&mut self, handle: u64) {
        self.handles.push(handle);
    }

    /// Takes ownership of an [`OwnedAllocationHandle`] and returns its raw handle value for
    /// mapping within this range.
    pub(crate) fn adopt_owned(&mut self, handle: OwnedAllocationHandle) -> u64 {
        let raw = handle.into_raw();
        self.handles.push(raw);
        raw
    }

    /// Transfers responsibility for decrementing `bytes` from [`CREATED`] when
    /// this range releases its handles (does not increment [`CREATED`]).
    pub(crate) fn track_created(&mut self, bytes: usize) {
        self.created_bytes = self.created_bytes.saturating_add(bytes);
    }

    pub(crate) fn reserve(&mut self, bytes: usize, alignment: usize) -> Result<()> {
        let address = reserve_addresses(driver()?, bytes, alignment)?;
        self.address = address;
        self.reserved = bytes;
        Ok(())
    }

    /// Maps the whole of `handle` (`bytes` long) at `offset` into the range.
    pub(crate) fn map(&mut self, offset: usize, bytes: usize, handle: u64) -> Result<()> {
        let driver = driver()?;
        let address = self.address + offset as u64;
        driver.check(
            // SAFETY: the target lies inside the reserved range, unmapped so far.
            unsafe { (driver.mem_map)(address, bytes, 0, handle, 0) },
            "cuMemMap",
        )?;
        self.mapped.push((address, bytes));
        Ok(())
    }

    /// Records a mapped segment whose handle is released elsewhere (e.g. shared across multiple
    /// mapped sub-ranges of one physical allocation) for deferred unmap when this range drops.
    pub(crate) fn defer_unmap(&mut self, address: u64, bytes: usize) {
        self.mapped.push((address, bytes));
    }

    /// Records a mapped segment and its backing handle for deferred teardown when this range drops.
    pub(crate) fn defer_segment(&mut self, address: u64, bytes: usize, handle: u64) {
        self.mapped.push((address, bytes));
        self.handles.push(handle);
    }

    /// Replaces every mapped segment in this range with new references retained from `source`
    /// (whose base address is `source_base`), preserving this range's virtual address and granting
    /// `protection` to `access`. Runs with the range's context current.
    pub(crate) fn remap_from(
        &mut self,
        source: &Self,
        source_base: u64,
        access: &[DeviceId],
        protection: Protection,
    ) -> Result<()> {
        let driver = driver()?;

        // Acquire every reference before changing a live mapping. The temporary
        // range releases acquired references if the driver rejects an import.
        let mut incoming = Self::new(self.context.clone());
        let mut segments = Vec::with_capacity(source.mapped.len());
        for &(address, bytes) in &source.mapped {
            let mut handle = 0;
            driver.check(
                // SAFETY: source owns a live mapping beginning at address.
                unsafe {
                    (driver.mem_retain_allocation_handle)(&mut handle, address as *mut c_void)
                },
                "cuMemRetainAllocationHandle",
            )?;
            incoming.adopt(handle);
            segments.push(((address - source_base) as usize, bytes, handle));
        }
        while let Some(&(address, bytes)) = self.mapped.last() {
            driver.check(
                // SAFETY: this range owns the mapping and all users drained it.
                unsafe { (driver.mem_unmap)(address, bytes) },
                "cuMemUnmap",
            )?;
            self.mapped.pop();
        }
        // Old references can retire asynchronously after the aliases vanished.
        std::mem::swap(&mut self.handles, &mut incoming.handles);
        for (offset, bytes, handle) in segments {
            self.map(offset, bytes, handle)?;
        }
        self.grant(access, protection)
    }

    /// Grants `protection` over the whole range to each device. A grant
    /// over a mapped range changes its access in place, at an unchanged
    /// address.
    pub(crate) fn grant(&self, devices: &[DeviceId], protection: Protection) -> Result<()> {
        let descriptors = devices
            .iter()
            .map(|device| {
                Ok(sys::CUmemAccessDesc::device(
                    device.handle()?,
                    protection.flags(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        let driver = driver()?;
        // SAFETY: the range is fully mapped; the descriptors are live.
        driver.check(
            unsafe {
                (driver.mem_set_access)(
                    self.address,
                    self.reserved,
                    descriptors.as_ptr(),
                    descriptors.len(),
                )
            },
            "cuMemSetAccess",
        )
    }
}

impl Drop for VirtualRange {
    fn drop(&mut self) {
        let context = self.context.clone();
        let device = context.device();
        let (address, reserved) = (self.address, self.reserved);
        let mapped = std::mem::take(&mut self.mapped);
        let handles = std::mem::take(&mut self.handles);
        let created_bytes = std::mem::take(&mut self.created_bytes);
        if (address == 0 && handles.is_empty() && created_bytes == 0) || reclaim::discarding() {
            return;
        }
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            in_context(context.raw(), |driver| {
                // Every step runs even after a failure so that as much as
                // possible is released; the first failure is reported. Stop
                // immediately if the process began context reset for exit.
                let mut result = Ok(());
                for (segment, bytes) in mapped {
                    if reclaim::discarding() {
                        return result;
                    }
                    // SAFETY: each segment was mapped by this range.
                    let status = unsafe { (driver.mem_unmap)(segment, bytes) };
                    result = result.and(driver.check(status, "cuMemUnmap"));
                }
                if address != 0 {
                    if reclaim::discarding() {
                        return result;
                    }
                    // SAFETY: the range was reserved by this owner.
                    let status = unsafe { (driver.mem_address_free)(address, reserved) };
                    result = result.and(driver.check(status, "cuMemAddressFree"));
                }
                for handle in handles {
                    if reclaim::discarding() {
                        return result;
                    }
                    // SAFETY: each handle is one reference owned by this range.
                    let status = unsafe { (driver.mem_release)(handle) };
                    result = result.and(driver.check(status, "cuMemRelease"));
                }
                // Decrement `CREATED` only after `cuMemRelease` has executed on
                // the reclaimer thread, preventing drift against NVML accounting.
                if created_bytes > 0 {
                    count_created(device, created_bytes, false);
                }
                result
            })
        });
    }
}

/// A reserved virtual range whose segments are physical allocations of
/// their own, each mapped, released and mapped again at its own place:
/// storage whose parts are given back while every address stays valid, as a
/// KV cache that shrinks for a standby engine and grows back after.
///
/// Each segment a mapping creates exports a POSIX descriptor, which a
/// Storage Server retains, and another process maps the same segment from
/// it. The mapping keeps the creating handle while the segment stays
/// mapped, so that the segment's fabric handle, which only its creator
/// exports, imports on another host of the NVLink fabric
/// ([`Self::fabric_handle`]); NVML attributes the segment to this process
/// meanwhile ([`created_bytes`]). Dropping the mapping queues the teardown
/// of its mapped segments, its creating handles and the range to the
/// reclaimer.
pub struct SegmentedMapping {
    device: DeviceId,
    address: u64,
    bytes: usize,
    /// The devices granted access, `device` first.
    access: Vec<DeviceId>,
    /// The protection a segment is mapped with unless it states its own.
    protection: Protection,
    /// Each segment's offset and length, its refcounted physical handle while mapped (shared when
    /// multiple segments map sub-ranges of one exported allocation), and the protection it is
    /// mapped with. A mapped segment's length is the bytes mapped at its offset, which a segment
    /// created within its reserved length ([`Self::create_within`]) holds fewer of.
    segments: Vec<(usize, usize, Option<Arc<OwnedAllocationHandle>>, Protection)>,
    /// Each segment's reserved length: what an unmapped segment's length returns to.
    reserved: Vec<usize>,
    /// Each segment's creating handle while this mapping created it and
    /// keeps it mapped, with the fabric handle it exports when it has one.
    created: Vec<Option<Arc<PhysicalAllocation>>>,
    // Declared last so that the fields above stay valid until teardown.
    range: VirtualRange,
}

/// The creating handle of a physical allocation (`cuMemCreate`), held apart
/// from every virtual mapping and from every CUDA context.
///
/// Only the creator exports a fabric handle of an allocation, and that handle
/// imports on another host of the NVLink fabric only while the creating handle
/// lives: releasing it, or the creator's exit, makes every later import fail
/// although the storage lives on through its POSIX descriptor. Holding the
/// creating handle keeps the fabric export importable while addresses are
/// remapped, or while another process (a Storage Server) retains the storage.
///
/// The value holds no primary context: the driver keeps the allocation, and
/// its fabric export importable, while the creator's contexts are released,
/// and NVML then lists the creator on no GPU. While the creator holds a
/// context on the allocation's GPU, NVML counts the allocation among the
/// creator's device storage ([`created_bytes`]).
///
/// Dropping queues `cuMemRelease`, which needs no current context, to the
/// [`crate::reclaim`]er; [`Self::release`] releases it at once.
pub struct PhysicalAllocation {
    device: DeviceId,
    /// The creating handle; `None` once taken into a batched teardown
    /// ([`Self::take_created`]).
    handle: Option<u64>,
    /// The allocation's length, counted in [`CREATED`] while the handle is
    /// held.
    bytes: usize,
    fabric: Option<[u8; 64]>,
}

impl PhysicalAllocation {
    /// The size unit of storage [`Self::create`] makes on `device`: a length
    /// that is a multiple of it exports a POSIX descriptor and, where the
    /// device makes fabric-exportable storage ([`HandleType::probe`]), a
    /// fabric handle.
    ///
    /// # Errors
    ///
    /// Fails when the driver reports no granularity.
    pub fn granularity(device: DeviceId) -> Result<usize> {
        let descriptor = HandleType::Descriptor.granularity(device)?;
        let probed = HandleType::probe(device)?.granularity(device)?;
        // Both are powers of two, so the larger is a multiple of the other.
        Ok(descriptor.max(probed))
    }

    /// Creates `bytes` of device storage on `device`, unmapped, and returns
    /// its creating handle with its POSIX descriptor, which another process
    /// maps and a Storage Server retains. The storage is fabric-exportable
    /// where the device makes such storage and `bytes` is a multiple of its
    /// fabric granularity ([`Self::fabric_handle`]). The device's primary
    /// context is current for the creation alone and retained by nothing
    /// after it.
    ///
    /// # Errors
    ///
    /// Fails when `bytes` is not a positive multiple of the descriptor
    /// granularity, or the driver refuses.
    pub fn create(device: DeviceId, bytes: usize) -> Result<(Self, OwnedFd)> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "created storage of {bytes} bytes is not a positive multiple of the \
                 {granularity}-byte granularity"
            )));
        }
        let fabric = HandleType::probe(device)? == HandleType::Fabric
            && bytes.is_multiple_of(HandleType::Fabric.granularity(device)?);
        let mut handle_types = sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        if fabric {
            handle_types |= sys::CU_MEM_HANDLE_TYPE_FABRIC;
        }
        let properties = sys::CUmemAllocationProp::device(device.handle()?, handle_types);

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let mut handle = 0;
        driver.check(
            // SAFETY: the driver reads the borrowed properties and writes one
            // handle to the local `handle`.
            unsafe { (driver.mem_create)(&mut handle, bytes, &properties, 0) },
            "cuMemCreate",
        )?;
        count_created(device, bytes, true);
        // From here on dropping `created` releases the handle, on every error
        // path as well.
        let mut created = Self {
            device,
            handle: Some(handle),
            bytes,
            fabric: None,
        };

        let ShareableHandle::Descriptor(descriptor) =
            ShareableHandle::export(handle, HandleType::Descriptor)?
        else {
            return Err(Error::invalid(
                "a descriptor export returned a fabric handle",
            ));
        };
        if fabric
            && let ShareableHandle::Fabric(exported) =
                ShareableHandle::export(handle, HandleType::Fabric)?
        {
            created.fabric = Some(exported);
        }
        Ok((created, descriptor))
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// The allocation's length in bytes.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the allocation holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The fabric handle the allocation exported, when it is
    /// fabric-exportable: another host of the NVLink fabric imports it while
    /// this value lives.
    pub fn fabric_handle(&self) -> Option<[u8; 64]> {
        self.fabric
    }

    /// Releases the creating handle on the calling thread (`cuMemRelease`)
    /// rather than queueing it to the [`crate::reclaim`]er as a drop does:
    /// once this returns, the allocation's physical storage has left the
    /// device unless another handle, mapping or descriptor of it still lives
    /// elsewhere. The calling thread must not be capturing a CUDA graph in
    /// global mode.
    ///
    /// # Errors
    ///
    /// Fails when the driver refuses the release; the handle is given up
    /// either way.
    pub fn release(mut self) -> Result<()> {
        let (handle, bytes) = self.take_created();
        let Some(handle) = handle else {
            return Ok(());
        };
        let driver = driver()?;
        // SAFETY: the creating handle is this value's own reference, taken out
        // above so that the drop releases nothing more; `cuMemRelease` needs no
        // current context.
        let released = driver.check(unsafe { (driver.mem_release)(handle) }, "cuMemRelease");
        // As in the drop, the count follows the release attempt so that it
        // stays aligned with NVML.
        count_created(self.device, bytes, false);
        released
    }

    /// Takes the creating handle and its [`CREATED`] byte count out of this
    /// allocation so the caller can release it synchronously or fold it into a
    /// batched range teardown without queueing a separate reclaimer job.
    fn take_created(&mut self) -> (Option<u64>, usize) {
        let handle = self.handle.take();
        let bytes = if handle.is_some() { self.bytes } else { 0 };
        (handle, bytes)
    }
}

impl Drop for PhysicalAllocation {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        if reclaim::discarding() {
            return;
        }
        let (device, bytes) = (self.device, self.bytes);
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver()?;
            // SAFETY: the creating handle is this value's own reference,
            // released once; `cuMemRelease` needs no current context.
            let released = driver.check(unsafe { (driver.mem_release)(handle) }, "cuMemRelease");
            // As in `VirtualRange`'s teardown, the count follows the release
            // attempt so that it stays aligned with NVML.
            count_created(device, bytes, false);
            released
        });
    }
}

/// The bytes of segments this process created and keeps the creating
/// handles of, by device ordinal: NVML attributes them to this process
/// although a Storage Server retains them.
static CREATED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// The bytes of segments this process created on `device` and keeps the
/// creating handles of ([`SegmentedMapping::create`]), which NVML counts
/// among the process's device storage although a Storage Server retains
/// them: what this process holds of its own is NVML's figure less these.
pub fn created_bytes(device: DeviceId) -> u64 {
    lock(&CREATED).get(&device.0).copied().unwrap_or(0)
}

/// Counts `bytes` more (or, with `held` false, fewer) created bytes on
/// `device`.
pub(crate) fn count_created(device: DeviceId, bytes: usize, held: bool) {
    let mut created = lock(&CREATED);
    let entry = created.entry(device.0).or_default();
    *entry = if held {
        entry.saturating_add(bytes as u64)
    } else {
        entry.saturating_sub(bytes as u64)
    };
}

impl SegmentedMapping {
    /// Reserves a range of segments of `lengths` bytes, back to back, each
    /// a multiple of the descriptor handles' granularity on `device`, which
    /// `device` and every device of `access` address once mapped. No
    /// segment is mapped yet.
    ///
    /// # Errors
    ///
    /// Fails when a length is not a positive multiple of the granularity or
    /// the range cannot be reserved.
    pub fn reserve(device: DeviceId, lengths: &[usize], access: &[DeviceId]) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        if lengths.is_empty()
            || lengths
                .iter()
                .any(|bytes| *bytes == 0 || !bytes.is_multiple_of(granularity))
        {
            return Err(Error::invalid(format!(
                "segments must be positive multiples of the {granularity}-byte granularity"
            )));
        }
        let mut segments = Vec::with_capacity(lengths.len());
        let mut total = 0_usize;
        for bytes in lengths {
            segments.push((total, *bytes, None, Protection::ReadWrite));
            total = total
                .checked_add(*bytes)
                .ok_or_else(|| Error::invalid("the segmented range's size overflows"))?;
        }
        let mut devices = vec![device];
        devices.extend(access.iter().filter(|peer| **peer != device));
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context.clone());
        range.reserve(total, granularity)?;
        Ok(Self {
            device,
            address: range.address(),
            bytes: total,
            access: devices,
            protection: Protection::ReadWrite,
            created: segments.iter().map(|_| None).collect(),
            reserved: lengths.to_vec(),
            segments,
            range,
        })
    }

    /// The device address of byte 0.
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

    /// The segments' count.
    pub fn segments(&self) -> usize {
        self.segments.len()
    }

    /// Whether segment `index` is mapped.
    pub fn is_mapped(&self, index: usize) -> bool {
        self.segments
            .get(index)
            .is_some_and(|(_, _, handle, _)| handle.is_some())
    }

    /// Creates the physical storage of segment `index`, maps it with the
    /// mapping's protection, and returns its POSIX descriptor for a Storage
    /// Server to retain. The segment is mapped from the descriptor, as
    /// another process maps it. The creating handle stays with the mapping
    /// until the segment is released ([`Self::release`]): where the device
    /// creates fabric-exportable storage of the segment's length, the
    /// segment exports a fabric handle ([`Self::fabric_handle`]), which
    /// imports only while its creator holds it. NVML attributes the storage
    /// to this process meanwhile, and [`created_bytes`] counts it.
    ///
    /// # Errors
    ///
    /// Fails when the segment is mapped already or the driver refuses.
    pub fn create(&mut self, index: usize) -> Result<OwnedFd> {
        let (_, bytes) = self.unmapped(index)?;
        // A failed import drops `created`, which releases the storage.
        let (created, descriptor) = PhysicalAllocation::create(self.device, bytes)?;
        self.import(index, &descriptor)?;
        self.created[index] = Some(Arc::new(created));
        Ok(descriptor)
    }

    /// Creates physical storage of `bytes` and maps it at the start of segment `index`, whose
    /// reserved length holds at least that many: storage of this process alone, which no
    /// Storage Server retains, sized when it is needed within addresses reserved for the most
    /// it may take. The rest of the segment's addresses stay unmapped. Releasing the segment
    /// ([`Self::release`]) unmaps and frees what was created, and the segment may then be
    /// created again at another size.
    ///
    /// # Errors
    ///
    /// Fails when the segment is mapped already, `bytes` is no positive multiple of the
    /// granularity or exceeds the segment's reserved length, or the driver refuses.
    pub fn create_within(&mut self, index: usize, bytes: usize) -> Result<()> {
        let (_, length) = self.unmapped(index)?;
        // What a created allocation's size is a multiple of (`PhysicalAllocation::create`).
        let granularity = PhysicalAllocation::granularity(self.device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) || bytes > length {
            return Err(Error::invalid(format!(
                "segment {index} of {length} bytes cannot hold a part of {bytes} bytes in \
                 multiples of the {granularity}-byte granularity"
            )));
        }

        // The segment is mapped over `bytes` from here on; a failed creation restores its length.
        self.segments[index].1 = bytes;
        let created = self.create(index);
        if created.is_err() {
            self.segments[index].1 = length;
        }
        // No other process maps the storage, so its descriptor is not kept.
        created.map(drop)
    }

    /// The fabric handle of segment `index`, when this mapping created it,
    /// keeps it mapped and the device made it fabric-exportable: another
    /// host of the NVLink fabric imports it while this process holds it.
    pub fn fabric_handle(&self, index: usize) -> Option<[u8; 64]> {
        self.created
            .get(index)
            .and_then(|created| created.as_ref())
            .and_then(|created| created.fabric)
    }

    /// Borrow ownership of an allocation this mapping created. The owner can
    /// outlive this mapping and keeps existing fabric exports importable.
    pub fn allocation(&self, index: usize) -> Option<Arc<PhysicalAllocation>> {
        self.created.get(index).and_then(Clone::clone)
    }

    /// Maps segment `index` from the POSIX descriptor of a physical
    /// allocation of its length, as another process created it, with the
    /// mapping's protection.
    ///
    /// # Errors
    ///
    /// Fails when the segment is mapped already or the driver refuses.
    pub fn import(&mut self, index: usize, descriptor: &OwnedFd) -> Result<()> {
        self.import_protected(index, descriptor, self.protection)
    }

    /// Maps every segment of `imports`, each `(index, descriptor)` of a physical allocation of
    /// its length that another process created, with the mapping's protection.
    ///
    /// # Errors
    ///
    /// Fails when a segment does not exist or is mapped already, before anything is mapped, or
    /// when the driver refuses; the segments mapped before a refusal stay mapped, with their
    /// access granted.
    pub fn import_many(&mut self, imports: &[(usize, &OwnedFd)]) -> Result<()> {
        let mut placed = Vec::with_capacity(imports.len());
        for &(index, descriptor) in imports {
            let (offset, bytes) = self.unmapped(index)?;
            placed.push((index, offset, bytes, descriptor));
        }
        if placed.is_empty() {
            return Ok(());
        }
        // Runs are found in address order, whatever order the caller named the segments in.
        placed.sort_by_key(|&(_, offset, _, _)| offset);

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let protection = self.protection;

        // Import shareable descriptors in parallel when mapping large segmented pools so driver
        // handle import scales across host CPUs before mapping into the reserved VA range. Each
        // imported handle is owned by `OwnedAllocationHandle`, so any unconsumed handle releases
        // itself on drop if an earlier segment fails or a worker panics.
        let imported: Vec<Result<OwnedAllocationHandle>> = if placed.len() >= 128 {
            let workers = placed.len().min(4);
            let chunk = placed.len().div_ceil(workers);
            let device = self.device;
            std::thread::scope(|scope| {
                let handles: Vec<_> = placed
                    .chunks(chunk)
                    .map(|slice| {
                        scope.spawn(move || -> Vec<Result<OwnedAllocationHandle>> {
                            let ctx = match PrimaryContext::retain(device) {
                                Ok(ctx) => ctx,
                                Err(err) => {
                                    return (0..slice.len())
                                        .map(|_| Err(Error::invalid(err.to_string())))
                                        .collect();
                                }
                            };
                            let _entered = match ctx.enter() {
                                Ok(guard) => guard,
                                Err(err) => {
                                    return (0..slice.len())
                                        .map(|_| Err(Error::invalid(err.to_string())))
                                        .collect();
                                }
                            };
                            slice
                                .iter()
                                .map(|&(_, _, _, descriptor)| import_descriptor(descriptor.as_fd()))
                                .collect()
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(placed.len());
                for handle in handles {
                    match handle.join() {
                        Ok(part) => out.extend(part),
                        Err(_) => out.push(Err(Error::invalid(
                            "a VMM descriptor import thread panicked",
                        ))),
                    }
                }
                out
            })
        } else {
            placed
                .iter()
                .map(|&(_, _, _, descriptor)| import_descriptor(descriptor.as_fd()))
                .collect()
        };

        let mut mapped: Vec<(usize, usize)> = Vec::with_capacity(placed.len());
        let mut result = Ok(());
        for (&(index, offset, bytes, _), handle) in placed.iter().zip(imported) {
            let handle = match handle {
                Ok(owned) => owned,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            };
            let address = self.address + offset as u64;
            let map = driver.check(
                // SAFETY: the target lies inside the reserved range, unmapped; CUDA requires
                // `offset == 0` in `cuMemMap`.
                unsafe { (driver.mem_map)(address, bytes, 0, handle.raw(), 0) },
                "cuMemMap",
            );
            if let Err(error) = map {
                // `handle` drops here and releases the imported allocation handle automatically.
                result = Err(error);
                break;
            }
            self.segments[index].2 = Some(Arc::new(handle));
            self.segments[index].3 = protection;
            crate::trace::map(crate::trace::Range::Address(address));
            mapped.push((offset, bytes));
        }

        // One grant per run of mapped segments that lie back to back.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (offset, bytes) in mapped {
            match runs.last_mut() {
                Some((start, length)) if *start + *length == offset => *length += bytes,
                _ => runs.push((offset, bytes)),
            }
        }
        for (offset, bytes) in runs {
            let granted = self.grant(offset, bytes, protection);
            result = result.and(granted);
        }
        result
    }

    /// Replace this range's backing at unchanged addresses.
    ///
    /// Each allocation is its byte extent and exported descriptor. Their
    /// total must equal this range's size; segment boundaries may differ.
    /// No device operation may address this range during the call. The caller
    /// keeps any creating handles needed by remote fabric exports alive.
    ///
    /// # Errors
    ///
    /// Fails before unmapping for incompatible allocation extents.
    /// A driver failure during remapping leaves the range unusable; the
    /// caller must terminate its execution rather than replay its graphs.
    pub fn remap(
        &mut self,
        allocations: &[(usize, &OwnedFd)],
        protection: Protection,
    ) -> Result<()> {
        let granularity = HandleType::Descriptor.granularity(self.device)?;
        let mut extent = 0_usize;
        let mut segments = Vec::with_capacity(allocations.len());
        for &(bytes, _) in allocations {
            if bytes == 0 || !bytes.is_multiple_of(granularity) {
                return Err(Error::invalid(
                    "remapped allocations must be multiples of the allocation granularity",
                ));
            }
            segments.push((extent, bytes, None, protection));
            extent = extent
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("remapped extent overflows"))?;
        }
        if extent != self.bytes {
            return Err(Error::invalid("remapping requires the same byte extent"));
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        for index in 0..self.segments.len() {
            self.release(index)?;
        }
        self.reserved = segments.iter().map(|&(_, bytes, _, _)| bytes).collect();
        self.segments = segments;
        self.created = self.segments.iter().map(|_| None).collect();
        self.protection = protection;
        for (index, &(_, descriptor)) in allocations.iter().enumerate() {
            self.import_protected(index, descriptor, protection)?;
        }
        Ok(())
    }

    /// Maps segment `index` from the POSIX descriptor of a physical
    /// allocation of its length with `protection`, which the segment keeps
    /// through later changes of the mapping's protection: a segment another process
    /// writes is mapped read-only, so a fault here cannot corrupt it.
    ///
    /// # Errors
    ///
    /// Fails when the segment is mapped already or the driver refuses.
    pub fn import_protected(
        &mut self,
        index: usize,
        descriptor: &OwnedFd,
        protection: Protection,
    ) -> Result<()> {
        let (offset, bytes) = self.unmapped(index)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let handle = import_descriptor(descriptor.as_fd())?;
        self.segments[index].3 = protection;
        self.map(index, offset, bytes, handle)
    }

    /// Unmaps segment `index` and releases this process's mapped reference to
    /// its storage; the caller has drained every device access to it. The
    /// creating handle of a segment this mapping created ([`Self::create`]) is
    /// released directly when no other owner holds a fabric export clone (and
    /// goes to the reclaimer otherwise), so the physical allocation is freed
    /// once no other process maps it and no Storage Server holds its
    /// descriptor. A segment that is not mapped is left as it is.
    ///
    /// # Errors
    ///
    /// Fails when the driver refuses.
    pub fn release(&mut self, index: usize) -> Result<()> {
        self.release_many(&[index])
    }

    /// Unmaps every mapped segment in `indices` in one context entry and
    /// releases its mapped handle and any unshared creating handle directly.
    ///
    /// # Errors
    ///
    /// Fails if any index is out of range or the driver refuses.
    pub fn release_many(&mut self, indices: &[usize]) -> Result<()> {
        let mut has_mapped = false;
        for &index in indices {
            let Some((_, _, handle, _)) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if handle.is_some() {
                has_mapped = true;
            }
        }
        if !has_mapped {
            return Ok(());
        }

        // Retain and enter the context BEFORE mutating `self.segments` so a context or driver
        // failure leaves every segment intact instead of dropping handles while VAs stay mapped.
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut to_release = Vec::with_capacity(indices.len());
        for &index in indices {
            let (offset, bytes, handle, _) = &mut self.segments[index];
            let Some(handle) = handle.take() else {
                continue;
            };
            let address = self.address + *offset as u64;
            let mapped = *bytes;
            // Unmapped, the segment holds its reserved length again.
            *bytes = self.reserved[index];
            let created = self.created[index].take();
            to_release.push((address, mapped, handle, created));
        }

        let mut result = Ok(());
        for (address, bytes, handle, created) in to_release {
            // SAFETY: the segment was mapped by this mapping.
            let unmapped =
                driver.check(unsafe { (driver.mem_unmap)(address, bytes) }, "cuMemUnmap");
            if unmapped.is_ok() {
                crate::trace::release(crate::trace::Range::Address(address));
                crate::trace::unmap(crate::trace::Range::Address(address));
            }
            result = result.and(unmapped);
            if let Some(owned) = Arc::into_inner(handle) {
                // SAFETY: this was the last segment referencing the imported handle.
                let released = driver.check(
                    unsafe { (driver.mem_release)(owned.into_raw()) },
                    "cuMemRelease",
                );
                result = result.and(released);
            }
            if let Some(created) = created {
                // Release the creating handle synchronously when this mapping is its
                // last owner, avoiding a flood of per-segment reclaimer closures.
                if let Some(mut unique) = Arc::into_inner(created) {
                    let (creating, created_bytes) = unique.take_created();
                    if let Some(creating) = creating {
                        // SAFETY: `unique` was the sole owner of the creating handle.
                        let creating_released = driver
                            .check(unsafe { (driver.mem_release)(creating) }, "cuMemRelease");
                        if creating_released.is_ok() && created_bytes > 0 {
                            count_created(self.device, created_bytes, false);
                        }
                        result = result.and(creating_released);
                    }
                    drop(unique);
                }
            }
        }
        result
    }

    /// Changes every mapped segment's access in place, at unchanged
    /// addresses; segments mapped later take the same protection.
    ///
    /// # Errors
    ///
    /// Fails when the driver refuses.
    pub fn protect(&mut self, protection: Protection) -> Result<()> {
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        for index in 0..self.segments.len() {
            let (offset, bytes, mapped) = {
                let (offset, bytes, ref handle, _) = self.segments[index];
                (offset, bytes, handle.is_some())
            };
            if mapped {
                self.grant(offset, bytes, protection)?;
            }
            self.segments[index].3 = protection;
        }
        self.protection = protection;
        Ok(())
    }

    /// Changes segment `index`'s access protection in place (`cuMemSetAccess`) at unchanged
    /// addresses: used to switch published shared blocks to [`Protection::ReadOnly`] (V1) and
    /// restored private blocks back to [`Protection::ReadWrite`].
    ///
    /// # Errors
    ///
    /// Fails when `index` is out of range, unmapped, or the driver refuses.
    pub fn protect_segment(&mut self, index: usize, protection: Protection) -> Result<()> {
        let Some((offset, bytes, handle, _)) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if handle.is_none() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let (offset, bytes) = (*offset, *bytes);
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        self.grant(offset, bytes, protection)?;
        self.segments[index].3 = protection;
        Ok(())
    }

    /// Segment `index`'s offset and length, when it is not mapped.
    fn unmapped(&self, index: usize) -> Result<(usize, usize)> {
        match self.segments.get(index) {
            None => Err(Error::invalid(format!("segment {index} does not exist"))),
            Some((_, _, Some(_), _)) => Err(Error::invalid(format!("segment {index} is mapped"))),
            Some((offset, bytes, None, _)) => Ok((*offset, *bytes)),
        }
    }

    /// Maps `handle` at segment `index` and grants its access. Runs with the
    /// mapping's context current. On any failure nothing remains mapped and
    /// `handle` is released automatically via `OwnedAllocationHandle::drop`.
    fn map(
        &mut self,
        index: usize,
        offset: usize,
        bytes: usize,
        handle: OwnedAllocationHandle,
    ) -> Result<()> {
        let driver = driver()?;
        let address = self.address + offset as u64;
        driver.check(
            // SAFETY: the target lies inside the reserved range, unmapped.
            unsafe { (driver.mem_map)(address, bytes, 0, handle.raw(), 0) },
            "cuMemMap",
        )?;
        if let Err(error) = self.grant(offset, bytes, self.segments[index].3) {
            // Unwind the mapping before `handle` drops so no VA range stays mapped without access.
            // SAFETY: `address` was mapped for `bytes` immediately above and not yet exposed.
            let _ = unsafe { (driver.mem_unmap)(address, bytes) };
            return Err(error);
        }
        self.segments[index].2 = Some(Arc::new(handle));
        crate::trace::map(crate::trace::Range::Address(address));
        Ok(())
    }

    /// Grants `protection` over one mapped segment to every device of
    /// `access`. Runs with the mapping's context current.
    fn grant(&self, offset: usize, bytes: usize, protection: Protection) -> Result<()> {
        let descriptors = self
            .access
            .iter()
            .map(|device| {
                Ok(sys::CUmemAccessDesc::device(
                    device.handle()?,
                    protection.flags(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let driver = driver()?;
        driver.check(
            // SAFETY: the segment is mapped; the descriptors are live.
            unsafe {
                (driver.mem_set_access)(
                    self.address + offset as u64,
                    bytes,
                    descriptors.as_ptr(),
                    descriptors.len(),
                )
            },
            "cuMemSetAccess",
        )
    }
}

impl Drop for SegmentedMapping {
    fn drop(&mut self) {
        // The range's teardown unmaps and releases what is still mapped,
        // before it frees the addresses. Fold unshared creating handles into
        // the same range teardown so dropping a mapping of thousands of
        // segments queues one reclaimer job rather than thousands.
        for (index, (offset, bytes, handle, _)) in self.segments.iter_mut().enumerate() {
            if let Some(handle) = handle.take() {
                // The memory trace states the segment unmapped when its owner gives it up.
                let segment = crate::trace::Range::Address(self.address + *offset as u64);
                crate::trace::release(segment);
                crate::trace::unmap_dropped(segment);
                match Arc::into_inner(handle) {
                    Some(owned) => {
                        self.range.defer_segment(
                            self.address + *offset as u64,
                            *bytes,
                            owned.into_raw(),
                        );
                    }
                    None => {
                        self.range
                            .defer_unmap(self.address + *offset as u64, *bytes);
                    }
                }
            }
            // An allocation retained by another owner survives this mapping.
            if let Some(created) = self.created[index].take()
                && let Some(mut unique) = Arc::into_inner(created)
            {
                let (creating, created_bytes) = unique.take_created();
                if let Some(creating) = creating {
                    self.range.adopt(creating);
                }
                if created_bytes > 0 {
                    self.range.track_created(created_bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_allocation_handle_transfers_and_disarms_drop() {
        // SAFETY: zero is never passed to `cuMemRelease` on drop, and non-zero is disarmed via
        // `into_raw` before drop so no CUDA driver call occurs on a CPU-only test host.
        let empty = unsafe { OwnedAllocationHandle::from_raw(0) };
        assert_eq!(empty.raw(), 0);
        drop(empty);

        // SAFETY: synthetic sentinel disarmed via `into_raw` before drop.
        let owned = unsafe { OwnedAllocationHandle::from_raw(0xDEAD_BEEF) };
        assert_eq!(owned.raw(), 0xDEAD_BEEF);
        assert_eq!(owned.into_raw(), 0xDEAD_BEEF);
    }

    #[test]
    fn fabric_probe_distinguishes_permanent_unsupport_from_transient_oom() {
        assert!(is_fabric_unsupported_status(sys::CUDA_ERROR_NOT_SUPPORTED));
        assert!(is_fabric_unsupported_status(sys::CUDA_ERROR_INVALID_VALUE));
        assert!(!is_fabric_unsupported_status(sys::CUDA_ERROR_OUT_OF_MEMORY));
        assert!(!is_fabric_unsupported_status(
            sys::CUDA_ERROR_ILLEGAL_ADDRESS
        ));

        let oom = Error::Driver {
            call: "cuMemCreate",
            code: sys::CUDA_ERROR_OUT_OF_MEMORY as i32,
            name: "CUDA_ERROR_OUT_OF_MEMORY",
            message: "out of memory",
        };
        assert!(!is_fabric_unsupported_error(&oom));

        let unsupported = Error::Driver {
            call: "cuMemGetAllocationGranularity",
            code: sys::CUDA_ERROR_NOT_SUPPORTED as i32,
            name: "CUDA_ERROR_NOT_SUPPORTED",
            message: "operation not supported",
        };
        assert!(is_fabric_unsupported_error(&unsupported));

        let invalid = Error::Driver {
            call: "cuMemGetAllocationGranularity",
            code: sys::CUDA_ERROR_INVALID_VALUE as i32,
            name: "CUDA_ERROR_INVALID_VALUE",
            message: "invalid argument",
        };
        assert!(is_fabric_unsupported_error(&invalid));
    }
}

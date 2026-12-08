//! Virtual memory management: shareable physical allocations, their handles,
//! and mappings of other allocations into this process.

use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use crate::driver::{Driver, driver, in_context, reserve_addresses};
use crate::regions::Region;
use crate::sys::cuda as sys;
use crate::{
    DeviceGuard, DeviceId, DevicePtr, DeviceRange, Error, Lease, PrimaryContext, Quiet, ReadWrite,
    Result, lock, reclaim,
};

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
            let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
            // SAFETY: this wrapper owns one `cuMemRelease` reference exclusively, and
            // `cuMemRelease` requires no current context.
            let _ = unsafe { driver.mem_release(raw) };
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
            let _gate = crate::driver_gate::enter_driver_op("cuMemAddressFree");
            // SAFETY: this reservation was never mapped or was unmapped before dropping.
            let _ = unsafe { driver.mem_address_free(address, self.bytes) };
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

    let status = {
        let _gate = crate::driver_gate::enter_driver_op("cuMemCreate");
        // SAFETY: the driver reads the properties and writes one handle.
        unsafe { driver.mem_create(&mut handle, granularity, &properties, 0) }
    };
    if status != sys::CUDA_SUCCESS {
        if is_fabric_unsupported_status(status) {
            return Ok(false);
        }
        driver.check(status, "cuMemCreate")?;
    }
    // SAFETY: `cuMemCreate` created a fresh unmapped probe allocation owned solely here.
    let owned = unsafe { OwnedAllocationHandle::from_raw(handle) };
    {
        let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
        driver.check(
            // SAFETY: transfers ownership of the unmapped probe allocation to `cuMemRelease`.
            unsafe { driver.mem_release(owned.into_raw()) },
            "cuMemRelease",
        )?;
    }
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
        let _gate = crate::driver_gate::enter_driver_op("cuMemExportToShareableHandle");
        match handle_type {
            HandleType::Fabric => {
                let mut bytes = [0_u8; 64];
                driver.check(
                    // SAFETY: a fabric handle is a 64-byte CUmemFabricHandle, which
                    // the driver writes to the local `bytes`.
                    unsafe {
                        driver.mem_export_to_shareable_handle(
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
                        driver.mem_export_to_shareable_handle(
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
                let _gate = crate::driver_gate::enter_driver_op("cuMemImportFromShareableHandle");
                driver.check(
                    // SAFETY: the driver reads the 64 handle bytes, live for the call, through the
                    // pointer and writes one handle to the local `handle`.
                    unsafe {
                        driver.mem_import_from_shareable_handle(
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
    let _gate = crate::driver_gate::enter_driver_op("cuMemImportFromShareableHandle");
    driver.check(
        // SAFETY: the descriptor is open for the call and travels by value in the pointer
        // argument; the driver writes one handle to the local `handle`.
        unsafe {
            driver.mem_import_from_shareable_handle(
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
/// The reservation is one region of the process's permission map from
/// [`VirtualRange::reserve`] on: the range's owner drops it only once no lease
/// of it is held (every lease shares its owner), so the drop retires and unmaps
/// the region, and a replacement of its backing ([`VirtualRange::remap_from`])
/// is granted only while the device is quiet.
///
/// Dropping the range (including a partially built one) queues teardown to
/// the reclaimer once the map granted it: unmap each segment, free the address
/// range, release each handle. A refused unmap leaves everything mapped.
/// Teardown issues no synchronization; see [`crate::reclaim`].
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
    /// Pre-booked private-ledger reservations owned by this range; dropped in the
    /// reclaimer closure immediately after `cuMemRelease` completes so `Item::Private`
    /// lowers only once physical HBM has returned to the driver.
    private_reservations: Vec<crate::private::PrivateReservation>,
    /// The reservation's region in the permission map, from [`Self::reserve`] on.
    region: Option<Region>,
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
            private_reservations: Vec::new(),
            region: None,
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
        let _gate = crate::driver_gate::enter_driver_op("cuMemCreate");
        let mut handle = 0;
        driver.check(
            // SAFETY: the driver reads the borrowed properties and writes one handle
            // to the local `handle`.
            unsafe { driver.mem_create(&mut handle, bytes, properties, 0) },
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

    /// Attaches a private-ledger reservation to be dropped on the reclaimer thread immediately
    /// after this range's `cuMemRelease` calls complete.
    pub(crate) fn defer_private_reservation(
        &mut self,
        reservation: crate::private::PrivateReservation,
    ) {
        self.private_reservations.push(reservation);
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, without registering the whole
    /// reservation as a single permission-map region (for owners like [`DualMapping`] that
    /// register and authorize each segment's region individually).
    pub(crate) fn reserve_untracked(&mut self, bytes: usize, alignment: usize) -> Result<()> {
        let address = reserve_addresses(driver()?, bytes, alignment)?;
        self.address = address;
        self.reserved = bytes;
        Ok(())
    }

    /// Disarms teardown on drop so a reservation whose segment unmap was refused by the
    /// permission map stays mapped (leaking rather than freeing live addresses).
    pub(crate) fn disarm(&mut self) {
        self.address = 0;
        self.reserved = 0;
        self.mapped.clear();
        self.handles.clear();
        self.created_bytes = 0;
        let reservations = std::mem::take(&mut self.private_reservations);
        if !reservations.is_empty() {
            reclaim::quarantine(reservations);
        }
        if let Some(region) = self.region.take() {
            reclaim::quarantine(region);
        }
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, and takes them as one region of
    /// the device's permission map, which every later unmap and remap of the range asks.
    ///
    /// # Errors
    ///
    /// The driver's refusal; the permission map's refusal of addresses a held region covers,
    /// the reservation then being freed again by the range's drop.
    pub(crate) fn reserve(&mut self, bytes: usize, alignment: usize) -> Result<()> {
        self.reserve_untracked(bytes, alignment)?;
        self.region = Some(Region::map(
            self.context.device(),
            self.address,
            self.reserved,
        )?);
        Ok(())
    }

    /// Maps the whole of `handle` (`bytes` long) at `offset` into the range.
    pub(crate) fn map(&mut self, offset: usize, bytes: usize, handle: u64) -> Result<()> {
        let driver = driver()?;
        let address = self.address + offset as u64;
        {
            let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
            driver.check(
                // SAFETY: the target lies inside the reserved range, unmapped so far.
                unsafe { driver.mem_map(address, bytes, 0, handle, 0) },
                "cuMemMap",
            )?;
        }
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

    /// Changes the access protection of every mapped segment in this range under `quiet`,
    /// authorizing the rebind through this range's [`Region`] in the permission map first.
    pub(crate) fn rebind_access(
        &self,
        quiet: &Quiet,
        devices: &[DeviceId],
        protection: Protection,
    ) -> Result<()> {
        let region = self.region.as_ref().ok_or_else(|| {
            Error::invalid("a range that reserves no addresses has nothing to protect")
        })?;
        region.rebind(quiet, || self.grant(devices, protection))
    }

    /// Replaces every mapped segment in this range with new references retained from `source`
    /// (whose base address is `source_base`), preserving this range's virtual address and granting
    /// `protection` to `access`, once the permission map granted the replacement under `quiet`.
    /// Runs with the range's context current.
    ///
    /// # Errors
    ///
    /// The permission map's refusal (a quiet of another device, a range not mapped or retired),
    /// before anything changed; the driver's refusal, which after an unmap leaves the range
    /// unusable.
    pub(crate) fn remap_from(
        &mut self,
        source: &Self,
        source_base: u64,
        access: &[DeviceId],
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        let region = self.region.take().ok_or_else(|| {
            Error::invalid("a range that reserves no addresses has nothing to remap")
        })?;
        let replaced = region.rebind(quiet, || {
            self.replace(source, source_base, access, protection)
        });
        self.region = Some(region);
        replaced
    }

    /// [`Self::remap_from`]'s driver calls, once the permission map granted them.
    fn replace(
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
            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
            driver.check(
                // SAFETY: this range owns the mapping and all users drained it.
                unsafe { driver.mem_unmap(address, bytes) },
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
        grant_devices(self.address, self.reserved, devices, protection)
    }
}

/// Grants `protection` over `[address, address + bytes)` to every device in `devices`.
/// Runs with the mapping's context current.
fn grant_devices(
    address: u64,
    bytes: usize,
    devices: &[DeviceId],
    protection: Protection,
) -> Result<()> {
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
    let _gate = crate::driver_gate::enter_driver_op("cuMemSetAccess");
    driver.check(
        // SAFETY: the caller guarantees `[address, address + bytes)` is mapped and `descriptors`
        // stays live for the call.
        unsafe { driver.mem_set_access(address, bytes, descriptors.as_ptr(), descriptors.len()) },
        "cuMemSetAccess",
    )
}

/// Imports a batch of POSIX VMM descriptors on `device`, fanning out across up to 4 host threads
/// once the batch reaches 128 descriptors so large segmented pools import in parallel.
fn import_descriptors(
    device: DeviceId,
    descriptors: &[&OwnedFd],
) -> Vec<Result<OwnedAllocationHandle>> {
    if descriptors.len() >= 128 {
        let workers = descriptors.len().min(4);
        let chunk = descriptors.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = descriptors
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
                            .map(|descriptor| import_descriptor(descriptor.as_fd()))
                            .collect()
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(descriptors.len());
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
        descriptors
            .iter()
            .map(|descriptor| import_descriptor(descriptor.as_fd()))
            .collect()
    }
}

/// Creates a process-local unexported physical VMM allocation of `bytes` on `device`
/// (`CU_MEM_HANDLE_TYPE_NONE`), consuming no POSIX file descriptor.
/// Runs with `device`'s primary context current.
fn create_local_allocation(device: DeviceId, bytes: usize) -> Result<OwnedAllocationHandle> {
    let driver = driver()?;
    let properties =
        sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
    let _gate = crate::driver_gate::enter_driver_op("cuMemCreate");
    let mut handle = 0;
    driver.check(
        // SAFETY: the driver reads `properties` and writes one fresh handle to `handle`.
        unsafe { driver.mem_create(&mut handle, bytes, &properties, 0) },
        "cuMemCreate",
    )?;
    // SAFETY: `cuMemCreate` created a fresh unmapped allocation owned exclusively here.
    Ok(unsafe { OwnedAllocationHandle::from_raw(handle) })
}

impl VirtualRange {
    /// Takes everything the range holds out of it (its mapped segments, its reserved addresses
    /// and its handles) as one teardown that releases them in that order; `None` when it holds
    /// nothing, or when the process discards its releases for exit. The range holds nothing
    /// afterwards.
    fn take_teardown(&mut self) -> Option<impl FnOnce() -> Result<()> + Send + 'static> {
        let context = self.context.clone();
        let device = context.device();
        let (address, reserved) = (self.address, self.reserved);
        let mapped = std::mem::take(&mut self.mapped);
        let handles = std::mem::take(&mut self.handles);
        let created_bytes = std::mem::take(&mut self.created_bytes);
        let private_reservations = std::mem::take(&mut self.private_reservations);
        self.address = 0;
        self.reserved = 0;
        if (address == 0
            && handles.is_empty()
            && created_bytes == 0
            && private_reservations.is_empty())
            || reclaim::discarding()
        {
            return None;
        }
        // The owner's last share dropped, so no lease of the range is held: the permission map
        // grants its unmap. A refused one leaves the range mapped and its handles held, leaking
        // them rather than unmapping memory a use may still address.
        if let Some(region) = self.region.take()
            && region.release_owned().is_err()
        {
            if !private_reservations.is_empty() {
                reclaim::quarantine(private_reservations);
            }
            return None;
        }
        Some(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let result = in_context(context.raw(), |driver| {
                // Every step runs even after a failure so that as much as
                // possible is released; the first failure is reported. Stop
                // immediately if the process began context reset for exit.
                let mut result = Ok(());
                let unmap_runs = coalesce_unmap_runs(mapped, UNMAP_CHUNK_BYTES);
                for (segment, bytes) in unmap_runs {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _bg = crate::driver_gate::enter_background("vmm_unmap");
                    let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                    // SAFETY: each segment was mapped by this range.
                    let status = unsafe { driver.mem_unmap(segment, bytes) };
                    result = result.and(driver.check(status, "cuMemUnmap"));
                }
                if address != 0 {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _bg = crate::driver_gate::enter_background("vmm_address_free");
                    let _gate = crate::driver_gate::enter_driver_op("cuMemAddressFree");
                    // SAFETY: the range was reserved by this owner.
                    let status = unsafe { driver.mem_address_free(address, reserved) };
                    result = result.and(driver.check(status, "cuMemAddressFree"));
                }
                for batch in handles.chunks(RELEASE_DRIVER_BATCH) {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _bg = crate::driver_gate::enter_background("vmm_release");
                    let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                    for &handle in batch {
                        // SAFETY: each handle is one reference owned by this range.
                        let status = unsafe { driver.mem_release(handle) };
                        result = result.and(driver.check(status, "cuMemRelease"));
                    }
                }
                // Decrement `CREATED` only after `cuMemRelease` has executed,
                // preventing drift against NVML accounting.
                if created_bytes > 0 {
                    count_created(device, created_bytes, false);
                }
                result
            });
            drop(private_reservations);
            result
        })
    }

    /// Unmaps the range, frees its addresses and releases its handles on the calling thread, in
    /// relaxed capture mode, so another thread's graph capture is not disturbed: once this
    /// returns, this process holds no reference to the physical storage the range mapped. The
    /// owner guarantees, as for a drop, that no queued or replayable device work still
    /// addresses the range.
    ///
    /// # Errors
    ///
    /// The driver's first refusal; every step runs whatever an earlier one reported.
    pub(crate) fn release(mut self) -> Result<()> {
        match self.take_teardown() {
            Some(teardown) => reclaim::relaxed(teardown),
            None => Ok(()),
        }
    }
}

impl Drop for VirtualRange {
    fn drop(&mut self) {
        if let Some(teardown) = self.take_teardown() {
            reclaim::defer(teardown);
        }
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
    /// Pre-booked private-ledger reservation for each locally created segment (`create` /
    /// `create_within`), dropped only after `cuMemRelease` completes.
    private_reservations: Vec<Option<crate::private::PrivateReservation>>,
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
        let local = super::private::lock_device_window(device);
        Self::create_with_lock(device, bytes, &local)
    }

    /// Creates `bytes` of device storage on `device` while the caller already holds
    /// `device`'s process-local window lock (`LocalWindowGuard`), avoiding re-entrant locking
    /// on paths like [`SegmentedMapping::create`].
    pub(crate) fn create_with_lock(
        device: DeviceId,
        bytes: usize,
        _window: &super::private::LocalWindowGuard,
    ) -> Result<(Self, OwnedFd)> {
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
        // Caller holds `_window`, keeping `cuMemCreate` + `count_created` atomic against
        // in-process NVML window sampling so `nvml - created_bytes` never observes an uncounted
        // handle.
        {
            let _gate = crate::driver_gate::enter_driver_op("cuMemCreate");
            driver.check(
                // SAFETY: the driver reads the borrowed properties and writes one
                // handle to the local `handle`.
                unsafe { driver.mem_create(&mut handle, bytes, &properties, 0) },
                "cuMemCreate",
            )?;
        }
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

    /// Exports a POSIX file descriptor referencing this physical allocation while its creating
    /// handle is still held.
    pub fn export_descriptor(&self) -> Result<OwnedFd> {
        let handle = self
            .handle
            .ok_or_else(|| Error::invalid("physical allocation handle was already released"))?;
        match ShareableHandle::export(handle, HandleType::Descriptor)? {
            ShareableHandle::Descriptor(descriptor) => Ok(descriptor),
            ShareableHandle::Fabric(_) => Err(Error::invalid(
                "a descriptor export returned a fabric handle",
            )),
        }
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
        // Serialize `cuMemRelease` + `count_created` against in-process NVML window sampling so
        // `nvml.process_storage(device) - created_bytes(device)` never skews mid-release.
        let _local = super::private::lock_device_window(self.device);
        let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
        // SAFETY: the creating handle is this value's own reference, taken out
        // above so that the drop releases nothing more; `cuMemRelease` needs no
        // current context.
        let released = driver.check(unsafe { driver.mem_release(handle) }, "cuMemRelease");
        // As in the drop, the count follows the release attempt so that it
        // stays aligned with NVML.
        count_created(self.device, bytes, false);
        released
    }

    /// The raw creating `CUmemGenericAllocationHandle` while still owned here.
    pub(crate) fn raw_handle(&self) -> Option<u64> {
        self.handle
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
            let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
            // SAFETY: the creating handle is this value's own reference,
            // released once; `cuMemRelease` needs no current context.
            let released = driver.check(unsafe { driver.mem_release(handle) }, "cuMemRelease");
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
            private_reservations: segments.iter().map(|_| None).collect(),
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
        // Pre-book exact physical bytes in `Item::Private` before `cuMemCreate`.
        // `PhysicalAllocation::create` already accounts these pages in `created_bytes`, so use
        // `NvmlPresence::Excluded` to avoid subtracting them twice from NVML.
        let reservation = crate::private::reserve(
            self.device,
            bytes as u64,
            crate::private::NvmlPresence::Excluded,
        )?;
        let window = crate::private::lock_device_window(self.device);
        // A failed import drops `created` and `reservation`, releasing both storage and budget.
        let (created, descriptor) =
            PhysicalAllocation::create_with_lock(self.device, bytes, &window)?;
        self.import(index, &descriptor)?;
        self.created[index] = Some(Arc::new(created));
        self.private_reservations[index] = Some(reservation);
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
        let descriptors: Vec<&OwnedFd> = placed.iter().map(|&(_, _, _, d)| d).collect();
        let imported = import_descriptors(self.device, &descriptors);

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
            let map = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
                driver.check(
                    // SAFETY: the target lies inside the reserved range, unmapped; CUDA requires
                    // `offset == 0` in `cuMemMap`.
                    unsafe { driver.mem_map(address, bytes, 0, handle.raw(), 0) },
                    "cuMemMap",
                )
            };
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
        self.private_reservations = self.segments.iter().map(|_| None).collect();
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

    /// Unmaps every mapped segment in `indices` in one context entry using coalesced
    /// `cuMemUnmap` calls across contiguous VA runs, and releases their physical handles.
    ///
    /// # Errors
    ///
    /// Fails if any index is out of range or the driver refuses.
    pub fn release_many(&mut self, indices: &[usize]) -> Result<()> {
        self.take_release_many(indices)?.release()
    }

    /// Unmaps every mapped segment in `indices` in one context entry using coalesced
    /// `cuMemUnmap` calls across contiguous VA runs, returning the detached physical handles in a
    /// [`ReleasedSegments`] batch so callers can run `cuMemRelease` outside the mapping mutex.
    ///
    /// # Errors
    ///
    /// Fails if any index is out of range or the primary context / driver cannot be entered.
    pub fn take_release_many(&mut self, indices: &[usize]) -> Result<ReleasedSegments> {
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
            return Ok(ReleasedSegments::empty(self.device));
        }

        // Retain and enter the context BEFORE mutating `self.segments` so a context or driver
        // failure leaves every segment intact instead of dropping handles while VAs stay mapped.
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut spans: Vec<(u64, usize)> = Vec::with_capacity(indices.len());
        let mut trace_addrs: Vec<u64> = Vec::with_capacity(indices.len());
        let mut items: Vec<ReleasedItem> = Vec::with_capacity(indices.len());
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
            let reservation = self.private_reservations[index].take();
            spans.push((address, mapped));
            trace_addrs.push(address);
            items.push(ReleasedItem::Single {
                handle,
                created,
                reservation,
            });
        }

        let runs = coalesce_unmap_runs(spans, UNMAP_CHUNK_BYTES);
        let run_count = runs.len();
        let mut unmap_result = Ok(());
        for (idx, (address, bytes)) in runs.into_iter().enumerate() {
            let unmapped = {
                let _bg = crate::driver_gate::enter_background("vmm_unmap");
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[address, address + bytes)` is a contiguous run mapped by this mapping.
                driver.check(unsafe { driver.mem_unmap(address, bytes) }, "cuMemUnmap")
            };
            unmap_result = unmap_result.and(unmapped);
            if idx + 1 < run_count {
                std::thread::yield_now();
            }
        }
        if unmap_result.is_ok() {
            for address in trace_addrs {
                crate::trace::release(crate::trace::Range::Address(address));
                crate::trace::unmap(crate::trace::Range::Address(address));
            }
        }

        Ok(ReleasedSegments {
            device: self.device,
            unmap_result,
            items,
        })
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
    /// addresses: a published shared block is switched to [`Protection::ReadOnly`] and a restored
    /// private block back to [`Protection::ReadWrite`].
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
        {
            let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
            driver.check(
                // SAFETY: the target lies inside the reserved range, unmapped.
                unsafe { driver.mem_map(address, bytes, 0, handle.raw(), 0) },
                "cuMemMap",
            )?;
        }
        if let Err(error) = self.grant(offset, bytes, self.segments[index].3) {
            // Unwind the mapping before `handle` drops so no VA range stays mapped without access.
            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
            // SAFETY: `address` was mapped for `bytes` immediately above and not yet exposed.
            let _ = unsafe { driver.mem_unmap(address, bytes) };
            return Err(error);
        }
        self.segments[index].2 = Some(Arc::new(handle));
        crate::trace::map(crate::trace::Range::Address(address));
        Ok(())
    }

    /// Grants `protection` over one mapped segment to every device of
    /// `access`. Runs with the mapping's context current.
    fn grant(&self, offset: usize, bytes: usize, protection: Protection) -> Result<()> {
        grant_devices(
            self.address + offset as u64,
            bytes,
            &self.access,
            protection,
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
            if let Some(reservation) = self.private_reservations[index].take() {
                self.range.defer_private_reservation(reservation);
            }
        }
    }
}

impl From<&SegmentedMapping> for crate::DeviceRange {
    /// The whole reserved range, mapped segments and unmapped ones: what the mapping's owner
    /// mints its leases over, while the segments it gives back are index-addressed pages that
    /// the buffer pool's rules govern.
    fn from(mapping: &SegmentedMapping) -> Self {
        Self::new(
            crate::DevicePtr::from_address(mapping.address()),
            mapping.len(),
        )
    }
}

/// An unmapped CUDA VMM virtual address guard region (`cuMemAddressReserve` with zero physical
/// backing and no access grant).
///
/// Consumes zero physical HBM. Any kernel read or write touching `[address, address + len)`
/// triggers a hardware `CUDA_ERROR_ILLEGAL_ADDRESS` (700) fault. Built directly on
/// [`VirtualRange`] so teardown and permission-map tracking match every other VMM reservation.
pub struct GuardPage {
    device: DeviceId,
    address: u64,
    bytes: usize,
    // Declared last so fields above remain valid until teardown; frees VA reservation on drop.
    _range: VirtualRange,
}

impl GuardPage {
    /// The minimum reservation granularity of a guard page on `device` (2 MiB on GB200).
    pub fn granularity(device: DeviceId) -> Result<usize> {
        HandleType::Descriptor.granularity(device)
    }

    /// Reserves an unmapped guard region of `bytes` (a positive multiple of
    /// [`GuardPage::granularity`]) on `device`.
    ///
    /// # Errors
    ///
    /// Fails when `bytes` is not a positive multiple of the granularity or the driver refuses.
    pub fn reserve(device: DeviceId, bytes: usize) -> Result<Self> {
        let granularity = Self::granularity(device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "a guard page of {bytes} bytes must be a positive multiple of the \
                 {granularity}-byte granularity"
            )));
        }
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let mut range = VirtualRange::new(context);
        range.reserve(bytes, granularity)?;
        let address = range.address();
        Ok(Self {
            device,
            address,
            bytes,
            _range: range,
        })
    }

    /// Reserves one granularity-sized unmapped guard region (2 MiB on GB200) on `device`.
    pub fn reserve_min(device: DeviceId) -> Result<Self> {
        let granularity = Self::granularity(device)?;
        Self::reserve(device, granularity)
    }

    /// The device on which this guard page is reserved.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// The first virtual address of the unmapped guard page.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The reserved length in bytes (zero physical bytes are backed).
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the guard hole spans zero bytes (always `false`).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `address` falls inside `[self.address(), self.address() + self.len())`.
    pub fn contains(&self, address: u64) -> bool {
        let Some(end) = self.address.checked_add(self.bytes as u64) else {
            return false;
        };
        address >= self.address && address < end
    }
}

/// Access role of one segment inside a contiguous [`DualMapping`] virtual reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// Permanently unmapped virtual address guard hole: zero physical memory, faults
    /// (`CUDA_ERROR_ILLEGAL_ADDRESS`) on any kernel read or write. Cannot be mapped.
    Guard,
    /// Dual-mapped segment: mapped [`Protection::ReadOnly`] in the kernel-facing VA range and
    /// [`Protection::ReadWrite`] in the base-private write alias, both backed by the exact same
    /// single physical `CUmemGenericAllocationHandle`.
    DualReadOnly,
    /// Single-mapped [`Protection::ReadWrite`] segment in the kernel-facing VA range (no
    /// base-private write alias; e.g. `MutableArena`, step pages, or mutable per-page suffix).
    /// Supports in-place [`DualMapping::protect_segment`] for `"trial"` mode.
    ReadWrite,
}

/// Physical backing of one mapped segment inside a [`DualMapping`].
enum SegmentBacking {
    /// Imported (`cuMemImportFromShareableHandle`) or process-local (`cuMemCreate` with
    /// `CU_MEM_HANDLE_TYPE_NONE`) physical allocation handle.
    Owned(Arc<OwnedAllocationHandle>),
    /// Exportable physical allocation created by this mapping (`PhysicalAllocation::create`),
    /// mapped directly through its single creating `CUmemGenericAllocationHandle`.
    Created(Arc<PhysicalAllocation>),
    /// One or more resident [`PhysicalAllocation`] slabs from [`crate::runtime::SlabPool`] mapped
    /// back-to-back at `offset = 0` inside this segment (zero `cuMemCreate` / `cuMemRelease` while
    /// the pool retains its `Arc`s).
    Slabs(Vec<Arc<PhysicalAllocation>>),
}

impl SegmentBacking {
    /// Resolves `(raw_handle, sub_bytes)` pairs to map contiguously back-to-back starting at
    /// `offset = 0` within a segment of length `bytes`.
    fn map_spans(&self, bytes: usize) -> Result<Vec<(u64, usize)>> {
        match self {
            Self::Owned(owned) => Ok(vec![(owned.raw(), bytes)]),
            Self::Created(created) => {
                let raw = created.raw_handle().ok_or_else(|| {
                    Error::invalid("physical allocation handle was already released")
                })?;
                Ok(vec![(raw, bytes)])
            }
            Self::Slabs(slabs) => {
                if slabs.is_empty() {
                    return Err(Error::invalid("slab backing requires at least one slab"));
                }
                let mut spans = Vec::with_capacity(slabs.len());
                let mut total = 0usize;
                for alloc in slabs {
                    let raw = alloc.raw_handle().ok_or_else(|| {
                        Error::invalid("slab physical allocation handle was already released")
                    })?;
                    let len = alloc.len();
                    total = total
                        .checked_add(len)
                        .ok_or_else(|| Error::invalid("slab backing byte length overflows"))?;
                    spans.push((raw, len));
                }
                if total != bytes {
                    return Err(Error::invalid(format!(
                        "slab backing totals {total} bytes, expected {bytes} bytes"
                    )));
                }
                Ok(spans)
            }
        }
    }
}

/// Validates that `slabs` is non-empty, every slab belongs to `device`, every slab is live, and
/// their combined lengths equal `expected_bytes`.
fn validate_slab_spans(
    device: DeviceId,
    expected_bytes: usize,
    slab_meta: &[(DeviceId, usize, bool)],
) -> Result<()> {
    if slab_meta.is_empty() {
        return Err(Error::invalid(
            "map_allocation_segment requires at least one physical slab",
        ));
    }
    let mut total = 0usize;
    for &(slab_device, len, live) in slab_meta {
        if slab_device != device {
            return Err(Error::invalid(format!(
                "slab on {slab_device} cannot map into dual mapping on {device}"
            )));
        }
        if !live {
            return Err(Error::invalid(
                "slab physical allocation handle was already released",
            ));
        }
        if len == 0 {
            return Err(Error::invalid("slab length must be positive"));
        }
        total = total
            .checked_add(len)
            .ok_or_else(|| Error::invalid("slab lengths overflow"))?;
    }
    if total != expected_bytes {
        return Err(Error::invalid(format!(
            "slab lengths total {total} bytes, expected {expected_bytes} bytes for segment"
        )));
    }
    Ok(())
}

/// Maps `spans` (`(raw_handle, len)`) contiguously starting at `base_addr` with `offset = 0`
/// (satisfying CUDA VMM's `offset == 0` contract). Unwinds any already-mapped prefix on failure.
fn map_contiguous_spans(driver: &Driver, base_addr: u64, spans: &[(u64, usize)]) -> Result<()> {
    let mut mapped_bytes = 0usize;
    for &(raw, len) in spans {
        let addr = base_addr + mapped_bytes as u64;
        let map_res = {
            let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
            driver.check(
                // SAFETY: `[addr, addr + len)` lies inside the reserved unmapped range; `offset == 0`.
                unsafe { driver.mem_map(addr, len, 0, raw, 0) },
                "cuMemMap",
            )
        };
        if let Err(error) = map_res {
            if mapped_bytes > 0 {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: unwind the fresh prefix mapped above before returning the error.
                let _ = unsafe { driver.mem_unmap(base_addr, mapped_bytes) };
            }
            return Err(error);
        }
        mapped_bytes += len;
    }
    Ok(())
}

/// Pure planned layout of one segment inside a [`DualMapping`], separated from driver calls so
/// layout invariants and multi-segment write-span resolution are unit-tested without a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DualSegmentPlan {
    kernel_offset: usize,
    rw_offset: Option<usize>,
    reserved: usize,
    kind: SegmentKind,
}

/// Computes the contiguous `kernel_range` layout and guarded `rw_range` layout for `segments`.
///
/// Adjacent [`SegmentKind::DualReadOnly`] segments remain contiguous in `rw_range` so multi-segment
/// blocks (such as KV blocks straddling 2 MiB segments in `ImmutableArena`) resolve to one
/// contiguous `Lease<ReadWrite>`. Runs of `DualReadOnly` segments separated by a `Guard` or
/// `ReadWrite` segment are separated by a `granularity`-byte guard hole in `rw_range`, and
/// `rw_range` is flanked by leading and trailing `granularity`-byte guard holes whenever at least
/// one `DualReadOnly` segment exists.
fn compute_dual_layout(
    segments: &[(usize, SegmentKind)],
    granularity: usize,
) -> Result<(Vec<DualSegmentPlan>, usize, Option<usize>)> {
    if granularity == 0 {
        return Err(Error::invalid("VMM granularity must be positive"));
    }
    if segments.is_empty()
        || segments
            .iter()
            .any(|&(bytes, _)| bytes == 0 || !bytes.is_multiple_of(granularity))
    {
        return Err(Error::invalid(format!(
            "dual-mapping segments must be positive multiples of the {granularity}-byte granularity"
        )));
    }

    let has_dual = segments
        .iter()
        .any(|&(_, kind)| kind == SegmentKind::DualReadOnly);
    let mut plans = Vec::with_capacity(segments.len());
    let mut kernel_total = 0_usize;
    let mut rw_total = if has_dual { granularity } else { 0 };
    let mut seen_dual = false;
    let mut need_rw_gap = false;

    for &(bytes, kind) in segments {
        let rw_offset = match kind {
            SegmentKind::DualReadOnly => {
                if need_rw_gap {
                    rw_total = rw_total
                        .checked_add(granularity)
                        .ok_or_else(|| Error::invalid("dual-mapping write alias size overflows"))?;
                    need_rw_gap = false;
                }
                let at = rw_total;
                rw_total = rw_total
                    .checked_add(bytes)
                    .ok_or_else(|| Error::invalid("dual-mapping write alias size overflows"))?;
                seen_dual = true;
                Some(at)
            }
            SegmentKind::Guard | SegmentKind::ReadWrite => {
                if seen_dual {
                    need_rw_gap = true;
                }
                None
            }
        };
        plans.push(DualSegmentPlan {
            kernel_offset: kernel_total,
            rw_offset,
            reserved: bytes,
            kind,
        });
        kernel_total = kernel_total
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("dual-mapping kernel range size overflows"))?;
    }

    let rw_total = if has_dual {
        let end = rw_total
            .checked_add(granularity)
            .ok_or_else(|| Error::invalid("dual-mapping write alias size overflows"))?;
        Some(end)
    } else {
        None
    };

    Ok((plans, kernel_total, rw_total))
}

/// One segment's runtime state inside a [`DualMapping`].
struct DualSegment {
    kernel_offset: usize,
    rw_offset: Option<usize>,
    reserved: usize,
    /// Currently mapped bytes (`<= reserved`; reset to `reserved` when unmapped).
    mapped: usize,
    kind: SegmentKind,
    kernel_protection: Protection,
    backing: Option<SegmentBacking>,
    /// Pre-booked private-ledger reservation for locally created segments (`create_segment_local`,
    /// `create_segment_within`), dropped only after `cuMemRelease` completes.
    reservation: Option<crate::private::PrivateReservation>,
    /// Permission-map region for this segment's kernel-facing VA (present for `Guard` segments
    /// from reservation, and for mappable segments while mapped).
    kernel_region: Option<Region>,
    /// Permission-map region for this segment's base-private writable alias (present for mapped
    /// [`SegmentKind::DualReadOnly`] segments).
    rw_region: Option<Region>,
}

/// Pure span resolver translating `[kernel_offset, kernel_offset + bytes)` into an `rw_range`
/// offset and length, verifying every touched segment is a mapped [`SegmentKind::DualReadOnly`]
/// segment contiguous in both `kernel_range` and `rw_range`.
fn resolve_write_span_offsets(
    segments: &[DualSegment],
    kernel_offset: u64,
    bytes: u64,
) -> Result<(u64, usize)> {
    let end = kernel_offset
        .checked_add(bytes)
        .ok_or_else(|| Error::invalid("write span offset overflows"))?;
    let len = usize::try_from(bytes)
        .map_err(|_| Error::invalid("write span larger than address space"))?;

    // `segments` is strictly sorted and contiguous by ascending `kernel_offset` (`reserved > 0`),
    // so binary search locates the unique segment covering `kernel_offset` in O(log N) instead of
    // linearly scanning thousands of VMM segments on every publish copy.
    let idx = segments.partition_point(|seg| {
        (seg.kernel_offset as u64).saturating_add(seg.reserved as u64) <= kernel_offset
    });
    let start_idx = (idx < segments.len()
        && kernel_offset >= segments[idx].kernel_offset as u64
        && kernel_offset
            < (segments[idx].kernel_offset as u64).saturating_add(segments[idx].reserved as u64))
    .then_some(idx)
    .ok_or_else(|| {
        Error::invalid(format!(
            "kernel offset {kernel_offset:#x} lies outside the dual mapping"
        ))
    })?;

    let first = &segments[start_idx];
    if first.kind != SegmentKind::DualReadOnly {
        return Err(Error::invalid(format!(
            "segment {start_idx} has role {:?}, not DualReadOnly",
            first.kind
        )));
    }
    if first.backing.is_none() {
        return Err(Error::invalid(format!("segment {start_idx} is not mapped")));
    }
    let first_rw = first
        .rw_offset
        .ok_or_else(|| Error::invalid(format!("segment {start_idx} has no write alias offset")))?;
    let first_mapped_end = first.kernel_offset as u64 + first.mapped as u64;
    if kernel_offset >= first_mapped_end && !(bytes == 0 && kernel_offset == first_mapped_end) {
        return Err(Error::invalid(format!(
            "kernel offset {kernel_offset:#x} lies in the unmapped tail of segment {start_idx}"
        )));
    }

    let delta = kernel_offset - first.kernel_offset as u64;
    let rw_offset = first_rw as u64 + delta;
    if bytes == 0 || end <= first_mapped_end {
        return Ok((rw_offset, len));
    }

    // Spans past `start_idx`: verify every covered segment is mapped `DualReadOnly` and
    // contiguous in both `kernel_range` and `rw_range`.
    if first.mapped != first.reserved {
        return Err(Error::invalid(format!(
            "write span crosses the unmapped tail of partially mapped segment {start_idx}"
        )));
    }
    let mut prev_kernel_end = first_mapped_end;
    let mut prev_rw_end = first_rw as u64 + first.mapped as u64;
    for (idx, seg) in segments.iter().enumerate().skip(start_idx + 1) {
        if seg.kind != SegmentKind::DualReadOnly {
            return Err(Error::invalid(format!(
                "write span crosses non-DualReadOnly segment {idx} ({:?})",
                seg.kind
            )));
        }
        if seg.backing.is_none() {
            return Err(Error::invalid(format!(
                "write span crosses unmapped segment {idx}"
            )));
        }
        let seg_kernel = seg.kernel_offset as u64;
        let seg_rw = seg
            .rw_offset
            .ok_or_else(|| Error::invalid(format!("segment {idx} has no write alias offset")))?
            as u64;
        if seg_kernel != prev_kernel_end || seg_rw != prev_rw_end {
            return Err(Error::invalid(format!(
                "write span crosses a discontinuity before segment {idx}"
            )));
        }
        let seg_mapped_end = seg_kernel + seg.mapped as u64;
        if end <= seg_mapped_end {
            return Ok((rw_offset, len));
        }
        if seg.mapped != seg.reserved {
            return Err(Error::invalid(format!(
                "write span crosses the unmapped tail of partially mapped segment {idx}"
            )));
        }
        prev_kernel_end = seg_mapped_end;
        prev_rw_end = seg_rw + seg.mapped as u64;
    }

    Err(Error::invalid(format!(
        "write span [{kernel_offset:#x}, {end:#x}) reaches past the dual mapping"
    )))
}

/// Unmapped physical segment parked in [`DualMapping`]'s shared free pool for zero-allocation
/// on-demand mapping (`map_parked_segment`) or migration without HBM churn.
struct ParkedSegment {
    bytes: usize,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
}

/// Same-process single-handle VMM dual mapping with inline [`SegmentKind::Guard`] pages and
/// compile-time isolation of the base-private writable alias (`Lease<ReadWrite>`).
///
/// Built directly on [`VirtualRange`] and [`PhysicalAllocation`]:
///
/// - `kernel_range` holds one contiguous kernel-facing VA range of arbitrary [`SegmentKind`]
///   segments (such as `[Guard, DualReadOnly, Guard, ...]` for `TableRing` or
///   `[DualReadOnly..., Guard, ReadWrite...]` for `[ImmutableArena | GuardPage | MutableArena]`).
/// - `rw_range` holds a separate guarded VA reservation mapping every [`SegmentKind::DualReadOnly`]
///   segment with [`Protection::ReadWrite`] for `device` alone, backed by the **exact same single**
///   `CUmemGenericAllocationHandle` as its [`Protection::ReadOnly`] mapping in `kernel_range`.
/// - The `rw` alias is never exposed as a [`Lease`], [`DevicePtr`], or raw address; callers reach
///   it exclusively through `Lease<ReadWrite>`, which cannot construct `ops` tensors or enter
///   `Handles<ObjectEntry>`.
/// - On drop, `rw_range` unmaps and frees before `kernel_range` unmaps, frees, and releases the
///   backing physical handles in FIFO reclaimer order.
pub struct DualMapping {
    device: DeviceId,
    kernel_address: u64,
    kernel_bytes: usize,
    rw_address: Option<u64>,
    /// Devices granted access to `kernel_range` (`device` first).
    access: Vec<DeviceId>,
    segments: Vec<DualSegment>,
    /// Unmapped physical handles parked in the shared free pool (zero VA mapping cost; `front`
    /// serves low-ordinal `ImmutableArena` slots and `back` serves high-ordinal `MutableArena`).
    parked: VecDeque<ParkedSegment>,
    // Declared in exact drop order: `DualMapping::drop` populates both ranges, then `rw_range`
    // drops first (queuing RW unmaps + address free) and `kernel_range` drops last (queuing RO/RW
    // unmaps + address free + physical handle releases after both aliases are unmapped).
    rw_range: Option<VirtualRange>,
    kernel_range: VirtualRange,
}

impl DualMapping {
    /// Segment index of the mapped payload inside [`Self::create_guarded`],
    /// [`Self::create_local_guarded`], [`Self::import_guarded`], and
    /// [`Self::import_handle_guarded`] (flanked by guard holes at indices 0 and 2).
    pub const GUARDED_SEGMENT: usize = 1;

    /// The minimum granularity of segments in a [`DualMapping`] on `device` (2 MiB on GB200).
    pub fn granularity(device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(device)
    }

    /// Reserves a contiguous kernel-facing VA range partitioned according to `segments` and,
    /// whenever any [`SegmentKind::DualReadOnly`] segment is present, a separate guarded
    /// base-private writable alias reservation. No physical memory is mapped yet.
    ///
    /// # Errors
    ///
    /// Fails when `segments` is empty, any segment length is not a positive multiple of the
    /// device's descriptor granularity, sizes overflow, or the driver refuses the reservation.
    pub fn reserve(
        device: DeviceId,
        segments: &[(usize, SegmentKind)],
        access: &[DeviceId],
    ) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        let (plans, kernel_bytes, rw_bytes) = compute_dual_layout(segments, granularity)?;

        let mut devices = vec![device];
        devices.extend(access.iter().filter(|peer| **peer != device));

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;

        let mut kernel_range = VirtualRange::new(context.clone());
        kernel_range.reserve_untracked(kernel_bytes, granularity)?;
        let kernel_address = kernel_range.address();

        let (rw_range, rw_address) = match rw_bytes {
            Some(bytes) => {
                let mut range = VirtualRange::new(context);
                range.reserve_untracked(bytes, granularity)?;
                let addr = range.address();
                (Some(range), Some(addr))
            }
            None => (None, None),
        };

        let mut segments: Vec<DualSegment> = Vec::with_capacity(plans.len());
        for plan in plans {
            let kernel_region = if plan.kind == SegmentKind::Guard {
                match Region::map(
                    device,
                    kernel_address + plan.kernel_offset as u64,
                    plan.reserved,
                ) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        for seg in segments {
                            if let Some(region) = seg.kernel_region {
                                let _ = region.release_owned();
                            }
                        }
                        return Err(error);
                    }
                }
            } else {
                None
            };
            segments.push(DualSegment {
                kernel_offset: plan.kernel_offset,
                rw_offset: plan.rw_offset,
                reserved: plan.reserved,
                mapped: plan.reserved,
                kind: plan.kind,
                kernel_protection: match plan.kind {
                    SegmentKind::ReadWrite => Protection::ReadWrite,
                    SegmentKind::DualReadOnly | SegmentKind::Guard => Protection::ReadOnly,
                },
                backing: None,
                reservation: None,
                kernel_region,
                rw_region: None,
            });
        }

        Ok(Self {
            device,
            kernel_address,
            kernel_bytes,
            rw_address,
            access: devices,
            segments,
            parked: VecDeque::new(),
            rw_range,
            kernel_range,
        })
    }

    /// Creates a single exportable [`DualMapping`] of `bytes` (a positive multiple of
    /// [`DualMapping::granularity`]), flanked on both sides by unmapped [`SegmentKind::Guard`]
    /// holes at indices 0 and 2, with the dual-mapped payload at [`Self::GUARDED_SEGMENT`] (1).
    pub fn create_guarded(
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<(Self, OwnedFd)> {
        let granularity = Self::granularity(device)?;
        let mut mapping = Self::reserve(
            device,
            &[
                (granularity, SegmentKind::Guard),
                (bytes, SegmentKind::DualReadOnly),
                (granularity, SegmentKind::Guard),
            ],
            access,
        )?;
        let descriptor = mapping.create_segment(Self::GUARDED_SEGMENT)?;
        Ok((mapping, descriptor))
    }

    /// Creates a single process-local (non-exported) [`DualMapping`] of `bytes`, flanked by
    /// unmapped guard holes at indices 0 and 2, with the dual-mapped payload at
    /// [`Self::GUARDED_SEGMENT`] (1). Consumes no POSIX file descriptor.
    pub fn create_local_guarded(
        device: DeviceId,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        let mut mapping = Self::reserve(
            device,
            &[
                (granularity, SegmentKind::Guard),
                (bytes, SegmentKind::DualReadOnly),
                (granularity, SegmentKind::Guard),
            ],
            access,
        )?;
        mapping.create_segment_local(Self::GUARDED_SEGMENT)?;
        Ok(mapping)
    }

    /// Imports an existing physical allocation exported as `descriptor` (`bytes` long) into a
    /// guarded single-payload [`DualMapping`] at [`Self::GUARDED_SEGMENT`] (1).
    pub fn import_guarded(
        device: DeviceId,
        descriptor: &OwnedFd,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        let mut mapping = Self::reserve(
            device,
            &[
                (granularity, SegmentKind::Guard),
                (bytes, SegmentKind::DualReadOnly),
                (granularity, SegmentKind::Guard),
            ],
            access,
        )?;
        mapping.import_segment(Self::GUARDED_SEGMENT, descriptor)?;
        Ok(mapping)
    }

    /// Imports an existing physical allocation exported as a [`ShareableHandle`] (`Fabric` or
    /// `Descriptor`) into a guarded single-payload [`DualMapping`] at [`Self::GUARDED_SEGMENT`].
    pub fn import_handle_guarded(
        device: DeviceId,
        handle: &ShareableHandle,
        bytes: usize,
        access: &[DeviceId],
    ) -> Result<Self> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        let mut mapping = Self::reserve(
            device,
            &[
                (granularity, SegmentKind::Guard),
                (bytes, SegmentKind::DualReadOnly),
                (granularity, SegmentKind::Guard),
            ],
            access,
        )?;
        mapping.import_segment_handle(Self::GUARDED_SEGMENT, handle)?;
        Ok(mapping)
    }

    /// The device owning this mapping.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Base virtual address of the kernel-facing contiguous reservation.
    pub fn kernel_address(&self) -> u64 {
        self.kernel_address
    }

    /// Total reserved length in bytes of the kernel-facing VA range (including guard holes).
    pub fn kernel_len(&self) -> usize {
        self.kernel_bytes
    }

    /// Number of segments in this mapping (including [`SegmentKind::Guard`] segments).
    pub fn segments(&self) -> usize {
        self.segments.len()
    }

    /// Byte offset of segment `index` within `kernel_range`.
    pub fn segment_offset(&self, index: usize) -> Option<usize> {
        self.segments.get(index).map(|seg| seg.kernel_offset)
    }

    /// Current byte length of segment `index` (mapped length when mapped, reserved length when
    /// unmapped).
    pub fn segment_len(&self, index: usize) -> Option<usize> {
        self.segments.get(index).map(|seg| seg.mapped)
    }

    /// Reserved byte length of segment `index`.
    pub fn segment_reserved(&self, index: usize) -> Option<usize> {
        self.segments.get(index).map(|seg| seg.reserved)
    }

    /// Access role of segment `index`.
    pub fn segment_kind(&self, index: usize) -> Option<SegmentKind> {
        self.segments.get(index).map(|seg| seg.kind)
    }

    /// Kernel-facing virtual address of segment `index`.
    pub fn segment_kernel_address(&self, index: usize) -> Option<u64> {
        self.segments
            .get(index)
            .map(|seg| self.kernel_address + seg.kernel_offset as u64)
    }

    /// Whether segment `index` currently has physical storage mapped.
    pub fn is_mapped(&self, index: usize) -> bool {
        self.segments
            .get(index)
            .is_some_and(|seg| seg.backing.is_some())
    }

    /// Exact sum of physical bytes currently mapped across all segments (zero estimation).
    pub fn mapped_bytes(&self) -> usize {
        self.segments
            .iter()
            .filter(|seg| seg.backing.is_some())
            .map(|seg| seg.mapped)
            .sum()
    }

    /// The fabric handle exported by segment `index` when created here on a fabric-capable device.
    pub fn fabric_handle(&self, index: usize) -> Option<[u8; 64]> {
        match self.segments.get(index)?.backing.as_ref()? {
            SegmentBacking::Created(created) => created.fabric_handle(),
            SegmentBacking::Slabs(slabs) if slabs.len() == 1 => slabs[0].fabric_handle(),
            SegmentBacking::Owned(_) | SegmentBacking::Slabs(_) => None,
        }
    }

    /// Shared ownership of the [`PhysicalAllocation`] created for segment `index`, if any.
    pub fn allocation(&self, index: usize) -> Option<Arc<PhysicalAllocation>> {
        match self.segments.get(index)?.backing.as_ref()? {
            SegmentBacking::Created(created) => Some(Arc::clone(created)),
            SegmentBacking::Slabs(slabs) if slabs.len() == 1 => Some(Arc::clone(&slabs[0])),
            SegmentBacking::Owned(_) | SegmentBacking::Slabs(_) => None,
        }
    }

    /// Maps one or more resident [`PhysicalAllocation`] slabs back-to-back at `offset = 0` into
    /// unmapped segment `index`, issuing zero `cuMemCreate` / `cuMemImport` calls and adding no
    /// duplicate `StorageTag::Private` booking (the slabs are already counted in
    /// [`created_bytes`]).
    ///
    /// When the segment is later unmapped while [`crate::runtime::SlabPool`] still retains its
    /// `Arc<PhysicalAllocation>` clones, zero `cuMemRelease` calls run.
    pub fn map_allocation_segment(
        &mut self,
        index: usize,
        slabs: &[Arc<PhysicalAllocation>],
    ) -> Result<()> {
        let bytes = self.require_unmapped_mappable(index)?;
        let meta: Vec<(DeviceId, usize, bool)> = slabs
            .iter()
            .map(|alloc| (alloc.device(), alloc.len(), alloc.raw_handle().is_some()))
            .collect();
        validate_slab_spans(self.device, bytes, &meta)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        self.map_segment(index, bytes, SegmentBacking::Slabs(slabs.to_vec()))
    }

    /// Maps a batch of `(index, slabs)` entries in one context entry, coalescing contiguous
    /// `cuMemSetAccess` grants on both `kernel_range` and `rw_range`, with zero `cuMemCreate` /
    /// `cuMemImport` calls and `offset = 0` per slab.
    pub fn map_allocation_segments(
        &mut self,
        entries: &[(usize, Vec<Arc<PhysicalAllocation>>)],
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut placed = Vec::with_capacity(entries.len());
        for (index, slabs) in entries {
            let bytes = self.require_unmapped_mappable(*index)?;
            let meta: Vec<(DeviceId, usize, bool)> = slabs
                .iter()
                .map(|alloc| (alloc.device(), alloc.len(), alloc.raw_handle().is_some()))
                .collect();
            validate_slab_spans(self.device, bytes, &meta)?;
            let seg = &self.segments[*index];
            let rw_target = if seg.kind == SegmentKind::DualReadOnly {
                let rw_base = self.rw_address.ok_or_else(|| {
                    Error::invalid("DualReadOnly segment missing base-private rw reservation")
                })?;
                let rw_off = seg
                    .rw_offset
                    .ok_or_else(|| Error::invalid("DualReadOnly segment missing rw offset"))?;
                Some((rw_off, rw_base + rw_off as u64))
            } else {
                None
            };
            placed.push((
                *index,
                seg.kernel_offset,
                rw_target,
                bytes,
                seg.kernel_protection,
                slabs.clone(),
            ));
        }
        placed.sort_by_key(|&(_, kernel_offset, ..)| kernel_offset);
        if let Some(dup) = placed.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::invalid(format!(
                "duplicate segment index {} in map_allocation_segments",
                dup[0].0
            )));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut kernel_mapped: Vec<(usize, usize, Protection)> = Vec::with_capacity(placed.len());
        let mut rw_mapped: Vec<(usize, usize)> = Vec::new();
        let mut result = Ok(());

        for (index, kernel_offset, rw_target, bytes, protection, slabs) in placed {
            let backing = SegmentBacking::Slabs(slabs);
            let spans = match backing.map_spans(bytes) {
                Ok(spans) => spans,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            };
            let kernel_addr = self.kernel_address + kernel_offset as u64;

            let kernel_region = match Region::map(self.device, kernel_addr, bytes) {
                Ok(region) => region,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            };
            let rw_region = match rw_target {
                Some((_, rw_addr)) => match Region::map(self.device, rw_addr, bytes) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        let _ = kernel_region.release_owned();
                        result = Err(error);
                        break;
                    }
                },
                None => None,
            };

            if let Err(error) = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
                map_contiguous_spans(driver, kernel_addr, &spans)
            } {
                if let Some(region) = rw_region {
                    let _ = region.release_owned();
                }
                let _ = kernel_region.release_owned();
                result = Err(error);
                break;
            }

            if let Some((rw_off, rw_addr)) = rw_target {
                if let Err(error) = {
                    let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                    map_contiguous_spans(driver, rw_addr, &spans)
                } {
                    {
                        let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                        // SAFETY: unwind kernel mapping made immediately above.
                        let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
                    }
                    if let Some(region) = rw_region {
                        let _ = region.release_owned();
                    }
                    let _ = kernel_region.release_owned();
                    result = Err(error);
                    break;
                }
                crate::trace::map(crate::trace::Range::Address(rw_addr));
                rw_mapped.push((rw_off, bytes));
            }

            let seg = &mut self.segments[index];
            seg.mapped = bytes;
            seg.backing = Some(backing);
            seg.reservation = None;
            seg.kernel_region = Some(kernel_region);
            seg.rw_region = rw_region;
            crate::trace::map(crate::trace::Range::Address(kernel_addr));
            kernel_mapped.push((kernel_offset, bytes, protection));
        }

        // Coalesce contiguous runs with matching protection on `kernel_range`.
        let mut kernel_runs: Vec<(usize, usize, Protection)> = Vec::new();
        for (offset, bytes, protection) in kernel_mapped {
            match kernel_runs.last_mut() {
                Some((start, len, prot)) if *start + *len == offset && *prot == protection => {
                    *len += bytes;
                }
                _ => kernel_runs.push((offset, bytes, protection)),
            }
        }
        for (offset, bytes, protection) in kernel_runs {
            let _gate = crate::driver_gate::enter_driver_op("cuMemSetAccess");
            let granted = grant_devices(
                self.kernel_address + offset as u64,
                bytes,
                &self.access,
                protection,
            );
            result = result.and(granted);
        }

        // Coalesce contiguous runs on `rw_range` (`ReadWrite` for `self.device` alone).
        if let Some(rw_base) = self.rw_address {
            rw_mapped.sort_by_key(|&(offset, _)| offset);
            let mut rw_runs: Vec<(usize, usize)> = Vec::new();
            for (offset, bytes) in rw_mapped {
                match rw_runs.last_mut() {
                    Some((start, len)) if *start + *len == offset => *len += bytes,
                    _ => rw_runs.push((offset, bytes)),
                }
            }
            for (offset, bytes) in rw_runs {
                let _gate = crate::driver_gate::enter_driver_op("cuMemSetAccess");
                let granted = grant_devices(
                    rw_base + offset as u64,
                    bytes,
                    &[self.device],
                    Protection::ReadWrite,
                );
                result = result.and(granted);
            }
        }

        result
    }

    /// Creates exportable physical storage for segment `index`, maps its single handle into
    /// `kernel_range` (and into `rw_range` if [`SegmentKind::DualReadOnly`]), and returns its
    /// POSIX descriptor for retention by a Storage Server.
    ///
    /// # Errors
    ///
    /// Fails when `index` is out of range, is a [`SegmentKind::Guard`] hole, is already mapped,
    /// or the driver refuses.
    pub fn create_segment(&mut self, index: usize) -> Result<OwnedFd> {
        let bytes = self.require_unmapped_mappable(index)?;
        let (created, descriptor) = PhysicalAllocation::create(self.device, bytes)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        self.map_segment(index, bytes, SegmentBacking::Created(Arc::new(created)))?;
        Ok(descriptor)
    }

    /// Creates process-local (non-exported) physical storage for segment `index` and maps it.
    /// Consumes no POSIX file descriptor.
    pub fn create_segment_local(&mut self, index: usize) -> Result<()> {
        let bytes = self.require_unmapped_mappable(index)?;
        let reservation = crate::private::reserve(
            self.device,
            bytes as u64,
            crate::private::NvmlPresence::Counted,
        )?;
        let _window = crate::private::lock_device_window(self.device);
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let handle = create_local_allocation(self.device, bytes)?;
        reservation.mark_nvml_live();
        self.map_segment(index, bytes, SegmentBacking::Owned(Arc::new(handle)))?;
        self.segments[index].reservation = Some(reservation);
        Ok(())
    }

    /// Creates `bytes` of process-local physical storage at the start of segment `index` (leaving
    /// `[bytes, reserved)` unmapped), mirroring [`SegmentedMapping::create_within`].
    pub fn create_segment_within(&mut self, index: usize, bytes: usize) -> Result<()> {
        let reserved = self.require_unmapped_mappable(index)?;
        let granularity = HandleType::Descriptor.granularity(self.device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) || bytes > reserved {
            return Err(Error::invalid(format!(
                "segment {index} of {reserved} bytes cannot hold {bytes} bytes in multiples of \
                 the {granularity}-byte granularity"
            )));
        }
        let reservation = crate::private::reserve(
            self.device,
            bytes as u64,
            crate::private::NvmlPresence::Counted,
        )?;
        let _window = crate::private::lock_device_window(self.device);
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let handle = create_local_allocation(self.device, bytes)?;
        reservation.mark_nvml_live();
        self.map_segment(index, bytes, SegmentBacking::Owned(Arc::new(handle)))?;
        self.segments[index].reservation = Some(reservation);
        Ok(())
    }

    /// Imports an existing physical allocation from `descriptor` into segment `index` using a
    /// single `CUmemGenericAllocationHandle` mapped to both `kernel_range` (`ReadOnly` for
    /// [`SegmentKind::DualReadOnly`]) and `rw_range` (`ReadWrite`).
    pub fn import_segment(&mut self, index: usize, descriptor: &OwnedFd) -> Result<()> {
        let bytes = self.require_unmapped_mappable(index)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let handle = import_descriptor(descriptor.as_fd())?;
        self.map_segment(index, bytes, SegmentBacking::Owned(Arc::new(handle)))
    }

    /// Imports an existing physical allocation from a [`ShareableHandle`] (`Fabric` or
    /// `Descriptor`) into segment `index`.
    pub fn import_segment_handle(&mut self, index: usize, handle: &ShareableHandle) -> Result<()> {
        let bytes = self.require_unmapped_mappable(index)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let imported = handle.import()?;
        self.map_segment(index, bytes, SegmentBacking::Owned(Arc::new(imported)))
    }

    /// Maps every `(index, descriptor)` in `imports` in one context entry, using parallel
    /// descriptor import for large pools and coalescing contiguous `cuMemSetAccess` grants on both
    /// `kernel_range` and `rw_range`.
    pub fn import_segments(&mut self, imports: &[(usize, &OwnedFd)]) -> Result<()> {
        let mut placed = Vec::with_capacity(imports.len());
        for &(index, descriptor) in imports {
            let bytes = self.require_unmapped_mappable(index)?;
            let seg = &self.segments[index];
            placed.push((
                index,
                seg.kernel_offset,
                seg.rw_offset,
                bytes,
                seg.kind,
                seg.kernel_protection,
                descriptor,
            ));
        }
        if placed.is_empty() {
            return Ok(());
        }
        placed.sort_by_key(|&(_, kernel_offset, ..)| kernel_offset);
        if let Some(dup) = placed.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::invalid(format!(
                "duplicate segment index {} in import_segments",
                dup[0].0
            )));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let descriptors: Vec<&OwnedFd> = placed.iter().map(|entry| entry.6).collect();
        let imported = import_descriptors(self.device, &descriptors);

        let mut kernel_mapped: Vec<(usize, usize, Protection)> = Vec::with_capacity(placed.len());
        let mut rw_mapped: Vec<(usize, usize)> = Vec::new();
        let mut result = Ok(());

        for (&(index, kernel_offset, rw_offset, bytes, kind, protection, _), handle) in
            placed.iter().zip(imported)
        {
            let owned = match handle {
                Ok(owned) => owned,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            };
            let raw = owned.raw();
            let kernel_addr = self.kernel_address + kernel_offset as u64;
            let rw_target = if kind == SegmentKind::DualReadOnly {
                let rw_base = self.rw_address.ok_or_else(|| {
                    Error::invalid("DualReadOnly segment missing base-private rw reservation")
                })?;
                let rw_off = rw_offset
                    .ok_or_else(|| Error::invalid("DualReadOnly segment missing rw offset"))?;
                Some((rw_off, rw_base + rw_off as u64))
            } else {
                None
            };

            let kernel_region = match Region::map(self.device, kernel_addr, bytes) {
                Ok(region) => region,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            };
            let rw_region = match rw_target {
                Some((_, rw_addr)) => match Region::map(self.device, rw_addr, bytes) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        let _ = kernel_region.release_owned();
                        result = Err(error);
                        break;
                    }
                },
                None => None,
            };

            let map_kernel = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
                driver.check(
                    // SAFETY: `kernel_addr` lies inside `kernel_range`, unmapped, for `bytes`.
                    unsafe { driver.mem_map(kernel_addr, bytes, 0, raw, 0) },
                    "cuMemMap",
                )
            };
            if let Err(error) = map_kernel {
                if let Some(region) = rw_region {
                    let _ = region.release_owned();
                }
                let _ = kernel_region.release_owned();
                result = Err(error);
                break;
            }
            if let Some((rw_off, rw_addr)) = rw_target {
                let map_rw = {
                    let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
                    driver.check(
                        // SAFETY: `rw_addr` lies inside `rw_range`, unmapped, backed by the same handle.
                        unsafe { driver.mem_map(rw_addr, bytes, 0, raw, 0) },
                        "cuMemMap",
                    )
                };
                if let Err(error) = map_rw {
                    {
                        let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                        // SAFETY: unwind the kernel mapping we just made before dropping `owned`.
                        let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
                    }
                    if let Some(region) = rw_region {
                        let _ = region.release_owned();
                    }
                    let _ = kernel_region.release_owned();
                    result = Err(error);
                    break;
                }
                crate::trace::map(crate::trace::Range::Address(rw_addr));
                rw_mapped.push((rw_off, bytes));
            }
            let seg = &mut self.segments[index];
            seg.mapped = bytes;
            seg.backing = Some(SegmentBacking::Owned(Arc::new(owned)));
            seg.kernel_region = Some(kernel_region);
            seg.rw_region = rw_region;
            crate::trace::map(crate::trace::Range::Address(kernel_addr));
            kernel_mapped.push((kernel_offset, bytes, protection));
        }

        // Coalesce contiguous runs with matching protection on `kernel_range`.
        let mut kernel_runs: Vec<(usize, usize, Protection)> = Vec::new();
        for (offset, bytes, protection) in kernel_mapped {
            match kernel_runs.last_mut() {
                Some((start, len, prot)) if *start + *len == offset && *prot == protection => {
                    *len += bytes;
                }
                _ => kernel_runs.push((offset, bytes, protection)),
            }
        }
        for (offset, bytes, protection) in kernel_runs {
            let granted = grant_devices(
                self.kernel_address + offset as u64,
                bytes,
                &self.access,
                protection,
            );
            result = result.and(granted);
        }

        // Coalesce contiguous runs on `rw_range` (`ReadWrite` for `self.device` alone).
        if let Some(rw_base) = self.rw_address {
            rw_mapped.sort_by_key(|&(offset, _)| offset);
            let mut rw_runs: Vec<(usize, usize)> = Vec::new();
            for (offset, bytes) in rw_mapped {
                match rw_runs.last_mut() {
                    Some((start, len)) if *start + *len == offset => *len += bytes,
                    _ => rw_runs.push((offset, bytes)),
                }
            }
            for (offset, bytes) in rw_runs {
                let granted = grant_devices(
                    rw_base + offset as u64,
                    bytes,
                    &[self.device],
                    Protection::ReadWrite,
                );
                result = result.and(granted);
            }
        }

        result
    }

    /// Unmaps segment `index` from `kernel_range` (and `rw_range` if [`SegmentKind::DualReadOnly`])
    /// and synchronously releases its physical handle if unshared.
    pub fn release_segment(&mut self, index: usize) -> Result<()> {
        self.release_segments(&[index])
    }

    /// Unmaps every mapped segment in `indices` in one context entry and releases unshared handles
    /// Unmaps every mapped segment in `indices` in one context entry using coalesced
    /// `cuMemUnmap` calls per alias and releases their physical handles synchronously. Unmapped or
    /// [`SegmentKind::Guard`] segments in `indices` are no-ops once bounds are checked.
    pub fn release_segments(&mut self, indices: &[usize]) -> Result<()> {
        self.take_release_segments(indices)?.release()
    }

    /// Unmaps every mapped segment in `indices` in one context entry using coalesced
    /// `cuMemUnmap` calls per alias and returns their detached physical handles in a
    /// [`ReleasedSegments`] batch so callers can run `cuMemRelease` outside the mapping mutex.
    /// Unmapped or [`SegmentKind::Guard`] segments in `indices` are no-ops once bounds are
    /// checked.
    pub fn take_release_segments(&mut self, indices: &[usize]) -> Result<ReleasedSegments> {
        let mut has_mapped = false;
        for &index in indices {
            let Some(seg) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.backing.is_some() {
                has_mapped = true;
            }
        }
        if !has_mapped {
            return Ok(ReleasedSegments::empty(self.device));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut kernel_spans: Vec<(u64, usize)> = Vec::with_capacity(indices.len());
        let mut rw_spans: Vec<(u64, usize)> = Vec::with_capacity(indices.len());
        let mut kernel_trace: Vec<u64> = Vec::with_capacity(indices.len());
        let mut rw_trace: Vec<u64> = Vec::with_capacity(indices.len());
        let mut items: Vec<ReleasedItem> = Vec::with_capacity(indices.len());
        let mut result = Ok(());
        for &index in indices {
            let seg = &mut self.segments[index];
            if seg.backing.is_none() {
                continue;
            }
            // Ask the permission map before unmapping either alias; a refused segment stays
            // mapped with its backing held rather than freeing live memory early.
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            let rw_addr = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64));
            let mapped = seg.mapped;

            if let Some(region) = seg.rw_region.take()
                && let Err((region, error)) = region.release_owned()
            {
                seg.rw_region = Some(region);
                result = result.and(Err(error));
                continue;
            }
            if let Some(region) = seg.kernel_region.take()
                && let Err((region, error)) = region.release_owned()
            {
                seg.kernel_region = Some(region);
                if let Some(rw_addr) = rw_addr {
                    seg.rw_region = Region::map(self.device, rw_addr, mapped).ok();
                }
                result = result.and(Err(error));
                continue;
            }

            let Some(backing) = seg.backing.take() else {
                continue;
            };
            seg.mapped = seg.reserved;
            let reservation = seg.reservation.take();
            kernel_spans.push((kernel_addr, mapped));
            kernel_trace.push(kernel_addr);
            if let Some(rw_addr) = rw_addr {
                rw_spans.push((rw_addr, mapped));
                rw_trace.push(rw_addr);
            }
            items.push(ReleasedItem::Dual {
                backing,
                reservation,
            });
        }

        let rw_runs = coalesce_unmap_runs(rw_spans, UNMAP_CHUNK_BYTES);
        let kernel_runs = coalesce_unmap_runs(kernel_spans, UNMAP_CHUNK_BYTES);
        let rw_count = rw_runs.len();
        let kernel_count = kernel_runs.len();
        let mut rw_ok = true;
        for (idx, (rw_addr, bytes)) in rw_runs.into_iter().enumerate() {
            let unmapped_rw = {
                let _bg = crate::driver_gate::enter_background("vmm_unmap");
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[rw_addr, rw_addr + bytes)` is a contiguous mapped run in `rw_range`.
                driver.check(unsafe { driver.mem_unmap(rw_addr, bytes) }, "cuMemUnmap")
            };
            if unmapped_rw.is_err() {
                rw_ok = false;
            }
            result = result.and(unmapped_rw);
            if idx + 1 < rw_count || kernel_count > 0 {
                std::thread::yield_now();
            }
        }
        if rw_ok {
            for addr in rw_trace {
                crate::trace::release(crate::trace::Range::Address(addr));
                crate::trace::unmap(crate::trace::Range::Address(addr));
            }
        }
        let mut kernel_ok = true;
        for (idx, (kernel_addr, bytes)) in kernel_runs.into_iter().enumerate() {
            let unmapped_kernel = {
                let _bg = crate::driver_gate::enter_background("vmm_unmap");
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[kernel_addr, kernel_addr + bytes)` is a contiguous mapped run in `kernel_range`.
                driver.check(
                    unsafe { driver.mem_unmap(kernel_addr, bytes) },
                    "cuMemUnmap",
                )
            };
            if unmapped_kernel.is_err() {
                kernel_ok = false;
            }
            result = result.and(unmapped_kernel);
            if idx + 1 < kernel_count {
                std::thread::yield_now();
            }
        }
        if kernel_ok {
            for addr in kernel_trace {
                crate::trace::release(crate::trace::Range::Address(addr));
                crate::trace::unmap(crate::trace::Range::Address(addr));
            }
        }

        Ok(ReleasedSegments {
            device: self.device,
            unmap_result: result,
            items,
        })
    }

    /// Unmaps every mapped segment in `[start, start + count)` in one context entry, coalescing
    /// contiguous `cuMemUnmap` spans per alias, and returns their physical handles without
    /// releasing them. Requires an active primary context for `self.device`.
    fn unmap_range_backing_in_context(
        &mut self,
        driver: &Driver,
        start: usize,
        count: usize,
    ) -> Result<Vec<ParkedSegment>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let end = start
            .checked_add(count)
            .filter(|&end| end <= self.segments.len())
            .ok_or_else(|| {
                Error::invalid(format!(
                    "segment range [{start}, {start} + {count}) out of bounds ({})",
                    self.segments.len()
                ))
            })?;
        for idx in start..end {
            if self.segments[idx].backing.is_none() {
                return Err(Error::invalid(format!("segment {idx} is not mapped")));
            }
        }

        // Release every permission-map entry before unmapping any alias; roll back all already
        // released entries on refusal so live mappings stay consistent.
        let mut released_meta: Vec<(usize, u64, Option<u64>, usize)> = Vec::with_capacity(count);
        for idx in start..end {
            let seg = &mut self.segments[idx];
            let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
            let rw_addr = seg
                .rw_offset
                .and_then(|off| self.rw_address.map(|base| base + off as u64));
            let mapped = seg.mapped;

            if let Some(region) = seg.rw_region.take()
                && let Err((region, error)) = region.release_owned()
            {
                seg.rw_region = Some(region);
                for (prev_idx, prev_k, prev_rw, prev_len) in released_meta {
                    let prev = &mut self.segments[prev_idx];
                    prev.kernel_region = Region::map(self.device, prev_k, prev_len).ok();
                    if let Some(rw) = prev_rw {
                        prev.rw_region = Region::map(self.device, rw, prev_len).ok();
                    }
                }
                return Err(error);
            }
            if let Some(region) = seg.kernel_region.take()
                && let Err((region, error)) = region.release_owned()
            {
                seg.kernel_region = Some(region);
                if let Some(rw_addr) = rw_addr {
                    seg.rw_region = Region::map(self.device, rw_addr, mapped).ok();
                }
                for (prev_idx, prev_k, prev_rw, prev_len) in released_meta {
                    let prev = &mut self.segments[prev_idx];
                    prev.kernel_region = Region::map(self.device, prev_k, prev_len).ok();
                    if let Some(rw) = prev_rw {
                        prev.rw_region = Region::map(self.device, rw, prev_len).ok();
                    }
                }
                return Err(error);
            }
            released_meta.push((idx, kernel_addr, rw_addr, mapped));
        }

        let mut items = Vec::with_capacity(count);
        let mut kernel_spans: Vec<(u64, usize)> = Vec::with_capacity(count);
        let mut rw_spans: Vec<(u64, usize)> = Vec::with_capacity(count);
        let mut trace_addrs: Vec<u64> = Vec::with_capacity(count * 2);

        for (idx, kernel_addr, rw_addr, mapped) in released_meta {
            let seg = &mut self.segments[idx];
            let backing = seg
                .backing
                .take()
                .ok_or_else(|| Error::invalid(format!("segment {idx} is not mapped")))?;
            let reservation = seg.reservation.take();
            seg.mapped = seg.reserved;
            items.push(ParkedSegment {
                bytes: mapped,
                backing,
                reservation,
            });

            kernel_spans.push((kernel_addr, mapped));
            trace_addrs.push(kernel_addr);

            if let Some(rw_addr) = rw_addr {
                rw_spans.push((rw_addr, mapped));
                trace_addrs.push(rw_addr);
            }
        }

        // Coalesced `cuMemUnmap` in <= `UNMAP_CHUNK_BYTES` runs, releasing `driver_gate` between
        // chunks so live collective graph launches interleave without multi-hundred-ms stalls.
        let rw_runs = coalesce_unmap_runs(rw_spans, UNMAP_CHUNK_BYTES);
        let kernel_runs = coalesce_unmap_runs(kernel_spans, UNMAP_CHUNK_BYTES);
        let rw_count = rw_runs.len();
        let kernel_count = kernel_runs.len();
        for (idx, (rw_addr, bytes)) in rw_runs.into_iter().enumerate() {
            {
                let _bg = crate::driver_gate::enter_background("vmm_unmap");
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[rw_addr, rw_addr + bytes)` is a contiguous mapped run in `rw_range`.
                driver.check(unsafe { driver.mem_unmap(rw_addr, bytes) }, "cuMemUnmap")?;
            }
            if idx + 1 < rw_count || kernel_count > 0 {
                std::thread::yield_now();
            }
        }
        for (idx, (kernel_addr, bytes)) in kernel_runs.into_iter().enumerate() {
            {
                let _bg = crate::driver_gate::enter_background("vmm_unmap");
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                driver.check(
                    // SAFETY: `[kernel_addr, kernel_addr + bytes)` is a contiguous mapped run in `kernel_range`.
                    unsafe { driver.mem_unmap(kernel_addr, bytes) },
                    "cuMemUnmap",
                )?;
            }
            if idx + 1 < kernel_count {
                std::thread::yield_now();
            }
        }
        for addr in trace_addrs {
            crate::trace::release(crate::trace::Range::Address(addr));
            crate::trace::unmap(crate::trace::Range::Address(addr));
        }

        Ok(items)
    }

    /// Maps `items` into contiguous unmapped segments `[start, start + items.len())` inside an
    /// active primary context, issuing one coalesced `cuMemSetAccess` per contiguous protection
    /// run on each alias. Caller has validated bounds, unmapped state, and matching byte lengths.
    fn map_range_backing_in_context(
        &mut self,
        driver: &Driver,
        start: usize,
        items: Vec<ParkedSegment>,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let mut kernel_mapped: Vec<(usize, usize, Protection)> = Vec::with_capacity(items.len());
        let mut rw_mapped: Vec<(usize, usize)> = Vec::new();

        for (mapped_count, item) in items.into_iter().enumerate() {
            let index = start + mapped_count;
            let bytes = item.bytes;
            let seg = &self.segments[index];
            let kernel_offset = seg.kernel_offset;
            let kernel_addr = self.kernel_address + kernel_offset as u64;
            let kernel_protection = seg.kernel_protection;
            let rw_target = if seg.kind == SegmentKind::DualReadOnly {
                let rw_base = self.rw_address.ok_or_else(|| {
                    Error::invalid("DualReadOnly segment missing base-private rw reservation")
                })?;
                let rw_off = seg
                    .rw_offset
                    .ok_or_else(|| Error::invalid("DualReadOnly segment missing rw offset"))?;
                Some((rw_off, rw_base + rw_off as u64))
            } else {
                None
            };

            let kernel_region = match Region::map(self.device, kernel_addr, bytes) {
                Ok(region) => region,
                Err(error) => {
                    let _ = self.unmap_range_backing_in_context(driver, start, mapped_count);
                    return Err(error);
                }
            };
            let rw_region = match rw_target {
                Some((_, rw_addr)) => match Region::map(self.device, rw_addr, bytes) {
                    Ok(region) => Some(region),
                    Err(error) => {
                        let _ = kernel_region.release_owned();
                        let _ = self.unmap_range_backing_in_context(driver, start, mapped_count);
                        return Err(error);
                    }
                },
                None => None,
            };

            let spans = match item.backing.map_spans(bytes) {
                Ok(spans) => spans,
                Err(error) => {
                    if let Some(region) = rw_region {
                        let _ = region.release_owned();
                    }
                    let _ = kernel_region.release_owned();
                    let _ = self.unmap_range_backing_in_context(driver, start, mapped_count);
                    return Err(error);
                }
            };
            if let Err(error) = map_contiguous_spans(driver, kernel_addr, &spans) {
                if let Some(region) = rw_region {
                    let _ = region.release_owned();
                }
                let _ = kernel_region.release_owned();
                let _ = self.unmap_range_backing_in_context(driver, start, mapped_count);
                return Err(error);
            }
            if let Some((rw_off, rw_addr)) = rw_target {
                if let Err(error) = map_contiguous_spans(driver, rw_addr, &spans) {
                    {
                        let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                        // SAFETY: unwind kernel mapping made immediately above.
                        let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
                    }
                    if let Some(region) = rw_region {
                        let _ = region.release_owned();
                    }
                    let _ = kernel_region.release_owned();
                    let _ = self.unmap_range_backing_in_context(driver, start, mapped_count);
                    return Err(error);
                }
                crate::trace::map(crate::trace::Range::Address(rw_addr));
                rw_mapped.push((rw_off, bytes));
            }
            let seg = &mut self.segments[index];
            seg.mapped = bytes;
            seg.backing = Some(item.backing);
            seg.reservation = item.reservation;
            seg.kernel_region = Some(kernel_region);
            seg.rw_region = rw_region;
            crate::trace::map(crate::trace::Range::Address(kernel_addr));
            kernel_mapped.push((kernel_offset, bytes, kernel_protection));
        }

        // Coalesce contiguous runs with matching protection on `kernel_range` -> 1 `cuMemSetAccess`.
        let mut kernel_runs: Vec<(usize, usize, Protection)> = Vec::new();
        for (offset, bytes, protection) in kernel_mapped {
            match kernel_runs.last_mut() {
                Some((run_start, run_len, prot))
                    if *run_start + *run_len == offset && *prot == protection =>
                {
                    *run_len += bytes;
                }
                _ => kernel_runs.push((offset, bytes, protection)),
            }
        }
        for (offset, bytes, protection) in kernel_runs {
            grant_devices(
                self.kernel_address + offset as u64,
                bytes,
                &self.access,
                protection,
            )?;
        }

        // Coalesce contiguous runs on `rw_range` -> 1 `cuMemSetAccess`.
        if let Some(rw_base) = self.rw_address {
            let mut rw_runs: Vec<(usize, usize)> = Vec::new();
            for (offset, bytes) in rw_mapped {
                match rw_runs.last_mut() {
                    Some((run_start, run_len)) if *run_start + *run_len == offset => {
                        *run_len += bytes;
                    }
                    _ => rw_runs.push((offset, bytes)),
                }
            }
            for (offset, bytes) in rw_runs {
                grant_devices(
                    rw_base + offset as u64,
                    bytes,
                    &[self.device],
                    Protection::ReadWrite,
                )?;
            }
        }

        Ok(())
    }

    /// Migrates `count` contiguous mapped segments `[src_start, src_start + count)` directly into
    /// unmapped segments `[dst_start, dst_start + count)` in LIFO tail order using one context
    /// entry, one coalesced `cuMemUnmap` per alias, and one coalesced `cuMemSetAccess` per alias
    /// (zero physical HBM allocation/deallocation churn).
    ///
    /// The caller has observed every device access to `[src_start, src_start + count)` drained
    /// before calling.
    pub fn move_segments_range(
        &mut self,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let src_end = src_start
            .checked_add(count)
            .filter(|&end| end <= self.segments.len())
            .ok_or_else(|| {
                Error::invalid(format!(
                    "source range [{src_start}, {src_start} + {count}) out of bounds ({})",
                    self.segments.len()
                ))
            })?;
        let dst_end = dst_start
            .checked_add(count)
            .filter(|&end| end <= self.segments.len())
            .ok_or_else(|| {
                Error::invalid(format!(
                    "destination range [{dst_start}, {dst_start} + {count}) out of bounds ({})",
                    self.segments.len()
                ))
            })?;
        if src_start < dst_end && dst_start < src_end {
            return Err(Error::invalid(format!(
                "source range [{src_start}, {src_end}) overlaps destination [{dst_start}, {dst_end})"
            )));
        }
        for k in 0..count {
            let src_idx = src_start + count - 1 - k;
            let dst_idx = dst_start + k;
            let target_bytes = self.require_unmapped_mappable(dst_idx)?;
            let src = &self.segments[src_idx];
            if src.backing.is_none() {
                return Err(Error::invalid(format!("segment {src_idx} is not mapped")));
            }
            if src.mapped != target_bytes {
                return Err(Error::invalid(format!(
                    "cannot move segment {src_idx} ({} bytes) into segment {dst_idx} \
                     ({target_bytes} bytes)",
                    src.mapped
                )));
            }
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut items = self.unmap_range_backing_in_context(driver, src_start, count)?;
        // Reverse so tail segments move in LIFO stack order (`src_end - 1` -> `dst_start`).
        items.reverse();
        self.map_range_backing_in_context(driver, dst_start, items)
    }

    /// Migrates the physical backing of mapped segment `from` directly into unmapped segment `to`
    /// of identical byte length without freeing or reallocating physical GPU memory.
    ///
    /// The caller has drained all device accesses to `from` before calling.
    pub fn move_segment(&mut self, from: usize, to: usize) -> Result<()> {
        self.move_segments_range(from, to, 1)
    }

    /// Unmaps `count` contiguous mapped segments `[start, start + count)` in one context entry
    /// with coalesced `cuMemUnmap` and parks their physical handles in the free pool.
    ///
    /// `reverse = true` pushes in LIFO tail-retirement order (`start + count - 1` down to `start`);
    /// `reverse = false` pushes in ascending slot order (`start` up to `start + count - 1`).
    pub fn park_range(
        &mut self,
        start: usize,
        count: usize,
        front: bool,
        reverse: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut items = self.unmap_range_backing_in_context(driver, start, count)?;
        if reverse {
            items.reverse();
        }
        for parked in items {
            if front {
                self.parked.push_front(parked);
            } else {
                self.parked.push_back(parked);
            }
        }
        Ok(())
    }

    /// Unmaps mapped segment `from` and parks its physical handle in the free pool
    /// (`front = true` pushes to the low-ordinal `ImmutableArena` end; `front = false` pushes to
    /// the high-ordinal `MutableArena` end).
    pub fn park_segment(&mut self, from: usize, front: bool) -> Result<()> {
        self.park_range(from, 1, front, false)
    }

    /// Pops `count` parked physical handles from the free pool (`front = true` for
    /// `ImmutableArena`, `front = false` for `MutableArena`) and maps them into contiguous
    /// unmapped segments `[start, start + count)` in one context entry with one coalesced
    /// `cuMemSetAccess` per alias.
    pub fn map_parked_range(&mut self, start: usize, count: usize, front: bool) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if self.parked.len() < count {
            return Err(Error::invalid(format!(
                "dual mapping free pool has only {} parked segments (requested {count})",
                self.parked.len()
            )));
        }
        let indices: Vec<usize> = if front {
            (0..count).collect()
        } else {
            (0..count).map(|k| self.parked.len() - 1 - k).collect()
        };
        self.map_parked_indices(start, &indices)
    }

    /// Extracts the parked physical handles at `parked_indices` (distinct pre-operation indices
    /// into `self.parked`, in exact mapping order) and maps them into contiguous unmapped segments
    /// `[start, start + parked_indices.len())` in one context entry with one coalesced
    /// `cuMemSetAccess` per alias, preserving the relative order of all remaining parked handles.
    pub fn map_parked_indices(&mut self, start: usize, parked_indices: &[usize]) -> Result<()> {
        let count = parked_indices.len();
        if count == 0 {
            return Ok(());
        }
        let mut seen = vec![false; self.parked.len()];
        for (k, &parked_idx) in parked_indices.iter().enumerate() {
            let dst_idx = start + k;
            let target_bytes = self.require_unmapped_mappable(dst_idx)?;
            if parked_idx >= self.parked.len() {
                return Err(Error::invalid(format!(
                    "parked segment index {parked_idx} out of bounds for {} parked segments",
                    self.parked.len()
                )));
            }
            if seen[parked_idx] {
                return Err(Error::invalid(format!(
                    "duplicate parked segment index {parked_idx} in map_parked_indices"
                )));
            }
            seen[parked_idx] = true;
            let got = self.parked[parked_idx].bytes;
            if got != target_bytes {
                return Err(Error::invalid(format!(
                    "parked segment ({got} bytes) does not match target segment {dst_idx} \
                     ({target_bytes} bytes)"
                )));
            }
        }

        // Acquire driver context before mutating `self.parked` so a context or driver error leaves
        // every parked handle intact (`DriverHostStateSync`, `NoHandleLeak`).
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        // Move selected handles out in O(parked.len()) while keeping all unchosen handles in their
        // exact relative order.
        let mut slots: Vec<Option<ParkedSegment>> = self.parked.drain(..).map(Some).collect();
        let mut items = Vec::with_capacity(count);
        for &parked_idx in parked_indices {
            if let Some(parked) = slots[parked_idx].take() {
                items.push(parked);
            }
        }
        for parked in slots.into_iter().flatten() {
            self.parked.push_back(parked);
        }

        self.map_range_backing_in_context(driver, start, items)
    }

    /// Pops one parked physical handle from the free pool (`front = true` for `ImmutableArena`,
    /// `front = false` for `MutableArena`) and maps it at unmapped segment `to`.
    pub fn map_parked_segment(&mut self, to: usize, front: bool) -> Result<()> {
        self.map_parked_range(to, 1, front)
    }

    /// Releases up to `count` parked physical handles from the shared free pool (`front = false`
    /// pops from the back first) and returns how many handles were released.
    pub fn release_parked(&mut self, count: usize, front: bool) -> Result<usize> {
        let (n, batch) = self.take_release_parked(count, front);
        batch.release().map(|()| n)
    }

    /// Detaches up to `count` parked physical handles from the shared free pool (`front = false`
    /// pops from the back first) into a [`ReleasedSegments`] batch so callers can run
    /// `cuMemRelease` outside the mapping mutex.
    pub fn take_release_parked(&mut self, count: usize, front: bool) -> (usize, ReleasedSegments) {
        let n = count.min(self.parked.len());
        if n == 0 {
            return (0, ReleasedSegments::empty(self.device));
        }
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            let Some(parked) = (if front {
                self.parked.pop_front()
            } else {
                self.parked.pop_back()
            }) else {
                break;
            };
            items.push(ReleasedItem::Dual {
                backing: parked.backing,
                reservation: parked.reservation,
            });
        }
        let count = items.len();
        (
            count,
            ReleasedSegments {
                device: self.device,
                unmap_result: Ok(()),
                items,
            },
        )
    }

    /// Releases parked physical handles at the given indices in `self.parked` (deduplicated and
    /// removed in descending index order so indices stay stable) and returns how many handles were
    /// released.
    pub fn release_parked_indices(&mut self, indices: &[usize]) -> Result<usize> {
        let (released, batch) = self.take_release_parked_indices(indices);
        batch.release().map(|()| released)
    }

    /// Detaches parked physical handles at the given indices in `self.parked` (deduplicated and
    /// removed in descending index order so indices stay stable) into a [`ReleasedSegments`] batch
    /// so callers can run `cuMemRelease` outside the mapping mutex.
    pub fn take_release_parked_indices(&mut self, indices: &[usize]) -> (usize, ReleasedSegments) {
        if indices.is_empty() {
            return (0, ReleasedSegments::empty(self.device));
        }
        let mut sorted: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&idx| idx < self.parked.len())
            .collect();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.dedup();
        if sorted.is_empty() {
            return (0, ReleasedSegments::empty(self.device));
        }
        let mut items = Vec::with_capacity(sorted.len());
        for idx in sorted {
            if let Some(parked) = self.parked.remove(idx) {
                items.push(ReleasedItem::Dual {
                    backing: parked.backing,
                    reservation: parked.reservation,
                });
            }
        }
        let released = items.len();
        (
            released,
            ReleasedSegments {
                device: self.device,
                unmap_result: Ok(()),
                items,
            },
        )
    }

    /// Number of unmapped physical handles currently held in the shared free pool.
    pub fn parked_count(&self) -> usize {
        self.parked.len()
    }

    /// Changes the kernel-facing access protection of a mapped [`SegmentKind::ReadWrite`] segment
    /// in place (`cuMemSetAccess`), once the permission map authorizes the change under `quiet`
    /// (e.g. freezing a single-arena KV pool to [`Protection::ReadOnly`] during `"trial"` mode and
    /// restoring it on commit/rollback).
    ///
    /// Refuses [`SegmentKind::Guard`] and [`SegmentKind::DualReadOnly`] segments so a hardware
    /// read-only dual-mapped segment can never be weakened to writable on its kernel VA.
    pub fn protect_segment(
        &mut self,
        index: usize,
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        self.protect_segments(&[index], protection, quiet)
    }

    /// Changes the kernel-facing access protection of every mapped [`SegmentKind::ReadWrite`]
    /// segment in `indices` in one context entry, authorized through the permission map under
    /// `quiet` and coalescing contiguous mapped runs into a single `cuMemSetAccess` call per run
    /// so freezing/thawing a multi-GiB arena during `"trial"` mode avoids per-segment driver
    /// overhead.
    ///
    /// Validates every index before issuing any driver call: refuses out-of-range, unmapped,
    /// [`SegmentKind::Guard`], and [`SegmentKind::DualReadOnly`] segments.
    pub fn protect_segments(
        &mut self,
        indices: &[usize],
        protection: Protection,
        quiet: &Quiet,
    ) -> Result<()> {
        let mut selected: Vec<(usize, usize, usize)> = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(seg) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if seg.kind != SegmentKind::ReadWrite {
                return Err(Error::invalid(format!(
                    "segment {index} has role {:?}: only ReadWrite segments support protect_segments",
                    seg.kind
                )));
            }
            if seg.backing.is_none() {
                return Err(Error::invalid(format!("segment {index} is not mapped")));
            }
            selected.push((seg.kernel_offset, seg.mapped, index));
        }
        if selected.is_empty() {
            return Ok(());
        }
        selected.sort_unstable_by_key(|&(offset, _, _)| offset);
        selected.dedup_by_key(|entry| entry.0);

        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &(offset, bytes, _) in &selected {
            match runs.last_mut() {
                Some((start, len)) if *start + *len == offset => *len += bytes,
                _ => runs.push((offset, bytes)),
            }
        }

        let regions: Vec<&Region> = selected
            .iter()
            .map(|&(_, _, index)| {
                self.segments[index].kernel_region.as_ref().ok_or_else(|| {
                    Error::invalid(format!("mapped segment {index} lacks a permission region"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Region::rebind_many(&regions, quiet, || {
            let context = PrimaryContext::retain(self.device)?;
            let _guard = context.enter()?;
            for &(offset, bytes) in &runs {
                grant_devices(
                    self.kernel_address + offset as u64,
                    bytes,
                    &self.access,
                    protection,
                )?;
            }
            Ok(())
        })?;

        for &(offset, _, index) in &selected {
            crate::trace::remap(crate::trace::Range::Address(
                self.kernel_address + offset as u64,
            ));
            self.segments[index].kernel_protection = protection;
        }
        Ok(())
    }

    /// Kernel-facing [`Lease`] covering the entire reserved kernel VA range `[kernel_address,
    /// kernel_address + kernel_len)` and keeping this [`DualMapping`] alive until every lease
    /// drops.
    pub fn kernel_lease(self: &Arc<Self>) -> Lease {
        // SAFETY: `Arc<Self>` keeps `self` and its VA ranges alive until every lease drops.
        unsafe { self.kernel_lease_with(Arc::clone(self)) }
    }

    /// Kernel-facing [`Lease`] covering the entire reserved kernel VA range, sharing `owner`.
    ///
    /// # Safety
    ///
    /// `owner` must keep this [`DualMapping`] alive for at least as long as any clone of `owner`
    /// exists (for example, `Arc<Storage>` holding `Mutex<DualMapping>`).
    pub unsafe fn kernel_lease_with<T: Any + Send + Sync>(&self, owner: Arc<T>) -> Lease {
        let range = DeviceRange::new(
            DevicePtr::from_address(self.kernel_address),
            self.kernel_bytes,
        );
        // SAFETY: forwarded from caller's `owner` lifetime guarantee.
        unsafe { Lease::new(owner, range) }
    }

    /// Kernel-facing [`Lease`] narrowed to segment `index` (`ReadOnly` for
    /// [`SegmentKind::DualReadOnly`], `ReadWrite` for [`SegmentKind::ReadWrite`]). Refuses
    /// [`SegmentKind::Guard`] and unmapped segments.
    pub fn segment_ro_lease(self: &Arc<Self>, index: usize) -> Result<Lease> {
        // SAFETY: `Arc<Self>` keeps `self` alive until every lease drops.
        unsafe { self.segment_ro_lease_with(Arc::clone(self), index) }
    }

    /// Kernel-facing [`Lease`] narrowed to segment `index`, sharing `owner`.
    ///
    /// # Safety
    ///
    /// As [`Self::kernel_lease_with`].
    pub unsafe fn segment_ro_lease_with<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        index: usize,
    ) -> Result<Lease> {
        let Some(seg) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind == SegmentKind::Guard {
            return Err(Error::invalid(format!(
                "segment {index} is a Guard hole and cannot be leased"
            )));
        }
        if seg.backing.is_none() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let range = DeviceRange::new(
            DevicePtr::from_address(self.kernel_address + seg.kernel_offset as u64),
            seg.mapped,
        );
        // SAFETY: forwarded from caller's `owner` lifetime guarantee.
        Ok(unsafe { Lease::new(owner, range) })
    }

    /// Base-private [`Lease<ReadWrite>`] for [`SegmentKind::DualReadOnly`] segment `index`.
    ///
    /// The returned [`Lease<ReadWrite>`] cannot be converted into a kernel-facing [`Lease`],
    /// [`DevicePtr`], `ops::Tensor`, or `Handles<ObjectEntry>`.
    pub fn segment_write_lease(self: &Arc<Self>, index: usize) -> Result<Lease<ReadWrite>> {
        // SAFETY: `Arc<Self>` keeps `self` alive until every write lease drops.
        unsafe { self.segment_write_lease_with(Arc::clone(self), index) }
    }

    /// Base-private [`Lease<ReadWrite>`] for [`SegmentKind::DualReadOnly`] segment `index`,
    /// sharing `owner`.
    ///
    /// # Safety
    ///
    /// As [`Self::kernel_lease_with`].
    pub unsafe fn segment_write_lease_with<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        index: usize,
    ) -> Result<Lease<ReadWrite>> {
        let Some(seg) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind != SegmentKind::DualReadOnly {
            return Err(Error::invalid(format!(
                "segment {index} has role {:?}, not DualReadOnly",
                seg.kind
            )));
        }
        if seg.backing.is_none() {
            return Err(Error::invalid(format!("segment {index} is not mapped")));
        }
        let rw_base = self
            .rw_address
            .ok_or_else(|| Error::invalid("dual mapping holds no write alias"))?;
        let rw_offset = seg
            .rw_offset
            .ok_or_else(|| Error::invalid(format!("segment {index} has no write alias offset")))?;
        let range = DeviceRange::new(
            DevicePtr::from_address(rw_base + rw_offset as u64),
            seg.mapped,
        );
        // SAFETY: `range` lies exclusively in `rw_range` (`ReadWrite`), owned by `owner`.
        Ok(unsafe { Lease::<ReadWrite>::new_read_write(owner, range) })
    }

    /// Base-private [`Lease<ReadWrite>`] corresponding to kernel-range byte span
    /// `[kernel_offset, kernel_offset + bytes)`, validated to lie entirely within a contiguous
    /// mapped [`SegmentKind::DualReadOnly`] run (supporting multi-segment blocks straddling 2 MiB
    /// boundaries in `ImmutableArena`).
    pub fn write_lease_at(
        self: &Arc<Self>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        // SAFETY: `Arc<Self>` keeps `self` alive until every write lease drops.
        unsafe { self.write_lease_at_with(Arc::clone(self), kernel_offset, bytes) }
    }

    /// Base-private [`Lease<ReadWrite>`] for `[kernel_offset, kernel_offset + bytes)`, sharing
    /// `owner`.
    ///
    /// # Safety
    ///
    /// As [`Self::kernel_lease_with`].
    pub unsafe fn write_lease_at_with<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        let rw_base = self
            .rw_address
            .ok_or_else(|| Error::invalid("dual mapping holds no write alias"))?;
        let (rw_offset, len) = resolve_write_span_offsets(&self.segments, kernel_offset, bytes)?;
        let range = DeviceRange::new(DevicePtr::from_address(rw_base + rw_offset), len);
        // SAFETY: `range` lies inside mapped contiguous `DualReadOnly` segments of `rw_range`.
        Ok(unsafe { Lease::<ReadWrite>::new_read_write(owner, range) })
    }

    /// Validates that segment `index` exists, is not a [`SegmentKind::Guard`] hole, and is not
    /// currently mapped, returning its reserved byte length.
    fn require_unmapped_mappable(&self, index: usize) -> Result<usize> {
        let Some(seg) = self.segments.get(index) else {
            return Err(Error::invalid(format!("segment {index} does not exist")));
        };
        if seg.kind == SegmentKind::Guard {
            return Err(Error::invalid(format!(
                "segment {index} is a Guard hole and cannot be mapped"
            )));
        }
        if seg.backing.is_some() {
            return Err(Error::invalid(format!("segment {index} is mapped already")));
        }
        Ok(seg.reserved)
    }

    /// Maps `backing` for `bytes` into `kernel_range` (and into `rw_range` if
    /// [`SegmentKind::DualReadOnly`]) with `self.device`'s primary context current, authorized
    /// first by the permission map. Unwinds any partial mapping and region on error so no
    /// ungranted VA remains mapped.
    fn map_segment(&mut self, index: usize, bytes: usize, backing: SegmentBacking) -> Result<()> {
        let driver = driver()?;
        let spans = backing.map_spans(bytes)?;
        let (kernel_offset, rw_offset, kind, kernel_protection) = {
            let seg = &self.segments[index];
            (
                seg.kernel_offset,
                seg.rw_offset,
                seg.kind,
                seg.kernel_protection,
            )
        };
        let kernel_addr = self.kernel_address + kernel_offset as u64;
        let rw_addr = if kind == SegmentKind::DualReadOnly {
            let rw_base = self.rw_address.ok_or_else(|| {
                Error::invalid("DualReadOnly segment missing base-private rw reservation")
            })?;
            let rw_off = rw_offset
                .ok_or_else(|| Error::invalid("DualReadOnly segment missing rw offset"))?;
            Some(rw_base + rw_off as u64)
        } else {
            None
        };

        let kernel_region = Region::map(self.device, kernel_addr, bytes)?;
        let rw_region = match rw_addr {
            Some(addr) => match Region::map(self.device, addr, bytes) {
                Ok(region) => Some(region),
                Err(error) => {
                    let _ = kernel_region.release_owned();
                    return Err(error);
                }
            },
            None => None,
        };

        let unwind_regions = |k: Region, r: Option<Region>| {
            if let Some(region) = r {
                let _ = region.release_owned();
            }
            let _ = k.release_owned();
        };

        if let Err(error) = {
            let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
            map_contiguous_spans(driver, kernel_addr, &spans)
        } {
            unwind_regions(kernel_region, rw_region);
            return Err(error);
        }
        if let Err(error) = {
            let _gate = crate::driver_gate::enter_driver_op("cuMemSetAccess");
            grant_devices(kernel_addr, bytes, &self.access, kernel_protection)
        } {
            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
            // SAFETY: unwind the fresh mapping before `backing` drops.
            let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
            unwind_regions(kernel_region, rw_region);
            return Err(error);
        }

        if let Some(rw_addr) = rw_addr {
            if let Err(error) = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
                map_contiguous_spans(driver, rw_addr, &spans)
            } {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: unwind kernel mapping before `backing` drops.
                let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
                unwind_regions(kernel_region, rw_region);
                return Err(error);
            }
            if let Err(error) = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemSetAccess");
                grant_devices(rw_addr, bytes, &[self.device], Protection::ReadWrite)
            } {
                let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: unwind the fresh `rw_addr` mapping before `backing` drops.
                let _ = unsafe { driver.mem_unmap(rw_addr, bytes) };
                // SAFETY: unwind the fresh `kernel_addr` mapping before `backing` drops.
                let _ = unsafe { driver.mem_unmap(kernel_addr, bytes) };
                unwind_regions(kernel_region, rw_region);
                return Err(error);
            }
            crate::trace::map(crate::trace::Range::Address(rw_addr));
        }

        crate::trace::map(crate::trace::Range::Address(kernel_addr));
        let seg = &mut self.segments[index];
        seg.mapped = bytes;
        seg.backing = Some(backing);
        seg.kernel_region = Some(kernel_region);
        seg.rw_region = rw_region;
        Ok(())
    }
}

impl Drop for DualMapping {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        // Authorize every segment's unmap through the permission map before deferring it to the
        // reclaimer. Defer all RW unmaps into `rw_range` (dropped first) and all kernel unmaps +
        // unshared physical handles into `kernel_range` (dropped second), preserving strict FIFO
        // unmap before release with zero per-segment closure fanout. A refused unmap leaks the
        // segment and its enclosing reservation rather than freeing live addresses early.
        let mut rw_leaked = false;
        let mut kernel_leaked = false;

        for seg in &mut self.segments {
            if seg.kind == SegmentKind::Guard {
                if let Some(region) = seg.kernel_region.take()
                    && region.release_owned().is_err()
                {
                    kernel_leaked = true;
                }
                continue;
            }
            let Some(backing) = seg.backing.take() else {
                continue;
            };

            let mut seg_rw_refused = false;
            if let Some(region) = seg.rw_region.take()
                && region.release_owned().is_err()
            {
                seg_rw_refused = true;
                rw_leaked = true;
            } else if let (Some(rw_range), Some(rw_base), Some(rw_off)) =
                (self.rw_range.as_mut(), self.rw_address, seg.rw_offset)
            {
                let rw_addr = rw_base + rw_off as u64;
                let range = crate::trace::Range::Address(rw_addr);
                crate::trace::release(range);
                crate::trace::unmap_dropped(range);
                rw_range.defer_unmap(rw_addr, seg.mapped);
            }

            let mut seg_kernel_refused = false;
            if let Some(region) = seg.kernel_region.take()
                && region.release_owned().is_err()
            {
                seg_kernel_refused = true;
                kernel_leaked = true;
            } else {
                let kernel_addr = self.kernel_address + seg.kernel_offset as u64;
                let range = crate::trace::Range::Address(kernel_addr);
                crate::trace::release(range);
                crate::trace::unmap_dropped(range);
                self.kernel_range.defer_unmap(kernel_addr, seg.mapped);
            }

            if seg_rw_refused || seg_kernel_refused {
                // Keep the physical handle and its private reservation alive for the process's
                // life when either alias was refused unmap.
                reclaim::quarantine((backing, seg.reservation.take()));
                continue;
            }

            defer_backing(&mut self.kernel_range, backing, seg.reservation.take());
        }
        for parked in self.parked.drain(..) {
            defer_backing(&mut self.kernel_range, parked.backing, parked.reservation);
        }

        if rw_leaked && let Some(rw_range) = self.rw_range.as_mut() {
            rw_range.disarm();
        }
        if kernel_leaked {
            self.kernel_range.disarm();
        }
    }
}

/// Maximum bytes unmapped in a single `cuMemUnmap` call (32 MiB), bounding each
/// [`crate::driver_gate::enter_driver_op`] hold so collective graph launches interleave promptly.
const UNMAP_CHUNK_BYTES: usize = 32 << 20;

/// Number of `cuMemRelease` operations batched per [`crate::driver_gate::enter_driver_op`] entry.
const RELEASE_DRIVER_BATCH: usize = 16;

/// Coalesces an arbitrary set of `(address, bytes)` virtual-address spans into sorted contiguous
/// runs capped at `max_run_bytes` (without ever splitting an individual span) so `cuMemUnmap`
/// amortizes TLB shootdowns while bounding each [`crate::driver_gate::enter_driver_op`] hold.
fn coalesce_unmap_runs(mut spans: Vec<(u64, usize)>, max_run_bytes: usize) -> Vec<(u64, usize)> {
    spans.retain(|&(_, len)| len > 0);
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable_by_key(|&(addr, _)| addr);
    let cap = max_run_bytes.max(1);
    let mut runs: Vec<(u64, usize)> = Vec::with_capacity(spans.len());
    for (addr, len) in spans {
        match runs.last_mut() {
            Some((run_addr, run_len))
                if run_addr.checked_add(*run_len as u64) == Some(addr)
                    && run_len.checked_add(len).is_some_and(|total| total <= cap) =>
            {
                *run_len += len;
            }
            _ => runs.push((addr, len)),
        }
    }
    runs
}

enum ReleasedItem {
    Dual {
        backing: SegmentBacking,
        reservation: Option<crate::private::PrivateReservation>,
    },
    Single {
        handle: Arc<OwnedAllocationHandle>,
        created: Option<Arc<PhysicalAllocation>>,
        reservation: Option<crate::private::PrivateReservation>,
    },
}

/// Already-unmapped physical handles detached from a [`SegmentedMapping`] or [`DualMapping`].
///
/// Calling [`Self::release`] runs `cuMemRelease` outside the mapping mutex so concurrent decode
/// and transfer threads are never blocked on physical handle release. Dropping a non-empty batch
/// without calling [`Self::release`] still releases every handle cleanly.
pub struct ReleasedSegments {
    device: DeviceId,
    unmap_result: Result<()>,
    items: Vec<ReleasedItem>,
}

impl ReleasedSegments {
    fn empty(device: DeviceId) -> Self {
        Self {
            device,
            unmap_result: Ok(()),
            items: Vec::new(),
        }
    }

    /// Runs `cuMemRelease` on every detached handle in batches of [`RELEASE_DRIVER_BATCH`] per
    /// `driver_gate` entry (yielding cooperatively between batches) and drops each private
    /// reservation only after its handle returns to the driver.
    pub fn release(mut self) -> Result<()> {
        self.release_in_place()
    }

    fn release_in_place(&mut self) -> Result<()> {
        let mut result = std::mem::replace(&mut self.unmap_result, Ok(()));
        let mut items = std::mem::take(&mut self.items);
        if items.is_empty() {
            return result;
        }
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return result.and(Err(error)),
        };
        let mut drained = items.drain(..);
        let mut reservations = Vec::with_capacity(RELEASE_DRIVER_BATCH);
        loop {
            let mut batch_count = 0usize;
            let batch_result = {
                let _bg = crate::driver_gate::enter_background("vmm_release");
                let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                let mut batch_res = Ok(());
                for item in drained.by_ref().take(RELEASE_DRIVER_BATCH) {
                    batch_count += 1;
                    match item {
                        ReleasedItem::Dual {
                            backing,
                            reservation,
                        } => {
                            batch_res =
                                batch_res.and(release_backing_locked(self.device, driver, backing));
                            if let Some(res) = reservation {
                                reservations.push(res);
                            }
                        }
                        ReleasedItem::Single {
                            handle,
                            created,
                            reservation,
                        } => {
                            if let Some(owned) = Arc::into_inner(handle) {
                                // SAFETY: this was the last segment referencing the imported handle.
                                let released = driver.check(
                                    unsafe { driver.mem_release(owned.into_raw()) },
                                    "cuMemRelease",
                                );
                                batch_res = batch_res.and(released);
                            }
                            if let Some(created) = created {
                                // Release the creating handle synchronously when this mapping is
                                // its last owner, avoiding a flood of per-segment reclaimer
                                // closures.
                                if let Some(mut unique) = Arc::into_inner(created) {
                                    let (creating, created_bytes) = unique.take_created();
                                    if let Some(creating) = creating {
                                        // SAFETY: `unique` was the sole owner of the creating
                                        // handle.
                                        let creating_released = driver.check(
                                            unsafe { driver.mem_release(creating) },
                                            "cuMemRelease",
                                        );
                                        if creating_released.is_ok() && created_bytes > 0 {
                                            count_created(self.device, created_bytes, false);
                                        }
                                        batch_res = batch_res.and(creating_released);
                                    }
                                    drop(unique);
                                }
                            }
                            if let Some(res) = reservation {
                                reservations.push(res);
                            }
                        }
                    }
                }
                batch_res
            };
            result = result.and(batch_result);
            // Drop reservations strictly after `cuMemRelease` completes and outside `driver_gate`
            // so `Item::Private` lowers only once physical HBM has returned to the driver.
            reservations.clear();
            if batch_count < RELEASE_DRIVER_BATCH {
                break;
            }
            std::thread::yield_now();
        }
        result
    }
}

impl Drop for ReleasedSegments {
    fn drop(&mut self) {
        if !self.items.is_empty() {
            let _ = self.release_in_place();
        }
    }
}

/// Immediately releases an already-unmapped physical handle (`cuMemRelease` + `count_created`)
/// while the caller already holds `driver_gate`. Shared slab handles whose [`crate::runtime::SlabPool`]
/// retains an `Arc` execute zero `cuMemRelease` calls.
fn release_backing_locked(
    device: DeviceId,
    driver: &Driver,
    backing: SegmentBacking,
) -> Result<()> {
    match backing {
        SegmentBacking::Owned(handle) => {
            if let Some(owned) = Arc::into_inner(handle) {
                // SAFETY: last owner of this physical handle after all aliases unmapped.
                driver.check(
                    unsafe { driver.mem_release(owned.into_raw()) },
                    "cuMemRelease",
                )
            } else {
                Ok(())
            }
        }
        SegmentBacking::Created(created) => release_physical_arc_locked(device, driver, created),
        SegmentBacking::Slabs(slabs) => {
            let mut result = Ok(());
            for slab in slabs {
                result = result.and(release_physical_arc_locked(device, driver, slab));
            }
            result
        }
    }
}

fn release_physical_arc_locked(
    device: DeviceId,
    driver: &Driver,
    created: Arc<PhysicalAllocation>,
) -> Result<()> {
    if let Some(mut unique) = Arc::into_inner(created) {
        let (creating, created_bytes) = unique.take_created();
        let res = if let Some(creating) = creating {
            // SAFETY: sole owner of creating handle after all aliases unmapped.
            let released = driver.check(unsafe { driver.mem_release(creating) }, "cuMemRelease");
            if released.is_ok() && created_bytes > 0 {
                count_created(device, created_bytes, false);
            }
            released
        } else {
            Ok(())
        };
        drop(unique);
        res
    } else {
        Ok(())
    }
}

/// Defers release of a physical handle and its private reservation onto `range`.
fn defer_backing(
    range: &mut VirtualRange,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
) {
    match backing {
        SegmentBacking::Owned(handle) => {
            if let Some(owned) = Arc::into_inner(handle) {
                range.adopt(owned.into_raw());
            }
        }
        SegmentBacking::Created(created) => defer_physical_arc(range, created),
        SegmentBacking::Slabs(slabs) => {
            for slab in slabs {
                defer_physical_arc(range, slab);
            }
        }
    }
    if let Some(reservation) = reservation {
        range.defer_private_reservation(reservation);
    }
}

fn defer_physical_arc(range: &mut VirtualRange, created: Arc<PhysicalAllocation>) {
    if let Some(mut unique) = Arc::into_inner(created) {
        let (creating, created_bytes) = unique.take_created();
        if let Some(creating) = creating {
            range.adopt(creating);
        }
        if created_bytes > 0 {
            range.track_created(created_bytes);
        }
    }
}

impl From<&DualMapping> for crate::DeviceRange {
    /// The whole reserved kernel-facing range, mapped segments and guard pages alike, never the
    /// base-private writable alias.
    fn from(mapping: &DualMapping) -> Self {
        Self::new(
            crate::DevicePtr::from_address(mapping.kernel_address()),
            mapping.kernel_len(),
        )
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

    /// Pure layout test for guarded single-payload, TableRing, and `[ImmutableArena | GuardPage |
    /// MutableArena]` dual-mapping partitions: verifies guard holes, contiguous `rw_range` runs,
    /// and rejection of unaligned or empty segment lists without touching a GPU.
    #[test]
    fn dual_mapping_layout_keeps_adjacent_dual_segments_contiguous_and_guards_runs() {
        let g = 2 << 20;

        // Invalid inputs are refused.
        assert!(compute_dual_layout(&[], g).is_err());
        assert!(compute_dual_layout(&[(0, SegmentKind::DualReadOnly)], g).is_err());
        assert!(compute_dual_layout(&[(g + 1, SegmentKind::DualReadOnly)], g).is_err());

        // ReadWrite-only layout needs no rw alias reservation.
        let (plans, k_len, rw_len) =
            compute_dual_layout(&[(g, SegmentKind::ReadWrite), (g, SegmentKind::Guard)], g)
                .unwrap();
        assert_eq!(k_len, 2 * g);
        assert_eq!(rw_len, None);
        assert_eq!(plans[0].rw_offset, None);

        // TableRing<2>: [Guard, Dual(2M), Guard, Dual(2M), Guard].
        let (ring, k_len, rw_len) = compute_dual_layout(
            &[
                (g, SegmentKind::Guard),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
            ],
            g,
        )
        .unwrap();
        assert_eq!(k_len, 5 * g);
        assert_eq!(rw_len, Some(5 * g));
        assert_eq!(ring[1].kernel_offset, g);
        assert_eq!(ring[1].rw_offset, Some(g));
        assert_eq!(ring[3].kernel_offset, 3 * g);
        assert_eq!(ring[3].rw_offset, Some(3 * g));

        // Dual arena: [Dual(2M), Dual(4M), Guard(2M), ReadWrite(2M)].
        let (arena, k_len, rw_len) = compute_dual_layout(
            &[
                (g, SegmentKind::DualReadOnly),
                (2 * g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::ReadWrite),
            ],
            g,
        )
        .unwrap();
        assert_eq!(k_len, 5 * g);
        // rw_range = [Guard(2M), Dual(2M), Dual(4M), Guard(2M)] = 10 MiB.
        assert_eq!(rw_len, Some(5 * g));
        assert_eq!(arena[0].kernel_offset, 0);
        assert_eq!(arena[0].rw_offset, Some(g));
        assert_eq!(arena[1].kernel_offset, g);
        // Immediately contiguous in rw_range so a block straddling seg 0 and seg 1 gets one slice.
        assert_eq!(arena[1].rw_offset, Some(2 * g));
        assert_eq!(arena[2].rw_offset, None);
        assert_eq!(arena[3].rw_offset, None);
    }

    /// Verifies `resolve_write_span_offsets` maps single-segment and cross-segment `DualReadOnly`
    /// spans to exact `rw_range` offsets while rejecting guards, `ReadWrite` segments, unmapped
    /// segments, and discontinuities.
    #[test]
    fn write_span_resolver_allows_contiguous_dual_runs_and_rejects_guards_or_gaps() {
        let g = 2 << 20;
        let (plans, _, _) = compute_dual_layout(
            &[
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::ReadWrite),
            ],
            g,
        )
        .unwrap();

        // Synthetic mapped backing using handle 0 (never passed to driver on drop).
        let fake_mapped = || {
            // SAFETY: handle 0 is explicitly ignored in `OwnedAllocationHandle::drop`.
            Some(SegmentBacking::Owned(Arc::new(unsafe {
                OwnedAllocationHandle::from_raw(0)
            })))
        };

        let mut segs: Vec<DualSegment> = plans
            .into_iter()
            .map(|p| DualSegment {
                kernel_offset: p.kernel_offset,
                rw_offset: p.rw_offset,
                reserved: p.reserved,
                mapped: p.reserved,
                kind: p.kind,
                kernel_protection: Protection::ReadOnly,
                backing: (p.kind != SegmentKind::Guard).then(fake_mapped).flatten(),
                reservation: None,
                kernel_region: None,
                rw_region: None,
            })
            .collect();

        // Straddling seg 0 and seg 1 (both DualReadOnly, contiguous in kernel and rw).
        let (rw_off, len) = resolve_write_span_offsets(&segs, (g - 4096) as u64, 8192).unwrap();
        assert_eq!(rw_off, (2 * g - 4096) as u64);
        assert_eq!(len, 8192);

        // Segment 3 (DualReadOnly after Guard) resolves to its own guarded rw offset.
        let (rw_off3, len3) =
            resolve_write_span_offsets(&segs, (3 * g + 256) as u64, 1024).unwrap();
        assert_eq!(rw_off3, (4 * g + 256) as u64);
        assert_eq!(len3, 1024);

        // Crossing into Guard (seg 2) fails.
        assert!(resolve_write_span_offsets(&segs, (2 * g - 64) as u64, 128).is_err());
        // Starting inside Guard fails.
        assert!(resolve_write_span_offsets(&segs, (2 * g) as u64, 64).is_err());
        // Starting inside ReadWrite (seg 4) fails.
        assert!(resolve_write_span_offsets(&segs, (4 * g) as u64, 64).is_err());
        // Crossing into unmapped seg 1 fails.
        segs[1].backing = None;
        assert!(resolve_write_span_offsets(&segs, (g - 4096) as u64, 8192).is_err());
        // Within seg 0 alone still succeeds.
        assert_eq!(
            resolve_write_span_offsets(&segs, 0, g as u64).unwrap(),
            (g as u64, g)
        );
    }

    #[test]
    fn coalesce_unmap_runs_merges_contiguous_spans_regardless_of_order() {
        // Descending order (typical tail shrink) collapses to a single cuMemUnmap run when under cap.
        let desc = vec![(0x3000, 0x1000), (0x2000, 0x1000), (0x1000, 0x1000)];
        assert_eq!(
            coalesce_unmap_runs(desc.clone(), UNMAP_CHUNK_BYTES),
            vec![(0x1000, 0x3000)]
        );

        // Cap splits contiguous runs strictly on segment boundaries (never mid-segment).
        assert_eq!(
            coalesce_unmap_runs(desc, 0x2000),
            vec![(0x1000, 0x2000), (0x3000, 0x1000)]
        );

        // A single segment larger than max_run_bytes stays intact without splitting.
        assert_eq!(
            coalesce_unmap_runs(vec![(0x1000, 0x4000), (0x5000, 0x1000)], 0x2000),
            vec![(0x1000, 0x4000), (0x5000, 0x1000)]
        );

        // Scattered runs with a gap coalesce per contiguous range and ignore zero-length spans.
        let mixed = vec![
            (0x8000, 0x2000),
            (0x1000, 0x1000),
            (0x4000, 0),
            (0xA000, 0x1000),
            (0x2000, 0x2000),
        ];
        assert_eq!(
            coalesce_unmap_runs(mixed, UNMAP_CHUNK_BYTES),
            vec![(0x1000, 0x3000), (0x8000, 0x3000)]
        );

        assert!(coalesce_unmap_runs(vec![], UNMAP_CHUNK_BYTES).is_empty());
    }

    #[test]
    fn create_with_lock_and_reclaim_flush_never_self_deadlock_under_device_window() {
        use std::sync::mpsc;
        use std::time::Duration;

        let device = DeviceId(9_099);
        let guard = super::super::private::lock_device_window(device);

        // Mirrors `SegmentedMapping::create`: calling `create_with_lock` while already holding
        // `LocalWindowGuard` must reach validation/driver check without re-acquiring the
        // non-reentrant window mutex.
        let err = PhysicalAllocation::create_with_lock(device, 0, &guard);
        assert!(err.is_err());

        // Mirrors `TransferContext::retain`: flushing deferred drops while holding
        // `LocalWindowGuard` must complete without deadlocking against the reclaim worker.
        crate::reclaim::flush().unwrap();

        // Another thread attempting to lock the same device window must block until `guard` drops.
        let (entered_tx, entered_rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let _other = super::super::private::lock_device_window(device);
            let _ = entered_tx.send(());
        });
        assert!(
            entered_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "second thread entered device window while first guard was still held"
        );
        drop(guard);
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("second thread did not acquire device window after guard dropped");
        waiter.join().unwrap();
    }

    #[test]
    fn validate_slab_spans_accepts_back_to_back_slabs_and_rejects_mismatches() {
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        let slab = 128usize << 20;

        // Single uniform slab and multi-slab odd-multiple segment (e.g., 5 x 128 MiB).
        assert!(validate_slab_spans(dev0, slab, &[(dev0, slab, true)]).is_ok());
        assert!(
            validate_slab_spans(
                dev0,
                5 * slab,
                &[
                    (dev0, slab, true),
                    (dev0, slab, true),
                    (dev0, slab, true),
                    (dev0, slab, true),
                    (dev0, slab, true),
                ],
            )
            .is_ok()
        );

        // Empty list, wrong total length, wrong device, and released handle are all rejected.
        assert!(validate_slab_spans(dev0, slab, &[]).is_err());
        assert!(validate_slab_spans(dev0, 2 * slab, &[(dev0, slab, true)]).is_err());
        assert!(validate_slab_spans(dev0, slab, &[(dev1, slab, true)]).is_err());
        assert!(validate_slab_spans(dev0, slab, &[(dev0, slab, false)]).is_err());
    }
}

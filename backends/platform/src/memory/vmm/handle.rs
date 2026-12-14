//! VMM allocation handle wrappers, handle-type probing, access protection, and descriptor import.

use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};

use crate::Background;
use crate::driver::{Driver, driver, reserve_addresses};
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
        // `cuMemRelease` holds the driver's resource lock: it runs on the release thread.
        reclaim::defer(move |background| {
            let driver = driver()?;
            let op = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
            // SAFETY: this wrapper owned one `cuMemRelease` reference exclusively, and
            // `cuMemRelease` requires no current context.
            driver.check(unsafe { driver.mem_release(&op, raw) }, "cuMemRelease")
        });
    }
}

/// A reserved CUDA virtual address range (`cuMemAddressReserve`) owned until transferred via
/// [`Self::into_raw`]. Dropping an uncommitted reservation calls `cuMemAddressFree`.
pub(crate) struct ReservedAddress {
    address: u64,
    bytes: usize,
}

impl ReservedAddress {
    pub(crate) fn reserve(
        background: &Background,
        driver: &Driver,
        bytes: usize,
        alignment: usize,
    ) -> Result<Self> {
        let address = reserve_addresses(background, driver, bytes, alignment)?;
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
        let (address, bytes) = (self.address, self.bytes);
        self.address = 0;
        // `cuMemAddressFree` holds the driver's resource lock: it runs on the release thread.
        reclaim::defer(move |background| {
            let driver = driver()?;
            let op = crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
            // SAFETY: this reservation was never mapped or was unmapped before dropping.
            driver.check(
                unsafe { driver.mem_address_free(&op, address, bytes) },
                "cuMemAddressFree",
            )
        });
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
    /// also needs an IMEX channel). The result is cached per device, and the
    /// cache lock is never held across CUDA driver calls.
    pub fn probe(background: &Background, device: DeviceId) -> Result<Self> {
        let state = crate::context::device_state(device);
        if let Some(handle_type) = *lock(state.probed_handle_type()) {
            return Ok(handle_type);
        }

        let _guard = DeviceGuard::new(device)?;
        let handle_type = if fabric_usable(background, device)? {
            Self::Fabric
        } else {
            Self::Descriptor
        };
        *lock(state.probed_handle_type()) = Some(handle_type);
        Ok(handle_type)
    }

    /// The minimum size and alignment of allocations of this type on `device`.
    pub fn granularity(self, device: DeviceId) -> Result<usize> {
        allocation_granularity(device, self.raw(), format!("{self:?} handles"))
    }
}

/// Minimum allocation granularity for `handle_types` on `device`.
pub(super) fn allocation_granularity(
    device: DeviceId,
    handle_types: sys::CUmemAllocationHandleType,
    label: impl std::fmt::Display,
) -> Result<usize> {
    let driver = driver()?;
    let properties = sys::CUmemAllocationProp::device(device.handle()?, handle_types);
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
            "{device} reports no allocation granularity for {label}"
        )));
    }
    Ok(granularity)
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
fn fabric_usable(background: &Background, device: DeviceId) -> Result<bool> {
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
        let op = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
        // SAFETY: the driver reads the properties and writes one handle.
        unsafe { driver.mem_create(&op, &mut handle, granularity, &properties, 0) }
    };
    if status != sys::CUDA_SUCCESS {
        if is_fabric_unsupported_status(status) {
            return Ok(false);
        }
        driver.check(status, "cuMemCreate")?;
    }
    // SAFETY: `cuMemCreate` created a fresh unmapped probe allocation owned solely here.
    let owned = unsafe { OwnedAllocationHandle::from_raw(handle) };
    let raw = owned.into_raw();
    {
        let op = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
        driver.check(
            // SAFETY: transfers ownership of the unmapped probe allocation to `cuMemRelease`.
            unsafe { driver.mem_release(&op, raw) },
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
    pub(crate) fn export(
        background: &Background,
        handle: u64,
        handle_type: HandleType,
    ) -> Result<Self> {
        let driver = driver()?;
        let _op = crate::driver_gate::enter_driver_op(background, "cuMemExportToShareableHandle");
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
    pub(in crate::memory) fn import(
        &self,
        background: &Background,
    ) -> Result<OwnedAllocationHandle> {
        match self {
            Self::Fabric(bytes) => {
                let driver = driver()?;
                let mut handle = 0;
                // Keep `cuMemImportFromShareableHandle` off the global single-lane
                // `VMM_DRIVER_LOCK` (unlike `cuMemUnmap`/`cuMemSetAccess`, it does not trigger a
                // GPU-wide TLB/MMU shootdown) so multi-GPU zero-copy segment imports run in
                // parallel across devices while still yielding to `StepSlack` and `PreferA`
                // foreground `collective_submit` on `GATE`.
                let _gate = crate::driver_gate::enter_driver_op(
                    background,
                    "cuMemImportFromShareableHandle",
                );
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
            Self::Descriptor(fd) => import_descriptor(background, fd.as_fd()),
        }
    }
}

/// Imports a new reference to the physical allocation `descriptor` exports, a POSIX descriptor
/// the caller keeps: the driver reads the descriptor during the call and keeps nothing of it, so
/// a descriptor a Storage Server lent is imported as it is, without a duplicate.
pub(in crate::memory) fn import_descriptor(
    background: &Background,
    descriptor: BorrowedFd<'_>,
) -> Result<OwnedAllocationHandle> {
    let driver = driver()?;
    let mut handle = 0;
    // Keep `cuMemImportFromShareableHandle` off the global single-lane `VMM_DRIVER_LOCK` so
    // multi-GPU zero-copy segment imports run in parallel across devices while still yielding to
    // `StepSlack` and `PreferA` foreground `collective_submit` on `GATE`.
    let _gate = crate::driver_gate::enter_driver_op(background, "cuMemImportFromShareableHandle");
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

/// Selects the host worker count for a batch of `batch_len` descriptors, scaling with host CPU
/// parallelism without exceeding `batch_len`.
pub(super) fn default_import_workers(batch_len: usize) -> usize {
    if batch_len <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(batch_len)
        .max(1)
}

/// Imports a batch of POSIX VMM descriptors on `device` using up to `max_workers` host threads,
/// returning all handles only when every descriptor imports cleanly.
pub(super) fn import_descriptors(
    background: &Background,
    device: DeviceId,
    descriptors: &[&OwnedFd],
    max_workers: usize,
) -> Result<Vec<OwnedAllocationHandle>> {
    let workers = max_workers.min(descriptors.len()).max(1);
    let results: Vec<Result<OwnedAllocationHandle>> = if workers > 1 {
        let chunk = descriptors.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = descriptors
                .chunks(chunk)
                .map(|slice| {
                    background.spawn_scoped(
                        std::thread::Builder::new(),
                        scope,
                        move |background| -> Vec<Result<OwnedAllocationHandle>> {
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
                                .map(|descriptor| import_descriptor(background, descriptor.as_fd()))
                                .collect()
                        },
                    )
                })
                .collect();
            let mut out = Vec::with_capacity(descriptors.len());
            for handle in handles {
                let handle = match handle {
                    Ok(handle) => handle,
                    Err(error) => {
                        out.push(Err(Error::invalid(format!("starting a thread: {error}"))));
                        continue;
                    }
                };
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
            .map(|descriptor| import_descriptor(background, descriptor.as_fd()))
            .collect()
    };

    // Fail before mapping any segment if any descriptor import failed; `OwnedAllocationHandle`
    // drops release every imported handle cleanly.
    results.into_iter().collect()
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

    #[test]
    fn default_import_workers_scales_with_batch_and_host_parallelism() {
        assert_eq!(default_import_workers(0), 1);
        assert_eq!(default_import_workers(1), 1);
        let cpus = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        assert_eq!(default_import_workers(2), 2.min(cpus));
        assert_eq!(default_import_workers(1024), cpus.min(1024));
    }
}

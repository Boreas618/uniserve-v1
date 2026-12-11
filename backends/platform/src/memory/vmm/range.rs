//! Reserved VMM virtual address ranges, access grants, local allocation helper, and teardown.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use super::handle::{OwnedAllocationHandle, Protection};
use super::physical::count_created;
use crate::driver::{Driver, driver, in_context, reserve_addresses};
use crate::regions::{Region, RegionAccess, region_access};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, PrimaryContext, Quiet, Result, reclaim};

/// Cached per-device physical VMM granularity used to slice `cuMemSetAccess` when a caller does
/// not supply the range's own reservation granularity. Cleared on [`PrimaryContext::reset_all`].
static ACCESS_GRANULARITY: LazyLock<Mutex<BTreeMap<i32, usize>>> = LazyLock::new(|| {
    crate::context::on_reset(|| crate::lock(&ACCESS_GRANULARITY).clear());
    Mutex::new(BTreeMap::new())
});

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
    /// Physical allocation granularity supplied to [`Self::reserve_untracked`], used to slice
    /// `cuMemSetAccess` into hardware-aligned units without extra driver queries.
    granularity: usize,
    mapped: Vec<(u64, usize)>,
    handles: Vec<u64>,
    /// Bytes of `CREATED` accounted to `context.device()` whose creating
    /// handles are owned by this range; decremented in the reclaimer closure
    /// after `cuMemRelease` runs so [`super::created_bytes`] stays aligned with NVML.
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
            granularity: 0,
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
        let _op = crate::driver_gate::enter_driver_op("cuMemCreate");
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

    /// Transfers responsibility for decrementing `bytes` from `CREATED` when
    /// this range releases its handles (does not increment `CREATED`).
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
    /// reservation as a single permission-map region (for owners like [`super::DualMapping`] that
    /// register and authorize each segment's region individually).
    pub(crate) fn reserve_untracked(&mut self, bytes: usize, alignment: usize) -> Result<()> {
        let address = reserve_addresses(driver()?, bytes, alignment)?;
        self.address = address;
        self.reserved = bytes;
        self.granularity = alignment;
        Ok(())
    }

    /// Disarms teardown on drop so a reservation whose segment unmap was refused by the
    /// permission map stays mapped (leaking rather than freeing live addresses).
    pub(crate) fn disarm(&mut self) {
        self.address = 0;
        self.reserved = 0;
        self.granularity = 0;
        self.mapped.clear();
        self.handles.clear();
        self.created_bytes = 0;
        let reservations = std::mem::take(&mut self.private_reservations);
        if !reservations.is_empty() {
            reclaim::quarantine(reservations);
        }
        if let Some(region) = self.region.take() {
            region.leak();
        }
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, and takes them as one read-write
    /// region of the device's permission map, which every later unmap and remap of the range asks.
    ///
    /// # Errors
    ///
    /// The driver's refusal; the permission map's refusal of addresses a held region covers,
    /// the reservation then being freed again by the range's drop.
    pub(crate) fn reserve(&mut self, bytes: usize, alignment: usize) -> Result<()> {
        self.reserve_access(bytes, alignment, RegionAccess::ReadWrite)
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, and takes them as one region of
    /// the device's permission map carrying initial access permission `access`.
    pub(crate) fn reserve_access(
        &mut self,
        bytes: usize,
        alignment: usize,
        access: RegionAccess,
    ) -> Result<()> {
        self.reserve_untracked(bytes, alignment)?;
        self.region = Some(Region::map(
            self.context.device(),
            self.address,
            self.reserved,
            access,
        )?);
        Ok(())
    }

    /// Maps the whole of `handle` (`bytes` long) at `offset` into the range.
    pub(crate) fn map(&mut self, offset: usize, bytes: usize, handle: u64) -> Result<()> {
        let driver = driver()?;
        let address = self.address + offset as u64;
        {
            let _op = crate::driver_gate::enter_driver_op("cuMemMap");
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

    /// Authorizes an in-place permission or backing change over this range's [`Region`] under
    /// `quiet`, running `body` only after the permission map grants `Quiesce` + `Rebind` to
    /// `access`.
    pub(crate) fn rebind_with(
        &self,
        quiet: &Quiet,
        access: RegionAccess,
        body: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let region = self.region.as_ref().ok_or_else(|| {
            Error::invalid("a range that reserves no addresses has nothing to rebind")
        })?;
        region.rebind(quiet, access, body)
    }

    /// Changes the access protection of every mapped segment in this range under `quiet`,
    /// authorizing the rebind through this range's [`Region`] in the permission map first.
    pub(crate) fn rebind_access(
        &self,
        quiet: &Quiet,
        devices: &[DeviceId],
        protection: Protection,
    ) -> Result<()> {
        self.rebind_with(quiet, region_access(protection), || {
            self.grant(devices, protection)
        })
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
        let replaced = region.rebind(quiet, region_access(protection), || {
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
            {
                let _op = crate::driver_gate::enter_driver_op("cuMemRetainAllocationHandle");
                driver.check(
                    // SAFETY: source owns a live mapping beginning at address.
                    unsafe {
                        (driver.mem_retain_allocation_handle)(&mut handle, address as *mut c_void)
                    },
                    "cuMemRetainAllocationHandle",
                )?;
            }
            incoming.adopt(handle);
            segments.push(((address - source_base) as usize, bytes, handle));
        }
        let mut spans: Vec<(u64, usize, usize)> = self
            .mapped
            .iter()
            .enumerate()
            .filter_map(|(index, &(addr, bytes))| (bytes > 0).then_some((addr, bytes, index)))
            .collect();
        spans.sort_unstable_by_key(|&(addr, _, _)| addr);
        let mut unmapped = vec![false; self.mapped.len()];
        let mut unmap_err = None;
        for &(address, bytes, tag) in &spans {
            let status = {
                let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: this range owns the mapped segment `[address, address + bytes)` and all
                // users drained it under `quiet`.
                driver.check(unsafe { driver.mem_unmap(address, bytes) }, "cuMemUnmap")
            };
            match status {
                Ok(()) => unmapped[tag] = true,
                Err(error) => {
                    unmap_err = Some(error);
                    break;
                }
            }
        }
        let mut removed = unmapped.into_iter();
        self.mapped.retain(|_| !removed.next().unwrap_or(false));
        if let Some(error) = unmap_err {
            return Err(error);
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
    ///
    /// Preserves individual mapped segment boundaries in `self.mapped` and slices each span by
    /// this range's physical allocation granularity (`cuMemGetAllocationGranularity`), releasing
    /// `driver_gate` between slices so foreground serving collectives preempt cleanly even on
    /// multi-GiB single-segment mappings.
    pub(crate) fn grant(&self, devices: &[DeviceId], protection: Protection) -> Result<()> {
        if devices.is_empty() {
            return Ok(());
        }
        let granularity = if self.granularity > 0 {
            self.granularity
        } else {
            access_granularity_for(devices)?
        };
        let descriptors = build_access_descriptors(devices, protection)?;
        let driver = driver()?;
        grant_spans_with(
            self.address,
            self.reserved,
            &self.mapped,
            granularity,
            |slice_addr, slice_bytes| {
                driver.check(
                    // SAFETY: `[slice_addr, slice_addr + slice_bytes)` lies inside a mapped,
                    // granularity-aligned span of this range and `descriptors` stays live.
                    unsafe {
                        driver.mem_set_access(
                            slice_addr,
                            slice_bytes,
                            descriptors.as_ptr(),
                            descriptors.len(),
                        )
                    },
                    "cuMemSetAccess",
                )
            },
        )
    }

    /// Applies `cuMemSetAccess` across `[address, address + bytes)` sliced into
    /// `granularity`-byte physical units (`cuMemGetAllocationGranularity`), acquiring and
    /// releasing `driver_gate` around each slice so waiting foreground `collective_submit` steps
    /// preempt immediately between slices.
    pub(crate) fn set_access_slices(
        driver: &Driver,
        address: u64,
        bytes: usize,
        granularity: usize,
        descriptors: &[sys::CUmemAccessDesc],
    ) -> Result<()> {
        if descriptors.is_empty() {
            return Ok(());
        }
        Self::for_each_access_slice(address, bytes, granularity, |slice_addr, slice_bytes| {
            driver.check(
                // SAFETY: the caller guarantees `[address, address + bytes)` is mapped, aligned
                // to the physical allocation granularity, and `descriptors` stays live.
                unsafe {
                    driver.mem_set_access(
                        slice_addr,
                        slice_bytes,
                        descriptors.as_ptr(),
                        descriptors.len(),
                    )
                },
                "cuMemSetAccess",
            )
        })
    }

    /// Iterates `[address, address + bytes)` in `granularity`-byte physical steps, holding
    /// `driver_gate` (`Side::B`, yielding priority to foreground `collective_submit`) only for
    /// one slice at a time and short-circuiting immediately on the first error.
    pub(crate) fn for_each_access_slice(
        address: u64,
        bytes: usize,
        granularity: usize,
        mut apply: impl FnMut(u64, usize) -> Result<()>,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if granularity == 0 {
            return Err(Error::invalid(
                "VMM access slicing granularity must be positive",
            ));
        }
        let mut offset = 0usize;
        while offset < bytes {
            let slice_bytes = (bytes - offset).min(granularity);
            let slice_addr = address
                .checked_add(offset as u64)
                .ok_or_else(|| Error::invalid("VMM access slice address overflow"))?;
            {
                let _op = crate::driver_gate::enter_driver_op("cuMemSetAccess");
                apply(slice_addr, slice_bytes)?;
            }
            offset += slice_bytes;
        }
        Ok(())
    }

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
        self.granularity = 0;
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
            && let Err((region, _)) = region.release_owned()
        {
            region.leak();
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
                let mut unmap_spans = mapped;
                unmap_spans.retain(|&(_, bytes)| bytes > 0);
                unmap_spans.sort_unstable_by_key(|&(addr, _)| addr);
                for (segment, bytes) in unmap_spans {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
                    // SAFETY: each segment was mapped by this range.
                    let status = unsafe { driver.mem_unmap(segment, bytes) };
                    result = result.and(driver.check(status, "cuMemUnmap"));
                }
                if address != 0 {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _op = crate::driver_gate::enter_driver_op("cuMemAddressFree");
                    // SAFETY: the range was reserved by this owner.
                    let status = unsafe { driver.mem_address_free(address, reserved) };
                    result = result.and(driver.check(status, "cuMemAddressFree"));
                }
                for handle in handles {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _op = crate::driver_gate::enter_driver_op("cuMemRelease");
                    // SAFETY: each handle is one reference owned by this range.
                    let status = unsafe { driver.mem_release(handle) };
                    result = result.and(driver.check(status, "cuMemRelease"));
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

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

fn lcm(a: usize, b: usize) -> Result<usize> {
    if a == 0 || b == 0 {
        return Err(Error::invalid(
            "VMM allocation granularity must be positive",
        ));
    }
    (a / gcd(a, b))
        .checked_mul(b)
        .ok_or_else(|| Error::invalid("VMM allocation granularity overflow"))
}

fn query_granularity(
    driver: &Driver,
    ordinal: i32,
    handle_type: sys::CUmemAllocationHandleType,
    option: sys::CUmemAllocationGranularity_flags,
) -> std::result::Result<usize, sys::CUresult> {
    let properties = sys::CUmemAllocationProp::device(ordinal, handle_type);
    let mut granularity = 0;
    // SAFETY: the driver reads `properties` and writes one `size_t` to `granularity`.
    let status =
        unsafe { (driver.mem_get_allocation_granularity)(&mut granularity, &properties, option) };
    if status == sys::CUDA_SUCCESS {
        Ok(granularity)
    } else {
        Err(status)
    }
}

/// Returns a physical VMM granularity aligned with every supported allocation handle type on
/// `device` (`NONE`, `POSIX_FILE_DESCRIPTOR`, `FABRIC`) using read-only
/// `cuMemGetAllocationGranularity` metadata queries (no allocations or context switches).
fn device_access_granularity(device: DeviceId) -> Result<usize> {
    if let Some(cached) = crate::lock(&ACCESS_GRANULARITY).get(&device.0).copied() {
        return Ok(cached);
    }
    let driver = driver()?;
    let ordinal = device.handle()?;
    let mut step = match query_granularity(
        driver,
        ordinal,
        sys::CU_MEM_HANDLE_TYPE_NONE,
        sys::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
    ) {
        Ok(granularity) if granularity > 0 => granularity,
        Ok(_) => {
            return Err(Error::invalid(format!(
                "{device} reports zero VMM allocation granularity"
            )));
        }
        Err(status) => {
            driver.check(status, "cuMemGetAllocationGranularity")?;
            return Err(Error::invalid(format!(
                "{device} failed to report VMM allocation granularity"
            )));
        }
    };
    for (handle_type, option) in [
        (
            sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            sys::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        ),
        (
            sys::CU_MEM_HANDLE_TYPE_FABRIC,
            sys::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        ),
    ] {
        match query_granularity(driver, ordinal, handle_type, option) {
            Ok(granularity) if granularity > 0 => step = lcm(step, granularity)?,
            Ok(_) => {}
            Err(sys::CUDA_ERROR_NOT_SUPPORTED | sys::CUDA_ERROR_INVALID_VALUE) => {}
            Err(status) => driver.check(status, "cuMemGetAllocationGranularity")?,
        }
    }
    crate::lock(&ACCESS_GRANULARITY).insert(device.0, step);
    Ok(step)
}

fn access_granularity_for(devices: &[DeviceId]) -> Result<usize> {
    let Some((&first, rest)) = devices.split_first() else {
        return Err(Error::invalid(
            "cannot resolve VMM access granularity for an empty device list",
        ));
    };
    let mut step = device_access_granularity(first)?;
    for &device in rest {
        step = lcm(step, device_access_granularity(device)?)?;
    }
    Ok(step)
}

fn build_access_descriptors(
    devices: &[DeviceId],
    protection: Protection,
) -> Result<Vec<sys::CUmemAccessDesc>> {
    devices
        .iter()
        .map(|device| {
            Ok(sys::CUmemAccessDesc::device(
                device.handle()?,
                protection.flags(),
            ))
        })
        .collect()
}

fn grant_spans_with(
    address: u64,
    reserved: usize,
    mapped: &[(u64, usize)],
    granularity: usize,
    mut apply: impl FnMut(u64, usize) -> Result<()>,
) -> Result<()> {
    if mapped.is_empty() {
        return VirtualRange::for_each_access_slice(address, reserved, granularity, apply);
    }
    let mut spans: Vec<(u64, usize)> = mapped.iter().copied().filter(|&(_, len)| len > 0).collect();
    spans.sort_unstable_by_key(|&(addr, _)| addr);
    for (addr, len) in spans {
        VirtualRange::for_each_access_slice(addr, len, granularity, &mut apply)?;
    }
    Ok(())
}

/// Grants `protection` over `[address, address + bytes)` to every device in `devices`, slicing
/// `cuMemSetAccess` along physical allocation granularity (`cuMemGetAllocationGranularity`) and
/// releasing `driver_gate` between slices so foreground `collective_submit` steps preempt cleanly.
/// Runs with the mapping's context current.
pub(super) fn grant_devices(
    address: u64,
    bytes: usize,
    devices: &[DeviceId],
    protection: Protection,
) -> Result<()> {
    if bytes == 0 || devices.is_empty() {
        return Ok(());
    }
    let granularity = access_granularity_for(devices)?;
    let descriptors = build_access_descriptors(devices, protection)?;
    let driver = driver()?;
    VirtualRange::set_access_slices(driver, address, bytes, granularity, &descriptors)
}

/// Creates a process-local unexported physical VMM allocation of `bytes` on `device`
/// (`CU_MEM_HANDLE_TYPE_NONE`), consuming no POSIX file descriptor.
/// Runs with `device`'s primary context current.
pub(super) fn create_local_allocation(
    device: DeviceId,
    bytes: usize,
) -> Result<OwnedAllocationHandle> {
    let driver = driver()?;
    let properties =
        sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
    let _op = crate::driver_gate::enter_driver_op("cuMemCreate");
    let mut handle = 0;
    driver.check(
        // SAFETY: the driver reads `properties` and writes one fresh handle to `handle`.
        unsafe { driver.mem_create(&mut handle, bytes, &properties, 0) },
        "cuMemCreate",
    )?;
    // SAFETY: `cuMemCreate` created a fresh unmapped allocation owned exclusively here.
    Ok(unsafe { OwnedAllocationHandle::from_raw(handle) })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::thread;

    use super::{VirtualRange, grant_spans_with, lcm};
    use crate::Error;

    #[test]
    fn access_slicing_covers_exact_granularity_multiples_tails_and_rejects_invalid_inputs() {
        let g = 2 * 1024 * 1024;
        let base = 0x1000_0000_u64;

        // Exact multiple: 3 * g -> 3 contiguous slices covering [base, base + 3*g).
        let mut visited = Vec::new();
        VirtualRange::for_each_access_slice(base, 3 * g, g, |addr, len| {
            visited.push((addr, len));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            visited,
            vec![(base, g), (base + g as u64, g), (base + 2 * g as u64, g)]
        );

        // Non-multiple tail: 2 * g + half_g -> 2 full slices + tail slice.
        let tail = g / 2;
        visited.clear();
        VirtualRange::for_each_access_slice(base, 2 * g + tail, g, |addr, len| {
            visited.push((addr, len));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            visited,
            vec![(base, g), (base + g as u64, g), (base + 2 * g as u64, tail)]
        );

        // Zero bytes invokes zero slices without error.
        visited.clear();
        VirtualRange::for_each_access_slice(base, 0, g, |addr, len| {
            visited.push((addr, len));
            Ok(())
        })
        .unwrap();
        assert!(visited.is_empty());

        // Zero granularity is rejected without looping.
        assert!(VirtualRange::for_each_access_slice(base, g, 0, |_, _| Ok(())).is_err());

        // Address overflow is rejected cleanly before invoking `apply`.
        assert!(
            VirtualRange::for_each_access_slice(u64::MAX - (g as u64) + 1, 2 * g, g, |_, _| Ok(()))
                .is_err()
        );
    }

    #[test]
    fn grant_spans_slices_each_mapped_segment_without_coalescing_and_short_circuits_on_error() {
        let g = 2 * 1024 * 1024;
        let seg_a = 0x2000_0000_u64;
        let seg_b = 0x3000_0000_u64;
        // Pass segments unsorted plus a zero-length segment to verify sorting and filtering.
        let mapped = vec![(seg_b, 3 * g), (seg_a, 0), (seg_a, 2 * g)];

        let mut slices = Vec::new();
        grant_spans_with(0, 0, &mapped, g, |addr, len| {
            slices.push((addr, len));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            slices,
            vec![
                (seg_a, g),
                (seg_a + g as u64, g),
                (seg_b, g),
                (seg_b + g as u64, g),
                (seg_b + 2 * g as u64, g),
            ]
        );

        // Error on slice 3 (first slice of seg_b) must short-circuit immediately.
        let mut attempted = Vec::new();
        let err = grant_spans_with(0, 0, &mapped, g, |addr, len| {
            attempted.push((addr, len));
            if attempted.len() == 3 {
                return Err(Error::invalid("injected cuMemSetAccess failure"));
            }
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("injected cuMemSetAccess failure"));
        assert_eq!(
            attempted,
            vec![(seg_a, g), (seg_a + g as u64, g), (seg_b, g)]
        );

        // Empty `mapped` falls back to slicing `[address, address + reserved)`.
        let mut fallback = Vec::new();
        grant_spans_with(seg_a, 2 * g, &[], g, |addr, len| {
            fallback.push((addr, len));
            Ok(())
        })
        .unwrap();
        assert_eq!(fallback, vec![(seg_a, g), (seg_a + g as u64, g)]);
    }

    #[test]
    fn lcm_combines_physical_granularities_and_rejects_zero_or_overflow() {
        let mib2 = 2 * 1024 * 1024;
        let mib64 = 64 * 1024 * 1024;
        assert_eq!(lcm(mib2, mib2).unwrap(), mib2);
        assert_eq!(lcm(mib2, mib64).unwrap(), mib64);
        assert_eq!(lcm(6, 4).unwrap(), 12);
        assert!(lcm(0, mib2).is_err());
        assert!(lcm(mib2, 0).is_err());
        assert!(lcm(usize::MAX, 2).is_err());
    }

    #[test]
    fn access_slicing_releases_driver_gate_between_granularity_units_so_graph_launch_preempts() {
        let g = 2 * 1024 * 1024;
        let base = 0x4000_0000_u64;

        // Phase 1: prove `for_each_access_slice` actually holds `driver_gate` with tag
        // `cuMemSetAccess` while inside a slice callback and releases it cleanly on exit.
        let (in_slice_tx, in_slice_rx) = mpsc::sync_channel(1);
        let (release_slice_tx, release_slice_rx) = mpsc::sync_channel(1);
        let holder_check = thread::spawn(move || {
            VirtualRange::for_each_access_slice(base, g, g, |_, _| {
                in_slice_tx.send(()).unwrap();
                release_slice_rx.recv().unwrap();
                Ok(())
            })
            .unwrap();
        });
        in_slice_rx.recv().unwrap();
        let holder = crate::driver_gate::snapshot_active_driver_holder();
        assert!(
            holder.starts_with("cuMemSetAccess@"),
            "expected cuMemSetAccess driver_gate holder during slice, got {holder:?}"
        );
        release_slice_tx.send(()).unwrap();
        holder_check.join().unwrap();

        // Phase 2: prove mutual exclusion (zero overlap) AND strict mid-operation preemption of
        // foreground `enter_graph_launch` (Side A) between slices of `for_each_access_slice`
        // (Side B) without any sleep/yield/park_timeout.
        let in_slice = Arc::new(AtomicUsize::new(0));
        let in_launch = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let slices_in_call = Arc::new(AtomicUsize::new(0));
        let mid_call_preempted = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));

        let slice_count = 64usize;
        let bg_in_slice = Arc::clone(&in_slice);
        let bg_in_launch = Arc::clone(&in_launch);
        let bg_overlap = Arc::clone(&overlap);
        let bg_slices = Arc::clone(&slices_in_call);
        let bg_stop = Arc::clone(&stop);

        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let bg = thread::spawn(move || {
            let mut signaled = false;
            while !bg_stop.load(Ordering::Acquire) {
                bg_slices.store(0, Ordering::Release);
                VirtualRange::for_each_access_slice(base, slice_count * g, g, |_, _| {
                    bg_in_slice.fetch_add(1, Ordering::AcqRel);
                    if bg_in_launch.load(Ordering::Acquire) > 0 {
                        bg_overlap.store(true, Ordering::Release);
                    }
                    let done_now = bg_slices.fetch_add(1, Ordering::AcqRel) + 1;
                    if !signaled && done_now == 1 {
                        signaled = true;
                        ready_tx.send(()).unwrap();
                    }
                    bg_in_slice.fetch_sub(1, Ordering::AcqRel);
                    Ok(())
                })
                .unwrap();
            }
        });

        ready_rx.recv().unwrap();

        let mut launches = 0usize;
        while !mid_call_preempted.load(Ordering::Acquire) || launches < 16 {
            let _launch = crate::driver_gate::enter_graph_launch();
            in_launch.fetch_add(1, Ordering::AcqRel);
            if in_slice.load(Ordering::Acquire) > 0 {
                overlap.store(true, Ordering::Release);
            }
            let seen = slices_in_call.load(Ordering::Acquire);
            if seen > 0 && seen < slice_count {
                // Foreground Side A acquired `driver_gate` strictly between slices of an
                // in-flight `for_each_access_slice` call; while `_launch` is held, Side B must
                // not advance past `seen`.
                assert_eq!(
                    slices_in_call.load(Ordering::Acquire),
                    seen,
                    "Side B advanced cuMemSetAccess while foreground graph launch held driver_gate"
                );
                mid_call_preempted.store(true, Ordering::Release);
            }
            in_launch.fetch_sub(1, Ordering::AcqRel);
            launches += 1;
        }

        stop.store(true, Ordering::Release);
        bg.join().unwrap();
        assert!(
            !overlap.load(Ordering::Acquire),
            "cuMemSetAccess slice overlapped foreground enter_graph_launch"
        );
        assert!(
            mid_call_preempted.load(Ordering::Acquire),
            "foreground enter_graph_launch never preempted between cuMemSetAccess slices"
        );
    }
}

//! Reserved VMM virtual address ranges, access grants, local allocation helper, and teardown.

use std::ffi::c_void;

use super::handle::{OwnedAllocationHandle, Protection};
use super::physical::count_created;
use super::release::{
    RELEASE_DRIVER_BATCH, SET_ACCESS_CHUNK_BYTES, SerializedDriverOp, UNMAP_CHUNK_BYTES,
    coalesce_unmap_runs, coalesce_unmap_runs_indexed, enter_vmm_driver_op,
};
use crate::driver::{driver, in_context, reserve_addresses};
use crate::regions::Region;
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, PrimaryContext, Quiet, Result, reclaim};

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

    /// Enters the crate-wide serialized VMM driver gate for one leaf VMM/memory driver call,
    /// ensuring at most one VMM driver op holds `driver_gate` at a time and foreground serving
    /// collectives wake before the next queued VMM op enters.
    #[track_caller]
    pub(crate) fn enter_vmm_op(tag: &'static str) -> impl Drop {
        enter_vmm_driver_op(tag)
    }

    /// Enters a serialized leaf driver operation guarded by `serializer` outside `driver_gate`,
    /// dropping `DriverOpGuard` BEFORE releasing `serializer` so waiting foreground collectives
    /// wake ahead of the next queued background caller.
    #[track_caller]
    pub(crate) fn enter_serialized(
        serializer: &'static std::sync::Mutex<()>,
        tag: &'static str,
    ) -> impl Drop {
        SerializedDriverOp::enter(serializer, tag)
    }

    /// Creates a physical allocation owned by this range and returns its handle.
    pub(crate) fn create(
        &mut self,
        bytes: usize,
        properties: &sys::CUmemAllocationProp,
    ) -> Result<u64> {
        let driver = driver()?;
        let _op = enter_vmm_driver_op("cuMemCreate");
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
            region.leak();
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
            let _op = enter_vmm_driver_op("cuMemMap");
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
    /// `quiet`, running `body` only after the permission map grants `Quiesce` + `Rebind`.
    pub(crate) fn rebind_with(
        &self,
        quiet: &Quiet,
        body: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let region = self.region.as_ref().ok_or_else(|| {
            Error::invalid("a range that reserves no addresses has nothing to rebind")
        })?;
        region.rebind(quiet, body)
    }

    /// Changes the access protection of every mapped segment in this range under `quiet`,
    /// authorizing the rebind through this range's [`Region`] in the permission map first.
    pub(crate) fn rebind_access(
        &self,
        quiet: &Quiet,
        devices: &[DeviceId],
        protection: Protection,
    ) -> Result<()> {
        self.rebind_with(quiet, || self.grant(devices, protection))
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
            {
                let _op = enter_vmm_driver_op("cuMemRetainAllocationHandle");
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
        let spans: Vec<(u64, usize, usize)> = self
            .mapped
            .iter()
            .enumerate()
            .map(|(index, &(addr, bytes))| (addr, bytes, index))
            .collect();
        let runs = coalesce_unmap_runs_indexed(spans, UNMAP_CHUNK_BYTES);
        let mut unmapped = vec![false; self.mapped.len()];
        let mut unmap_err = None;
        for (run_idx, (address, bytes, tags)) in runs.iter().enumerate() {
            let status = {
                let _op = enter_vmm_driver_op("cuMemUnmap");
                // SAFETY: this range owns every mapped segment in `[address, address + bytes)`
                // and all users drained it under `quiet`.
                driver.check(unsafe { driver.mem_unmap(*address, *bytes) }, "cuMemUnmap")
            };
            match status {
                Ok(()) => {
                    for &tag in tags {
                        unmapped[tag] = true;
                    }
                    if run_idx + 1 < runs.len() {
                        std::thread::yield_now();
                    }
                }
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
    /// When individual mapped segments are tracked in `self.mapped`, coalesces them into runs
    /// capped at [`SET_ACCESS_CHUNK_BYTES`] so multi-GiB ranges release `driver_gate` between
    /// chunks without ever splitting a segment.
    pub(crate) fn grant(&self, devices: &[DeviceId], protection: Protection) -> Result<()> {
        if self.mapped.is_empty() {
            return grant_devices(self.address, self.reserved, devices, protection);
        }
        let runs = coalesce_unmap_runs(self.mapped.clone(), SET_ACCESS_CHUNK_BYTES);
        for (run_idx, (addr, len)) in runs.iter().enumerate() {
            grant_devices(*addr, *len, devices, protection)?;
            if run_idx + 1 < runs.len() {
                std::thread::yield_now();
            }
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
                let unmap_runs = coalesce_unmap_runs(mapped, UNMAP_CHUNK_BYTES);
                let unmap_count = unmap_runs.len();
                for (run_idx, (segment, bytes)) in unmap_runs.into_iter().enumerate() {
                    if reclaim::discarding() {
                        return result;
                    }
                    {
                        let _op = enter_vmm_driver_op("cuMemUnmap");
                        // SAFETY: each segment was mapped by this range.
                        let status = unsafe { driver.mem_unmap(segment, bytes) };
                        result = result.and(driver.check(status, "cuMemUnmap"));
                    }
                    if run_idx + 1 < unmap_count {
                        std::thread::yield_now();
                    }
                }
                if address != 0 {
                    if reclaim::discarding() {
                        return result;
                    }
                    let _op = enter_vmm_driver_op("cuMemAddressFree");
                    // SAFETY: the range was reserved by this owner.
                    let status = unsafe { driver.mem_address_free(address, reserved) };
                    result = result.and(driver.check(status, "cuMemAddressFree"));
                }
                let release_batches = handles.chunks(RELEASE_DRIVER_BATCH);
                let batch_count = release_batches.len();
                for (batch_idx, batch) in release_batches.enumerate() {
                    if reclaim::discarding() {
                        return result;
                    }
                    {
                        let _op = enter_vmm_driver_op("cuMemRelease");
                        for &handle in batch {
                            // SAFETY: each handle is one reference owned by this range.
                            let status = unsafe { driver.mem_release(handle) };
                            result = result.and(driver.check(status, "cuMemRelease"));
                        }
                    }
                    if batch_idx + 1 < batch_count {
                        std::thread::yield_now();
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

/// Grants `protection` over `[address, address + bytes)` to every device in `devices`.
/// Runs with the mapping's context current.
pub(super) fn grant_devices(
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
    let _op = enter_vmm_driver_op("cuMemSetAccess");
    driver.check(
        // SAFETY: the caller guarantees `[address, address + bytes)` is mapped and `descriptors`
        // stays live for the call.
        unsafe { driver.mem_set_access(address, bytes, descriptors.as_ptr(), descriptors.len()) },
        "cuMemSetAccess",
    )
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
    let _op = enter_vmm_driver_op("cuMemCreate");
    let mut handle = 0;
    driver.check(
        // SAFETY: the driver reads `properties` and writes one fresh handle to `handle`.
        unsafe { driver.mem_create(&mut handle, bytes, &properties, 0) },
        "cuMemCreate",
    )?;
    // SAFETY: `cuMemCreate` created a fresh unmapped allocation owned exclusively here.
    Ok(unsafe { OwnedAllocationHandle::from_raw(handle) })
}

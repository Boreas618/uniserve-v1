//! Reserved VMM virtual address ranges, access grants, local allocation helper, and teardown.

use std::any::Any;
use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use super::handle::{OwnedAllocationHandle, Protection};
use crate::driver::{driver, in_context, reserve_addresses};
use crate::regions::{Region, RegionAccess, region_access};
use crate::sys::cuda as sys;
use crate::{Background, Reclaim};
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
    /// Bytes of `created_bytes` accounted to `context.device()` whose creating
    /// handles are owned by this range; decremented in the reclaimer closure
    /// after `cuMemRelease` runs so [`super::created_bytes`] stays aligned with NVML.
    created_bytes: usize,
    /// Pre-booked private-ledger reservations owned by this range; dropped in the
    /// reclaimer closure immediately after `cuMemRelease` completes so `Item::Private`
    /// lowers only once physical HBM has returned to the driver.
    private_reservations: Vec<crate::private::PrivateReservation>,
    /// Opaque caller payloads (such as [`DualMapping`] segment `SlabLease` / `BufferRegistration`
    /// payloads) dropped on the reclaimer thread strictly after `cuMemUnmap`, `cuMemAddressFree`,
    /// and `cuMemRelease` complete — or quarantined alongside `private_reservations` if teardown
    /// is disarmed or refused. Wrapped in a `Mutex` accessed solely via `&mut self` (`get_mut`,
    /// zero runtime locking) so `VirtualRange` stays `Sync` for any `Send + 'static` payload.
    payloads: Mutex<Vec<Box<dyn Any + Send>>>,
    /// The reservation's region in the permission map, from [`Self::reserve`] on.
    region: Option<Region>,
    /// Whether this range emitted a top-level `trace::map_range` (false for backing segments
    /// whose carved sub-allocations trace their own lifecycles).
    traced_map: bool,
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
            payloads: Mutex::new(Vec::new()),
            region: None,
            traced_map: false,
        }
    }

    pub(crate) fn device(&self) -> DeviceId {
        self.context.device()
    }

    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    pub(crate) fn reserved(&self) -> usize {
        self.reserved
    }

    /// Creates a physical allocation owned by this range and returns its handle.
    pub(crate) fn create(
        &mut self,
        background: &Background,
        bytes: usize,
        properties: &sys::CUmemAllocationProp,
    ) -> Result<u64> {
        let driver = driver()?;
        let op = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
        let mut handle = 0;
        driver.check(
            // SAFETY: the driver reads the borrowed properties and writes one handle
            // to the local `handle`.
            unsafe { driver.mem_create(&op, &mut handle, bytes, properties, 0) },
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

    /// Attaches an opaque caller payload to be dropped on the reclaimer thread strictly after
    /// this range's `cuMemUnmap`, `cuMemAddressFree`, and `cuMemRelease` calls complete (or
    /// quarantined alongside `private_reservations` if teardown is disarmed or refused).
    pub(crate) fn defer_payload<T: Send + 'static>(&mut self, payload: T) {
        self.payloads
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Box::new(payload));
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, without registering the whole
    /// reservation as a single permission-map region (for owners like [`super::DualMapping`] that
    /// register and authorize each segment's region individually).
    pub(crate) fn reserve_untracked(
        &mut self,
        background: &Background,
        bytes: usize,
        alignment: usize,
    ) -> Result<()> {
        let address = reserve_addresses(background, driver()?, bytes, alignment)?;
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
        let payloads = std::mem::take(
            self.payloads
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if !payloads.is_empty() {
            reclaim::quarantine(payloads);
        }
        if let Some(region) = self.region.take() {
            region.leak();
        }
        self.traced_map = false;
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, and takes them as one read-write
    /// region of the device's permission map, which every later unmap and remap of the range asks.
    ///
    /// # Errors
    ///
    /// The driver's refusal; the permission map's refusal of addresses a held region covers,
    /// the reservation then being freed again by the range's drop.
    pub(crate) fn reserve(
        &mut self,
        background: &Background,
        bytes: usize,
        alignment: usize,
    ) -> Result<()> {
        self.reserve_access(background, bytes, alignment, RegionAccess::ReadWrite)
    }

    /// Reserves `bytes` of addresses as a read-write permission-map segment whose carved
    /// sub-allocations (such as [`crate::private::PrivateAllocation`]) emit their own per-block
    /// trace lifecycle events.
    pub(crate) fn reserve_segment(
        &mut self,
        background: &Background,
        bytes: usize,
        alignment: usize,
    ) -> Result<()> {
        self.reserve_untracked(background, bytes, alignment)?;
        self.region = Some(Region::map(
            self.context.device(),
            self.address,
            self.reserved,
            RegionAccess::ReadWrite,
        )?);
        self.traced_map = false;
        Ok(())
    }

    /// Reserves `bytes` of addresses, aligned to `alignment`, and takes them as one region of
    /// the device's permission map carrying initial access permission `access`.
    pub(crate) fn reserve_access(
        &mut self,
        background: &Background,
        bytes: usize,
        alignment: usize,
        access: RegionAccess,
    ) -> Result<()> {
        self.reserve_untracked(background, bytes, alignment)?;
        self.region = Some(Region::map(
            self.context.device(),
            self.address,
            self.reserved,
            access,
        )?);
        crate::trace::map_range(
            crate::trace::Range::Address(self.address),
            self.reserved as u64,
            access,
        );
        self.traced_map = true;
        Ok(())
    }

    /// Maps the whole of `handle` (`bytes` long) at `offset` into the range.
    pub(crate) fn map(
        &mut self,
        background: &Background,
        offset: usize,
        bytes: usize,
        handle: u64,
    ) -> Result<()> {
        let driver = driver()?;
        let address = self.address + offset as u64;
        {
            let op = crate::driver_gate::enter_driver_op(background, "cuMemMap");
            driver.check(
                // SAFETY: the target lies inside the reserved range, unmapped so far.
                unsafe { driver.mem_map(&op, address, bytes, 0, handle, 0) },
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
        background: &Background,
        quiet: &Quiet,
        devices: &[DeviceId],
        protection: Protection,
    ) -> Result<()> {
        self.rebind_with(quiet, region_access(protection), || {
            self.grant(background, devices, protection)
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
        background: &Background,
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
            self.replace(background, source, source_base, access, protection)
        });
        self.region = Some(region);
        replaced
    }

    /// [`Self::remap_from`]'s driver calls, once the permission map granted them.
    fn replace(
        &mut self,
        background: &Background,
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
                let _op =
                    crate::driver_gate::enter_driver_op(background, "cuMemRetainAllocationHandle");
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
                let op = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                // SAFETY: this range owns the mapped segment `[address, address + bytes)` and all
                // users drained it under `quiet`.
                driver.check(
                    unsafe { driver.mem_unmap(&op, address, bytes) },
                    "cuMemUnmap",
                )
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
            self.map(background, offset, bytes, handle)?;
        }
        self.grant(background, access, protection)
    }

    /// Grants `protection` over the whole range to each device. A grant
    /// over a mapped range changes its access in place, at an unchanged
    /// address.
    ///
    /// Preserves individual `cuMemMap` mapping boundaries in `self.mapped`, acquiring and
    /// releasing `driver_gate` once per whole mapped span so foreground serving collectives
    /// preempt cleanly between distinct mappings without violating CUDA VMM's requirement
    /// (`cuda.h`: `cuMemSetAccess` must cover whole `cuMemCreate`/`cuMemMap` allocations).
    pub(crate) fn grant(
        &self,
        background: &Background,
        devices: &[DeviceId],
        protection: Protection,
    ) -> Result<()> {
        if devices.is_empty() {
            return Ok(());
        }
        let descriptors = build_access_descriptors(devices, protection)?;
        let driver = driver()?;
        grant_spans_with(
            background,
            self.address,
            self.reserved,
            &self.mapped,
            |op, span_addr, span_bytes| {
                driver.check(
                    // SAFETY: `[span_addr, span_addr + span_bytes)` is a complete `cuMemMap`
                    // mapping of this range and `descriptors` stays live for the call.
                    unsafe {
                        driver.mem_set_access(
                            op,
                            span_addr,
                            span_bytes,
                            descriptors.as_ptr(),
                            descriptors.len(),
                        )
                    },
                    "cuMemSetAccess",
                )
            },
        )
    }

    /// Takes everything the range holds out of it (its mapped segments, its reserved addresses
    /// and its handles) as one teardown that releases them in that order; `None` when it holds
    /// nothing, or when the process discards its releases for exit. The range holds nothing
    /// afterwards.
    fn take_teardown(&mut self) -> Option<impl FnOnce(&Reclaim) -> Result<()> + Send + 'static> {
        let context = self.context.clone();
        let (address, reserved) = (self.address, self.reserved);
        let mapped = std::mem::take(&mut self.mapped);
        let handles = std::mem::take(&mut self.handles);
        let created_bytes = std::mem::take(&mut self.created_bytes);
        let private_reservations = std::mem::take(&mut self.private_reservations);
        let payloads = std::mem::take(
            self.payloads
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let traced_map = std::mem::take(&mut self.traced_map);
        self.address = 0;
        self.reserved = 0;
        if (address == 0
            && handles.is_empty()
            && created_bytes == 0
            && private_reservations.is_empty()
            && payloads.is_empty())
            || reclaim::discarding()
        {
            return None;
        }
        // The owner's last share dropped, so no lease of the range is held: the permission map
        // grants its unmap. A refused one leaves the range mapped and its handles held, leaking
        // them rather than unmapping memory a use may still address.
        if let Some(region) = self.region.take()
            && let Err((region, _)) = region.retire_and_unmap()
        {
            region.leak();
            if !private_reservations.is_empty() {
                reclaim::quarantine(private_reservations);
            }
            if !payloads.is_empty() {
                reclaim::quarantine(payloads);
            }
            return None;
        }
        if traced_map && address != 0 {
            let range = crate::trace::Range::Address(address);
            crate::trace::release(range);
            crate::trace::unmap(range);
        }
        Some(move |background: &Reclaim| {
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
                    let op =
                        crate::driver_gate::enter_serialized_driver_op(background, "cuMemUnmap");
                    // SAFETY: each segment was mapped by this range.
                    let status = unsafe { driver.mem_unmap(&op, segment, bytes) };
                    result = result.and(driver.check(status, "cuMemUnmap"));
                }
                if address != 0 {
                    if reclaim::discarding() {
                        return result;
                    }
                    let op = crate::driver_gate::enter_driver_op(background, "cuMemAddressFree");
                    // SAFETY: the range was reserved by this owner.
                    let status = unsafe { driver.mem_address_free(&op, address, reserved) };
                    result = result.and(driver.check(status, "cuMemAddressFree"));
                }
                for handle in handles {
                    if reclaim::discarding() {
                        return result;
                    }
                    let op = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                    // SAFETY: each handle is one reference owned by this range.
                    let status = unsafe { driver.mem_release(&op, handle) };
                    result = result.and(driver.check(status, "cuMemRelease"));
                }
                // Decrement `created_bytes` only after `cuMemRelease` has executed,
                // preventing drift against NVML accounting.
                if created_bytes > 0 {
                    context.state().sub_created_bytes(created_bytes);
                }
                result
            });
            drop(private_reservations);
            drop(payloads);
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
    pub(crate) fn release(mut self, reclaim: &Reclaim) -> Result<()> {
        match self.take_teardown() {
            Some(teardown) => reclaim::relaxed(|| teardown(reclaim)),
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

/// Applies `apply` to each whole mapped `cuMemMap` span in ascending address order, acquiring and
/// releasing `driver_gate` around each individual span so foreground `collective_submit` steps
/// preempt between distinct mappings without ever splitting a single `cuMemMap` allocation.
fn grant_spans_with(
    background: &Background,
    address: u64,
    reserved: usize,
    mapped: &[(u64, usize)],
    mut apply: impl FnMut(&crate::driver_gate::DriverOpGuard, u64, usize) -> Result<()>,
) -> Result<()> {
    if mapped.is_empty() {
        if reserved == 0 {
            return Ok(());
        }
        let op = crate::driver_gate::enter_serialized_driver_op(background, "cuMemSetAccess");
        return apply(&op, address, reserved);
    }
    let mut spans: Vec<(u64, usize)> = mapped.iter().copied().filter(|&(_, len)| len > 0).collect();
    spans.sort_unstable_by_key(|&(addr, _)| addr);
    for (addr, len) in spans {
        let op = crate::driver_gate::enter_serialized_driver_op(background, "cuMemSetAccess");
        apply(&op, addr, len)?;
    }
    Ok(())
}

/// Grants `protection` over the complete mapped `cuMemMap` span `[address, address + bytes)` to
/// every device in `devices`, holding `driver_gate` only for that single `cuMemSetAccess` call.
/// Runs with the mapping's context current.
pub(super) fn grant_devices(
    background: &Background,
    address: u64,
    bytes: usize,
    devices: &[DeviceId],
    protection: Protection,
) -> Result<()> {
    if bytes == 0 || devices.is_empty() {
        return Ok(());
    }
    let descriptors = build_access_descriptors(devices, protection)?;
    let driver = driver()?;
    let op = crate::driver_gate::enter_serialized_driver_op(background, "cuMemSetAccess");
    driver.check(
        // SAFETY: the caller guarantees `[address, address + bytes)` is a complete `cuMemMap`
        // mapping and `descriptors` stays live for the call.
        unsafe {
            driver.mem_set_access(&op, address, bytes, descriptors.as_ptr(), descriptors.len())
        },
        "cuMemSetAccess",
    )
}

/// Creates a process-local unexported physical VMM allocation of `bytes` on `device`
/// (`CU_MEM_HANDLE_TYPE_NONE`), consuming no POSIX file descriptor.
/// Runs with `device`'s primary context current.
pub(super) fn create_local_allocation(
    background: &Background,
    device: DeviceId,
    bytes: usize,
) -> Result<OwnedAllocationHandle> {
    let driver = driver()?;
    let properties =
        sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
    let op = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
    let mut handle = 0;
    driver.check(
        // SAFETY: the driver reads `properties` and writes one fresh handle to `handle`.
        unsafe { driver.mem_create(&op, &mut handle, bytes, &properties, 0) },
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

    use super::grant_spans_with;
    use crate::Error;

    #[test]
    fn grant_spans_preserves_whole_mapped_spans_without_splitting_and_short_circuits_on_error() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let g = 2 * 1024 * 1024;
            let seg_a = 0x2000_0000_u64;
            let seg_b = 0x3000_0000_u64;
            let seg_c = 0x4000_0000_u64;
            // Pass unsorted multi-granularity `cuMemMap` spans plus a zero-length entry: each span
            // must be granted intact (never sub-sliced into `g`-byte pieces) in ascending order.
            let mapped = vec![(seg_c, 4 * g), (seg_a, 0), (seg_b, 3 * g), (seg_a, 2 * g)];

            let mut visited = Vec::new();
            grant_spans_with(background, 0, 0, &mapped, |_op, addr, len| {
                visited.push((addr, len));
                Ok(())
            })
            .unwrap();
            assert_eq!(
                visited,
                vec![(seg_a, 2 * g), (seg_b, 3 * g), (seg_c, 4 * g)]
            );

            // Error on span 2 (`seg_b`) must short-circuit immediately without touching `seg_c`, and
            // leave `driver_gate` unlocked for subsequent foreground graph launches.
            let mut attempted = Vec::new();
            let err = grant_spans_with(background, 0, 0, &mapped, |_op, addr, len| {
                attempted.push((addr, len));
                if attempted.len() == 2 {
                    return Err(Error::invalid("injected cuMemSetAccess failure"));
                }
                Ok(())
            })
            .unwrap_err();
            assert!(err.to_string().contains("injected cuMemSetAccess failure"));
            assert_eq!(attempted, vec![(seg_a, 2 * g), (seg_b, 3 * g)]);
            let _launch = crate::driver_gate::enter_graph_launch();
            drop(_launch);

            // Empty `mapped` grants the whole `[address, address + reserved)` span when non-empty,
            // and invokes nothing when `reserved == 0`.
            let mut fallback = Vec::new();
            grant_spans_with(background, seg_a, 4 * g, &[], |_op, addr, len| {
                fallback.push((addr, len));
                Ok(())
            })
            .unwrap();
            assert_eq!(fallback, vec![(seg_a, 4 * g)]);

            fallback.clear();
            grant_spans_with(background, seg_a, 0, &[], |_op, addr, len| {
                fallback.push((addr, len));
                Ok(())
            })
            .unwrap();
            assert!(fallback.is_empty());
        })
    }

    #[test]
    fn grant_spans_releases_driver_gate_between_mapped_spans_so_graph_launch_preempts() {
        let span_bytes = 8 * 1024 * 1024;
        let base = 0x4000_0000_u64;

        // Phase 1: prove `grant_spans_with` holds `driver_gate` with tag `cuMemSetAccess` while
        // inside a span callback and releases it cleanly on exit.
        let (in_span_tx, in_span_rx) = mpsc::sync_channel(1);
        let (release_span_tx, release_span_rx) = mpsc::sync_channel(1);
        let holder_check = crate::background::spawn_immediate(move |background| {
            grant_spans_with(background, 0, 0, &[(base, span_bytes)], |_, _, _| {
                in_span_tx.send(()).unwrap();
                release_span_rx.recv().unwrap();
                Ok(())
            })
            .unwrap();
        });
        in_span_rx.recv().unwrap();
        assert!(
            crate::driver_gate::has_active_driver_holder("cuMemSetAccess"),
            "expected cuMemSetAccess driver_gate holder during span"
        );
        release_span_tx.send(()).unwrap();
        holder_check.join().unwrap();

        // Phase 2: prove mutual exclusion (zero overlap) AND strict mid-operation preemption of
        // foreground `enter_graph_launch` (Side A) between distinct `cuMemMap` spans of
        // `grant_spans_with` (Side B) without any sleep/yield/park_timeout.
        let in_span = Arc::new(AtomicUsize::new(0));
        let in_launch = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let spans_in_call = Arc::new(AtomicUsize::new(0));
        let mid_call_preempted = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));

        let span_count = 64usize;
        let mapped: Vec<(u64, usize)> = (0..span_count)
            .map(|i| (base + (i * span_bytes) as u64, span_bytes))
            .collect();
        let bg_in_span = Arc::clone(&in_span);
        let bg_in_launch = Arc::clone(&in_launch);
        let bg_overlap = Arc::clone(&overlap);
        let bg_spans = Arc::clone(&spans_in_call);
        let bg_stop = Arc::clone(&stop);

        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let bg = crate::background::spawn_immediate(move |background| {
            let mut signaled = false;
            while !bg_stop.load(Ordering::Acquire) {
                bg_spans.store(0, Ordering::Release);
                grant_spans_with(background, 0, 0, &mapped, |_, _, _| {
                    bg_in_span.fetch_add(1, Ordering::AcqRel);
                    if bg_in_launch.load(Ordering::Acquire) > 0 {
                        bg_overlap.store(true, Ordering::Release);
                    }
                    let done_now = bg_spans.fetch_add(1, Ordering::AcqRel) + 1;
                    if !signaled && done_now == 1 {
                        signaled = true;
                        ready_tx.send(()).unwrap();
                    }
                    bg_in_span.fetch_sub(1, Ordering::AcqRel);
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
            if in_span.load(Ordering::Acquire) > 0 {
                overlap.store(true, Ordering::Release);
            }
            let seen = spans_in_call.load(Ordering::Acquire);
            if seen > 0 && seen < span_count {
                // Foreground Side A acquired `driver_gate` strictly between mapped spans of an
                // in-flight `grant_spans_with` call; while `_launch` is held, Side B must not
                // advance past `seen`.
                assert_eq!(
                    spans_in_call.load(Ordering::Acquire),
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
            "cuMemSetAccess span overlapped foreground enter_graph_launch"
        );
        assert!(
            mid_call_preempted.load(Ordering::Acquire),
            "foreground enter_graph_launch never preempted between cuMemSetAccess spans"
        );
    }
}

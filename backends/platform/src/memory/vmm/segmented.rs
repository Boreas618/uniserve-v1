//! Single-alias segmented VMM reservation (`SegmentedMapping`).

use std::os::fd::{AsFd, OwnedFd};
use std::sync::Arc;

use super::handle::{
    HandleType, OwnedAllocationHandle, Protection, default_import_workers, import_descriptor,
    import_descriptors,
};
use super::physical::PhysicalAllocation;
use super::range::{VirtualRange, grant_devices};
use super::release::{
    ReleasedItem, ReleasedSegments, SET_ACCESS_CHUNK_BYTES, UNMAP_CHUNK_BYTES,
    coalesce_access_runs, coalesce_unmap_runs_indexed, enter_vmm_driver_op,
};

/// Number of consecutive `cuMemMap` segment calls issued before cooperatively yielding so live
/// serving collectives and scheduler threads interleave cleanly during multi-hundred-segment opens.
const MAP_YIELD_INTERVAL: usize = 4;
use crate::driver::driver;
use crate::{DeviceId, Error, PrimaryContext, Quiet, Result};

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
/// meanwhile ([`super::created_bytes`]). Dropping the mapping queues the teardown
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
    /// to this process meanwhile, and [`super::created_bytes`] counts it.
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
            .and_then(|created| created.fabric_handle())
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
        let (offset, bytes) = self.unmapped(index)?;
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let handle = import_descriptor(descriptor.as_fd())?;
        self.segments[index].3 = self.protection;
        self.map(index, offset, bytes, handle)
    }

    /// Maps every segment of `imports`, each `(index, descriptor)` of a physical allocation of
    /// its length that another process created, with the mapping's protection.
    ///
    /// Transactionally imports every descriptor before mapping any segment, and unwinds any
    /// mapped prefix on a driver mapping or access-grant error so no ungranted segment stays
    /// mapped.
    ///
    /// # Errors
    ///
    /// Fails when a segment does not exist, is duplicated, or is mapped already, before anything
    /// is mapped, or when the driver refuses.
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
        if let Some(dup) = placed.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::invalid(format!(
                "duplicate segment index {} in SegmentedMapping::import_many",
                dup[0].0
            )));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let protection = self.protection;

        let descriptors: Vec<&OwnedFd> = placed.iter().map(|&(_, _, _, d)| d).collect();
        let workers = default_import_workers(descriptors.len());
        let imported = import_descriptors(self.device, &descriptors, workers)?;

        let mut staged: Vec<(usize, usize, usize, OwnedAllocationHandle)> =
            Vec::with_capacity(placed.len());
        let unwind_staged = |staged: &[(usize, usize, usize, OwnedAllocationHandle)]| {
            for (idx, &(_, offset, bytes, _)) in staged.iter().enumerate() {
                let addr = self.address + offset as u64;
                {
                    let _op = enter_vmm_driver_op("cuMemUnmap");
                    // SAFETY: `addr` was freshly mapped for `bytes` inside this call and never
                    // exposed.
                    let _ = unsafe { driver.mem_unmap(addr, bytes) };
                }
                if idx + 1 < staged.len() {
                    std::thread::yield_now();
                }
            }
        };

        let placed_len = placed.len();
        for (idx, (&(index, offset, bytes, _), handle)) in placed.iter().zip(imported).enumerate() {
            let address = self.address + offset as u64;
            let map = {
                let _op = enter_vmm_driver_op("cuMemMap");
                driver.check(
                    // SAFETY: the target lies inside the reserved range, unmapped; CUDA requires
                    // `offset == 0` in `cuMemMap`.
                    unsafe { driver.mem_map(address, bytes, 0, handle.raw(), 0) },
                    "cuMemMap",
                )
            };
            if let Err(error) = map {
                unwind_staged(&staged);
                return Err(error);
            }
            staged.push((index, offset, bytes, handle));
            if (idx + 1).is_multiple_of(MAP_YIELD_INTERVAL) && idx + 1 < placed_len {
                std::thread::yield_now();
            }
        }

        // Coalesce contiguous mapped segments into runs capped at `SET_ACCESS_CHUNK_BYTES`
        // (without splitting any segment) so multi-GiB imports release `driver_gate` between
        // chunks instead of holding one multi-tens-of-ms `cuMemSetAccess` call.
        let runs = coalesce_access_runs(
            staged
                .iter()
                .map(|&(_, offset, bytes, _)| (offset, bytes, ())),
            SET_ACCESS_CHUNK_BYTES,
        );
        for (run_idx, &(offset, bytes, ())) in runs.iter().enumerate() {
            if let Err(error) = self.grant(offset, bytes, protection) {
                unwind_staged(&staged);
                return Err(error);
            }
            if run_idx + 1 < runs.len() {
                std::thread::yield_now();
            }
        }

        for (index, offset, _, handle) in staged {
            let address = self.address + offset as u64;
            self.segments[index].2 = Some(Arc::new(handle));
            self.segments[index].3 = protection;
            crate::trace::map(crate::trace::Range::Address(address));
        }
        Ok(())
    }

    /// Replace this range's backing at unchanged addresses under `quiet`, authorized through the
    /// range's [`crate::regions::Region`] in the permission map.
    ///
    /// Every incoming descriptor is imported before any live segment is unmapped, so an invalid
    /// descriptor leaves the existing mapping untouched. Each allocation is its byte extent and
    /// exported descriptor; their total must equal this range's size, though segment boundaries
    /// may differ.
    ///
    /// # Errors
    ///
    /// Fails before unmapping for incompatible allocation extents, descriptor import refusal, or
    /// permission-map refusal under `quiet`. A driver failure after unmapping leaves the range
    /// unusable; the caller must terminate execution rather than replay graphs.
    pub fn remap(
        &mut self,
        quiet: &Quiet,
        allocations: &[(usize, &OwnedFd)],
        protection: Protection,
    ) -> Result<()> {
        let granularity = HandleType::Descriptor.granularity(self.device)?;
        let mut extent = 0_usize;
        let mut next_segments = Vec::with_capacity(allocations.len());
        for &(bytes, _) in allocations {
            if bytes == 0 || !bytes.is_multiple_of(granularity) {
                return Err(Error::invalid(
                    "remapped allocations must be multiples of the allocation granularity",
                ));
            }
            next_segments.push((extent, bytes));
            extent = extent
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("remapped extent overflows"))?;
        }
        if extent != self.bytes {
            return Err(Error::invalid("remapping requires the same byte extent"));
        }

        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        // Pre-import every replacement handle BEFORE unmapping any live segment so descriptor
        // errors leave the current mapping completely intact.
        let descriptors: Vec<&OwnedFd> = allocations.iter().map(|&(_, d)| d).collect();
        let workers = default_import_workers(descriptors.len());
        let imported = import_descriptors(self.device, &descriptors, workers)?;

        let device = self.device;
        let base_addr = self.address;
        let access = &self.access;
        let segments = &mut self.segments;
        let reserved = &mut self.reserved;
        let created = &mut self.created;
        let private_reservations = &mut self.private_reservations;
        let default_protection = &mut self.protection;

        self.range.rebind_with(quiet, || {
            // Unmap all currently mapped segments first and release their physical handles only
            // after every unmap succeeds.
            let mut spans = Vec::with_capacity(segments.len());
            for (index, &(offset, bytes, ref handle, _)) in segments.iter().enumerate() {
                if handle.is_some() {
                    spans.push((base_addr + offset as u64, bytes, index));
                }
            }
            let runs = coalesce_unmap_runs_indexed(spans, UNMAP_CHUNK_BYTES);
            let run_count = runs.len();
            let mut unmapped_indices = Vec::new();
            for (run_idx, (addr, bytes, tags)) in runs.into_iter().enumerate() {
                {
                    let _op = enter_vmm_driver_op("cuMemUnmap");
                    // SAFETY: `[addr, addr + bytes)` is a contiguous run mapped by this mapping.
                    driver.check(unsafe { driver.mem_unmap(addr, bytes) }, "cuMemUnmap")?;
                }
                unmapped_indices.extend(tags);
                if run_idx + 1 < run_count {
                    std::thread::yield_now();
                }
            }
            let mut old_items = Vec::with_capacity(unmapped_indices.len());
            for index in unmapped_indices {
                let (offset, bytes, handle, _) = &mut segments[index];
                if let Some(handle) = handle.take() {
                    let addr = base_addr + *offset as u64;
                    *bytes = reserved[index];
                    crate::trace::release(crate::trace::Range::Address(addr));
                    crate::trace::unmap(crate::trace::Range::Address(addr));
                    old_items.push(ReleasedItem::Single {
                        handle,
                        created: created[index].take(),
                        reservation: private_reservations[index].take(),
                    });
                }
            }
            let old_batch = ReleasedSegments {
                device,
                unmap_result: Ok(()),
                items: old_items,
            };
            old_batch.release()?;

            // Map every pre-imported segment and grant access over the whole contiguous range.
            let mut mapped_prefix: Vec<(usize, usize, OwnedAllocationHandle)> =
                Vec::with_capacity(next_segments.len());
            let unwind_new = |mapped: &[(usize, usize, OwnedAllocationHandle)]| {
                for (idx, &(offset, bytes, _)) in mapped.iter().enumerate() {
                    {
                        let _op = enter_vmm_driver_op("cuMemUnmap");
                        // SAFETY: freshly mapped inside this remap call.
                        let _ = unsafe { driver.mem_unmap(base_addr + offset as u64, bytes) };
                    }
                    if idx + 1 < mapped.len() {
                        std::thread::yield_now();
                    }
                }
            };
            let next_len = next_segments.len();
            for (idx, ((offset, bytes), handle)) in
                next_segments.into_iter().zip(imported).enumerate()
            {
                let addr = base_addr + offset as u64;
                let map_res = {
                    let _op = enter_vmm_driver_op("cuMemMap");
                    driver.check(
                        // SAFETY: `[addr, addr + bytes)` was unmapped immediately above.
                        unsafe { driver.mem_map(addr, bytes, 0, handle.raw(), 0) },
                        "cuMemMap",
                    )
                };
                if let Err(error) = map_res {
                    unwind_new(&mapped_prefix);
                    return Err(error);
                }
                mapped_prefix.push((offset, bytes, handle));
                if (idx + 1).is_multiple_of(MAP_YIELD_INTERVAL) && idx + 1 < next_len {
                    std::thread::yield_now();
                }
            }
            let access_runs = coalesce_access_runs(
                mapped_prefix
                    .iter()
                    .map(|&(offset, bytes, _)| (offset, bytes, ())),
                SET_ACCESS_CHUNK_BYTES,
            );
            for (run_idx, &(offset, bytes, ())) in access_runs.iter().enumerate() {
                if let Err(error) =
                    grant_devices(base_addr + offset as u64, bytes, access, protection)
                {
                    unwind_new(&mapped_prefix);
                    return Err(error);
                }
                if run_idx + 1 < access_runs.len() {
                    std::thread::yield_now();
                }
            }

            reserved.clear();
            segments.clear();
            created.clear();
            private_reservations.clear();
            for (offset, bytes, handle) in mapped_prefix {
                reserved.push(bytes);
                segments.push((offset, bytes, Some(Arc::new(handle)), protection));
                created.push(None);
                private_reservations.push(None);
                crate::trace::map(crate::trace::Range::Address(base_addr + offset as u64));
            }
            *default_protection = protection;
            Ok(())
        })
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
    /// Runs `cuMemUnmap` before detaching segment handles so a driver unmap failure never causes
    /// `cuMemRelease` to run on handles that remain mapped in GPU page tables.
    ///
    /// # Errors
    ///
    /// Fails if any index is out of range or the primary context / driver cannot be entered.
    pub fn take_release_many(&mut self, indices: &[usize]) -> Result<ReleasedSegments> {
        let mut unique: Vec<usize> = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some((_, _, handle, _)) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if handle.is_some() {
                unique.push(index);
            }
        }
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            return Ok(ReleasedSegments::empty(self.device));
        }

        // Retain and enter the context BEFORE unmapping or mutating `self.segments`.
        let context = PrimaryContext::retain(self.device)?;
        let _guard = context.enter()?;
        let driver = driver()?;

        let mut spans: Vec<(u64, usize, usize)> = Vec::with_capacity(unique.len());
        for &index in &unique {
            let (offset, bytes, _, _) = self.segments[index];
            spans.push((self.address + offset as u64, bytes, index));
        }

        let runs = coalesce_unmap_runs_indexed(spans, UNMAP_CHUNK_BYTES);
        let run_count = runs.len();
        let mut unmap_result = Ok(());
        let mut unmapped_indices: Vec<usize> = Vec::with_capacity(unique.len());
        for (run_idx, (address, bytes, tags)) in runs.into_iter().enumerate() {
            let unmapped = {
                let _op = enter_vmm_driver_op("cuMemUnmap");
                // SAFETY: `[address, address + bytes)` is a contiguous run mapped by this mapping.
                driver.check(unsafe { driver.mem_unmap(address, bytes) }, "cuMemUnmap")
            };
            if unmapped.is_ok() {
                unmapped_indices.extend(tags);
            }
            unmap_result = unmap_result.and(unmapped);
            if run_idx + 1 < run_count {
                std::thread::yield_now();
            }
        }

        // Detach handles and emit trace unmap events strictly for segments whose `cuMemUnmap`
        // run succeeded.
        let mut items: Vec<ReleasedItem> = Vec::with_capacity(unmapped_indices.len());
        for index in unmapped_indices {
            let (offset, bytes, handle, _) = &mut self.segments[index];
            let Some(handle) = handle.take() else {
                continue;
            };
            let address = self.address + *offset as u64;
            // Unmapped, the segment holds its reserved length again.
            *bytes = self.reserved[index];
            let created = self.created[index].take();
            let reservation = self.private_reservations[index].take();
            crate::trace::release(crate::trace::Range::Address(address));
            crate::trace::unmap(crate::trace::Range::Address(address));
            items.push(ReleasedItem::Single {
                handle,
                created,
                reservation,
            });
        }

        Ok(ReleasedSegments {
            device: self.device,
            unmap_result,
            items,
        })
    }

    /// Changes every mapped segment's access in place under `quiet`, authorized through the
    /// range's [`crate::regions::Region`] in the permission map; segments mapped later take the
    /// same protection.
    ///
    /// # Errors
    ///
    /// Fails when the permission map refuses under `quiet` or the driver refuses.
    pub fn protect(&mut self, quiet: &Quiet, protection: Protection) -> Result<()> {
        let mut mapped_segs: Vec<(usize, usize, usize, Protection)> = Vec::new();
        for (index, &(offset, bytes, ref handle, old_prot)) in self.segments.iter().enumerate() {
            if handle.is_some() {
                mapped_segs.push((offset, bytes, index, old_prot));
            }
        }
        mapped_segs.sort_unstable_by_key(|&(offset, ..)| offset);

        struct ProtectRun {
            offset: usize,
            bytes: usize,
            members: Vec<(usize, usize, usize, Protection)>,
        }
        let mut runs: Vec<ProtectRun> = Vec::new();
        for item in mapped_segs {
            let (offset, bytes, _, _) = item;
            match runs.last_mut() {
                Some(run)
                    if run.offset + run.bytes == offset
                        && run
                            .bytes
                            .checked_add(bytes)
                            .is_some_and(|total| total <= SET_ACCESS_CHUNK_BYTES) =>
                {
                    run.bytes += bytes;
                    run.members.push(item);
                }
                _ => runs.push(ProtectRun {
                    offset,
                    bytes,
                    members: vec![item],
                }),
            }
        }

        let device = self.device;
        let base_addr = self.address;
        let access = &self.access;
        let segments = &mut self.segments;
        let default_protection = &mut self.protection;

        self.range.rebind_with(quiet, || {
            let context = PrimaryContext::retain(device)?;
            let _guard = context.enter()?;

            for (applied_runs, run) in runs.iter().enumerate() {
                if let Err(error) =
                    grant_devices(base_addr + run.offset as u64, run.bytes, access, protection)
                {
                    // Attempt to revert previously applied runs to their original protection;
                    // record exact protection for any segment whose rollback also fails.
                    for applied in &runs[..applied_runs] {
                        for &(seg_off, seg_bytes, idx, old_prot) in &applied.members {
                            if grant_devices(
                                base_addr + seg_off as u64,
                                seg_bytes,
                                access,
                                old_prot,
                            )
                            .is_err()
                            {
                                segments[idx].3 = protection;
                            }
                        }
                    }
                    return Err(error);
                }
                if applied_runs + 1 < runs.len() {
                    std::thread::yield_now();
                }
            }

            for seg in segments.iter_mut() {
                seg.3 = protection;
            }
            *default_protection = protection;
            Ok(())
        })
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
            let _op = enter_vmm_driver_op("cuMemMap");
            driver.check(
                // SAFETY: the target lies inside the reserved range, unmapped.
                unsafe { driver.mem_map(address, bytes, 0, handle.raw(), 0) },
                "cuMemMap",
            )?;
        }
        if let Err(error) = self.grant(offset, bytes, self.segments[index].3) {
            // Unwind the mapping before `handle` drops so no VA range stays mapped without access.
            let _op = enter_vmm_driver_op("cuMemUnmap");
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

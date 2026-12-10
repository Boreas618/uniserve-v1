//! Single-alias segmented VMM reservation (`SegmentedMapping`).

use std::os::fd::{AsFd, OwnedFd};
use std::sync::Arc;

use super::handle::{
    HandleType, OwnedAllocationHandle, Protection, default_import_workers, import_descriptor,
    import_descriptors,
};
use super::physical::PhysicalAllocation;
use super::range::{VirtualRange, grant_devices};
use super::release::{ReleasedItem, ReleasedSegments};
use crate::driver::driver;
use crate::regions::region_access;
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
/// Reserved unmapped segment prepared under a brief [`SegmentedMapping`] lock so `private::reserve`,
/// `PhysicalAllocation::create_with_lock`, `cuMemImportFromShareableHandle`, `cuMemMap`, and
/// `cuMemSetAccess` execute completely outside the mapping mutex.
#[must_use]
pub struct SegmentedCreatePlan {
    device: DeviceId,
    address: u64,
    access: Arc<[DeviceId]>,
    protection: Protection,
    index: usize,
    offset: usize,
    bytes: usize,
    reserved: usize,
    check_granularity: bool,
}

/// Staged created segment produced outside [`SegmentedMapping`]'s mutex, ready for O(1) commit via
/// [`SegmentedMapping::commit_create`].
#[must_use]
pub struct SegmentedCreated {
    index: usize,
    offset: usize,
    bytes: usize,
    protection: Protection,
    handle: OwnedAllocationHandle,
    created: PhysicalAllocation,
    reservation: crate::private::PrivateReservation,
}

/// Reserved unmapped segment indices prepared under a brief [`SegmentedMapping`] lock so
/// `import_descriptors`, `cuMemMap`, and per-segment `cuMemSetAccess` execute completely outside
/// the mapping mutex.
#[must_use]
pub struct SegmentedImportPlan {
    device: DeviceId,
    address: u64,
    access: Arc<[DeviceId]>,
    protection: Protection,
    /// `(index, offset, bytes, caller_pos)` sorted by ascending `offset`.
    placed: Vec<(usize, usize, usize, usize)>,
}

/// Staged imported segments produced outside [`SegmentedMapping`]'s mutex, ready for O(k) commit
/// via [`SegmentedMapping::commit_import_many`].
#[must_use]
pub struct SegmentedImported {
    protection: Protection,
    staged: Vec<(usize, usize, OwnedAllocationHandle)>,
}

/// Reserved indices to clear from `in_flight` via [`SegmentedMapping::abort_in_flight`] after an
/// out-of-lock create/import failure.
#[must_use]
pub struct SegmentedAbort {
    indices: Vec<usize>,
}

/// Pre-validated unmap plan prepared under a brief [`SegmentedMapping`] lock so per-segment
/// `cuMemUnmap` calls execute completely outside the mapping mutex.
#[must_use]
pub struct SegmentedUnmapPlan {
    device: DeviceId,
    indices: Vec<usize>,
    spans: Vec<(u64, usize, usize)>,
}

/// Result of executing a [`SegmentedUnmapPlan`] outside [`SegmentedMapping`]'s mutex, consumed by
/// [`SegmentedMapping::commit_unmap_many`].
#[must_use]
pub struct SegmentedUnmapOutcome {
    indices: Vec<usize>,
    unmapped_indices: Vec<usize>,
    unmap_result: Result<()>,
}

pub struct SegmentedMapping {
    device: DeviceId,
    address: u64,
    bytes: usize,
    /// The devices granted access, `device` first.
    access: Arc<[DeviceId]>,
    /// The protection a segment is mapped with unless it states its own.
    protection: Protection,
    /// Each segment's offset and length, its refcounted physical handle while mapped (shared when
    /// multiple segments map sub-ranges of one exported allocation), and the protection it is
    /// mapped with. A mapped segment's length is the bytes mapped at its offset, which a segment
    /// created within its reserved length ([`Self::create_within`]) holds fewer of.
    segments: Vec<(usize, usize, Option<Arc<OwnedAllocationHandle>>, Protection)>,
    /// Each segment's reserved length: what an unmapped segment's length returns to.
    reserved: Vec<usize>,
    /// Per-segment in-flight guard preventing overlapping VMM mutations while driver calls run
    /// outside the caller's mapping mutex.
    in_flight: Vec<bool>,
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
            access: Arc::from(devices),
            protection: Protection::ReadWrite,
            in_flight: vec![false; segments.len()],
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
        let plan = self.prepare_create(index, None)?;
        match plan.execute() {
            Ok((created, descriptor)) => {
                self.commit_create(created);
                Ok(descriptor)
            }
            Err((error, abort)) => {
                self.abort_in_flight(abort);
                Err(error)
            }
        }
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
        let plan = self.prepare_create(index, Some(bytes))?;
        match plan.execute() {
            Ok((created, _descriptor)) => {
                self.commit_create(created);
                Ok(())
            }
            Err((error, abort)) => {
                self.abort_in_flight(abort);
                Err(error)
            }
        }
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::create`] / [`Self::create_within`]:
    /// validates `index` is unmapped and not `in_flight`, marks it `in_flight`, and returns a
    /// [`SegmentedCreatePlan`] so allocation, `cuMemMap`, and `cuMemSetAccess` run outside the
    /// mutex.
    pub fn prepare_create(
        &mut self,
        index: usize,
        bytes: Option<usize>,
    ) -> Result<SegmentedCreatePlan> {
        let (offset, reserved) = self.unmapped(index)?;
        let (target_bytes, check_granularity) = match bytes {
            Some(b) => {
                if b == 0 || b > reserved {
                    return Err(Error::invalid(format!(
                        "segment {index} of {reserved} bytes cannot hold {b} bytes"
                    )));
                }
                (b, true)
            }
            None => (reserved, false),
        };
        self.in_flight[index] = true;
        Ok(SegmentedCreatePlan {
            device: self.device,
            address: self.address,
            access: Arc::clone(&self.access),
            protection: self.protection,
            index,
            offset,
            bytes: target_bytes,
            reserved,
            check_granularity,
        })
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_create`]: clears `in_flight`,
    /// installs the created segment handles, and emits the trace map event.
    pub fn commit_create(&mut self, created: SegmentedCreated) {
        let index = created.index;
        self.in_flight[index] = false;
        self.segments[index].1 = created.bytes;
        self.segments[index].2 = Some(Arc::new(created.handle));
        self.segments[index].3 = created.protection;
        self.created[index] = Some(Arc::new(created.created));
        self.private_reservations[index] = Some(created.reservation);
        crate::trace::map(crate::trace::Range::Address(
            self.address + created.offset as u64,
        ));
    }

    /// Phase 3 rollback (under brief mapping mutex): clears `in_flight` on reserved segment slots
    /// whose out-of-lock create or import step failed.
    pub fn abort_in_flight(&mut self, abort: SegmentedAbort) {
        for index in abort.indices {
            if let Some(flag) = self.in_flight.get_mut(index) {
                *flag = false;
            }
        }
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
        if imports.is_empty() {
            return Ok(());
        }
        let indices: Vec<usize> = imports.iter().map(|&(idx, _)| idx).collect();
        let descriptors: Vec<&OwnedFd> = imports.iter().map(|&(_, fd)| fd).collect();
        let plan = self.prepare_import_many(&indices)?;
        match plan.execute(&descriptors) {
            Ok(imported) => {
                self.commit_import_many(imported);
                Ok(())
            }
            Err((error, abort)) => {
                self.abort_in_flight(abort);
                Err(error)
            }
        }
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::import_many`]: validates every segment in
    /// `indices` is unmapped, unique, and not `in_flight`, marks them `in_flight`, and returns a
    /// [`SegmentedImportPlan`] so `import_descriptors`, `cuMemMap`, and per-segment
    /// `cuMemSetAccess` execute completely outside the mutex.
    pub fn prepare_import_many(&mut self, indices: &[usize]) -> Result<SegmentedImportPlan> {
        let mut placed = Vec::with_capacity(indices.len());
        for (pos, &index) in indices.iter().enumerate() {
            let (offset, bytes) = self.unmapped(index)?;
            placed.push((index, offset, bytes, pos));
        }
        // Runs are found in address order, whatever order the caller named the segments in.
        placed.sort_by_key(|&(_, offset, _, _)| offset);
        if let Some(dup) = placed.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::invalid(format!(
                "duplicate segment index {} in SegmentedMapping::import_many",
                dup[0].0
            )));
        }
        for &(index, _, _, _) in &placed {
            self.in_flight[index] = true;
        }
        Ok(SegmentedImportPlan {
            device: self.device,
            address: self.address,
            access: Arc::clone(&self.access),
            protection: self.protection,
            placed,
        })
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_import_many`]: clears `in_flight`,
    /// installs every imported segment handle, and emits trace map events.
    pub fn commit_import_many(&mut self, imported: SegmentedImported) {
        let protection = imported.protection;
        for (index, offset, handle) in imported.staged {
            let address = self.address + offset as u64;
            self.in_flight[index] = false;
            self.segments[index].2 = Some(Arc::new(handle));
            self.segments[index].3 = protection;
            crate::trace::map(crate::trace::Range::Address(address));
        }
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
        if self.in_flight.iter().any(|&busy| busy) {
            return Err(Error::invalid(
                "cannot remap segmented range while a segment VMM operation is in flight",
            ));
        }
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

        self.range
            .rebind_with(quiet, region_access(protection), || {
                // Unmap all currently mapped segments at natural single-segment granularity; on a
                // partial unmap failure, still detach and release every segment already unmapped so
                // `Drop` or retries never double-unmap them.
                let mut spans = Vec::with_capacity(segments.len());
                for (index, &(offset, bytes, ref handle, _)) in segments.iter().enumerate() {
                    if handle.is_some() && bytes > 0 {
                        spans.push((base_addr + offset as u64, bytes, index));
                    }
                }
                let (unmapped_indices, unmap_err) = unmap_spans_until_err(spans, |addr, bytes| {
                    // SAFETY: `[addr, addr + bytes)` is one mapped segment owned by this mapping.
                    driver.check(unsafe { driver.mem_unmap(addr, bytes) }, "cuMemUnmap")
                });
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
                let release_res = old_batch.release();
                if let Some(error) = unmap_err {
                    return Err(error);
                }
                release_res?;

                // Map every pre-imported segment and grant access per segment.
                let mut mapped_prefix: Vec<(usize, usize, OwnedAllocationHandle)> =
                    Vec::with_capacity(next_segments.len());
                let unwind_new = |mapped: &[(usize, usize, OwnedAllocationHandle)]| {
                    for &(offset, bytes, _) in mapped {
                        let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
                        // SAFETY: freshly mapped inside this remap call.
                        let _ = unsafe { driver.mem_unmap(base_addr + offset as u64, bytes) };
                    }
                };
                for ((offset, bytes), handle) in next_segments.into_iter().zip(imported) {
                    let addr = base_addr + offset as u64;
                    let map_res = {
                        let _op = crate::driver_gate::enter_driver_op("cuMemMap");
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
                }
                for &(offset, bytes, _) in &mapped_prefix {
                    if bytes == 0 {
                        continue;
                    }
                    if let Err(error) =
                        grant_devices(base_addr + offset as u64, bytes, access, protection)
                    {
                        unwind_new(&mapped_prefix);
                        return Err(error);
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
            })?;
        self.in_flight = vec![false; self.segments.len()];
        Ok(())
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

    /// Unmaps every mapped segment in `indices` in one context entry using per-segment
    /// `cuMemUnmap` calls (releasing `driver_gate` after each segment), and releases their
    /// physical handles.
    ///
    /// # Errors
    ///
    /// Fails if any index is out of range or the driver refuses.
    pub fn release_many(&mut self, indices: &[usize]) -> Result<()> {
        self.take_release_many(indices)?.release()
    }

    /// Unmaps every mapped segment in `indices` in one context entry using per-segment
    /// `cuMemUnmap` calls (releasing `driver_gate` after each segment), returning the detached
    /// physical handles in a [`ReleasedSegments`] batch so callers can run `cuMemRelease` outside
    /// the mapping mutex.
    ///
    /// Runs `cuMemUnmap` before detaching segment handles so a driver unmap failure never causes
    /// `cuMemRelease` to run on handles that remain mapped in GPU page tables.
    ///
    /// # Errors
    ///
    /// Fails if any index is out of range or the primary context / driver cannot be entered.
    pub fn take_release_many(&mut self, indices: &[usize]) -> Result<ReleasedSegments> {
        let plan = self.prepare_unmap_many(indices)?;
        let outcome = plan.execute();
        Ok(self.commit_unmap_many(outcome))
    }

    /// Phase 1 (under brief mapping mutex) for [`Self::take_release_many`]: validates bounds and
    /// `in_flight`, marks every mapped target `in_flight`, and returns a [`SegmentedUnmapPlan`] so
    /// per-segment `cuMemUnmap` calls execute completely outside the mutex.
    pub fn prepare_unmap_many(&mut self, indices: &[usize]) -> Result<SegmentedUnmapPlan> {
        let mut unique: Vec<usize> = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some((_, _, handle, _)) = self.segments.get(index) else {
                return Err(Error::invalid(format!("segment {index} does not exist")));
            };
            if self.in_flight[index] {
                return Err(Error::invalid(format!(
                    "segment {index} has a VMM operation in flight"
                )));
            }
            if handle.is_some() {
                unique.push(index);
            }
        }
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            return Ok(SegmentedUnmapPlan {
                device: self.device,
                indices: Vec::new(),
                spans: Vec::new(),
            });
        }
        let mut spans: Vec<(u64, usize, usize)> = Vec::with_capacity(unique.len());
        for &index in &unique {
            self.in_flight[index] = true;
            let (offset, bytes, _, _) = self.segments[index];
            spans.push((self.address + offset as u64, bytes, index));
        }
        Ok(SegmentedUnmapPlan {
            device: self.device,
            indices: unique,
            spans,
        })
    }

    /// Phase 3 (under brief mapping mutex) for [`Self::prepare_unmap_many`]: clears `in_flight`,
    /// detaches handles and emits trace unmap events strictly for segments whose `cuMemUnmap`
    /// succeeded, and returns a [`ReleasedSegments`] batch for out-of-lock `cuMemRelease`.
    pub fn commit_unmap_many(&mut self, outcome: SegmentedUnmapOutcome) -> ReleasedSegments {
        for index in outcome.indices {
            if let Some(flag) = self.in_flight.get_mut(index) {
                *flag = false;
            }
        }
        let mut items: Vec<ReleasedItem> = Vec::with_capacity(outcome.unmapped_indices.len());
        for index in outcome.unmapped_indices {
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

        ReleasedSegments {
            device: self.device,
            unmap_result: outcome.unmap_result,
            items,
        }
    }

    /// Changes every mapped segment's access in place under `quiet`, authorized through the
    /// range's [`crate::regions::Region`] in the permission map; segments mapped later take the
    /// same protection.
    ///
    /// # Errors
    ///
    /// Fails when the permission map refuses under `quiet` or the driver refuses.
    pub fn protect(&mut self, quiet: &Quiet, protection: Protection) -> Result<()> {
        if self.in_flight.iter().any(|&busy| busy) {
            return Err(Error::invalid(
                "cannot protect segmented range while a segment VMM operation is in flight",
            ));
        }
        let mut mapped_segs: Vec<(usize, usize, usize, Protection)> = Vec::new();
        for (index, &(offset, bytes, ref handle, old_prot)) in self.segments.iter().enumerate() {
            if handle.is_some() && bytes > 0 {
                mapped_segs.push((offset, bytes, index, old_prot));
            }
        }
        mapped_segs.sort_unstable_by_key(|&(offset, ..)| offset);

        let device = self.device;
        let base_addr = self.address;
        let access = &self.access;
        let segments = &mut self.segments;
        let default_protection = &mut self.protection;

        self.range
            .rebind_with(quiet, region_access(protection), || {
                let context = PrimaryContext::retain(device)?;
                let _guard = context.enter()?;

                // Issue `cuMemSetAccess` at natural single-segment granularity (releasing
                // `driver_gate` between segments) so freezing/thawing multi-GiB arenas lets
                // foreground `collective_submit` preempt cleanly.
                let (result, stuck_changed) = apply_segment_protections_with(
                    base_addr,
                    &mapped_segs,
                    protection,
                    |addr, bytes, prot| grant_devices(addr, bytes, access, prot),
                );
                match result {
                    Ok(()) => {
                        for seg in segments.iter_mut() {
                            seg.3 = protection;
                        }
                        *default_protection = protection;
                        Ok(())
                    }
                    Err(error) => {
                        for idx in stuck_changed {
                            segments[idx].3 = protection;
                        }
                        Err(error)
                    }
                }
            })?;
        for &(offset, ..) in &mapped_segs {
            crate::trace::remap(crate::trace::Range::Address(base_addr + offset as u64));
        }
        Ok(())
    }

    /// Segment `index`'s offset and length, when it is not mapped and not `in_flight`.
    fn unmapped(&self, index: usize) -> Result<(usize, usize)> {
        if self.in_flight.get(index).copied().unwrap_or(false) {
            return Err(Error::invalid(format!(
                "segment {index} has a VMM operation in flight"
            )));
        }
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
            let _op = crate::driver_gate::enter_driver_op("cuMemMap");
            driver.check(
                // SAFETY: the target lies inside the reserved range, unmapped.
                unsafe { driver.mem_map(address, bytes, 0, handle.raw(), 0) },
                "cuMemMap",
            )?;
        }
        if let Err(error) = self.grant(offset, bytes, self.segments[index].3) {
            // Unwind the mapping before `handle` drops so no VA range stays mapped without access.
            let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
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

impl SegmentedCreatePlan {
    fn into_abort(self) -> SegmentedAbort {
        SegmentedAbort {
            indices: vec![self.index],
        }
    }

    /// Executes `private::reserve`, `PhysicalAllocation::create_with_lock`,
    /// `cuMemImportFromShareableHandle`, `cuMemMap`, and `cuMemSetAccess` completely outside any
    /// [`SegmentedMapping`] mutex.
    pub fn execute(
        self,
    ) -> std::result::Result<(SegmentedCreated, OwnedFd), (Error, SegmentedAbort)> {
        if self.check_granularity {
            let granularity = match PhysicalAllocation::granularity(self.device) {
                Ok(granularity) => granularity,
                Err(error) => return Err((error, self.into_abort())),
            };
            if self.bytes == 0
                || !self.bytes.is_multiple_of(granularity)
                || self.bytes > self.reserved
            {
                return Err((
                    Error::invalid(format!(
                        "segment {} of {} bytes cannot hold a part of {} bytes in multiples of \
                         the {granularity}-byte granularity",
                        self.index, self.reserved, self.bytes
                    )),
                    self.into_abort(),
                ));
            }
        }
        let reservation = match crate::private::reserve(
            self.device,
            self.bytes as u64,
            crate::private::NvmlPresence::Excluded,
        ) {
            Ok(reservation) => reservation,
            Err(error) => return Err((error, self.into_abort())),
        };
        let window = crate::private::lock_device_window(self.device);
        let (created, descriptor) =
            match PhysicalAllocation::create_with_lock(self.device, self.bytes, &window) {
                Ok(pair) => pair,
                Err(error) => return Err((error, self.into_abort())),
            };
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, self.into_abort())),
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return Err((error, self.into_abort())),
        };
        let handle = match import_descriptor(descriptor.as_fd()) {
            Ok(handle) => handle,
            Err(error) => return Err((error, self.into_abort())),
        };
        let address = self.address + self.offset as u64;
        let mapped = {
            let _op = crate::driver_gate::enter_driver_op("cuMemMap");
            driver.check(
                // SAFETY: `[address, address + self.bytes)` lies inside the reserved range, unmapped.
                unsafe { driver.mem_map(address, self.bytes, 0, handle.raw(), 0) },
                "cuMemMap",
            )
        };
        if let Err(error) = mapped {
            return Err((error, self.into_abort()));
        }
        if let Err(error) = grant_devices(address, self.bytes, &self.access, self.protection) {
            let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
            // SAFETY: unwind the fresh mapping made immediately above before dropping `handle`.
            let _ = unsafe { driver.mem_unmap(address, self.bytes) };
            return Err((error, self.into_abort()));
        }
        Ok((
            SegmentedCreated {
                index: self.index,
                offset: self.offset,
                bytes: self.bytes,
                protection: self.protection,
                handle,
                created,
                reservation,
            },
            descriptor,
        ))
    }
}

impl SegmentedImportPlan {
    fn into_abort(self) -> SegmentedAbort {
        SegmentedAbort {
            indices: self.placed.into_iter().map(|(index, ..)| index).collect(),
        }
    }

    /// Executes `import_descriptors`, `cuMemMap`, and per-segment `cuMemSetAccess` completely
    /// outside any [`SegmentedMapping`] mutex, unwinding cleanly on error.
    pub fn execute(
        self,
        descriptors: &[&OwnedFd],
    ) -> std::result::Result<SegmentedImported, (Error, SegmentedAbort)> {
        if self.placed.is_empty() {
            return Ok(SegmentedImported {
                protection: self.protection,
                staged: Vec::new(),
            });
        }
        if descriptors.len() != self.placed.len() {
            return Err((
                Error::invalid(format!(
                    "expected {} descriptors for reserved slots, got {}",
                    self.placed.len(),
                    descriptors.len()
                )),
                self.into_abort(),
            ));
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => return Err((error, self.into_abort())),
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => return Err((error, self.into_abort())),
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return Err((error, self.into_abort())),
        };
        let ordered_fds: Vec<&OwnedFd> = self
            .placed
            .iter()
            .map(|&(_, _, _, pos)| descriptors[pos])
            .collect();
        let workers = default_import_workers(ordered_fds.len());
        let imported = match import_descriptors(self.device, &ordered_fds, workers) {
            Ok(imported) => imported,
            Err(error) => return Err((error, self.into_abort())),
        };

        let mut staged: Vec<(usize, usize, usize, OwnedAllocationHandle)> =
            Vec::with_capacity(self.placed.len());
        let unwind_staged = |staged: &[(usize, usize, usize, OwnedAllocationHandle)]| {
            for &(_, offset, bytes, _) in staged {
                let addr = self.address + offset as u64;
                let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `addr` was freshly mapped for `bytes` inside this call and never exposed.
                let _ = unsafe { driver.mem_unmap(addr, bytes) };
            }
        };

        for (&(index, offset, bytes, _), handle) in self.placed.iter().zip(imported) {
            let address = self.address + offset as u64;
            let map = {
                let _op = crate::driver_gate::enter_driver_op("cuMemMap");
                driver.check(
                    // SAFETY: the target lies inside the reserved range, unmapped; CUDA requires
                    // `offset == 0` in `cuMemMap`.
                    unsafe { driver.mem_map(address, bytes, 0, handle.raw(), 0) },
                    "cuMemMap",
                )
            };
            if let Err(error) = map {
                unwind_staged(&staged);
                return Err((error, self.into_abort()));
            }
            staged.push((index, offset, bytes, handle));
        }

        let mut access_spans: Vec<(usize, usize)> = staged
            .iter()
            .filter_map(|&(_, offset, bytes, _)| (bytes > 0).then_some((offset, bytes)))
            .collect();
        access_spans.sort_unstable_by_key(|&(offset, _)| offset);
        for (offset, bytes) in access_spans {
            if let Err(error) = grant_devices(
                self.address + offset as u64,
                bytes,
                &self.access,
                self.protection,
            ) {
                unwind_staged(&staged);
                return Err((error, self.into_abort()));
            }
        }

        Ok(SegmentedImported {
            protection: self.protection,
            staged: staged
                .into_iter()
                .map(|(index, offset, _, handle)| (index, offset, handle))
                .collect(),
        })
    }
}

impl SegmentedUnmapPlan {
    /// Executes per-segment `cuMemUnmap` operations completely outside any [`SegmentedMapping`]
    /// mutex, releasing `driver_gate` after each segment.
    pub fn execute(self) -> SegmentedUnmapOutcome {
        if self.indices.is_empty() {
            return SegmentedUnmapOutcome {
                indices: self.indices,
                unmapped_indices: Vec::new(),
                unmap_result: Ok(()),
            };
        }
        let context = match PrimaryContext::retain(self.device) {
            Ok(context) => context,
            Err(error) => {
                return SegmentedUnmapOutcome {
                    indices: self.indices,
                    unmapped_indices: Vec::new(),
                    unmap_result: Err(error),
                };
            }
        };
        let _guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                return SegmentedUnmapOutcome {
                    indices: self.indices,
                    unmapped_indices: Vec::new(),
                    unmap_result: Err(error),
                };
            }
        };
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => {
                return SegmentedUnmapOutcome {
                    indices: self.indices,
                    unmapped_indices: Vec::new(),
                    unmap_result: Err(error),
                };
            }
        };

        let mut spans = self.spans;
        spans.retain(|&(_, bytes, _)| bytes > 0);
        spans.sort_unstable_by_key(|&(addr, _, _)| addr);
        let mut unmap_result = Ok(());
        let mut unmapped_indices: Vec<usize> = Vec::with_capacity(self.indices.len());
        for (address, bytes, tag) in spans {
            let unmapped = {
                let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
                // SAFETY: `[address, address + bytes)` is one mapped segment owned by this mapping.
                driver.check(unsafe { driver.mem_unmap(address, bytes) }, "cuMemUnmap")
            };
            if unmapped.is_ok() {
                unmapped_indices.push(tag);
            }
            unmap_result = unmap_result.and(unmapped);
        }
        SegmentedUnmapOutcome {
            indices: self.indices,
            unmapped_indices,
            unmap_result,
        }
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

/// Unmaps each non-empty `(addr, bytes, index)` span in ascending address order under its own
/// `driver_gate::enter_driver_op("cuMemUnmap")` guard, stopping on the first error while returning
/// every already-unmapped segment index so callers can detach and release them cleanly.
fn unmap_spans_until_err(
    mut spans: Vec<(u64, usize, usize)>,
    mut unmap: impl FnMut(u64, usize) -> Result<()>,
) -> (Vec<usize>, Option<Error>) {
    spans.retain(|&(_, bytes, _)| bytes > 0);
    spans.sort_unstable_by_key(|&(addr, _, _)| addr);
    let mut unmapped = Vec::with_capacity(spans.len());
    for (addr, bytes, index) in spans {
        let res = {
            let _op = crate::driver_gate::enter_driver_op("cuMemUnmap");
            unmap(addr, bytes)
        };
        match res {
            Ok(()) => unmapped.push(index),
            Err(error) => return (unmapped, Some(error)),
        }
    }
    (unmapped, None)
}

/// Applies `protection` to each non-empty segment in `mapped_segs` individually without coalescing
/// across segments. On failure at segment `k`, reverts segments `0..k` individually to their
/// original protections and reports any segment indices whose rollback also failed.
fn apply_segment_protections_with(
    base_addr: u64,
    mapped_segs: &[(usize, usize, usize, Protection)],
    protection: Protection,
    mut grant: impl FnMut(u64, usize, Protection) -> Result<()>,
) -> (Result<()>, Vec<usize>) {
    let mut stuck_changed = Vec::new();
    for (applied_count, &(offset, bytes, _, _)) in mapped_segs.iter().enumerate() {
        if bytes == 0 {
            continue;
        }
        if let Err(error) = grant(base_addr + offset as u64, bytes, protection) {
            for &(seg_off, seg_bytes, idx, old_prot) in &mapped_segs[..applied_count] {
                if seg_bytes == 0 {
                    continue;
                }
                if grant(base_addr + seg_off as u64, seg_bytes, old_prot).is_err() {
                    stuck_changed.push(idx);
                }
            }
            return (Err(error), stuck_changed);
        }
    }
    (Ok(()), stuck_changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protect_applies_per_segment_without_coalescing_and_rolls_back_individually() {
        let segs = vec![
            (0x0000, 0x1000, 0, Protection::ReadWrite),
            (0x1000, 0x1000, 1, Protection::ReadWrite),
            (0x2000, 0x1000, 2, Protection::ReadWrite),
            (0x3000, 0x1000, 3, Protection::ReadWrite),
        ];

        // 1. Happy path: 4 contiguous segments produce 4 distinct single-segment grants.
        let mut calls = Vec::new();
        let (res, stuck) =
            apply_segment_protections_with(0x10_0000, &segs, Protection::ReadOnly, |a, b, p| {
                let _op = crate::driver_gate::enter_driver_op("cuMemSetAccess");
                calls.push((a, b, p));
                Ok(())
            });
        assert!(res.is_ok());
        assert!(stuck.is_empty());
        assert_eq!(
            calls,
            vec![
                (0x10_0000, 0x1000, Protection::ReadOnly),
                (0x10_1000, 0x1000, Protection::ReadOnly),
                (0x10_2000, 0x1000, Protection::ReadOnly),
                (0x10_3000, 0x1000, Protection::ReadOnly),
            ]
        );

        // 2. Partial failure at segment 2 reverts segments 0 and 1 individually and tracks any
        //    segment whose rollback also failed.
        let mut rollback_calls = Vec::new();
        let (res, stuck) =
            apply_segment_protections_with(0x10_0000, &segs, Protection::ReadOnly, |a, b, p| {
                rollback_calls.push((a, b, p));
                if a == 0x10_2000 && p == Protection::ReadOnly {
                    return Err(Error::invalid("injected grant failure"));
                }
                if a == 0x10_1000 && p == Protection::ReadWrite {
                    return Err(Error::invalid("injected rollback failure"));
                }
                Ok(())
            });
        assert!(res.is_err());
        assert_eq!(stuck, vec![1]);
        assert_eq!(
            rollback_calls,
            vec![
                (0x10_0000, 0x1000, Protection::ReadOnly),
                (0x10_1000, 0x1000, Protection::ReadOnly),
                (0x10_2000, 0x1000, Protection::ReadOnly),
                (0x10_0000, 0x1000, Protection::ReadWrite),
                (0x10_1000, 0x1000, Protection::ReadWrite),
            ]
        );
    }

    #[test]
    fn remap_unmap_tracks_completed_prefix_on_partial_failure() {
        let spans = vec![
            (0x3000, 0x1000, 2),
            (0x1000, 0x1000, 0),
            (0x4000, 0x1000, 3),
            (0x2000, 0x1000, 1),
        ];
        let mut seen = Vec::new();
        let (unmapped, err) = unmap_spans_until_err(spans, |addr, bytes| {
            seen.push((addr, bytes));
            if addr == 0x3000 {
                Err(Error::invalid("injected remap unmap failure"))
            } else {
                Ok(())
            }
        });
        assert!(err.is_some());
        assert_eq!(
            seen,
            vec![(0x1000, 0x1000), (0x2000, 0x1000), (0x3000, 0x1000)]
        );
        assert_eq!(
            unmapped,
            vec![0, 1],
            "segments unmapped before failure must be returned for handle detach/release"
        );
    }
}

//! A pool of device storage at stable addresses: a reserved virtual address
//! range whose physical storage is mapped as it is used, and which can be
//! released and mapped back at the same addresses.
//!
//! A CUDA graph holds the addresses of the storage its nodes read and write,
//! so the storage behind a graph must stay at its addresses for the graph's
//! life. A [`VirtualPool`] gives out chunks of one reservation, each its own
//! physical allocation mapped at an address that never changes. Freed
//! chunks stay mapped and are given out again by the same pool, so the
//! physical storage returns to the driver only when the pool is dropped.
//!
//! Every device that can access the pool's device's storage may read and
//! write the chunks: a module placed on another device (a generation tower)
//! copies its inputs from tensors a capture allocated in the pool.
//!
//! [`VirtualPool::suspend`] copies every chunk's contents to page-locked
//! host storage and releases the physical storage while keeping the
//! reservation; [`VirtualPool::restore`] maps new physical storage at the
//! same addresses and copies the contents back. Nothing may read or write
//! the pool between the two.
//!
//! A pool made for an [`crate::Allocator`] belongs to one of the allocator's
//! pools and reserves every new mapping against the device's budget before the
//! storage is created ([`crate::Budget`]). The blocks it maps are
//! [`crate::allocator::Block`]s, which the allocator's buffers export as POSIX
//! descriptors.

use std::fmt;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::vmm::{HandleType, OwnedAllocationHandle, Protection, ShareableHandle};
use crate::driver::{in_context, reserve_addresses};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, PinnedBuffer, PrimaryContext, Result, Stream, reclaim};

pub(super) const POOLS: usize = 3;

/// The three uses device storage is separated into, each with its own
/// reserved range (design 4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PoolKind {
    /// Activations a captured graph reads and writes. Their addresses must
    /// stay fixed for the graph's life, and the generations of one stream's
    /// graphs share the same range because the stream runs them in order.
    Graph,
    /// An operator's workspace, valid for one launch.
    Scratch,
    /// Storage that lives as long as the epoch: KV planes, latents, products
    /// and request slots, named and retained by the Storage Server's rules.
    Resident,
}

impl PoolKind {
    /// Every pool kind, each at its [`Self::index`].
    pub const ALL: [Self; POOLS] = [Self::Graph, Self::Scratch, Self::Resident];

    /// The kind's place in [`Self::ALL`], by which a table of one entry per pool is indexed.
    pub const fn index(self) -> usize {
        match self {
            Self::Graph => 0,
            Self::Scratch => 1,
            Self::Resident => 2,
        }
    }

    /// The kind's name, as a usage report and an error name the pool.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Graph => "graph",
            Self::Scratch => "scratch",
            Self::Resident => "resident",
        }
    }
}

impl fmt::Display for PoolKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A device's budget, reserved as the Storage Server's quota reserves it: `bytes`
/// is the new cumulative total for `(device, pool)`, not a delta, so a
/// reservation either fits and is recorded or is refused and changes nothing.
///
/// The worker implements this over the storage client's reservation request;
/// `platform` never talks to the Storage Server itself.
pub trait Budget: Send + Sync {
    /// Reserves `bytes` as the total of `pool` on `device`, failing with no room.
    ///
    /// One call carries one pool's total, never the total over the device: the
    /// allocator reserves each of its pools separately, so a budget that enforces
    /// a device-wide or deployment-wide limit adds the kinds up itself. A
    /// refused reservation must leave the allocator nothing to undo — the reservation
    /// comes before the storage is created, and a refusal maps nothing.
    ///
    /// One budget instance serves one allocator. A device that holds several
    /// allocators of the same pool — a rank's graph pools are several — cannot
    /// hand them all the same instance and record `bytes` as that pool's
    /// total: the second allocator's call would replace the first's total and
    /// the quota would count less than the device holds. Give each allocator
    /// an adapter that keeps that allocator's last total and passes the
    /// difference on, so the quota behind all of them sums them.
    fn reserve(&self, device: DeviceId, pool: PoolKind, bytes: u64) -> Result<()>;
}

/// The physical storage behind a [`Buffer`]: the driver's allocation handle,
/// how it is shared, and the context that owns it.
///
/// A block outlives the buffers that describe it inside its pool, which keeps
/// it mapped and gives it out again after it is freed.
pub(crate) struct Block {
    /// The driver's handle of the storage mapped here, or 0 while the pool has
    /// released it (a suspended pool). A buffer held across a suspension and a
    /// restore keeps this block, so the handle is the block's own state rather
    /// than a value copied when the buffer was given out: exporting a buffer
    /// after a restore exports the storage the restore created, and exporting
    /// one while suspended is refused instead of naming a released handle.
    handle: AtomicU64,
    bytes: usize,
    handle_type: HandleType,
    context: PrimaryContext,
}

impl Block {
    pub(crate) fn new(
        raw: u64,
        bytes: usize,
        handle_type: HandleType,
        context: PrimaryContext,
    ) -> Self {
        Self {
            handle: AtomicU64::new(raw),
            bytes,
            handle_type,
            context,
        }
    }

    /// The handle of the storage mapped here now; 0 while the pool released it.
    pub(crate) fn raw(&self) -> u64 {
        self.handle.load(Ordering::Acquire)
    }

    /// Whether the pool maps this block's storage now.
    pub(crate) fn is_mapped(&self) -> bool {
        self.raw() != 0
    }

    /// Records the physical storage handle mapped at this block's address after a restore.
    ///
    /// # Errors
    ///
    /// Fails when `raw` is zero or when the block already holds a mapped handle.
    pub(crate) fn remap(&self, raw: u64) -> Result<()> {
        if raw == 0 {
            return Err(Error::invalid("a remapped block handle must be non-zero"));
        }
        self.handle
            .compare_exchange(0, raw, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| Error::invalid("cannot remap a block that is already mapped"))
    }

    /// The pool released the block's storage; its address and contents stay
    /// with the pool until the restore.
    pub(crate) fn unmap(&self) {
        self.handle.store(0, Ordering::Release);
    }

    /// The storage this block maps, rounded up to the allocation granularity.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Exports one reference to the block as a POSIX file descriptor, which a
    /// Unix socket passes to the Storage Server or to another process.
    pub(crate) fn export(&self) -> Result<OwnedFd> {
        if !self.is_mapped() {
            return Err(Error::invalid(format!(
                "the block of {} has no storage to export while its pool is suspended",
                self.context.device()
            )));
        }
        match ShareableHandle::export(self.raw(), self.handle_type)? {
            ShareableHandle::Descriptor(descriptor) => Ok(descriptor),
            ShareableHandle::Fabric(_) => Err(Error::invalid(format!(
                "{}'s allocator maps POSIX descriptor handles, not fabric handles",
                self.context.device()
            ))),
        }
    }
}

/// One chunk of the pool: `bytes` at `offset` of the reservation.
struct Chunk {
    offset: u64,
    bytes: usize,
    /// The physical allocation mapped there; `None` while suspended.
    block: Option<Arc<Block>>,
    /// The chunk's contents while suspended.
    saved: Option<PinnedBuffer>,
    /// What the chunk's device and peers may do with it now. A block is given
    /// out read-write; a holder may park it read-only with
    /// [`VirtualPool::protect`], and the pool puts it back before handing it to
    /// the next holder.
    protection: Protection,
    free: bool,
}

/// The pool's kind and the budget every new mapping is reserved against before
/// its storage is created.
struct Quota {
    kind: PoolKind,
    budget: Arc<dyn Budget>,
}

/// Device storage at stable addresses; see the module documentation.
pub struct VirtualPool {
    context: PrimaryContext,
    device: DeviceId,
    /// The ordinals granted access to the chunks: the device's, then each
    /// peer's the pool was reserved for.
    access: Vec<i32>,
    address: u64,
    reserved: usize,
    granularity: usize,
    /// The shareable handle type of every chunk ([`crate::HandleType::probe`]):
    /// NCCL registers a captured collective's buffers with its peers by
    /// exporting them, a fabric handle to a peer on another host.
    handle_type: HandleType,
    /// The bytes of the reservation given out so far.
    used: usize,
    chunks: Vec<Chunk>,
    suspended: bool,
    /// Set for an allocator's pools, whose mappings are reserved.
    quota: Option<Quota>,
}

impl VirtualPool {
    /// Reserves `bytes` of virtual addresses on `device`, rounded up to the
    /// allocation granularity, whose chunks every visible device that can
    /// access `device`'s storage addresses; no physical storage is mapped yet.
    ///
    /// # Errors
    ///
    /// Fails when the driver cannot reserve the range.
    pub fn reserve(device: DeviceId, bytes: usize) -> Result<Self> {
        let handle_type = HandleType::probe(device)?;
        let mut peers = Vec::new();
        for peer in (0..DeviceId::count()?).map(DeviceId) {
            if peer != device && peer.can_access_peer(device)? {
                peers.push(peer);
            }
        }
        Self::with_handle_type(device, bytes, handle_type, &peers, None)
    }

    /// Reserves `bytes` of virtual addresses on `device` for one of an
    /// allocator's pools: every block it maps uses `handle_type` handles, is
    /// reserved against `budget` as `kind` before its storage is created, and is
    /// addressed by `device` and each of `peers`.
    pub(crate) fn with_budget(
        device: DeviceId,
        bytes: usize,
        handle_type: HandleType,
        peers: &[DeviceId],
        kind: PoolKind,
        budget: Arc<dyn Budget>,
    ) -> Result<Self> {
        let quota = Some(Quota { kind, budget });
        Self::with_handle_type(device, bytes, handle_type, peers, quota)
    }

    /// The extent in which a pool of `handle_type` blocks on `device` maps each block: the
    /// driver's recommended allocation granularity for those handles.
    pub(crate) fn granularity(device: DeviceId, handle_type: HandleType) -> Result<usize> {
        let context = PrimaryContext::retain(device)?;
        let ordinal = device.handle()?;
        in_context(context.raw(), |driver| {
            let properties = sys::CUmemAllocationProp::device(ordinal, handle_type.raw());
            let mut granularity = 0;
            driver.check(
                // SAFETY: the driver reads the local properties and writes one
                // size_t to the local `granularity`.
                unsafe {
                    (driver.mem_get_allocation_granularity)(
                        &mut granularity,
                        &properties,
                        sys::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                    )
                },
                "cuMemGetAllocationGranularity",
            )?;
            Ok(granularity.max(1))
        })
    }

    /// Reserves the range of a pool whose blocks `device` and each of `peers`
    /// address.
    fn with_handle_type(
        device: DeviceId,
        bytes: usize,
        handle_type: HandleType,
        peers: &[DeviceId],
        quota: Option<Quota>,
    ) -> Result<Self> {
        let context = PrimaryContext::retain(device)?;
        let ordinal = device.handle()?;
        let mut access = vec![ordinal];
        for peer in peers.iter().filter(|&&peer| peer != device) {
            access.push(peer.handle()?);
        }
        let granularity = Self::granularity(device, handle_type)?;
        let (address, reserved) = in_context(context.raw(), |driver| {
            let reserved = bytes.max(1).next_multiple_of(granularity);
            let address = reserve_addresses(driver, reserved, granularity)?;
            Ok((address, reserved))
        })?;
        Ok(Self {
            context,
            device,
            access,
            address,
            reserved,
            granularity,
            handle_type,
            used: 0,
            chunks: Vec::new(),
            suspended: false,
            quota,
        })
    }

    /// Whether the pool is parked: its blocks reserve addresses but none is
    /// mapped, and every one holds a saved host copy of its contents.
    ///
    /// An allocator's rollback uses this to park only the pools its own restore
    /// brought back, never one that was live all along.
    pub fn is_suspended(&self) -> bool {
        self.suspended
    }

    /// The bytes of physical storage the pool maps now: every block whose
    /// storage is mapped, and so exactly what its budget has reserved for it.
    pub fn mapped_bytes(&self) -> usize {
        self.chunks
            .iter()
            .filter(|chunk| chunk.block.as_ref().is_some_and(|block| block.is_mapped()))
            .map(|chunk| chunk.bytes)
            .sum()
    }

    /// Reserves the pool's current total, after its storage changed. The storage
    /// exists or is gone already, so a refusal cannot undo the change; the
    /// caller reports the failure of the operation that made it.
    fn reserve_total(&self) {
        if let Some(quota) = &self.quota {
            let _ = quota
                .budget
                .reserve(self.device, quota.kind, self.mapped_bytes() as u64);
        }
    }

    /// [`Self::allocate`], also returning the block it gave out, so that a
    /// buffer can export it.
    pub(crate) fn allocate_block(&mut self, bytes: usize) -> Result<(u64, Arc<Block>)> {
        if self.suspended {
            return Err(Error::invalid("a suspended pool gives out no storage"));
        }
        let bytes = bytes.max(1).next_multiple_of(self.granularity);
        if let Some(index) = self
            .chunks
            .iter()
            .position(|chunk| chunk.free && chunk.bytes == bytes)
        {
            // A block is a block from the pool's point of view: the next holder
            // gets it read-write whatever the last one asked the device for.
            // A read-only block passed on would fault the new holder's first
            // write, and a device fault is a sticky error that kills the
            // process rather than failing the call.
            if self.chunks[index].protection != Protection::ReadWrite {
                let offset = self.chunks[index].offset;
                self.set_access(offset, bytes, Protection::ReadWrite)?;
                self.chunks[index].protection = Protection::ReadWrite;
            }
            self.chunks[index].free = false;
            let chunk = &self.chunks[index];
            let block = chunk
                .block
                .clone()
                .ok_or_else(|| Error::invalid("a suspended chunk cannot be given out"))?;
            return Ok((self.address + chunk.offset, block));
        }
        if self.reserved - self.used < bytes {
            return Err(Error::invalid(format!(
                "the pool's reservation of {} bytes on {} cannot give out {bytes} more",
                self.reserved, self.device
            )));
        }
        let offset = self.used as u64;
        let handle = self.map_chunk(offset, bytes)?.commit();
        self.used += bytes;
        let block = Arc::new(Block::new(
            handle,
            bytes,
            self.handle_type,
            self.context.clone(),
        ));
        self.chunks.push(Chunk {
            offset,
            bytes,
            block: Some(Arc::clone(&block)),
            saved: None,
            protection: Protection::ReadWrite,
            free: false,
        });
        Ok((self.address + offset, block))
    }

    /// Returns the chunk at `address` to the pool, which keeps it mapped
    /// and gives it out again. An address the pool did not give out is
    /// ignored.
    ///
    /// A freed chunk's storage stays mapped on purpose: a block's physical
    /// memory goes back to the driver only when the pool is suspended
    /// ([`Self::suspend`], which keeps every address and every byte's contents
    /// for [`Self::restore`]) or dropped. There is no partial shrink — a caller
    /// that must give back part of a range while keeping its addresses needs a
    /// new operation, with its own rules and its own test, not this one
    /// quietly unmapping a tail.
    pub fn free(&mut self, address: u64) {
        if let Some(chunk) = self
            .chunks
            .iter_mut()
            .find(|chunk| self.address + chunk.offset == address)
        {
            chunk.free = true;
        }
    }

    /// `parts` blocks of at least `bytes` each, mapped back to back from the end of what the
    /// pool gave out: part `i + 1` starts where part `i` ends, so the parts are one range a
    /// caller addresses as a whole, whose tail it can give back part by part
    /// ([`Self::release`]). Every part is new storage, never a freed chunk, and is reserved before
    /// it is created.
    ///
    /// # Errors
    ///
    /// Fails when the pool is suspended, when the reservation cannot hold the range, when the
    /// driver cannot create or map a part, and when a reservation refuses; the parts this call
    /// mapped before the failure are released again, so nothing of the range stays.
    pub(crate) fn allocate_parts(
        &mut self,
        bytes: usize,
        parts: usize,
    ) -> Result<Vec<(u64, Arc<Block>)>> {
        if self.suspended {
            return Err(Error::invalid("a suspended pool gives out no storage"));
        }
        let bytes = bytes.max(1).next_multiple_of(self.granularity);
        let range = bytes.checked_mul(parts).ok_or_else(|| {
            Error::invalid(format!("{parts} parts of {bytes} bytes overflow a range"))
        })?;
        if self.reserved - self.used < range {
            return Err(Error::invalid(format!(
                "the pool's reservation of {} bytes on {} cannot give out {range} more",
                self.reserved, self.device
            )));
        }

        let mut given = Vec::with_capacity(parts);
        for _ in 0..parts {
            let offset = self.used as u64;
            let mapped = self.map_chunk(offset, bytes).map(MappedChunk::commit);
            let handle = match mapped {
                Ok(handle) => handle,
                Err(error) => {
                    for (address, _) in given {
                        let _ = self.release(address);
                    }
                    return Err(error);
                }
            };
            self.used += bytes;
            let block = Arc::new(Block::new(
                handle,
                bytes,
                self.handle_type,
                self.context.clone(),
            ));
            self.chunks.push(Chunk {
                offset,
                bytes,
                block: Some(Arc::clone(&block)),
                saved: None,
                protection: Protection::ReadWrite,
                free: false,
            });
            given.push((self.address + offset, block));
        }
        Ok(given)
    }

    /// Gives the storage of the block at `address` back to the driver for good: it is unmapped
    /// and released, the pool's reserved total drops by it, and the pool never gives its
    /// addresses out again, unless they end what it gave out. A block given out before is no
    /// storage afterwards, so its holder makes no use of it. An address the pool did not give
    /// out is ignored.
    ///
    /// # Errors
    ///
    /// Fails when the pool is suspended, and when the driver refuses the unmap or the release;
    /// the block is then as it was.
    pub(crate) fn release(&mut self, address: u64) -> Result<()> {
        if self.suspended {
            return Err(Error::invalid(
                "a suspended pool's blocks are released with the pool",
            ));
        }
        let Some(index) = self
            .chunks
            .iter()
            .position(|chunk| self.address + chunk.offset == address)
        else {
            return Ok(());
        };

        self.release_chunk(index)?;
        let chunk = self.chunks.remove(index);
        // The addresses of a block at the end of what the pool gave out are given out again.
        if chunk.offset + chunk.bytes as u64 == self.used as u64 {
            self.used = self
                .chunks
                .iter()
                .map(|chunk| chunk.offset as usize + chunk.bytes)
                .max()
                .unwrap_or(0);
        }
        Ok(())
    }

    /// Changes what the pool's device and its peers may do with the block at
    /// `address`, at its unchanged address (`cuMemSetAccess`): a parked
    /// standby's blocks become read-only and become read-write again when it
    /// is promoted, and a captured graph that addresses them stays valid.
    pub(crate) fn protect(&mut self, address: u64, protection: Protection) -> Result<()> {
        let Some(chunk) = self
            .chunks
            .iter()
            .find(|chunk| self.address + chunk.offset == address)
        else {
            return Err(Error::invalid(format!(
                "the pool on {} gave out no block at {address:#x}",
                self.device
            )));
        };
        if !chunk.block.as_ref().is_some_and(|block| block.is_mapped()) {
            return Err(Error::invalid(
                "a suspended pool's block has no storage to change the access of",
            ));
        }
        let (offset, bytes) = (chunk.offset, chunk.bytes);
        self.set_access(offset, bytes, protection)?;
        if let Some(chunk) = self
            .chunks
            .iter_mut()
            .find(|chunk| self.address + chunk.offset == address)
        {
            chunk.protection = protection;
        }
        Ok(())
    }

    /// What the pool's device and its peers may do with the chunk at `offset`
    /// (`cuMemSetAccess`), at its unchanged address.
    fn set_access(&self, offset: u64, bytes: usize, protection: Protection) -> Result<()> {
        let address = self.address + offset;
        let access: Vec<sys::CUmemAccessDesc> = self
            .access
            .iter()
            .map(|&id| sys::CUmemAccessDesc::device(id, protection.flags()))
            .collect();
        in_context(self.context.raw(), |driver| {
            // SAFETY: the range is mapped by this pool; the descriptors are live
            // for the call.
            driver.check(
                unsafe { (driver.mem_set_access)(address, bytes, access.as_ptr(), access.len()) },
                "cuMemSetAccess",
            )
        })
    }

    /// Creates `bytes` of physical storage and maps it at `offset`, readable
    /// and writable by the pool's device and its peers, reserving it against the
    /// pool's budget first when the pool has one.
    ///
    /// Returns a [`MappedChunk`] guard that automatically unmaps the virtual range,
    /// releases the physical handle, and restores the quota reservation if dropped
    /// before [`MappedChunk::commit`].
    fn map_chunk(&self, offset: u64, bytes: usize) -> Result<MappedChunk<'_>> {
        if let Some(quota) = &self.quota {
            let total = self.mapped_bytes() as u64 + bytes as u64;
            // The reservation comes first: a refusal must leave nothing mapped.
            quota.budget.reserve(self.device, quota.kind, total)?;
        }
        let mut chunk = MappedChunk {
            pool: self,
            offset,
            bytes,
            handle: None,
            mapped: false,
            quota_reserved: self.quota.is_some(),
        };
        let ordinal = self.device.handle()?;
        let address = self.address + offset;
        in_context(self.context.raw(), |driver| {
            let properties = sys::CUmemAllocationProp::device(ordinal, self.handle_type.raw());
            let mut raw = 0;
            driver.check(
                // SAFETY: the driver reads the local properties and writes one handle.
                unsafe { (driver.mem_create)(&mut raw, bytes, &properties, 0) },
                "cuMemCreate",
            )?;
            // SAFETY: `cuMemCreate` returned a fresh handle owned exclusively by `chunk`.
            chunk.handle = Some(unsafe { OwnedAllocationHandle::from_raw(raw) });

            driver.check(
                // SAFETY: the target lies inside the reservation and is unmapped.
                unsafe { (driver.mem_map)(address, bytes, 0, raw, 0) },
                "cuMemMap",
            )?;
            chunk.mapped = true;

            let access: Vec<sys::CUmemAccessDesc> = self
                .access
                .iter()
                .map(|&id| {
                    sys::CUmemAccessDesc::device(id, sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
                })
                .collect();
            // SAFETY: the range was mapped above; the descriptors are live.
            driver.check(
                unsafe { (driver.mem_set_access)(address, bytes, access.as_ptr(), access.len()) },
                "cuMemSetAccess",
            )
        })?;
        Ok(chunk)
    }

    /// Copies every chunk's contents to page-locked host storage and releases
    /// its physical storage, keeping the reservation and every address. The
    /// caller has drained all work that reads or writes the pool and starts
    /// none until [`Self::restore`]. Suspending a suspended pool does
    /// nothing.
    ///
    /// A caller that exported a chunk with `Buffer::export` drains whoever
    /// imported it first: the importer holds its own reference to the storage
    /// this call releases, so its mapping outlives the suspension and keeps the
    /// contents the copy took — while [`Self::restore`] maps new storage at the
    /// same address, which the importer's mapping is not.
    ///
    /// # Errors
    ///
    /// Fails when a copy or an unmap fails; the chunks suspended before the
    /// failure stay suspended and are restored by [`Self::restore`].
    pub fn suspend(&mut self) -> Result<()> {
        if self.suspended {
            return Ok(());
        }
        let stream = Stream::new(self.device)?;
        for index in 0..self.chunks.len() {
            let Some(block) = self.chunks[index].block.clone() else {
                continue;
            };
            if !block.is_mapped() {
                continue;
            }
            let bytes = self.chunks[index].bytes;
            let address = self.address + self.chunks[index].offset;
            let saved = PinnedBuffer::new(self.device, bytes)?;
            in_context(self.context.raw(), |driver| {
                // SAFETY: the chunk is mapped and idle; the host buffer is
                // live and as long as the chunk.
                driver.check(
                    unsafe {
                        (driver.memcpy_async)(saved.address(), address, bytes, stream.handle())
                    },
                    "cuMemcpyAsync",
                )
            })?;
            stream.synchronize()?;
            // The block stays with the chunk: a buffer given out before the suspension still
            // holds it, and its address and contents are what the restore brings back. Only its
            // handle goes. Retain `saved` whenever unmapping succeeded so a subsequent restore
            // can still recover the contents even if `cuMemRelease` reported an error.
            let released = self.release_chunk(index);
            if !block.is_mapped() {
                self.chunks[index].saved = Some(saved);
            }
            released?;
        }
        self.suspended = true;
        Ok(())
    }

    /// Maps new physical storage at every chunk's address and copies its saved
    /// contents back. Restoring a pool that is not suspended does nothing.
    ///
    /// # Errors
    ///
    /// Fails when the driver cannot create or map a chunk, when a reservation
    /// refuses the chunk's new total, or when a copy fails — and then maps
    /// nothing: the chunks this call had already mapped are released again
    /// before the error is returned, so the pool ends exactly as suspended as
    /// it began and every chunk keeps its saved contents.
    pub fn restore(&mut self) -> Result<()> {
        if !self.suspended {
            return Ok(());
        }
        let stream = Stream::new(self.device)?;
        let mut mapped: Vec<usize> = Vec::new();
        let mut failure: Option<Error> = None;
        for index in 0..self.chunks.len() {
            if self.chunks[index]
                .block
                .as_ref()
                .is_some_and(|block| block.is_mapped())
            {
                continue;
            }
            let (offset, bytes) = (self.chunks[index].offset, self.chunks[index].bytes);
            let existing = self.chunks[index].block.clone();
            let mapped_chunk = match self.map_chunk(offset, bytes) {
                Ok(chunk) => chunk,
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            };
            // The chunk keeps the block it had, so every buffer given out before the suspension
            // names the storage this restore created. If `block.remap` fails, `mapped_chunk`
            // drops immediately and unmaps/releases the storage and restores quota automatically.
            match existing {
                Some(block) => {
                    if let Err(error) = block.remap(mapped_chunk.raw()) {
                        failure = Some(error);
                        break;
                    }
                    let _ = mapped_chunk.commit();
                    self.chunks[index].protection = Protection::ReadWrite;
                }
                None => {
                    let handle = mapped_chunk.commit();
                    self.chunks[index].block = Some(Arc::new(Block::new(
                        handle,
                        bytes,
                        self.handle_type,
                        self.context.clone(),
                    )));
                    self.chunks[index].protection = Protection::ReadWrite;
                }
            }
            mapped.push(index);
            let Some(saved) = self.chunks[index].saved.as_ref() else {
                continue;
            };
            let address = self.address + offset;
            let copied = in_context(self.context.raw(), |driver| {
                // SAFETY: the chunk was mapped above; the host buffer holds its
                // saved contents and is as long as the chunk.
                driver.check(
                    unsafe {
                        (driver.memcpy_async)(address, saved.address(), bytes, stream.handle())
                    },
                    "cuMemcpyAsync",
                )
            })
            .and_then(|()| stream.synchronize());
            if let Err(error) = copied {
                failure = Some(error);
                break;
            }
        }
        match failure {
            None => {
                self.suspended = false;
                // The contents are back on the device; the host copies are no
                // longer needed.
                for chunk in &mut self.chunks {
                    chunk.saved = None;
                }
                Ok(())
            }
            Some(error) => {
                // A half-restored pool would reserve part of its storage, which a
                // standby's accounting must not have to reason about.
                for index in mapped {
                    let _ = self.release_chunk(index);
                }
                Err(error)
            }
        }
    }

    /// Releases the storage of the chunk at `index` and keeps the block: a
    /// buffer given out before may still hold it, and a pool that was rolled
    /// back out of a restore may be restored again into the same block.
    fn release_chunk(&mut self, index: usize) -> Result<()> {
        let Some(block) = self.chunks[index].block.clone() else {
            return Ok(());
        };
        if !block.is_mapped() {
            return Ok(());
        }
        let address = self.address + self.chunks[index].offset;
        let bytes = self.chunks[index].bytes;
        let raw = block.raw();
        let (unmapped, released) = in_context(self.context.raw(), |driver| {
            let unmapped = driver.check(
                // SAFETY: the chunk was mapped by this pool and nothing
                // addresses it while the pool is suspended.
                unsafe { (driver.mem_unmap)(address, bytes) },
                "cuMemUnmap",
            );
            if unmapped.is_err() {
                return Ok((unmapped, Ok(())));
            }
            let released = driver.check(
                // SAFETY: the handle is this pool's reference.
                unsafe { (driver.mem_release)(raw) },
                "cuMemRelease",
            );
            Ok((Ok(()), released))
        })?;
        unmapped?;
        // Always clear the block's mapped state and update the budget once `cuMemUnmap`
        // succeeded, even if `cuMemRelease` failed, so `Drop` never double-unmaps it.
        block.unmap();
        self.reserve_total();
        released
    }
}

/// Uncommitted mapped chunk of a [`VirtualPool`].
///
/// Dropping it before [`Self::commit`] unmaps the virtual range (if mapped), releases its
/// [`OwnedAllocationHandle`], and restores the pool's budget reservation so partial failures
/// leak neither physical storage nor quota.
struct MappedChunk<'a> {
    pool: &'a VirtualPool,
    offset: u64,
    bytes: usize,
    handle: Option<OwnedAllocationHandle>,
    mapped: bool,
    quota_reserved: bool,
}

impl MappedChunk<'_> {
    fn raw(&self) -> u64 {
        self.handle.as_ref().map_or(0, OwnedAllocationHandle::raw)
    }

    fn commit(mut self) -> u64 {
        self.mapped = false;
        self.quota_reserved = false;
        self.handle
            .take()
            .map_or(0, OwnedAllocationHandle::into_raw)
    }
}

impl Drop for MappedChunk<'_> {
    fn drop(&mut self) {
        if self.mapped {
            let address = self.pool.address + self.offset;
            let bytes = self.bytes;
            let _ = in_context(self.pool.context.raw(), |driver| {
                // SAFETY: `address` was mapped by this guard for `bytes` and never exposed.
                let _ = unsafe { (driver.mem_unmap)(address, bytes) };
                Ok(())
            });
        }
        drop(self.handle.take());
        if self.quota_reserved {
            self.pool.reserve_total();
        }
    }
}

impl Drop for VirtualPool {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let context = self.context.clone();
        let device = self.device;
        let release = self
            .quota
            .as_ref()
            .map(|quota| (quota.kind, Arc::clone(&quota.budget)));
        let (address, reserved) = (self.address, self.reserved);
        // The memory trace states every block the pool gave out unmapped when the pool drops.
        for chunk in &self.chunks {
            let block = crate::trace::Range::Address(address + chunk.offset);
            crate::trace::release(block);
            crate::trace::unmap_dropped(block);
        }
        let mapped: Vec<(u64, usize, u64)> = self
            .chunks
            .iter()
            .filter_map(|chunk| {
                chunk.block.as_ref().and_then(|block| {
                    block
                        .is_mapped()
                        .then(|| (address + chunk.offset, chunk.bytes, block.raw()))
                })
            })
            .collect();
        // The owner destroyed every graph that addresses the pool and
        // drained the streams they ran on.
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let result = in_context(context.raw(), |driver| {
                let mut result = Ok(());
                for (chunk, bytes, handle) in mapped {
                    // SAFETY: each chunk was mapped by this pool.
                    let status = unsafe { (driver.mem_unmap)(chunk, bytes) };
                    result = result.and(driver.check(status, "cuMemUnmap"));
                    // SAFETY: each handle is this pool's reference.
                    let status = unsafe { (driver.mem_release)(handle) };
                    result = result.and(driver.check(status, "cuMemRelease"));
                }
                // SAFETY: the range was reserved by this pool.
                let status = unsafe { (driver.mem_address_free)(address, reserved) };
                result.and(driver.check(status, "cuMemAddressFree"))
            });
            // The pool's storage is gone, so the device's budget stops counting
            // it. Releasing the last of a deployment's pools may outlive its
            // quota client, hence best effort.
            if let Some((kind, budget)) = release {
                let _ = budget.reserve(device, kind, 0);
            }
            result
        });
    }
}

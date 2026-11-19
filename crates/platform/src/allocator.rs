//! A device's allocator: one reserved virtual address range per pool, device
//! storage created and mapped on demand, freed blocks kept and given out
//! again, and every mapping reserved against the device's budget before it is
//! made (design 4.1).
//!
//! There is no framework cache allocator behind this crate, so every byte of
//! device storage that is not a weight held by the Storage Server goes through
//! an [`Allocator`]: a captured graph's activations (the graph pool), an
//! operator's workspace (the scratch pool), and the storage that lives for an
//! epoch (the resident pool: KV planes, latents, products, request slots).
//!
//! A pool reserves virtual addresses once ([`Allocator::reserve`]). Physical
//! storage is created only when a block is first allocated, and a block that
//! is freed stays mapped at its address and is given out again, so the
//! addresses a captured graph holds never move while the pool lives. Physical
//! storage returns to the driver when the pool is dropped.
//!
//! The budget is the Storage Server's per-device quota, which the worker
//! implements over its storage client ([`Budget`]); this crate never talks to
//! the Server. Every mapping reserves the pool's new cumulative total first, so
//! an allocation that would exceed the device's budget fails before any
//! storage is created and leaves the pool exactly as it was.

use std::fmt;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::pool::VirtualPool;
use crate::vmm::{HandleType, ShareableHandle};
use crate::{Device, DeviceId, Error, PrimaryContext, Protection, Result};

const POOLS: usize = 3;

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

    /// The pool mapped new storage at the block's address: this is its handle.
    pub(crate) fn remap(&self, raw: u64) {
        self.handle.store(raw, Ordering::Release);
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

/// A block of device storage given out by an [`Allocator`]: its address, the
/// storage mapped there, its pool, and the descriptor it exports to other
/// processes.
///
/// The buffer borrows the block from its pool; it is valid until it is passed
/// back to [`Allocator::free`] or the allocator is dropped, whichever comes
/// first.
///
/// A buffer a captured graph addresses — a graph-pool activation — must not be
/// freed while any executable of that graph can still run: freeing returns the
/// block to its pool, which may hand the same address to the next allocation,
/// and the graph would then read or write someone else's storage. The graph's
/// owner keeps its activations for as long as the executable lives (design 4.1
/// and 7.3), which is what makes two generations of graphs over one buffer
/// replay correctly in turn.
pub struct Buffer {
    block: Arc<Block>,
    address: u64,
    device: DeviceId,
    pool: PoolKind,
}

/// A device address passed to a kernel, a collective or a library call.
///
/// It is a plain address, not an owner: nothing here keeps the storage it
/// points into alive. It exists so that code outside this crate names a place
/// in device memory without an `unsafe` block and without the crate publishing
/// raw pointers; the storage's owner keeps it mapped for as long as the call
/// (or the stream work, or the graph replay that captured it) needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DevicePtr(u64);

impl DevicePtr {
    /// Names the device address `address`.
    pub const fn from_address(address: u64) -> Self {
        Self(address)
    }

    /// The address itself.
    pub const fn address(self) -> u64 {
        self.0
    }

    /// The address `bytes` further on, failing rather than wrapping around the
    /// end of the address space.
    pub fn offset(self, bytes: usize) -> Result<Self> {
        let bytes = u64::try_from(bytes)
            .map_err(|_| Error::invalid(format!("{bytes} bytes do not fit an address offset")))?;
        self.0.checked_add(bytes).map(Self).ok_or_else(|| {
            Error::invalid(format!(
                "{bytes} bytes past {:#x} run past the address space",
                self.0
            ))
        })
    }
}

impl From<&Buffer> for DevicePtr {
    fn from(buffer: &Buffer) -> Self {
        Self(buffer.address)
    }
}

/// A stretch of device memory: where it starts and how many bytes from there
/// are valid. Like [`DevicePtr`] it owns nothing; it exists so a caller states
/// the length an operation may touch, which this crate checks against what the
/// operation needs before it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRange {
    ptr: DevicePtr,
    bytes: usize,
}

impl DeviceRange {
    /// The range of `bytes` from `ptr`.
    pub const fn new(ptr: DevicePtr, bytes: usize) -> Self {
        Self { ptr, bytes }
    }

    /// Where the range starts.
    pub const fn ptr(self) -> DevicePtr {
        self.ptr
    }

    /// How many bytes from [`Self::ptr`] are valid.
    pub const fn bytes(self) -> usize {
        self.bytes
    }
}

impl From<&Buffer> for DeviceRange {
    fn from(buffer: &Buffer) -> Self {
        Self::new(DevicePtr::from(buffer), buffer.len())
    }
}

impl fmt::Display for DevicePtr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:#x}", self.0)
    }
}

impl Buffer {
    /// The virtual address the block is mapped at, which stays the same for the
    /// pool's life.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The storage of the block, rounded up to the allocation granularity.
    pub fn len(&self) -> usize {
        self.block.bytes()
    }

    /// Whether the region holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    pub fn pool(&self) -> PoolKind {
        self.pool
    }

    /// Exports one reference to the block's physical storage as a POSIX file
    /// descriptor (`cuMemExportToShareableHandle`). Closing the descriptor does
    /// not affect the mapping.
    ///
    /// The block stays mapped in this process and the pool keeps the handle it
    /// created the storage with, so **exporting does not move this process's
    /// NVML attribution**: design 8's rule is for storage whose attribution
    /// belongs elsewhere, and it is met by creating and exporting such storage
    /// through [`crate::vmm::SegmentedMapping::create`], which maps its own
    /// import of the exported descriptor and drops the creating handle. Storage
    /// retained by the Storage Server is created that way (the retired worker's
    /// `retainable` allocation); a pool block
    /// passed on with this descriptor is memory mapped in two processes and
    /// NVML counts it in both.
    pub fn export(&self) -> Result<OwnedFd> {
        self.block.export()
    }
}

impl fmt::Debug for Buffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Buffer")
            .field("address", &format_args!("{:#x}", self.address))
            .field("len", &self.block.bytes())
            .field("device", &self.device)
            .field("pool", &self.pool)
            .finish()
    }
}

/// One device's allocator; see the module documentation.
pub struct Allocator {
    device: Device,
    /// The other devices of the process that address the pools' blocks, each by peer access.
    peers: Vec<DeviceId>,
    budget: Arc<dyn Budget>,
    /// One reserved range per pool kind, indexed by [`PoolKind::index`];
    /// `None` until the pool is reserved.
    pools: [Option<VirtualPool>; POOLS],
}

impl Allocator {
    /// An allocator for `device` that reserves every mapping against `budget`
    /// and grants each of `peers`, other devices that can address `device`'s
    /// storage, access to every block it maps. No pool is reserved yet;
    /// [`Self::reserve`] sets each one's range.
    ///
    /// A grant costs the driver state of every mapping on the device it is
    /// given to, so `peers` names the devices whose work in this process reads
    /// the blocks, not every device the process can see.
    pub fn new(device: &Device, peers: &[DeviceId], budget: Arc<dyn Budget>) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            peers: peers.to_vec(),
            budget,
            pools: [None, None, None],
        })
    }

    pub fn device(&self) -> DeviceId {
        self.device.id()
    }

    /// The extent in which every pool of an allocator of `device` maps a block, and to which it
    /// rounds each allocation up: the recommended granularity of the descriptor handles its
    /// blocks are exported by ([`Self::reserve`]). What a pool maps for a set of allocations is
    /// known from it before the pool exists.
    ///
    /// # Errors
    ///
    /// When the driver states no granularity for the device.
    pub fn granularity(device: DeviceId) -> Result<usize> {
        VirtualPool::granularity(device, HandleType::Descriptor)
    }

    /// Reserves `bytes` of virtual addresses for `pool`, rounded up to the
    /// allocation granularity; nothing is mapped and nothing is reserved until
    /// the first allocation from the pool. Reserving a pool that already has a
    /// range fails.
    pub fn reserve(&mut self, pool: PoolKind, bytes: usize) -> Result<()> {
        let index = pool.index();
        if self.pools[index].is_some() {
            return Err(Error::invalid(format!(
                "the {} pool of {} is already reserved",
                pool.name(),
                self.device.id()
            )));
        }
        // The design gives every block a POSIX descriptor handle so that the
        // Storage Server, or another process on this host, can import it.
        let range = VirtualPool::with_budget(
            self.device.id(),
            bytes,
            HandleType::Descriptor,
            &self.peers,
            pool,
            Arc::clone(&self.budget),
        )?;
        self.pools[index] = Some(range);
        Ok(())
    }

    /// Storage of at least `bytes` from `pool`, at an address the pool keeps:
    /// a freed block of the same rounded size, or new storage created and
    /// mapped, whose mapping is reserved against the device's budget first.
    ///
    /// # Errors
    ///
    /// Fails when the pool is not reserved, when the reservation is exhausted,
    /// when the driver cannot create or map the storage, and when the reservation
    /// refuses the pool's new total — in which case nothing was created or
    /// mapped.
    pub fn allocate(&mut self, pool: PoolKind, bytes: usize) -> Result<Buffer> {
        let allocator = self.pool(pool)?;
        let (address, block) = allocator.allocate_block(bytes)?;
        Ok(Buffer {
            block,
            address,
            device: self.device.id(),
            pool,
        })
    }

    /// Returns `buffer`'s block to its pool, which keeps it mapped and gives it
    /// out again. A buffer whose allocator was dropped is ignored.
    pub fn free(&mut self, buffer: Buffer) {
        if let Some(allocator) = self.pools[buffer.pool.index()].as_mut() {
            allocator.free(buffer.address);
        }
    }

    /// `parts` buffers of at least `bytes` each from `pool`, back to back: part
    /// `i + 1` starts where part `i` ends, every part the same rounded length,
    /// so a holder addresses them as one range and can give its tail back part
    /// by part ([`Self::release`]). Every part is new storage, reserved before it
    /// is created.
    ///
    /// # Errors
    ///
    /// Fails when the pool is not reserved or suspended, when its reservation
    /// cannot hold the range, when the driver cannot create or map a part, and
    /// when a reservation refuses; nothing of the range stays mapped then.
    pub fn allocate_parts(
        &mut self,
        pool: PoolKind,
        bytes: usize,
        parts: usize,
    ) -> Result<Vec<Buffer>> {
        let device = self.device.id();
        let allocator = self.pool(pool)?;
        let given = allocator.allocate_parts(bytes, parts)?;

        Ok(given
            .into_iter()
            .map(|(address, block)| Buffer {
                block,
                address,
                device,
                pool,
            })
            .collect())
    }

    /// Gives `buffer`'s storage back to the driver for good, where
    /// [`Self::free`] keeps it mapped for the pool's next allocation: the
    /// pool's reserved total drops by it, and its addresses are not given out
    /// again unless they end what the pool gave out. Nothing may address the
    /// buffer any more.
    ///
    /// # Errors
    ///
    /// Fails when `buffer` belongs to another allocator, when its pool is not
    /// reserved or is suspended, and when the driver refuses the unmap or the
    /// release, the buffer's storage then being as it was.
    pub fn release(&mut self, buffer: Buffer) -> Result<()> {
        if buffer.device() != self.device.id() {
            return Err(Error::invalid(format!(
                "{buffer:?} belongs to {}, not to {}",
                buffer.device(),
                self.device.id()
            )));
        }
        self.pool(buffer.pool())?.release(buffer.address())
    }

    /// Changes what the pool's device and its peers may do with `buffer`'s
    /// storage, at its unchanged address: design 8's park makes a standby's
    /// blocks read-only and promotion makes them read-write again, so a
    /// captured graph that addresses them stays valid across the pair.
    ///
    /// # Errors
    ///
    /// Fails when `buffer` belongs to another allocator or pool, when its pool
    /// is suspended, and when the driver refuses the change.
    pub fn set_protection(&mut self, buffer: &Buffer, protection: Protection) -> Result<()> {
        if buffer.device() != self.device.id() {
            return Err(Error::invalid(format!(
                "{buffer:?} belongs to {}, not to {}",
                buffer.device(),
                self.device.id()
            )));
        }
        self.pool(buffer.pool())?
            .protect(buffer.address(), protection)
    }

    /// The physical storage `pool` maps now, or would map once restored:
    /// exactly what has been reserved for it.
    pub fn mapped_bytes(&self, pool: PoolKind) -> usize {
        self.pools[pool.index()]
            .as_ref()
            .map_or(0, VirtualPool::mapped_bytes)
    }

    /// Suspends every reserved pool for a parked standby (design 2.5): each
    /// block's contents are copied to page-locked host storage, the physical
    /// storage is released at unchanged addresses, and each pool's reserved total
    /// drops to what it maps, so the parked process does not hold the device's
    /// budget for storage it no longer uses.
    ///
    /// Nothing may read or write a buffer between this call and
    /// [`Self::restore`]. A buffer keeps its address and its contents across
    /// the pair, but a descriptor exported before it is invalid afterwards,
    /// since the block's physical storage was released.
    ///
    /// # Errors
    ///
    /// Fails when a copy or an unmap fails; the blocks suspended before the
    /// failure stay suspended and are restored by [`Self::restore`].
    pub fn suspend(&mut self) -> Result<()> {
        let mut result = Ok(());
        for pool in self.pools.iter_mut().flatten() {
            result = result.and(pool.suspend());
        }
        result
    }

    /// Maps new physical storage at every suspended block's address and copies
    /// its saved contents back, reservation each pool's new total before each
    /// mapping. Restoring an allocator that is not suspended does nothing.
    ///
    /// This is all or nothing across the allocator. If any pool cannot be
    /// restored — the driver refuses a block, a copy fails, or the budget
    /// refuses the new total — every pool this call had already brought back is
    /// suspended again before the error, which names the pool that refused and
    /// carries its cause, so a standby is either fully promoted or fully parked.
    /// [`Self::mapped_bytes`] answers for every pool after a failed restore what
    /// it answered before the call, and each block keeps its saved contents; a
    /// caller may therefore retry the restore once the condition that refused it
    /// has passed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] naming the pool that refused, when the driver,
    /// a copy or the budget refuses; if one of the already-restored pools
    /// cannot be parked again, the error says so, since only then is the standby
    /// left partially promoted.
    pub fn restore(&mut self) -> Result<()> {
        let mut restored = [false; POOLS];
        for (index, kind) in PoolKind::ALL.into_iter().enumerate() {
            // Only a pool that was parked can be a rollback candidate: a pool
            // that was live all along must not be parked by another pool's
            // failure.
            let (was_parked, result) = match self.pools[index].as_mut() {
                Some(pool) => {
                    let parked = pool.is_suspended();
                    (parked, pool.restore())
                }
                None => continue,
            };
            if let Err(error) = result {
                let mut rollback = Ok(());
                for (other, was_restored) in restored.iter().enumerate() {
                    if !*was_restored {
                        continue;
                    }
                    if let Some(pool) = self.pools[other].as_mut() {
                        rollback = rollback.and(pool.suspend());
                    }
                }
                return Err(match rollback {
                    Ok(()) => Error::invalid(format!(
                        "the {} pool of {} could not be restored, so every pool stays parked: \
                         {error}",
                        kind.name(),
                        self.device.id()
                    )),
                    Err(rollback) => Error::invalid(format!(
                        "the {} pool of {} could not be restored ({error}) and the pools restored \
                         before it could not be parked again ({rollback}): the standby is partially \
                         promoted",
                        kind.name(),
                        self.device.id()
                    )),
                });
            }
            restored[index] = was_parked;
        }
        Ok(())
    }

    fn pool(&mut self, pool: PoolKind) -> Result<&mut VirtualPool> {
        self.pools[pool.index()].as_mut().ok_or_else(|| {
            Error::invalid(format!(
                "the {} pool of {} is not reserved",
                pool.name(),
                self.device.id()
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_offset_past_the_end_of_the_address_space_is_refused() {
        let end = DevicePtr::from_address(u64::MAX - 4);
        assert_eq!(end.offset(4).unwrap().address(), u64::MAX);
        assert!(end.offset(8).is_err());
    }

    #[test]
    fn a_device_range_keeps_its_address_and_its_byte_count_apart() {
        let range = DeviceRange::new(DevicePtr::from_address(0x1000), 24);
        assert_eq!(range.ptr().address(), 0x1000);
        assert_eq!(range.bytes(), 24);
    }
}

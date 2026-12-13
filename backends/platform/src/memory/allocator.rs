//! A device's allocator: one reserved virtual address range per pool, device
//! storage created and mapped on demand, freed blocks kept and given out
//! again, and every mapping reserved against the device's budget before it is
//! made.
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

use super::pool::{Block, Budget, POOLS, PoolKind, VirtualPool};
use super::vmm::HandleType;
use crate::{
    Background, Device, DeviceId, DevicePtr, DeviceRange, Drained, Error, Lender, Quiet, Result,
};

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
/// owner keeps its activations for as long as the executable lives, which is what makes two generations of graphs over one buffer
/// replay correctly in turn.
pub struct Buffer {
    block: Arc<Block>,
    address: u64,
    device: DeviceId,
    pool: PoolKind,
}

impl From<&Buffer> for DevicePtr {
    fn from(buffer: &Buffer) -> Self {
        Self::from_address(buffer.address)
    }
}

impl From<&Buffer> for DeviceRange {
    fn from(buffer: &Buffer) -> Self {
        Self::new(DevicePtr::from(buffer), buffer.len())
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
    /// NVML attribution**: storage whose attribution belongs elsewhere is
    /// created and exported through [`crate::DualMapping::create_segment`], which
    /// maps its own import of the exported descriptor and drops the creating
    /// handle. Storage retained by the Storage Server is created that way (the
    /// retired worker's `retainable` allocation); a pool block passed on with
    /// this descriptor is memory mapped in two processes and NVML counts it in
    /// both.
    pub fn export(&self, background: &Background) -> Result<OwnedFd> {
        self.block.export(background)
    }

    /// Binds a single [`Lender`] to this buffer's region in the permission map, keeping `backing`
    /// alive for as long as the lender or any [`crate::Lease`] minted from it lives.
    ///
    /// At most one active lender may be bound to a buffer's region at a time so
    /// [`Lender::drained`] produces an unforgeable [`Drained`] proof tied to this exact region.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Leased`] if an active lender or lease is already bound to this buffer's
    /// region, or [`Error::InvalidArgument`] if the region has already been observed drained.
    pub fn lender_keeping<T: std::any::Any + Send + Sync>(&self, backing: T) -> Result<Lender> {
        self.block.bind_lender(backing)
    }

    /// Binds a single [`Lender`] to this buffer's region without retaining extra backing state.
    pub fn lender(&self) -> Result<Lender> {
        self.lender_keeping(())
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
    pub fn reserve(&mut self, background: &Background, pool: PoolKind, bytes: usize) -> Result<()> {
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
            background,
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
    pub fn allocate(
        &mut self,
        background: &Background,
        pool: PoolKind,
        bytes: usize,
    ) -> Result<Buffer> {
        let allocator = self.pool(pool)?;
        let (address, block) = allocator.allocate_block(background, bytes)?;
        crate::trace::map(crate::trace::Range::Address(address));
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
            // The block stays mapped for the pool's next holder, which the trace states as a
            // new mapping of the address once it is given out again.
            crate::trace::release(crate::trace::Range::Address(buffer.address));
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
        background: &Background,
        pool: PoolKind,
        bytes: usize,
        parts: usize,
    ) -> Result<Vec<Buffer>> {
        let device = self.device.id();
        let allocator = self.pool(pool)?;
        let given = allocator.allocate_parts(background, bytes, parts)?;
        for (address, _) in &given {
            crate::trace::map(crate::trace::Range::Address(*address));
        }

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

    /// Retires `buffer`, which its holder gives back for good: its pool gives its block out no
    /// more, and [`Self::release`] unmaps it once its lender states no lease of it is held.
    ///
    /// # Errors
    ///
    /// Fails when `buffer` belongs to another allocator, when its pool is not reserved, and when
    /// the region permission map refuses (a buffer retired already).
    pub fn retire(&mut self, buffer: &Buffer) -> Result<()> {
        self.owns(buffer)?;
        self.pool(buffer.pool())?.retire(buffer.address())
    }

    /// Gives the retired `buffer`'s storage back to the driver for good, where [`Self::free`]
    /// keeps it mapped for the pool's next allocation, once `drained` states that no lease of
    /// it is held: the region permission map grants the unmap before the driver is asked, the
    /// pool's reserved total drops by it, and its addresses are not given out again unless they
    /// end what the pool gave out.
    ///
    /// # Errors
    ///
    /// Fails when `buffer` belongs to another allocator, when its pool is not reserved or is
    /// suspended, when the permission map refuses (a buffer not retired), and when the driver
    /// refuses the unmap, the buffer's storage then being as it was; and when the driver refuses
    /// the release of its handle or the budget its lower total once it was unmapped.
    pub fn release(
        &mut self,
        background: &Background,
        buffer: Buffer,
        drained: Drained,
    ) -> Result<()> {
        self.owns(&buffer)?;
        let address = buffer.address();
        self.pool(buffer.pool())?
            .release(background, address, drained)?;
        crate::trace::release(crate::trace::Range::Address(address));
        crate::trace::unmap(crate::trace::Range::Address(address));
        Ok(())
    }

    /// Refuses a buffer of another allocator's device.
    fn owns(&self, buffer: &Buffer) -> Result<()> {
        if buffer.device() == self.device.id() {
            return Ok(());
        }
        Err(Error::invalid(format!(
            "{buffer:?} belongs to {}, not to {}",
            buffer.device(),
            self.device.id()
        )))
    }

    /// The physical storage `pool` maps now, or would map once restored:
    /// exactly what has been reserved for it.
    pub fn mapped_bytes(&self, pool: PoolKind) -> usize {
        self.pools[pool.index()]
            .as_ref()
            .map_or(0, VirtualPool::mapped_bytes)
    }

    /// Suspends every reserved pool for a parked standby: each
    /// block's contents are copied to page-locked host storage, the physical
    /// storage is released at unchanged addresses, and each pool's reserved total
    /// drops to what it maps, so the parked process does not hold the device's
    /// budget for storage it no longer uses.
    ///
    /// All-or-nothing across pools (symmetric with [`Self::restore`]): if suspending
    /// a later pool fails, every pool that this call just suspended is restored before
    /// returning the error.
    ///
    /// # Errors
    ///
    /// Fails when a copy, permission-map grant, or unmap fails.
    pub fn suspend(&mut self, background: &Background, quiet: &Quiet) -> Result<()> {
        let mut suspended_now = [false; POOLS];
        for (index, pool) in self.pools.iter_mut().enumerate() {
            let Some(pool) = pool.as_mut() else {
                continue;
            };
            let was_live = !pool.is_suspended();
            if let Err(error) = pool.suspend(background, quiet) {
                let mut rollback = Ok(());
                for (other, newly_suspended) in suspended_now.iter().enumerate() {
                    if *newly_suspended && let Some(prev) = self.pools[other].as_mut() {
                        rollback = rollback.and(prev.restore(background));
                    }
                }
                return Err(match rollback {
                    Ok(()) => error,
                    Err(rollback_err) => Error::invalid(format!(
                        "allocator suspend failed ({error}) and rolling back earlier suspended \
                         pools failed ({rollback_err})"
                    )),
                });
            }
            suspended_now[index] = was_live;
        }
        Ok(())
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
    /// The rollback suspends again under `quiet`, the observation the caller made
    /// before it suspended the allocator: nothing was issued to the device since.
    /// [`Self::mapped_bytes`] returns for every pool after a failed restore what
    /// it returned before the call, and each block keeps its saved contents; a
    /// caller may therefore retry the restore once the condition that refused it
    /// has passed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] naming the pool that refused, when the driver,
    /// a copy or the budget refuses; if one of the already-restored pools
    /// cannot be parked again, the error says so, since only then is the standby
    /// left partially promoted.
    pub fn restore(&mut self, background: &Background, quiet: &Quiet) -> Result<()> {
        let mut restored = [false; POOLS];
        for (index, kind) in PoolKind::ALL.into_iter().enumerate() {
            // Only a pool that was parked can be a rollback candidate: a pool
            // that was live all along must not be parked by another pool's
            // failure.
            let (was_parked, result) = match self.pools[index].as_mut() {
                Some(pool) => {
                    let parked = pool.is_suspended();
                    (parked, pool.restore(background))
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
                        rollback = rollback.and(pool.suspend(background, quiet));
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

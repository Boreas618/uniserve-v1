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

use super::vmm::{HandleType, OwnedAllocationHandle, ShareableHandle};
use crate::Background;
use crate::context::DeviceState;
use crate::driver::{in_context, reserve_addresses};
use crate::memory::lease::RegionLeaseGuard;
use crate::regions::{Region, RegionAccess};
use crate::sys::cuda as sys;
use crate::{DeviceId, Drained, Error, Lender, PrimaryContext, Quiet, Result, Stream, reclaim};

pub(super) const POOLS: usize = 3;

/// The three uses device storage is separated into, each with its own
/// reserved range.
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
    leases: Arc<RegionLeaseGuard>,
}

impl Block {
    pub(crate) fn new(
        raw: u64,
        bytes: usize,
        handle_type: HandleType,
        context: PrimaryContext,
        leases: Arc<RegionLeaseGuard>,
    ) -> Self {
        Self {
            handle: AtomicU64::new(raw),
            bytes,
            handle_type,
            context,
            leases,
        }
    }

    pub(crate) fn bind_lender<T: std::any::Any + Send + Sync>(&self, backing: T) -> Result<Lender> {
        self.leases.bind_lender(backing)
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
    pub(crate) fn export(&self, background: &Background) -> Result<OwnedFd> {
        if !self.is_mapped() {
            return Err(Error::invalid(format!(
                "the block of {} has no storage to export while its pool is suspended",
                self.context.device()
            )));
        }
        match ShareableHandle::export(background, self.raw(), self.handle_type)? {
            ShareableHandle::Descriptor(descriptor) => Ok(descriptor),
            ShareableHandle::Fabric(_) => Err(Error::invalid(format!(
                "{}'s allocator maps POSIX descriptor handles, not fabric handles",
                self.context.device()
            ))),
        }
    }
}

/// Mutually exclusive lifecycle state of a [`VirtualPool`] chunk.
///
/// Encoding `Live` / `Free` / `Retired` as one enum prevents a retired chunk from ever
/// returning to `Free` or being reallocated before [`VirtualPool::release`] unmaps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkState {
    Live,
    Free,
    Retired,
}

impl ChunkState {
    fn free(self) -> Self {
        match self {
            Self::Live => Self::Free,
            Self::Free => Self::Free,
            Self::Retired => Self::Retired,
        }
    }

    fn is_reusable(self) -> bool {
        self == Self::Free
    }
}

/// One chunk of the pool: `bytes` at `offset` of the reservation.
struct Chunk {
    offset: u64,
    bytes: usize,
    /// The physical allocation mapped there; its handle is `0` while suspended.
    block: Option<Arc<Block>>,
    /// The chunk's contents while suspended, stored in pageable host memory so suspension avoids
    /// `cuMemHostAlloc` (which holds the global CUDA `driver_gate` for tens of milliseconds and
    /// stalls concurrent serving steps during epoch switchover).
    saved: Option<Vec<u8>>,
    /// Whether this specific chunk's physical storage is currently suspended (unmapped with
    /// contents preserved in `saved`). Tracked per chunk so a partial mid-suspend failure never
    /// leaves an unmapped chunk looking live or reusable.
    suspended: bool,
    /// Mutually exclusive allocation state (`Live`, `Free`, or `Retired`).
    state: ChunkState,
    /// The chunk's region in the process's permission map, asked before every unmap and remap
    /// of its addresses (`crate::regions`).
    region: Region,
}

/// The pool's kind and the budget every new mapping is reserved against before
/// its storage is created.
struct Quota {
    kind: PoolKind,
    budget: Arc<dyn Budget>,
}

/// Outcome of attempting to suspend one chunk of a [`VirtualPool`].
enum SuspendStep {
    /// Chunk was already suspended, unmapped, or retired; nothing changed.
    Skipped,
    /// Chunk was unmapped and its contents saved; recorded for rollback if a later chunk fails.
    Suspended,
    /// Chunk failed after being unmapped (`saved` + `suspended` already recorded); abort loop and
    /// roll back every suspended chunk including this one.
    FailedAfterUnmap(Error),
    /// Chunk failed while still mapped; abort loop and roll back only previously suspended chunks.
    FailedStillMapped(Error),
}

/// Shared all-or-nothing suspend + rollback driver used by [`VirtualPool::suspend`] and unit tests.
///
/// Iterates `0..count`, invoking `suspend_one(index)` for each chunk. On the first failure, calls
/// `rollback(&suspended_now)` to restore every chunk already suspended during this call.
fn run_suspend_with_rollback<S>(
    state: &mut S,
    count: usize,
    mut suspend_one: impl FnMut(&mut S, usize) -> SuspendStep,
    rollback: impl FnOnce(&mut S, &[usize]) -> Result<()>,
) -> Result<()> {
    let mut suspended_now: Vec<usize> = Vec::new();
    let mut failure: Option<Error> = None;

    for index in 0..count {
        match suspend_one(state, index) {
            SuspendStep::Skipped => {}
            SuspendStep::Suspended => suspended_now.push(index),
            SuspendStep::FailedAfterUnmap(error) => {
                suspended_now.push(index);
                failure = Some(error);
                break;
            }
            SuspendStep::FailedStillMapped(error) => {
                failure = Some(error);
                break;
            }
        }
    }

    match failure {
        None => Ok(()),
        Some(error) => {
            if suspended_now.is_empty() {
                return Err(error);
            }
            match rollback(state, &suspended_now) {
                Ok(()) => Err(error),
                Err(rollback_err) => Err(Error::invalid(format!(
                    "virtual pool suspend failed ({error}) and rolling back {} suspended \
                     chunk(s) failed ({rollback_err})",
                    suspended_now.len()
                ))),
            }
        }
    }
}

/// Device storage at stable addresses; see the module documentation.
pub(crate) struct VirtualPool {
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
    /// Reserves `bytes` of virtual addresses on `device` for one of an
    /// allocator's pools: every block it maps uses `handle_type` handles, is
    /// reserved against `budget` as `kind` before its storage is created, and is
    /// addressed by `device` and each of `peers`.
    pub(crate) fn with_budget(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        handle_type: HandleType,
        peers: &[DeviceId],
        kind: PoolKind,
        budget: Arc<dyn Budget>,
    ) -> Result<Self> {
        let quota = Some(Quota { kind, budget });
        Self::with_handle_type(background, device, bytes, handle_type, peers, quota)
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
        background: &Background,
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
            let address = reserve_addresses(background, driver, reserved, granularity)?;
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

    /// Whether the pool (or any chunk inside it after an unrecoverable partial suspend rollback)
    /// is parked: while `true`, no storage may be allocated and [`Self::restore`] brings back
    /// every suspended chunk.
    ///
    /// An allocator's rollback uses this to park only the pools its own restore
    /// brought back, never one that was live all along.
    pub(crate) fn is_suspended(&self) -> bool {
        self.suspended || self.any_chunk_suspended()
    }

    /// Whether any individual chunk in this pool currently has its physical storage suspended.
    fn any_chunk_suspended(&self) -> bool {
        self.chunks.iter().any(|chunk| chunk.suspended)
    }

    /// The bytes of physical storage the pool maps now: every block whose
    /// storage is mapped, and so exactly what its budget has reserved for it.
    pub(crate) fn mapped_bytes(&self) -> usize {
        self.chunks
            .iter()
            .filter(|chunk| chunk.block.as_ref().is_some_and(|block| block.is_mapped()))
            .map(|chunk| chunk.bytes)
            .sum()
    }

    /// Restates the pool's current total to its budget, after its storage was unmapped. The
    /// storage is gone already, so a refusal cannot undo the unmap; the budget then keeps
    /// counting more than the pool maps, and the caller reports the refusal as the failure of
    /// the operation.
    ///
    /// # Errors
    ///
    /// The budget's refusal.
    fn reserve_total(&self) -> Result<()> {
        match &self.quota {
            Some(quota) => {
                quota
                    .budget
                    .reserve(self.device, quota.kind, self.mapped_bytes() as u64)
            }
            None => Ok(()),
        }
    }

    /// [`Self::allocate`], also returning the block it gave out, so that a
    /// buffer can export it.
    pub(crate) fn allocate_block(
        &mut self,
        background: &Background,
        bytes: usize,
    ) -> Result<(u64, Arc<Block>)> {
        if self.is_suspended() {
            return Err(Error::invalid("a suspended pool gives out no storage"));
        }
        let bytes = bytes.max(1).next_multiple_of(self.granularity);
        if let Some(index) = self.chunks.iter().position(|chunk| {
            chunk.state.is_reusable()
                && !chunk.suspended
                && chunk.block.as_ref().is_some_and(|block| block.is_mapped())
                && chunk.bytes == bytes
        }) {
            let chunk = &self.chunks[index];
            let block = chunk
                .block
                .clone()
                .filter(|block| block.is_mapped())
                .ok_or_else(|| Error::invalid("an unmapped chunk cannot be given out"))?;
            let address = self.address + chunk.offset;
            self.chunks[index].state = ChunkState::Live;
            return Ok((address, block));
        }
        if self.reserved - self.used < bytes {
            return Err(Error::invalid(format!(
                "the pool's reservation of {} bytes on {} cannot give out {bytes} more",
                self.reserved, self.device
            )));
        }
        let offset = self.used as u64;
        let region = Region::map(
            self.device,
            self.address + offset,
            bytes,
            RegionAccess::ReadWrite,
        )?;
        let handle = match self.map_chunk(background, offset, bytes) {
            Ok(mapped) => mapped.commit(),
            Err(error) => {
                // Nothing was mapped there and nothing leased it: the region goes at once.
                let _ = region.retire_and_unmap();
                return Err(error);
            }
        };
        self.used += bytes;
        let block = Arc::new(Block::new(
            handle,
            bytes,
            self.handle_type,
            self.context.clone(),
            region.lease_guard(),
        ));
        self.chunks.push(Chunk {
            offset,
            bytes,
            block: Some(Arc::clone(&block)),
            saved: None,
            suspended: false,
            state: ChunkState::Live,
            region,
        });
        Ok((self.address + offset, block))
    }

    /// Returns the chunk at `address` to the pool, which keeps it mapped
    /// and gives it out again. An address the pool did not give out, or one
    /// already retired via [`Self::retire`], is ignored.
    pub(crate) fn free(&mut self, address: u64) {
        if let Some(chunk) = self
            .chunks
            .iter_mut()
            .find(|chunk| self.address + chunk.offset == address)
        {
            chunk.state = chunk.state.free();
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
        background: &Background,
        bytes: usize,
        parts: usize,
    ) -> Result<Vec<(u64, Arc<Block>)>> {
        if self.is_suspended() {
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
            let mapped = Region::map(
                self.device,
                self.address + offset,
                bytes,
                RegionAccess::ReadWrite,
            )
            .and_then(|region| {
                match self.map_chunk(background, offset, bytes) {
                    Ok(mapped) => Ok((region, mapped.commit())),
                    Err(error) => {
                        // Nothing was mapped there and nothing leased it.
                        let _ = region.retire_and_unmap();
                        Err(error)
                    }
                }
            });
            let (region, handle) = match mapped {
                Ok(mapped) => mapped,
                Err(error) => {
                    // The parts mapped before were never exposed to any caller, so no lease can
                    // exist; release each unexposed chunk via `Region::retire_and_unmap`.
                    for (address, _) in given {
                        let _ = self.release_unexposed(background, address);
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
                region.lease_guard(),
            ));
            self.chunks.push(Chunk {
                offset,
                bytes,
                block: Some(Arc::clone(&block)),
                saved: None,
                suspended: false,
                state: ChunkState::Live,
                region,
            });
            given.push((self.address + offset, block));
        }
        Ok(given)
    }

    /// Retires the block at `address`, which its holder gives back: the pool gives it out no
    /// more, and unmaps it once no lease of it is held ([`Self::release`]). An address the pool
    /// did not give out is ignored.
    ///
    /// # Errors
    ///
    /// The permission map's refusal of a block retired already.
    pub(crate) fn retire(&mut self, address: u64) -> Result<()> {
        let Some(chunk) = self
            .chunks
            .iter_mut()
            .find(|chunk| self.address + chunk.offset == address)
        else {
            return Ok(());
        };
        chunk.region.retire()?;
        chunk.state = ChunkState::Retired;
        Ok(())
    }

    /// Gives the storage of the retired block at `address`, of which `drained` states no lease
    /// is held, back to the driver for good: the permission map grants the unmap first, then it
    /// is unmapped and released, the pool's reserved total drops by it, and the pool never gives
    /// its addresses out again, unless they end what it gave out. An address the pool did not
    /// give out is ignored.
    ///
    /// # Errors
    ///
    /// Fails when the pool is suspended, when the permission map refuses the unmap (a block not
    /// retired), and when the driver refuses the unmap; the block is then as it was, mapped. A
    /// refused release of the driver's handle or a refused restatement of the budget is
    /// returned once the block was unmapped.
    pub(crate) fn release(
        &mut self,
        background: &Background,
        address: u64,
        drained: Drained,
    ) -> Result<()> {
        if self.is_suspended() {
            return Err(Error::invalid(
                "a suspended pool's blocks are released with the pool",
            ));
        }
        self.release_with(background, address, |region| region.unmap(drained))
    }

    /// Releases a newly mapped chunk inside [`Self::allocate_parts`] rollback before any address
    /// or block handle has ever left the pool.
    fn release_unexposed(&mut self, background: &Background, address: u64) -> Result<()> {
        self.release_with(background, address, Region::retire_and_unmap)
    }

    fn release_with(
        &mut self,
        background: &Background,
        address: u64,
        unmap_region: impl FnOnce(Region) -> std::result::Result<(), (Region, Error)>,
    ) -> Result<()> {
        let Some(index) = self
            .chunks
            .iter()
            .position(|chunk| self.address + chunk.offset == address)
        else {
            return Ok(());
        };

        let chunk = self.chunks.remove(index);
        if let Err((region, error)) = unmap_region(chunk.region) {
            self.chunks.insert(index, Chunk { region, ..chunk });
            return Err(error);
        }
        let unmapped = match &chunk.block {
            Some(block) => self.unmap_block(background, chunk.offset, chunk.bytes, block),
            None => Ok(Ok(())),
        };
        let released = match unmapped {
            Ok(released) => released,
            Err(error) => {
                // The driver kept the block mapped: the map takes its addresses back as a held
                // region, which nothing else can hold, since they lie in this pool's reservation.
                let region = Region::map(
                    self.device,
                    self.address + chunk.offset,
                    chunk.bytes,
                    RegionAccess::ReadWrite,
                )?;
                self.chunks.insert(index, Chunk { region, ..chunk });
                return Err(error);
            }
        };
        // The addresses of a block at the end of what the pool gave out are given out again.
        if chunk.offset + chunk.bytes as u64 == self.used as u64 {
            self.used = self
                .chunks
                .iter()
                .map(|chunk| chunk.offset as usize + chunk.bytes)
                .max()
                .unwrap_or(0);
        }
        released
    }

    /// Creates `bytes` of physical storage and maps it at `offset`, readable
    /// and writable by the pool's device and its peers, reserving it against the
    /// pool's budget first when the pool has one.
    ///
    /// Returns a [`MappedChunk`] guard that automatically unmaps the virtual range,
    /// releases the physical handle, and restores the quota reservation if dropped
    /// before [`MappedChunk::commit`].
    fn map_chunk<'a>(
        &'a self,
        background: &'a Background,
        offset: u64,
        bytes: usize,
    ) -> Result<MappedChunk<'a>> {
        if let Some(quota) = &self.quota {
            let total = self.mapped_bytes() as u64 + bytes as u64;
            // The reservation comes first: a refusal must leave nothing mapped.
            quota.budget.reserve(self.device, quota.kind, total)?;
        }
        let mut chunk = MappedChunk {
            background,
            pool: self,
            offset,
            bytes,
            handle: None,
            mapped: false,
            quota_reserved: self.quota.is_some(),
        };
        let ordinal = self.device.handle()?;
        let address = self.address + offset;
        let properties = sys::CUmemAllocationProp::device(ordinal, self.handle_type.raw());
        let access: Vec<sys::CUmemAccessDesc> = self
            .access
            .iter()
            .map(|&id| sys::CUmemAccessDesc::device(id, sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE))
            .collect();
        in_context(self.context.raw(), |driver| {
            // Acquire and release `driver_gate` per individual CUDA VMM API call so waiting
            // foreground `collective_submit` steps interleave between `cuMemCreate`, `cuMemMap`,
            // and `cuMemSetAccess`. Serialize `cuMemCreate` + `add_created_bytes` under the
            // device window lock so NVML window sampling never attributes pool VMM chunks to
            // driver-owned process or sanitizer bytes.
            let raw =
                create_pool_handle_accounted(background, self.context.state(), bytes, || {
                    let mut raw = 0;
                    let gate = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
                    driver.check(
                        // SAFETY: the driver reads the local properties and writes one handle.
                        unsafe { driver.mem_create(&gate, &mut raw, bytes, &properties, 0) },
                        "cuMemCreate",
                    )?;
                    Ok(raw)
                })?;
            // SAFETY: `cuMemCreate` returned a fresh handle owned exclusively by `chunk`.
            chunk.handle = Some(unsafe { OwnedAllocationHandle::from_raw(raw) });

            {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemMap");
                driver.check(
                    // SAFETY: the target lies inside the reservation and is unmapped.
                    unsafe { driver.mem_map(&gate, address, bytes, 0, raw, 0) },
                    "cuMemMap",
                )?;
            }
            chunk.mapped = true;

            // Grant access over the entire `[address, address + bytes)` mapping created by
            // `cuMemMap` above: CUDA VMM (`cuda.h`) requires `cuMemSetAccess` to cover whole
            // `cuMemCreate`/`cuMemMap` allocations without splitting a single mapping. On error,
            // dropping `chunk` unmaps the whole range, releases the handle, and restores quota.
            {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemSetAccess");
                driver.check(
                    // SAFETY: `[address, address + bytes)` is the exact range mapped by `cuMemMap`
                    // above and `access` stays live for the duration of the call.
                    unsafe {
                        driver.mem_set_access(&gate, address, bytes, access.as_ptr(), access.len())
                    },
                    "cuMemSetAccess",
                )
            }
        })?;
        Ok(chunk)
    }

    /// Copies every chunk's contents to page-locked host storage and releases
    /// its physical storage, keeping the reservation and every address. `quiet`
    /// states that the device ran all work it was given, which the permission map
    /// requires before it grants each chunk's suspension; the caller starts no work
    /// that reads or writes the pool until [`Self::restore`]. A retired chunk
    /// stays mapped, since a lease of it may still be held. Suspending a suspended
    /// pool does nothing.
    ///
    /// A caller that exported a chunk with `Buffer::export` drains whoever
    /// imported it first: the importer holds its own reference to the storage
    /// this call releases, so its mapping outlives the suspension and keeps the
    /// contents the copy took — while [`Self::restore`] maps new storage at the
    /// same address, which the importer's mapping is not.
    ///
    /// # Errors
    ///
    /// Fails when a copy, the permission map, or an unmap refuses. Any chunks already suspended
    /// during this call are rolled back (remapped with their saved host contents restored) before
    /// returning the error. If rolling back any chunk also fails, every chunk that remains
    /// unmapped stays marked suspended (`self.is_suspended() == true`), refusing new allocations
    /// until [`Self::restore`] recovers those chunks.
    pub(crate) fn suspend(&mut self, background: &Background, quiet: &Quiet) -> Result<()> {
        if self.suspended {
            return Ok(());
        }
        let stream = Stream::with_least_priority(self.device)?;
        let count = self.chunks.len();
        let outcome = run_suspend_with_rollback(
            self,
            count,
            |pool, index| pool.suspend_one_chunk(background, index, quiet, &stream),
            |pool, indices| pool.restore_indices(background, indices),
        );
        if outcome.is_ok() {
            self.suspended = true;
        }
        outcome
    }

    fn suspend_one_chunk(
        &mut self,
        background: &Background,
        index: usize,
        quiet: &Quiet,
        stream: &Stream,
    ) -> SuspendStep {
        let Some(block) = self.chunks[index].block.clone() else {
            return SuspendStep::Skipped;
        };
        if self.chunks[index].suspended
            || !block.is_mapped()
            || self.chunks[index].state == ChunkState::Retired
        {
            return SuspendStep::Skipped;
        }
        let bytes = self.chunks[index].bytes;
        let address = self.address + self.chunks[index].offset;
        // Allocate pageable host memory rather than `PinnedBuffer::new` (`cuMemHostAlloc`) so
        // suspending a retiring epoch's graph pool never acquires the global CUDA `driver_gate`
        // or pins hundreds of MiB of OS pages mid-switchover.
        let mut saved = vec![0_u8; bytes];
        let copied = in_context(self.context.raw(), |driver| {
            // SAFETY: the chunk is mapped and idle; `saved` is a live writable host buffer of
            // length `bytes`, and `stream.synchronize()` completes the transfer before `saved` is
            // read or moved.
            driver.check(
                unsafe {
                    driver.memcpy_async(saved.as_mut_ptr() as u64, address, bytes, stream.handle())
                },
                "cuMemcpyAsync",
            )
        })
        .and_then(|()| stream.synchronize());
        if let Err(error) = copied {
            return SuspendStep::FailedStillMapped(error);
        }
        if let Err(error) = self.chunks[index].region.suspend(quiet) {
            return SuspendStep::FailedStillMapped(error);
        }
        // The trace holds a block as its holder's from its allocation until it is freed.
        if self.chunks[index].state == ChunkState::Live {
            crate::trace::remap(crate::trace::Range::Address(address));
        }
        // The block stays with the chunk: a buffer given out before the suspension still
        // holds it, and its address and contents are what the restore brings back. Only its
        // handle goes. Retain `saved` and mark the chunk suspended whenever unmapping
        // succeeded so rollback or a subsequent restore can recover its contents even if
        // `cuMemRelease` reported an error.
        let released = self.release_chunk(background, index);
        if block.is_mapped() {
            // The driver kept the storage mapped: the region is mapped again, as it is.
            let restored_region = self.chunks[index].region.restore();
            match released.and(restored_region) {
                Ok(()) => SuspendStep::Skipped,
                Err(error) => SuspendStep::FailedStillMapped(error),
            }
        } else {
            self.chunks[index].saved = Some(saved);
            self.chunks[index].suspended = true;
            match released {
                Ok(()) => SuspendStep::Suspended,
                Err(error) => SuspendStep::FailedAfterUnmap(error),
            }
        }
    }

    /// Maps new physical storage at every suspended chunk's address and copies its saved
    /// contents back; once every chunk is back, the permission map takes each
    /// chunk's region as mapped again. Restoring a pool with no suspended chunks does
    /// nothing.
    ///
    /// # Errors
    ///
    /// Fails when the driver cannot create or map a chunk, when a reservation
    /// refuses the chunk's new total, or when a copy fails — and then maps
    /// nothing: the chunks this call had already mapped are released again
    /// before the error is returned, so the pool ends exactly as suspended as
    /// it began and every chunk keeps its saved contents.
    pub(crate) fn restore(&mut self, background: &Background) -> Result<()> {
        if !self.is_suspended() {
            return Ok(());
        }
        let indices: Vec<usize> = (0..self.chunks.len())
            .filter(|&index| {
                self.chunks[index].suspended
                    || !self.chunks[index]
                        .block
                        .as_ref()
                        .is_some_and(|block| block.is_mapped())
            })
            .collect();
        self.restore_indices(background, &indices)?;
        self.suspended = false;
        Ok(())
    }

    /// Maps new physical storage at each chunk in `indices`, restores its saved host contents,
    /// clears its per-chunk suspended flag, and restores its region permission entry. On any
    /// error, releases every chunk mapped during this call so no half-restored chunks remain.
    fn restore_indices(&mut self, background: &Background, indices: &[usize]) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let stream = Stream::with_least_priority(self.device)?;
        let mut mapped: Vec<usize> = Vec::new();
        let mut failure: Option<Error> = None;
        for &index in indices {
            if !self.chunks[index].suspended
                && self.chunks[index]
                    .block
                    .as_ref()
                    .is_some_and(|block| block.is_mapped())
            {
                continue;
            }
            let (offset, bytes) = (self.chunks[index].offset, self.chunks[index].bytes);
            let existing = self.chunks[index].block.clone();
            let mapped_chunk = match self.map_chunk(background, offset, bytes) {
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
                }
                None => {
                    let handle = mapped_chunk.commit();
                    let leases = self.chunks[index].region.lease_guard();
                    self.chunks[index].block = Some(Arc::new(Block::new(
                        handle,
                        bytes,
                        self.handle_type,
                        self.context.clone(),
                        leases,
                    )));
                }
            }
            mapped.push(index);
            let Some(saved) = self.chunks[index].saved.as_ref() else {
                continue;
            };
            let address = self.address + offset;
            let copied = in_context(self.context.raw(), |driver| {
                // SAFETY: the chunk was mapped above; `saved` holds the chunk's saved host bytes
                // of length `bytes`, and `stream.synchronize()` completes the copy before `saved`
                // is dropped.
                driver.check(
                    unsafe {
                        driver.memcpy_async(address, saved.as_ptr() as u64, bytes, stream.handle())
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
                let mut restored = Ok(());
                for index in mapped {
                    // The contents are back on the device; the host copies are no longer needed.
                    self.chunks[index].saved = None;
                    self.chunks[index].suspended = false;
                    if self.chunks[index].state == ChunkState::Live {
                        let address = self.address + self.chunks[index].offset;
                        crate::trace::remap(crate::trace::Range::Address(address));
                    }
                    restored = restored.and(self.chunks[index].region.restore());
                }
                restored
            }
            Some(error) => {
                // A half-restored pool would reserve part of its storage, which a
                // standby's accounting must not have to reason about.
                for index in mapped {
                    let _ = self.release_chunk(background, index);
                }
                Err(error)
            }
        }
    }

    /// Releases the storage of the chunk at `index` and keeps the block: a
    /// buffer given out before may still hold it, and a pool that was rolled
    /// back out of a restore may be restored again into the same block.
    fn release_chunk(&mut self, background: &Background, index: usize) -> Result<()> {
        let Some(block) = self.chunks[index].block.clone() else {
            return Ok(());
        };
        let (offset, bytes) = (self.chunks[index].offset, self.chunks[index].bytes);
        self.unmap_block(background, offset, bytes, &block)?
    }

    /// Unmaps and releases the storage of `block`, mapped at `offset` for `bytes`, once the
    /// permission map granted it, and restates the pool's total to its budget.
    ///
    /// Returns the outer error when the driver refused the unmap, the block then being mapped
    /// as it was; and once it was unmapped, the inner result of the handle's release and the
    /// budget's restatement.
    fn unmap_block(
        &self,
        background: &Background,
        offset: u64,
        bytes: usize,
        block: &Block,
    ) -> Result<Result<()>> {
        if !block.is_mapped() {
            return Ok(Ok(()));
        }
        let address = self.address + offset;
        let raw = block.raw();
        let (unmapped, released) = in_context(self.context.raw(), |driver| {
            let unmapped = {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                driver.check(
                    // SAFETY: the chunk was mapped by this pool and nothing
                    // addresses it while the pool is suspended.
                    unsafe { driver.mem_unmap(&gate, address, bytes) },
                    "cuMemUnmap",
                )
            };
            if unmapped.is_err() {
                return Ok((unmapped, Ok(())));
            }
            let released =
                release_pool_handle_accounted(background, self.context.state(), bytes, || {
                    let gate = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                    driver.check(
                        // SAFETY: the handle is this pool's reference.
                        unsafe { driver.mem_release(&gate, raw) },
                        "cuMemRelease",
                    )
                });
            Ok((Ok(()), released))
        })?;
        unmapped?;
        // Always clear the block's mapped state and update the budget once `cuMemUnmap`
        // succeeded, even if `cuMemRelease` failed, so `Drop` never double-unmaps it.
        block.unmap();
        let restated = self.reserve_total();
        Ok(released.and(restated))
    }
}

/// Executes a `cuMemCreate` closure while holding `state`'s device window lock and increments
/// `state.created_bytes()` atomically on success so NVML window sampling never observes an
/// uncounted pool chunk handle.
fn create_pool_handle_accounted<F>(
    background: &Background,
    state: &DeviceState,
    bytes: usize,
    create: F,
) -> Result<u64>
where
    F: FnOnce() -> Result<u64>,
{
    let _window = crate::memory::private::lock_device_window_entry(background, state.private());
    let handle = create()?;
    state.add_created_bytes(bytes);
    Ok(handle)
}

/// Executes a `cuMemRelease` closure while holding `state`'s device window lock and decrements
/// `state.created_bytes()` atomically on success so NVML window sampling never observes an
/// already-decremented counter before the driver releases the physical handle.
fn release_pool_handle_accounted<F>(
    background: &Background,
    state: &DeviceState,
    bytes: usize,
    release: F,
) -> Result<()>
where
    F: FnOnce() -> Result<()>,
{
    let _window = crate::memory::private::lock_device_window_entry(background, state.private());
    release()?;
    state.sub_created_bytes(bytes);
    Ok(())
}

/// Executes a `cuMemRelease` closure on the `cuda-reclaim` worker thread and decrements
/// `state.created_bytes()` atomically on success without acquiring `lock_device_window_entry`.
///
/// `MeasuredWindow` holds `lock_device_window(device)` while synchronously calling
/// `reclaim::flush()` to drain `cuda-reclaim`; taking the device window lock inside a deferred
/// reclaim callback would form an ABBA deadlock. Because every `MeasuredWindow` flushes
/// `cuda-reclaim` before sampling NVML, updating `created_bytes` immediately after `cuMemRelease`
/// keeps NVML and `created_bytes` exact without window-lock contention.
fn release_pool_handle_deferred<F>(state: &DeviceState, bytes: usize, release: F) -> Result<()>
where
    F: FnOnce() -> Result<()>,
{
    release()?;
    state.sub_created_bytes(bytes);
    Ok(())
}

/// Uncommitted mapped chunk of a [`VirtualPool`].
///
/// Dropping it before [`Self::commit`] unmaps the virtual range (if mapped), releases its
/// [`OwnedAllocationHandle`], and restores the pool's budget reservation so partial failures
/// leak neither physical storage nor quota.
struct MappedChunk<'a> {
    pool: &'a VirtualPool,
    /// The capability of the mapping thread, with which a rollback unmaps and releases.
    background: &'a Background,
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
        let background = self.background;
        if self.mapped {
            let address = self.pool.address + self.offset;
            let bytes = self.bytes;
            let gate = crate::driver_gate::enter_driver_op(background, "pool_rollback_unmap");
            let _ = in_context(self.pool.context.raw(), |driver| {
                // SAFETY: `address` was mapped by this guard for `bytes` and never exposed.
                let _ = unsafe { driver.mem_unmap(&gate, address, bytes) };
                Ok(())
            });
        }
        if let Some(owned) = self.handle.take() {
            let raw = owned.into_raw();
            let bytes = self.bytes;
            if raw != 0
                && !reclaim::discarding()
                && let Ok(driver) = crate::driver::driver()
            {
                let _ = release_pool_handle_accounted(
                    background,
                    self.pool.context.state(),
                    bytes,
                    || {
                        let gate = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                        // SAFETY: this rollback guard owns one `cuMemRelease` reference exclusively,
                        // and `cuMemRelease` requires no current context.
                        driver.check(unsafe { driver.mem_release(&gate, raw) }, "cuMemRelease")
                    },
                );
            }
        }
        if self.quota_reserved {
            // The guard drops on the path of the failure it returns. A budget that refuses the
            // lower total keeps counting the storage that was never mapped: it over-counts, and
            // nothing is released early.
            let _ = self.pool.reserve_total();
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
        // Every lease of a block holds a share of the pool's owner (`Lender::keeping`), so the
        // pool drops only once no lease of any block is held: each block's region is retired and
        // unmapped as a dropped owner's. A block the permission map refuses stays mapped, and so
        // does the reservation that holds it: a refusal leaks the storage, never unmaps it early.
        let mut mapped: Vec<(u64, usize, u64)> = Vec::new();
        let mut kept = 0;
        for chunk in std::mem::take(&mut self.chunks) {
            let block = crate::trace::Range::Address(address + chunk.offset);
            if let Err((region, _)) = chunk.region.retire_and_unmap() {
                region.leak();
                kept += 1;
                continue;
            }
            // The memory trace states every block the pool gave out unmapped when the pool drops.
            crate::trace::release(block);
            crate::trace::unmap_dropped(block);
            if let Some(storage) = chunk.block.as_ref().filter(|storage| storage.is_mapped()) {
                mapped.push((address + chunk.offset, chunk.bytes, storage.raw()));
            }
        }
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            let result = in_context(context.raw(), |driver| {
                let mut result = Ok(());
                for (chunk, bytes, handle) in mapped {
                    if reclaim::discarding() {
                        return result;
                    }
                    let unmap_status = {
                        let gate = crate::driver_gate::enter_driver_op(background, "cuMemUnmap");
                        // SAFETY: each chunk was mapped by this pool, and the permission map
                        // granted its unmap.
                        unsafe { driver.mem_unmap(&gate, chunk, bytes) }
                    };
                    result = result.and(driver.check(unmap_status, "cuMemUnmap"));
                    if reclaim::discarding() {
                        return result;
                    }
                    let released = release_pool_handle_deferred(context.state(), bytes, || {
                        let gate = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                        // SAFETY: each handle is this pool's reference.
                        driver.check(unsafe { driver.mem_release(&gate, handle) }, "cuMemRelease")
                    });
                    result = result.and(released);
                }
                if kept > 0 {
                    return result.and(Err(Error::invalid(format!(
                        "{kept} blocks of a dropped pool on {device} stay mapped: the region \
                         permission map refused their unmap"
                    ))));
                }
                let gate = crate::driver_gate::enter_driver_op(background, "pool_address_free");
                // SAFETY: the range was reserved by this pool, and no block is mapped in it.
                let status = unsafe { driver.mem_address_free(&gate, address, reserved) };
                result.and(driver.check(status, "cuMemAddressFree"))
            });
            // The pool's storage is gone, so the device's budget stops counting it.
            let restated = match release {
                Some((kind, budget)) => budget.reserve(device, kind, 0),
                None => Ok(()),
            };
            result.and(restated)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{ChunkState, SuspendStep, run_suspend_with_rollback};
    use crate::{Error, Result};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TestChunk {
        offset: u64,
        bytes: usize,
        mapped: bool,
        saved: bool,
        suspended: bool,
        state: ChunkState,
    }

    struct TestPool {
        address: u64,
        suspended: bool,
        chunks: Vec<TestChunk>,
    }

    impl TestPool {
        fn new(chunks: Vec<TestChunk>) -> Self {
            Self {
                address: 0x1000_0000,
                suspended: false,
                chunks,
            }
        }

        fn is_suspended(&self) -> bool {
            self.suspended || self.chunks.iter().any(|chunk| chunk.suspended)
        }

        fn allocate_reusable(&mut self, bytes: usize) -> Result<u64> {
            if self.is_suspended() {
                return Err(Error::invalid("a suspended pool gives out no storage"));
            }
            let Some(index) = self.chunks.iter().position(|chunk| {
                chunk.state.is_reusable()
                    && !chunk.suspended
                    && chunk.mapped
                    && chunk.bytes == bytes
            }) else {
                return Err(Error::invalid("no reusable mapped chunk"));
            };
            self.chunks[index].state = ChunkState::Live;
            Ok(self.address + self.chunks[index].offset)
        }

        fn suspend(
            &mut self,
            mut unmap_chunk: impl FnMut(usize) -> Result<()>,
            remap_chunk: impl FnMut(usize) -> Result<()>,
        ) -> Result<()> {
            if self.suspended {
                return Ok(());
            }
            let count = self.chunks.len();
            let outcome = run_suspend_with_rollback(
                self,
                count,
                |pool, index| {
                    if pool.chunks[index].suspended
                        || !pool.chunks[index].mapped
                        || pool.chunks[index].state == ChunkState::Retired
                    {
                        return SuspendStep::Skipped;
                    }
                    match unmap_chunk(index) {
                        Ok(()) => {
                            pool.chunks[index].mapped = false;
                            pool.chunks[index].saved = true;
                            pool.chunks[index].suspended = true;
                            SuspendStep::Suspended
                        }
                        Err(error) => SuspendStep::FailedStillMapped(error),
                    }
                },
                |pool, suspended_now| pool.restore_indices(suspended_now, remap_chunk),
            );
            if outcome.is_ok() {
                self.suspended = true;
            }
            outcome
        }

        fn restore(&mut self, remap_chunk: impl FnMut(usize) -> Result<()>) -> Result<()> {
            if !self.is_suspended() {
                return Ok(());
            }
            let indices: Vec<usize> = (0..self.chunks.len())
                .filter(|&i| self.chunks[i].suspended || !self.chunks[i].mapped)
                .collect();
            self.restore_indices(&indices, remap_chunk)?;
            self.suspended = false;
            Ok(())
        }

        fn restore_indices(
            &mut self,
            indices: &[usize],
            mut remap_chunk: impl FnMut(usize) -> Result<()>,
        ) -> Result<()> {
            let mut mapped = Vec::new();
            let mut failure = None;
            for &index in indices {
                if !self.chunks[index].suspended && self.chunks[index].mapped {
                    continue;
                }
                match remap_chunk(index) {
                    Ok(()) => {
                        self.chunks[index].mapped = true;
                        mapped.push(index);
                    }
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            match failure {
                None => {
                    for index in mapped {
                        self.chunks[index].saved = false;
                        self.chunks[index].suspended = false;
                    }
                    Ok(())
                }
                Some(error) => {
                    for index in mapped {
                        self.chunks[index].mapped = false;
                    }
                    Err(error)
                }
            }
        }
    }

    #[test]
    fn retired_chunk_state_cannot_transition_back_to_free_or_reusable() {
        assert_eq!(ChunkState::Live.free(), ChunkState::Free);
        assert!(ChunkState::Free.is_reusable());
        assert!(!ChunkState::Live.is_reusable());
        assert_eq!(ChunkState::Retired.free(), ChunkState::Retired);
        assert!(!ChunkState::Retired.is_reusable());
    }

    #[test]
    fn partial_suspend_rolls_back_already_suspended_chunks_and_keeps_every_chunk_mapped() {
        let mut pool = TestPool::new(vec![
            TestChunk {
                offset: 0,
                bytes: 2048,
                mapped: true,
                saved: false,
                suspended: false,
                state: ChunkState::Free,
            },
            TestChunk {
                offset: 2048,
                bytes: 2048,
                mapped: true,
                saved: false,
                suspended: false,
                state: ChunkState::Live,
            },
        ]);

        let mut rolled_back = Vec::new();
        let err = pool
            .suspend(
                |idx| {
                    if idx == 1 {
                        Err(Error::invalid("simulated mid-suspend failure on chunk 1"))
                    } else {
                        Ok(())
                    }
                },
                |idx| {
                    rolled_back.push(idx);
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("chunk 1"));
        assert_eq!(rolled_back, vec![0]);
        assert!(!pool.is_suspended());
        assert!(
            pool.chunks
                .iter()
                .all(|c| c.mapped && !c.suspended && !c.saved)
        );

        assert_eq!(pool.allocate_reusable(2048).unwrap(), 0x1000_0000);
    }

    #[test]
    fn partial_suspend_with_failed_rollback_marks_unmapped_chunk_suspended_and_blocks_allocation() {
        let mut pool = TestPool::new(vec![
            TestChunk {
                offset: 0,
                bytes: 2048,
                mapped: true,
                saved: false,
                suspended: false,
                state: ChunkState::Free,
            },
            TestChunk {
                offset: 2048,
                bytes: 2048,
                mapped: true,
                saved: false,
                suspended: false,
                state: ChunkState::Live,
            },
        ]);

        let err = pool
            .suspend(
                |idx| {
                    if idx == 1 {
                        Err(Error::invalid("chunk 1 suspend failed"))
                    } else {
                        Ok(())
                    }
                },
                |_| Err(Error::invalid("chunk 0 rollback remap failed")),
            )
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("rolling back 1 suspended chunk(s) failed")
        );

        // Chunk 0 remains unmapped and marked suspended, so pool refuses to hand out its address
        // even though pool-wide `suspended` never flipped to true.
        assert!(!pool.chunks[0].mapped);
        assert!(pool.chunks[0].suspended);
        assert!(pool.chunks[0].saved);
        assert!(pool.chunks[1].mapped);
        assert!(!pool.chunks[1].suspended);
        assert!(pool.is_suspended());
        assert!(pool.allocate_reusable(2048).is_err());

        // Subsequent `restore` sees the per-chunk suspended flag and recovers chunk 0.
        let mut restored = Vec::new();
        pool.restore(|idx| {
            restored.push(idx);
            Ok(())
        })
        .unwrap();
        assert_eq!(restored, vec![0]);
        assert!(!pool.is_suspended());
        assert!(
            pool.chunks
                .iter()
                .all(|c| c.mapped && !c.suspended && !c.saved)
        );
        assert_eq!(pool.allocate_reusable(2048).unwrap(), 0x1000_0000);
    }

    #[test]
    fn pool_handle_accounting_tracks_created_bytes_and_skips_failed_calls() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use super::{create_pool_handle_accounted, release_pool_handle_accounted};

            let scope = crate::context::TestDeviceScope::new();
            let _entered = scope.enter();
            let device = crate::DeviceId(0);
            let state = crate::context::device_state(device);
            assert_eq!(crate::created_bytes(device), 0);

            // Failed create must not advance `created_bytes`.
            assert!(
                create_pool_handle_accounted(background, &state, 4 << 20, || Err(Error::invalid(
                    "create failed"
                )))
                .is_err()
            );
            assert_eq!(crate::created_bytes(device), 0);

            // Successful creates accumulate exact physical chunk bytes.
            assert_eq!(
                create_pool_handle_accounted(background, &state, 200 << 20, || Ok(11)).unwrap(),
                11
            );
            assert_eq!(
                create_pool_handle_accounted(background, &state, 100 << 20, || Ok(22)).unwrap(),
                22
            );
            assert_eq!(crate::created_bytes(device), 300 << 20);

            // Failed release must keep counting the unreleased physical handle.
            assert!(
                release_pool_handle_accounted(background, &state, 100 << 20, || Err(
                    Error::invalid("release failed")
                ))
                .is_err()
            );
            assert_eq!(crate::created_bytes(device), 300 << 20);

            // Successful releases return `created_bytes` to zero.
            release_pool_handle_accounted(background, &state, 100 << 20, || Ok(())).unwrap();
            assert_eq!(crate::created_bytes(device), 200 << 20);
            release_pool_handle_accounted(background, &state, 200 << 20, || Ok(())).unwrap();
            assert_eq!(crate::created_bytes(device), 0);
        })
    }

    #[test]
    fn deferred_pool_release_under_reclaim_flush_never_deadlocks_with_device_window() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::mpsc;
            use std::time::Duration;

            use super::{create_pool_handle_accounted, release_pool_handle_deferred};

            let scope = crate::context::TestDeviceScope::new();
            let _entered = scope.enter();
            let device = crate::DeviceId(0);
            let state = crate::context::device_state(device);

            create_pool_handle_accounted(background, &state, 64 << 20, || Ok(99)).unwrap();
            assert_eq!(crate::created_bytes(device), 64 << 20);

            // Queue a deferred pool handle release onto the process-wide `cuda-reclaim` thread,
            // matching `VirtualPool::drop`, then hold `lock_device_window(device)` while calling
            // `reclaim::flush()` (matching `MeasuredWindow::enter` / `settle`). Must complete without
            // ABBA deadlock and decrement `created_bytes` back to zero.
            let deferred_state = std::sync::Arc::clone(&state);
            crate::reclaim::defer(move |_background| {
                release_pool_handle_deferred(&deferred_state, 64 << 20, || Ok(()))
            });

            let (done_tx, done_rx) = mpsc::channel();
            let scope_for_thread = scope.clone();
            let handle = crate::background::spawn_immediate(move |background| {
                let _entered = scope_for_thread.enter();
                let _window = crate::memory::private::lock_device_window(background, device);
                crate::reclaim::flush(background).unwrap();
                let _ = done_tx.send(());
            });
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("reclaim::flush() under lock_device_window must not deadlock");
            handle.join().unwrap();
            assert_eq!(crate::created_bytes(device), 0);
        })
    }
}

//! Resident coarse-grained physical slab pool, per-epoch byte accounting, and same-layout shared
//! arena registry.
//!
//! A resident `hlse engine` process pre-allocates physical VMM slabs once at cold start
//! (`clamp(total_hbm / 512, 32 MiB, 256 MiB)` aligned to the device's VMM allocation granularity,
//! plus optional granularity-aligned segment size buckets) and recycles them across logical epoch
//! slots via [`SlabPool`]:
//!
//! - Same-layout coexisting epochs share immutable arenas (`(ro_va, rw_va)`) directly by `Arc`
//!   through [`SharedArenaView`], issuing zero VMM operations.
//! - Cross-layout epochs acquire physical slabs from the free list and remap them into their own
//!   virtual ranges at `offset = 0` without calling `cuMemCreate` or `cuMemRelease`.
//! - When an epoch slot retires, dropping its [`SlabLease`] returns every slab to the free list in
//!   `O(k)` memory operations (`< 1 ms`) and deducts the exact byte count from the epoch's ledger.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::memory::vmm::PhysicalAllocation;
use crate::{DeviceId, Error, Result, lock};

/// Minimum adaptive physical slab size (16 MiB).
pub const MIN_SLAB_BYTES: usize = 16 << 20;

/// Maximum adaptive physical slab size (128 MiB).
pub const MAX_SLAB_BYTES: usize = 128 << 20;

/// Target divisor of total device memory used to size each coarse slab (`total_hbm / 1536`).
pub const SLAB_HBM_DIVISOR: u64 = 1536;

/// Unique identifier of one logical epoch slot hosted inside a resident engine process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EpochId(pub u64);

/// Unique identifier of one resident physical slab owned by a [`SlabPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlabId(pub u64);

/// Computes the adaptive coarse physical slab size for a device with `total_hbm_bytes` and VMM
/// allocation granularity `granularity`:
/// `clamp(total_hbm_bytes / 1536, 16 MiB, 128 MiB)` rounded up to a power-of-two multiple of
/// `granularity` (yielding `128 MiB` on 180–192 GiB GB200, `64 MiB` on 80 GiB H100, and `16 MiB`
/// on 24 GiB GPUs with 2 MiB VMM granularity).
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] when `granularity == 0` or rounding overflows `usize`.
pub fn adaptive_slab_bytes(total_hbm_bytes: u64, granularity: usize) -> Result<usize> {
    if granularity == 0 {
        return Err(Error::invalid("slab VMM granularity must be positive"));
    }
    let scaled = total_hbm_bytes / SLAB_HBM_DIVISOR;
    let clamped = scaled.clamp(MIN_SLAB_BYTES as u64, MAX_SLAB_BYTES as u64);
    if granularity >= MAX_SLAB_BYTES {
        return Ok(granularity);
    }
    let granules = clamped.div_ceil(granularity as u64).max(1);
    let pow2_granules = granules
        .checked_next_power_of_two()
        .ok_or_else(|| Error::invalid("adaptive slab granule count overflows"))?;
    let pow2_granules = usize::try_from(pow2_granules)
        .map_err(|_| Error::invalid("adaptive slab granule count exceeds address space"))?;
    let aligned = pow2_granules.checked_mul(granularity).ok_or_else(|| {
        Error::invalid("adaptive slab size overflows after granularity alignment")
    })?;
    Ok(aligned.min(MAX_SLAB_BYTES))
}

/// One physical memory slab owned by the resident runtime and recycled across epochs without
/// recreating or releasing physical allocations on hot updates.
pub trait PhysicalSlab: Send + Sync {
    /// Pool-unique slab identifier.
    fn id(&self) -> SlabId;

    /// Device on which this slab's physical pages reside.
    fn device(&self) -> DeviceId;

    /// Exact byte capacity of this physical slab.
    fn bytes(&self) -> usize;

    /// Raw driver allocation handle when the backend supports VMM remapping
    /// (`CUmemGenericAllocationHandle` on CUDA).
    fn raw_handle(&self) -> Option<u64> {
        None
    }

    /// Shared handle to the underlying CUDA [`PhysicalAllocation`] when backed by CUDA VMM,
    /// allowing zero-allocation mapping via [`crate::DualMapping::map_allocation_segment`].
    fn physical_allocation(&self) -> Option<Arc<PhysicalAllocation>> {
        None
    }

    /// Exports a POSIX file descriptor for cross-process sharing (Storage Server retention or
    /// cross-binary fallback), if supported by the backend.
    fn export_descriptor(&self) -> Result<Option<OwnedFd>> {
        Ok(None)
    }

    /// 64-byte MNNVL fabric handle exported at slab creation, when the device supports fabric
    /// sharing.
    fn fabric_handle(&self) -> Option<[u8; 64]> {
        None
    }
}

/// Backend physical-slab creator invoked by [`ManagedSlabPool`] only on cold-start preallocation
/// or when the free list cannot satisfy a demand.
pub trait SlabAllocator: Send + Sync {
    /// Allocates one new physical slab of `bytes` on `device`.
    fn allocate_slab(
        &self,
        id: SlabId,
        device: DeviceId,
        bytes: usize,
    ) -> Result<Arc<dyn PhysicalSlab>>;

    /// Minimum VMM allocation granularity on `device`, in bytes.
    fn granularity(&self, device: DeviceId) -> Result<usize>;

    /// Total physical memory capacity of `device`, in bytes.
    fn total_memory(&self, device: DeviceId) -> Result<u64>;
}

/// Logical key identifying a layout-compatible arena (such as same-layout `kv_ro`) that
/// coexisting epochs in one resident engine share by `Arc` without VMM remapping.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SharedArenaKey {
    pub device: DeviceId,
    pub region_name: String,
    pub layout_fingerprint: u64,
}

impl SharedArenaKey {
    pub fn new(device: DeviceId, region_name: impl Into<String>, layout_fingerprint: u64) -> Self {
        Self {
            device,
            region_name: region_name.into(),
            layout_fingerprint,
        }
    }
}

/// Shared virtual address view of an arena held by `Arc` across same-layout epochs in one
/// resident engine process.
pub struct SharedArenaView {
    key: SharedArenaKey,
    ro_va: u64,
    rw_va: Option<u64>,
    bytes: usize,
    owner: Arc<dyn Any + Send + Sync>,
}

impl SharedArenaView {
    /// Creates a shared arena view keeping `owner` alive while any participating epoch holds it.
    pub fn new<T: Any + Send + Sync>(
        key: SharedArenaKey,
        ro_va: u64,
        rw_va: Option<u64>,
        bytes: usize,
        owner: Arc<T>,
    ) -> Self {
        Self {
            key,
            ro_va,
            rw_va,
            bytes,
            owner,
        }
    }

    pub fn key(&self) -> &SharedArenaKey {
        &self.key
    }

    /// Kernel-facing read-only virtual base address.
    pub const fn ro_va(&self) -> u64 {
        self.ro_va
    }

    /// Base-private writable alias base address, when backed by a dual mapping.
    pub const fn rw_va(&self) -> Option<u64> {
        self.rw_va
    }

    /// Reserved byte length covered by this arena view.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Shared type-erased owner reference (`Arc<dyn Any + Send + Sync>`).
    pub fn owner(&self) -> &Arc<dyn Any + Send + Sync> {
        &self.owner
    }

    /// Downcasts the backing owner kept alive by this view.
    pub fn owner_as<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.owner.downcast_ref::<T>()
    }
}

impl std::fmt::Debug for SharedArenaView {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SharedArenaView")
            .field("key", &self.key)
            .field("ro_va", &format_args!("{:#x}", self.ro_va))
            .field("rw_va", &self.rw_va.map(|va| format!("{va:#x}")))
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// Per-device occupancy and reuse counters reported by [`SlabPool::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabDeviceStats {
    /// Default adaptive coarse slab size on this device.
    pub slab_bytes: usize,
    /// Total resident physical slabs across all size buckets on this device.
    pub total_slabs: usize,
    /// Free resident slabs currently parked in the pool's free lists.
    pub free_slabs: usize,
    /// Slabs currently leased to active epochs.
    pub leased_slabs: usize,
    /// Exact total physical bytes currently resident in this device's slab pool.
    pub total_physical_bytes: u64,
    /// Exact free physical bytes currently parked in the pool's free lists.
    pub free_bytes: u64,
    /// Exact leased physical bytes currently assigned to active epochs (`total - free`).
    pub leased_bytes: u64,
    /// Cumulative number of backend `allocate_slab` (`cuMemCreate`) calls made on this device.
    pub driver_allocs: u64,
    /// Cumulative number of backend slab releases (`cuMemRelease`) performed on shutdown.
    pub driver_releases: u64,
    /// Cumulative number of slab acquisitions served from the free list with zero driver calls.
    pub reuse_hits: u64,
}

/// Resident physical slab pool and shared same-layout arena registry.
pub trait SlabPool: Send + Sync {
    /// Default adaptive coarse slab size in bytes configured for `device`.
    fn slab_bytes(&self, device: DeviceId) -> Result<usize>;

    /// Pre-allocates enough default-sized coarse slabs on `device` to cover at least
    /// `target_bytes`, returning how many new slabs were created.
    fn preallocate(&self, device: DeviceId, target_bytes: usize) -> Result<usize>;

    /// Pre-allocates enough slabs of exact granularity-aligned size `slab_bytes` on `device` so
    /// the bucket holds at least `target_slabs` slabs, returning how many new slabs were created.
    fn preallocate_sized(
        &self,
        device: DeviceId,
        slab_bytes: usize,
        target_slabs: usize,
    ) -> Result<usize>;

    /// Acquires enough default-sized coarse slabs on `device` for `epoch` to cover at least
    /// `min_bytes`.
    fn acquire(&self, epoch: EpochId, device: DeviceId, min_bytes: usize) -> Result<SlabLease>;

    /// Acquires exactly `count` default-sized coarse slabs on `device` for `epoch`.
    fn acquire_slabs(&self, epoch: EpochId, device: DeviceId, count: usize) -> Result<SlabLease>;

    /// Acquires exactly `count` slabs of exact granularity-aligned size `slab_bytes` on `device`
    /// for `epoch` (satisfying CUDA `cuMemMap`'s `offset == 0` whole-handle contract for any
    /// segment size such as 2/4/8/16/32/256 MiB with zero `cuMemCreate`/`cuMemRelease` on reuse).
    fn acquire_sized(
        &self,
        epoch: EpochId,
        device: DeviceId,
        slab_bytes: usize,
        count: usize,
    ) -> Result<SlabLease>;

    /// Exact physical slab bytes currently leased to `epoch` on `device`.
    fn epoch_bytes(&self, epoch: EpochId, device: DeviceId) -> u64;

    /// Exact physical slab bytes currently leased to `epoch` across all devices.
    fn epoch_total_bytes(&self, epoch: EpochId) -> u64;

    /// Looks up a shared same-layout arena by `key` and attaches `epoch` to it if present.
    fn get_shared_arena(
        &self,
        epoch: EpochId,
        key: &SharedArenaKey,
    ) -> Option<Arc<SharedArenaView>>;

    /// Registers `view` under its key and attaches `epoch`, returning the canonical shared view
    /// (deduplicating if another epoch registered the same key concurrently).
    fn insert_shared_arena(&self, epoch: EpochId, view: SharedArenaView) -> Arc<SharedArenaView>;

    /// Detaches `epoch` from `key`, evicting the registry entry when no epoch remains attached.
    /// Returns the number of epochs still attached after this call.
    fn detach_shared_arena(&self, epoch: EpochId, key: &SharedArenaKey) -> usize;

    /// Detaches `epoch` from every shared arena it participates in (called during slot teardown).
    fn detach_epoch(&self, epoch: EpochId);

    /// Number of active epochs currently attached to `key`.
    fn shared_arena_epochs(&self, key: &SharedArenaKey) -> usize;

    /// Snapshot of occupancy and allocation/reuse counters for `device`.
    fn stats(&self, device: DeviceId) -> SlabDeviceStats;

    /// Releases all free slabs and shared-arena entries on final runtime shutdown.
    fn clear(&self);
}

impl dyn SlabPool + '_ {
    /// Looks up `key` for `epoch`, creating and registering the shared arena view via `make`
    /// outside the pool lock on a miss.
    pub fn attach_shared_arena<F>(
        &self,
        epoch: EpochId,
        key: SharedArenaKey,
        make: F,
    ) -> Result<Arc<SharedArenaView>>
    where
        F: FnOnce() -> Result<SharedArenaView>,
    {
        if let Some(existing) = self.get_shared_arena(epoch, &key) {
            return Ok(existing);
        }
        let created = make()?;
        Ok(self.insert_shared_arena(epoch, created))
    }
}

/// One exact-size recycling bucket on a single device.
struct SizeBucket {
    total_slabs: usize,
    free: Vec<Arc<dyn PhysicalSlab>>,
}

impl SizeBucket {
    const fn new() -> Self {
        Self {
            total_slabs: 0,
            free: Vec::new(),
        }
    }
}

/// Internal per-device pool state protected by [`ManagedSlabPoolInner::state`].
struct DevicePoolState {
    granularity: usize,
    default_slab_bytes: usize,
    buckets: BTreeMap<usize, SizeBucket>,
    driver_allocs: u64,
    driver_releases: u64,
    reuse_hits: u64,
}

impl DevicePoolState {
    fn new(granularity: usize, default_slab_bytes: usize) -> Self {
        Self {
            granularity,
            default_slab_bytes,
            buckets: BTreeMap::new(),
            driver_allocs: 0,
            driver_releases: 0,
            reuse_hits: 0,
        }
    }

    fn snapshot(&self) -> SlabDeviceStats {
        let mut total_slabs = 0usize;
        let mut free_slabs = 0usize;
        let mut total_physical_bytes = 0u64;
        let mut free_bytes = 0u64;
        for (&bucket_bytes, bucket) in &self.buckets {
            let bucket_free = bucket.free.len();
            total_slabs += bucket.total_slabs;
            free_slabs += bucket_free;
            total_physical_bytes = total_physical_bytes
                .saturating_add((bucket.total_slabs as u64).saturating_mul(bucket_bytes as u64));
            free_bytes =
                free_bytes.saturating_add((bucket_free as u64).saturating_mul(bucket_bytes as u64));
        }
        let leased_slabs = total_slabs.saturating_sub(free_slabs);
        let leased_bytes = total_physical_bytes.saturating_sub(free_bytes);
        SlabDeviceStats {
            slab_bytes: self.default_slab_bytes,
            total_slabs,
            free_slabs,
            leased_slabs,
            total_physical_bytes,
            free_bytes,
            leased_bytes,
            driver_allocs: self.driver_allocs,
            driver_releases: self.driver_releases,
            reuse_hits: self.reuse_hits,
        }
    }
}

struct SharedArenaEntry {
    view: Arc<SharedArenaView>,
    epochs: BTreeSet<EpochId>,
}

struct SlabPoolState {
    devices: BTreeMap<DeviceId, DevicePoolState>,
    epoch_bytes: BTreeMap<(EpochId, DeviceId), u64>,
    shared_arenas: BTreeMap<SharedArenaKey, SharedArenaEntry>,
}

/// Shared state held by [`ManagedSlabPool`] and weakly referenced by [`SlabLease`] so dropping a
/// lease returns its slabs to their size buckets without calling the backend driver.
struct ManagedSlabPoolInner {
    allocator: Arc<dyn SlabAllocator>,
    slab_bytes_override: Option<usize>,
    next_slab_id: AtomicU64,
    state: Mutex<SlabPoolState>,
}

impl ManagedSlabPoolInner {
    fn resolve_device_params(&self, device: DeviceId) -> Result<(usize, usize)> {
        {
            let state = lock(&self.state);
            if let Some(pool) = state.devices.get(&device) {
                return Ok((pool.granularity, pool.default_slab_bytes));
            }
        }
        let granularity = self.allocator.granularity(device)?;
        if granularity == 0 {
            return Err(Error::invalid(format!(
                "{device} reported zero VMM granularity"
            )));
        }
        let default_slab_bytes = match self.slab_bytes_override {
            Some(override_bytes) => {
                if override_bytes == 0 || !override_bytes.is_multiple_of(granularity) {
                    return Err(Error::invalid(format!(
                        "configured slab size {override_bytes} is not a positive multiple of the \
                         {granularity}-byte granularity on {device}"
                    )));
                }
                override_bytes
            }
            None => {
                let total = self.allocator.total_memory(device)?;
                adaptive_slab_bytes(total, granularity)?
            }
        };
        let mut state = lock(&self.state);
        let entry = state
            .devices
            .entry(device)
            .or_insert_with(|| DevicePoolState::new(granularity, default_slab_bytes));
        Ok((entry.granularity, entry.default_slab_bytes))
    }

    fn return_slabs(&self, epoch: EpochId, device: DeviceId, slabs: Vec<Arc<dyn PhysicalSlab>>) {
        if slabs.is_empty() {
            return;
        }
        let returned_bytes: u64 = slabs.iter().map(|slab| slab.bytes() as u64).sum();
        let mut state = lock(&self.state);
        if let Some(bytes) = state.epoch_bytes.get_mut(&(epoch, device)) {
            *bytes = bytes.saturating_sub(returned_bytes);
            if *bytes == 0 {
                state.epoch_bytes.remove(&(epoch, device));
            }
        }
        if let Some(pool) = state.devices.get_mut(&device) {
            for slab in slabs {
                let size = slab.bytes();
                // LIFO push keeps the most recently active physical slabs warm for the next epoch.
                pool.buckets
                    .entry(size)
                    .or_insert_with(SizeBucket::new)
                    .free
                    .push(slab);
            }
        }
    }
}

/// RAII lease of physical slabs assigned to one [`EpochId`] on one [`DeviceId`].
///
/// Dropping this lease returns every held slab to the [`SlabPool`] free list with zero driver
/// deallocation calls and deducts the leased bytes from the epoch's ledger.
pub struct SlabLease {
    epoch: EpochId,
    device: DeviceId,
    slabs: Vec<Arc<dyn PhysicalSlab>>,
    pool: Weak<ManagedSlabPoolInner>,
}

impl SlabLease {
    pub const fn epoch(&self) -> EpochId {
        self.epoch
    }

    pub const fn device(&self) -> DeviceId {
        self.device
    }

    pub fn slabs(&self) -> &[Arc<dyn PhysicalSlab>] {
        &self.slabs
    }

    pub fn len(&self) -> usize {
        self.slabs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    pub fn total_bytes(&self) -> u64 {
        self.slabs.iter().map(|slab| slab.bytes() as u64).sum()
    }

    /// Returns up to `return_count` trailing slabs to the pool's free list immediately (used when
    /// an epoch shrinks its KV tail during a cross-layout switch), returning the freed byte count.
    pub fn split_tail(&mut self, return_count: usize) -> u64 {
        let count = return_count.min(self.slabs.len());
        if count == 0 {
            return 0;
        }
        let split_at = self.slabs.len() - count;
        let tail = self.slabs.split_off(split_at);
        let freed_bytes: u64 = tail.iter().map(|slab| slab.bytes() as u64).sum();
        if let Some(pool) = self.pool.upgrade() {
            pool.return_slabs(self.epoch, self.device, tail);
        }
        freed_bytes
    }

    /// Explicitly returns every slab in this lease to the pool's free list.
    pub fn release(self) {
        drop(self);
    }
}

impl Drop for SlabLease {
    fn drop(&mut self) {
        let slabs = std::mem::take(&mut self.slabs);
        if slabs.is_empty() {
            return;
        }
        if let Some(pool) = self.pool.upgrade() {
            pool.return_slabs(self.epoch, self.device, slabs);
        }
    }
}

impl std::fmt::Debug for SlabLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SlabLease")
            .field("epoch", &self.epoch)
            .field("device", &self.device)
            .field("slabs", &self.slabs.len())
            .field("total_bytes", &self.total_bytes())
            .finish()
    }
}

/// Concrete [`SlabPool`] managing resident physical slabs over any [`SlabAllocator`].
pub struct ManagedSlabPool {
    inner: Arc<ManagedSlabPoolInner>,
}

impl ManagedSlabPool {
    /// Creates an empty slab pool backed by `allocator`, optionally overriding the default
    /// adaptive slab size with `slab_bytes_override`.
    pub fn new(allocator: Arc<dyn SlabAllocator>, slab_bytes_override: Option<usize>) -> Self {
        Self {
            inner: Arc::new(ManagedSlabPoolInner {
                allocator,
                slab_bytes_override,
                next_slab_id: AtomicU64::new(1),
                state: Mutex::new(SlabPoolState {
                    devices: BTreeMap::new(),
                    epoch_bytes: BTreeMap::new(),
                    shared_arenas: BTreeMap::new(),
                }),
            }),
        }
    }

    fn allocate_fresh(&self, device: DeviceId, slab_bytes: usize) -> Result<Arc<dyn PhysicalSlab>> {
        let id = SlabId(self.inner.next_slab_id.fetch_add(1, Ordering::Relaxed));
        self.inner.allocator.allocate_slab(id, device, slab_bytes)
    }

    fn validate_bucket_size(&self, device: DeviceId, slab_bytes: usize) -> Result<(usize, usize)> {
        let (granularity, default_slab_bytes) = self.inner.resolve_device_params(device)?;
        if slab_bytes == 0 || !slab_bytes.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "slab size {slab_bytes} is not a positive multiple of the {granularity}-byte \
                 granularity on {device}"
            )));
        }
        Ok((granularity, default_slab_bytes))
    }
}

impl SlabPool for ManagedSlabPool {
    fn slab_bytes(&self, device: DeviceId) -> Result<usize> {
        Ok(self.inner.resolve_device_params(device)?.1)
    }

    fn preallocate(&self, device: DeviceId, target_bytes: usize) -> Result<usize> {
        if target_bytes == 0 {
            return Ok(0);
        }
        let slab_bytes = self.slab_bytes(device)?;
        let target_slabs = target_bytes.div_ceil(slab_bytes);
        self.preallocate_sized(device, slab_bytes, target_slabs)
    }

    fn preallocate_sized(
        &self,
        device: DeviceId,
        slab_bytes: usize,
        target_slabs: usize,
    ) -> Result<usize> {
        if target_slabs == 0 {
            return Ok(0);
        }
        let (granularity, default_slab_bytes) = self.validate_bucket_size(device, slab_bytes)?;
        let existing = {
            let state = lock(&self.inner.state);
            state
                .devices
                .get(&device)
                .and_then(|pool| pool.buckets.get(&slab_bytes))
                .map_or(0, |bucket| bucket.total_slabs)
        };
        let to_create = target_slabs.saturating_sub(existing);
        if to_create == 0 {
            return Ok(0);
        }

        // Allocate outside the pool lock so concurrent epochs on other devices never stall on
        // cold-start driver calls.
        let mut created = Vec::with_capacity(to_create);
        for _ in 0..to_create {
            created.push(self.allocate_fresh(device, slab_bytes)?);
        }

        let count = created.len();
        let mut state = lock(&self.inner.state);
        let pool = state
            .devices
            .entry(device)
            .or_insert_with(|| DevicePoolState::new(granularity, default_slab_bytes));
        pool.driver_allocs += count as u64;
        let bucket = pool
            .buckets
            .entry(slab_bytes)
            .or_insert_with(SizeBucket::new);
        bucket.total_slabs += count;
        bucket.free.extend(created);
        Ok(count)
    }

    fn acquire(&self, epoch: EpochId, device: DeviceId, min_bytes: usize) -> Result<SlabLease> {
        if min_bytes == 0 {
            return Ok(SlabLease {
                epoch,
                device,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.inner),
            });
        }
        let slab_bytes = self.slab_bytes(device)?;
        let count = min_bytes.div_ceil(slab_bytes);
        self.acquire_sized(epoch, device, slab_bytes, count)
    }

    fn acquire_slabs(&self, epoch: EpochId, device: DeviceId, count: usize) -> Result<SlabLease> {
        if count == 0 {
            return Ok(SlabLease {
                epoch,
                device,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.inner),
            });
        }
        let slab_bytes = self.slab_bytes(device)?;
        self.acquire_sized(epoch, device, slab_bytes, count)
    }

    fn acquire_sized(
        &self,
        epoch: EpochId,
        device: DeviceId,
        slab_bytes: usize,
        count: usize,
    ) -> Result<SlabLease> {
        if count == 0 {
            return Ok(SlabLease {
                epoch,
                device,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.inner),
            });
        }
        let (granularity, default_slab_bytes) = self.validate_bucket_size(device, slab_bytes)?;

        // Phase 1: satisfy as much as possible from the matching size bucket's free list with zero
        // driver calls.
        let (mut taken, missing) = {
            let mut state = lock(&self.inner.state);
            let pool = state
                .devices
                .entry(device)
                .or_insert_with(|| DevicePoolState::new(granularity, default_slab_bytes));
            let bucket = pool
                .buckets
                .entry(slab_bytes)
                .or_insert_with(SizeBucket::new);
            let reuse = count.min(bucket.free.len());
            let split_at = bucket.free.len() - reuse;
            let reused = bucket.free.split_off(split_at);
            pool.reuse_hits += reuse as u64;
            let reused_bytes: u64 = reused.iter().map(|slab| slab.bytes() as u64).sum();
            if reused_bytes > 0 {
                *state.epoch_bytes.entry((epoch, device)).or_insert(0) += reused_bytes;
            }
            (reused, count - reuse)
        };

        // Phase 2: allocate only the deficit outside the lock. If any allocation fails, return
        // already-taken slabs via an intermediate `SlabLease` drop so nothing leaks.
        if missing > 0 {
            let mut guard = SlabLease {
                epoch,
                device,
                slabs: std::mem::take(&mut taken),
                pool: Arc::downgrade(&self.inner),
            };
            let mut fresh = Vec::with_capacity(missing);
            for _ in 0..missing {
                fresh.push(self.allocate_fresh(device, slab_bytes)?);
            }
            let fresh_count = fresh.len();
            let fresh_bytes: u64 = fresh.iter().map(|slab| slab.bytes() as u64).sum();
            {
                let mut state = lock(&self.inner.state);
                let pool = state
                    .devices
                    .entry(device)
                    .or_insert_with(|| DevicePoolState::new(granularity, default_slab_bytes));
                pool.driver_allocs += fresh_count as u64;
                let bucket = pool
                    .buckets
                    .entry(slab_bytes)
                    .or_insert_with(SizeBucket::new);
                bucket.total_slabs += fresh_count;
                *state.epoch_bytes.entry((epoch, device)).or_insert(0) += fresh_bytes;
            }
            guard.slabs.extend(fresh);
            return Ok(guard);
        }

        Ok(SlabLease {
            epoch,
            device,
            slabs: taken,
            pool: Arc::downgrade(&self.inner),
        })
    }

    fn epoch_bytes(&self, epoch: EpochId, device: DeviceId) -> u64 {
        lock(&self.inner.state)
            .epoch_bytes
            .get(&(epoch, device))
            .copied()
            .unwrap_or(0)
    }

    fn epoch_total_bytes(&self, epoch: EpochId) -> u64 {
        lock(&self.inner.state)
            .epoch_bytes
            .iter()
            .filter(|&(&(id, _), _)| id == epoch)
            .map(|(_, &bytes)| bytes)
            .sum()
    }

    fn get_shared_arena(
        &self,
        epoch: EpochId,
        key: &SharedArenaKey,
    ) -> Option<Arc<SharedArenaView>> {
        let mut state = lock(&self.inner.state);
        let entry = state.shared_arenas.get_mut(key)?;
        entry.epochs.insert(epoch);
        Some(Arc::clone(&entry.view))
    }

    fn insert_shared_arena(&self, epoch: EpochId, view: SharedArenaView) -> Arc<SharedArenaView> {
        let key = view.key().clone();
        let mut state = lock(&self.inner.state);
        let entry = state
            .shared_arenas
            .entry(key)
            .or_insert_with(|| SharedArenaEntry {
                view: Arc::new(view),
                epochs: BTreeSet::new(),
            });
        entry.epochs.insert(epoch);
        Arc::clone(&entry.view)
    }

    fn detach_shared_arena(&self, epoch: EpochId, key: &SharedArenaKey) -> usize {
        let dropped_view = {
            let mut state = lock(&self.inner.state);
            let Some(entry) = state.shared_arenas.get_mut(key) else {
                return 0;
            };
            entry.epochs.remove(&epoch);
            let remaining = entry.epochs.len();
            if remaining == 0 {
                state.shared_arenas.remove(key).map(|removed| removed.view)
            } else {
                return remaining;
            }
        };
        // Drop any evicted arena view strictly outside the pool lock.
        drop(dropped_view);
        0
    }

    fn detach_epoch(&self, epoch: EpochId) {
        let mut evicted = Vec::new();
        {
            let mut state = lock(&self.inner.state);
            let mut empty_keys = Vec::new();
            for (key, entry) in &mut state.shared_arenas {
                entry.epochs.remove(&epoch);
                if entry.epochs.is_empty() {
                    empty_keys.push(key.clone());
                }
            }
            for key in empty_keys {
                if let Some(removed) = state.shared_arenas.remove(&key) {
                    evicted.push(removed.view);
                }
            }
        }
        drop(evicted);
    }

    fn shared_arena_epochs(&self, key: &SharedArenaKey) -> usize {
        lock(&self.inner.state)
            .shared_arenas
            .get(key)
            .map_or(0, |entry| entry.epochs.len())
    }

    fn stats(&self, device: DeviceId) -> SlabDeviceStats {
        lock(&self.inner.state)
            .devices
            .get(&device)
            .map_or_else(SlabDeviceStats::default, DevicePoolState::snapshot)
    }

    fn clear(&self) {
        let (dropped_slabs, dropped_arenas) = {
            let mut state = lock(&self.inner.state);
            let mut slabs = Vec::new();
            for pool in state.devices.values_mut() {
                for bucket in pool.buckets.values_mut() {
                    let released = bucket.free.len();
                    bucket.total_slabs = bucket.total_slabs.saturating_sub(released);
                    pool.driver_releases += released as u64;
                    slabs.append(&mut bucket.free);
                }
            }
            let arenas: Vec<Arc<SharedArenaView>> = std::mem::take(&mut state.shared_arenas)
                .into_values()
                .map(|entry| entry.view)
                .collect();
            (slabs, arenas)
        };
        drop(dropped_arenas);
        drop(dropped_slabs);
    }
}

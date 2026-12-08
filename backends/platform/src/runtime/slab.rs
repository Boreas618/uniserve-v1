//! Resident coarse-grained physical slab pool and per-epoch byte accounting.
//!
//! A resident `hlse engine` process allocates physical VMM slabs once
//! (`clamp(total_hbm / 1536, 16 MiB, 128 MiB)` aligned to the device's VMM allocation granularity,
//! plus optional granularity-aligned segment size buckets) and recycles them across logical epoch
//! slots via [`SlabPool`]:
//!
//! - Cross-layout epochs acquire physical slabs from the free list and remap them into their own
//!   virtual ranges at `offset = 0` without calling `cuMemCreate` or `cuMemRelease`.
//! - When an epoch slot retires, dropping its [`SlabLease`] returns every slab to the free list in
//!   `O(k)` memory operations (`< 1 ms`) and deducts the exact byte count from the epoch's ledger.

use std::collections::BTreeMap;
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
pub struct PhysicalSlab {
    device: DeviceId,
    bytes: usize,
    allocation: Option<Arc<PhysicalAllocation>>,
}

impl PhysicalSlab {
    fn cuda(allocation: PhysicalAllocation) -> Self {
        Self {
            device: allocation.device(),
            bytes: allocation.len(),
            allocation: Some(Arc::new(allocation)),
        }
    }

    const fn simulated(device: DeviceId, bytes: usize) -> Self {
        Self {
            device,
            bytes,
            allocation: None,
        }
    }

    /// Device on which this slab's physical pages reside.
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    /// Exact byte capacity of this physical slab.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Shared handle to the underlying CUDA [`PhysicalAllocation`] when backed by CUDA VMM,
    /// allowing zero-allocation mapping via [`crate::DualMapping::map_allocation_segments`].
    pub fn physical_allocation(&self) -> Option<Arc<PhysicalAllocation>> {
        self.allocation.as_ref().map(Arc::clone)
    }
}

/// Physical-slab backend invoked by [`SlabPool`] only on cold-start preallocation or when a size
/// bucket's free list cannot satisfy a demand.
enum SlabBackend {
    /// CUDA VMM backend using [`PhysicalAllocation::create_private`] (`CU_MEM_HANDLE_TYPE_NONE`)
    /// so every resident slab is accounted in [`crate::created_bytes`] with zero wasted export
    /// descriptors.
    Cuda,
    /// Pure-CPU in-memory backend backing `DeviceKind::Cpu`, `DeviceKind::Meta`, and unit tests.
    Simulated {
        total_memory: u64,
        granularity: usize,
    },
}

impl SlabBackend {
    fn allocate_slab(&self, device: DeviceId, bytes: usize) -> Result<PhysicalSlab> {
        match self {
            Self::Cuda => Ok(PhysicalSlab::cuda(PhysicalAllocation::create_private(
                device, bytes,
            )?)),
            Self::Simulated { .. } => Ok(PhysicalSlab::simulated(device, bytes)),
        }
    }

    fn granularity(&self, device: DeviceId) -> Result<usize> {
        match self {
            Self::Cuda => PhysicalAllocation::granularity(device),
            Self::Simulated { granularity, .. } => Ok(*granularity),
        }
    }

    fn total_memory(&self, device: DeviceId) -> Result<u64> {
        match self {
            Self::Cuda => device.total_memory(),
            Self::Simulated { total_memory, .. } => Ok(*total_memory),
        }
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

/// One exact-size recycling bucket on a single device.
struct SizeBucket {
    total_slabs: usize,
    /// Slabs currently being allocated outside the pool lock by an in-flight `preallocate_sized`,
    /// counted against `target_slabs` so concurrent preallocations never double-allocate.
    pending_prealloc: usize,
    free: Vec<PhysicalSlab>,
}

impl SizeBucket {
    const fn new() -> Self {
        Self {
            total_slabs: 0,
            pending_prealloc: 0,
            free: Vec::new(),
        }
    }
}

/// Internal per-device pool state protected by [`SlabPoolInner::state`].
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

struct SlabPoolState {
    /// Incremented on every [`SlabPool::clear`] so leases minted before `clear` release
    /// their slabs directly on drop rather than repopulating the cleared free list.
    generation: u64,
    devices: BTreeMap<DeviceId, DevicePoolState>,
    epoch_bytes: BTreeMap<(EpochId, DeviceId), u64>,
}

/// Shared state held by [`SlabPool`] and weakly referenced by [`SlabLease`] so dropping a
/// lease returns its slabs to their size buckets without calling the backend driver.
struct SlabPoolInner {
    backend: SlabBackend,
    slab_bytes_override: Option<usize>,
    state: Mutex<SlabPoolState>,
}

impl SlabPoolInner {
    fn resolve_device_params(&self, device: DeviceId) -> Result<(usize, usize)> {
        {
            let state = lock(&self.state);
            if let Some(pool) = state.devices.get(&device) {
                return Ok((pool.granularity, pool.default_slab_bytes));
            }
        }
        let granularity = self.backend.granularity(device)?;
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
                let total = self.backend.total_memory(device)?;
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

    fn return_slabs(
        &self,
        epoch: EpochId,
        device: DeviceId,
        generation: u64,
        slabs: Vec<PhysicalSlab>,
    ) {
        if slabs.is_empty() {
            return;
        }
        let returned_bytes: u64 = slabs.iter().map(|slab| slab.bytes() as u64).sum();
        let mut stale_to_drop = Vec::new();
        {
            let mut state = lock(&self.state);
            if let Some(bytes) = state.epoch_bytes.get_mut(&(epoch, device)) {
                *bytes = bytes.saturating_sub(returned_bytes);
                if *bytes == 0 {
                    state.epoch_bytes.remove(&(epoch, device));
                }
            }
            let stale = generation != state.generation;
            if let Some(pool) = state.devices.get_mut(&device) {
                if stale {
                    // Lease predates `clear()`: release the physical handles outside the lock and
                    // account the releases so the cleared pool remains monotonically empty.
                    for slab in slabs {
                        let size = slab.bytes();
                        if let Some(bucket) = pool.buckets.get_mut(&size) {
                            bucket.total_slabs = bucket.total_slabs.saturating_sub(1);
                        }
                        pool.driver_releases += 1;
                        stale_to_drop.push(slab);
                    }
                } else {
                    for slab in slabs {
                        let size = slab.bytes();
                        // LIFO push keeps the most recently active physical slabs warm for the next
                        // epoch.
                        pool.buckets
                            .entry(size)
                            .or_insert_with(SizeBucket::new)
                            .free
                            .push(slab);
                    }
                }
            } else {
                stale_to_drop = slabs;
            }
        }
        drop(stale_to_drop);
    }
}

/// RAII lease of physical slabs assigned to one [`EpochId`] on one [`DeviceId`].
///
/// Dropping this lease returns every held slab to the [`SlabPool`] free list with zero driver
/// deallocation calls (or releases them directly if the pool was cleared in the meantime) and
/// deducts the leased bytes from the epoch's ledger.
pub struct SlabLease {
    epoch: EpochId,
    device: DeviceId,
    generation: u64,
    slabs: Vec<PhysicalSlab>,
    pool: Weak<SlabPoolInner>,
}

impl SlabLease {
    pub const fn epoch(&self) -> EpochId {
        self.epoch
    }

    pub const fn device(&self) -> DeviceId {
        self.device
    }

    pub fn slabs(&self) -> &[PhysicalSlab] {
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
            pool.return_slabs(self.epoch, self.device, self.generation, slabs);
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

/// Resident physical slab pool recycling VMM slabs across logical epoch slots.
pub struct SlabPool {
    inner: Arc<SlabPoolInner>,
}

impl SlabPool {
    /// Creates an empty CUDA VMM slab pool, optionally overriding the default adaptive slab size
    /// with `slab_bytes_override`.
    pub(crate) fn cuda(slab_bytes_override: Option<usize>) -> Self {
        Self::new(SlabBackend::Cuda, slab_bytes_override)
    }

    /// Creates an empty simulated CPU slab pool with fixed `total_memory` and `granularity`,
    /// optionally overriding the default adaptive slab size with `slab_bytes_override`.
    pub(crate) fn simulated(
        total_memory: u64,
        granularity: usize,
        slab_bytes_override: Option<usize>,
    ) -> Self {
        Self::new(
            SlabBackend::Simulated {
                total_memory,
                granularity,
            },
            slab_bytes_override,
        )
    }

    fn new(backend: SlabBackend, slab_bytes_override: Option<usize>) -> Self {
        Self {
            inner: Arc::new(SlabPoolInner {
                backend,
                slab_bytes_override,
                state: Mutex::new(SlabPoolState {
                    generation: 0,
                    devices: BTreeMap::new(),
                    epoch_bytes: BTreeMap::new(),
                }),
            }),
        }
    }

    fn allocate_fresh(&self, device: DeviceId, slab_bytes: usize) -> Result<PhysicalSlab> {
        self.inner.backend.allocate_slab(device, slab_bytes)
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
        // Reserve the deficit under `state` so concurrent `preallocate_sized` calls targeting the
        // same `(device, slab_bytes)` never double-allocate while still performing driver calls
        // outside the mutex.
        let (to_create, generation) = {
            let mut state = lock(&self.inner.state);
            let generation = state.generation;
            let pool = state
                .devices
                .entry(device)
                .or_insert_with(|| DevicePoolState::new(granularity, default_slab_bytes));
            let bucket = pool
                .buckets
                .entry(slab_bytes)
                .or_insert_with(SizeBucket::new);
            let existing = bucket.total_slabs.saturating_add(bucket.pending_prealloc);
            let deficit = target_slabs.saturating_sub(existing);
            if deficit == 0 {
                return Ok(0);
            }
            bucket.pending_prealloc += deficit;
            (deficit, generation)
        };

        // Ensures `pending_prealloc` is released on allocation error or panic.
        struct PendingReservation<'a> {
            inner: &'a SlabPoolInner,
            device: DeviceId,
            slab_bytes: usize,
            reserved: usize,
        }
        impl Drop for PendingReservation<'_> {
            fn drop(&mut self) {
                if self.reserved == 0 {
                    return;
                }
                let mut state = lock(&self.inner.state);
                if let Some(pool) = state.devices.get_mut(&self.device)
                    && let Some(bucket) = pool.buckets.get_mut(&self.slab_bytes)
                {
                    bucket.pending_prealloc = bucket.pending_prealloc.saturating_sub(self.reserved);
                }
            }
        }
        let mut reservation = PendingReservation {
            inner: &self.inner,
            device,
            slab_bytes,
            reserved: to_create,
        };

        // Allocate outside the pool lock so concurrent epochs on other devices never stall on
        // cold-start driver calls.
        let mut created = Vec::with_capacity(to_create);
        for _ in 0..to_create {
            created.push(self.allocate_fresh(device, slab_bytes)?);
        }

        let count = created.len();
        let mut stale_to_drop = Vec::new();
        let installed = {
            let mut state = lock(&self.inner.state);
            let stale = state.generation != generation;
            let pool = state
                .devices
                .entry(device)
                .or_insert_with(|| DevicePoolState::new(granularity, default_slab_bytes));
            pool.driver_allocs += count as u64;
            let bucket = pool
                .buckets
                .entry(slab_bytes)
                .or_insert_with(SizeBucket::new);
            bucket.pending_prealloc = bucket.pending_prealloc.saturating_sub(reservation.reserved);
            reservation.reserved = 0;
            if stale {
                // Pool was cleared while preallocating: drop the freshly allocated slabs outside
                // the lock rather than repopulating the cleared pool.
                pool.driver_releases += count as u64;
                stale_to_drop = created;
                0
            } else {
                bucket.total_slabs += count;
                bucket.free.extend(created);
                count
            }
        };
        drop(stale_to_drop);
        Ok(installed)
    }

    /// Default adaptive coarse slab size in bytes configured for `device`.
    pub fn slab_bytes(&self, device: DeviceId) -> Result<usize> {
        Ok(self.inner.resolve_device_params(device)?.1)
    }

    /// Pre-allocates enough default-sized coarse slabs on `device` to cover at least
    /// `target_bytes`, returning how many new slabs were created.
    pub fn preallocate(&self, device: DeviceId, target_bytes: usize) -> Result<usize> {
        if target_bytes == 0 {
            return Ok(0);
        }
        let slab_bytes = self.slab_bytes(device)?;
        let target_slabs = target_bytes.div_ceil(slab_bytes);
        self.preallocate_sized(device, slab_bytes, target_slabs)
    }

    /// Acquires exactly `count` default-sized coarse slabs on `device` for `epoch`.
    pub fn acquire_slabs(
        &self,
        epoch: EpochId,
        device: DeviceId,
        count: usize,
    ) -> Result<SlabLease> {
        if count == 0 {
            let generation = lock(&self.inner.state).generation;
            return Ok(SlabLease {
                epoch,
                device,
                generation,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.inner),
            });
        }
        let slab_bytes = self.slab_bytes(device)?;
        self.acquire_sized(epoch, device, slab_bytes, count)
    }

    /// Acquires exactly `count` slabs of exact granularity-aligned size `slab_bytes` on `device`
    /// for `epoch` (satisfying CUDA `cuMemMap`'s `offset == 0` whole-handle contract for any
    /// segment size such as 2/4/8/16/32/256 MiB with zero `cuMemCreate`/`cuMemRelease` on reuse).
    pub fn acquire_sized(
        &self,
        epoch: EpochId,
        device: DeviceId,
        slab_bytes: usize,
        count: usize,
    ) -> Result<SlabLease> {
        if count == 0 {
            let generation = lock(&self.inner.state).generation;
            return Ok(SlabLease {
                epoch,
                device,
                generation,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.inner),
            });
        }
        let (granularity, default_slab_bytes) = self.validate_bucket_size(device, slab_bytes)?;

        // Phase 1: satisfy as much as possible from the matching size bucket's free list with zero
        // driver calls.
        let (mut taken, missing, generation) = {
            let mut state = lock(&self.inner.state);
            let generation = state.generation;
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
            (reused, count - reuse, generation)
        };

        // Phase 2: allocate only the deficit outside the lock. If any allocation fails, return
        // already-taken slabs via an intermediate `SlabLease` drop so nothing leaks.
        if missing > 0 {
            let mut guard = SlabLease {
                epoch,
                device,
                generation,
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
            generation,
            slabs: taken,
            pool: Arc::downgrade(&self.inner),
        })
    }

    /// Exact physical slab bytes currently leased to `epoch` on `device`.
    pub fn epoch_bytes(&self, epoch: EpochId, device: DeviceId) -> u64 {
        lock(&self.inner.state)
            .epoch_bytes
            .get(&(epoch, device))
            .copied()
            .unwrap_or(0)
    }

    /// Exact physical slab bytes currently leased to `epoch` across all devices.
    pub fn epoch_total_bytes(&self, epoch: EpochId) -> u64 {
        lock(&self.inner.state)
            .epoch_bytes
            .iter()
            .filter(|&(&(id, _), _)| id == epoch)
            .map(|(_, &bytes)| bytes)
            .sum()
    }

    /// Snapshot of occupancy and allocation/reuse counters for `device`.
    pub fn stats(&self, device: DeviceId) -> SlabDeviceStats {
        lock(&self.inner.state)
            .devices
            .get(&device)
            .map_or_else(SlabDeviceStats::default, DevicePoolState::snapshot)
    }

    /// Releases all free slabs on final runtime shutdown.
    pub fn clear(&self) {
        let dropped_slabs = {
            let mut state = lock(&self.inner.state);
            state.generation = state.generation.wrapping_add(1);
            let mut slabs = Vec::new();
            for pool in state.devices.values_mut() {
                for bucket in pool.buckets.values_mut() {
                    let released = bucket.free.len();
                    bucket.total_slabs = bucket.total_slabs.saturating_sub(released);
                    pool.driver_releases += released as u64;
                    slabs.append(&mut bucket.free);
                }
            }
            slabs
        };
        drop(dropped_slabs);
    }
}

//! Resident coarse-grained physical slab pool and per-epoch byte accounting.
//!
//! A resident engine process allocates physical VMM slabs once (sized from explicit configuration
//! or derived from the device's VMM allocation granularity and capacity against the effective
//! per-device descriptor bound `min(RLIMIT_NOFILE, POSIX FD_SETSIZE)` via [`align_slab_bytes`],
//! plus exact-size segment buckets) and recycles them across epochs via [`SlabPool`]:
//!
//! - Cross-layout epochs acquire physical slabs from the free list and remap them into their own
//!   virtual ranges at `offset = 0` without calling `cuMemCreate` or `cuMemRelease`.
//! - When an epoch slot retires, dropping its [`SlabLease`] returns every slab to the free list in
//!   `O(k)` memory operations (`< 1 ms`) and deducts the exact byte count from the epoch's ledger.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, Weak};

use crate::Background;
use crate::memory::vmm::PhysicalAllocation;
use crate::{DeviceId, Error, Result, lock};

/// Unique identifier of one logical epoch slot hosted inside a resident engine process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EpochId(pub u64);

/// Queries the current process's soft file-descriptor limit (`getrlimit(RLIMIT_NOFILE)`).
pub(super) fn process_fd_limit() -> Result<u128> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid mutable `libc::rlimit` passed to `getrlimit(2)`.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit) };
    if rc != 0 {
        return Err(Error::invalid(format!(
            "getrlimit(RLIMIT_NOFILE) failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    let soft = u128::from(limit.rlim_cur);
    if soft == 0 {
        return Err(Error::invalid("process RLIMIT_NOFILE soft limit is zero"));
    }
    Ok(soft)
}

/// Returns the portable POSIX per-process descriptor baseline (`libc::FD_SETSIZE`, equal to Linux
/// `INR_OPEN_CUR = 1024`).
pub(super) fn posix_fd_baseline() -> Result<u128> {
    u128::try_from(libc::FD_SETSIZE)
        .ok()
        .filter(|&bound| bound > 0)
        .ok_or_else(|| Error::invalid("invalid POSIX FD_SETSIZE bound"))
}

/// Returns the effective per-device descriptor bound used for default VMM slab derivation: the
/// smaller of the live process's `RLIMIT_NOFILE` soft limit and the portable POSIX descriptor
/// baseline ([`libc::FD_SETSIZE`]).
///
/// Taking the minimum satisfies two invariants simultaneously:
/// 1. When a process runs under a tighter `RLIMIT_NOFILE` than 1024, default slabs never exceed
///    the actual process FD limit and fail `cuMemExportToShareableHandle` with `EMFILE`.
/// 2. When a container raises `RLIMIT_NOFILE` to e.g. `1_048_576`, default slabs remain
///    deterministic across hosts/builds (e.g. 256 MiB on 180–192 GiB GPUs) so rolling upgrades
///    reuse predecessor `kv_ro` slabs and avoid tens of thousands of per-segment VMM IPC imports.
pub(super) fn effective_fd_bound() -> Result<u128> {
    Ok(process_fd_limit()?.min(posix_fd_baseline()?))
}

/// Resolves the physical slab size from the device's VMM `granularity`, total physical capacity
/// `total_device_bytes`, and an optional explicit `configured` override:
/// - When `configured` is `Some(bytes)`, validates that `bytes` is a positive multiple of
///   `granularity` and returns it verbatim.
/// - When `configured` is `None`, derives the smallest power-of-two multiple of `granularity`
///   (at least `granularity`) such that covering `total_device_bytes` stays within
///   `min(getrlimit(RLIMIT_NOFILE), libc::FD_SETSIZE)`, because each exported VMM physical
///   segment (`cuMemExportToShareableHandle` / `SCM_RIGHTS`) holds one POSIX FD and coarse slabs
///   must stay invariant across hosts with raised `RLIMIT_NOFILE`.
///
/// Uses checked `u128` arithmetic throughout so extreme capacities or granularities never
/// overflow or wrap silently.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] when `granularity == 0`, when `configured` is zero or not a
/// multiple of `granularity`, when `RLIMIT_NOFILE` cannot be queried or is zero, or when the
/// derived slab size overflows `usize`.
pub fn align_slab_bytes(
    granularity: usize,
    total_device_bytes: u64,
    configured: Option<usize>,
) -> Result<usize> {
    if granularity == 0 {
        return Err(Error::invalid("slab VMM granularity must be positive"));
    }
    if let Some(bytes) = configured {
        if bytes > 0 && bytes.is_multiple_of(granularity) {
            return Ok(bytes);
        }
        return Err(Error::invalid(format!(
            "configured slab size {bytes} is not a positive multiple of the {granularity}-byte \
             VMM granularity"
        )));
    }
    let fd_bound = effective_fd_bound()?;
    align_slab_bytes_for_fd_bound(granularity, total_device_bytes, fd_bound)
}

pub(super) fn align_slab_bytes_for_fd_bound(
    granularity: usize,
    total_device_bytes: u64,
    fd_bound: u128,
) -> Result<usize> {
    if granularity == 0 {
        return Err(Error::invalid("slab VMM granularity must be positive"));
    }
    if fd_bound == 0 {
        return Err(Error::invalid(
            "slab file-descriptor bound must be positive",
        ));
    }
    let gran = granularity as u128;
    let gran_capacity = gran.saturating_mul(fd_bound);
    let min_multiple = u128::from(total_device_bytes)
        .div_ceil(gran_capacity)
        .max(1);
    let multiple = min_multiple
        .checked_next_power_of_two()
        .ok_or_else(|| Error::invalid("derived slab multiplier overflows"))?;
    gran.checked_mul(multiple)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| Error::invalid("derived slab size overflows usize"))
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
        granularity: usize,
        total_memory: u64,
    },
}

impl SlabBackend {
    fn allocate_slab(
        &self,
        background: &Background,
        device: DeviceId,
        bytes: usize,
    ) -> Result<PhysicalSlab> {
        match self {
            Self::Cuda => Ok(PhysicalSlab::cuda(PhysicalAllocation::create_private(
                background, device, bytes,
            )?)),
            Self::Simulated { .. } => Ok(PhysicalSlab::simulated(device, bytes)),
        }
    }

    fn granularity(&self, background: &Background, device: DeviceId) -> Result<usize> {
        match self {
            Self::Cuda => PhysicalAllocation::granularity(background, device),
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
    /// Slabs retired by private owners, pool trimming, or shutdown.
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

/// Flat lock-protected slab tables shared between [`SlabPool`] and its [`SlabLease`] drops.
struct Pool {
    /// Incremented on every [`SlabPool::clear`] so leases minted before `clear` release
    /// their slabs directly on drop rather than repopulating the cleared free list.
    generation: u64,
    /// Cached `(granularity, default_slab_bytes)` per device.
    device_params: BTreeMap<DeviceId, (usize, usize)>,
    /// Free lists and total counts keyed by `(device, slab_bytes)`.
    buckets: BTreeMap<(DeviceId, usize), SizeBucket>,
    /// Per-device `(driver_allocs, driver_releases, reuse_hits)` counters.
    counters: BTreeMap<DeviceId, (u64, u64, u64)>,
    epoch_bytes: BTreeMap<(EpochId, DeviceId), u64>,
}

impl Pool {
    fn new() -> Self {
        Self {
            generation: 0,
            device_params: BTreeMap::new(),
            buckets: BTreeMap::new(),
            counters: BTreeMap::new(),
            epoch_bytes: BTreeMap::new(),
        }
    }

    fn stats(&self, device: DeviceId) -> SlabDeviceStats {
        let Some(&(_, default_slab_bytes)) = self.device_params.get(&device) else {
            return SlabDeviceStats::default();
        };
        let mut total_slabs = 0usize;
        let mut free_slabs = 0usize;
        let mut total_physical_bytes = 0u64;
        let mut free_bytes = 0u64;
        for (&(bucket_dev, bucket_bytes), bucket) in
            self.buckets.range((device, 0)..=(device, usize::MAX))
        {
            debug_assert_eq!(bucket_dev, device);
            let bucket_free = bucket.free.len();
            total_slabs += bucket.total_slabs;
            free_slabs += bucket_free;
            total_physical_bytes = total_physical_bytes
                .saturating_add((bucket.total_slabs as u64).saturating_mul(bucket_bytes as u64));
            free_bytes =
                free_bytes.saturating_add((bucket_free as u64).saturating_mul(bucket_bytes as u64));
        }
        let (driver_allocs, driver_releases, reuse_hits) =
            self.counters.get(&device).copied().unwrap_or((0, 0, 0));
        let leased_slabs = total_slabs.saturating_sub(free_slabs);
        let leased_bytes = total_physical_bytes.saturating_sub(free_bytes);
        SlabDeviceStats {
            slab_bytes: default_slab_bytes,
            total_slabs,
            free_slabs,
            leased_slabs,
            total_physical_bytes,
            free_bytes,
            leased_bytes,
            driver_allocs,
            driver_releases,
            reuse_hits,
        }
    }

    fn return_slabs(
        pool: &Mutex<Self>,
        epoch: EpochId,
        device: DeviceId,
        generation: u64,
        slabs: Vec<PhysicalSlab>,
        recycle: bool,
    ) {
        if slabs.is_empty() {
            return;
        }
        let returned_bytes: u64 = slabs.iter().map(|slab| slab.bytes() as u64).sum();
        let mut stale_to_drop = Vec::new();
        {
            let mut state = lock(pool);
            if let Some(bytes) = state.epoch_bytes.get_mut(&(epoch, device)) {
                *bytes = bytes.saturating_sub(returned_bytes);
                if *bytes == 0 {
                    state.epoch_bytes.remove(&(epoch, device));
                }
            }
            if state.device_params.contains_key(&device) {
                if !recycle || generation != state.generation {
                    // A private reservation ends with its backing. Neither it
                    // nor a lease predating clear can supply a new lease.
                    let released = slabs.len() as u64;
                    for slab in slabs {
                        let size = slab.bytes();
                        if let Some(bucket) = state.buckets.get_mut(&(device, size)) {
                            bucket.total_slabs = bucket.total_slabs.saturating_sub(1);
                        }
                        stale_to_drop.push(slab);
                    }
                    state.counters.entry(device).or_default().1 += released;
                } else {
                    for slab in slabs {
                        let size = slab.bytes();
                        // LIFO push keeps the most recently active physical slabs warm for the next
                        // epoch.
                        state
                            .buckets
                            .entry((device, size))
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
    pool: Weak<Mutex<Pool>>,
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

    /// Transfer the backing to the release batch that owns the private
    /// reservation. No other lease can reuse these handles.
    pub(crate) fn retire(mut self) -> Vec<Arc<PhysicalAllocation>> {
        let handles = self
            .slabs
            .iter()
            .filter_map(PhysicalSlab::physical_allocation)
            .collect();
        if let Some(pool) = self.pool.upgrade() {
            Pool::return_slabs(
                &pool,
                self.epoch,
                self.device,
                self.generation,
                std::mem::take(&mut self.slabs),
                false,
            );
        }
        handles
    }
}

impl Drop for SlabLease {
    fn drop(&mut self) {
        let slabs = std::mem::take(&mut self.slabs);
        if slabs.is_empty() {
            return;
        }
        if let Some(pool) = self.pool.upgrade() {
            Pool::return_slabs(&pool, self.epoch, self.device, self.generation, slabs, true);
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

/// Resident physical slab pool recycling VMM slabs across epochs.
pub struct SlabPool {
    backend: SlabBackend,
    slab_bytes_override: Option<usize>,
    pool: Arc<Mutex<Pool>>,
}

impl SlabPool {
    /// Creates an empty CUDA VMM slab pool, optionally overriding the default adaptive slab size
    /// with `slab_bytes_override`.
    pub(crate) fn cuda(slab_bytes_override: Option<usize>) -> Self {
        Self::new(SlabBackend::Cuda, slab_bytes_override)
    }

    /// Creates an empty simulated CPU slab pool with fixed `granularity` and `total_memory`,
    /// optionally overriding the default OS-FD-derived slab size with `slab_bytes_override`.
    pub(crate) fn simulated(
        granularity: usize,
        total_memory: u64,
        slab_bytes_override: Option<usize>,
    ) -> Self {
        Self::new(
            SlabBackend::Simulated {
                granularity,
                total_memory,
            },
            slab_bytes_override,
        )
    }

    fn new(backend: SlabBackend, slab_bytes_override: Option<usize>) -> Self {
        Self {
            backend,
            slab_bytes_override,
            pool: Arc::new(Mutex::new(Pool::new())),
        }
    }

    fn resolve_device_params(
        &self,
        background: &Background,
        device: DeviceId,
    ) -> Result<(usize, usize)> {
        if let Some(&params) = lock(&self.pool).device_params.get(&device) {
            return Ok(params);
        }
        let granularity = self.backend.granularity(background, device)?;
        if granularity == 0 {
            return Err(Error::invalid(format!(
                "{device} reported zero VMM granularity"
            )));
        }
        let total_memory = self.backend.total_memory(device)?;
        let default_slab_bytes =
            align_slab_bytes(granularity, total_memory, self.slab_bytes_override)?;
        let mut state = lock(&self.pool);
        Ok(*state
            .device_params
            .entry(device)
            .or_insert((granularity, default_slab_bytes)))
    }

    fn allocate_fresh(
        &self,
        background: &Background,
        device: DeviceId,
        slab_bytes: usize,
    ) -> Result<PhysicalSlab> {
        self.backend.allocate_slab(background, device, slab_bytes)
    }

    fn validate_bucket_size(
        &self,
        background: &Background,
        device: DeviceId,
        slab_bytes: usize,
    ) -> Result<(usize, usize)> {
        let (granularity, default_slab_bytes) = self.resolve_device_params(background, device)?;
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
        background: &Background,
        device: DeviceId,
        slab_bytes: usize,
        target_slabs: usize,
    ) -> Result<usize> {
        if target_slabs == 0 {
            return Ok(0);
        }
        let (granularity, default_slab_bytes) =
            self.validate_bucket_size(background, device, slab_bytes)?;
        // Reserve the deficit under `pool` so concurrent `preallocate_sized` calls targeting the
        // same `(device, slab_bytes)` never double-allocate while still performing driver calls
        // outside the mutex.
        let (to_create, generation) = {
            let mut state = lock(&self.pool);
            let generation = state.generation;
            state
                .device_params
                .entry(device)
                .or_insert((granularity, default_slab_bytes));
            let bucket = state
                .buckets
                .entry((device, slab_bytes))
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
            pool: &'a Mutex<Pool>,
            device: DeviceId,
            slab_bytes: usize,
            reserved: usize,
        }
        impl Drop for PendingReservation<'_> {
            fn drop(&mut self) {
                if self.reserved == 0 {
                    return;
                }
                let mut state = lock(self.pool);
                if let Some(bucket) = state.buckets.get_mut(&(self.device, self.slab_bytes)) {
                    bucket.pending_prealloc = bucket.pending_prealloc.saturating_sub(self.reserved);
                }
            }
        }
        let mut reservation = PendingReservation {
            pool: &self.pool,
            device,
            slab_bytes,
            reserved: to_create,
        };

        // Allocate outside the pool lock so concurrent epochs on other devices never stall on
        // cold-start driver calls.
        let mut created = Vec::with_capacity(to_create);
        for _ in 0..to_create {
            created.push(self.allocate_fresh(background, device, slab_bytes)?);
        }

        let count = created.len();
        let mut stale_to_drop = Vec::new();
        let installed = {
            let mut state = lock(&self.pool);
            let stale = state.generation != generation;
            state
                .device_params
                .entry(device)
                .or_insert((granularity, default_slab_bytes));
            state.counters.entry(device).or_default().0 += count as u64;
            let bucket = state
                .buckets
                .entry((device, slab_bytes))
                .or_insert_with(SizeBucket::new);
            bucket.pending_prealloc = bucket.pending_prealloc.saturating_sub(reservation.reserved);
            reservation.reserved = 0;
            if stale {
                // Pool was cleared while preallocating: drop the freshly allocated slabs outside
                // the lock rather than repopulating the cleared pool.
                state.counters.entry(device).or_default().1 += count as u64;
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
    pub fn slab_bytes(&self, background: &Background, device: DeviceId) -> Result<usize> {
        Ok(self.resolve_device_params(background, device)?.1)
    }

    /// Pre-allocates enough default-sized coarse slabs on `device` to cover at least
    /// `target_bytes`, returning how many new slabs were created.
    pub fn preallocate(
        &self,
        background: &Background,
        device: DeviceId,
        target_bytes: usize,
    ) -> Result<usize> {
        if target_bytes == 0 {
            return Ok(0);
        }
        let slab_bytes = self.slab_bytes(background, device)?;
        let target_slabs = target_bytes.div_ceil(slab_bytes);
        self.preallocate_sized(background, device, slab_bytes, target_slabs)
    }

    /// Acquires exactly `count` default-sized coarse slabs on `device` for `epoch`.
    pub fn acquire_slabs(
        &self,
        background: &Background,
        epoch: EpochId,
        device: DeviceId,
        count: usize,
    ) -> Result<SlabLease> {
        if count == 0 {
            let generation = lock(&self.pool).generation;
            return Ok(SlabLease {
                epoch,
                device,
                generation,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.pool),
            });
        }
        let slab_bytes = self.slab_bytes(background, device)?;
        self.acquire_sized(background, epoch, device, slab_bytes, count)
    }

    /// Acquires exactly `count` slabs of exact granularity-aligned size `slab_bytes` on `device`
    /// for `epoch` (satisfying CUDA `cuMemMap`'s `offset == 0` whole-handle contract for any
    /// segment size with zero `cuMemCreate`/`cuMemRelease` on reuse).
    pub fn acquire_sized(
        &self,
        background: &Background,
        epoch: EpochId,
        device: DeviceId,
        slab_bytes: usize,
        count: usize,
    ) -> Result<SlabLease> {
        if count == 0 {
            let generation = lock(&self.pool).generation;
            return Ok(SlabLease {
                epoch,
                device,
                generation,
                slabs: Vec::new(),
                pool: Arc::downgrade(&self.pool),
            });
        }
        let (granularity, default_slab_bytes) =
            self.validate_bucket_size(background, device, slab_bytes)?;

        // Phase 1: satisfy as much as possible from the matching size bucket's free list with zero
        // driver calls.
        let (mut taken, missing, generation) = {
            let mut state = lock(&self.pool);
            let generation = state.generation;
            state
                .device_params
                .entry(device)
                .or_insert((granularity, default_slab_bytes));
            let bucket = state
                .buckets
                .entry((device, slab_bytes))
                .or_insert_with(SizeBucket::new);
            let reuse = count.min(bucket.free.len());
            let split_at = bucket.free.len() - reuse;
            let reused = bucket.free.split_off(split_at);
            state.counters.entry(device).or_default().2 += reuse as u64;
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
                pool: Arc::downgrade(&self.pool),
            };
            let mut fresh = Vec::with_capacity(missing);
            for _ in 0..missing {
                fresh.push(self.allocate_fresh(background, device, slab_bytes)?);
            }
            let fresh_count = fresh.len();
            let fresh_bytes: u64 = fresh.iter().map(|slab| slab.bytes() as u64).sum();
            {
                let mut state = lock(&self.pool);
                state
                    .device_params
                    .entry(device)
                    .or_insert((granularity, default_slab_bytes));
                state.counters.entry(device).or_default().0 += fresh_count as u64;
                let bucket = state
                    .buckets
                    .entry((device, slab_bytes))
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
            pool: Arc::downgrade(&self.pool),
        })
    }

    /// Exact physical slab bytes currently leased to `epoch` on `device`.
    pub fn epoch_bytes(&self, epoch: EpochId, device: DeviceId) -> u64 {
        lock(&self.pool)
            .epoch_bytes
            .get(&(epoch, device))
            .copied()
            .unwrap_or(0)
    }

    /// Exact physical slab bytes currently leased to `epoch` across all devices.
    pub fn epoch_total_bytes(&self, epoch: EpochId) -> u64 {
        lock(&self.pool)
            .epoch_bytes
            .iter()
            .filter(|&(&(id, _), _)| id == epoch)
            .map(|(_, &bytes)| bytes)
            .sum()
    }

    /// Snapshot of occupancy and allocation/reuse counters for `device`.
    pub fn stats(&self, device: DeviceId) -> SlabDeviceStats {
        lock(&self.pool).stats(device)
    }

    /// Releases parked free slabs on `device` back to the CUDA VMM driver (`cuMemRelease`) until
    /// at least `target_bytes` have been reclaimed or no free slabs remain on `device`, returning
    /// the exact physical byte count released.
    ///
    /// Releases largest size buckets first to minimize driver calls, performs all physical handle
    /// drops outside the pool mutex, and preserves `generation` so active [`SlabLease`]s owned by
    /// live epochs continue working and recycling normally.
    pub fn release_free(&self, device: DeviceId, target_bytes: u64) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        let (dropped_slabs, released_bytes) = {
            let mut state = lock(&self.pool);
            let mut slabs = Vec::new();
            let mut released_slabs = 0u64;
            let mut released_bytes = 0u64;
            for (&(bucket_dev, _), bucket) in state
                .buckets
                .range_mut((device, 0)..=(device, usize::MAX))
                .rev()
            {
                debug_assert_eq!(bucket_dev, device);
                while released_bytes < target_bytes {
                    let Some(slab) = bucket.free.pop() else {
                        break;
                    };
                    bucket.total_slabs = bucket.total_slabs.saturating_sub(1);
                    released_slabs += 1;
                    released_bytes = released_bytes.saturating_add(slab.bytes() as u64);
                    slabs.push(slab);
                }
                if released_bytes >= target_bytes {
                    break;
                }
            }
            if released_slabs > 0 {
                state.counters.entry(device).or_default().1 += released_slabs;
            }
            (slabs, released_bytes)
        };
        drop(dropped_slabs);
        released_bytes
    }

    /// Releases every parked free slab currently cached on `device` back to the CUDA VMM driver
    /// without affecting active [`SlabLease`]s, returning the exact physical byte count released.
    pub fn release_all_free(&self, device: DeviceId) -> u64 {
        self.release_free(device, u64::MAX)
    }

    /// Releases all free slabs on final runtime shutdown.
    pub fn clear(&self) {
        let dropped_slabs = {
            let mut state = lock(&self.pool);
            state.generation = state.generation.wrapping_add(1);
            let mut slabs = Vec::new();
            let mut released_by_device: BTreeMap<DeviceId, u64> = BTreeMap::new();
            for (&(device, _), bucket) in &mut state.buckets {
                let released = bucket.free.len();
                bucket.total_slabs = bucket.total_slabs.saturating_sub(released);
                *released_by_device.entry(device).or_default() += released as u64;
                slabs.append(&mut bucket.free);
            }
            for (device, released) in released_by_device {
                state.counters.entry(device).or_default().1 += released;
            }
            slabs
        };
        drop(dropped_slabs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAN: usize = 2 << 20;
    const DEV0: DeviceId = DeviceId(0);
    const DEV1: DeviceId = DeviceId(1);

    #[test]
    fn retiring_private_slabs_returns_their_bytes_without_refilling_the_free_list() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let pool = SlabPool::simulated(GRAN, 64 << 30, Some(4 * GRAN));
            let scope = crate::private::PrivateScope::new();
            let _entered = scope.enter();
            let bytes = (2 * GRAN) as u64;
            let reservation =
                crate::private::reserve(DEV0, bytes, crate::private::NvmlPresence::Excluded)
                    .unwrap();
            let private = pool
                .acquire_sized(background, EpochId(1), DEV0, GRAN, 2)
                .unwrap();
            let resident = pool
                .acquire_sized(background, EpochId(2), DEV0, GRAN, 1)
                .unwrap();
            let mut batch = crate::ReleasedSegments::empty();
            batch.retire_private(private, reservation);
            assert_eq!(scope.reserved_bytes(DEV0), bytes);
            batch.release().unwrap().wait(background).unwrap();
            assert_eq!(scope.reserved_bytes(DEV0), 0);
            assert_eq!(pool.epoch_bytes(EpochId(1), DEV0), 0);
            assert_eq!(
                pool.stats(DEV0).total_physical_bytes,
                resident.total_bytes()
            );
            assert_eq!(pool.stats(DEV0).free_bytes, 0);
            drop(resident);
            assert_eq!(pool.stats(DEV0).free_bytes, GRAN as u64);
        });
    }

    #[test]
    fn release_free_reclaims_largest_buckets_first_and_preserves_live_leases() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let pool = SlabPool::simulated(GRAN, 64 << 30, Some(4 * GRAN));

            // Populate two distinct size buckets on DEV0 and one bucket on DEV1.
            let small = pool
                .acquire_sized(background, EpochId(1), DEV0, GRAN, 2)
                .unwrap();
            let large = pool
                .acquire_sized(background, EpochId(1), DEV0, 4 * GRAN, 2)
                .unwrap();
            let active = pool
                .acquire_sized(background, EpochId(2), DEV0, 4 * GRAN, 1)
                .unwrap();
            let other_dev = pool
                .acquire_sized(background, EpochId(1), DEV1, 4 * GRAN, 1)
                .unwrap();

            // Return epoch 1's slabs to the free lists while keeping epoch 2's lease active.
            drop(small);
            drop(large);
            drop(other_dev);

            let before = pool.stats(DEV0);
            assert_eq!(before.total_slabs, 5);
            assert_eq!(before.free_slabs, 4);
            assert_eq!(before.leased_slabs, 1);
            assert_eq!(before.free_bytes, (2 * GRAN + 8 * GRAN) as u64);
            assert_eq!(before.driver_releases, 0);

            // Zero target is a no-op.
            assert_eq!(pool.release_free(DEV0, 0), 0);
            assert_eq!(pool.stats(DEV0).driver_releases, 0);

            // Request 5 * GRAN: must drain the two 4 * GRAN slabs first (8 * GRAN >= 5 * GRAN),
            // leaving both 1 * GRAN slabs warm and DEV1 completely untouched.
            let freed = pool.release_free(DEV0, (5 * GRAN) as u64);
            assert_eq!(freed, (8 * GRAN) as u64);

            let mid = pool.stats(DEV0);
            assert_eq!(mid.total_slabs, 3);
            assert_eq!(mid.free_slabs, 2);
            assert_eq!(mid.leased_slabs, 1);
            assert_eq!(mid.free_bytes, (2 * GRAN) as u64);
            assert_eq!(mid.leased_bytes, (4 * GRAN) as u64);
            assert_eq!(mid.driver_releases, 2);
            assert_eq!(pool.stats(DEV1).free_slabs, 1);

            // Because `generation` was preserved, dropping the active lease recycles its slab back
            // into the free list rather than releasing it to the driver.
            drop(active);
            let after_return = pool.stats(DEV0);
            assert_eq!(after_return.leased_slabs, 0);
            assert_eq!(after_return.free_slabs, 3);
            assert_eq!(after_return.free_bytes, (6 * GRAN) as u64);
            assert_eq!(after_return.driver_releases, 2);

            // `release_all_free` drains all remaining parked slabs on DEV0 without affecting DEV1.
            let freed_rest = pool.release_all_free(DEV0);
            assert_eq!(freed_rest, (6 * GRAN) as u64);
            let final_dev0 = pool.stats(DEV0);
            assert_eq!(final_dev0.total_slabs, 0);
            assert_eq!(final_dev0.free_slabs, 0);
            assert_eq!(final_dev0.total_physical_bytes, 0);
            assert_eq!(final_dev0.driver_releases, 5);
            assert_eq!(pool.stats(DEV1).free_slabs, 1);
            assert_eq!(pool.stats(DEV1).driver_releases, 0);
        })
    }
}

//! Process-lifetime, NUMA-aware page-locked host storage ([`PinnedBuffer`]).
//!
//! Calling `cuMemHostAlloc` or `cuMemFreeHost` during live serving acquires `libcuda.so`'s global
//! context/memory lock and Linux `mm->mmap_lock`, and `cuMemFreeHost` implicitly synchronizes
//! in-flight GPU work across contexts. Portable, device-mapped pinned slabs
//! (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) are allocated per NUMA domain (pre-warmed
//! by its holders via [`reserve_pinned`]) and retained for the lifetime of the process (released on
//! [`crate::PrimaryContext::reset_all`]).
//!
//! Sub-allocations are 256-byte aligned and carved directly from each slab's coalescing free list;
//! dropping a [`PinnedBuffer`] returns its span to its owning slab immediately with zero CUDA
//! driver calls and zero deferred reclaim queueing.

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use crate::Background;
use crate::driver::{driver, in_context};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, PrimaryContext, Result, lock, reclaim};

/// Sub-allocation alignment matching CUDA's guaranteed alignment for DMA and device-mapped host
/// pointers (`256` bytes).
const SLAB_ALIGNMENT: usize = crate::memory::private::ALIGNMENT;

/// OS hugepage / minimum backing slab alignment (`2 MiB`) so small initial allocations amortize
/// into a single portable DMA slab instead of fragmenting into tiny `cuMemHostAlloc` calls.
const MIN_BACKING_SLAB_BYTES: usize = 2 << 20;

/// One contiguous page-locked host backing slab and its coalescing free list.
///
/// The process domain map retains an `Arc<Slab>` until [`PrimaryContext::reset_all`], so dropping
/// individual [`PinnedBuffer`]s never invokes `cuMemFreeHost`.
struct Slab {
    context: Option<PrimaryContext>,
    pointer: NonNull<u8>,
    device_address: u64,
    capacity: usize,
    /// Advisory device affinity (`DeviceId::0`, or `-1` when unassigned) used by
    /// [`PinnedBuffer::carve`] to steer each device's carves into its own slab before spilling
    /// into sibling slabs of the same NUMA domain.
    preferred_device: AtomicI32,
    /// Sorted, non-overlapping, non-adjacent free runs `(offset, length)`.
    free: Mutex<Vec<(usize, usize)>>,
    /// Owned host vector used exclusively by pure-CPU unit tests without a CUDA driver.
    #[cfg(test)]
    _mock_storage: Option<Vec<u8>>,
}

// SAFETY: `pointer` owns a contiguous pinned host range valid across all threads until every
// `Arc<Slab>` drops; disjoint sub-ranges are enforced by `self.free`.
unsafe impl Send for Slab {}
// SAFETY: immutable base pointer/device address/capacity metadata is safe to share; `free` is
// synchronized by its `Mutex`.
unsafe impl Sync for Slab {}

impl Slab {
    /// Carves `aligned_bytes` from the smallest fitting free run (best-fit) so small carves do
    /// not fragment larger contiguous runs.
    fn try_alloc(&self, aligned_bytes: usize) -> Option<usize> {
        let mut free = lock(&self.free);
        let idx = free
            .iter()
            .enumerate()
            .filter(|&(_, &(_, len))| len >= aligned_bytes)
            .min_by_key(|&(_, &(_, len))| len)?
            .0;
        let (offset, len) = free[idx];
        if len == aligned_bytes {
            free.remove(idx);
        } else {
            free[idx] = (offset + aligned_bytes, len - aligned_bytes);
        }
        Some(offset)
    }

    /// Returns the length of the smallest free run in this slab that fits `aligned_bytes`, if any.
    fn best_fit_len(&self, aligned_bytes: usize) -> Option<usize> {
        lock(&self.free)
            .iter()
            .filter(|&&(_, len)| len >= aligned_bytes)
            .map(|&(_, len)| len)
            .min()
    }

    /// Snapshots all currently free run lengths in this slab.
    fn free_run_lengths(&self) -> Vec<usize> {
        lock(&self.free).iter().map(|&(_, len)| len).collect()
    }

    fn release(&self, offset: usize, aligned_bytes: usize) {
        debug_assert!(offset + aligned_bytes <= self.capacity);
        let mut free = lock(&self.free);
        let pos = free.partition_point(|&(start, _)| start < offset);
        let merge_prev = pos > 0 && free[pos - 1].0 + free[pos - 1].1 == offset;
        let merge_next = pos < free.len() && offset + aligned_bytes == free[pos].0;

        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = free[pos].1;
                free[pos - 1].1 += aligned_bytes + next_len;
                free.remove(pos);
            }
            (true, false) => {
                free[pos - 1].1 += aligned_bytes;
            }
            (false, true) => {
                free[pos].0 = offset;
                free[pos].1 += aligned_bytes;
            }
            (false, false) => {
                free.insert(pos, (offset, aligned_bytes));
            }
        }
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        let Some(context) = self.context.take() else {
            return;
        };
        if reclaim::discarding() {
            return;
        }
        // `cuMemFreeHost` holds the driver's resource lock: it runs on the release thread.
        let pointer = self.pointer.as_ptr() as usize;
        reclaim::defer(move |background| {
            in_context(context.raw(), |driver| {
                let gate = crate::driver_gate::enter_driver_op(background, "cuMemFreeHost");
                // SAFETY: `pointer` was allocated by `cuMemHostAlloc` in `context` and every
                // `PinnedBuffer` holding an `Arc<Slab>` has already dropped.
                driver.check(
                    unsafe { driver.mem_free_host(&gate, pointer as *mut std::ffi::c_void) },
                    "cuMemFreeHost",
                )
            })
        });
    }
}

/// Identifies the NUMA locality domain for a GPU device so GPUs sharing a socket share one
/// portable pinned slab pool with local memory affinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DomainKey {
    NumaNode(u32),
    Device(DeviceId),
}

fn domain_key(device: DeviceId) -> DomainKey {
    if let Ok(node) = device.attribute(crate::DeviceAttribute::HostNumaId)
        && let Ok(node) = u32::try_from(node)
    {
        return DomainKey::NumaNode(node);
    }
    DomainKey::Device(device)
}

#[cfg(target_os = "linux")]
fn prefer_numa_node(pointer: *mut u8, bytes: usize, node: u32) {
    const MPOL_PREFERRED: libc::c_int = 1;
    const MPOL_MF_MOVE: libc::c_uint = 1 << 1;

    let word = (node as usize) / 64;
    let bit = (node as usize) % 64;
    let mut mask = [0_u64; 16];
    if word >= mask.len() {
        return;
    }
    mask[word] = 1_u64 << bit;
    let maxnode = (mask.len() * 64) as libc::c_ulong;
    // SAFETY: `pointer` spans `bytes` valid mapped bytes owned by the newly allocated slab, and
    // `mask` has `maxnode` bits. `mbind` is advisory and non-destructive.
    unsafe {
        let _ = libc::syscall(
            libc::SYS_mbind,
            pointer.cast::<libc::c_void>(),
            bytes,
            MPOL_PREFERRED,
            mask.as_ptr(),
            maxnode,
            MPOL_MF_MOVE,
        );
    }
}

fn allocate_cuda_slab(
    background: &Background,
    device: DeviceId,
    key: DomainKey,
    bytes: usize,
) -> Result<Arc<Slab>> {
    let context = PrimaryContext::retain(device)?;
    let _guard = context.enter()?;
    let driver = driver()?;

    let mut pointer = std::ptr::null_mut();
    {
        let gate = crate::driver_gate::enter_driver_op(background, "cuMemHostAlloc");
        driver.check(
            // SAFETY: the driver writes a newly allocated portable, device-mapped pinned host
            // pointer into `pointer`.
            unsafe {
                driver.mem_host_alloc(
                    &gate,
                    &mut pointer,
                    bytes,
                    sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
                )
            },
            "cuMemHostAlloc",
        )?;
    }
    let pointer = NonNull::new(pointer.cast::<u8>())
        .ok_or_else(|| Error::invalid("cuMemHostAlloc returned a null pointer"))?;

    #[cfg(target_os = "linux")]
    if let DomainKey::NumaNode(node) = key {
        prefer_numa_node(pointer.as_ptr(), bytes, node);
    }

    let mut device_address = 0_u64;
    if let Err(error) = driver.check(
        // SAFETY: `pointer` is a live `CU_MEMHOSTALLOC_DEVICEMAP` allocation in `context`.
        unsafe {
            (driver.mem_host_get_device_pointer)(&mut device_address, pointer.as_ptr().cast(), 0)
        },
        "cuMemHostGetDevicePointer_v2",
    ) {
        let gate = crate::driver_gate::enter_driver_op(background, "cuMemFreeHost");
        // SAFETY: release the slab we just allocated before returning the error.
        let _ = unsafe { driver.mem_free_host(&gate, pointer.as_ptr().cast()) };
        return Err(error);
    }

    Ok(Arc::new(Slab {
        context: Some(context),
        pointer,
        device_address,
        capacity: bytes,
        preferred_device: AtomicI32::new(device.0),
        free: Mutex::new(vec![(0, bytes)]),
        #[cfg(test)]
        _mock_storage: None,
    }))
}

struct DomainPool {
    /// Backing slabs for [`PinnedBuffer::new`] (background allocations), isolated from
    /// `reserved_slabs` so background allocations never steal from live [`PinnedReservation`]s
    /// or distort reservation sizing.
    general_slabs: Vec<Arc<Slab>>,
    /// Backing slabs for [`reserve_pinned`] and [`PinnedBuffer::carve`].
    reserved_slabs: Vec<Arc<Slab>>,
    /// Active [`PinnedReservation`]s in this NUMA domain, keyed by monotonic reservation id:
    /// `(device, aligned_bytes)`.
    reservations: BTreeMap<u64, (DeviceId, usize)>,
    next_reservation_id: u64,
    /// Serializes `reserve_pinned` slab allocation within this NUMA domain without holding the
    /// global `DOMAINS` mutex across `cuMemHostAlloc`.
    warm_lock: Arc<Mutex<()>>,
}

impl Default for DomainPool {
    fn default() -> Self {
        Self {
            general_slabs: Vec::new(),
            reserved_slabs: Vec::new(),
            reservations: BTreeMap::new(),
            next_reservation_id: 0,
            warm_lock: Arc::new(Mutex::new(())),
        }
    }
}

static DOMAINS: LazyLock<Mutex<BTreeMap<DomainKey, DomainPool>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

/// Drops every NUMA pinned-memory domain pool during [`crate::PrimaryContext::reset_all`].
pub(crate) fn clear_domains() {
    let drained = std::mem::take(&mut *lock(&DOMAINS));
    drop(drained);
}

/// Plans how all `active` reservations (each `(device, aligned_bytes, is_new)`) fit into the
/// current free runs of `slabs`.
///
/// Returns `(unplaced_bytes_sum, new_reservation_slab_index)`.
///
/// Every live [`PinnedBuffer`] (including long-lived buffers retained across batches such as
/// readback turns) is already absent from `slab.free`, so simulating best-fit decreasing over
/// `slab.free` guarantees both that already-carved bytes are accounted for and that each active
/// reservation has a single contiguous free span in some slab.
fn plan_reservation_packing(
    slabs: &[Arc<Slab>],
    mut active: Vec<(DeviceId, usize, bool)>,
) -> (usize, Option<usize>) {
    let mut slab_runs: Vec<(i32, Vec<usize>, Vec<DeviceId>)> = slabs
        .iter()
        .map(|slab| {
            (
                slab.preferred_device.load(Ordering::Relaxed),
                slab.free_run_lengths(),
                Vec::new(),
            )
        })
        .collect();

    // Place largest reservations first (Best-Fit Decreasing).
    active.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut unplaced_sum = 0usize;
    let mut new_slab_idx = None;

    for (res_dev, res_bytes, is_new) in active {
        // First look for the tightest fitting free run on a slab already preferring `res_dev`.
        let mut best: Option<(usize, usize, usize)> = None; // (slab_idx, run_idx, run_len)
        for (slab_idx, (pref, runs, _)) in slab_runs.iter().enumerate() {
            if *pref != res_dev.0 {
                continue;
            }
            for (run_idx, &len) in runs.iter().enumerate() {
                if len >= res_bytes && best.is_none_or(|(_, _, best_len)| len < best_len) {
                    best = Some((slab_idx, run_idx, len));
                }
            }
        }
        // Fallback: tightest fitting free run across all slabs in the NUMA domain.
        if best.is_none() {
            for (slab_idx, (_, runs, _)) in slab_runs.iter().enumerate() {
                for (run_idx, &len) in runs.iter().enumerate() {
                    if len >= res_bytes && best.is_none_or(|(_, _, best_len)| len < best_len) {
                        best = Some((slab_idx, run_idx, len));
                    }
                }
            }
        }

        if let Some((slab_idx, run_idx, _)) = best {
            slab_runs[slab_idx].1[run_idx] -= res_bytes;
            slab_runs[slab_idx].2.push(res_dev);
            if is_new {
                new_slab_idx = Some(slab_idx);
            }
        } else {
            unplaced_sum = unplaced_sum.saturating_add(res_bytes);
        }
    }

    // Re-tag an idle/sibling slab to the new reservation's device only when no other device was
    // placed into that same slab, keeping concurrent devices separated into disjoint slabs.
    let retag = new_slab_idx.filter(|&idx| {
        let owners = &slab_runs[idx].2;
        owners.iter().all(|&d| d == owners[0])
    });
    (unplaced_sum, retag)
}

/// Adds a reservation of `bytes` (rounded up to the slab alignment) for `device` to its NUMA
/// domain `key` in `domains`, growing `reserved_slabs` through `allocate` whenever the actual free
/// runs in existing reserved slabs cannot contiguously hold all live reservations plus this one.
/// Returns `(reservation_id, aligned_bytes)`, which [`release_in`] gives back.
fn reserve_in(
    domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
    device: DeviceId,
    key: DomainKey,
    bytes: usize,
    allocate: impl FnOnce(DeviceId, DomainKey, usize) -> Result<Arc<Slab>>,
) -> Result<(u64, usize)> {
    if bytes == 0 {
        return Ok((0, 0));
    }
    let aligned = bytes
        .checked_next_multiple_of(SLAB_ALIGNMENT)
        .ok_or_else(|| Error::invalid("pinned reservation size overflows"))?;
    let warm_lock = Arc::clone(&lock(domains).entry(key).or_default().warm_lock);
    let _warm_guard = lock(&warm_lock);

    let (slabs, active) = {
        let guard = lock(domains);
        let Some(pool) = guard.get(&key) else {
            unreachable!("domain pool entry was initialized when acquiring warm_lock");
        };
        let slabs = pool.reserved_slabs.clone();
        let mut active: Vec<(DeviceId, usize, bool)> = pool
            .reservations
            .values()
            .map(|&(dev, size)| (dev, size, false))
            .collect();
        active.push((device, aligned, true));
        (slabs, active)
    };

    let (unplaced_sum, retag_slab) = plan_reservation_packing(&slabs, active);

    let new_slab = if unplaced_sum > 0 {
        let slab_bytes = unplaced_sum
            .max(MIN_BACKING_SLAB_BYTES)
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or_else(|| Error::invalid("pinned slab size overflows address space"))?;
        let slab = allocate(device, key, slab_bytes)?;
        slab.preferred_device.store(device.0, Ordering::Relaxed);
        Some(slab)
    } else {
        if let Some(idx) = retag_slab {
            slabs[idx]
                .preferred_device
                .store(device.0, Ordering::Relaxed);
        }
        None
    };

    let mut guard = lock(domains);
    let pool = guard.entry(key).or_default();
    if let Some(slab) = new_slab {
        pool.reserved_slabs.push(slab);
    }
    pool.next_reservation_id = pool.next_reservation_id.wrapping_add(1).max(1);
    let id = pool.next_reservation_id;
    pool.reservations.insert(id, (device, aligned));
    Ok((id, aligned))
}

/// Gives back reservation `id` in its NUMA domain `key`; the slabs stay, for the next reservation,
/// and no driver call is made.
fn release_in(domains: &Mutex<BTreeMap<DomainKey, DomainPool>>, key: DomainKey, id: u64) {
    if id == 0 {
        return;
    }
    let mut guard = lock(domains);
    if let Some(pool) = guard.get_mut(&key) {
        pool.reservations.remove(&id);
    }
}

/// Page-locked host storage reserved for `device` in its NUMA domain's pool ([`reserve_pinned`]):
/// while it lives, the pool holds its bytes beside every other live reservation of the domain, so
/// [`PinnedBuffer::carve`] finds room for what its holder carves. Dropping it gives the bytes back
/// to the pool without a driver call.
#[derive(Debug)]
pub struct PinnedReservation {
    id: u64,
    key: DomainKey,
    aligned: usize,
}

impl PinnedReservation {
    /// The bytes the reservation holds, rounded up to the pool's alignment.
    pub fn bytes(&self) -> usize {
        self.aligned
    }
}

impl Drop for PinnedReservation {
    fn drop(&mut self) {
        release_in(&DOMAINS, self.key, self.id);
    }
}

/// Reserves `bytes` of page-locked host storage for `device` in its NUMA domain's pool, growing
/// the pool (`cuMemHostAlloc`) when the live reservations of the domain need more than it holds.
///
/// Reservations add up: each holder (a rank's steps, a batch in flight, another epoch's rank on
/// the same device) reserves what it carves, and the pool holds the sum, so no holder carves into
/// another's room. A holder that carves only ([`PinnedBuffer::carve`]) never calls the driver.
///
/// # Errors
///
/// When the driver refuses the page-locked storage.
pub fn reserve_pinned(
    background: &Background,
    device: DeviceId,
    bytes: usize,
) -> Result<PinnedReservation> {
    let key = domain_key(device);
    let (id, aligned) = reserve_in(&DOMAINS, device, key, bytes, |device, key, bytes| {
        allocate_cuda_slab(background, device, key, bytes)
    })?;
    Ok(PinnedReservation { id, key, aligned })
}

/// Device-mapped page-locked host storage (`cuMemHostAlloc`, portable and device-mapped across
/// contexts), sub-allocated directly from a process-lifetime NUMA-local [`Slab`].
///
/// The buffer is addressable both by DMA copies and directly by device kernels via
/// [`Self::device_address`]. Dropping returns its 256-byte-aligned span to its owning slab's
/// coalescing free list immediately without calling `cuMemFreeHost` or queuing deferred CUDA work.
pub struct PinnedBuffer {
    slab: Arc<Slab>,
    offset: usize,
    aligned: usize,
    len: usize,
    pointer: NonNull<u8>,
    device_address: u64,
}

// SAFETY: `pointer` addresses an exclusively owned sub-range of a thread-safe `Slab`.
unsafe impl Send for PinnedBuffer {}
// SAFETY: shared references expose only immutable address/length metadata; host views require
// caller exclusion of concurrent DMA races.
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    fn from_slab(slab: Arc<Slab>, offset: usize, aligned: usize, len: usize) -> Self {
        debug_assert!(offset + aligned <= slab.capacity);
        // SAFETY: `offset < slab.capacity` within the single contiguous backing allocation.
        let raw_ptr = unsafe { slab.pointer.as_ptr().add(offset) };
        let pointer = NonNull::new(raw_ptr).unwrap_or(slab.pointer);
        let device_address = slab.device_address + offset as u64;
        Self {
            slab,
            offset,
            aligned,
            len,
            pointer,
            device_address,
        }
    }

    /// Carves `bytes` of device-mapped page-locked host storage from `device`'s NUMA-local
    /// general slab pool, allocating another slab (`cuMemHostAlloc`) when the pool has no room.
    pub fn new(background: &Background, device: DeviceId, bytes: usize) -> Result<Self> {
        let (aligned, key) = Self::request(device, bytes)?;
        let (carved, total_bytes) = Self::carve_from_general(&DOMAINS, key, aligned, bytes);
        if let Some(carved) = carved {
            return Ok(carved);
        }

        let floor = aligned
            .max(MIN_BACKING_SLAB_BYTES)
            .checked_next_power_of_two()
            .ok_or_else(|| Error::invalid("pinned slab size overflows address space"))?;
        let geometric = total_bytes.checked_next_power_of_two().unwrap_or(floor);
        let slab_bytes = floor.max(geometric);

        let slab = allocate_cuda_slab(background, device, key, slab_bytes)?;
        let offset = slab
            .try_alloc(aligned)
            .ok_or_else(|| Error::invalid("fresh pinned slab did not satisfy its first slice"))?;
        lock(&DOMAINS)
            .entry(key)
            .or_default()
            .general_slabs
            .push(Arc::clone(&slab));
        Ok(Self::from_slab(slab, offset, aligned, bytes))
    }

    /// Carves `bytes` from the slabs `device`'s NUMA domain already holds ([`reserve_pinned`]),
    /// without calling the driver, so any thread may: a thread that serves steps stages its host
    /// copies here. The owner of the staging reserves the pool beforehand for what it will carve.
    ///
    /// # Errors
    ///
    /// [`Error::PinnedReserve`] when the reserved slabs hold no free span of `bytes`: the owner
    /// reserved less than it carves.
    pub fn carve(device: DeviceId, bytes: usize) -> Result<Self> {
        let (aligned, key) = Self::request(device, bytes)?;
        match Self::carve_from_reserved(&DOMAINS, device, key, aligned, bytes) {
            (Some(carved), _) => Ok(carved),
            (None, reserved) => Err(Error::PinnedReserve {
                device,
                bytes,
                reserved,
            }),
        }
    }

    /// The aligned length of a request of `bytes` on `device`, and `device`'s NUMA domain.
    fn request(device: DeviceId, bytes: usize) -> Result<(usize, DomainKey)> {
        if bytes == 0 {
            return Err(Error::invalid("allocation size must be positive"));
        }
        let aligned = bytes
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or_else(|| Error::invalid("pinned allocation size overflows"))?;
        Ok((aligned, domain_key(device)))
    }

    /// Carves `aligned` bytes from `slabs` using best-fit, preferring slabs whose
    /// `preferred_device` matches `preferred` (if `Some`) before falling back to all other slabs.
    fn carve_from_slabs(
        slabs: &[Arc<Slab>],
        preferred: Option<DeviceId>,
        aligned: usize,
        bytes: usize,
    ) -> Option<Self> {
        let try_subset = |match_preferred: bool| -> Option<Self> {
            // Order candidate slabs by smallest fitting free run so small carves pack into small
            // gaps instead of fragmenting large contiguous slabs.
            let mut candidates: Vec<(usize, usize)> = slabs
                .iter()
                .enumerate()
                .filter(|(_, slab)| {
                    let is_pref = preferred
                        .is_some_and(|dev| slab.preferred_device.load(Ordering::Relaxed) == dev.0);
                    is_pref == match_preferred
                })
                .filter_map(|(idx, slab)| slab.best_fit_len(aligned).map(|len| (idx, len)))
                .collect();
            candidates.sort_unstable_by_key(|&(_, len)| len);
            for (idx, _) in candidates {
                if let Some(offset) = slabs[idx].try_alloc(aligned) {
                    return Some(Self::from_slab(
                        Arc::clone(&slabs[idx]),
                        offset,
                        aligned,
                        bytes,
                    ));
                }
            }
            None
        };

        if preferred.is_some()
            && let Some(carved) = try_subset(true)
        {
            return Some(carved);
        }
        try_subset(false)
    }

    /// A span of `aligned` bytes carved from `key`'s general slabs, and their total bytes.
    fn carve_from_general(
        domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
        key: DomainKey,
        aligned: usize,
        bytes: usize,
    ) -> (Option<Self>, usize) {
        let (existing, total_bytes): (Vec<Arc<Slab>>, usize) = {
            let guard = lock(domains);
            match guard.get(&key) {
                Some(pool) => (
                    pool.general_slabs.clone(),
                    pool.general_slabs.iter().map(|s| s.capacity).sum(),
                ),
                None => (Vec::new(), 0),
            }
        };
        (
            Self::carve_from_slabs(&existing, None, aligned, bytes),
            total_bytes,
        )
    }

    /// A span of `aligned` bytes carved from `key`'s reserved slabs, and their total bytes.
    fn carve_from_reserved(
        domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
        device: DeviceId,
        key: DomainKey,
        aligned: usize,
        bytes: usize,
    ) -> (Option<Self>, usize) {
        let (existing, total_bytes): (Vec<Arc<Slab>>, usize) = {
            let guard = lock(domains);
            match guard.get(&key) {
                Some(pool) => (
                    pool.reserved_slabs.clone(),
                    pool.reserved_slabs.iter().map(|s| s.capacity).sum(),
                ),
                None => (Vec::new(), 0),
            }
        };
        (
            Self::carve_from_slabs(&existing, Some(device), aligned, bytes),
            total_bytes,
        )
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }

    /// The host-side address as DMA copy operands take it.
    pub fn address(&self) -> u64 {
        self.pointer.as_ptr() as u64
    }

    /// The device-mapped address (`cuMemHostGetDevicePointer_v2`) directly readable by GPU
    /// kernels without an intermediate host-to-device copy.
    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the region holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes as a host slice.
    ///
    /// # Safety
    ///
    /// No device copy or kernel is writing this buffer.
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: the caller guarantees no concurrent device write; the buffer owns `self.len`
        // bytes.
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.len) }
    }

    /// The bytes as a mutable host slice.
    ///
    /// # Safety
    ///
    /// No device copy or kernel is reading or writing this buffer.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` excludes other host borrows; the caller guarantees no concurrent
        // device access.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.len) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        self.slab.release(self.offset, self.aligned);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_slab(bytes: usize) -> Arc<Slab> {
        let mut storage = vec![0_u8; bytes];
        let pointer = NonNull::new(storage.as_mut_ptr()).expect("non-null vec");
        Arc::new(Slab {
            context: None,
            pointer,
            device_address: 0x1_0000_0000,
            capacity: bytes,
            preferred_device: AtomicI32::new(-1),
            free: Mutex::new(vec![(0, bytes)]),
            _mock_storage: Some(storage),
        })
    }

    #[test]
    fn free_list_allocates_splits_and_coalesces_adjacent_runs() {
        let slab = mock_slab(4096);
        let a = slab.try_alloc(512).unwrap();
        let b = slab.try_alloc(512).unwrap();
        let c = slab.try_alloc(1024).unwrap();
        assert_eq!((a, b, c), (0, 512, 1024));

        // Release middle, then left (merges left+mid), then right (merges all into single run).
        slab.release(b, 512);
        assert_eq!(*lock(&slab.free), vec![(512, 512), (2048, 2048)]);
        slab.release(a, 512);
        assert_eq!(*lock(&slab.free), vec![(0, 1024), (2048, 2048)]);
        slab.release(c, 1024);
        assert_eq!(*lock(&slab.free), vec![(0, 4096)]);
    }

    #[test]
    fn pinned_buffer_carves_reuses_and_preserves_alignment() {
        let slab = mock_slab(4096);
        let alloc = |bytes: usize| -> PinnedBuffer {
            let aligned = bytes.next_multiple_of(SLAB_ALIGNMENT);
            let off = slab.try_alloc(aligned).expect("fits in slab");
            PinnedBuffer::from_slab(Arc::clone(&slab), off, aligned, bytes)
        };

        let mut s1 = alloc(300);
        let s2 = alloc(500);
        assert_eq!(s1.len(), 300);
        assert_eq!(s2.len(), 500);
        assert_eq!(s1.device_address(), 0x1_0000_0000);
        assert_eq!(s2.device_address(), 0x1_0000_0000 + 512);

        // SAFETY: test owns `s1` exclusively with no device access.
        unsafe {
            s1.as_mut_slice().fill(0x5A);
            assert!(s1.as_slice().iter().all(|&b| b == 0x5A));
        }

        // Dropping both returns all spans to the slab so a full-slab buffer succeeds immediately.
        drop(s1);
        drop(s2);
        let full = alloc(4096);
        assert_eq!(full.device_address(), 0x1_0000_0000);
        drop(full);
        assert_eq!(*lock(&slab.free), vec![(0, 4096)]);
    }

    #[test]
    fn reservations_of_concurrent_ranks_add_up_and_released_ones_are_reused() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let per_rank = MIN_BACKING_SLAB_BYTES / 2;
        let alloc_calls = AtomicUsize::new(0);
        let barrier = Barrier::new(4);
        let capacity = |domains: &Mutex<BTreeMap<DomainKey, DomainPool>>| -> usize {
            lock(domains).get(&key).map_or(0, |pool| {
                pool.reserved_slabs.iter().map(|s| s.capacity).sum()
            })
        };

        // 4 distinct GPUs on the same NUMA domain reserving `MIN_BACKING_SLAB_BYTES / 2` each at
        // once serialize under the domain lock: the pool holds their sum, `2 * MIN`, in exactly 2
        // backing slabs (never 4 slabs and never 1 under-provisioned slab).
        std::thread::scope(|scope| {
            let (domains_ref, alloc_ref, barrier_ref) = (&domains, &alloc_calls, &barrier);
            for dev in 0..4i32 {
                scope.spawn(move || {
                    barrier_ref.wait();
                    reserve_in(domains_ref, DeviceId(dev), key, per_rank, |_, _, bytes| {
                        alloc_ref.fetch_add(1, Ordering::SeqCst);
                        Ok(mock_slab(bytes))
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(capacity(&domains), 4 * per_rank);
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 2);

        // A second holder on a device that holds a reservation adds to it rather than sharing it.
        let (second_id, _) = reserve_in(&domains, DeviceId(0), key, per_rank, |_, _, bytes| {
            alloc_calls.fetch_add(1, Ordering::SeqCst);
            Ok(mock_slab(bytes))
        })
        .unwrap();
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 3);
        assert!(capacity(&domains) >= 5 * per_rank);

        // Released bytes stay in the pool: reserving them again calls no allocator.
        release_in(&domains, key, second_id);
        reserve_in(&domains, DeviceId(1), key, per_rank, |_, _, _| {
            unreachable!("the released reservation's bytes are in the pool")
        })
        .unwrap();
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn reserved_carves_are_isolated_from_general_slabs_and_retained_buffers() {
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let small = 112_384;
        let large = 4 * MIN_BACKING_SLAB_BYTES;
        let step_total = small + large;

        // Pre-populate general slabs (simulating startup `PinnedBuffer::new` allocations).
        // `reserve_in` must not count general slabs toward reserved capacity or split the new
        // reservation into a slab smaller than `large`.
        lock(&domains)
            .entry(key)
            .or_default()
            .general_slabs
            .push(mock_slab(MIN_BACKING_SLAB_BYTES));

        let (r0, _) = reserve_in(&domains, DeviceId(0), key, step_total, |_, _, bytes| {
            Ok(mock_slab(bytes))
        })
        .unwrap();

        // Carve a long-lived buffer (e.g. a cached readback turn) and release the batch's
        // reservation while keeping the carved buffer alive.
        let retained_dev0 =
            PinnedBuffer::carve_from_reserved(&domains, DeviceId(0), key, large, large)
                .0
                .expect("first large carve must succeed despite pre-existing general slab");
        release_in(&domains, key, r0);

        // A sibling device on the same NUMA domain reserves `step_total`: even though total
        // reserved slab capacity is `>= step_total`, `retained_dev0` still occupies the first
        // slab, so `reserve_in` must allocate a fresh contiguous slab.
        let (r1, _) = reserve_in(&domains, DeviceId(1), key, step_total, |_, _, bytes| {
            Ok(mock_slab(bytes))
        })
        .unwrap();
        let retained_dev1 =
            PinnedBuffer::carve_from_reserved(&domains, DeviceId(1), key, large, large)
                .0
                .expect("sibling large carve must succeed while dev0 retains its buffer");
        release_in(&domains, key, r1);

        // Two concurrent devices on the same NUMA domain both carving `small` first and `large`
        // second must not fragment each other's contiguous slabs.
        let (c0, _) = reserve_in(&domains, DeviceId(0), key, step_total, |_, _, bytes| {
            Ok(mock_slab(bytes))
        })
        .unwrap();
        let (c1, _) = reserve_in(&domains, DeviceId(1), key, step_total, |_, _, bytes| {
            Ok(mock_slab(bytes))
        })
        .unwrap();
        let s0 = PinnedBuffer::carve_from_reserved(&domains, DeviceId(0), key, small, small)
            .0
            .expect("dev0 small carve");
        let s1 = PinnedBuffer::carve_from_reserved(&domains, DeviceId(1), key, small, small)
            .0
            .expect("dev1 small carve");
        let l0 = PinnedBuffer::carve_from_reserved(&domains, DeviceId(0), key, large, large)
            .0
            .expect("dev0 large carve after concurrent small carves");
        let l1 = PinnedBuffer::carve_from_reserved(&domains, DeviceId(1), key, large, large)
            .0
            .expect("dev1 large carve after concurrent small carves");

        drop((l0, l1, s0, s1, retained_dev0, retained_dev1));
        release_in(&domains, key, c0);
        release_in(&domains, key, c1);
    }
}

//! Process-lifetime, NUMA-aware page-locked host storage ([`PinnedBuffer`]).
//!
//! Calling `cuMemHostAlloc` or `cuMemFreeHost` during live serving acquires `libcuda.so`'s global
//! context/memory lock and Linux `mm->mmap_lock`, and `cuMemFreeHost` implicitly synchronizes
//! in-flight GPU work across contexts. Portable, device-mapped pinned slabs
//! (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) are allocated per NUMA domain (pre-warmed
//! at startup via [`warm_pinned`]) and retained for the lifetime of the process (released on
//! [`crate::PrimaryContext::reset_all`]).
//!
//! Sub-allocations are 256-byte aligned and carved directly from each slab's coalescing free list;
//! dropping a [`PinnedBuffer`] returns its span to its owning slab immediately with zero CUDA
//! driver calls and zero deferred reclaim queueing.

use std::collections::BTreeMap;
use std::ptr::NonNull;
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
    fn try_alloc(&self, aligned_bytes: usize) -> Option<usize> {
        let mut free = lock(&self.free);
        let idx = free.iter().position(|&(_, len)| len >= aligned_bytes)?;
        let (offset, len) = free[idx];
        if len == aligned_bytes {
            free.remove(idx);
        } else {
            free[idx] = (offset + aligned_bytes, len - aligned_bytes);
        }
        Some(offset)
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
                let _gate = crate::driver_gate::enter_driver_op(background, "cuMemFreeHost");
                // SAFETY: `pointer` was allocated by `cuMemHostAlloc` in `context` and every
                // `PinnedBuffer` holding an `Arc<Slab>` has already dropped.
                driver.check(
                    unsafe { driver.mem_free_host(pointer as *mut std::ffi::c_void) },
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
        let _gate = crate::driver_gate::enter_driver_op(background, "cuMemHostAlloc");
        driver.check(
            // SAFETY: the driver writes a newly allocated portable, device-mapped pinned host
            // pointer into `pointer`.
            unsafe {
                driver.mem_host_alloc(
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
        let _gate = crate::driver_gate::enter_driver_op(background, "cuMemFreeHost");
        // SAFETY: release the slab we just allocated before returning the error.
        let _ = unsafe { driver.mem_free_host(pointer.as_ptr().cast()) };
        return Err(error);
    }

    Ok(Arc::new(Slab {
        context: Some(context),
        pointer,
        device_address,
        capacity: bytes,
        free: Mutex::new(vec![(0, bytes)]),
        #[cfg(test)]
        _mock_storage: None,
    }))
}

struct DomainPool {
    slabs: Vec<Arc<Slab>>,
    /// Per-device warmup peak byte reservations declared by ranks sharing this NUMA domain.
    warmed_by_device: BTreeMap<DeviceId, usize>,
    /// Serializes `warm_pinned` slab allocation within this NUMA domain without holding the
    /// global `DOMAINS` mutex across `cuMemHostAlloc`.
    warm_lock: Arc<Mutex<()>>,
}

impl Default for DomainPool {
    fn default() -> Self {
        Self {
            slabs: Vec::new(),
            warmed_by_device: BTreeMap::new(),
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

fn warm_pinned_in(
    domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
    device: DeviceId,
    key: DomainKey,
    bytes: usize,
    allocate: impl FnOnce(DeviceId, DomainKey, usize) -> Result<Arc<Slab>>,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let aligned = bytes
        .checked_next_multiple_of(SLAB_ALIGNMENT)
        .ok_or_else(|| Error::invalid("pinned warm-up size overflows"))?;
    let warm_lock = Arc::clone(&lock(domains).entry(key).or_default().warm_lock);
    let _warm_guard = lock(&warm_lock);

    let (deficit, target_for_device) = {
        let guard = lock(domains);
        let pool = guard.get(&key);
        let current_total: usize = pool.map_or(0, |p| p.slabs.iter().map(|s| s.capacity).sum());
        let prev_for_device = pool
            .and_then(|p| p.warmed_by_device.get(&device).copied())
            .unwrap_or(0);
        let next_for_device = prev_for_device.max(aligned);
        let other_devices_total: usize = pool.map_or(0, |p| {
            p.warmed_by_device
                .iter()
                .filter(|&(&dev, _)| dev != device)
                .map(|(_, &reserved)| reserved)
                .fold(0usize, usize::saturating_add)
        });
        let required_total = other_devices_total.saturating_add(next_for_device);
        (
            required_total.saturating_sub(current_total),
            next_for_device,
        )
    };

    let new_slab = if deficit > 0 {
        let slab_bytes = deficit.max(MIN_BACKING_SLAB_BYTES);
        Some(allocate(device, key, slab_bytes)?)
    } else {
        None
    };

    let mut guard = lock(domains);
    let pool = guard.entry(key).or_default();
    if let Some(slab) = new_slab {
        pool.slabs.push(slab);
    }
    pool.warmed_by_device.insert(device, target_for_device);
    Ok(())
}

/// Pre-allocates contiguous page-locked host storage for `device`'s NUMA domain during startup so
/// live serving [`PinnedBuffer::new`] allocations carve from the free list with zero
/// `cuMemHostAlloc` calls.
///
/// Tracks per-device reservations under a per-domain warmup lock so concurrent ranks sharing a
/// NUMA domain sum their reservations without TOCTOU over-allocation or under-provisioning, and
/// repeated calls for the same device are idempotent.
pub fn warm_pinned(background: &Background, device: DeviceId, bytes: usize) -> Result<()> {
    let key = domain_key(device);
    warm_pinned_in(&DOMAINS, device, key, bytes, |device, key, bytes| {
        allocate_cuda_slab(background, device, key, bytes)
    })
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

    /// Carves `bytes` of device-mapped page-locked host storage from `device`'s NUMA-local slab
    /// pool, allocating another slab (`cuMemHostAlloc`) when the pool has no room.
    pub fn new(background: &Background, device: DeviceId, bytes: usize) -> Result<Self> {
        let (aligned, key) = Self::request(device, bytes)?;
        let (carved, total_bytes) = Self::carve_from_pool(key, aligned, bytes);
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
            .slabs
            .push(Arc::clone(&slab));
        Ok(Self::from_slab(slab, offset, aligned, bytes))
    }

    /// Carves `bytes` from the slabs `device`'s NUMA domain already holds ([`warm_pinned`]),
    /// without calling the driver, so any thread may: a thread that serves steps stages its host
    /// copies here. The owner of the staging reserves the pool beforehand for what it will carve.
    ///
    /// # Errors
    ///
    /// [`Error::PinnedReserve`] when the reserved slabs hold no free span of `bytes`: the owner
    /// reserved less than it carves.
    pub fn carve(device: DeviceId, bytes: usize) -> Result<Self> {
        let (aligned, key) = Self::request(device, bytes)?;
        match Self::carve_from_pool(key, aligned, bytes) {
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

    /// A span of `aligned` bytes carved from a slab `key` holds, and the bytes its slabs hold.
    fn carve_from_pool(key: DomainKey, aligned: usize, bytes: usize) -> (Option<Self>, usize) {
        // Snapshot slabs without holding `DOMAINS` across free-list checks.
        let (existing, total_bytes): (Vec<Arc<Slab>>, usize) = {
            let domains = lock(&DOMAINS);
            match domains.get(&key) {
                Some(pool) => (
                    pool.slabs.clone(),
                    pool.slabs.iter().map(|s| s.capacity).sum(),
                ),
                None => (Vec::new(), 0),
            }
        };
        for slab in existing {
            if let Some(offset) = slab.try_alloc(aligned) {
                return (
                    Some(Self::from_slab(slab, offset, aligned, bytes)),
                    total_bytes,
                );
            }
        }
        (None, total_bytes)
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
    fn warm_pinned_serializes_concurrent_ranks_and_sums_per_device_capacity() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let per_rank = MIN_BACKING_SLAB_BYTES / 2;
        let alloc_calls = AtomicUsize::new(0);
        let barrier = Barrier::new(4);

        // 4 distinct GPUs on the same NUMA domain concurrently warming `MIN_BACKING_SLAB_BYTES / 2`
        // each serialize under the domain warm lock: total required capacity is `4 * (MIN / 2) =
        // 2 * MIN`, satisfied in exactly 2 backing slabs (never 4 TOCTOU slabs and never 1
        // under-provisioned slab).
        std::thread::scope(|scope| {
            let (domains_ref, alloc_ref, barrier_ref) = (&domains, &alloc_calls, &barrier);
            for dev in 0..4i32 {
                scope.spawn(move || {
                    barrier_ref.wait();
                    warm_pinned_in(domains_ref, DeviceId(dev), key, per_rank, |_, _, bytes| {
                        alloc_ref.fetch_add(1, Ordering::SeqCst);
                        Ok(mock_slab(bytes))
                    })
                    .unwrap();
                });
            }
        });

        let total_cap: usize = lock(&domains)
            .get(&key)
            .unwrap()
            .slabs
            .iter()
            .map(|s| s.capacity)
            .sum();
        assert_eq!(total_cap, 4 * per_rank);
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 2);

        // Concurrent re-warming of the same 4 devices on hot reload is idempotent (0 extra slabs).
        std::thread::scope(|scope| {
            let (domains_ref, alloc_ref, barrier_ref) = (&domains, &alloc_calls, &barrier);
            for dev in 0..4i32 {
                scope.spawn(move || {
                    barrier_ref.wait();
                    warm_pinned_in(domains_ref, DeviceId(dev), key, per_rank, |_, _, bytes| {
                        alloc_ref.fetch_add(1, Ordering::SeqCst);
                        Ok(mock_slab(bytes))
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 2);
    }
}

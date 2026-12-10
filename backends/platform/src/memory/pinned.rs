//! Process-lifetime, NUMA-aware page-locked host slab arena (`PinnedSlabArena`).
//!
//! Calling `cuMemHostAlloc` or `cuMemFreeHost` during live serving acquires `libcuda.so`'s global
//! context/memory lock and Linux `mm->mmap_lock`, and `cuMemFreeHost` implicitly synchronizes
//! in-flight GPU work across contexts. To eliminate runtime host-pinning driver calls across every
//! consumer (`Readback`, `InputBuffer`, `Slots`, `Graphs::run_eager`, `SmCopier`, `Comparison`,
//! `copy_from_host`/`copy_to_host` staging, and page tables), this arena allocates portable,
//! device-mapped pinned slabs (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) per NUMA
//! domain and retains them for the lifetime of the process (released only on
//! [`crate::PrimaryContext::reset_all`]).
//!
//! Sub-allocations are 256-byte aligned and carved from a coalescing free list in O(1)/O(runs)
//! host memory operations. Dropping a [`PinnedSlice`] returns its byte span to the arena free list
//! immediately with zero CUDA driver calls and zero deferred reclaim queueing.

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::{Arc, LazyLock, Mutex};

use crate::driver::{driver, in_context};
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, PrimaryContext, Result, lock, reclaim};

/// Sub-allocation alignment matching CUDA's guaranteed alignment for DMA and device-mapped host
/// pointers (`256` bytes).
const SLAB_ALIGNMENT: usize = crate::memory::private::ALIGNMENT;

/// Hardware OS hugepage alignment floor (`2 MiB`) for newly provisioned pinned host slabs so
/// small initial allocations amortize into a single portable DMA slab instead of fragmenting
/// into tiny `cuMemHostAlloc` calls.
const MIN_BACKING_SLAB_BYTES: usize = 2 << 20;

/// Pure-CPU coalescing free list managing byte runs inside one backing slab.
#[derive(Debug)]
struct SlabFreeList {
    capacity: usize,
    used: usize,
    /// Sorted, non-overlapping, non-adjacent free runs `(offset, length)`.
    free: Vec<(usize, usize)>,
}

impl SlabFreeList {
    fn new(capacity: usize) -> Self {
        let free = if capacity > 0 {
            vec![(0, capacity)]
        } else {
            Vec::new()
        };
        Self {
            capacity,
            used: 0,
            free,
        }
    }

    fn alloc(&mut self, aligned_bytes: usize) -> Option<usize> {
        let idx = self
            .free
            .iter()
            .position(|&(_, len)| len >= aligned_bytes)?;
        let (offset, len) = self.free[idx];
        if len == aligned_bytes {
            self.free.remove(idx);
        } else {
            self.free[idx] = (offset + aligned_bytes, len - aligned_bytes);
        }
        self.used += aligned_bytes;
        Some(offset)
    }

    fn free(&mut self, offset: usize, aligned_bytes: usize) {
        debug_assert!(self.used >= aligned_bytes);
        debug_assert!(offset + aligned_bytes <= self.capacity);
        self.used = self.used.saturating_sub(aligned_bytes);

        let pos = self.free.partition_point(|&(start, _)| start < offset);
        let merge_prev = pos > 0 && self.free[pos - 1].0 + self.free[pos - 1].1 == offset;
        let merge_next = pos < self.free.len() && offset + aligned_bytes == self.free[pos].0;

        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = self.free[pos].1;
                self.free[pos - 1].1 += aligned_bytes + next_len;
                self.free.remove(pos);
            }
            (true, false) => {
                self.free[pos - 1].1 += aligned_bytes;
            }
            (false, true) => {
                self.free[pos].0 = offset;
                self.free[pos].1 += aligned_bytes;
            }
            (false, false) => {
                self.free.insert(pos, (offset, aligned_bytes));
            }
        }
    }
}

/// Backing storage owner for one pinned host slab.
///
/// The arena retains an `Arc<SlabBacking>` for the lifetime of the process so dropping individual
/// slices never invokes `cuMemFreeHost`. On [`PrimaryContext::reset_all`], the arena drops its
/// references and the backing frees once no live [`PinnedSlice`] remains.
struct SlabBacking {
    context: Option<PrimaryContext>,
    pointer: NonNull<u8>,
    device_address: u64,
    bytes: usize,
    /// Optional owned host vector used exclusively by pure-CPU unit tests without a CUDA driver.
    #[cfg(test)]
    _mock_storage: Option<Vec<u8>>,
}

// SAFETY: `pointer` owns a contiguous pinned host range valid across all threads until every
// `Arc<SlabBacking>` drops.
unsafe impl Send for SlabBacking {}
// SAFETY: shared references inspect immutable base pointer/device address/length metadata;
// mutable access to disjoint sub-slices is enforced by the arena free list.
unsafe impl Sync for SlabBacking {}

impl Drop for SlabBacking {
    fn drop(&mut self) {
        let Some(context) = self.context.take() else {
            return;
        };
        if reclaim::discarding() {
            return;
        }
        let pointer = self.pointer.as_ptr();
        let _ = in_context(context.raw(), |driver| {
            let _gate = crate::driver_gate::enter_driver_op("cuMemFreeHost");
            // SAFETY: `pointer` was allocated by `cuMemHostAlloc` in `context` and every
            // sub-slice `Arc<SlabBacking>` has already dropped.
            driver.check(
                unsafe { driver.mem_free_host(pointer.cast()) },
                "cuMemFreeHost",
            )
        });
    }
}

struct ArenaSlab {
    backing: Arc<SlabBacking>,
    free_list: SlabFreeList,
}

struct DomainArena {
    slabs: Vec<ArenaSlab>,
    total_bytes: usize,
}

impl DomainArena {
    fn new() -> Self {
        Self {
            slabs: Vec::new(),
            total_bytes: 0,
        }
    }

    fn try_alloc(&mut self, aligned: usize) -> Option<(usize, usize, Arc<SlabBacking>)> {
        for (slab_id, slab) in self.slabs.iter_mut().enumerate() {
            if let Some(offset) = slab.free_list.alloc(aligned) {
                return Some((slab_id, offset, Arc::clone(&slab.backing)));
            }
        }
        None
    }

    fn next_slab_bytes(&self, min_needed: usize) -> Result<usize> {
        let floor = min_needed
            .max(MIN_BACKING_SLAB_BYTES)
            .checked_next_power_of_two()
            .ok_or_else(|| Error::invalid("pinned slab size overflows address space"))?;
        let geometric = self
            .total_bytes
            .checked_next_power_of_two()
            .unwrap_or(floor);
        Ok(floor.max(geometric))
    }

    fn insert_slab(&mut self, backing: Arc<SlabBacking>) -> usize {
        let capacity = backing.bytes;
        self.total_bytes = self.total_bytes.saturating_add(capacity);
        let id = self.slabs.len();
        self.slabs.push(ArenaSlab {
            backing,
            free_list: SlabFreeList::new(capacity),
        });
        id
    }

    fn free(&mut self, slab_id: usize, offset: usize, aligned: usize) {
        if let Some(slab) = self.slabs.get_mut(slab_id) {
            slab.free_list.free(offset, aligned);
        }
    }
}

/// Identifies the NUMA locality domain for a GPU device so GPUs sharing a socket share one
/// portable pinned slab pool with local memory affinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ArenaKey {
    NumaNode(u32),
    Device(DeviceId),
}

/// Queries the device's closest host NUMA node via `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`, falling
/// back to per-device keying when NUMA affinity is unavailable.
fn domain_key(device: DeviceId) -> ArenaKey {
    if let Ok(node) = device.attribute(crate::DeviceAttribute::HostNumaId)
        && let Ok(node) = u32::try_from(node)
    {
        return ArenaKey::NumaNode(node);
    }
    ArenaKey::Device(device)
}

/// Binds a newly allocated pinned host slab to `node` on a best-effort basis via `mbind(2)` so DMA
/// transfers between the GPU and host stay on the local interconnect.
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

fn allocate_cuda_slab(device: DeviceId, key: ArenaKey, bytes: usize) -> Result<Arc<SlabBacking>> {
    let context = PrimaryContext::retain(device)?;
    let _guard = context.enter()?;
    let driver = driver()?;

    let mut pointer = std::ptr::null_mut();
    {
        let _gate = crate::driver_gate::enter_driver_op("cuMemHostAlloc");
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
    if let ArenaKey::NumaNode(node) = key {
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
        let _gate = crate::driver_gate::enter_driver_op("cuMemFreeHost");
        // SAFETY: release the slab we just allocated before returning the error.
        let _ = unsafe { driver.mem_free_host(pointer.as_ptr().cast()) };
        return Err(error);
    }

    Ok(Arc::new(SlabBacking {
        context: Some(context),
        pointer,
        device_address,
        bytes,
        #[cfg(test)]
        _mock_storage: None,
    }))
}

/// Process-wide NUMA-aware pinned slab arena registry, cleared on [`PrimaryContext::reset_all`].
pub struct PinnedSlabArena {
    domains: Mutex<BTreeMap<ArenaKey, Arc<Mutex<DomainArena>>>>,
}

impl PinnedSlabArena {
    fn new() -> Self {
        Self {
            domains: Mutex::new(BTreeMap::new()),
        }
    }

    fn domain(&self, key: ArenaKey) -> Arc<Mutex<DomainArena>> {
        let mut domains = lock(&self.domains);
        Arc::clone(
            domains
                .entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(DomainArena::new()))),
        )
    }

    fn clear(&self) {
        let drained = std::mem::take(&mut *lock(&self.domains));
        drop(drained);
    }

    /// Pre-allocates one contiguous pinned slab of at least `bytes` for `device`'s NUMA domain
    /// during startup so live serving allocations satisfy from the free list with zero
    /// `cuMemHostAlloc` calls.
    pub fn warm(device: DeviceId, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let aligned = bytes
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or_else(|| Error::invalid("pinned warm-up size overflows"))?;
        let key = domain_key(device);
        let domain = ARENA.domain(key);
        let needs_slab = lock(&domain).total_bytes < aligned;
        if !needs_slab {
            return Ok(());
        }
        let slab_bytes = aligned.max(MIN_BACKING_SLAB_BYTES);
        let backing = allocate_cuda_slab(device, key, slab_bytes)?;
        lock(&domain).insert_slab(backing);
        Ok(())
    }

    pub(crate) fn alloc(device: DeviceId, bytes: usize) -> Result<PinnedSlice> {
        let aligned = bytes
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or_else(|| Error::invalid("pinned allocation size overflows"))?;
        let key = domain_key(device);
        let domain = ARENA.domain(key);

        let slab_bytes = {
            let mut guard = lock(&domain);
            if let Some((slab_id, offset, backing)) = guard.try_alloc(aligned) {
                return Ok(PinnedSlice::new(
                    Arc::clone(&domain),
                    slab_id,
                    offset,
                    aligned,
                    bytes,
                    backing,
                ));
            }
            guard.next_slab_bytes(aligned)?
        };

        // Allocate the new backing slab outside the domain lock so concurrent frees/allocations
        // on other slabs never block behind `cuMemHostAlloc`.
        let backing = allocate_cuda_slab(device, key, slab_bytes)?;
        let mut guard = lock(&domain);
        let slab_id = guard.insert_slab(Arc::clone(&backing));
        let offset = guard.slabs[slab_id]
            .free_list
            .alloc(aligned)
            .ok_or_else(|| Error::invalid("fresh pinned slab did not satisfy its first slice"))?;
        Ok(PinnedSlice::new(
            Arc::clone(&domain),
            slab_id,
            offset,
            aligned,
            bytes,
            backing,
        ))
    }
}

static ARENA: LazyLock<PinnedSlabArena> = LazyLock::new(|| {
    crate::context::on_reset(|| ARENA.clear());
    PinnedSlabArena::new()
});

/// One 256-byte-aligned sub-allocation carved from [`PinnedSlabArena`].
///
/// Dropping returns `[offset, offset + aligned)` to the owning domain's coalescing free list in
/// O(1) without calling `cuMemFreeHost`.
pub(crate) struct PinnedSlice {
    domain: Arc<Mutex<DomainArena>>,
    slab_id: usize,
    offset: usize,
    aligned: usize,
    bytes: usize,
    pointer: NonNull<u8>,
    device_address: u64,
    // Keeps the backing pinned allocation alive even if `PrimaryContext::reset_all` drains the
    // arena before this slice drops.
    _backing: Arc<SlabBacking>,
}

// SAFETY: `pointer` addresses an exclusively owned sub-range of a thread-safe `SlabBacking`.
unsafe impl Send for PinnedSlice {}
// SAFETY: immutable metadata reads are thread-safe; callers exclude concurrent DMA mutation.
unsafe impl Sync for PinnedSlice {}

impl PinnedSlice {
    fn new(
        domain: Arc<Mutex<DomainArena>>,
        slab_id: usize,
        offset: usize,
        aligned: usize,
        bytes: usize,
        backing: Arc<SlabBacking>,
    ) -> Self {
        debug_assert!(offset + aligned <= backing.bytes);
        // SAFETY: `offset < backing.bytes` within the single contiguous backing allocation.
        let raw_ptr = unsafe { backing.pointer.as_ptr().add(offset) };
        let pointer = NonNull::new(raw_ptr).unwrap_or(backing.pointer);
        let device_address = backing.device_address + offset as u64;
        Self {
            domain,
            slab_id,
            offset,
            aligned,
            bytes,
            pointer,
            device_address,
            _backing: backing,
        }
    }

    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }

    pub(crate) fn device_address(&self) -> u64 {
        self.device_address
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedSlice {
    fn drop(&mut self) {
        lock(&self.domain).free(self.slab_id, self.offset, self.aligned);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_slab(bytes: usize) -> Arc<SlabBacking> {
        let mut storage = vec![0_u8; bytes];
        let ptr = NonNull::new(storage.as_mut_ptr()).unwrap();
        let dev_addr = ptr.as_ptr() as u64;
        Arc::new(SlabBacking {
            context: None,
            pointer: ptr,
            device_address: dev_addr,
            bytes,
            _mock_storage: Some(storage),
        })
    }

    #[test]
    fn arena_suballocates_recycles_and_coalesces_without_reallocating() {
        let domain = Arc::new(Mutex::new(DomainArena::new()));
        let backing = mock_slab(4096);
        let slab_id = lock(&domain).insert_slab(Arc::clone(&backing));

        let alloc = |bytes: usize| -> PinnedSlice {
            let aligned = bytes.next_multiple_of(SLAB_ALIGNMENT);
            let (id, off, back) = lock(&domain).try_alloc(aligned).unwrap();
            PinnedSlice::new(Arc::clone(&domain), id, off, aligned, bytes, back)
        };

        let a = alloc(300);
        let b = alloc(600);
        let c = alloc(1000);
        assert_eq!(a.slab_id, slab_id);
        assert_eq!(a.offset, 0);
        assert_eq!(b.offset, 512);
        assert_eq!(c.offset, 1280);
        assert_eq!(a.device_address() + 512, b.device_address());

        // Dropping in out-of-order sequence coalesces back into one contiguous 4096-byte run.
        drop(b);
        drop(a);
        drop(c);

        let whole = alloc(4096);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.len(), 4096);
        assert!(lock(&domain).try_alloc(SLAB_ALIGNMENT).is_none());
        drop(whole);

        // Next geometric growth doubles cleanly without magic caps.
        assert_eq!(
            lock(&domain).next_slab_bytes(1024).unwrap(),
            MIN_BACKING_SLAB_BYTES
        );
    }
}

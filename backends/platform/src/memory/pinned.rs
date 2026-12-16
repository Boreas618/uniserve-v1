//! Process-lifetime, NUMA-aware page-locked host storage ([`PinnedBuffer`]).
//!
//! Calling `cuMemHostAlloc` or `cuMemFreeHost` during live serving acquires `libcuda.so`'s global
//! context/memory lock and Linux `mm->mmap_lock`, and `cuMemFreeHost` implicitly synchronizes
//! in-flight GPU work across contexts. Portable, device-mapped pinned slabs
//! (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) are allocated per NUMA domain and
//! retained for the lifetime of the process (released on [`crate::PrimaryContext::reset_all`]).
//!
//! Two disjoint slab pools exist per NUMA domain:
//! - Background allocations ([`PinnedBuffer::new`]) draw from `general_slabs`.
//! - Reserved staging ([`reserve_pinned`]) checks out an exclusive backing slab from `idle_slabs`
//!   whose current contiguous free run holds the reservation (allocating a fresh slab only when
//!   no idle slab fits) and returns it to `idle_slabs` on drop with zero driver calls.
//!
//! Carving ([`PinnedReservation::carve`] or [`PinnedBuffer::carve`] inside an active
//! [`StagingGuard`] created by [`PinnedReservation::enter`]) draws exclusively from the caller's
//! active reservation slab(s) on the current thread and never touches the global pool. Unreserved
//! callers and concurrent reservations therefore cannot steal from or fragment each other.
//!
//! Sub-allocations are 256-byte aligned and carved directly from each slab's coalescing free list;
//! dropping a [`PinnedBuffer`] returns its span to its owning slab immediately with zero CUDA
//! driver calls and zero deferred reclaim queueing.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};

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

    /// Returns the length of the largest contiguous free run currently available in this slab.
    fn largest_free_run(&self) -> usize {
        lock(&self.free)
            .iter()
            .map(|&(_, len)| len)
            .max()
            .unwrap_or(0)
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
    /// `idle_slabs` so background allocations never steal from live [`PinnedReservation`]s
    /// or distort reservation sizing.
    general_slabs: Vec<Arc<Slab>>,
    /// Process-lifetime backing slabs returned by dropped [`PinnedReservation`]s and available for
    /// exclusive checkout by future [`reserve_pinned`] calls. While checked out to a live
    /// [`PinnedReservation`], a slab is absent from this list so no concurrent reservation can
    /// alias or fragment it.
    idle_slabs: Vec<Arc<Slab>>,
    /// Weak references to every live reservation slab (both idle and currently checked out) in
    /// this NUMA domain so [`warm_in`] counts resident slabs already owned by an active serving
    /// predecessor instead of allocating duplicate slabs during hot-update preparation.
    known_slabs: Vec<Weak<Slab>>,
    /// Serializes slow-path `cuMemHostAlloc` slab allocation within this NUMA domain without
    /// blocking warm `checkout_in` fast paths or holding the global `DOMAINS` mutex across
    /// `cuMemHostAlloc`.
    warm_lock: Arc<Mutex<()>>,
}

impl Default for DomainPool {
    fn default() -> Self {
        Self {
            general_slabs: Vec::new(),
            idle_slabs: Vec::new(),
            known_slabs: Vec::new(),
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

/// Active thread-local staging scope entry bound by [`PinnedReservation::enter`].
struct ActiveStaging {
    id: u64,
    device: DeviceId,
    slab: Arc<Slab>,
    reserved: usize,
}

#[derive(Default)]
struct StagingStack {
    next_id: u64,
    entries: Vec<ActiveStaging>,
}

thread_local! {
    static ACTIVE_STAGING: RefCell<StagingStack> = RefCell::new(StagingStack::default());
}

/// Picks the tightest-fitting idle slab in `idle_slabs` whose current contiguous free run is at
/// least `aligned`, preferring slabs whose `preferred_device` already matches `device`.
fn take_fitting_idle_slab(
    idle_slabs: &mut Vec<Arc<Slab>>,
    device: DeviceId,
    aligned: usize,
) -> Option<Arc<Slab>> {
    let pick = |match_preferred: bool| -> Option<usize> {
        idle_slabs
            .iter()
            .enumerate()
            .filter(|(_, slab)| {
                (slab.preferred_device.load(Ordering::Relaxed) == device.0) == match_preferred
            })
            .filter_map(|(idx, slab)| {
                let largest = slab.largest_free_run();
                (largest >= aligned).then_some((idx, largest))
            })
            .min_by_key(|&(_, largest)| largest)
            .map(|(idx, _)| idx)
    };

    let idx = pick(true).or_else(|| pick(false))?;
    let slab = idle_slabs.swap_remove(idx);
    Some(slab)
}

/// Rounds a reservation's aligned byte requirement up to the next power-of-two backing slab
/// class (at least `MIN_BACKING_SLAB_BYTES`), matching [`PinnedBuffer::new`]. Power-of-two slab
/// classes prevent small per-layout `host_staging()` deltas or epoch-lifetime `InputBuffer::grow`
/// carves from shrinking an idle slab's `largest_free_run()` below `aligned` and stranding it.
fn reservation_slab_bytes(aligned: usize) -> Result<usize> {
    aligned
        .max(MIN_BACKING_SLAB_BYTES)
        .checked_next_power_of_two()
        .ok_or_else(|| Error::invalid("pinned slab size overflows address space"))
}

/// Checks out an exclusive backing slab for a reservation of `bytes` (rounded up to the slab
/// alignment) on `device` in NUMA domain `key`, allocating a fresh slab through `allocate` only
/// when no idle slab currently holds a contiguous free span of `aligned` bytes.
fn checkout_in(
    domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
    device: DeviceId,
    key: DomainKey,
    bytes: usize,
    allocate: impl FnOnce(DeviceId, DomainKey, usize) -> Result<Arc<Slab>>,
) -> Result<(Option<Arc<Slab>>, usize)> {
    if bytes == 0 {
        return Ok((None, 0));
    }
    let aligned = bytes
        .checked_next_multiple_of(SLAB_ALIGNMENT)
        .ok_or_else(|| Error::invalid("pinned reservation size overflows"))?;

    // Fast path: check out an already-idle slab directly under `domains` without acquiring
    // `warm_lock`, so serving workers never stall behind a preparing epoch's `cuMemHostAlloc`.
    let warm_lock = {
        let mut guard = lock(domains);
        let pool = guard.entry(key).or_default();
        if let Some(slab) = take_fitting_idle_slab(&mut pool.idle_slabs, device, aligned) {
            return Ok((Some(slab), aligned));
        }
        Arc::clone(&pool.warm_lock)
    };
    let _warm_guard = lock(&warm_lock);

    {
        let mut guard = lock(domains);
        if let Some(pool) = guard.get_mut(&key)
            && let Some(slab) = take_fitting_idle_slab(&mut pool.idle_slabs, device, aligned)
        {
            return Ok((Some(slab), aligned));
        }
    }

    let slab_bytes = reservation_slab_bytes(aligned)?;
    let slab = allocate(device, key, slab_bytes)?;
    slab.preferred_device.store(device.0, Ordering::Relaxed);
    {
        let mut guard = lock(domains);
        let pool = guard.entry(key).or_default();
        pool.known_slabs.retain(|weak| weak.strong_count() > 0);
        pool.known_slabs.push(Arc::downgrade(&slab));
    }
    Ok((Some(slab), aligned))
}

/// Returns a checked-out slab to `key`'s idle pool on reservation drop; the slab stays alive for
/// the process lifetime with zero driver calls.
fn checkin_in(domains: &Mutex<BTreeMap<DomainKey, DomainPool>>, key: DomainKey, slab: Arc<Slab>) {
    let mut guard = lock(domains);
    guard.entry(key).or_default().idle_slabs.push(slab);
}

/// Ensures at least `count` usable resident slabs (idle with `largest_free_run() >= aligned`, or
/// currently checked out with `capacity >= aligned`) tagged for `device` in NUMA domain `key`
/// exist, allocating only the missing slabs through `allocate`.
fn warm_in(
    domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
    device: DeviceId,
    key: DomainKey,
    count: usize,
    bytes: usize,
    mut allocate: impl FnMut(DeviceId, DomainKey, usize) -> Result<Arc<Slab>>,
) -> Result<()> {
    if count == 0 || bytes == 0 {
        return Ok(());
    }
    let aligned = bytes
        .checked_next_multiple_of(SLAB_ALIGNMENT)
        .ok_or_else(|| Error::invalid("pinned reservation size overflows"))?;
    let slab_bytes = reservation_slab_bytes(aligned)?;
    let warm_lock = Arc::clone(&lock(domains).entry(key).or_default().warm_lock);
    let _warm_guard = lock(&warm_lock);

    let have = {
        let mut guard = lock(domains);
        guard.get_mut(&key).map_or(0, |pool| {
            pool.known_slabs.retain(|weak| weak.strong_count() > 0);
            pool.known_slabs
                .iter()
                .filter_map(Weak::upgrade)
                .filter(|slab| {
                    if slab.preferred_device.load(Ordering::Relaxed) != device.0
                        || slab.capacity < aligned
                    {
                        return false;
                    }
                    // An idle slab whose largest contiguous free run shrank below `aligned`
                    // (e.g. due to a long-lived `PinnedBuffer` still carved from it) cannot
                    // satisfy a future `checkout_in` and must not be counted as ready.
                    let is_idle = pool.idle_slabs.iter().any(|idle| Arc::ptr_eq(idle, slab));
                    !is_idle || slab.largest_free_run() >= aligned
                })
                .count()
        })
    };
    let missing = count.saturating_sub(have);
    for _ in 0..missing {
        let slab = allocate(device, key, slab_bytes)?;
        slab.preferred_device.store(device.0, Ordering::Relaxed);
        let mut guard = lock(domains);
        let pool = guard.entry(key).or_default();
        pool.known_slabs.push(Arc::downgrade(&slab));
        pool.idle_slabs.push(slab);
    }
    Ok(())
}

/// Page-locked host storage exclusively reserved for `device` in its NUMA domain's pool
/// ([`reserve_pinned`]).
///
/// While alive, this reservation exclusively owns its backing slab (absent from the domain's
/// `idle_slabs`), so no concurrent reservation or unreserved caller can steal from or fragment its
/// contiguous span. Callers carve either directly through [`Self::carve`] or through scoped
/// [`PinnedBuffer::carve`] inside [`Self::enter`]. Dropping returns the slab to the domain's idle
/// pool with zero driver calls.
pub struct PinnedReservation {
    device: DeviceId,
    key: DomainKey,
    aligned: usize,
    slab: Option<Arc<Slab>>,
}

impl fmt::Debug for PinnedReservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedReservation")
            .field("device", &self.device)
            .field("key", &self.key)
            .field("aligned", &self.aligned)
            .field(
                "slab_capacity",
                &self.slab.as_ref().map(|slab| slab.capacity),
            )
            .finish()
    }
}

/// RAII scope binding a [`PinnedReservation`] to the current thread so [`PinnedBuffer::carve`]
/// (and [`crate::copy_from_host_reserved`] / [`crate::copy_to_host_reserved`]) carve exclusively
/// from this reservation's slab without touching any global pool.
///
/// The lifetime `'a` statically guarantees the underlying [`PinnedReservation`] outlives this
/// guard (so its slab cannot return to `idle_slabs` while active), and `!Send + !Sync` ensures the
/// guard always pops on the thread that pushed it.
///
/// ```compile_fail
/// fn outlives(res: platform::PinnedReservation) -> platform::StagingGuard<'static> {
///     res.enter()
/// }
/// ```
///
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// fn staging_guard_is_not_send() {
///     require_send::<platform::StagingGuard<'static>>();
/// }
/// ```
pub struct StagingGuard<'a> {
    id: u64,
    _reservation: PhantomData<&'a PinnedReservation>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for StagingGuard<'_> {
    fn drop(&mut self) {
        if self.id == 0 {
            return;
        }
        ACTIVE_STAGING.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(pos) = stack.entries.iter().rposition(|entry| entry.id == self.id) {
                stack.entries.remove(pos);
            }
        });
    }
}

impl PinnedReservation {
    /// The device this reservation is bound to.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// The bytes the reservation holds, rounded up to the pool's alignment.
    pub fn bytes(&self) -> usize {
        self.aligned
    }

    /// Carves `bytes` directly from this reservation's exclusive backing slab without touching the
    /// global domain pool or calling the CUDA driver.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `bytes == 0` or overflows alignment; [`Error::PinnedReserve`]
    /// when this reservation's slab has no contiguous free span of `bytes`.
    pub fn carve(&self, bytes: usize) -> Result<PinnedBuffer> {
        self.carve_with(bytes, crate::regions::RegionAccess::ReadWrite)
    }

    /// As [`Self::carve`], declaring the carved buffer host-written and device-read-only so the
    /// live device ledger allows GPU H2D reads while refusing GPU writes (`Rule::ReadOnly`).
    pub fn carve_read_only(&self, bytes: usize) -> Result<PinnedBuffer> {
        self.carve_with(bytes, crate::regions::RegionAccess::ReadOnly)
    }

    fn carve_with(
        &self,
        bytes: usize,
        access: crate::regions::RegionAccess,
    ) -> Result<PinnedBuffer> {
        if bytes == 0 {
            return Err(Error::invalid("allocation size must be positive"));
        }
        let aligned = bytes
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or_else(|| Error::invalid("pinned allocation size overflows"))?;
        if let Some(slab) = &self.slab
            && let Some(offset) = slab.try_alloc(aligned)
        {
            return Ok(PinnedBuffer::from_slab(
                Arc::clone(slab),
                offset,
                aligned,
                bytes,
                access,
            ));
        }
        Err(Error::PinnedReserve {
            device: self.device,
            bytes,
            reserved: self.aligned,
        })
    }

    /// Binds this reservation to the current thread for the lifetime of the returned
    /// [`StagingGuard`].
    ///
    /// Nested guards stack cleanly: [`PinnedBuffer::carve`] searches matching active guards on the
    /// current thread from innermost to outermost and never falls back to any global pool.
    #[must_use]
    pub fn enter(&self) -> StagingGuard<'_> {
        let Some(slab) = &self.slab else {
            return StagingGuard {
                id: 0,
                _reservation: PhantomData,
                _not_send: PhantomData,
            };
        };
        let id = ACTIVE_STAGING.with(|stack| {
            let mut stack = stack.borrow_mut();
            stack.next_id = stack.next_id.wrapping_add(1).max(1);
            let id = stack.next_id;
            stack.entries.push(ActiveStaging {
                id,
                device: self.device,
                slab: Arc::clone(slab),
                reserved: self.aligned,
            });
            id
        });
        StagingGuard {
            id,
            _reservation: PhantomData,
            _not_send: PhantomData,
        }
    }
    /// Removes the checked-out slab from this reservation without returning it to the global
    /// `DOMAINS` pool. Used exclusively by pure-CPU unit tests operating on a local `DomainPool`.
    #[cfg(test)]
    fn take_slab(mut self) -> Option<Arc<Slab>> {
        self.slab.take()
    }
}

impl Drop for PinnedReservation {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            checkin_in(&DOMAINS, self.key, slab);
        }
    }
}

/// Reserves `bytes` of page-locked host storage exclusively for `device` in its NUMA domain's
/// pool, checking out an idle slab whose current contiguous free run fits `bytes` or allocating a
/// fresh slab (`cuMemHostAlloc`) when none does.
///
/// Every live [`PinnedReservation`] owns its checked-out slab exclusively, so concurrent holders
/// (serving batches, sanitizer ranks, diagnostic comparisons, or concurrent epochs on the same
/// device or NUMA domain) never share, steal from, or fragment each other's spans.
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
    let (slab, aligned) = checkout_in(&DOMAINS, device, key, bytes, |device, key, bytes| {
        allocate_cuda_slab(background, device, key, bytes)
    })?;
    Ok(PinnedReservation {
        device,
        key,
        aligned,
        slab,
    })
}

/// Pre-allocates up to `count` process-lifetime idle slabs of at least `bytes` bytes tagged for
/// `device` in its NUMA domain's pool so subsequent [`reserve_pinned`] calls on the serving
/// critical path check out warm slabs without invoking `cuMemHostAlloc`.
///
/// # Errors
///
/// When the driver refuses the page-locked storage.
pub fn warm_pinned(
    background: &Background,
    device: DeviceId,
    count: usize,
    bytes: usize,
) -> Result<()> {
    if count == 0 || bytes == 0 {
        return Ok(());
    }
    let key = domain_key(device);
    warm_in(&DOMAINS, device, key, count, bytes, |device, key, bytes| {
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
    fn from_slab(
        slab: Arc<Slab>,
        offset: usize,
        aligned: usize,
        len: usize,
        access: crate::regions::RegionAccess,
    ) -> Self {
        debug_assert!(offset + aligned <= slab.capacity);
        // SAFETY: `offset < slab.capacity` within the single contiguous backing allocation.
        let raw_ptr = unsafe { slab.pointer.as_ptr().add(offset) };
        let pointer = NonNull::new(raw_ptr).unwrap_or(slab.pointer);
        let device_address = slab.device_address + offset as u64;
        crate::trace::map_range(
            crate::trace::Range::Address(pointer.as_ptr() as u64),
            len as u64,
            access,
        );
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
        Self::allocate(
            background,
            device,
            bytes,
            crate::regions::RegionAccess::ReadWrite,
        )
    }

    /// As [`Self::new`], declaring the buffer host-written and device-read-only (for H2D staging
    /// rings and input buffers populated by the CPU and only read by GPU copies or kernels).
    pub fn read_only(background: &Background, device: DeviceId, bytes: usize) -> Result<Self> {
        Self::allocate(
            background,
            device,
            bytes,
            crate::regions::RegionAccess::ReadOnly,
        )
    }

    fn allocate(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        access: crate::regions::RegionAccess,
    ) -> Result<Self> {
        let (aligned, key) = Self::request(device, bytes)?;
        let (carved, total_bytes) = Self::carve_from_general(&DOMAINS, key, aligned, bytes, access);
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
        Ok(Self::from_slab(slab, offset, aligned, bytes, access))
    }

    /// Carves `bytes` exclusively from the current thread's active [`PinnedReservation`] scope(s)
    /// for `device` (entered via [`PinnedReservation::enter`]), without calling the CUDA driver or
    /// touching any global slab pool.
    ///
    /// # Errors
    ///
    /// [`Error::PinnedReserve`] when no [`StagingGuard`] for `device` is active on this thread
    /// (`reserved == 0`) or when the active reservation(s) have no contiguous free span of `bytes`.
    pub fn carve(device: DeviceId, bytes: usize) -> Result<Self> {
        Self::carve_with(device, bytes, crate::regions::RegionAccess::ReadWrite)
    }

    /// As [`Self::carve`], declaring the carved buffer host-written and device-read-only (for
    /// per-step H2D staging populated by the CPU and only read by GPU copies or kernels).
    pub fn carve_read_only(device: DeviceId, bytes: usize) -> Result<Self> {
        Self::carve_with(device, bytes, crate::regions::RegionAccess::ReadOnly)
    }

    fn carve_with(
        device: DeviceId,
        bytes: usize,
        access: crate::regions::RegionAccess,
    ) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::invalid("allocation size must be positive"));
        }
        let aligned = bytes
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or_else(|| Error::invalid("pinned allocation size overflows"))?;
        let mut reserved = 0usize;
        let carved = ACTIVE_STAGING.with(|stack| {
            let stack = stack.borrow();
            for entry in stack.entries.iter().rev() {
                if entry.device != device {
                    continue;
                }
                reserved = reserved.saturating_add(entry.reserved);
                if let Some(offset) = entry.slab.try_alloc(aligned) {
                    return Some(Self::from_slab(
                        Arc::clone(&entry.slab),
                        offset,
                        aligned,
                        bytes,
                        access,
                    ));
                }
            }
            None
        });
        match carved {
            Some(carved) => Ok(carved),
            None => Err(Error::PinnedReserve {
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

    /// Carves `aligned` bytes from `slabs` using best-fit.
    fn carve_from_slabs(
        slabs: &[Arc<Slab>],
        aligned: usize,
        bytes: usize,
        access: crate::regions::RegionAccess,
    ) -> Option<Self> {
        // Order candidate slabs by smallest fitting free run so small carves pack into small gaps
        // instead of fragmenting large contiguous slabs.
        let mut candidates: Vec<(usize, usize)> = slabs
            .iter()
            .enumerate()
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
                    access,
                ));
            }
        }
        None
    }

    /// A span of `aligned` bytes carved from `key`'s general slabs, and their total bytes.
    fn carve_from_general(
        domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
        key: DomainKey,
        aligned: usize,
        bytes: usize,
        access: crate::regions::RegionAccess,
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
            Self::carve_from_slabs(&existing, aligned, bytes, access),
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
        // Release and unmap the traced address before returning the slice to the slab free list so
        // another thread cannot carve the same address before teardown is recorded.
        let range = crate::trace::Range::Address(self.address());
        crate::trace::release(range);
        crate::trace::unmap(range);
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
            PinnedBuffer::from_slab(
                Arc::clone(&slab),
                off,
                aligned,
                bytes,
                crate::regions::RegionAccess::ReadWrite,
            )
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

    fn mock_reservation(
        domains: &Mutex<BTreeMap<DomainKey, DomainPool>>,
        device: DeviceId,
        key: DomainKey,
        bytes: usize,
        allocate: impl FnOnce(DeviceId, DomainKey, usize) -> Result<Arc<Slab>>,
    ) -> PinnedReservation {
        let (slab, aligned) = checkout_in(domains, device, key, bytes, allocate).unwrap();
        PinnedReservation {
            device,
            key,
            aligned,
            slab,
        }
    }

    #[test]
    fn concurrent_reservations_own_exclusive_slabs_and_idle_slabs_are_reused() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let per_rank = MIN_BACKING_SLAB_BYTES;
        let alloc_calls = AtomicUsize::new(0);
        let barrier = Barrier::new(4);

        // 4 concurrent reservations on the same NUMA domain each receive an exclusive backing slab
        // so concurrent devices/ranks can never alias or fragment each other.
        let checked_out: Vec<(DeviceId, Arc<Slab>)> = std::thread::scope(|scope| {
            let (domains_ref, alloc_ref, barrier_ref) = (&domains, &alloc_calls, &barrier);
            let handles: Vec<_> = (0..4i32)
                .map(|dev| {
                    scope.spawn(move || {
                        barrier_ref.wait();
                        let (slab, aligned) = checkout_in(
                            domains_ref,
                            DeviceId(dev),
                            key,
                            per_rank,
                            |_, _, bytes| {
                                alloc_ref.fetch_add(1, Ordering::SeqCst);
                                Ok(mock_slab(bytes))
                            },
                        )
                        .unwrap();
                        assert_eq!(aligned, per_rank);
                        (
                            DeviceId(dev),
                            slab.expect("non-zero reservation owns a slab"),
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 4);
        // Every checked-out slab is distinct (`Arc::ptr_eq` false across all pairs).
        for i in 0..checked_out.len() {
            for j in (i + 1)..checked_out.len() {
                assert!(!Arc::ptr_eq(&checked_out[i].1, &checked_out[j].1));
            }
        }
        assert!(lock(&domains).get(&key).unwrap().idle_slabs.is_empty());

        // Returning one slab makes it immediately reusable with zero new allocations.
        let (_, returned) = checked_out.into_iter().next().unwrap();
        let returned_ptr = Arc::as_ptr(&returned);
        checkin_in(&domains, key, returned);
        let (reused, _) = checkout_in(&domains, DeviceId(0), key, per_rank, |_, _, _| {
            unreachable!("idle slab must be reused without allocating")
        })
        .unwrap();
        let reused = reused.expect("reused slab");
        assert_eq!(Arc::as_ptr(&reused), returned_ptr);
        assert_eq!(alloc_calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn unreserved_threads_cannot_steal_and_retained_buffers_never_starve_next_reservation() {
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(1);
        let small = 16_384;
        let large = 11_919_616;
        let step_total = large + 9_216;

        // Pre-populate general slabs (simulating startup `PinnedBuffer::new` allocations).
        lock(&domains)
            .entry(key)
            .or_default()
            .general_slabs
            .push(mock_slab(MIN_BACKING_SLAB_BYTES));

        // Two sanitizer ranks on the same NUMA domain (device 2 and device 3) each reserve
        // `step_total`, matching the live rank-3 topology.
        let r2 = mock_reservation(&domains, DeviceId(2), key, step_total, |_, _, bytes| {
            Ok(mock_slab(bytes))
        });
        let r3 = mock_reservation(&domains, DeviceId(3), key, step_total, |_, _, bytes| {
            Ok(mock_slab(bytes))
        });

        // An unreserved caller (e.g., concurrent `load.rs` planning without a `StagingGuard`)
        // must be refused immediately with `reserved == 0` instead of stealing from `r2` or `r3`.
        let err = match PinnedBuffer::carve(DeviceId(2), small) {
            Ok(_) => panic!("unreserved carve must fail"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            Error::PinnedReserve {
                device: DeviceId(2),
                bytes,
                reserved: 0,
            } if bytes == small
        ));

        // Both sanitizer ranks enter their own exclusive reservations and carve `large` cleanly.
        let b2 = {
            let _g2 = r2.enter();
            // Wrong device is still refused even while device 2's guard is active.
            assert!(matches!(
                PinnedBuffer::carve(DeviceId(3), small),
                Err(Error::PinnedReserve {
                    device: DeviceId(3),
                    reserved: 0,
                    ..
                })
            ));
            PinnedBuffer::carve(DeviceId(2), large).expect("device 2 large carve")
        };
        let b3 = {
            let _g3 = r3.enter();
            PinnedBuffer::carve(DeviceId(3), large).expect("device 3 large carve")
        };

        // Return `r2`'s slab to `domains` while `b2` (simulating a retained `Slots`/`Readback`
        // turn) stays alive: the next reservation of `step_total` must see that the idle slab has
        // only `9,216` free bytes and allocate a fresh slab rather than handing out a starved one.
        let r2_slab = r2.take_slab().expect("r2 owns a slab");
        checkin_in(&domains, key, r2_slab);

        let mut fresh_allocs = 0usize;
        let r2_next = mock_reservation(&domains, DeviceId(2), key, step_total, |_, _, bytes| {
            fresh_allocs += 1;
            Ok(mock_slab(bytes))
        });
        assert_eq!(fresh_allocs, 1);
        let b2_next = r2_next
            .carve(large)
            .expect("fresh reservation must succeed while prior turn is retained");

        // Once `b2` drops, the original slab coalesces back to 100% free and is reused with zero
        // allocations.
        drop(b2);
        let r2_reused = mock_reservation(&domains, DeviceId(2), key, step_total, |_, _, _| {
            unreachable!("coalesced idle slab must be reused")
        });
        let b2_reused = r2_reused.carve(large).expect("reused coalesced slab carve");

        // Clean up mock slabs without touching the process-global `DOMAINS` pool.
        drop((b2_reused, b2_next, b3));
        let _ = (r3.take_slab(), r2_next.take_slab(), r2_reused.take_slab());
    }

    #[test]
    fn nested_staging_guards_unwind_safely_even_if_dropped_out_of_order() {
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let outer = mock_reservation(&domains, DeviceId(0), key, 4096, |_, _, bytes| {
            Ok(mock_slab(bytes))
        });
        let inner = mock_reservation(&domains, DeviceId(0), key, 8192, |_, _, bytes| {
            Ok(mock_slab(bytes))
        });

        let g_outer = outer.enter();
        let g_inner = inner.enter();
        // Inner reservation satisfies an 8 KiB carve; outer would not.
        let big = PinnedBuffer::carve(DeviceId(0), 8192).expect("inner carve");
        drop(big);
        // Drop outer before inner: inner must remain active until dropped.
        drop(g_outer);
        let still_inner = PinnedBuffer::carve(DeviceId(0), 8192).expect("inner still active");
        drop(still_inner);
        drop(g_inner);
        assert!(matches!(
            PinnedBuffer::carve(DeviceId(0), 256),
            Err(Error::PinnedReserve { reserved: 0, .. })
        ));

        let _ = (outer.take_slab(), inner.take_slab());
    }

    #[test]
    fn warm_in_preallocates_per_device_slabs_idempotently_for_concurrent_checkouts() {
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let step_bytes = 64 * 1024;
        let mut allocs = 0usize;

        // Warm 3 slabs each for two devices sharing NUMA node 0.
        for dev in [DeviceId(0), DeviceId(1)] {
            warm_in(&domains, dev, key, 3, step_bytes, |_, _, bytes| {
                allocs += 1;
                Ok(mock_slab(bytes))
            })
            .expect("initial warm succeeds");
        }
        assert_eq!(allocs, 6);

        // Re-warming with the same count and size is a zero-allocation no-op.
        for dev in [DeviceId(0), DeviceId(1)] {
            warm_in(&domains, dev, key, 3, step_bytes, |_, _, _| {
                unreachable!("idempotent warm must not allocate")
            })
            .expect("idempotent warm succeeds");
        }

        // All 6 concurrent reservations check out cleanly with zero driver allocations.
        let mut held = Vec::new();
        for dev in [DeviceId(0), DeviceId(1)] {
            for _ in 0..3 {
                let res = mock_reservation(&domains, dev, key, step_bytes, |_, _, _| {
                    unreachable!("warmed pool must serve concurrent checkouts without allocating")
                });
                held.push(res);
            }
        }

        // While all 3 slabs per device are checked out by a serving predecessor, a preparing
        // successor requesting the same count/size must reuse those resident slabs (0 new allocs),
        // while a strictly larger size beyond existing slab capacity still allocates fresh slabs.
        for dev in [DeviceId(0), DeviceId(1)] {
            warm_in(&domains, dev, key, 3, step_bytes, |_, _, _| {
                unreachable!("checked-out resident slabs must satisfy warm_in without duplicating")
            })
            .expect("warm beside checked-out slabs succeeds");
        }
        warm_in(
            &domains,
            DeviceId(0),
            key,
            2,
            MIN_BACKING_SLAB_BYTES * 2,
            |_, _, bytes| {
                allocs += 1;
                Ok(mock_slab(bytes))
            },
        )
        .expect("larger reservation size allocates fresh slabs");
        assert_eq!(allocs, 8);

        for res in held {
            let _ = res.take_slab();
        }
    }

    #[test]
    fn checkout_fast_path_never_blocks_behind_concurrent_warm_allocation() {
        use std::sync::mpsc;

        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let step_bytes = 64 * 1024;

        // Pre-seed one idle slab for device 0 on NUMA node 0.
        warm_in(&domains, DeviceId(0), key, 1, step_bytes, |_, _, bytes| {
            Ok(mock_slab(bytes))
        })
        .expect("seed dev 0");

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        std::thread::scope(|scope| {
            let domains_ref = &domains;
            // Device 1 enters a blocking allocation inside `warm_in` (holding `warm_lock`).
            let warmer = scope.spawn(move || {
                warm_in(
                    domains_ref,
                    DeviceId(1),
                    key,
                    1,
                    step_bytes,
                    |_, _, bytes| {
                        entered_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                        Ok(mock_slab(bytes))
                    },
                )
                .expect("dev 1 warm succeeds");
            });

            entered_rx.recv().unwrap();
            // Device 0's serving checkout must complete immediately from `idle_slabs` without
            // waiting on device 1's `warm_lock`.
            let (slab, aligned) =
                checkout_in(domains_ref, DeviceId(0), key, step_bytes, |_, _, _| {
                    unreachable!("fast path must hit idle_slabs without allocating")
                })
                .expect("dev 0 fast checkout succeeds");
            assert_eq!(aligned, step_bytes);
            assert!(slab.is_some());

            release_tx.send(()).unwrap();
            warmer.join().unwrap();
        });
    }

    #[test]
    fn power_of_two_slabs_tolerate_persistent_carve_and_warm_skips_shrunk_idle_slabs() {
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        // 3 MiB reservation rounds up to a 4 MiB power-of-two backing slab, leaving 1 MiB of
        // headroom so a persistent 64 KiB carve (such as `InputBuffer::grow`) cannot strand it.
        let req_bytes = 3 * 1024 * 1024;
        let mut alloc_sizes = Vec::new();
        warm_in(&domains, DeviceId(0), key, 1, req_bytes, |_, _, bytes| {
            alloc_sizes.push(bytes);
            Ok(mock_slab(bytes))
        })
        .expect("initial warm succeeds");
        assert_eq!(alloc_sizes, vec![4 * 1024 * 1024]);

        // Check out, carve a persistent 64 KiB buffer that outlives the reservation, and check in.
        let (slab, _) = checkout_in(&domains, DeviceId(0), key, req_bytes, |_, _, _| {
            unreachable!("warmed 4 MiB slab must satisfy 3 MiB checkout")
        })
        .expect("first checkout succeeds");
        let slab = slab.unwrap();
        let off = slab.try_alloc(64 * 1024).expect("carve 64 KiB");
        let held_buf = PinnedBuffer::from_slab(
            Arc::clone(&slab),
            off,
            64 * 1024,
            64 * 1024,
            crate::regions::RegionAccess::ReadWrite,
        );
        checkin_in(&domains, key, slab);

        // Even with 64 KiB persistently held, 3 MiB + 256 KiB still fits with zero allocations.
        let (slab2, _) = checkout_in(
            &domains,
            DeviceId(0),
            key,
            req_bytes + 256 * 1024,
            |_, _, _| unreachable!("4 MiB slab with 64 KiB held still fits 3.25 MiB"),
        )
        .expect("second checkout succeeds");
        checkin_in(&domains, key, slab2.unwrap());

        // If a carve shrinks the idle slab's `largest_free_run()` below `req_bytes`, `warm_in`
        // must not count that stranded idle slab as ready and must allocate a fresh one.
        let (slab3, _) = checkout_in(&domains, DeviceId(0), key, req_bytes, |_, _, _| {
            unreachable!("fits before big carve")
        })
        .expect("third checkout succeeds");
        let slab3 = slab3.unwrap();
        let big_off = slab3.try_alloc(2 * 1024 * 1024).expect("carve 2 MiB");
        let held_big = PinnedBuffer::from_slab(
            Arc::clone(&slab3),
            big_off,
            2 * 1024 * 1024,
            2 * 1024 * 1024,
            crate::regions::RegionAccess::ReadWrite,
        );
        checkin_in(&domains, key, slab3);

        warm_in(&domains, DeviceId(0), key, 1, req_bytes, |_, _, bytes| {
            alloc_sizes.push(bytes);
            Ok(mock_slab(bytes))
        })
        .expect("warm replaces stranded idle slab");
        assert_eq!(alloc_sizes, vec![4 * 1024 * 1024, 4 * 1024 * 1024]);

        drop(held_big);
        drop(held_buf);
    }

    #[test]
    fn cross_device_borrow_in_same_numa_domain_preserves_preferred_device_for_warm_in() {
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let key = DomainKey::NumaNode(0);
        let req_bytes = 2 * 1024 * 1024;
        let mut allocs = 0usize;

        // Warm 2 slabs for DeviceId(0) and 2 slabs for DeviceId(2) in the same NUMA domain.
        for dev in [DeviceId(0), DeviceId(2)] {
            warm_in(&domains, dev, key, 2, req_bytes, |_, _, bytes| {
                allocs += 1;
                Ok(mock_slab(bytes))
            })
            .expect("initial warm succeeds");
        }
        assert_eq!(allocs, 4);

        // DeviceId(0) checks out 3 slabs simultaneously (borrowing 1 slab tagged for DeviceId(2)).
        let mut held = Vec::new();
        for _ in 0..3 {
            let (slab, _) = checkout_in(&domains, DeviceId(0), key, req_bytes, |_, _, _| {
                unreachable!("must reuse existing domain slabs without allocating")
            })
            .expect("checkout succeeds");
            held.push(slab.unwrap());
        }
        for slab in held {
            checkin_in(&domains, key, slab);
        }

        // Subsequent hot-update `warm_in` for DeviceId(2) must still count both slabs as warm and
        // allocate zero fresh slabs.
        warm_in(&domains, DeviceId(2), key, 2, req_bytes, |_, _, _| {
            allocs += 1;
            unreachable!("cross-device borrow must not clobber preferred_device or trigger realloc")
        })
        .expect("re-warm for DeviceId(2) sees existing slabs");
        assert_eq!(allocs, 4);
    }

    /// Child helper invoked by [`pinned_read_only_staging_and_reuse_under_live_device_ledger`] with
    /// `HLSE_DEVICE_LEDGER=1` (pure CPU, zero GPU opened).
    #[test]
    #[ignore = "[hw:helper] child helper invoked by pinned_read_only_staging_and_reuse_under_live_device_ledger"]
    fn pinned_read_only_live_device_ledger_child() {
        if std::env::var("HLSE_TEST_PINNED_RO_LEDGER_CHILD").as_deref() != Ok("1") {
            return;
        }
        use crate::ledger::{DeviceRuleError, Rule};
        use crate::trace::{self, Range};

        let stream_raw = 0x7777_0001usize;
        let domains: Mutex<BTreeMap<DomainKey, DomainPool>> = Mutex::new(BTreeMap::new());
        let reservation = mock_reservation(
            &domains,
            DeviceId(0),
            DomainKey::NumaNode(0),
            4096,
            |_, _, bytes| Ok(mock_slab(bytes)),
        );
        let guard = reservation.enter();

        // 1. Host-written H2D staging (`carve_read_only`) allows GPU reads on the base lease and
        //    on sub-slices while refusing GPU writes with `Rule::ReadOnly`.
        let ro_buf = Arc::new(PinnedBuffer::carve_read_only(DeviceId(0), 1024).expect("ro carve"));
        let ro_addr = ro_buf.address();
        let ro_lease = ro_buf.lease();
        let ro_sub = ro_lease.slice(256, 256).expect("sub-slice");

        trace::try_issue(
            stream_raw,
            Range::Address(ro_addr),
            (false, false),
            false,
            ro_lease.trace_id(),
        )
        .expect("GPU read of host-written read_only PinnedBuffer must pass");
        trace::try_issue(
            stream_raw,
            Range::Address(ro_addr + 256),
            (false, false),
            false,
            ro_sub.trace_id(),
        )
        .expect("GPU read of read_only PinnedBuffer sub-slice must pass");

        let write_err = trace::try_issue(
            stream_raw,
            Range::Address(ro_addr),
            (true, true),
            false,
            ro_lease.trace_id(),
        )
        .expect_err("GPU write into read_only PinnedBuffer must be refused");
        assert!(
            matches!(
                write_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly, got {write_err:?}"
        );

        let point = trace::try_record(stream_raw).expect("record read_only point");
        trace::try_observe(point).expect("observe read_only point");
        drop(ro_sub);
        drop(ro_lease);
        drop(ro_buf);

        // 2. Re-carving the exact same slab address as `ReadWrite` (D2H) must enforce `Unwritten`
        //    on reads before a filling GPU write and pass after the filling write.
        let rw_buf = Arc::new(PinnedBuffer::carve(DeviceId(0), 1024).expect("rw carve"));
        assert_eq!(rw_buf.address(), ro_addr, "slab must reuse freed offset");
        let rw_lease = rw_buf.lease();

        let unwritten_err = trace::try_issue(
            stream_raw,
            Range::Address(ro_addr),
            (false, false),
            false,
            rw_lease.trace_id(),
        )
        .expect_err("unwritten read of ReadWrite PinnedBuffer must refuse Unwritten");
        assert!(
            matches!(
                unwritten_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::Unwritten,
                })
            ),
            "expected Rule::Unwritten, got {unwritten_err:?}"
        );

        trace::try_issue(
            stream_raw,
            Range::Address(ro_addr),
            (true, true),
            false,
            rw_lease.trace_id(),
        )
        .expect("filling GPU write to ReadWrite PinnedBuffer must pass");
        trace::try_issue(
            stream_raw,
            Range::Address(ro_addr),
            (false, false),
            false,
            rw_lease.trace_id(),
        )
        .expect("read after filling GPU write must pass");

        let point2 = trace::try_record(stream_raw).expect("record rw point");
        trace::try_observe(point2).expect("observe rw point");
        drop(rw_lease);
        drop(rw_buf);

        // Verify unmap after dropping all leases left zero pending refusals.
        trace::try_record(stream_raw).expect("clean unmap leaves zero pending refusals");
        drop(guard);
        drop(reservation.take_slab());
    }

    #[test]
    fn pinned_read_only_staging_and_reuse_under_live_device_ledger() {
        let exe = std::env::current_exe().expect("current test binary");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "memory::pinned::tests::pinned_read_only_live_device_ledger_child",
                "--ignored",
                "--nocapture",
            ])
            .env(crate::ledger::ENV, "1")
            .env("HLSE_TEST_PINNED_RO_LEDGER_CHILD", "1")
            .status()
            .expect("spawn pinned_read_only live ledger child");
        assert!(
            status.success(),
            "pinned_read_only_live_device_ledger_child failed: {status}"
        );
    }
}

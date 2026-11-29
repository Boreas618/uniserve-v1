//! Single-process NVSwitch multicast memory windows for [`super::Communicator`].
//!
//! Allocates one shared `cuMulticastCreate` object backed by memory of every
//! GPU of the team, maps every rank's memory into one team range every device
//! of the team can load from and store to, plus a per-rank zeroed local counter
//! buffer (`4 KiB`), and lends them to collective kernels via
//! [`MulticastWindow`]. Kernel packages own their multicast protocols and
//! barrier layouts inside the lent region.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::UniqueId;
use crate::driver::{CuResult, Driver, driver, in_context, reserve_addresses};
use crate::memory::copy::memset_d8;
use crate::sys::cuda as sys;
use crate::{
    DeviceAllocation, DeviceAttribute, DeviceId, DevicePtr, DeviceRange, Error, Lease, Lender,
    PrimaryContext, Result, Stream, lock, reclaim,
};

/// Upper bound a rank waits for peers in [`MulticastRank::rendezvous`] before
/// falling back to standard NCCL collectives.
const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

/// The multicast memory a communicator lends collective kernels
/// ([`MulticastWindow`]): 58 MiB, 2 MiB-aligned to satisfy NVSwitch multicast
/// granularity (32 MiB shared one-shot/two-shot/flags region, 24 MiB for
/// `all_reduce_add_rms_norm`'s 3-ring 8 MiB Lamport slots covering up to BS=128,
/// and 2 MiB for `all_reduce_argmax`'s 3-ring Lamport slots).
/// Kernels own how they divide it; the base never reads it.
const LENT_BYTES: usize = 58 * 1024 * 1024;
/// The rank's own zeroed memory lent beside it: per-kernel barrier counters,
/// 128-byte cache-line separated.
const LOCAL_BYTES: usize = 4096;

/// `CU_MULTICAST_GRANULARITY_MINIMUM`.
const CU_MULTICAST_GRANULARITY_MINIMUM: u32 = 0;

/// CUDA 13 `CUmulticastObjectProp` layout (32 bytes on LP64).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CuMulticastObjectProp {
    num_devices: u32,
    _pad: u32,
    size: usize,
    handle_types: u64,
    flags: u64,
}

/// Optional multicast entry points resolved dynamically from `driver.rs`'s
/// already-loaded `libcuda.so.1` handle.
struct MulticastApi {
    get_granularity:
        unsafe extern "C" fn(*mut usize, *const CuMulticastObjectProp, u32) -> CuResult,
    create: unsafe extern "C" fn(*mut u64, *const CuMulticastObjectProp) -> CuResult,
    add_device: unsafe extern "C" fn(u64, i32) -> CuResult,
    bind_mem: unsafe extern "C" fn(u64, usize, u64, usize, usize, u64) -> CuResult,
    unbind: unsafe extern "C" fn(u64, i32, usize, usize) -> CuResult,
}

// SAFETY: driver function pointers are immutable process-wide symbols kept
// alive by `driver.rs`'s `'static` `Driver` handle.
unsafe impl Send for MulticastApi {}
// SAFETY: driver entry points are thread-safe.
unsafe impl Sync for MulticastApi {}

impl MulticastApi {
    fn get() -> Option<&'static Self> {
        static API: OnceLock<Option<MulticastApi>> = OnceLock::new();
        API.get_or_init(|| {
            // Reuse the primary driver table's already-opened `libcuda.so.1` handle.
            let driver = driver().ok()?;
            // SAFETY: each prototype matches CUDA 13 `<cuda.h>` multicast APIs.
            unsafe {
                let get_granularity = driver.optional_symbol(b"cuMulticastGetGranularity\0")?;
                let create = driver.optional_symbol(b"cuMulticastCreate\0")?;
                let add_device = driver.optional_symbol(b"cuMulticastAddDevice\0")?;
                let bind_mem = driver.optional_symbol(b"cuMulticastBindMem\0")?;
                let unbind = driver.optional_symbol(b"cuMulticastUnbind\0")?;
                Some(Self {
                    get_granularity,
                    create,
                    add_device,
                    bind_mem,
                    unbind,
                })
            }
        })
        .as_ref()
    }
}

/// One rank's memory of a [`MulticastBuffer`] and its mappings.
struct DeviceSlice {
    context: PrimaryContext,
    dev_handle: i32,
    phys_handle: u64,
    /// The rank's memory inside the buffer's team range (`team + rank * bytes`),
    /// 0 until it is mapped there.
    uc_addr: u64,
    /// The multicast object's address range on this rank's device, 0 until mapped.
    mc_addr: u64,
}

/// One NVSwitch multicast object backed by per-rank physical memory on every
/// participating GPU in this process.
///
/// The ranks' memories are also mapped side by side into one reserved virtual
/// range, the team range: rank `r`'s at `team + r * bytes`, each readable and
/// writable by every device of the team. The process's devices share one
/// virtual address space, so the same address reaches rank `r`'s memory from
/// any of them, over NVLink from a peer: what a kernel stores into another
/// rank's memory (a reduce-scatter's shard, a Lamport slot) goes through it.
struct MulticastBuffer {
    mc_handle: u64,
    bytes: usize,
    /// The team range's base, `slices.len() * bytes` bytes, 0 until reserved.
    team: u64,
    slices: Vec<DeviceSlice>,
}

impl MulticastBuffer {
    fn create(
        api: &'static MulticastApi,
        driver: &'static Driver,
        devices: &[DeviceId],
        requested_bytes: usize,
    ) -> Result<Self> {
        let mut prop = CuMulticastObjectProp {
            num_devices: u32::try_from(devices.len())
                .map_err(|_| Error::invalid("multicast team exceeds u32 device count"))?,
            _pad: 0,
            size: requested_bytes,
            handle_types: 0,
            flags: 0,
        };
        let mut mc_gran = 0usize;
        driver.check(
            // SAFETY: driver reads `prop` and writes minimum multicast granularity.
            unsafe { (api.get_granularity)(&mut mc_gran, &prop, CU_MULTICAST_GRANULARITY_MINIMUM) },
            "cuMulticastGetGranularity",
        )?;
        if mc_gran == 0 {
            return Err(Error::invalid("zero multicast granularity"));
        }

        // Round size to a multiple of both multicast and per-device physical allocation
        // granularities so `cuMulticastCreate`, `cuMemCreate`, and `cuMulticastBindMem`
        // all accept the exact same byte extent.
        let mut gran = mc_gran;
        let mut dev_handles = Vec::with_capacity(devices.len());
        for &device in devices {
            let handle = device.handle()?;
            dev_handles.push(handle);
            let alloc_prop = sys::CUmemAllocationProp::device(handle, sys::CU_MEM_HANDLE_TYPE_NONE);
            let mut phys_gran = 0usize;
            driver.check(
                // SAFETY: driver reads `alloc_prop` and writes allocation granularity.
                unsafe {
                    (driver.mem_get_allocation_granularity)(
                        &mut phys_gran,
                        &alloc_prop,
                        sys::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    )
                },
                "cuMemGetAllocationGranularity",
            )?;
            if phys_gran > 0 {
                gran = lcm(gran, phys_gran);
            }
        }
        let bytes = requested_bytes
            .checked_next_multiple_of(gran)
            .ok_or_else(|| Error::invalid("multicast buffer size overflow"))?;
        prop.size = bytes;

        let mut mc_handle = 0u64;
        driver.check(
            // SAFETY: driver reads `prop` and writes a new multicast object handle.
            unsafe { (api.create)(&mut mc_handle, &prop) },
            "cuMulticastCreate",
        )?;

        // Wrap early so Drop cleans up the multicast handle and any partial per-device
        // allocations if a later step fails.
        let mut buffer = Self {
            mc_handle,
            bytes,
            team: 0,
            slices: Vec::with_capacity(devices.len()),
        };

        for &dev_handle in &dev_handles {
            driver.check(
                // SAFETY: `mc_handle` is live and `dev_handle` is a distinct valid device.
                unsafe { (api.add_device)(buffer.mc_handle, dev_handle) },
                "cuMulticastAddDevice",
            )?;
        }

        // Create per-device physical allocations in parallel across all devices, bind them onto
        // the shared multicast object, and map + zero each device's unicast/multicast views in
        // parallel so setup latency scales as 1 GPU instead of N GPUs serially.
        let created: Vec<Result<(PrimaryContext, i32, u64)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = devices
                .iter()
                .zip(&dev_handles)
                .map(|(&device, &dev_handle)| {
                    scope.spawn(move || -> Result<(PrimaryContext, i32, u64)> {
                        let context = PrimaryContext::retain(device)?;
                        let _guard = context.enter()?;
                        let alloc_prop = sys::CUmemAllocationProp::device(
                            dev_handle,
                            sys::CU_MEM_HANDLE_TYPE_NONE,
                        );
                        let mut phys_handle = 0u64;
                        driver.check(
                            // SAFETY: driver creates a `bytes`-sized physical allocation on `device`.
                            unsafe {
                                (driver.mem_create)(&mut phys_handle, bytes, &alloc_prop, 0)
                            },
                            "cuMemCreate",
                        )?;
                        Ok((context, dev_handle, phys_handle))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| Error::invalid("multicast allocation thread panicked"))?
                })
                .collect()
        });

        let mut phys_allocs = Vec::with_capacity(devices.len());
        let mut first_err = None;
        for outcome in created {
            match outcome {
                Ok(entry) => phys_allocs.push(entry),
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        if let Some(err) = first_err {
            for (context, _, phys_handle) in phys_allocs {
                let _ = in_context(context.raw(), |driver| {
                    // SAFETY: `phys_handle` was never bound and belongs solely to this frame.
                    let _ = unsafe { (driver.mem_release)(phys_handle) };
                    Ok(())
                });
            }
            return Err(err);
        }

        let mut remaining = phys_allocs.into_iter();
        while let Some((context, dev_handle, phys_handle)) = remaining.next() {
            let bind_result = in_context(context.raw(), |driver| {
                driver.check(
                    // SAFETY: all devices were added above; `bytes` meets granularity.
                    unsafe { (api.bind_mem)(buffer.mc_handle, 0, phys_handle, 0, bytes, 0) },
                    "cuMulticastBindMem",
                )
            });
            if let Err(err) = bind_result {
                let _ = in_context(context.raw(), |driver| {
                    // SAFETY: `phys_handle` was never bound and belongs solely to this frame.
                    let _ = unsafe { (driver.mem_release)(phys_handle) };
                    Ok(())
                });
                for (ctx, _, ph) in remaining {
                    let _ = in_context(ctx.raw(), |driver| {
                        // SAFETY: `ph` was never bound and belongs solely to this frame.
                        let _ = unsafe { (driver.mem_release)(ph) };
                        Ok(())
                    });
                }
                return Err(err);
            }
            buffer.slices.push(DeviceSlice {
                context,
                dev_handle,
                phys_handle,
                uc_addr: 0,
                mc_addr: 0,
            });
        }

        // One reservation holds every rank's memory, rank by rank. It is made in the first
        // device's context; the range belongs to the process, not to that context.
        let team_bytes = bytes
            .checked_mul(devices.len())
            .ok_or_else(|| Error::invalid("multicast team range size overflow"))?;
        buffer.team = in_context(buffer.slices[0].context.raw(), |driver| {
            reserve_addresses(driver, team_bytes, gran)
        })?;

        // Every device of the team may load from and store to every rank's memory; the
        // team passed the peer-access check in `MulticastGroup::try_new`.
        let team_access: Vec<sys::CUmemAccessDesc> = dev_handles
            .iter()
            .map(|&handle| {
                sys::CUmemAccessDesc::device(handle, sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            })
            .collect();

        let (mc_handle, team) = (buffer.mc_handle, buffer.team);
        let mapped: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = buffer
                .slices
                .iter_mut()
                .zip(devices.iter().copied())
                .enumerate()
                .map(|(rank, (slice, device))| {
                    let team_access = &team_access;
                    scope.spawn(move || -> Result<()> {
                        let _guard = slice.context.enter()?;

                        // The rank's place in the team range lies inside the reservation
                        // above, which the buffer frees once every place is unmapped.
                        let uc_addr = team + (rank * bytes) as u64;
                        map_and_grant(driver, uc_addr, bytes, slice.phys_handle, team_access)?;
                        slice.uc_addr = uc_addr;

                        // The multicast mapping is this device's alone: a `multimem` access
                        // from it reaches every rank.
                        let access = sys::CUmemAccessDesc::device(
                            slice.dev_handle,
                            sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                        );
                        let mc_addr = reserve_addresses(driver, bytes, gran)?;
                        if let Err(err) = map_and_grant(
                            driver,
                            mc_addr,
                            bytes,
                            mc_handle,
                            std::slice::from_ref(&access),
                        ) {
                            // SAFETY: `mc_addr` was reserved above and is unmapped on failure.
                            let _ = unsafe { (driver.mem_address_free)(mc_addr, bytes) };
                            return Err(err);
                        }
                        slice.mc_addr = mc_addr;

                        let stream = Stream::new(device)?;
                        // SAFETY: `uc_addr` is mapped read-write for `bytes` bytes on `device`.
                        unsafe { memset_d8(uc_addr, 0, bytes, &stream)? };
                        stream.synchronize()?;
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| Error::invalid("multicast mapping thread panicked"))?
                })
                .collect()
        });
        for outcome in mapped {
            outcome?;
        }

        Ok(buffer)
    }
}

impl Drop for MulticastBuffer {
    fn drop(&mut self) {
        if reclaim::discarding() || self.mc_handle == 0 {
            return;
        }
        let mc_handle = self.mc_handle;
        let bytes = self.bytes;
        let team = self.team;
        let slices = std::mem::take(&mut self.slices);
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let api = MulticastApi::get();
            let driver = driver()?;
            let mut result = Ok(());

            // Unmap VAs and unbind physical memory before releasing handles.
            for slice in &slices {
                if reclaim::discarding() {
                    return result;
                }
                let step = in_context(slice.context.raw(), |driver| {
                    let mut local = Ok(());
                    if slice.mc_addr != 0 {
                        // SAFETY: `mc_addr` was mapped by this buffer.
                        local = local.and(driver.check(
                            unsafe { (driver.mem_unmap)(slice.mc_addr, bytes) },
                            "cuMemUnmap",
                        ));
                        // SAFETY: `mc_addr` was reserved by this buffer.
                        local = local.and(driver.check(
                            unsafe { (driver.mem_address_free)(slice.mc_addr, bytes) },
                            "cuMemAddressFree",
                        ));
                    }
                    if slice.uc_addr != 0 {
                        // SAFETY: `uc_addr` is this rank's place in the team range, mapped by
                        // this buffer; the range itself is freed below.
                        local = local.and(driver.check(
                            unsafe { (driver.mem_unmap)(slice.uc_addr, bytes) },
                            "cuMemUnmap",
                        ));
                    }
                    if let Some(api) = api {
                        // SAFETY: `slice.phys_handle` was bound onto `mc_handle` for `dev_handle`.
                        local = local.and(driver.check(
                            unsafe { (api.unbind)(mc_handle, slice.dev_handle, 0, bytes) },
                            "cuMulticastUnbind",
                        ));
                    }
                    // SAFETY: `slice.phys_handle` is owned exclusively by this buffer.
                    local = local.and(driver.check(
                        unsafe { (driver.mem_release)(slice.phys_handle) },
                        "cuMemRelease",
                    ));
                    local
                });
                result = result.and(step);
            }

            if team != 0 && !reclaim::discarding() {
                let team_bytes = bytes * slices.len();
                let first = slices.first().map(|slice| slice.context.raw());
                let free = |driver: &'static Driver| {
                    driver.check(
                        // SAFETY: every rank's place in the team range was unmapped above
                        // and the range was reserved by this buffer.
                        unsafe { (driver.mem_address_free)(team, team_bytes) },
                        "cuMemAddressFree",
                    )
                };
                result = result.and(match first {
                    Some(context) => in_context(context, free),
                    None => free(driver),
                });
            }

            if !reclaim::discarding() {
                // SAFETY: all device bindings were unbound above; release the multicast object.
                result = result
                    .and(driver.check(unsafe { (driver.mem_release)(mc_handle) }, "cuMemRelease"));
            }
            result
        });
    }
}

/// Shared NVSwitch multicast backing region for one local communicator: one
/// `cuMulticastCreate` object lent to collective kernels via [`MulticastWindow`].
struct MulticastGroup {
    region: MulticastBuffer,
}

impl MulticastGroup {
    fn try_new(devices: &[DeviceId]) -> Option<Arc<Self>> {
        if devices.len() < 2 {
            return None;
        }
        // Multicast requires distinct physical devices with NVSwitch multicast
        // support and full P2P connectivity.
        for (i, &dev) in devices.iter().enumerate() {
            if devices[i + 1..].contains(&dev) {
                return None;
            }
            if dev.attribute(DeviceAttribute::MulticastSupported).ok()? == 0 {
                return None;
            }
            for &peer in devices {
                if peer != dev && !dev.can_access_peer(peer).ok()? {
                    return None;
                }
            }
        }

        let api = MulticastApi::get()?;
        let driver = driver().ok()?;
        let region = MulticastBuffer::create(api, driver, devices, LENT_BYTES).ok()?;
        Some(Arc::new(Self { region }))
    }
}

/// Per-rank state for an NVSwitch multicast communicator window.
pub(super) struct MulticastRank {
    group: Arc<MulticastGroup>,
    rank: usize,
    /// The rank's own zeroed memory lent beside the multicast window.
    local: DeviceAllocation,
    /// What the window's ranges are leased from ([`MulticastRank::window`]): the communicator's
    /// destruction waits for and refuses while a lease of them is held.
    pub(super) lender: Lender,
}

/// The multicast memory a communicator lends the kernels that meet its ranks through it: one
/// multicast object of the communicator's devices, this rank's mappings of it, and memory of
/// this rank alone, zeroed when the communicator was created.
///
/// A store or a reduction through `multicast` with a `multimem` instruction reaches the same
/// offset of every rank's `unicast` memory, and a `multimem` load reduction reads them all. An
/// ordinary load or store through `peers` reaches one rank's memory: rank `r`'s lies at
/// `peers + r * bytes`, this rank's own (`unicast`) among them, so a kernel can store a shard
/// straight into the rank that reduces it. The memory lives as long as the communicator and the
/// base never reads or resets it: the kernels own how they divide it and the protocol of their
/// barriers.
///
/// Each range comes with its lease, which a tensor lent over it and a graph captured over that
/// tensor hold; the communicator is destroyed only once none is held.
#[derive(Clone, Debug)]
pub struct MulticastWindow {
    /// This rank's own memory bound to the object: `peers + rank * bytes`.
    pub unicast: u64,
    /// The object's multicast address range on this rank.
    pub multicast: u64,
    /// Every rank's memory bound to the object, rank by rank, `ranks * bytes` bytes, which this
    /// rank's device loads from and stores to directly (over NVLink for a peer's).
    pub peers: u64,
    /// The ranks whose memory `peers` holds: the communicator's size.
    pub ranks: usize,
    /// The bytes of each rank's memory, and of `multicast`.
    pub bytes: usize,
    /// The rank's own zeroed memory.
    pub local: u64,
    /// The bytes of `local`.
    pub local_bytes: usize,
    /// The lease of `multicast`'s `bytes`.
    pub multicast_lease: Lease,
    /// The lease of `peers`' `ranks * bytes`, `unicast`'s among them.
    pub peers_lease: Lease,
    /// The lease of `local`'s `local_bytes`.
    pub local_lease: Lease,
}

// SAFETY: every field is `Send`; `Communicator` enforces single-thread use.
unsafe impl Send for MulticastRank {}

impl MulticastRank {
    /// Two-phase in-process rendezvous keyed by the communicator's `UniqueId`.
    ///
    /// Guarantees all-or-nothing consensus across all `size` local threads:
    /// either every rank receives `Some(Self)` backed by the same
    /// [`MulticastGroup`], or every rank receives `None` and falls back to NCCL.
    /// Waits are bounded by [`RENDEZVOUS_TIMEOUT`] so a hung or crashed peer
    /// never wedges the process.
    pub(super) fn rendezvous(
        device: DeviceId,
        size: i32,
        rank: i32,
        id: &UniqueId,
    ) -> Option<Self> {
        let size = usize::try_from(size).ok()?;
        let rank = usize::try_from(rank).ok()?;
        if size < 2 || rank >= size {
            return None;
        }

        rendezvous_consensus(
            id.0,
            device,
            size,
            rank,
            RENDEZVOUS_TIMEOUT,
            MulticastGroup::try_new,
            |group| Self::build(device, rank, group).ok(),
        )
    }

    fn build(device: DeviceId, rank: usize, group: Arc<MulticastGroup>) -> Result<Self> {
        let local = DeviceAllocation::linear(device, LOCAL_BYTES)?;
        let stream = Stream::new(device)?;
        // SAFETY: the allocation belongs exclusively to this rank and is not yet in use.
        unsafe {
            memset_d8(local.address(), 0, LOCAL_BYTES, &stream)?;
        }
        stream.synchronize()?;

        Ok(Self {
            group,
            rank,
            local,
            lender: Lender::new(),
        })
    }

    /// The multicast memory this rank lends ([`MulticastWindow`]).
    pub(super) fn window(&self) -> MulticastWindow {
        let region = &self.group.region;
        let slice = &region.slices[self.rank];
        let ranks = region.slices.len();
        let lease = |address: u64, bytes: usize| {
            // SAFETY: the ranges are the group's mappings and this rank's allocation, which live
            // as long as the communicator; its destruction asks the lender first
            // (`Communicator::destroy`).
            unsafe {
                self.lender
                    .lease(DeviceRange::new(DevicePtr::from_address(address), bytes))
            }
        };
        MulticastWindow {
            unicast: slice.uc_addr,
            multicast: slice.mc_addr,
            peers: region.team,
            ranks,
            // The mapped extent, `LENT_BYTES` rounded up to the allocation granularity: the
            // stride of `peers`.
            bytes: region.bytes,
            local: self.local.address(),
            local_bytes: LOCAL_BYTES,
            multicast_lease: lease(slice.mc_addr, region.bytes),
            peers_lease: lease(region.team, ranks * region.bytes),
            local_lease: lease(self.local.address(), LOCAL_BYTES),
        }
    }
}

struct RendezvousState {
    devices: Vec<Option<DeviceId>>,
    arrived: usize,
    aborted: bool,
    group_done: bool,
    group: Option<Arc<dyn std::any::Any + Send + Sync>>,
    finished: usize,
    all_ready: bool,
}

struct RendezvousSlot {
    state: Mutex<RendezvousState>,
    ready: Condvar,
}

type RendezvousTable = Mutex<HashMap<[u8; 128], Arc<RendezvousSlot>>>;

fn rendezvous_table() -> &'static RendezvousTable {
    static TABLE: OnceLock<RendezvousTable> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn rendezvous_slot(key: [u8; 128], size: usize) -> Arc<RendezvousSlot> {
    let mut table = lock(rendezvous_table());
    Arc::clone(table.entry(key).or_insert_with(|| {
        Arc::new(RendezvousSlot {
            state: Mutex::new(RendezvousState {
                devices: vec![None; size],
                arrived: 0,
                aborted: false,
                group_done: false,
                group: None,
                finished: 0,
                all_ready: true,
            }),
            ready: Condvar::new(),
        })
    }))
}

fn remove_rendezvous_slot(key: &[u8; 128]) {
    lock(rendezvous_table()).remove(key);
}

/// Runs the two-phase all-or-nothing rendezvous with a bounded wait per phase
/// so a crashed or hung peer cannot wedge the process indefinitely.
fn rendezvous_consensus<G, R>(
    key: [u8; 128],
    device: DeviceId,
    size: usize,
    rank: usize,
    timeout: Duration,
    make_group: impl FnOnce(&[DeviceId]) -> Option<Arc<G>>,
    build_rank: impl FnOnce(Arc<G>) -> Option<R>,
) -> Option<R>
where
    G: Send + Sync + 'static,
{
    let slot = rendezvous_slot(key, size);

    // Phase 1a: wait for all `size` ranks to arrive and publish their devices.
    let phase1_devices = {
        let deadline = Instant::now() + timeout;
        let mut state = lock(&slot.state);
        if state.aborted {
            drop(state);
            remove_rendezvous_slot(&key);
            return None;
        }
        state.devices[rank] = Some(device);
        state.arrived += 1;
        if state.arrived == size {
            slot.ready.notify_all();
        } else {
            while state.arrived < size && !state.aborted {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    state.aborted = true;
                    state.all_ready = false;
                    slot.ready.notify_all();
                    break;
                };
                if remaining.is_zero() {
                    state.aborted = true;
                    state.all_ready = false;
                    slot.ready.notify_all();
                    break;
                }
                let wait_result;
                (state, wait_result) = wait_condvar_timeout(&slot.ready, state, remaining);
                if wait_result.timed_out() && state.arrived < size {
                    state.aborted = true;
                    state.all_ready = false;
                    slot.ready.notify_all();
                    break;
                }
            }
        }
        if state.aborted {
            drop(state);
            remove_rendezvous_slot(&key);
            return None;
        }
        if rank == 0 {
            state.devices.iter().copied().collect::<Option<Vec<_>>>()
        } else {
            None
        }
    };

    // Phase 1b: rank 0 builds the shared group WITHOUT holding `slot.state` so
    // peers waiting on `group_done` still honor their timeout if group setup hangs.
    let group: Option<Arc<G>> = if rank == 0 {
        let created = phase1_devices.and_then(|devs| make_group(&devs));
        let mut state = lock(&slot.state);
        if state.aborted {
            drop(state);
            remove_rendezvous_slot(&key);
            return None;
        }
        state.group = created
            .as_ref()
            .map(|g| Arc::clone(g) as Arc<dyn std::any::Any + Send + Sync>);
        state.group_done = true;
        slot.ready.notify_all();
        created
    } else {
        let deadline = Instant::now() + timeout;
        let mut state = lock(&slot.state);
        while !state.group_done && !state.aborted {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                state.aborted = true;
                state.all_ready = false;
                slot.ready.notify_all();
                break;
            };
            if remaining.is_zero() {
                state.aborted = true;
                state.all_ready = false;
                slot.ready.notify_all();
                break;
            }
            let wait_result;
            (state, wait_result) = wait_condvar_timeout(&slot.ready, state, remaining);
            if wait_result.timed_out() && !state.group_done {
                state.aborted = true;
                state.all_ready = false;
                slot.ready.notify_all();
                break;
            }
        }
        if state.aborted {
            drop(state);
            remove_rendezvous_slot(&key);
            return None;
        }
        state
            .group
            .as_ref()
            .and_then(|g| Arc::clone(g).downcast::<G>().ok())
    };

    // Phase 2: each rank builds its own PTX kernels + sequence counters in
    // parallel, then agrees on all-or-nothing activation so no rank can diverge
    // between `multimem` and `ncclAllReduce`.
    let built = group.and_then(build_rank);
    let (all_ready, should_remove) = {
        let deadline = Instant::now() + timeout;
        let mut state = lock(&slot.state);
        if built.is_none() {
            state.all_ready = false;
        }
        state.finished += 1;
        if state.finished == size {
            slot.ready.notify_all();
            (state.all_ready && !state.aborted, true)
        } else {
            while state.finished < size && !state.aborted {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    state.aborted = true;
                    state.all_ready = false;
                    slot.ready.notify_all();
                    break;
                };
                if remaining.is_zero() {
                    state.aborted = true;
                    state.all_ready = false;
                    slot.ready.notify_all();
                    break;
                }
                let wait_result;
                (state, wait_result) = wait_condvar_timeout(&slot.ready, state, remaining);
                if wait_result.timed_out() && state.finished < size {
                    state.aborted = true;
                    state.all_ready = false;
                    slot.ready.notify_all();
                    break;
                }
            }
            let ready = state.all_ready && !state.aborted && state.finished == size;
            (ready, !ready)
        }
    };

    if should_remove {
        remove_rendezvous_slot(&key);
    }

    if all_ready { built } else { None }
}

fn wait_condvar_timeout<'a, T>(
    condvar: &Condvar,
    guard: std::sync::MutexGuard<'a, T>,
    timeout: Duration,
) -> (std::sync::MutexGuard<'a, T>, std::sync::WaitTimeoutResult) {
    #[expect(
        clippy::expect_used,
        reason = "a poisoned lock is a holder's panic, which ends the process"
    )]
    condvar
        .wait_timeout(guard, timeout)
        .expect("a thread panicked while it held a multicast rendezvous lock")
}

/// Maps `handle` at `addr` for `bytes` and grants the access of every descriptor in `access`;
/// on failure nothing stays mapped and the caller still owns the reservation.
fn map_and_grant(
    driver: &Driver,
    addr: u64,
    bytes: usize,
    handle: u64,
    access: &[sys::CUmemAccessDesc],
) -> Result<()> {
    driver.check(
        // SAFETY: `addr` was reserved for `bytes` and is not yet mapped.
        unsafe { (driver.mem_map)(addr, bytes, 0, handle, 0) },
        "cuMemMap",
    )?;
    if let Err(err) = driver.check(
        // SAFETY: `addr` is mapped for `bytes`; `access` holds `access.len()` descriptors.
        unsafe { (driver.mem_set_access)(addr, bytes, access.as_ptr(), access.len()) },
        "cuMemSetAccess",
    ) {
        // SAFETY: unwind the mapping created immediately above.
        let _ = unsafe { (driver.mem_unmap)(addr, bytes) };
        return Err(err);
    }
    Ok(())
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multicast_prop_matches_cuda13_abi() {
        assert_eq!(size_of::<CuMulticastObjectProp>(), 32);
        assert_eq!(std::mem::offset_of!(CuMulticastObjectProp, num_devices), 0);
        assert_eq!(std::mem::offset_of!(CuMulticastObjectProp, size), 8);
        assert_eq!(
            std::mem::offset_of!(CuMulticastObjectProp, handle_types),
            16
        );
        assert_eq!(std::mem::offset_of!(CuMulticastObjectProp, flags), 24);
    }

    #[test]
    fn rendezvous_times_out_when_a_peer_never_arrives() {
        let key = [0x11; 128];
        let start = Instant::now();
        let result: Option<usize> = rendezvous_consensus(
            key,
            DeviceId(0),
            2,
            0,
            Duration::from_millis(40),
            |_| Some(Arc::new(())),
            |_| Some(1),
        );
        assert!(result.is_none());
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(!lock(rendezvous_table()).contains_key(&key));
    }

    #[test]
    fn rendezvous_all_or_nothing_consensus_and_timeout_on_build_hang() {
        // Success path: both ranks receive `Some`.
        let ok_key = [0x22; 128];
        let results: Vec<Option<usize>> = std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                rendezvous_consensus(
                    ok_key,
                    DeviceId(0),
                    2,
                    0,
                    Duration::from_secs(2),
                    |devs| Some(Arc::new(devs.to_vec())),
                    |group| Some(group.len()),
                )
            });
            let t1 = scope.spawn(|| {
                rendezvous_consensus(
                    ok_key,
                    DeviceId(1),
                    2,
                    1,
                    Duration::from_secs(2),
                    |devs| Some(Arc::new(devs.to_vec())),
                    |group| Some(group.len()),
                )
            });
            vec![t0.join().unwrap(), t1.join().unwrap()]
        });
        assert_eq!(results, vec![Some(2), Some(2)]);
        assert!(!lock(rendezvous_table()).contains_key(&ok_key));

        // Partial failure: if rank 1 fails `build_rank`, rank 0 also receives `None`.
        let fail_key = [0x33; 128];
        let results: Vec<Option<usize>> = std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                rendezvous_consensus(
                    fail_key,
                    DeviceId(0),
                    2,
                    0,
                    Duration::from_secs(2),
                    |_| Some(Arc::new(())),
                    |_| Some(7),
                )
            });
            let t1 = scope.spawn(|| {
                rendezvous_consensus(
                    fail_key,
                    DeviceId(1),
                    2,
                    1,
                    Duration::from_secs(2),
                    |_| Some(Arc::new(())),
                    |_| None,
                )
            });
            vec![t0.join().unwrap(), t1.join().unwrap()]
        });
        assert_eq!(results, vec![None, None]);
        assert!(!lock(rendezvous_table()).contains_key(&fail_key));

        // Hang in rank 0's `make_group`: rank 1 times out and aborts, so rank 0
        // also discards its group and returns `None` instead of split-braining.
        let hang_key = [0x44; 128];
        let results: Vec<Option<usize>> = std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                rendezvous_consensus(
                    hang_key,
                    DeviceId(0),
                    2,
                    0,
                    Duration::from_millis(40),
                    |_| {
                        std::thread::sleep(Duration::from_millis(120));
                        Some(Arc::new(()))
                    },
                    |_| Some(9),
                )
            });
            let t1 = scope.spawn(|| {
                rendezvous_consensus(
                    hang_key,
                    DeviceId(1),
                    2,
                    1,
                    Duration::from_millis(40),
                    |_| Some(Arc::new(())),
                    |_| Some(9),
                )
            });
            vec![t0.join().unwrap(), t1.join().unwrap()]
        });
        assert_eq!(results, vec![None, None]);
        assert!(!lock(rendezvous_table()).contains_key(&hang_key));
    }
}

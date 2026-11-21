//! Single-process Blackwell (`sm_100a`) NVSwitch `multimem` All-Reduce fast path
//! for [`super::Communicator`].
//!
//! Operates transparently on arbitrary non-multicast user buffers by staging
//! through compact per-communicator multicast windows (`30 MiB` per GPU) with
//! single-packet GPU-aggregated NVSwitch barriers and Blackwell Programmatic
//! Dependent Launch (PDL):
//!
//! - `<= 1 MiB`: ping-pong 1-shot (`uniserve_ar_oneshot_{f32,bf16}`) over two
//!   `2 MiB` windows with ONE GPU-aggregated `multimem.red.release.sys` barrier
//!   and zero exit barrier or `multimem.st` traffic.
//! - `1 MiB < bytes <= 24 MiB`: 2-shot (`uniserve_ar_twoshot_{f32,bf16}`) on a
//!   disjoint `24 MiB` multicast window and 128-byte-separated barrier flag
//!   (`flag + 128`), partitioning the global vector contiguously across ranks so
//!   every CTA stays 100% utilized across 2x-unrolled `multimem.ld_reduce` +
//!   `multimem.st`.
//!
//! Arbitrary mixed-size call sequences, eager launches, and CUDA graph capture /
//! replay are race-free without host synchronization or barrier resets between
//! calls. Non-eligible calls (other dtypes, non-`Sum` ops, unaligned pointers or
//! counts, or payloads above `24 MiB`) return `Ok(false)` so the communicator
//! delegates them to `ncclAllReduce`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{DataType, ReduceOp, UniqueId};
use crate::driver::{CuResult, Driver, driver, in_context, reserve_addresses};
use crate::sys::cuda as sys;
use crate::{
    Device, DeviceAllocation, DeviceAttribute, DeviceId, DeviceRange, Error, Function,
    LaunchConfig, Library, PrimaryContext, Result, Stream, lock, memset_d8, reclaim,
};

/// Upper bound a rank waits for peers in [`MulticastRank::rendezvous`] before
/// aborting the multicast fast path and falling back to NCCL.
const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

/// Embedded Blackwell `sm_100a` PTX compiled from `multicast_sm100.cu`.
const MULTICAST_PTX: &[u8] = include_bytes!("multicast_sm100.ptx");

/// Maximum CTA count launched for both 1-shot and 2-shot kernels; clamped per
/// device to its multiprocessor count so all CTAs are guaranteed co-resident
/// for the GPU-wide arrival barrier.
const MAX_CTAS: u32 = 128;
const BLOCK_THREADS: u32 = 512;

/// Maximum payload routed through the ping-pong 1-shot kernel (1 MiB).
/// Above 1 MiB, the single-flag global-partition 2-shot kernel is faster.
const ONESHOT_MAX_BYTES: usize = 1024 * 1024;
/// Backing size of each 1-shot ping-pong multicast window (2 MiB).
const ONESHOT_SLOT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum payload routed through the 2-shot kernel (24 MiB).
const TWOSHOT_MAX_BYTES: usize = 24 * 1024 * 1024;
/// Backing size of the shared barrier flag multicast window (2 MiB).
const FLAG_BYTES: usize = 2 * 1024 * 1024;
/// Byte offset of the 2-shot barrier flag inside the flag window (one 128 B
/// cache line past the 1-shot flag at offset 0).
const TWOSHOT_FLAG_OFFSET_BYTES: u64 = 128;
/// Per-kernel-family device state size: `[0] = seq`, `[16] = local_arrive`
/// (256 bytes, placing the two counters on separate 128 B cache lines).
const STATE_BYTES: usize = 32 * size_of::<u64>();

/// The multicast memory a communicator lends the kernels that meet its ranks through it
/// ([`MulticastWindow`]): the one-shot and two-shot windows and the flag window of a kernel
/// family as large as this module's own (2 + 2 + 24 + 2 MiB), rounded up to a power of two. The
/// kernels divide it as their protocol needs; the base never reads it.
const LENT_BYTES: usize = 32 * 1024 * 1024;
/// Byte offsets inside the single shared 64 MiB [`MulticastBuffer`] backing one local
/// communicator. Every region is 2 MiB-aligned to satisfy NVSwitch multicast granularity and keep
/// unicast/multicast allocations to one object instead of five separate driver round-trips.
const BUF1A_OFFSET: u64 = 0;
const BUF1B_OFFSET: u64 = ONESHOT_SLOT_BYTES as u64;
const BUF2_OFFSET: u64 = BUF1B_OFFSET + ONESHOT_SLOT_BYTES as u64;
const FLAG_OFFSET: u64 = BUF2_OFFSET + TWOSHOT_MAX_BYTES as u64;
const LENT_OFFSET: u64 = FLAG_OFFSET + FLAG_BYTES as u64;
const REGION_BYTES: usize = LENT_OFFSET as usize + LENT_BYTES;
/// The rank's own zeroed memory lent beside it: the counters a kernel family's barriers keep
/// across its launches, a 128-byte cache line each.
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

/// One rank's unicast and multicast virtual mappings for a [`MulticastBuffer`].
struct DeviceSlice {
    context: PrimaryContext,
    dev_handle: i32,
    phys_handle: u64,
    uc_addr: u64,
    mc_addr: u64,
}

/// One NVSwitch multicast object backed by per-rank physical memory on every
/// participating GPU in this process.
struct MulticastBuffer {
    mc_handle: u64,
    bytes: usize,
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

        let mc_handle = buffer.mc_handle;
        let mapped: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = buffer
                .slices
                .iter_mut()
                .zip(devices.iter().copied())
                .map(|(slice, device)| {
                    scope.spawn(move || -> Result<()> {
                        let _guard = slice.context.enter()?;
                        let access = sys::CUmemAccessDesc::device(
                            slice.dev_handle,
                            sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                        );
                        let uc_addr = reserve_addresses(driver, bytes, gran)?;
                        if let Err(err) =
                            map_and_grant(driver, uc_addr, bytes, slice.phys_handle, &access)
                        {
                            // SAFETY: `uc_addr` was reserved above and is unmapped on failure.
                            let _ = unsafe { (driver.mem_address_free)(uc_addr, bytes) };
                            return Err(err);
                        }
                        slice.uc_addr = uc_addr;

                        let mc_addr = reserve_addresses(driver, bytes, gran)?;
                        if let Err(err) =
                            map_and_grant(driver, mc_addr, bytes, mc_handle, &access)
                        {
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
                        // SAFETY: `uc_addr` was mapped by this buffer.
                        local = local.and(driver.check(
                            unsafe { (driver.mem_unmap)(slice.uc_addr, bytes) },
                            "cuMemUnmap",
                        ));
                        // SAFETY: `uc_addr` was reserved by this buffer.
                        local = local.and(driver.check(
                            unsafe { (driver.mem_address_free)(slice.uc_addr, bytes) },
                            "cuMemAddressFree",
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

            if !reclaim::discarding() {
                // SAFETY: all device bindings were unbound above; release the multicast object.
                result = result
                    .and(driver.check(unsafe { (driver.mem_release)(mc_handle) }, "cuMemRelease"));
            }
            result
        });
    }
}

/// Shared NVSwitch multicast backing region for one local communicator: holds the all-reduce
/// windows (`buf1a`, `buf1b`, `buf2`, `flag`) and the lent kernel window (`LENT_OFFSET`) inside a
/// single `cuMulticastCreate` object.
struct MulticastGroup {
    region: MulticastBuffer,
}

/// Embedded `multicast_sm100.ptx` targets architecture-specific `sm_100a`,
/// which only JIT-compiles on exact compute capability `(10, 0)`.
fn is_sm100a(compute_capability: (i32, i32)) -> bool {
    compute_capability == (10, 0)
}

impl MulticastGroup {
    fn try_new(devices: &[DeviceId]) -> Option<Arc<Self>> {
        if devices.len() < 2 {
            return None;
        }
        // Multicast requires distinct physical devices on Blackwell `sm_100a`
        // (exact compute capability 10.0) with NVSwitch multicast support and
        // full P2P connectivity.
        for (i, &dev) in devices.iter().enumerate() {
            if devices[i + 1..].contains(&dev) {
                return None;
            }
            if !is_sm100a(dev.compute_capability().ok()?) {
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
        let region = MulticastBuffer::create(api, driver, devices, REGION_BYTES).ok()?;
        Some(Arc::new(Self { region }))
    }
}

/// Per-rank state for the NVSwitch `multimem` All-Reduce fast path.
pub(super) struct MulticastRank {
    group: Arc<MulticastGroup>,
    rank: usize,
    nranks: usize,
    ctas: u32,
    oneshot_f32: Function,
    oneshot_bf16: Function,
    twoshot_f32: Function,
    twoshot_bf16: Function,
    state1: DeviceAllocation,
    state2: DeviceAllocation,
    /// The rank's own zeroed memory lent with [`MulticastGroup::lent`].
    local: DeviceAllocation,
}

/// The multicast memory a communicator lends the kernels that meet its ranks through it: one
/// multicast object of the communicator's devices, this rank's mappings of it, and memory of
/// this rank alone, zeroed when the communicator was created.
///
/// A store or a reduction through `multicast` with a `multimem` instruction reaches the same
/// offset of every rank's `unicast` memory, and a `multimem` load reduction reads them all. The
/// memory lives as long as the communicator and the base never reads or resets it: the kernels
/// own how they divide it and the protocol of their barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticastWindow {
    /// This rank's own memory bound to the object.
    pub unicast: u64,
    /// The object's multicast address range on this rank.
    pub multicast: u64,
    /// The bytes of either.
    pub bytes: usize,
    /// The rank's own zeroed memory.
    pub local: u64,
    /// The bytes of `local`.
    pub local_bytes: usize,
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
            |group| Self::build(device, rank, size, group).ok(),
        )
    }

    fn build(
        device: DeviceId,
        rank: usize,
        nranks: usize,
        group: Arc<MulticastGroup>,
    ) -> Result<Self> {
        let dev = Device::new(device)?;
        let ctas = device.multiprocessors()?.min(MAX_CTAS);
        let library = Library::load(&dev, MULTICAST_PTX)?;
        let oneshot_f32 = library.kernel("uniserve_ar_oneshot_f32")?;
        let oneshot_bf16 = library.kernel("uniserve_ar_oneshot_bf16")?;
        let twoshot_f32 = library.kernel("uniserve_ar_twoshot_f32")?;
        let twoshot_bf16 = library.kernel("uniserve_ar_twoshot_bf16")?;

        let state1 = DeviceAllocation::linear(device, STATE_BYTES)?;
        let state2 = DeviceAllocation::linear(device, STATE_BYTES)?;
        let local = DeviceAllocation::linear(device, LOCAL_BYTES)?;

        let stream = Stream::new(device)?;
        // SAFETY: the allocations belong exclusively to this rank and are not yet in use.
        unsafe {
            memset_d8(state1.address(), 0, STATE_BYTES, &stream)?;
            memset_d8(state2.address(), 0, STATE_BYTES, &stream)?;
            memset_d8(local.address(), 0, LOCAL_BYTES, &stream)?;
        }
        stream.synchronize()?;

        Ok(Self {
            group,
            rank,
            nranks,
            ctas,
            oneshot_f32,
            oneshot_bf16,
            twoshot_f32,
            twoshot_bf16,
            state1,
            state2,
            local,
        })
    }

    /// The multicast memory this rank lends ([`MulticastWindow`]).
    pub(super) fn window(&self) -> MulticastWindow {
        let slice = &self.group.region.slices[self.rank];
        MulticastWindow {
            unicast: slice.uc_addr + LENT_OFFSET,
            multicast: slice.mc_addr + LENT_OFFSET,
            bytes: LENT_BYTES,
            local: self.local.address(),
            local_bytes: LOCAL_BYTES,
        }
    }

    /// Launches the `multimem` All-Reduce on `stream` if eligible, returning
    /// `Ok(true)` when handled or `Ok(false)` when the caller should fall back
    /// to `ncclAllReduce`.
    pub(super) fn try_all_reduce(
        &self,
        stream: &Stream,
        send: DeviceRange,
        recv: DeviceRange,
        count: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> Result<bool> {
        if op != ReduceOp::Sum || count == 0 {
            return Ok(false);
        }
        let src = send.ptr().address();
        let dst = recv.ptr().address();
        if !src.is_multiple_of(16) || !dst.is_multiple_of(16) {
            return Ok(false);
        }

        let (is_bf16, elem_bytes, bytes) = match dtype {
            DataType::Float32 if count.is_multiple_of(4) => (false, 4usize, count * 4),
            DataType::Bfloat16 if count.is_multiple_of(8) => (true, 2usize, count * 2),
            _ => return Ok(false),
        };

        let mut nranks_arg = self.nranks as i64;
        let mut config = LaunchConfig::new([self.ctas, 1, 1], [BLOCK_THREADS, 1, 1]);
        config.pdl = true;

        let slice = &self.group.region.slices[self.rank];
        if bytes <= ONESHOT_MAX_BYTES {
            let mut src_arg = src;
            let mut dst_arg = dst;
            let mut n_elems_arg = count as i64;
            let mut uc0 = slice.uc_addr + BUF1A_OFFSET;
            let mut uc1 = slice.uc_addr + BUF1B_OFFSET;
            let mut mc0 = slice.mc_addr + BUF1A_OFFSET;
            let mut mc1 = slice.mc_addr + BUF1B_OFFSET;
            let mut mc_flag = slice.mc_addr + FLAG_OFFSET;
            let mut uc_flag = slice.uc_addr + FLAG_OFFSET;
            let mut state = self.state1.address();

            let mut params: [*mut c_void; 11] = [
                (&raw mut src_arg).cast(),
                (&raw mut dst_arg).cast(),
                (&raw mut uc0).cast(),
                (&raw mut uc1).cast(),
                (&raw mut mc0).cast(),
                (&raw mut mc1).cast(),
                (&raw mut mc_flag).cast(),
                (&raw mut uc_flag).cast(),
                (&raw mut state).cast(),
                (&raw mut nranks_arg).cast(),
                (&raw mut n_elems_arg).cast(),
            ];
            let kernel = if is_bf16 {
                &self.oneshot_bf16
            } else {
                &self.oneshot_f32
            };
            // SAFETY: `params` matches `uniserve_ar_oneshot_{f32,bf16}`'s 11-parameter
            // signature in `multicast_sm100.cu`, every local outlives this call, and
            // `send`/`recv` plus this rank's multicast windows outlive execution.
            unsafe { kernel.launch_ex(stream, &config, &mut params)? };
        } else {
            // Payloads above `TWOSHOT_MAX_BYTES` (e.g. 32-64 MiB prefill hidden states) are
            // chunked across the existing 24 MiB multicast window. Each 2-shot launch advances its
            // own pair of GPU-aggregated NVSwitch barriers (`seq*2-1` and `seq*2`) and finishes
            // copying out of its private unicast buffer before returning, so consecutive chunk
            // launches on `stream` are race-free under both eager execution and CUDA graphs.
            let chunk_elems = TWOSHOT_MAX_BYTES / elem_bytes;
            let kernel = if is_bf16 {
                &self.twoshot_bf16
            } else {
                &self.twoshot_f32
            };
            let mut offset_elems = 0usize;
            while offset_elems < count {
                let this_elems = (count - offset_elems).min(chunk_elems);
                let byte_offset = (offset_elems * elem_bytes) as u64;
                let mut src_arg = src + byte_offset;
                let mut dst_arg = dst + byte_offset;
                let mut uc = slice.uc_addr + BUF2_OFFSET;
                let mut mc = slice.mc_addr + BUF2_OFFSET;
                let mut mc_flag = slice.mc_addr + FLAG_OFFSET + TWOSHOT_FLAG_OFFSET_BYTES;
                let mut uc_flag = slice.uc_addr + FLAG_OFFSET + TWOSHOT_FLAG_OFFSET_BYTES;
                let mut state = self.state2.address();
                let mut rank_arg = self.rank as i64;
                let mut n_elems_arg = this_elems as i64;

                let mut params: [*mut c_void; 10] = [
                    (&raw mut src_arg).cast(),
                    (&raw mut dst_arg).cast(),
                    (&raw mut uc).cast(),
                    (&raw mut mc).cast(),
                    (&raw mut mc_flag).cast(),
                    (&raw mut uc_flag).cast(),
                    (&raw mut state).cast(),
                    (&raw mut rank_arg).cast(),
                    (&raw mut nranks_arg).cast(),
                    (&raw mut n_elems_arg).cast(),
                ];
                // SAFETY: `params` matches `uniserve_ar_twoshot_{f32,bf16}`'s 10-parameter
                // signature in `multicast_sm100.cu`, `TWOSHOT_MAX_BYTES` is 16-byte aligned and
                // divisible by 8 elements, every local outlives this call, and `send`/`recv`
                // plus this rank's multicast windows outlive execution.
                unsafe { kernel.launch_ex(stream, &config, &mut params)? };
                offset_elems += this_elems;
            }
        }

        Ok(true)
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

fn map_and_grant(
    driver: &Driver,
    addr: u64,
    bytes: usize,
    handle: u64,
    access: &sys::CUmemAccessDesc,
) -> Result<()> {
    driver.check(
        // SAFETY: `addr` was reserved for `bytes` and is not yet mapped.
        unsafe { (driver.mem_map)(addr, bytes, 0, handle, 0) },
        "cuMemMap",
    )?;
    if let Err(err) = driver.check(
        // SAFETY: `addr` is mapped for `bytes`; `access` points to one descriptor.
        unsafe { (driver.mem_set_access)(addr, bytes, access, 1) },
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
    fn sm100a_check_requires_exact_compute_capability_10_0() {
        assert!(is_sm100a((10, 0)));
        assert!(!is_sm100a((9, 0)));
        assert!(!is_sm100a((10, 3)));
        assert!(!is_sm100a((12, 0)));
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

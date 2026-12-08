//! Symmetric buffers of a single-process communicator over NVSwitch multicast memory.
//!
//! A communicator whose ranks are devices of this process, each capable of NVSwitch multicast
//! and a peer of every other, has a [`SymmetricHeap`]: the named buffers the kernels that meet
//! the ranks through memory reserve (a Lamport all-reduce, a multimem barrier). Each buffer is
//! one `cuMulticastCreate` object backed by memory of every rank's device, every rank's memory
//! also mapped side by side into one team range every device of the team loads from and stores
//! to, and memory of each rank alone beside it ([`SymmetricWindow`]). A buffer is its name and
//! its reservation ([`Reservation`]): the first reservation of the two makes the buffer for every
//! rank at once and fills it once as the reservation states ([`Fill`]); every later reservation
//! of both, by any rank, returns the same buffer. A reservation of a made name that states
//! another buffer (a generation of a kernel whose buffer changed size) makes a buffer of its own
//! beside the first, so the generation that serves keeps its buffer while its successor prepares
//! with the new one. The heap owns the memory and its lifetime; a kernel owns the protocol of the
//! buffers it reserves.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use super::UniqueId;
use crate::driver::{CuResult, Driver, driver, in_context, reserve_addresses};
use crate::memory::copy::{memset_d8, memset_d16, memset_d32};
use crate::memory::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use crate::memory::vmm::{OwnedAllocationHandle, ReservedAddress};
use crate::sys::cuda as sys;
use crate::{
    DeviceAttribute, DeviceId, DevicePtr, DeviceRange, Error, Lease, Lender, PrimaryContext,
    Result, Stream, lock, reclaim,
};

/// Upper bound a rank waits for peers in [`rendezvous`] before the communicator goes without a
/// heap (its collectives then take NCCL's paths).
pub(super) const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

/// The size stated to `cuMulticastGetGranularity` when the team's granularity is read: one
/// granule of current devices. The granularity depends on the team's devices, not on the size.
pub(super) const NOMINAL_BYTES: usize = 2 * 1024 * 1024;

/// `CU_MULTICAST_GRANULARITY_MINIMUM`.
pub(super) const CU_MULTICAST_GRANULARITY_MINIMUM: u32 = 0;

/// CUDA 13 `CUmulticastObjectProp` layout (32 bytes on LP64).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CuMulticastObjectProp {
    pub(super) num_devices: u32,
    pub(super) _pad: u32,
    pub(super) size: usize,
    pub(super) handle_types: u64,
    pub(super) flags: u64,
}

/// Optional multicast entry points resolved dynamically from `driver.rs`'s
/// already-loaded `libcuda.so.1` handle, wrapped in Layer 1 stall timing.
pub(super) struct MulticastApi {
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
    pub(super) fn get() -> Option<&'static Self> {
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

    #[track_caller]
    #[inline]
    pub(super) unsafe fn get_granularity(
        &self,
        granularity: *mut usize,
        prop: *const CuMulticastObjectProp,
        option: u32,
    ) -> CuResult {
        crate::driver_gate::cuda_call("cuMulticastGetGranularity", || {
            // SAFETY: caller upholds `cuMulticastGetGranularity` contract.
            unsafe { (self.get_granularity)(granularity, prop, option) }
        })
    }

    #[track_caller]
    #[inline]
    pub(super) unsafe fn create(
        &self,
        handle: *mut u64,
        prop: *const CuMulticastObjectProp,
    ) -> CuResult {
        crate::driver_gate::cuda_call("cuMulticastCreate", || {
            // SAFETY: caller upholds `cuMulticastCreate` contract.
            unsafe { (self.create)(handle, prop) }
        })
    }

    #[track_caller]
    #[inline]
    pub(super) unsafe fn add_device(&self, handle: u64, dev: i32) -> CuResult {
        crate::driver_gate::cuda_call("cuMulticastAddDevice", || {
            // SAFETY: caller upholds `cuMulticastAddDevice` contract.
            unsafe { (self.add_device)(handle, dev) }
        })
    }

    #[track_caller]
    #[inline]
    pub(super) unsafe fn bind_mem(
        &self,
        mc_handle: u64,
        mc_offset: usize,
        mem_handle: u64,
        mem_offset: usize,
        size: usize,
        flags: u64,
    ) -> CuResult {
        crate::driver_gate::cuda_call("cuMulticastBindMem", || {
            // SAFETY: caller upholds `cuMulticastBindMem` contract.
            unsafe { (self.bind_mem)(mc_handle, mc_offset, mem_handle, mem_offset, size, flags) }
        })
    }

    #[track_caller]
    #[inline]
    pub(super) unsafe fn unbind(
        &self,
        mc_handle: u64,
        dev: i32,
        mc_offset: usize,
        size: usize,
    ) -> CuResult {
        crate::driver_gate::cuda_call("cuMulticastUnbind", || {
            // SAFETY: caller upholds `cuMulticastUnbind` contract.
            unsafe { (self.unbind)(mc_handle, dev, mc_offset, size) }
        })
    }
}

/// How a symmetric buffer's memory is filled once, when the buffer is made: the state a kernel's
/// protocol starts from (a Lamport buffer's empty slots, a barrier's zeroed flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fill {
    /// Every byte zero.
    Zero,
    /// Every 16-bit word this pattern (`0x8000`: BF16 `-0.0` in every element).
    Bits16(u16),
    /// Every 32-bit word this pattern (`0x8000_0000`: FP32 `-0.0` in every element).
    Bits32(u32),
}

impl fmt::Display for Fill {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero => formatter.write_str("zeros"),
            Self::Bits16(bits) => write!(formatter, "the 16-bit word {bits:#06x}"),
            Self::Bits32(bits) => write!(formatter, "the 32-bit word {bits:#010x}"),
        }
    }
}

/// What a reservation of a symmetric buffer asks: `bytes` of every rank's memory bound to the
/// multicast object, filled with `fill`, and `local_bytes` of each rank's memory alone, zeroed.
///
/// A buffer is its name and its reservation: every rank of one generation of a kernel reserves
/// a name with the same reservation, and a reservation of the name that states another is
/// another buffer ([`SymmetricHeap::reserve`]), which a generation whose kernel changed the
/// buffer's size or fill reserves beside the one its predecessor serves with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reservation {
    pub bytes: usize,
    pub local_bytes: usize,
    pub fill: Fill,
}

impl fmt::Display for Reservation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} bytes filled with {} and {} local bytes",
            self.bytes, self.fill, self.local_bytes
        )
    }
}

/// One symmetric buffer as one rank reaches it: addresses in the rank's device's view of the
/// process's address space.
///
/// A store or a reduction through `multicast` with a `multimem` instruction reaches the same
/// offset of every rank's memory, and a `multimem` load reduction reads them all. An ordinary
/// load or store through `peers` reaches one rank's memory: rank `r`'s lies at
/// `peers + r * bytes`, this rank's own (`unicast`) among them, so a kernel can store a shard
/// straight into the rank that reduces it. `local` is memory of this rank alone (a kernel's
/// sequence counters). The heap filled the memory once when it made the buffer and never touches
/// it again.
/// Each range comes with its lease, which a tensor lent over it and a graph captured over that
/// tensor hold; the communicator is destroyed only once none is held.
#[derive(Clone, Debug)]
pub struct SymmetricWindow {
    /// This rank's own memory bound to the object: `peers + rank * bytes`.
    pub unicast: u64,
    /// The object's multicast address range on this rank.
    pub multicast: u64,
    /// Every rank's memory bound to the object, rank by rank, `ranks * bytes` bytes, which this
    /// rank's device loads from and stores to directly (over NVLink for a peer's).
    pub peers: u64,
    /// This rank's index in the communicator.
    pub rank: usize,
    /// The ranks whose memory `peers` holds: the communicator's size.
    pub ranks: usize,
    /// The bytes of each rank's memory and of `multicast`: the reservation's bytes rounded up to
    /// the multicast granularity ([`SymmetricHeap::extent`]), the stride of `peers`.
    pub bytes: usize,
    /// This rank's own memory, zeroed when the buffer was made; 0 when the reservation asked none.
    pub local: u64,
    /// The bytes of `local`.
    pub local_bytes: usize,
    /// The lease of `multicast`'s `bytes`.
    pub multicast_lease: Lease,
    /// The lease of `peers`' `ranks * bytes`, `unicast`'s among them.
    pub peers_lease: Lease,
    /// The lease of `local`'s `local_bytes` (empty when `local_bytes == 0`).
    pub local_lease: Lease,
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
    /// Ledger reservation covering `phys_handle`; dropped in `MulticastBuffer::drop` after
    /// `cuMemRelease` completes.
    _reservation: PrivateReservation,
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
    /// The granularity every extent of a team's buffers is a multiple of: the multicast
    /// object's minimum granularity and every device's physical allocation granularity, so
    /// `cuMulticastCreate`, `cuMemCreate` and `cuMulticastBindMem` all accept the same extent.
    fn granularity(
        api: &'static MulticastApi,
        driver: &'static Driver,
        devices: &[DeviceId],
    ) -> Result<usize> {
        let prop = CuMulticastObjectProp {
            num_devices: u32::try_from(devices.len())
                .map_err(|_| Error::invalid("multicast team exceeds u32 device count"))?,
            _pad: 0,
            size: NOMINAL_BYTES,
            handle_types: 0,
            flags: 0,
        };
        let mut mc_gran = 0usize;
        driver.check(
            // SAFETY: driver reads `prop` and writes minimum multicast granularity.
            unsafe { api.get_granularity(&mut mc_gran, &prop, CU_MULTICAST_GRANULARITY_MINIMUM) },
            "cuMulticastGetGranularity",
        )?;
        if mc_gran == 0 {
            return Err(Error::invalid("zero multicast granularity"));
        }

        let mut gran = mc_gran;
        for &device in devices {
            let alloc_prop =
                sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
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
        Ok(gran)
    }

    /// A multicast object of `bytes` (a multiple of `gran`, [`Self::granularity`]) over
    /// `devices`, every rank's memory mapped into the team range and filled with `fill`; the
    /// fill completed on every device when this returns.
    fn create(
        api: &'static MulticastApi,
        driver: &'static Driver,
        devices: &[DeviceId],
        gran: usize,
        bytes: usize,
        fill: Fill,
    ) -> Result<Self> {
        if bytes == 0 || !bytes.is_multiple_of(gran) {
            return Err(Error::invalid(format!(
                "a multicast object of {bytes} bytes is no whole number of {gran}-byte granules"
            )));
        }
        let prop = CuMulticastObjectProp {
            num_devices: u32::try_from(devices.len())
                .map_err(|_| Error::invalid("multicast team exceeds u32 device count"))?,
            _pad: 0,
            size: bytes,
            handle_types: 0,
            flags: 0,
        };
        let dev_handles = devices
            .iter()
            .map(|device| device.handle())
            .collect::<Result<Vec<_>>>()?;

        let mut mc_handle = 0u64;
        {
            let _gate = crate::driver_gate::enter_driver_op("cuMulticastCreate");
            driver.check(
                // SAFETY: driver reads `prop` and writes a new multicast object handle.
                unsafe { api.create(&mut mc_handle, &prop) },
                "cuMulticastCreate",
            )?;
        }

        // Wrap early so Drop cleans up the multicast handle and any partial per-device
        // allocations if a later step fails.
        let mut buffer = Self {
            mc_handle,
            bytes,
            team: 0,
            slices: Vec::with_capacity(devices.len()),
        };

        for &dev_handle in &dev_handles {
            let _gate = crate::driver_gate::enter_driver_op("cuMulticastAddDevice");
            driver.check(
                // SAFETY: `mc_handle` is live and `dev_handle` is a distinct valid device.
                unsafe { api.add_device(buffer.mc_handle, dev_handle) },
                "cuMulticastAddDevice",
            )?;
        }

        // Create per-device physical allocations in parallel across all devices, bind them onto
        // the shared multicast object, and map + fill each device's unicast/multicast views in
        // parallel so setup latency scales as 1 GPU instead of N GPUs serially. Each physical
        // allocation is wrapped in `OwnedAllocationHandle` at creation so any partial failure
        // across devices releases every unbound allocation automatically on drop.
        let created: Vec<
            Result<(
                PrimaryContext,
                i32,
                OwnedAllocationHandle,
                PrivateReservation,
            )>,
        > = std::thread::scope(|scope| {
            let handles: Vec<_> = devices
                .iter()
                .zip(&dev_handles)
                .map(|(&device, &dev_handle)| {
                    scope.spawn(
                        move || -> Result<(
                            PrimaryContext,
                            i32,
                            OwnedAllocationHandle,
                            PrivateReservation,
                        )> {
                            let reservation =
                                private::reserve(device, bytes as u64, NvmlPresence::Counted)?;
                            let _window = private::lock_device_window(device);
                            let context = PrimaryContext::retain(device)?;
                            let _guard = context.enter()?;
                            let alloc_prop = sys::CUmemAllocationProp::device(
                                dev_handle,
                                sys::CU_MEM_HANDLE_TYPE_NONE,
                            );
                            let mut phys_handle = 0u64;
                            {
                                let _gate = crate::driver_gate::enter_driver_op("cuMemCreate");
                                driver.check(
                                    // SAFETY: driver creates a `bytes`-sized physical allocation on `device`.
                                    unsafe {
                                        driver.mem_create(&mut phys_handle, bytes, &alloc_prop, 0)
                                    },
                                    "cuMemCreate",
                                )?;
                            }
                            // SAFETY: `cuMemCreate` returned a fresh handle owned exclusively here.
                            let owned = unsafe { OwnedAllocationHandle::from_raw(phys_handle) };
                            reservation.mark_nvml_live();
                            Ok((context, dev_handle, owned, reservation))
                        },
                    )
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

        let phys_allocs: Vec<(
            PrimaryContext,
            i32,
            OwnedAllocationHandle,
            PrivateReservation,
        )> = created.into_iter().collect::<Result<Vec<_>>>()?;

        for (context, dev_handle, phys_handle, reservation) in phys_allocs {
            in_context(context.raw(), |driver| {
                let _gate = crate::driver_gate::enter_driver_op("cuMulticastBindMem");
                driver.check(
                    // SAFETY: all devices were added above; `bytes` meets granularity.
                    unsafe { api.bind_mem(buffer.mc_handle, 0, phys_handle.raw(), 0, bytes, 0) },
                    "cuMulticastBindMem",
                )
            })?;
            buffer.slices.push(DeviceSlice {
                context,
                dev_handle,
                phys_handle: phys_handle.into_raw(),
                uc_addr: 0,
                mc_addr: 0,
                _reservation: reservation,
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
        // team passed the peer-access check in `Team::try_new`.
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
                        // from it reaches every rank. `ReservedAddress` frees the reservation
                        // automatically if `map_and_grant` fails.
                        let access = sys::CUmemAccessDesc::device(
                            slice.dev_handle,
                            sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                        );
                        let mc_addr = ReservedAddress::reserve(driver, bytes, gran)?;
                        map_and_grant(
                            driver,
                            mc_addr.address(),
                            bytes,
                            mc_handle,
                            std::slice::from_ref(&access),
                        )?;
                        slice.mc_addr = mc_addr.into_raw();

                        // The fill is the buffer's first state: complete on the device before
                        // the buffer is handed to any kernel, which the synchronization orders.
                        // `uc_addr` is mapped read-write for `bytes` bytes, a whole number of
                        // granules, on `device`.
                        fill_device_memory(uc_addr, bytes, fill, device)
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

            // Unmap VAs and unbind physical memory before releasing handles, releasing
            // `driver_gate` between slices so live collective graph launches interleave.
            for slice in &slices {
                if reclaim::discarding() {
                    return result;
                }
                let step = in_context(slice.context.raw(), |driver| {
                    let _background = crate::driver_gate::enter_background("multicast_vmm");
                    let mut local = Ok(());
                    if slice.mc_addr != 0 {
                        {
                            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                            // SAFETY: `mc_addr` was mapped by this buffer.
                            local = local.and(driver.check(
                                unsafe { driver.mem_unmap(slice.mc_addr, bytes) },
                                "cuMemUnmap",
                            ));
                        }
                        {
                            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                            // SAFETY: `mc_addr` was reserved by this buffer.
                            local = local.and(driver.check(
                                unsafe { driver.mem_address_free(slice.mc_addr, bytes) },
                                "cuMemAddressFree",
                            ));
                        }
                    }
                    if slice.uc_addr != 0 {
                        let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                        // SAFETY: `uc_addr` is this rank's place in the team range, mapped by
                        // this buffer; the range itself is freed below.
                        local = local.and(driver.check(
                            unsafe { driver.mem_unmap(slice.uc_addr, bytes) },
                            "cuMemUnmap",
                        ));
                    }
                    if let Some(api) = api {
                        let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                        // SAFETY: `slice.phys_handle` was bound onto `mc_handle` for `dev_handle`.
                        local = local.and(driver.check(
                            unsafe { api.unbind(mc_handle, slice.dev_handle, 0, bytes) },
                            "cuMulticastUnbind",
                        ));
                    }
                    {
                        let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                        // SAFETY: `slice.phys_handle` is owned exclusively by this buffer.
                        local = local.and(driver.check(
                            unsafe { driver.mem_release(slice.phys_handle) },
                            "cuMemRelease",
                        ));
                    }
                    local
                });
                result = result.and(step);
                std::thread::yield_now();
            }

            if team != 0 && !reclaim::discarding() {
                let team_bytes = bytes * slices.len();
                let first = slices.first().map(|slice| slice.context.raw());
                let free = |driver: &'static Driver| {
                    let _gate = crate::driver_gate::enter_driver_op("cuMemAddressFree");
                    driver.check(
                        // SAFETY: every rank's place in the team range was unmapped above
                        // and the range was reserved by this buffer.
                        unsafe { driver.mem_address_free(team, team_bytes) },
                        "cuMemAddressFree",
                    )
                };
                result = result.and(match first {
                    Some(context) => in_context(context, free),
                    None => free(driver),
                });
            }

            if !reclaim::discarding() {
                let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                // SAFETY: all device bindings were unbound above; release the multicast object.
                result = result
                    .and(driver.check(unsafe { driver.mem_release(mc_handle) }, "cuMemRelease"));
            }
            // Drop `slices` (and their `PrivateReservation` guards) after every `cuMemRelease`
            // has executed so `Item::Private` lowers only after HBM returns to the driver.
            drop(slices);
            result
        });
    }
}

/// A made symmetric buffer: the reservation that made it, its multicast object and each rank's
/// own memory, by rank.
struct Made {
    reservation: Reservation,
    region: MulticastBuffer,
    /// Each rank's zeroed local memory, `None` where the reservation asked none.
    locals: Vec<Option<PrivateAllocation>>,
    /// Per rank, what every lease of a window of the buffer holds ([`SymmetricHeap::window`]):
    /// the buffer is leased on a rank while the mark lives.
    marks: Vec<Weak<()>>,
    /// When the buffer was made, by the team's clock ([`Buffers::clock`]).
    made: u64,
    /// When the buffer was last reserved, by the team's clock.
    used: u64,
}

impl Made {
    /// Whether no lease of a window of the buffer is held on any rank: no tensor is lent over it
    /// and no graph or unfinished device work names it.
    fn idle(&self) -> bool {
        self.marks.iter().all(|mark| mark.strong_count() == 0)
    }
}

/// The memory of a symmetric buffer no generation reserves any longer, which the team keeps to
/// make a later buffer of the same extent with ([`Team::make`]): the process's device memory for
/// symmetric buffers stands at what two generations take and is never returned to the driver
/// while the communicator lives.
struct Spare {
    region: MulticastBuffer,
    locals: Vec<Option<PrivateAllocation>>,
    local_bytes: usize,
}

/// The symmetric buffers of a team: every buffer made under each name, one per reservation, and
/// the memory of the buffers retired.
#[derive(Default)]
struct Buffers {
    made: BTreeMap<String, Vec<Made>>,
    spares: Vec<Spare>,
    /// Counts the team's reservations: each buffer states when it was made and last reserved.
    clock: u64,
}

impl Buffers {
    /// The buffer of `name` that `reservation` states, reserved now.
    fn find(&mut self, name: &str, reservation: &Reservation) -> Option<&mut Made> {
        self.clock += 1;
        let clock = self.clock;
        let made = self
            .made
            .get_mut(name)?
            .iter_mut()
            .find(|made| made.reservation == *reservation)?;
        made.used = clock;
        Some(made)
    }

    /// Retires every buffer that a later buffer of its name superseded and no generation uses:
    /// one made before the newest of its name, not reserved since that one was made, and idle
    /// on every rank ([`Made::idle`]). The generation that serves holds leases of its buffers
    /// through its graphs and reserves them again in its eager forwards, so its buffers stay,
    /// as do the newest of each name, which a successor that prepares reserves; what a
    /// predecessor that retired, or a successor rolled back, held becomes a spare.
    ///
    /// A buffer is idle on every rank only once every collective that named it completed on
    /// every device, so all ranks are at the same point of its protocol. A retired buffer that is
    /// reserved again (an eager forward of a generation that reserved it last before its
    /// successor's buffer was made) is therefore made anew in the state its first reservation
    /// gave it, the same for every rank, as at the communicator's start.
    ///
    /// The caller flushed the reclaimer first, so the leases of graphs whose last replay passed
    /// were returned.
    fn retire(&mut self) {
        for buffers in self.made.values_mut() {
            let Some(newest) = buffers.iter().map(|made| made.made).max() else {
                continue;
            };
            let (retired, kept): (Vec<Made>, Vec<Made>) = std::mem::take(buffers)
                .into_iter()
                .partition(|made| made.made < newest && made.used < newest && made.idle());
            *buffers = kept;
            self.spares.extend(retired.into_iter().map(|made| Spare {
                region: made.region,
                locals: made.locals,
                local_bytes: made.reservation.local_bytes,
            }));
        }
    }
}

/// The devices of one single-process communicator that NVSwitch multicast joins, and the
/// symmetric buffers made over them, by name. Every rank's [`SymmetricHeap`] holds it; the last
/// one's drop releases every buffer.
struct Team {
    api: &'static MulticastApi,
    /// The communicator's devices, by rank.
    devices: Vec<DeviceId>,
    /// What every buffer's extent is a multiple of ([`MulticastBuffer::granularity`]).
    granularity: usize,
    /// The buffers made so far. A reservation that makes one holds the lock until the buffer is
    /// filled on every device, so a rank that reserves the same name meanwhile waits and then
    /// finds it made.
    buffers: Mutex<Buffers>,
}

impl Team {
    /// The team of `devices`, or `None` when they cannot share multicast memory: fewer than two,
    /// a device twice, a device without NVSwitch multicast or peer access to every other, a
    /// driver without the multicast entry points, or a multicast object of one granule that
    /// cannot be made over them.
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
        let granularity = MulticastBuffer::granularity(api, driver, devices).ok()?;

        // The attributes say the devices could; one granule made and released says the fabric
        // does, so every buffer the heap makes later is made the same way (a host whose fabric
        // manager refuses multicast objects has no heap, and its collectives take NCCL's paths).
        let probe =
            MulticastBuffer::create(api, driver, devices, granularity, granularity, Fill::Zero)
                .ok()?;
        drop(probe);

        Some(Arc::new(Self {
            api,
            devices: devices.to_vec(),
            granularity,
            buffers: Mutex::new(Buffers::default()),
        }))
    }

    /// The extent a buffer of `bytes` takes on every rank: `bytes` rounded up to whole granules.
    fn extent(&self, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Err(Error::invalid("a symmetric buffer of no bytes"));
        }
        bytes
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| Error::invalid(format!("a symmetric buffer of {bytes} bytes overflows")))
    }

    /// Makes the buffer `reservation` asks on every device of the team, filled and zeroed: over
    /// the memory of a spare of the same extent when `buffers` keeps one, which is filled again
    /// as the reservation states, or over memory new to the team otherwise.
    fn make(&self, buffers: &mut Buffers, reservation: Reservation) -> Result<Made> {
        let driver = driver()?;
        let bytes = self.extent(reservation.bytes)?;
        let spare = buffers
            .spares
            .iter()
            .position(|spare| spare.region.bytes == bytes)
            .map(|at| buffers.spares.swap_remove(at));

        let (region, mut kept) = match spare {
            Some(spare) => {
                // The spare is idle on every rank: no kernel reads or writes it while it is
                // filled anew, and the fill completes on every device before this returns.
                for (slice, &device) in spare.region.slices.iter().zip(&self.devices) {
                    let _guard = slice.context.enter()?;
                    fill_device_memory(slice.uc_addr, bytes, reservation.fill, device)?;
                }
                let kept = (spare.local_bytes == reservation.local_bytes).then_some(spare.locals);
                (spare.region, kept)
            }
            None => (
                MulticastBuffer::create(
                    self.api,
                    driver,
                    &self.devices,
                    self.granularity,
                    bytes,
                    reservation.fill,
                )?,
                None,
            ),
        };

        let mut locals = Vec::with_capacity(self.devices.len());
        for (rank, &device) in self.devices.iter().enumerate() {
            if reservation.local_bytes == 0 {
                locals.push(None);
                continue;
            }
            let local = match kept.as_mut().and_then(|kept| kept[rank].take()) {
                Some(local) => local,
                None => private::allocate(device, reservation.local_bytes)?,
            };
            let stream = Stream::with_least_priority(device)?;
            // SAFETY: the allocation belongs to this buffer alone and no kernel addresses it yet.
            unsafe { memset_d8(local.address(), 0, reservation.local_bytes, &stream)? };
            stream.synchronize()?;
            locals.push(Some(local));
        }

        buffers.clock += 1;
        Ok(Made {
            reservation,
            region,
            locals,
            marks: self.devices.iter().map(|_| Weak::new()).collect(),
            made: buffers.clock,
            used: buffers.clock,
        })
    }
}

/// The symmetric buffers of a communicator's ranks, as one rank reaches them: the heap every rank
/// of a single-process NVSwitch multicast communicator shares ([`super::Communicator::symmetric`]).
///
/// A buffer is reserved by name and reservation. The first reservation of the two, by whichever
/// rank comes first, makes it for every rank (one multicast object of the reservation's extent,
/// each rank's memory bound to it and filled, each rank's local memory zeroed) and every later
/// reservation of both returns the same buffer. A reservation of a name that states another
/// buffer makes one beside it: a generation update whose kernel resizes its buffer prepares with
/// the new one while the serving generation keeps its own, and the buffer of a generation that
/// retired is retired in turn once a later one of its name is made. Making a buffer
/// allocates, maps and fills device memory of every rank and waits for the fill: it is host work
/// no CUDA graph can record, so the engine reserves every buffer in its profile run, before any
/// capture, and a capture only finds buffers ([`Self::reserved`]).
#[derive(Clone)]
enum HeapBackend {
    Local(Arc<Team>),
    Fabric {
        team: Arc<super::fabric::FabricTeam>,
        local_idx: usize,
    },
}

#[derive(Clone)]
pub struct SymmetricHeap {
    backend: HeapBackend,
    rank: usize,
    /// What every window's ranges are leased from: the communicator's destruction waits for and
    /// refuses while a lease of any symmetric buffer is held.
    lender: Arc<Lender>,
}

impl fmt::Debug for SymmetricHeap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (ranks, granularity) = match &self.backend {
            HeapBackend::Local(team) => (team.devices.len(), team.granularity),
            HeapBackend::Fabric { team, .. } => (team.ranks(), team.granularity()),
        };
        formatter
            .debug_struct("SymmetricHeap")
            .field("rank", &self.rank)
            .field("ranks", &ranks)
            .field("granularity", &granularity)
            .finish_non_exhaustive()
    }
}

impl SymmetricHeap {
    pub(super) fn from_fabric(
        team: Arc<super::fabric::FabricTeam>,
        rank: usize,
        local_idx: usize,
        lender: Arc<Lender>,
    ) -> Self {
        Self {
            backend: HeapBackend::Fabric { team, local_idx },
            rank,
            lender,
        }
    }

    /// This rank's index in the communicator.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The communicator's ranks.
    pub fn ranks(&self) -> usize {
        match &self.backend {
            HeapBackend::Local(team) => team.devices.len(),
            HeapBackend::Fabric { team, .. } => team.ranks(),
        }
    }

    /// Process-local identity of the underlying team backing this heap handle, used to deduplicate
    /// deferred reservations per communicator without hashing pointers across hosts.
    pub fn team_id(&self) -> usize {
        match &self.backend {
            HeapBackend::Local(team) => Arc::as_ptr(team) as usize,
            HeapBackend::Fabric { team, .. } => Arc::as_ptr(team) as usize,
        }
    }

    fn granularity(&self) -> usize {
        match &self.backend {
            HeapBackend::Local(team) => team.granularity,
            HeapBackend::Fabric { team, .. } => team.granularity(),
        }
    }

    /// Placeholder [`SymmetricWindow`] for meta profiling when actual device carving is deferred
    /// until parallel profiling finishes and commits every buffer in canonical order.
    ///
    /// Preserves the real window's rounded extent, rank geometry, granularity alignment, and
    /// `unicast == peers + rank * bytes` without touching device memory or advancing a fabric
    /// arena's granule cursor.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `reservation` asks no bytes or overflows the address space.
    pub fn meta_window(&self, reservation: Reservation) -> Result<SymmetricWindow> {
        let bytes = self.extent(reservation.bytes)?;
        meta_window_for(
            self.rank,
            self.ranks(),
            self.granularity(),
            bytes,
            reservation.local_bytes,
        )
    }

    /// Deterministic digest of this heap's carved fabric arena layout (buffer names, reservations,
    /// and granule offsets), or `None` for a single-process local heap whose allocations are shared
    /// in one process. Every host sharing a fabric communicator must agree on this digest before
    /// any collective executes.
    pub fn layout_digest(&self) -> Option<u64> {
        match &self.backend {
            HeapBackend::Local(_) => None,
            HeapBackend::Fabric { team, .. } => Some(team.layout_digest()),
        }
    }

    /// The bytes of each rank's memory a reservation of `bytes` takes: `bytes` rounded up to the
    /// multicast granularity of the team's devices (2 MiB on current devices).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for no bytes, or an extent that overflows.
    pub fn extent(&self, bytes: usize) -> Result<usize> {
        match &self.backend {
            HeapBackend::Local(team) => team.extent(bytes),
            HeapBackend::Fabric { team, .. } => team.extent(bytes),
        }
    }

    /// The buffer `name` of `reservation` as this rank reaches it, made by this reservation when
    /// no earlier one of both made it (on every rank, filled and zeroed before this returns).
    ///
    /// On a heap of this process's devices, a reservation that makes a buffer first retires the
    /// buffers a later one of their names superseded and no generation uses, whose memory makes
    /// later buffers of the same extent. A fabric heap carves each buffer from its arena's spare
    /// granules and keeps every buffer it carved (`fabric::FabricState::map`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `reservation` asks no bytes; the driver's error when the
    /// buffer cannot be made, in which case no part of it stays.
    pub fn reserve(&self, name: &str, reservation: Reservation) -> Result<SymmetricWindow> {
        match &self.backend {
            HeapBackend::Local(team) => {
                if let Some(made) = lock(&team.buffers).find(name, &reservation) {
                    return Ok(self.window(made));
                }

                // A buffer is made: the leases of graphs whose last replay passed return before
                // the buffers retire. A rank that made it meanwhile is found under the lock.
                reclaim::flush()?;
                let mut buffers = lock(&team.buffers);
                if let Some(made) = buffers.find(name, &reservation) {
                    return Ok(self.window(made));
                }
                buffers.retire();
                let mut made = team.make(&mut buffers, reservation)?;
                let window = self.window(&mut made);
                buffers.made.entry(name.to_owned()).or_default().push(made);
                Ok(window)
            }
            HeapBackend::Fabric { team, local_idx } => {
                team.reserve(name, reservation, self.rank, *local_idx, &self.lender)
            }
        }
    }

    /// Refuses while any lease lent from this rank's symmetric buffers is still held.
    pub(super) fn require_idle(&self) -> Result<()> {
        self.lender
            .require_idle("a communicator's symmetric buffers")
    }

    /// The buffer `name` of `reservation` as this rank reaches it when a reservation made it,
    /// `None` otherwise: what a reservation finds without making or retiring anything.
    pub fn reserved(&self, name: &str, reservation: Reservation) -> Option<SymmetricWindow> {
        match &self.backend {
            HeapBackend::Local(team) => {
                let mut buffers = lock(&team.buffers);
                let made = buffers.find(name, &reservation)?;
                Some(self.window(made))
            }
            HeapBackend::Fabric { team, local_idx } => {
                team.reserved(name, reservation, self.rank, *local_idx, &self.lender)
            }
        }
    }

    /// The window of `made` on this rank. Every lease of it holds the rank's mark of the buffer
    /// ([`Made::idle`]) beside a lease of the heap's lender, which the communicator's destruction
    /// waits for.
    fn window(&self, made: &mut Made) -> SymmetricWindow {
        let region = &made.region;
        let slice = &region.slices[self.rank];
        let ranks = region.slices.len();
        let local = made.locals[self.rank].as_ref();
        let local_addr = local.map_or(0, PrivateAllocation::address);
        let local_bytes = made.reservation.local_bytes;

        let mark = made.marks[self.rank].upgrade().unwrap_or_else(|| {
            let mark = Arc::new(());
            made.marks[self.rank] = Arc::downgrade(&mark);
            mark
        });
        // SAFETY: the team range is the buffer's, mapped as long as the team keeps the buffer,
        // which it retires only once no lease holds the mark beside this one.
        let held = unsafe {
            self.lender.lease_symmetric(DeviceRange::new(
                DevicePtr::from_address(region.team),
                ranks * region.bytes,
            ))
        };
        let lender = Lender::keeping((held, mark));
        let lease = |address: u64, bytes: usize| {
            // SAFETY: the ranges are the buffer's mappings and this rank's allocation, which the
            // team keeps while any lease holds the buffer's mark and the communicator lives; its
            // destruction asks the heap's lender first (`Communicator::destroy`), which every
            // lease of `lender` holds a lease of.
            unsafe {
                lender.lease_symmetric(DeviceRange::new(DevicePtr::from_address(address), bytes))
            }
        };
        let local_lease = if local_bytes == 0 {
            Lease::empty()
        } else {
            lease(local_addr, local_bytes)
        };
        SymmetricWindow {
            unicast: slice.uc_addr,
            multicast: slice.mc_addr,
            peers: region.team,
            rank: self.rank,
            ranks,
            bytes: region.bytes,
            local: local_addr,
            local_bytes,
            multicast_lease: lease(slice.mc_addr, region.bytes),
            peers_lease: lease(region.team, ranks * region.bytes),
            local_lease,
        }
    }
}

/// Builds a non-owning placeholder [`SymmetricWindow`] for meta profiling without device carving.
fn meta_window_for(
    rank: usize,
    ranks: usize,
    granularity: usize,
    bytes: usize,
    local_bytes: usize,
) -> Result<SymmetricWindow> {
    let gran = u64::try_from(granularity.max(4096))
        .map_err(|_| Error::invalid("symmetric granularity overflows u64"))?;
    let extent = u64::try_from(bytes)
        .map_err(|_| Error::invalid("symmetric buffer extent overflows u64"))?;
    let team_bytes = extent
        .checked_mul(ranks as u64)
        .ok_or_else(|| Error::invalid("symmetric team range size overflows u64"))?;
    let multicast = gran;
    let peers = multicast
        .checked_add(extent)
        .ok_or_else(|| Error::invalid("symmetric meta window overflows u64"))?;
    let unicast = peers
        .checked_add(
            extent
                .checked_mul(rank as u64)
                .ok_or_else(|| Error::invalid("symmetric rank offset overflows u64"))?,
        )
        .ok_or_else(|| Error::invalid("symmetric unicast address overflows u64"))?;
    let local = if local_bytes == 0 {
        0
    } else {
        peers
            .checked_add(team_bytes)
            .ok_or_else(|| Error::invalid("symmetric local address overflows u64"))?
    };
    Ok(SymmetricWindow {
        unicast,
        multicast,
        peers,
        rank,
        ranks,
        bytes,
        local,
        local_bytes,
        multicast_lease: Lease::empty(),
        peers_lease: Lease::empty(),
        local_lease: Lease::empty(),
    })
}

/// This rank's heap of a single-process communicator: a two-phase in-process rendezvous keyed by
/// the communicator's `UniqueId`.
///
/// Guarantees all-or-nothing consensus across all `size` local threads: either every rank
/// receives a heap over the same team, or every rank receives `None` and the communicator goes
/// without one. Waits are bounded by [`RENDEZVOUS_TIMEOUT`] so a hung or crashed peer never
/// wedges the process.
pub(super) fn rendezvous(
    device: DeviceId,
    size: i32,
    rank: i32,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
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
        Team::try_new,
        |team| {
            // Couple the lender to `Arc<Team>` so every minted `Lease` transitively keeps the
            // multicast buffers mapped until the final lease drops, even if the communicator or
            // heap drops while a lease is still live.
            let lender = Arc::new(Lender::keeping(Arc::clone(&team)));
            Some(SymmetricHeap {
                backend: HeapBackend::Local(team),
                rank,
                lender,
            })
        },
    )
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

impl RendezvousSlot {
    /// Waits under `state` until `condition` holds or `state.aborted` is set, aborting the slot
    /// and waking all peers if `deadline` expires first.
    fn wait_until<'a>(
        &'a self,
        mut state: std::sync::MutexGuard<'a, RendezvousState>,
        deadline: Instant,
        mut condition: impl FnMut(&RendezvousState) -> bool,
    ) -> std::sync::MutexGuard<'a, RendezvousState> {
        while !condition(&state) && !state.aborted {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .filter(|duration| !duration.is_zero());
            let Some(remaining) = remaining else {
                state.aborted = true;
                state.all_ready = false;
                self.ready.notify_all();
                break;
            };
            let wait_result;
            (state, wait_result) = wait_condvar_timeout(&self.ready, state, remaining);
            if wait_result.timed_out() && !condition(&state) {
                state.aborted = true;
                state.all_ready = false;
                self.ready.notify_all();
                break;
            }
        }
        state
    }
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
            state = slot.wait_until(state, deadline, |s| s.arrived >= size);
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
        let state = slot.wait_until(lock(&slot.state), deadline, |s| s.group_done);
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
            state = slot.wait_until(state, deadline, |s| s.finished >= size);
            let ready = state.all_ready && !state.aborted && state.finished == size;
            (ready, !ready)
        }
    };

    if should_remove {
        remove_rendezvous_slot(&key);
    }

    if all_ready { built } else { None }
}

pub(super) fn wait_condvar_timeout<'a, T>(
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

/// Fills `bytes` at `addr` on `device` with `fill` and synchronizes the fill stream.
pub(super) fn fill_device_memory(
    addr: u64,
    bytes: usize,
    fill: Fill,
    device: DeviceId,
) -> Result<()> {
    let stream = Stream::with_least_priority(device)?;
    // SAFETY: `addr` is mapped read-write for `bytes` bytes on `device`, and `bytes` is a whole
    // number of granules (a multiple of both 2 and 4 bytes).
    unsafe {
        match fill {
            Fill::Zero => memset_d8(addr, 0, bytes, &stream)?,
            Fill::Bits16(bits) => memset_d16(addr, bits, bytes / 2, &stream)?,
            Fill::Bits32(bits) => memset_d32(addr, bits, bytes / 4, &stream)?,
        }
    }
    stream.synchronize()
}

/// Maps `handle` starting at `offset` onto `addr` for `bytes` and grants the access of every
/// descriptor in `access`; on failure nothing stays mapped and the caller still owns the
/// reservation.
pub(super) fn map_and_grant_at(
    driver: &Driver,
    addr: u64,
    bytes: usize,
    offset: usize,
    handle: u64,
    access: &[sys::CUmemAccessDesc],
) -> Result<()> {
    let _gate = crate::driver_gate::enter_driver_op("cuMemMap");
    driver.check(
        // SAFETY: `addr` was reserved for `bytes` and is not yet mapped; `offset` and `bytes`
        // are multiples of the allocation granularity.
        unsafe { driver.mem_map(addr, bytes, offset, handle, 0) },
        "cuMemMap",
    )?;
    if let Err(err) = driver.check(
        // SAFETY: `addr` is mapped for `bytes`; `access` holds `access.len()` descriptors.
        unsafe { driver.mem_set_access(addr, bytes, access.as_ptr(), access.len()) },
        "cuMemSetAccess",
    ) {
        // SAFETY: unwind the mapping created immediately above.
        let _ = unsafe { driver.mem_unmap(addr, bytes) };
        return Err(err);
    }
    Ok(())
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
    map_and_grant_at(driver, addr, bytes, 0, handle, access)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub(super) fn lcm(a: usize, b: usize) -> usize {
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

    #[test]
    fn meta_window_preserves_alignment_and_rank_stride_without_overlapping() {
        let gran = 2 * 1024 * 1024;
        let bytes = 4 * 1024 * 1024;
        let window = meta_window_for(5, 8, gran, bytes, 512).unwrap();
        assert_eq!(window.rank, 5);
        assert_eq!(window.ranks, 8);
        assert_eq!(window.bytes, bytes);
        assert_eq!(window.local_bytes, 512);
        assert_eq!(window.multicast % gran as u64, 0);
        assert_eq!(window.peers % gran as u64, 0);
        assert_eq!(window.unicast, window.peers + 5 * bytes as u64);
        assert!(window.multicast + bytes as u64 <= window.peers);
        assert!(window.peers + 8 * bytes as u64 <= window.local);

        let no_local = meta_window_for(0, 8, gran, bytes, 0).unwrap();
        assert_eq!(no_local.local, 0);
        assert_eq!(no_local.local_bytes, 0);
    }
}

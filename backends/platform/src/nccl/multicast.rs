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

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use super::UniqueId;
use super::rendezvous::{DEFAULT_RENDEZVOUS_TIMEOUT, LocalRendezvous};
use crate::driver::{
    CU_MULTICAST_GRANULARITY_MINIMUM, CuMulticastObjectProp, Driver, driver, in_context,
    reserve_addresses,
};
use crate::memory::copy::{memset_d8, memset_d16, memset_d32};
use crate::memory::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use crate::memory::vmm::{OwnedAllocationHandle, ReservedAddress};
use crate::sys::cuda as sys;
use crate::{
    DeviceAttribute, DeviceId, DevicePtr, DeviceRange, Error, Lease, Lender, Point, PrimaryContext,
    Result, Stream, lock, reclaim,
};

/// The size stated to `cuMulticastGetGranularity` when the team's granularity is read: one
/// granule of current devices. The granularity depends on the team's devices, not on the size.
pub(super) const NOMINAL_BYTES: usize = 2 * 1024 * 1024;

/// Maximum byte span unmapped or unbound per `enter_background()` + `driver_gate` hold (32 MiB),
/// matching `memory/vmm` teardown chunking so foreground collectives interleave without stalls.
const MULTICAST_CHUNK_BYTES: usize = 32 << 20;

/// Splits `total_bytes` starting at `base` into granularity-aligned `(addr, bytes)` chunks capped
/// at `max_chunk_bytes` (rounded down to a positive multiple of `granularity`).
pub(super) fn chunk_byte_runs(
    base: u64,
    total_bytes: usize,
    granularity: usize,
    max_chunk_bytes: usize,
) -> Vec<(u64, usize)> {
    if total_bytes == 0 || granularity == 0 {
        return Vec::new();
    }
    let step = (max_chunk_bytes / granularity).max(1) * granularity;
    let mut runs = Vec::with_capacity(total_bytes.div_ceil(step));
    let mut done = 0usize;
    while done < total_bytes {
        let len = (total_bytes - done).min(step);
        runs.push((base + done as u64, len));
        done += len;
    }
    runs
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
    granularity: usize,
    bytes: usize,
    /// The team range's base, `slices.len() * bytes` bytes, 0 until reserved.
    team: u64,
    slices: Vec<DeviceSlice>,
}

impl MulticastBuffer {
    /// The granularity every extent of a team's buffers is a multiple of: the multicast
    /// object's minimum granularity and every device's physical allocation granularity, so
    /// `cuMulticastCreate`, `cuMemCreate` and `cuMulticastBindMem` all accept the same extent.
    fn granularity(driver: &'static Driver, devices: &[DeviceId]) -> Result<usize> {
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
            unsafe {
                driver.multicast_get_granularity(
                    &mut mc_gran,
                    &prop,
                    CU_MULTICAST_GRANULARITY_MINIMUM,
                )
            },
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
            let _background = crate::driver_gate::enter_background("multicast_vmm_setup");
            let _gate = crate::driver_gate::enter_driver_op("cuMulticastCreate");
            driver.check(
                // SAFETY: driver reads `prop` and writes a new multicast object handle.
                unsafe { driver.multicast_create(&mut mc_handle, &prop) },
                "cuMulticastCreate",
            )?;
        }

        // Wrap early so Drop cleans up the multicast handle and any partial per-device
        // allocations if a later step fails.
        let mut buffer = Self {
            mc_handle,
            granularity: gran,
            bytes,
            team: 0,
            slices: Vec::with_capacity(devices.len()),
        };

        for &dev_handle in &dev_handles {
            let _background = crate::driver_gate::enter_background("multicast_vmm_setup");
            let _gate = crate::driver_gate::enter_driver_op("cuMulticastAddDevice");
            driver.check(
                // SAFETY: `mc_handle` is live and `dev_handle` is a distinct valid device.
                unsafe { driver.multicast_add_device(buffer.mc_handle, dev_handle) },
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
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_setup");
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
                let _background = crate::driver_gate::enter_background("multicast_vmm_setup");
                let _gate = crate::driver_gate::enter_driver_op("cuMulticastBindMem");
                driver.check(
                    // SAFETY: all devices were added above; `bytes` meets granularity.
                    unsafe {
                        driver.multicast_bind_mem(
                            buffer.mc_handle,
                            0,
                            phys_handle.raw(),
                            0,
                            bytes,
                            0,
                        )
                    },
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
            let _background = crate::driver_gate::enter_background("multicast_vmm_setup");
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
                        {
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_setup");
                            map_and_grant(driver, uc_addr, bytes, slice.phys_handle, team_access)?;
                        }
                        slice.uc_addr = uc_addr;

                        // The multicast mapping is this device's alone: a `multimem` access
                        // from it reaches every rank. `ReservedAddress` frees the reservation
                        // automatically if `map_and_grant` fails.
                        let access = sys::CUmemAccessDesc::device(
                            slice.dev_handle,
                            sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                        );
                        let mc_addr = {
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_setup");
                            let mc_addr = ReservedAddress::reserve(driver, bytes, gran)?;
                            map_and_grant(
                                driver,
                                mc_addr.address(),
                                bytes,
                                mc_handle,
                                std::slice::from_ref(&access),
                            )?;
                            mc_addr
                        };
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
        let gran = self.granularity;
        let bytes = self.bytes;
        let team = self.team;
        let slices = std::mem::take(&mut self.slices);
        reclaim::defer(move || {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver()?;
            let mut result = Ok(());

            // Unmap VAs and unbind physical memory in bounded <= 32 MiB chunks through
            // `enter_background()` before releasing handles so foreground collectives interleave.
            for slice in &slices {
                if reclaim::discarding() {
                    return result;
                }
                let step = in_context(slice.context.raw(), |driver| {
                    let mut local = Ok(());
                    if slice.mc_addr != 0 {
                        for (addr, len) in
                            chunk_byte_runs(slice.mc_addr, bytes, gran, MULTICAST_CHUNK_BYTES)
                        {
                            if reclaim::discarding() {
                                return local;
                            }
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_teardown");
                            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                            // SAFETY: `[addr, addr + len)` is a mapped chunk of `mc_addr`.
                            local = local.and(
                                driver.check(unsafe { driver.mem_unmap(addr, len) }, "cuMemUnmap"),
                            );
                        }
                        if !reclaim::discarding() {
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_teardown");
                            let _gate = crate::driver_gate::enter_driver_op("cuMemAddressFree");
                            // SAFETY: `mc_addr` was reserved for `bytes`.
                            local = local.and(driver.check(
                                unsafe { driver.mem_address_free(slice.mc_addr, bytes) },
                                "cuMemAddressFree",
                            ));
                        }
                    }
                    if slice.uc_addr != 0 {
                        for (addr, len) in
                            chunk_byte_runs(slice.uc_addr, bytes, gran, MULTICAST_CHUNK_BYTES)
                        {
                            if reclaim::discarding() {
                                return local;
                            }
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_teardown");
                            let _gate = crate::driver_gate::enter_driver_op("cuMemUnmap");
                            // SAFETY: `[addr, addr + len)` is a mapped chunk of `uc_addr`.
                            local = local.and(
                                driver.check(unsafe { driver.mem_unmap(addr, len) }, "cuMemUnmap"),
                            );
                        }
                    }
                    if driver.supports_multicast() {
                        for (offset, len) in chunk_byte_runs(0, bytes, gran, MULTICAST_CHUNK_BYTES)
                        {
                            if reclaim::discarding() {
                                return local;
                            }
                            let _background =
                                crate::driver_gate::enter_background("multicast_vmm_teardown");
                            let _gate = crate::driver_gate::enter_driver_op("cuMulticastUnbind");
                            // SAFETY: `[offset, offset + len)` was bound onto `mc_handle`.
                            local = local.and(driver.check(
                                unsafe {
                                    driver.multicast_unbind(
                                        mc_handle,
                                        slice.dev_handle,
                                        offset as usize,
                                        len,
                                    )
                                },
                                "cuMulticastUnbind",
                            ));
                        }
                    }
                    if !reclaim::discarding() {
                        let _background =
                            crate::driver_gate::enter_background("multicast_vmm_teardown");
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
            }

            if team != 0 && !reclaim::discarding() {
                let team_bytes = bytes * slices.len();
                let first = slices.first().map(|slice| slice.context.raw());
                let free = |driver: &'static Driver| {
                    let _background =
                        crate::driver_gate::enter_background("multicast_vmm_teardown");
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
                let _background = crate::driver_gate::enter_background("multicast_vmm_teardown");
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
    /// The communicator's devices, by rank.
    devices: Vec<DeviceId>,
    /// What every buffer's extent is a multiple of ([`MulticastBuffer::granularity`]).
    granularity: usize,
    /// Serializes cold buffer creation so sibling ranks reserving the same name do not race to
    /// create duplicate multicast objects, while leaving [`Self::buffers`] unlocked across driver
    /// calls so concurrent [`SymmetricHeap::reserved`] lookups never block on VMM/sync work.
    create_lock: Mutex<()>,
    /// Metadata map and retired spares; held only for microsecond lookup/insertion/retirement.
    buffers: Mutex<Buffers>,
}

impl Team {
    /// The team of `devices`, or `None` when they cannot share multicast memory: fewer than two,
    /// a device twice, a device without NVSwitch multicast or peer access to every other, a
    /// driver without the multicast entry points, or a multicast object that the fabric manager
    /// refuses to create over them.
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

        let driver = driver().ok()?;
        if !driver.supports_multicast() {
            return None;
        }
        let granularity = MulticastBuffer::granularity(driver, devices).ok()?;

        // Probe multicast object creation + device attachment without allocating physical HBM or
        // launching GPU fills: a host whose fabric manager refuses multicast objects fails here
        // and falls back to NCCL with zero memory churn.
        let dev_handles = devices
            .iter()
            .map(|dev| dev.handle())
            .collect::<Result<Vec<_>>>()
            .ok()?;
        let prop = CuMulticastObjectProp {
            num_devices: u32::try_from(devices.len()).ok()?,
            _pad: 0,
            size: granularity,
            handle_types: 0,
            flags: 0,
        };
        {
            let _background = crate::driver_gate::enter_background("multicast_probe");
            let mut raw = 0u64;
            {
                let _gate = crate::driver_gate::enter_driver_op("cuMulticastCreate");
                driver
                    .check(
                        // SAFETY: `prop` is a valid CUDA 13 `CUmulticastObjectProp`.
                        unsafe { driver.multicast_create(&mut raw, &prop) },
                        "cuMulticastCreate",
                    )
                    .ok()?;
            }
            // SAFETY: fresh unmapped multicast object handle released automatically on drop.
            let probe_handle = unsafe { OwnedAllocationHandle::from_raw(raw) };
            for &dh in &dev_handles {
                let _gate = crate::driver_gate::enter_driver_op("cuMulticastAddDevice");
                driver
                    .check(
                        // SAFETY: `probe_handle` is live and `dh` is a distinct local device.
                        unsafe { driver.multicast_add_device(probe_handle.raw(), dh) },
                        "cuMulticastAddDevice",
                    )
                    .ok()?;
            }
            drop(probe_handle);
        }

        Some(Arc::new(Self {
            devices: devices.to_vec(),
            granularity,
            create_lock: Mutex::new(()),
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

    /// Prepares a buffer's multicast object and zeroed per-rank local allocations OUTSIDE
    /// `self.buffers`, reusing `spare` when provided. If filling or local allocation fails after
    /// popping a `Spare`, restores `spare` (preserving any still-owned local allocations) back
    /// into `self.buffers.spares` so retired buffers are never lost on transient error.
    fn build_unlocked(
        &self,
        reservation: Reservation,
        bytes: usize,
        spare: Option<Spare>,
    ) -> Result<(MulticastBuffer, Vec<Option<PrivateAllocation>>)> {
        let driver = driver()?;

        let (region, orig_local_bytes, mut spare_locals) = match spare {
            Some(spare) => {
                let fill_res = (|| -> Result<()> {
                    for (slice, &device) in spare.region.slices.iter().zip(&self.devices) {
                        let _guard = slice.context.enter()?;
                        fill_device_memory(slice.uc_addr, bytes, reservation.fill, device)?;
                    }
                    Ok(())
                })();
                if let Err(error) = fill_res {
                    lock(&self.buffers).spares.push(spare);
                    return Err(error);
                }
                (spare.region, Some(spare.local_bytes), Some(spare.locals))
            }
            None => (
                MulticastBuffer::create(
                    driver,
                    &self.devices,
                    self.granularity,
                    bytes,
                    reservation.fill,
                )?,
                None,
                None,
            ),
        };

        let reuse_locals = orig_local_bytes == Some(reservation.local_bytes);
        let mut locals = Vec::with_capacity(self.devices.len());
        let build_locals = (|| -> Result<()> {
            for (rank, &device) in self.devices.iter().enumerate() {
                if reservation.local_bytes == 0 {
                    locals.push(None);
                    continue;
                }
                let local = if reuse_locals {
                    match spare_locals.as_mut().and_then(|kept| kept[rank].take()) {
                        Some(local) => local,
                        None => private::allocate(device, reservation.local_bytes)?,
                    }
                } else {
                    private::allocate(device, reservation.local_bytes)?
                };
                let stream = Stream::with_least_priority(device)?;
                // SAFETY: the allocation belongs to this buffer alone and no kernel addresses it yet.
                unsafe { memset_d8(local.address(), 0, reservation.local_bytes, &stream)? };
                Point::record_blocking(&stream)?.wait()?;
                locals.push(Some(local));
            }
            Ok(())
        })();

        if let Err(error) = build_locals {
            if let Some(orig_bytes) = orig_local_bytes {
                // Reassemble the popped spare cleanly before returning the error.
                let restored_locals = if reuse_locals {
                    let mut slots = spare_locals.unwrap_or_default();
                    for (rank, local) in locals.into_iter().enumerate() {
                        if let Some(alloc) = local
                            && let Some(slot) = slots.get_mut(rank)
                        {
                            *slot = Some(alloc);
                        }
                    }
                    slots
                } else {
                    spare_locals.unwrap_or_default()
                };
                lock(&self.buffers).spares.push(Spare {
                    region,
                    locals: restored_locals,
                    local_bytes: orig_bytes,
                });
            }
            return Err(error);
        }

        Ok((region, locals))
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

                // Serialize cold creations via `create_lock` while keeping `team.buffers` free
                // during driver VMM creation and fills so concurrent `reserved()` lookups never
                // stall.
                let _creating = lock(&team.create_lock);
                if let Some(made) = lock(&team.buffers).find(name, &reservation) {
                    return Ok(self.window(made));
                }

                // Flush deferred graph drops before retiring superseded buffers.
                reclaim::flush()?;
                let bytes = team.extent(reservation.bytes)?;
                let spare = {
                    let mut buffers = lock(&team.buffers);
                    if let Some(made) = buffers.find(name, &reservation) {
                        return Ok(self.window(made));
                    }
                    buffers.retire();
                    buffers
                        .spares
                        .iter()
                        .position(|spare| spare.region.bytes == bytes)
                        .map(|at| buffers.spares.swap_remove(at))
                };

                let (region, locals) = team.build_unlocked(reservation, bytes, spare)?;

                let mut buffers = lock(&team.buffers);
                buffers.clock += 1;
                let clock = buffers.clock;
                let mut made = Made {
                    reservation,
                    region,
                    locals,
                    marks: team.devices.iter().map(|_| Weak::new()).collect(),
                    made: clock,
                    used: clock,
                };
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
            // destruction asks the heap's lender first (`Communicator::try_destroy`), which every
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
/// without one. Waits are bounded by [`DEFAULT_RENDEZVOUS_TIMEOUT`] so a hung or crashed peer
/// never wedges the process.
pub(super) fn rendezvous(
    device: DeviceId,
    size: i32,
    rank: i32,
    id: &UniqueId,
) -> Option<SymmetricHeap> {
    static LOCAL_RENDEZVOUS: LazyLock<LocalRendezvous<[u8; 128], DeviceId, Team>> =
        LazyLock::new(LocalRendezvous::new);

    let size = usize::try_from(size).ok()?;
    let rank = usize::try_from(rank).ok()?;
    if size < 2 || rank >= size {
        return None;
    }

    LOCAL_RENDEZVOUS.consensus(
        id.0,
        size,
        rank,
        device,
        DEFAULT_RENDEZVOUS_TIMEOUT,
        |devs| Team::try_new(&devs),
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

/// Fills `bytes` at `addr` on `device` with `fill` and waits for completion via a blocking event.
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
    Point::record_blocking(&stream)?.wait().map(|_| ())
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
    fn chunk_byte_runs_partitions_large_buffers_on_granule_boundaries() {
        let g = 2 << 20;
        assert!(chunk_byte_runs(0x1000_0000, 0, g, MULTICAST_CHUNK_BYTES).is_empty());
        assert_eq!(
            chunk_byte_runs(0x1000_0000, 3 * g, g, MULTICAST_CHUNK_BYTES),
            vec![(0x1000_0000, 3 * g)]
        );
        // 40 MiB split into 32 MiB + 8 MiB.
        assert_eq!(
            chunk_byte_runs(0x2000_0000, 20 * g, g, MULTICAST_CHUNK_BYTES),
            vec![
                (0x2000_0000, 16 * g),
                (0x2000_0000 + (16 * g) as u64, 4 * g)
            ]
        );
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

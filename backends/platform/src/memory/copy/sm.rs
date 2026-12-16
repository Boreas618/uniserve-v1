//! Stream-ordered batched intra-GPU SM copy kernel and reusable staging copier.
//!
//! Intra-GPU `cuMemcpyBatchAsync_v2` can incur per-entry driver serialization overhead and contend
//! with concurrent compute and NVLink P2P traffic. A single stream-ordered batched SM copy kernel
//! (`batched_sm_copy`) moves multi-block intra-GPU batches at device HBM bandwidth with zero
//! per-block driver serialization, zero P2P copy-engine interference, and full static CUDA graph
//! compatibility.
//!
//! Cross-GPU NVLink P2P copies remain on hardware copy engines (`CopyBatch` /
//! `cuMemcpyBatchAsync_v2`).
//!
//! Both Layer 3 `Publisher` (copying committed KV blocks and recurrent checkpoints into
//! `ImmutableArena` via its private write alias) and Wave 2 weight/KV planners share this single
//! implementation. Programmatic Dependent Launch (`pdl`) is unconditionally disabled on every
//! launch so a write through a dual-mapped `rw` alias can never overlap a subsequent kernel read
//! through its `ro` alias on the same stream.

use crate::Background;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use super::pitched::Pitched;
use super::{require_batch_stream, require_same_length, trace_copy_entry};
use crate::memory::lease::{Access, CopyDst, Event, Lease, Memory, Pending, Recording};
use crate::{
    CudaEvent, Device, DeviceId, Error, Function, LaunchConfig, Library, PinnedBuffer, Result,
    Stream,
};

/// Embedded PTX implementing `batched_sm_copy`.
const BATCHED_SM_COPY_PTX: &[u8] = include_bytes!("batched_sm_copy.ptx");

/// Entry name inside [`BATCHED_SM_COPY_PTX`] for contiguous 1D copies.
const KERNEL_NAME: &str = "batched_sm_copy";

/// Entry name inside [`BATCHED_SM_COPY_PTX`] for 2D/3D pitched copies.
const PITCHED_KERNEL_NAME: &str = "batched_sm_copy_pitched";

/// Operation name reported when rejecting invalid streams.
const SM_COPY_CALL: &str = "batched_sm_copy";

/// Operation name reported when rejecting invalid pitched streams.
const SM_PITCHED_COPY_CALL: &str = "batched_sm_copy_pitched";

/// Threads per thread block for [`KERNEL_NAME`].
const THREADS_PER_BLOCK: u32 = 256;

/// Derives the maximum byte span per emitted [`SmCopyDesc`] slice for a batch of `total_bytes`
/// targeting `target_ctas` hardware-resident thread blocks: spreads total bytes evenly across
/// `target_ctas` in whole [`BYTES_PER_CTA_PASS`] vectorized passes so large transfers never starve
/// when tiny metadata entries share the same batch.
const fn slice_bytes_for_batch(total_bytes: u64, target_ctas: u32) -> u64 {
    let ctas = if target_ctas == 0 {
        1
    } else {
        target_ctas as u64
    };
    let share = total_bytes.div_ceil(ctas);
    let aligned = share.next_multiple_of(BYTES_PER_CTA_PASS);
    if aligned < BYTES_PER_CTA_PASS {
        BYTES_PER_CTA_PASS
    } else {
        aligned
    }
}

/// Derives the device-mapped descriptor staging ring size from the device's hardware-resident CTA
/// count (`target_ctas`) and OS page granularity, sizing for 4 concurrent full-wave launches of
/// either 1D ([`SmCopyDesc`]) or 2D/3D pitched ([`SmPitchedCopyDesc`]) descriptors.
fn default_ring_bytes(target_ctas: u32) -> usize {
    let wave = (target_ctas.max(1) as usize)
        .saturating_mul(std::mem::size_of::<SmPitchedCopyDesc>())
        .saturating_mul(4);
    let page = crate::host::page_size();
    wave.max(page).next_multiple_of(page)
}

/// One device-to-device byte-range copy descriptor consumed by `batched_sm_copy`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmCopyDesc {
    /// Destination device address.
    pub dst: u64,
    /// Source device address.
    pub src: u64,
    /// Byte length to copy.
    pub bytes: u64,
}

const _: () = {
    assert!(std::mem::size_of::<SmCopyDesc>() == 24);
    assert!(std::mem::align_of::<SmCopyDesc>() == 8);
};

/// One device-to-device 2D/3D pitched copy descriptor consumed by `batched_sm_copy_pitched`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SmPitchedCopyDesc {
    /// Destination device address.
    pub(crate) dst: u64,
    /// Source device address.
    pub(crate) src: u64,
    /// Bytes copied per row.
    pub(crate) width: u64,
    /// Rows per layer.
    pub(crate) height: u64,
    /// Number of layers.
    pub(crate) depth: u64,
    /// Byte stride between adjacent source rows (equals `width` when `height == 1`).
    pub(crate) src_pitch: u64,
    /// Byte stride between adjacent destination rows (equals `width` when `height == 1`).
    pub(crate) dst_pitch: u64,
    /// Byte stride between adjacent source layers (`0` when `depth == 1`).
    pub(crate) src_layer_stride: u64,
    /// Byte stride between adjacent destination layers (`0` when `depth == 1`).
    pub(crate) dst_layer_stride: u64,
}

const _: () = {
    assert!(std::mem::size_of::<SmPitchedCopyDesc>() == 72);
    assert!(std::mem::align_of::<SmPitchedCopyDesc>() == 8);
};

impl SmPitchedCopyDesc {
    /// Encodes one validated device-to-device [`Pitched`] copy using the exact row/layer stride
    /// conventions of [`PitchedBatch`](super::PitchedBatch).
    pub(crate) fn from_pitched<A: Access>(copy: &Pitched<A>) -> Result<Self> {
        copy.validate()?;
        if !copy.between_devices() {
            return Err(Error::invalid(
                "batched pitched SM copies operate only between device memory leases",
            ));
        }
        let src_pitch = if copy.height > 1 {
            copy.source_pitch as u64
        } else {
            copy.width as u64
        };
        let dst_pitch = if copy.height > 1 {
            copy.destination_pitch as u64
        } else {
            copy.width as u64
        };
        let src_layer_stride = if copy.depth > 1 {
            (copy.source_layer as u64)
                .checked_mul(src_pitch)
                .ok_or_else(|| Error::invalid("pitched SM copy source layer stride overflows"))?
        } else {
            0
        };
        let dst_layer_stride = if copy.depth > 1 {
            (copy.destination_layer as u64)
                .checked_mul(dst_pitch)
                .ok_or_else(|| {
                    Error::invalid("pitched SM copy destination layer stride overflows")
                })?
        } else {
            0
        };
        Ok(Self {
            dst: copy.dst_address(),
            src: copy.src_address(),
            width: copy.width as u64,
            height: copy.height as u64,
            depth: copy.depth as u64,
            src_pitch,
            dst_pitch,
            src_layer_stride,
            dst_layer_stride,
        })
    }
}

/// A batch of non-overlapping intra-GPU device-to-device copies submitted in one stream-ordered
/// `batched_sm_copy` kernel launch.
///
/// Entries within one batch execute concurrently across thread blocks and are unordered with
/// respect to each other: destinations must be pairwise disjoint and must not overlap any source
/// read by another entry in the same batch.
#[derive(Clone, Debug, Default)]
pub struct SmCopyBatch {
    entries: Vec<(CopyDst, Lease)>,
    total_bytes: u64,
}

impl SmCopyBatch {
    /// Creates an empty batch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty batch with pre-allocated capacity for `capacity` copy descriptors.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            total_bytes: 0,
        }
    }

    /// Adds a device-to-device copy from `from` into `to` (whether kernel-facing [`Lease`] or
    /// base-private [`Lease<crate::ReadWrite>`]). Zero-byte copies are ignored.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when the leases differ in length or either end is not device
    /// memory (copies touching host memory use [`super::CopyBatch`]).
    pub fn push<A: Access>(&mut self, to: Lease<A>, from: Lease) -> Result<()> {
        require_same_length(to.bytes(), from.bytes())?;
        if to.raw_memory() != Memory::Device || from.memory() != Memory::Device {
            return Err(Error::invalid(
                "batched SM copies operate only between device memory leases",
            ));
        }
        let bytes = to.bytes();
        if bytes == 0 {
            return Ok(());
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push((to.into_copy_dst(), from));
        Ok(())
    }

    /// Number of non-empty copies in the batch.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the batch holds no copies.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total bytes copied across all entries in the batch.
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Removes all entries while preserving allocated capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    /// Encodes every entry as an [`SmCopyDesc`] in insertion order.
    pub fn descriptors(&self) -> Vec<SmCopyDesc> {
        self.entries
            .iter()
            .map(|(to, from)| SmCopyDesc {
                dst: to.address(),
                src: from.address(),
                bytes: to.bytes(),
            })
            .collect()
    }
}

/// Bytes copied by one thread block in a single 16-byte vectorized pass (`256 * 16 = 4 KiB`).
/// Launching more than `ceil(max_slice_bytes / BYTES_PER_CTA_PASS)` blocks per descriptor leaves
/// the excess CTAs completely idle on the vectorized fast path.
const BYTES_PER_CTA_PASS: u64 = (THREADS_PER_BLOCK as u64) * 16;

/// Computes the launch configuration and `blocks_per_desc` for `count` descriptors targeting
/// `target_ctas` total thread blocks, with `pdl` unconditionally disabled.
#[cfg(test)]
pub(crate) fn sm_copy_launch_config(count: u32, target_ctas: u32) -> Result<(LaunchConfig, u32)> {
    sm_copy_launch_config_capped(count, target_ctas, None)
}

/// Computes the launch configuration for `count` descriptors whose largest slice is
/// `max_slice_bytes` bytes, capping `blocks_per_desc` so excess CTAs are never launched idle on
/// small slices (e.g. a single KV block or per-page metadata flags), with `pdl` unconditionally
/// disabled.
pub(crate) fn sm_copy_launch_config_capped(
    count: u32,
    target_ctas: u32,
    max_slice_bytes: Option<u64>,
) -> Result<(LaunchConfig, u32)> {
    if count == 0 {
        return Err(Error::invalid(
            "batched SM copy requires at least one entry",
        ));
    }
    let target = target_ctas.max(1);
    let mut blocks_per_desc = target.div_ceil(count).max(1);
    if let Some(max_bytes) = max_slice_bytes {
        let useful = u32::try_from(max_bytes.div_ceil(BYTES_PER_CTA_PASS))
            .unwrap_or(u32::MAX)
            .max(1);
        blocks_per_desc = blocks_per_desc.min(useful);
    }
    let grid_x = count
        .checked_mul(blocks_per_desc)
        .ok_or_else(|| Error::invalid("batched SM copy grid dimension overflows u32"))?;
    let config = LaunchConfig {
        grid: [grid_x, 1, 1],
        block: [THREADS_PER_BLOCK, 1, 1],
        shared_memory: 0,
        cluster: None,
        // Strictly prohibit cross-alias rw -> ro PDL overlap on the stream.
        pdl: false,
        cooperative: false,
    };
    Ok((config, blocks_per_desc))
}

/// Computes the hardware-resident target CTA count from queried SM count and occupancy.
const fn target_ctas_from_occupancy(multiprocessors: u32, blocks_per_sm: u32) -> u32 {
    let per_sm = if blocks_per_sm == 0 { 1 } else { blocks_per_sm };
    let sms = if multiprocessors == 0 {
        1
    } else {
        multiprocessors
    };
    sms.saturating_mul(per_sm)
}

/// Reusable per-device staging copier executing [`SmCopyBatch`]es on a caller-specified stream
/// without per-batch allocations.
///
/// Descriptors are written into a device-mapped page-locked host ring (`CU_MEMHOSTALLOC_DEVICEMAP`)
/// and read directly by `batched_sm_copy` with zero `cuMemcpyAsync` H2D copy-engine handoffs on
/// the compute stream. Each staged slice is reclaimed lazily once its `Event<Pending>` stream point has
/// passed, so back-to-back batches never overwrite descriptors still being read by earlier
/// launches.
pub struct SmCopier {
    device: DeviceId,
    kernel: Function,
    pitched_kernel: Function,
    target_ctas: u32,
    host_ring: Arc<PinnedBuffer>,
    head: usize,
    held: VecDeque<(usize, usize, Event<Pending>)>,
}

impl SmCopier {
    /// Creates a copier on `device` with a hardware-occupancy-derived device-mapped pinned host
    /// descriptor staging ring (zero GPU VRAM allocated for descriptors).
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot query device attributes, load [`BATCHED_SM_COPY_PTX`], or
    /// allocate the pinned host staging ring.
    pub fn new(background: &Background, device: DeviceId) -> Result<Self> {
        Self::create(background, device, None)
    }

    /// Creates a copier on `device` with an explicit `ring_bytes` descriptor staging ring.
    pub fn with_host_ring(
        background: &Background,
        device: DeviceId,
        ring_bytes: usize,
    ) -> Result<Self> {
        Self::create(background, device, Some(ring_bytes))
    }

    fn create(
        background: &Background,
        device: DeviceId,
        ring_bytes: Option<usize>,
    ) -> Result<Self> {
        let handle = Device::new(device)?;
        let library = Library::load(background, &handle, BATCHED_SM_COPY_PTX)?;
        let kernel = library.kernel(KERNEL_NAME)?;
        let pitched_kernel = library.kernel(PITCHED_KERNEL_NAME)?;
        let blocks_per_sm = kernel
            .max_active_blocks_per_multiprocessor(THREADS_PER_BLOCK, 0)
            .unwrap_or(1);
        let target_ctas = target_ctas_from_occupancy(device.multiprocessors()?, blocks_per_sm);
        let ring_bytes = ring_bytes.unwrap_or_else(|| default_ring_bytes(target_ctas));
        if ring_bytes < std::mem::size_of::<SmCopyDesc>() {
            return Err(Error::invalid(format!(
                "an SM copy staging ring needs at least {} bytes, got {ring_bytes}",
                std::mem::size_of::<SmCopyDesc>()
            )));
        }
        let host_ring = Arc::new(PinnedBuffer::read_only(background, device, ring_bytes)?);
        Ok(Self {
            device,
            kernel,
            pitched_kernel,
            target_ctas,
            host_ring,
            head: 0,
            held: VecDeque::new(),
        })
    }

    /// The device this copier belongs to.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Staging ring capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.host_ring.len()
    }

    /// Maximum descriptors staged per kernel launch.
    pub fn max_descriptors_per_launch(&self) -> usize {
        self.capacity() / std::mem::size_of::<SmCopyDesc>()
    }

    /// Polls completed descriptor ring regions and returns them without waiting on the device.
    ///
    /// # Errors
    ///
    /// Propagates any sticky CUDA error observed while polling a prior launch's `Event<Pending>` point.
    pub fn reclaim_completed(&mut self) -> Result<()> {
        while let Some((_, _, work)) = self.held.front_mut() {
            if !work.is_complete()? {
                break;
            }
            self.held.pop_front();
        }
        Ok(())
    }

    /// Reserves an 8-byte-aligned slice of `bytes` in the mirrored staging rings, draining the
    /// oldest in-flight descriptor slice if necessary.
    fn reserve_ring(&mut self, bytes: usize) -> Result<usize> {
        loop {
            self.reclaim_completed()?;
            let aligned = self
                .head
                .next_multiple_of(std::mem::align_of::<SmCopyDesc>());
            let start = if aligned + bytes <= self.capacity() {
                aligned
            } else {
                0
            };
            let end = start + bytes;
            if end <= self.capacity()
                && self
                    .held
                    .iter()
                    .all(|&(leased, until, _)| until <= start || leased >= end)
            {
                self.head = end;
                return Ok(start);
            }
            match self.held.pop_front() {
                Some((_, _, work)) => {
                    work.wait()?;
                }
                None => {
                    return Err(Error::invalid(format!(
                        "an SM copy descriptor slice of {bytes} bytes exceeds staging ring \
                         capacity {}",
                        self.capacity()
                    )));
                }
            }
        }
    }

    /// Submits every copy in `batch` on `stream` in stream order, returning `Event<Recording>` holding
    /// every operand's [`Lease`] until the device passes the launch(es).
    ///
    /// If `ready` is provided, `stream` waits on `ready` (`E_ready`) before executing the copy.
    /// If `published` is provided, `published` (`E_published`) is recorded on `stream` after the
    /// final copy launch completes.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `stream` belongs to another device or is the legacy NULL
    /// stream, [`Error::Capturing`] on a capturing stream, or any driver error.
    pub fn submit_ordered(
        &mut self,
        batch: &SmCopyBatch,
        stream: &Stream,
        ready: Option<&CudaEvent>,
        published: Option<&CudaEvent>,
    ) -> Result<Event<Recording>> {
        self.submit_ordered_impl(batch, stream, ready, published, true)
    }

    /// Like [`Self::submit`], for page-tracked KV transfers whose source contents and cross-stream
    /// ordering are already recorded in `Range::Page` space.
    pub fn submit_paged(
        &mut self,
        batch: &SmCopyBatch,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        self.submit_ordered_impl(batch, stream, None, None, false)
    }

    fn submit_ordered_impl(
        &mut self,
        batch: &SmCopyBatch,
        stream: &Stream,
        ready: Option<&CudaEvent>,
        published: Option<&CudaEvent>,
        trace_source: bool,
    ) -> Result<Event<Recording>> {
        if stream.device() != self.device {
            return Err(Error::invalid(format!(
                "SM copier belongs to {} but stream belongs to {}",
                self.device,
                stream.device()
            )));
        }
        let mut issued = Event::recording(stream);
        if batch.is_empty() {
            if let Some(ready) = ready {
                stream.wait_event(ready)?;
            }
            if let Some(published) = published {
                published.record(stream)?;
            }
            return Ok(issued);
        }
        require_batch_stream(stream, SM_COPY_CALL)?;
        if let Some(ready) = ready {
            stream.wait_event(ready)?;
        }

        let max_descs = self.max_descriptors_per_launch().max(1);
        let slice_bytes = slice_bytes_for_batch(batch.total_bytes(), self.target_ctas);
        let mut total_descs = 0usize;
        for (to, from) in &batch.entries {
            trace_copy_entry(
                stream.raw(),
                to.address(),
                to.trace_id(),
                from,
                true,
                trace_source,
            )?;
            issued.hold_erased(to.clone().into_held());
            issued.hold(from.clone());
            total_descs = total_descs.saturating_add(
                usize::try_from(to.bytes().div_ceil(slice_bytes)).unwrap_or(usize::MAX),
            );
        }

        let mut remaining_descs = total_descs;
        let mut entry_idx = 0usize;
        let mut entry_off = 0u64;
        while remaining_descs > 0 {
            let chunk_len = remaining_descs.min(max_descs);
            let desc_bytes = chunk_len * std::mem::size_of::<SmCopyDesc>();
            let start = self.reserve_ring(desc_bytes)?;
            let host_lease = self.host_ring.lease();

            let mut max_span = 0u64;
            if !start.is_multiple_of(std::mem::align_of::<SmCopyDesc>())
                || start
                    .checked_add(desc_bytes)
                    .is_none_or(|end| end > self.host_ring.len())
            {
                return Err(Error::invalid(
                    "SM copy descriptor ring slice violates alignment or buffer bounds",
                ));
            }
            // Write sliced descriptors directly into the aligned device-mapped pinned host ring
            // (0 per-step heap allocations and 0 copy-engine H2D handoffs on `stream`).
            // SAFETY: alignment and `[start, start + desc_bytes) <= self.host_ring.len()` were
            // verified directly above, and `reserve_ring` guarantees the slice is unleased.
            unsafe {
                let dst = self.host_ring.as_ptr().add(start).cast::<SmCopyDesc>();
                let mut written = 0usize;
                while written < chunk_len {
                    let (to, from) = &batch.entries[entry_idx];
                    let total = to.bytes();
                    let span = (total - entry_off).min(slice_bytes);
                    max_span = max_span.max(span);
                    dst.add(written).write(SmCopyDesc {
                        dst: to.address() + entry_off,
                        src: from.address() + entry_off,
                        bytes: span,
                    });
                    written += 1;
                    entry_off += span;
                    if entry_off >= total {
                        entry_idx += 1;
                        entry_off = 0;
                    }
                }
            }
            fence(Ordering::Release);

            let mut staging_issued = Event::recording(stream);
            staging_issued.hold(host_lease.slice(start as u64, desc_bytes as u64)?);

            let count = u32::try_from(chunk_len)
                .map_err(|_| Error::invalid("SM copy descriptor count exceeds u32"))?;
            let (config, mut blocks_per_desc) =
                sm_copy_launch_config_capped(count, self.target_ctas, Some(max_span))?;
            let mut descs_ptr = self.host_ring.device_address() + start as u64;
            let mut n = count;
            let mut params: [*mut c_void; 3] = [
                std::ptr::from_mut(&mut descs_ptr).cast(),
                std::ptr::from_mut(&mut n).cast(),
                std::ptr::from_mut(&mut blocks_per_desc).cast(),
            ];
            // SAFETY: `params` matches `batched_sm_copy(u64 descs, u32 count, u32 blocks_per_desc)`,
            // `descs_ptr` points to `count` valid `SmCopyDesc` entries in device-mapped pinned
            // host memory (`CU_MEMHOSTALLOC_DEVICEMAP`, held by `staging_issued`), and every
            // operand lease is held in `issued`. `config.pdl` is false so no cross-alias rw -> ro
            // PDL overlap can occur.
            unsafe { self.kernel.launch_ex(stream, &config, &mut params) }?;

            match staging_issued.record() {
                Ok(staging_done) => {
                    self.held
                        .push_back((start, start + desc_bytes, staging_done));
                }
                Err(error) => {
                    // The kernel launch already succeeded and may still be reading `[start,
                    // start + desc_bytes)` from `host_ring`. Synchronize `stream` before
                    // returning so later ring writes cannot overwrite live descriptors.
                    let _ = stream.synchronize();
                    return Err(error);
                }
            }
            remaining_descs -= chunk_len;
        }

        if let Some(published) = published {
            published.record(stream)?;
        }
        Ok(issued)
    }

    /// Convenience wrapper over [`Self::submit_ordered`] with no explicit cross-stream events.
    pub fn submit(&mut self, batch: &SmCopyBatch, stream: &Stream) -> Result<Event<Recording>> {
        self.submit_ordered(batch, stream, None, None)
    }

    /// Submits a batch of non-overlapping 2D/3D pitched device-to-device copies (intra-GPU or
    /// peer-accessible NVLink P2P) on `stream` via `batched_sm_copy_pitched`, avoiding per-entry
    /// CUDA driver expansion overhead of `cuMemcpy3DBatchAsync_v2` on large resharding bursts.
    pub fn submit_pitched<A: Access>(
        &mut self,
        copies: &[Pitched<A>],
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        self.submit_pitched_impl(copies, stream, true)
    }

    /// Like [`Self::submit_pitched`], for page-tracked KV/state transfers whose source ranges
    /// were written in `Range::Page` space rather than `Range::Address` space: keeps every source
    /// and destination [`Lease`] held until completion and traces every destination write in
    /// `Range::Address` space, while omitting redundant `Range::Address` source-read checks.
    pub fn submit_pitched_paged<A: Access>(
        &mut self,
        copies: &[Pitched<A>],
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        self.submit_pitched_impl(copies, stream, false)
    }

    fn submit_pitched_impl<A: Access>(
        &mut self,
        copies: &[Pitched<A>],
        stream: &Stream,
        trace_source: bool,
    ) -> Result<Event<Recording>> {
        if stream.device() != self.device {
            return Err(Error::invalid(format!(
                "SM copier belongs to {} but stream belongs to {}",
                self.device,
                stream.device()
            )));
        }
        let mut issued = Event::recording(stream);
        if copies.is_empty() {
            return Ok(issued);
        }
        require_batch_stream(stream, SM_PITCHED_COPY_CALL)?;

        let mut descs = Vec::with_capacity(copies.len());
        for copy in copies {
            let desc = SmPitchedCopyDesc::from_pitched(copy)?;
            if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
                continue;
            }
            trace_copy_entry(
                stream.raw(),
                copy.destination.raw_address(),
                copy.destination.trace_id(),
                &copy.source,
                false,
                trace_source,
            )?;
            issued.hold(copy.destination.clone());
            issued.hold(copy.source.clone());
            descs.push(desc);
        }
        if descs.is_empty() {
            return Ok(issued);
        }

        let max_descs = self.capacity() / std::mem::size_of::<SmPitchedCopyDesc>();
        if max_descs == 0 {
            return Err(Error::invalid(format!(
                "SM copy staging ring ({} bytes) is smaller than one pitched descriptor ({} bytes)",
                self.capacity(),
                std::mem::size_of::<SmPitchedCopyDesc>()
            )));
        }

        for chunk in descs.chunks(max_descs) {
            let desc_bytes = std::mem::size_of_val(chunk);
            let start = self.reserve_ring(desc_bytes)?;
            let host_lease = self.host_ring.lease();

            if !start.is_multiple_of(std::mem::align_of::<SmPitchedCopyDesc>())
                || start
                    .checked_add(desc_bytes)
                    .is_none_or(|end| end > self.host_ring.len())
            {
                return Err(Error::invalid(
                    "SM pitched copy descriptor ring slice violates alignment or buffer bounds",
                ));
            }
            let max_span = chunk
                .iter()
                .map(|d| d.width.saturating_mul(d.height).saturating_mul(d.depth))
                .max()
                .unwrap_or(0);

            // SAFETY: alignment and `[start, start + desc_bytes) <= self.host_ring.len()` were
            // verified directly above, and `reserve_ring` guarantees the slice is unleased.
            unsafe {
                let dst = self
                    .host_ring
                    .as_ptr()
                    .add(start)
                    .cast::<SmPitchedCopyDesc>();
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst, chunk.len());
            }
            fence(Ordering::Release);

            let mut staging_issued = Event::recording(stream);
            staging_issued.hold(host_lease.slice(start as u64, desc_bytes as u64)?);

            let count = u32::try_from(chunk.len())
                .map_err(|_| Error::invalid("SM pitched copy descriptor count exceeds u32"))?;
            let (config, mut blocks_per_desc) =
                sm_copy_launch_config_capped(count, self.target_ctas, Some(max_span))?;
            let mut descs_ptr = self.host_ring.device_address() + start as u64;
            let mut n = count;
            let mut params: [*mut c_void; 3] = [
                std::ptr::from_mut(&mut descs_ptr).cast(),
                std::ptr::from_mut(&mut n).cast(),
                std::ptr::from_mut(&mut blocks_per_desc).cast(),
            ];
            // SAFETY: `params` matches `batched_sm_copy_pitched(u64 descs, u32 count, u32 blocks_per_desc)`,
            // `descs_ptr` points to `count` valid `SmPitchedCopyDesc` entries in device-mapped
            // pinned host memory (`CU_MEMHOSTALLOC_DEVICEMAP`, held by `staging_issued`), and
            // every operand lease is held in `issued`. `config.pdl` is false so no cross-alias
            // rw -> ro PDL overlap can occur.
            unsafe { self.pitched_kernel.launch_ex(stream, &config, &mut params) }?;

            match staging_issued.record() {
                Ok(staging_done) => {
                    self.held
                        .push_back((start, start + desc_bytes, staging_done));
                }
                Err(error) => {
                    let _ = stream.synchronize();
                    return Err(error);
                }
            }
        }
        Ok(issued)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{DevicePtr, DeviceRange};

    fn fake_lease(address: u64, bytes: usize, memory: Memory) -> Lease {
        let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
        // SAFETY: synthetic address; tests only inspect batch bookkeeping and validation.
        unsafe {
            match memory {
                Memory::Device => Lease::new(Arc::new(()), range),
                Memory::PageLocked => Lease::page_locked(Arc::new(()), range),
            }
        }
    }

    #[test]
    fn batched_sm_copy_ptx_declares_expected_entry() {
        let ptx = std::str::from_utf8(BATCHED_SM_COPY_PTX).expect("embedded PTX is UTF-8");
        assert!(ptx.contains(".visible .entry batched_sm_copy("));
        assert!(ptx.contains(".visible .entry batched_sm_copy_pitched("));
        assert!(ptx.contains("ld.global.cs.v4.u32"));
        assert!(ptx.contains("st.global.cs.v4.u32"));
    }

    #[test]
    fn sm_pitched_copy_desc_encodes_row_and_layer_strides_and_rejects_host() {
        let pitched_2d = Pitched {
            destination: fake_lease(0x1000_0000, 4 * 512, Memory::Device),
            destination_pitch: 512,
            destination_layer: 0,
            source: fake_lease(0x2000_0000, 4 * 1024, Memory::Device),
            source_pitch: 1024,
            source_layer: 0,
            width: 256,
            height: 4,
            depth: 1,
        };
        let desc = SmPitchedCopyDesc::from_pitched(&pitched_2d).expect("2d pitched desc");
        assert_eq!(desc.dst, 0x1000_0000);
        assert_eq!(desc.src, 0x2000_0000);
        assert_eq!(desc.width, 256);
        assert_eq!(desc.height, 4);
        assert_eq!(desc.depth, 1);
        assert_eq!(desc.src_pitch, 1024);
        assert_eq!(desc.dst_pitch, 512);
        assert_eq!(desc.src_layer_stride, 0);
        assert_eq!(desc.dst_layer_stride, 0);

        let pitched_3d = Pitched {
            destination: fake_lease(0x3000_0000, 3 * 5 * 512, Memory::Device),
            destination_pitch: 512,
            destination_layer: 5,
            source: fake_lease(0x4000_0000, 3 * 6 * 1024, Memory::Device),
            source_pitch: 1024,
            source_layer: 6,
            width: 128,
            height: 4,
            depth: 3,
        };
        let desc3 = SmPitchedCopyDesc::from_pitched(&pitched_3d).expect("3d pitched desc");
        assert_eq!(desc3.src_layer_stride, 6 * 1024);
        assert_eq!(desc3.dst_layer_stride, 5 * 512);

        let host_pitched = Pitched {
            destination: fake_lease(0x1000_0000, 256, Memory::PageLocked),
            destination_pitch: 256,
            destination_layer: 1,
            source: fake_lease(0x2000_0000, 256, Memory::Device),
            source_pitch: 256,
            source_layer: 1,
            width: 256,
            height: 1,
            depth: 1,
        };
        assert!(SmPitchedCopyDesc::from_pitched(&host_pitched).is_err());
    }

    #[test]
    fn sm_copy_batch_validates_device_ends_and_lengths() {
        let mut batch = SmCopyBatch::new();
        assert!(batch.is_empty());

        // Mismatched lengths are rejected.
        assert!(
            batch
                .push(
                    fake_lease(0x1000, 64, Memory::Device),
                    fake_lease(0x2000, 32, Memory::Device),
                )
                .is_err()
        );
        // Host/page-locked ends are rejected.
        assert!(
            batch
                .push(
                    fake_lease(0x1000, 64, Memory::Device),
                    fake_lease(0x2000, 64, Memory::PageLocked),
                )
                .is_err()
        );
        // Zero-byte device copies are ignored.
        batch
            .push(
                fake_lease(0x1000, 0, Memory::Device),
                fake_lease(0x2000, 0, Memory::Device),
            )
            .unwrap();
        assert!(batch.is_empty());

        batch
            .push(
                fake_lease(0x1000, 256, Memory::Device),
                fake_lease(0x2000, 256, Memory::Device),
            )
            .unwrap();
        batch
            .push(
                fake_lease(0x3000, 1024, Memory::Device),
                fake_lease(0x4000, 1024, Memory::Device),
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch.total_bytes(), 1280);
        assert_eq!(
            batch.descriptors(),
            vec![
                SmCopyDesc {
                    dst: 0x1000,
                    src: 0x2000,
                    bytes: 256,
                },
                SmCopyDesc {
                    dst: 0x3000,
                    src: 0x4000,
                    bytes: 1024,
                },
            ]
        );
    }

    #[test]
    fn sm_copy_launch_config_disables_pdl_and_saturates_grid() {
        let target = target_ctas_from_occupancy(128, 4);
        assert_eq!(target, 512);

        // Single copy saturates the hardware occupancy grid.
        let (cfg, bpd) = sm_copy_launch_config(1, target).unwrap();
        assert_eq!(bpd, 512);
        assert_eq!(cfg.grid, [512, 1, 1]);
        assert_eq!(cfg.block, [256, 1, 1]);
        assert!(
            !cfg.pdl,
            "PDL must never be enabled on cross-alias SM copies"
        );

        // 31-entry batch gets ceil(512 / 31) = 17 CTAs/desc -> 527 CTAs.
        let (cfg, bpd) = sm_copy_launch_config(31, target).unwrap();
        assert_eq!(bpd, 17);
        assert_eq!(cfg.grid, [527, 1, 1]);
        assert!(!cfg.pdl);

        // Large descriptor count >= target gets 1 CTA/desc.
        let (cfg, bpd) = sm_copy_launch_config(1000, target).unwrap();
        assert_eq!(bpd, 1);
        assert_eq!(cfg.grid, [1000, 1, 1]);
        assert!(!cfg.pdl);

        // Capped launch avoids launching idle CTAs for small slices (256 KiB -> at most 64 CTAs).
        let (cfg, bpd) = sm_copy_launch_config_capped(3, target, Some(256 << 10)).unwrap();
        assert_eq!(bpd, 64);
        assert_eq!(cfg.grid, [192, 1, 1]);
        assert!(!cfg.pdl);

        // Tiny metadata-only batch (10 B) launches 1 CTA/desc.
        let (cfg, bpd) = sm_copy_launch_config_capped(2, target, Some(10)).unwrap();
        assert_eq!(bpd, 1);
        assert_eq!(cfg.grid, [2, 1, 1]);
        assert!(!cfg.pdl);

        // Zero entries rejected.
        assert!(sm_copy_launch_config(0, target).is_err());
    }

    #[test]
    fn sm_copy_batch_push_read_write_and_device_ring_validation() {
        let mut batch = SmCopyBatch::new();
        let range = DeviceRange::new(DevicePtr::from_address(0x5000), 128);
        // SAFETY: synthetic device lease for unit validation only.
        let write_to = unsafe { Lease::<crate::ReadWrite>::new_read_write(Arc::new(()), range) };
        let read_from = fake_lease(0x6000, 128, Memory::Device);
        batch.push(write_to, read_from).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.total_bytes(), 128);
        assert_eq!(
            batch.descriptors(),
            vec![SmCopyDesc {
                dst: 0x5000,
                src: 0x6000,
                bytes: 128,
            }]
        );
    }
}

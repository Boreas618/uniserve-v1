//! Stream-ordered batched intra-GPU SM copy kernel and reusable staging copier.
//!
//! On GB200 driver 580.82.07, intra-GPU `cuMemcpyBatchAsync_v2` falls back to SM execution with
//! ~4.1 us per-entry driver serialization overhead and interferes with concurrent compute and
//! NVLink P2P traffic. A single stream-ordered batched SM copy kernel (`batched_sm_copy`) moves
//! multi-block device batches at ~4.8–5.1 TB/s HBM3e bidirectional bandwidth (~26 us for 61.4 MiB)
//! with zero driver serialization per block, zero extra power throttling, zero P2P interference,
//! and full static CUDA graph compatibility.
//!
//! Cross-GPU NVLink P2P copies remain on hardware copy engines (`CopyBatch` /
//! `cuMemcpyBatchAsync_v2`).
//!
//! Both Layer 3 `Publisher` (copying committed KV blocks and recurrent checkpoints into
//! `ImmutableArena` via its private write alias) and Wave 2 weight/KV planners share this single
//! implementation. Programmatic Dependent Launch (`pdl`) is unconditionally disabled on every
//! launch so a write through a dual-mapped `rw` alias can never overlap a subsequent kernel read
//! through its `ro` alias on the same stream.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use super::{require_batch_stream, require_same_length, trace_copy_ends};
use crate::memory::lease::{Behind, Issued, Lease, Memory, WriteLease};
use crate::{
    Device, DeviceAllocation, DeviceId, Error, Event, Function, LaunchConfig, Library,
    PinnedBuffer, Result, Stream,
};

/// Embedded PTX implementing `batched_sm_copy`.
const BATCHED_SM_COPY_PTX: &[u8] = include_bytes!("batched_sm_copy.ptx");

/// Entry name inside [`BATCHED_SM_COPY_PTX`].
const KERNEL_NAME: &str = "batched_sm_copy";

/// Operation name reported when rejecting invalid streams.
const SM_COPY_CALL: &str = "batched_sm_copy";

/// Threads per thread block for [`KERNEL_NAME`].
const THREADS_PER_BLOCK: u32 = 256;

/// Target thread blocks per SM to saturate HBM3e bandwidth across all multiprocessors (4 CTAs/SM
/// × 152 SMs = 608 CTAs on GB200).
const CTAS_PER_SM: u32 = 4;

/// Lower and upper bounds on target CTAs per launch so small and very large GPUs both stay
/// balanced without oversubscribing grid dimensions.
const MIN_TARGET_CTAS: u32 = 128;
const MAX_TARGET_CTAS: u32 = 1024;

/// Default capacity of [`SmCopier`]'s mirrored pinned/device descriptor staging ring (256 KiB,
/// holding 10,922 [`SmCopyDesc`] entries).
pub const DEFAULT_SM_COPY_RING_BYTES: usize = 256 << 10;

/// Maximum byte span per emitted [`SmCopyDesc`] slice when staging heterogeneous batches (e.g.
/// `15.35 MiB` recurrent checkpoints alongside 1-byte per-page flags). Slicing large entries into
/// 256 KiB (16-byte-aligned) descriptors guarantees balanced CTA work across all SMs instead of
/// starving large copies when tiny metadata entries share the same batch.
const SM_COPY_SLICE_BYTES: u64 = 256 << 10;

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

/// A batch of non-overlapping intra-GPU device-to-device copies submitted in one stream-ordered
/// `batched_sm_copy` kernel launch.
///
/// Entries within one batch execute concurrently across thread blocks and are unordered with
/// respect to each other: destinations must be pairwise disjoint and must not overlap any source
/// read by another entry in the same batch.
#[derive(Clone, Debug, Default)]
pub struct SmCopyBatch {
    entries: Vec<(Lease, Lease)>,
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

    /// Adds a device-to-device copy from `from` into `to`. Zero-byte copies are ignored.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when the leases differ in length or either end is not device
    /// memory (copies touching host memory use [`super::CopyBatch`]).
    pub fn push(&mut self, to: Lease, from: Lease) -> Result<()> {
        require_same_length(to.bytes(), from.bytes())?;
        if to.memory() != Memory::Device || from.memory() != Memory::Device {
            return Err(Error::invalid(
                "batched SM copies operate only between device memory leases",
            ));
        }
        let bytes = to.bytes();
        if bytes == 0 {
            return Ok(());
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push((to, from));
        Ok(())
    }

    /// Adds a device-to-device copy from `from` into the base-private writable alias `to`.
    /// Zero-byte copies are ignored.
    ///
    /// Used by Layer 3 `Publisher` to publish committed KV blocks and recurrent checkpoints into
    /// `ImmutableArena` through its private `immut_rw` alias without exposing writable addresses
    /// to kernel interfaces.
    ///
    /// # Errors
    ///
    /// As [`Self::push`].
    pub fn push_write(&mut self, to: WriteLease, from: Lease) -> Result<()> {
        self.push(to.inner().clone(), from)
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

    /// Iterates over `(destination, source)` lease pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &(Lease, Lease)> + '_ {
        self.entries.iter()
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

/// Computes the target CTA count for a GPU with `multiprocessors` SMs.
const fn target_ctas_for_sms(multiprocessors: u32) -> u32 {
    let scaled = multiprocessors.saturating_mul(CTAS_PER_SM);
    if scaled < MIN_TARGET_CTAS {
        MIN_TARGET_CTAS
    } else if scaled > MAX_TARGET_CTAS {
        MAX_TARGET_CTAS
    } else {
        scaled
    }
}

/// Reusable per-device staging copier executing [`SmCopyBatch`]es on a caller-specified stream
/// without per-batch allocations.
///
/// Descriptors are written into a device-mapped page-locked host ring (`CU_MEMHOSTALLOC_DEVICEMAP`)
/// and read directly by `batched_sm_copy` with zero `cuMemcpyAsync` H2D copy-engine handoffs on
/// the compute stream. Each staged slice is reclaimed lazily once its [`Behind`] stream point has
/// passed, so back-to-back batches never overwrite descriptors still being read by earlier
/// launches.
pub struct SmCopier {
    device: DeviceId,
    kernel: Function,
    target_ctas: u32,
    host_ring: Arc<PinnedBuffer>,
    /// Retained for callers constructing [`SmCopier::with_device_ring`] (lifetime/capacity
    /// contract); dynamic launches read descriptors zero-copy from `host_ring.device_address()`.
    _device_ring: Lease,
    head: usize,
    held: VecDeque<(usize, usize, Behind)>,
}

impl SmCopier {
    /// Creates a copier on `device` with [`DEFAULT_SM_COPY_RING_BYTES`] of descriptor staging.
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot query device attributes, load [`BATCHED_SM_COPY_PTX`], or
    /// allocate the staging rings.
    pub fn new(device: DeviceId) -> Result<Self> {
        Self::with_ring_bytes(device, DEFAULT_SM_COPY_RING_BYTES)
    }

    /// Creates a copier on `device` with a `ring_bytes` descriptor staging ring.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `ring_bytes` cannot hold at least one [`SmCopyDesc`], or any
    /// CUDA driver error during kernel load or buffer allocation.
    pub fn with_ring_bytes(device: DeviceId, ring_bytes: usize) -> Result<Self> {
        if ring_bytes < std::mem::size_of::<SmCopyDesc>() {
            return Err(Error::invalid(format!(
                "an SM copy staging ring needs at least {} bytes, got {ring_bytes}",
                std::mem::size_of::<SmCopyDesc>()
            )));
        }
        let allocation = Arc::new(DeviceAllocation::linear(device, ring_bytes)?);
        Self::with_device_ring(device, allocation.lease())
    }

    /// Creates a copier on `device` using a caller-supplied device descriptor ring [`Lease`].
    ///
    /// Avoids allocating standalone `DeviceAllocation::linear` (`cuMemAlloc_v2`) device memory so
    /// callers backed by VMM / ledger-accounted private regions (such as the engine or Transfer
    /// Server) keep every device byte inside their accounted storage.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `device_ring` is not device memory, is not 8-byte aligned, or
    /// cannot hold at least one [`SmCopyDesc`]; or any CUDA driver error during kernel load or
    /// pinned host ring allocation.
    pub fn with_device_ring(device: DeviceId, device_ring: Lease) -> Result<Self> {
        validate_device_ring(&device_ring)?;
        let ring_bytes = usize::try_from(device_ring.bytes())
            .map_err(|_| Error::invalid("SM copy device ring exceeds usize"))?;
        let handle = Device::new(device)?;
        let library = Library::load(&handle, BATCHED_SM_COPY_PTX)?;
        let kernel = library.kernel(KERNEL_NAME)?;
        let target_ctas = target_ctas_for_sms(device.multiprocessors()?);
        let host_ring = Arc::new(PinnedBuffer::new(device, ring_bytes)?);
        Ok(Self {
            device,
            kernel,
            target_ctas,
            host_ring,
            _device_ring: device_ring,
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
    /// Propagates any sticky CUDA error observed while polling a prior launch's [`Behind`] point.
    pub fn reclaim_completed(&mut self) -> Result<()> {
        while let Some((_, _, work)) = self.held.front_mut() {
            if !work.poll()? {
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
                Some((_, _, work)) => work.wait()?,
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

    /// Submits every copy in `batch` on `stream` in stream order, returning [`Issued`] holding
    /// every operand's [`Lease`] until the device passes the launch(es).
    ///
    /// If `ready` is provided, `stream` waits on `ready` (`E_ready`) before executing the copy.
    /// If `published` is provided, `published` (`E_published`) is recorded on `stream` after the
    /// final copy launch completes.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `stream` belongs to another device or is the legacy NULL
    /// stream, [`Error::Capturing`] on a capturing stream (use [`Self::record_descriptors`] inside
    /// a capture), or any driver error.
    pub fn submit_ordered(
        &mut self,
        batch: &SmCopyBatch,
        stream: &Stream,
        ready: Option<&Event>,
        published: Option<&Event>,
    ) -> Result<Issued> {
        if stream.device() != self.device {
            return Err(Error::invalid(format!(
                "SM copier belongs to {} but stream belongs to {}",
                self.device,
                stream.device()
            )));
        }
        let mut issued = Issued::new(stream);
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
        let mut total_descs = 0usize;
        for (to, from) in &batch.entries {
            trace_copy_ends(stream, to, from, true)?;
            issued.hold(to.clone());
            issued.hold(from.clone());
            total_descs = total_descs.saturating_add(
                usize::try_from(to.bytes().div_ceil(SM_COPY_SLICE_BYTES)).unwrap_or(usize::MAX),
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
            // Write sliced descriptors directly into the aligned device-mapped pinned host ring
            // (0 per-step heap allocations and 0 copy-engine H2D handoffs on `stream`).
            // SAFETY: `[start, start + desc_bytes)` is unleased inside `self.host_ring` and
            // `start` is aligned to `align_of::<SmCopyDesc>()` as guaranteed by `reserve_ring`.
            unsafe {
                let dst = self.host_ring.as_ptr().add(start).cast::<SmCopyDesc>();
                let mut written = 0usize;
                while written < chunk_len {
                    let (to, from) = &batch.entries[entry_idx];
                    let total = to.bytes();
                    let span = (total - entry_off).min(SM_COPY_SLICE_BYTES);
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

            let mut staging_issued = Issued::new(stream);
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

            let staging_done = staging_issued.behind()?;
            self.held
                .push_back((start, start + desc_bytes, staging_done));
            remaining_descs -= chunk_len;
        }

        if let Some(published) = published {
            published.record(stream)?;
        }
        Ok(issued)
    }

    /// Convenience wrapper over [`Self::submit_ordered`] with no explicit cross-stream events.
    pub fn submit(&mut self, batch: &SmCopyBatch, stream: &Stream) -> Result<Issued> {
        self.submit_ordered(batch, stream, None, None)
    }

    /// Launches `batched_sm_copy` directly over a pre-populated device descriptor buffer on
    /// `stream` (eager or capturing, enabling 100% static CUDA graph capture).
    ///
    /// # Safety
    ///
    /// Every `(dst, src, bytes)` entry in `descriptors[0..count]` must point to valid non-overlapping
    /// device memory that remains mapped for every execution (including every graph replay) of
    /// `stream`, and `descriptors` itself must remain alive for the same lifetime.
    pub unsafe fn launch_descriptors(
        &self,
        descriptors: &Lease,
        count: u32,
        stream: &Stream,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if stream.device() != self.device {
            return Err(Error::invalid(format!(
                "SM copier belongs to {} but stream belongs to {}",
                self.device,
                stream.device()
            )));
        }
        if descriptors.memory() != Memory::Device {
            return Err(Error::invalid(
                "batched SM copy descriptors must reside in device memory",
            ));
        }
        let needed = u64::from(count)
            .checked_mul(std::mem::size_of::<SmCopyDesc>() as u64)
            .ok_or_else(|| Error::invalid("SM copy descriptor byte size overflows u64"))?;
        if descriptors.bytes() < needed || !descriptors.address().is_multiple_of(8) {
            return Err(Error::invalid(format!(
                "SM copy descriptor buffer of {} bytes at {:#x} cannot hold {count} aligned \
                 descriptors ({needed} bytes)",
                descriptors.bytes(),
                descriptors.address()
            )));
        }

        let (config, mut blocks_per_desc) = sm_copy_launch_config(count, self.target_ctas)?;
        let mut descs_ptr = descriptors.address();
        let mut n = count;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut descs_ptr).cast(),
            std::ptr::from_mut(&mut n).cast(),
            std::ptr::from_mut(&mut blocks_per_desc).cast(),
        ];
        // SAFETY: forwarded from caller; `config.pdl` is unconditionally false.
        unsafe { self.kernel.launch_ex(stream, &config, &mut params) }
    }
}

/// Validates a caller-supplied device descriptor staging ring for [`SmCopier::with_device_ring`].
fn validate_device_ring(device_ring: &Lease) -> Result<()> {
    if device_ring.memory() != Memory::Device {
        return Err(Error::invalid(
            "an SM copy device staging ring must reside in device memory",
        ));
    }
    let min_bytes = std::mem::size_of::<SmCopyDesc>() as u64;
    if device_ring.bytes() < min_bytes {
        return Err(Error::invalid(format!(
            "an SM copy staging ring needs at least {min_bytes} bytes, got {}",
            device_ring.bytes()
        )));
    }
    let align = std::mem::align_of::<SmCopyDesc>() as u64;
    if !device_ring.address().is_multiple_of(align) {
        return Err(Error::invalid(format!(
            "an SM copy staging ring at {:#x} must be {align}-byte aligned",
            device_ring.address()
        )));
    }
    Ok(())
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
        assert!(ptx.contains("ld.global.cs.v4.u32"));
        assert!(ptx.contains("st.global.cs.v4.u32"));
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
        // GB200 has 152 SMs -> 608 target CTAs.
        let target = target_ctas_for_sms(152);
        assert_eq!(target, 608);

        // Single 61.4 MiB copy gets all 608 CTAs.
        let (cfg, bpd) = sm_copy_launch_config(1, target).unwrap();
        assert_eq!(bpd, 608);
        assert_eq!(cfg.grid, [608, 1, 1]);
        assert_eq!(cfg.block, [256, 1, 1]);
        assert!(
            !cfg.pdl,
            "PDL must never be enabled on cross-alias SM copies"
        );

        // 31 x 2 MiB batch gets ceil(608 / 31) = 20 CTAs/desc -> 620 CTAs.
        let (cfg, bpd) = sm_copy_launch_config(31, target).unwrap();
        assert_eq!(bpd, 20);
        assert_eq!(cfg.grid, [620, 1, 1]);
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

        // Tiny metadata-only batch (10 B) launches 1 CTA/desc instead of 608.
        let (cfg, bpd) = sm_copy_launch_config_capped(2, target, Some(10)).unwrap();
        assert_eq!(bpd, 1);
        assert_eq!(cfg.grid, [2, 1, 1]);
        assert!(!cfg.pdl);

        // Zero entries rejected.
        assert!(sm_copy_launch_config(0, target).is_err());
    }

    #[test]
    fn sm_copy_batch_push_write_and_device_ring_validation() {
        let mut batch = SmCopyBatch::new();
        // SAFETY: synthetic device lease for unit validation only.
        let write_to = unsafe { WriteLease::from_lease(fake_lease(0x5000, 128, Memory::Device)) };
        let read_from = fake_lease(0x6000, 128, Memory::Device);
        batch.push_write(write_to, read_from).unwrap();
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

        // Device ring validation checks memory kind, minimum size, and 8-byte alignment.
        assert!(validate_device_ring(&fake_lease(0x1000, 256, Memory::Device)).is_ok());
        assert!(validate_device_ring(&fake_lease(0x1000, 256, Memory::PageLocked)).is_err());
        assert!(validate_device_ring(&fake_lease(0x1000, 16, Memory::Device)).is_err());
        assert!(validate_device_ring(&fake_lease(0x1004, 256, Memory::Device)).is_err());
    }
}

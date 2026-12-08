//! Concrete CUDA implementation of [`DeviceRuntime`] (`CudaRuntime`).
//!
//! Holds the process's resident CUDA primary contexts, peer-to-peer access configuration,
//! physical VMM [`ManagedSlabPool`], and persistent low-priority / critical-priority copy streams
//! for intra-process weight derivation, precopy, and switchover.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::slab::{ManagedSlabPool, PhysicalSlab, SlabAllocator, SlabId, SlabPool};
use super::{
    CopyEngine, CopyOp, CopyPriority, CopyStats, CopyTicket, CopyWaiter, DeviceHealth, DeviceKind,
    DeviceRuntime, MAX_BACKGROUND_CHUNK_BYTES, MAX_BACKGROUND_CHUNK_OPS, RuntimeConfig,
    chunk_background_ops, coalesce_copy_ops,
};
use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceId, PhysicalAllocation, Point, PrimaryContext, Result, Stream, lock, reclaim};

/// `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` (`cuda.h`): hints that batched background copies
/// should route through asynchronous copy engines rather than competing with SMs running live
/// decode compute.
const CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: u32 = 1;

/// One CUDA VMM physical slab backed by a resident [`PhysicalAllocation`].
struct CudaPhysicalSlab {
    id: SlabId,
    allocation: Arc<PhysicalAllocation>,
}

impl PhysicalSlab for CudaPhysicalSlab {
    fn id(&self) -> SlabId {
        self.id
    }

    fn device(&self) -> DeviceId {
        self.allocation.device()
    }

    fn bytes(&self) -> usize {
        self.allocation.len()
    }

    fn physical_allocation(&self) -> Option<Arc<PhysicalAllocation>> {
        Some(Arc::clone(&self.allocation))
    }
}

/// CUDA VMM allocator invoked by [`ManagedSlabPool`] on cold start or pool expansion.
///
/// Uses [`PhysicalAllocation::create_private`] (`CU_MEM_HANDLE_TYPE_NONE`) so every resident slab
/// is accounted in [`crate::created_bytes`] with zero wasted POSIX/Fabric descriptor exports.
struct CudaSlabAllocator;

impl SlabAllocator for CudaSlabAllocator {
    fn allocate_slab(
        &self,
        id: SlabId,
        device: DeviceId,
        bytes: usize,
    ) -> Result<Arc<dyn PhysicalSlab>> {
        let allocation = PhysicalAllocation::create_private(device, bytes)?;
        Ok(Arc::new(CudaPhysicalSlab {
            id,
            allocation: Arc::new(allocation),
        }))
    }

    fn granularity(&self, device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(device)
    }

    fn total_memory(&self, device: DeviceId) -> Result<u64> {
        device.total_memory()
    }
}

/// Persistent per-device copy stream pair owned by [`CudaCopyEngine`].
struct DeviceCopyStreams {
    background: Stream,
    critical: Stream,
}

struct CudaMultiPointWaiter {
    points: Vec<Point>,
}

impl CopyWaiter for CudaMultiPointWaiter {
    fn wait(&mut self) -> Result<()> {
        for point in std::mem::take(&mut self.points) {
            point.wait()?;
        }
        Ok(())
    }

    fn is_complete(&mut self) -> Result<bool> {
        if self.points.is_empty() {
            return Ok(true);
        }
        let mut unpassed = Vec::new();
        for point in std::mem::take(&mut self.points) {
            match point.poll()? {
                Ok(_observed) => {}
                Err(pending) => unpassed.push(pending),
            }
        }
        let done = unpassed.is_empty();
        self.points = unpassed;
        Ok(done)
    }
}

/// Maximum entries passed to a single `cuMemcpyBatchAsync_v2` / `cuMemcpy3DBatchAsync_v2` call
/// inside [`CudaCopyEngine`].
const MAX_RAW_BATCH_OPS: usize = 256;

/// Builds a device-pointer operand for `cuMemcpy3DBatchAsync_v2` (depth = 1, 2D strided copy).
#[inline]
fn ptr_3d_operand(
    pointer: u64,
    row_bytes: usize,
    pitch: usize,
    rows: usize,
) -> sys::CUmemcpy3DOperand {
    sys::CUmemcpy3DOperand {
        type_: sys::CU_MEMCPY_OPERAND_TYPE_POINTER,
        op: sys::CUmemcpy3DOperand_st__bindgen_ty_1 {
            ptr: sys::CUmemcpy3DOperand_st__bindgen_ty_1__bindgen_ty_1 {
                ptr: pointer,
                rowLength: if rows > 1 { pitch } else { row_bytes },
                layerHeight: rows,
                locHint: sys::CUmemLocation::default(),
            },
        },
    }
}

/// RAII guard that synchronizes every CUDA stream that already received asynchronous DMA in the
/// current [`CudaCopyEngine::submit_ops`] call if a later device or chunk fails before a
/// [`CopyTicket`] can be returned. Prevents GPU use-after-free when the caller tears down source
/// or destination buffers on error.
struct DrainOnError {
    streams: Vec<Stream>,
    armed: bool,
}

impl DrainOnError {
    fn new() -> Self {
        Self {
            streams: Vec::new(),
            armed: true,
        }
    }

    fn track(&mut self, stream: &Stream) {
        let handle = stream.raw();
        if self.streams.iter().all(|s| s.raw() != handle) {
            self.streams.push(stream.clone());
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
        self.streams.clear();
    }
}

impl Drop for DrainOnError {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for stream in &self.streams {
            let _ = stream.synchronize();
        }
    }
}

/// Intra-process same-context CUDA copy engine reusing one least-priority background stream and
/// one normal-priority critical copy stream per device, supporting native 1D & 2D strided
/// same-device batched copies (`cuMemcpyBatchAsync_v2` / `cuMemcpy3DBatchAsync_v2`) and
/// cross-device P2P copies (`cuMemcpyPeerAsync` / `cuMemcpy3DPeerAsync`).
struct CudaCopyEngine {
    contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>,
    streams: Mutex<BTreeMap<DeviceId, DeviceCopyStreams>>,
    batches_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    strided_ops_submitted: AtomicU64,
    background_chunks: AtomicU64,
    bytes_submitted: AtomicU64,
}

impl CudaCopyEngine {
    fn new(contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>) -> Self {
        Self {
            contexts,
            streams: Mutex::new(BTreeMap::new()),
            batches_submitted: AtomicU64::new(0),
            ops_submitted: AtomicU64::new(0),
            strided_ops_submitted: AtomicU64::new(0),
            background_chunks: AtomicU64::new(0),
            bytes_submitted: AtomicU64::new(0),
        }
    }

    fn stream_for(&self, device: DeviceId, priority: CopyPriority) -> Result<Stream> {
        let mut streams = lock(&self.streams);
        if let Some(pair) = streams.get(&device) {
            return Ok(match priority {
                CopyPriority::Background => pair.background.clone(),
                CopyPriority::Critical => pair.critical.clone(),
            });
        }
        // Hold `self.streams` across first-time stream creation for `device` so concurrent callers
        // never create and discard duplicate CUDA streams, and ensure `device`'s context is
        // recorded in `self.contexts` so `CudaRuntime::health()` monitors it even when opened with
        // an initially empty device list.
        let _ctx = self.context_for(device)?;
        let background = Stream::with_least_priority(device)?;
        let critical = Stream::with_serving_priority(device)?;
        let pair = streams.entry(device).or_insert(DeviceCopyStreams {
            background,
            critical,
        });
        Ok(match priority {
            CopyPriority::Background => pair.background.clone(),
            CopyPriority::Critical => pair.critical.clone(),
        })
    }

    fn context_for(&self, device: DeviceId) -> Result<PrimaryContext> {
        let mut contexts = lock(&self.contexts);
        if let Some(ctx) = contexts.get(&device) {
            return Ok(ctx.clone());
        }
        let ctx = PrimaryContext::retain(device)?;
        contexts.insert(device, ctx.clone());
        Ok(ctx)
    }

    fn clear(&self) {
        lock(&self.streams).clear();
    }

    /// Submits one already-validated, coalesced chunk of [`CopyOp`]s fanned out by destination
    /// device stream and returns one blocking completion [`Point`] per touched destination stream.
    ///
    /// Every stream that receives asynchronous DMA is registered with `drain` before submission so
    /// any partial failure drains already-queued DMA after releasing any background driver gate.
    ///
    /// # Safety
    ///
    /// Same device-address lifetime and non-overlap requirements as [`CopyEngine::submit_ops`].
    unsafe fn submit_chunk(
        &self,
        ops: &[CopyOp],
        priority: CopyPriority,
        drain: &mut DrainOnError,
    ) -> Result<Vec<Point>> {
        let mut by_dst: BTreeMap<DeviceId, Vec<CopyOp>> = BTreeMap::new();
        for &op in ops {
            if op.total_bytes() == 0 {
                continue;
            }
            by_dst.entry(op.dst_device).or_default().push(op);
        }
        if by_dst.is_empty() {
            return Ok(Vec::new());
        }

        let drv = driver()?;
        let batch_flags = match priority {
            CopyPriority::Background => CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
            CopyPriority::Critical => 0,
        };
        let trace_issue = crate::trace::wants("issue");
        let mut points = Vec::with_capacity(by_dst.len());

        for (dst_device, device_ops) in by_dst {
            let stream = self.stream_for(dst_device, priority)?;
            let _scope = stream.enter()?;
            let dst_ctx = self.context_for(dst_device)?;

            if trace_issue {
                let mut issue_ops = Vec::with_capacity(device_ops.len() * 2);
                for op in &device_ops {
                    issue_ops.push(crate::trace::IssueOp {
                        range: crate::trace::Range::Address(op.src_ptr),
                        write: false,
                        fill: false,
                        moved: false,
                        lease: 0,
                    });
                    issue_ops.push(crate::trace::IssueOp {
                        range: crate::trace::Range::Address(op.dst_ptr),
                        write: true,
                        fill: true,
                        moved: false,
                        lease: 0,
                    });
                }
                crate::trace::try_issue_batch(stream.raw(), &issue_ops)?;
            }

            let mut same_linear: Vec<CopyOp> = Vec::new();
            let mut same_strided: Vec<CopyOp> = Vec::new();
            let mut peer_linear: Vec<CopyOp> = Vec::new();
            let mut peer_strided: Vec<CopyOp> = Vec::new();
            for op in device_ops {
                match (op.src_device == op.dst_device, op.is_linear()) {
                    (true, true) => same_linear.push(op),
                    (true, false) => same_strided.push(op),
                    (false, true) => peer_linear.push(op),
                    (false, false) => peer_strided.push(op),
                }
            }

            // Register `stream` before the first driver copy so any mid-batch or later-device
            // error synchronizes every already-enqueued asynchronous transfer.
            drain.track(&stream);

            // Same-device contiguous 1D copies: `cuMemcpyBatchAsync_v2` in bounded chunks.
            for chunk in same_linear.chunks(MAX_RAW_BATCH_OPS) {
                let mut dsts: Vec<u64> = chunk.iter().map(|op| op.dst_ptr).collect();
                let mut srcs: Vec<u64> = chunk.iter().map(|op| op.src_ptr).collect();
                let mut sizes: Vec<usize> = chunk.iter().map(CopyOp::total_bytes).collect();
                let mut attrs = sys::CUmemcpyAttributes {
                    srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                    flags: batch_flags,
                    ..Default::default()
                };
                let mut first = 0_usize;
                drv.check(
                    // SAFETY: caller guarantees every device range stays mapped and non-overlapping
                    // until the returned `CopyTicket` completes; `_scope` holds `dst_device`'s
                    // context.
                    unsafe {
                        drv.memcpy_batch_async(
                            dsts.as_mut_ptr(),
                            srcs.as_mut_ptr(),
                            sizes.as_mut_ptr(),
                            sizes.len(),
                            &mut attrs,
                            &mut first,
                            1,
                            stream.handle(),
                        )
                    },
                    "cuMemcpyBatchAsync_v2",
                )?;
            }

            // Same-device 2D strided copies: native `cuMemcpy3DBatchAsync_v2` (depth = 1).
            for chunk in same_strided.chunks(MAX_RAW_BATCH_OPS) {
                let mut batch_ops: Vec<sys::CUDA_MEMCPY3D_BATCH_OP> = chunk
                    .iter()
                    .map(|op| sys::CUDA_MEMCPY3D_BATCH_OP {
                        src: ptr_3d_operand(op.src_ptr, op.row_bytes, op.src_pitch, op.rows),
                        dst: ptr_3d_operand(op.dst_ptr, op.row_bytes, op.dst_pitch, op.rows),
                        extent: sys::CUextent3D {
                            width: op.row_bytes,
                            height: op.rows,
                            depth: 1,
                        },
                        srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                        flags: batch_flags,
                    })
                    .collect();
                drv.check(
                    // SAFETY: caller guarantees all strided rows stay mapped and disjoint until
                    // completion; `_scope` holds `dst_device`'s context.
                    unsafe {
                        drv.memcpy_3d_batch_async(
                            batch_ops.len(),
                            batch_ops.as_mut_ptr(),
                            0,
                            stream.handle(),
                        )
                    },
                    "cuMemcpy3DBatchAsync_v2",
                )?;
            }

            // Cross-device contiguous 1D copies: explicit context-aware `cuMemcpyPeerAsync`
            // (VMM mappings may restrict per-device access rights to their owning context).
            for op in peer_linear {
                let bytes = op.total_bytes();
                let src_ctx = self.context_for(op.src_device)?;
                drv.check(
                    // SAFETY: caller guarantees both peer ranges stay valid until `CopyTicket`
                    // completes; both contexts are retained for the call.
                    unsafe {
                        drv.memcpy_peer_async(
                            op.dst_ptr,
                            dst_ctx.raw(),
                            op.src_ptr,
                            src_ctx.raw(),
                            bytes,
                            stream.handle(),
                        )
                    },
                    "cuMemcpyPeerAsync",
                )?;
            }

            // Cross-device 2D strided copies: native `cuMemcpy3DPeerAsync` (single driver call per
            // 2D tensor/KV shard instead of unrolling thousands of row copies).
            for op in peer_strided {
                let src_ctx = self.context_for(op.src_device)?;
                let params = sys::CUDA_MEMCPY3D_PEER {
                    srcMemoryType: sys::CU_MEMORYTYPE_DEVICE,
                    srcDevice: op.src_ptr,
                    srcContext: src_ctx.raw().cast(),
                    srcPitch: op.src_pitch,
                    srcHeight: op.rows,
                    dstMemoryType: sys::CU_MEMORYTYPE_DEVICE,
                    dstDevice: op.dst_ptr,
                    dstContext: dst_ctx.raw().cast(),
                    dstPitch: op.dst_pitch,
                    dstHeight: op.rows,
                    WidthInBytes: op.row_bytes,
                    Height: op.rows,
                    Depth: 1,
                    ..Default::default()
                };
                drv.check(
                    // SAFETY: caller guarantees both strided peer ranges stay valid until
                    // completion; both contexts are retained for the call.
                    unsafe { drv.memcpy_3d_peer_async(&params, stream.handle()) },
                    "cuMemcpy3DPeerAsync",
                )?;
            }

            points.push(Point::record_blocking(&stream)?);
        }

        Ok(points)
    }
}

impl CopyEngine for CudaCopyEngine {
    unsafe fn submit_ops(&self, ops: &[CopyOp], priority: CopyPriority) -> Result<CopyTicket> {
        let coalesced = coalesce_copy_ops(ops)?;
        if coalesced.is_empty() {
            return Ok(CopyTicket::completed());
        }

        let chunks = match priority {
            CopyPriority::Background => chunk_background_ops(
                coalesced,
                MAX_BACKGROUND_CHUNK_OPS,
                MAX_BACKGROUND_CHUNK_BYTES,
            ),
            CopyPriority::Critical => vec![coalesced],
        };
        let chunk_count = chunks.len() as u64;
        let last_idx = chunks.len() - 1;

        let mut total_ops = 0u64;
        let mut total_strided = 0u64;
        let mut total_bytes = 0u64;
        let mut final_points = Vec::new();
        // Declared outside any `driver_gate::enter_background` guard so an error drops the
        // background gate first and then synchronizes every stream that received asynchronous DMA.
        let mut drain = DrainOnError::new();

        for (idx, chunk) in chunks.into_iter().enumerate() {
            let chunk_ops = chunk.len() as u64;
            let chunk_strided = chunk.iter().filter(|op| !op.is_linear()).count() as u64;
            let chunk_bytes = chunk
                .iter()
                .fold(0u64, |acc, op| acc.saturating_add(op.total_bytes() as u64));

            // Gate background driver submissions behind `driver_gate::enter_background` so live
            // serving collective launches retain strict priority. Drop the guard BEFORE blocking
            // on intermediate chunk completion to preserve the lock-ordering invariant.
            let bg_guard = (priority == CopyPriority::Background)
                .then(|| crate::driver_gate::enter_background("cuda_bg_copy"));
            // SAFETY: forwarded from `CopyEngine::submit_ops` caller contract.
            let points = unsafe { self.submit_chunk(&chunk, priority, &mut drain) }?;
            drop(bg_guard);

            total_ops += chunk_ops;
            total_strided += chunk_strided;
            total_bytes = total_bytes.saturating_add(chunk_bytes);

            if idx < last_idx {
                let mut wait_err = None;
                for point in points {
                    if let Err(err) = point.wait()
                        && wait_err.is_none()
                    {
                        wait_err = Some(err);
                    }
                }
                if let Some(err) = wait_err {
                    return Err(err);
                }
            } else {
                final_points = points;
            }
        }

        drain.disarm();

        self.batches_submitted.fetch_add(1, Ordering::Relaxed);
        self.ops_submitted.fetch_add(total_ops, Ordering::Relaxed);
        self.strided_ops_submitted
            .fetch_add(total_strided, Ordering::Relaxed);
        if priority == CopyPriority::Background {
            self.background_chunks
                .fetch_add(chunk_count, Ordering::Relaxed);
        }
        self.bytes_submitted
            .fetch_add(total_bytes, Ordering::Relaxed);

        if final_points.is_empty() {
            Ok(CopyTicket::completed())
        } else {
            Ok(CopyTicket::from_waiter(Box::new(CudaMultiPointWaiter {
                points: final_points,
            })))
        }
    }

    fn stats(&self) -> CopyStats {
        CopyStats {
            batches_submitted: self.batches_submitted.load(Ordering::Relaxed),
            ops_submitted: self.ops_submitted.load(Ordering::Relaxed),
            strided_ops_submitted: self.strided_ops_submitted.load(Ordering::Relaxed),
            background_chunks: self.background_chunks.load(Ordering::Relaxed),
            bytes_submitted: self.bytes_submitted.load(Ordering::Relaxed),
        }
    }
}

/// Enables symmetric peer access (`cuCtxEnablePeerAccess`) once between every ordered pair of
/// local devices that report `can_access_peer == true`.
fn enable_local_peer_access(contexts: &BTreeMap<DeviceId, PrimaryContext>) -> Result<()> {
    let drv = driver()?;
    let entries: Vec<(DeviceId, &PrimaryContext)> =
        contexts.iter().map(|(&dev, ctx)| (dev, ctx)).collect();
    for &(dst_dev, dst_ctx) in &entries {
        let _guard = dst_ctx.enter()?;
        for &(src_dev, src_ctx) in &entries {
            if dst_dev == src_dev {
                continue;
            }
            if !dst_dev.can_access_peer(src_dev)? {
                continue;
            }
            // SAFETY: `dst_ctx` is current on this thread and `src_ctx` is retained for the call.
            let status = unsafe { drv.ctx_enable_peer_access(src_ctx.raw(), 0) };
            if status != sys::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                drv.check(status, "cuCtxEnablePeerAccess")?;
            }
        }
    }
    Ok(())
}

/// Resident single-process CUDA backend implementing [`DeviceRuntime`].
pub struct CudaRuntime {
    devices: Vec<DeviceId>,
    contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>,
    slabs: ManagedSlabPool,
    copies: CudaCopyEngine,
    latched_fault: Mutex<Option<(DeviceId, String)>>,
    shut_down: AtomicBool,
}

impl CudaRuntime {
    /// Opens a resident CUDA runtime over `config.devices`, retaining every device's primary
    /// context for the runtime's lifetime, enabling local peer-to-peer access across reachable
    /// device pairs, and pre-allocating any configured coarse slabs.
    pub fn open(config: &RuntimeConfig) -> Result<Self> {
        let mut devices = Vec::with_capacity(config.devices.len());
        let mut contexts = BTreeMap::new();
        for &device in &config.devices {
            if contexts.contains_key(&device) {
                continue;
            }
            let ctx = PrimaryContext::retain(device)?;
            contexts.insert(device, ctx);
            devices.push(device);
        }
        enable_local_peer_access(&contexts)?;
        let contexts = Arc::new(Mutex::new(contexts));

        let slabs = ManagedSlabPool::new(Arc::new(CudaSlabAllocator), config.slab_bytes);
        for &(device, target_bytes) in &config.preallocate_bytes {
            slabs.preallocate(device, target_bytes)?;
        }

        let copies = CudaCopyEngine::new(Arc::clone(&contexts));

        Ok(Self {
            devices,
            contexts,
            slabs,
            copies,
            latched_fault: Mutex::new(None),
            shut_down: AtomicBool::new(false),
        })
    }
}

impl DeviceRuntime for CudaRuntime {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    fn devices(&self) -> &[DeviceId] {
        &self.devices
    }

    fn health(&self) -> DeviceHealth {
        if let Some((device, message)) = lock(&self.latched_fault).clone() {
            return DeviceHealth::StickyFault { device, message };
        }
        if PrimaryContext::is_reset() {
            let device = self.devices.first().copied().unwrap_or(DeviceId(0));
            return DeviceHealth::StickyFault {
                device,
                message: "CUDA primary contexts have already been reset".to_owned(),
            };
        }
        // Snapshot both startup-retained and lazily touched contexts so `devices: []` openings
        // still detect sticky device faults on any GPU used by the copy engine.
        let contexts: Vec<(DeviceId, PrimaryContext)> = lock(&self.contexts)
            .iter()
            .map(|(&device, ctx)| (device, ctx.clone()))
            .collect();
        for (device, context) in contexts {
            match context.sticky_error() {
                Ok(None) => {}
                Ok(Some(error)) | Err(error) => {
                    let message = error.to_string();
                    *lock(&self.latched_fault) = Some((device, message.clone()));
                    return DeviceHealth::StickyFault { device, message };
                }
            }
        }
        DeviceHealth::Healthy
    }

    fn total_memory(&self, device: DeviceId) -> Result<u64> {
        device.total_memory()
    }

    fn granularity(&self, device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(device)
    }

    fn slab_pool(&self) -> &dyn SlabPool {
        &self.slabs
    }

    fn copy_engine(&self) -> &dyn CopyEngine {
        &self.copies
    }

    fn shutdown(&self) -> Result<()> {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        self.copies.clear();
        self.slabs.clear();
        reclaim::flush()
    }

    unsafe fn reset_devices_on_exit(&self) -> Result<Vec<DeviceId>> {
        let _ = self.shutdown();
        let _ = reclaim::discard();
        // SAFETY: forwarded from caller's contract that no active slot or device thread remains.
        unsafe { PrimaryContext::reset_all() }
    }
}

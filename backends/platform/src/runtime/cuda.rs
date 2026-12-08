//! Concrete CUDA implementation of [`DeviceRuntime`] (`CudaRuntime`).
//!
//! Holds the process's resident CUDA primary contexts, peer-to-peer access configuration,
//! physical VMM [`ManagedSlabPool`], and persistent low-priority / critical-priority copy streams
//! for intra-process weight derivation, precopy, and switchover.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::slab::{ManagedSlabPool, PhysicalSlab, SlabAllocator, SlabId, SlabPool};
use super::{
    CopyEngine, CopyOp, CopyPriority, CopyStats, CopyTicket, CopyWaiter, DeviceHealth, DeviceKind,
    DeviceRuntime, MAX_BACKGROUND_CHUNK_BYTES, MAX_BACKGROUND_CHUNK_OPS, RuntimeConfig,
    chunk_background_ops, coalesce_copy_ops,
};
use crate::driver::{CuResult, Handle, driver};
use crate::sys::cuda as sys;
use crate::{DeviceId, PhysicalAllocation, Point, PrimaryContext, Result, Stream, lock, reclaim};

/// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` (`cuda.h`): returned when two contexts already have
/// peer access enabled; treated as success during idempotent runtime startup.
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CuResult = 704;

/// `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` (`cuda.h`): hints that batched background copies
/// should route through asynchronous copy engines rather than competing with SMs running live
/// decode compute.
const CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: u32 = 1;

/// C ABI layout of `CUDA_MEMCPY3D_PEER` (`cuda.h`) for cross-context 2D/3D strided P2P copies via
/// `cuMemcpy3DPeerAsync`.
#[repr(C)]
struct CudaMemcpy3dPeer {
    src_x_in_bytes: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_memory_type: sys::CUmemorytype,
    src_host: *const c_void,
    src_device: u64,
    src_array: Handle,
    src_context: Handle,
    src_pitch: usize,
    src_height: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_memory_type: sys::CUmemorytype,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: Handle,
    dst_context: Handle,
    dst_pitch: usize,
    dst_height: usize,
    width_in_bytes: usize,
    height: usize,
    depth: usize,
}

const _: () = {
    assert!(std::mem::size_of::<CudaMemcpy3dPeer>() == 200);
    assert!(std::mem::align_of::<CudaMemcpy3dPeer>() == 8);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, src_memory_type) == 32);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, src_device) == 48);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, src_context) == 64);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, src_pitch) == 72);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, dst_memory_type) == 120);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, dst_device) == 136);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, dst_context) == 152);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, dst_pitch) == 160);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, width_in_bytes) == 176);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, height) == 184);
    assert!(std::mem::offset_of!(CudaMemcpy3dPeer, depth) == 192);
};

/// Optional peer-access and peer-copy entry points resolved dynamically from `libcuda.so.1`.
struct PeerCopyApi {
    ctx_enable_peer_access: Option<unsafe extern "C" fn(Handle, u32) -> CuResult>,
    memcpy_peer_async:
        Option<unsafe extern "C" fn(u64, Handle, u64, Handle, usize, Handle) -> CuResult>,
    memcpy_3d_peer_async: Option<unsafe extern "C" fn(*const CudaMemcpy3dPeer, Handle) -> CuResult>,
}

// SAFETY: driver function pointers are immutable symbols backed by the `'static` driver handle.
unsafe impl Send for PeerCopyApi {}
// SAFETY: driver symbols are thread-safe to read and invoke.
unsafe impl Sync for PeerCopyApi {}

impl PeerCopyApi {
    fn get() -> Option<&'static Self> {
        static API: OnceLock<Option<PeerCopyApi>> = OnceLock::new();
        API.get_or_init(|| {
            let drv = driver().ok()?;
            // SAFETY: prototypes match `<cuda.h>` `cuCtxEnablePeerAccess`, `cuMemcpyPeerAsync`,
            // and `cuMemcpy3DPeerAsync`.
            unsafe {
                Some(Self {
                    ctx_enable_peer_access: drv.optional_symbol(b"cuCtxEnablePeerAccess\0"),
                    memcpy_peer_async: drv.optional_symbol(b"cuMemcpyPeerAsync\0"),
                    memcpy_3d_peer_async: drv.optional_symbol(b"cuMemcpy3DPeerAsync\0"),
                })
            }
        })
        .as_ref()
    }
}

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
/// Uses [`PhysicalAllocation::create`] so every resident slab is automatically accounted in
/// [`crate::created_bytes`] and never double-counted into `StorageTag::Process` by NVML diffs.
struct CudaSlabAllocator;

impl SlabAllocator for CudaSlabAllocator {
    fn allocate_slab(
        &self,
        id: SlabId,
        device: DeviceId,
        bytes: usize,
    ) -> Result<Arc<dyn PhysicalSlab>> {
        let (allocation, _descriptor) = PhysicalAllocation::create(device, bytes)?;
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

/// Intra-process same-context CUDA copy engine reusing one least-priority background stream and
/// one normal-priority critical copy stream per device, supporting native 1D & 2D strided
/// same-device batched copies (`cuMemcpyBatchAsync_v2` / `cuMemcpy3DBatchAsync_v2`) and
/// cross-device P2P copies (`cuMemcpyPeerAsync` / `cuMemcpy3DPeerAsync`).
struct CudaCopyEngine {
    contexts: Arc<BTreeMap<DeviceId, PrimaryContext>>,
    streams: Mutex<BTreeMap<DeviceId, DeviceCopyStreams>>,
    batches_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    strided_ops_submitted: AtomicU64,
    background_chunks: AtomicU64,
    bytes_submitted: AtomicU64,
}

impl CudaCopyEngine {
    fn new(contexts: Arc<BTreeMap<DeviceId, PrimaryContext>>) -> Self {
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
        {
            let streams = lock(&self.streams);
            if let Some(pair) = streams.get(&device) {
                return Ok(match priority {
                    CopyPriority::Background => pair.background.clone(),
                    CopyPriority::Critical => pair.critical.clone(),
                });
            }
        }
        let background = Stream::with_least_priority(device)?;
        let critical = Stream::new(device)?;
        let mut streams = lock(&self.streams);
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
        if let Some(ctx) = self.contexts.get(&device) {
            return Ok(ctx.clone());
        }
        PrimaryContext::retain(device)
    }

    fn clear(&self) {
        lock(&self.streams).clear();
    }

    /// Submits one already-validated, coalesced chunk of [`CopyOp`]s fanned out by destination
    /// device stream and returns one blocking completion [`Point`] per touched destination stream.
    ///
    /// # Safety
    ///
    /// Same device-address lifetime and non-overlap requirements as [`CopyEngine::submit_ops`].
    unsafe fn submit_chunk(&self, ops: &[CopyOp], priority: CopyPriority) -> Result<Vec<Point>> {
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
        let peer_api = PeerCopyApi::get();
        let peer_fn = peer_api.and_then(|api| api.memcpy_peer_async);
        let peer_3d_fn = peer_api.and_then(|api| api.memcpy_3d_peer_async);
        let batch_flags = match priority {
            CopyPriority::Background => CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
            CopyPriority::Critical => 0,
        };
        let mut points = Vec::with_capacity(by_dst.len());

        for (dst_device, device_ops) in by_dst {
            let stream = self.stream_for(dst_device, priority)?;
            let _scope = stream.enter()?;
            let dst_ctx = self.context_for(dst_device)?;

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
                        (drv.memcpy_batch_async)(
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
                        (drv.memcpy_3d_batch_async)(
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
                if let Some(copy_peer) = peer_fn {
                    let src_ctx = self.context_for(op.src_device)?;
                    drv.check(
                        // SAFETY: caller guarantees both peer ranges stay valid until `CopyTicket`
                        // completes; both contexts are retained for the call.
                        unsafe {
                            copy_peer(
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
                } else {
                    drv.check(
                        // SAFETY: caller guarantees unified device ranges stay valid until
                        // completion.
                        unsafe {
                            (drv.memcpy_async)(op.dst_ptr, op.src_ptr, bytes, stream.handle())
                        },
                        "cuMemcpyAsync",
                    )?;
                }
            }

            // Cross-device 2D strided copies: native `cuMemcpy3DPeerAsync` (single driver call per
            // 2D tensor/KV shard instead of unrolling thousands of row copies).
            for op in peer_strided {
                if let Some(copy_3d_peer) = peer_3d_fn {
                    let src_ctx = self.context_for(op.src_device)?;
                    let params = CudaMemcpy3dPeer {
                        src_x_in_bytes: 0,
                        src_y: 0,
                        src_z: 0,
                        src_lod: 0,
                        src_memory_type: sys::CU_MEMORYTYPE_DEVICE,
                        src_host: ptr::null(),
                        src_device: op.src_ptr,
                        src_array: ptr::null_mut(),
                        src_context: src_ctx.raw(),
                        src_pitch: op.src_pitch,
                        src_height: op.rows,
                        dst_x_in_bytes: 0,
                        dst_y: 0,
                        dst_z: 0,
                        dst_lod: 0,
                        dst_memory_type: sys::CU_MEMORYTYPE_DEVICE,
                        dst_host: ptr::null_mut(),
                        dst_device: op.dst_ptr,
                        dst_array: ptr::null_mut(),
                        dst_context: dst_ctx.raw(),
                        dst_pitch: op.dst_pitch,
                        dst_height: op.rows,
                        width_in_bytes: op.row_bytes,
                        height: op.rows,
                        depth: 1,
                    };
                    drv.check(
                        // SAFETY: caller guarantees both strided peer ranges stay valid until
                        // completion; both contexts are retained for the call.
                        unsafe { copy_3d_peer(&params, stream.handle()) },
                        "cuMemcpy3DPeerAsync",
                    )?;
                } else if let Some(copy_peer) = peer_fn {
                    let src_ctx = self.context_for(op.src_device)?;
                    for row in 0..op.rows {
                        let s_ptr = op.src_ptr + (row as u64) * (op.src_pitch as u64);
                        let d_ptr = op.dst_ptr + (row as u64) * (op.dst_pitch as u64);
                        drv.check(
                            // SAFETY: caller guarantees every row stays valid until completion.
                            unsafe {
                                copy_peer(
                                    d_ptr,
                                    dst_ctx.raw(),
                                    s_ptr,
                                    src_ctx.raw(),
                                    op.row_bytes,
                                    stream.handle(),
                                )
                            },
                            "cuMemcpyPeerAsync",
                        )?;
                    }
                } else {
                    let params = sys::CUDA_MEMCPY2D {
                        srcMemoryType: sys::CU_MEMORYTYPE_UNIFIED,
                        srcDevice: op.src_ptr,
                        srcPitch: op.src_pitch,
                        dstMemoryType: sys::CU_MEMORYTYPE_UNIFIED,
                        dstDevice: op.dst_ptr,
                        dstPitch: op.dst_pitch,
                        WidthInBytes: op.row_bytes,
                        Height: op.rows,
                        ..Default::default()
                    };
                    drv.check(
                        // SAFETY: caller guarantees unified ranges stay valid until completion.
                        unsafe { (drv.memcpy_2d_async)(&params, stream.handle()) },
                        "cuMemcpy2DAsync_v2",
                    )?;
                }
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

        for (idx, chunk) in chunks.into_iter().enumerate() {
            let chunk_ops = chunk.len() as u64;
            let chunk_strided = chunk.iter().filter(|op| !op.is_linear()).count() as u64;
            let chunk_bytes = chunk
                .iter()
                .fold(0u64, |acc, op| acc.saturating_add(op.total_bytes() as u64));

            // Gate background driver submissions behind `driver_gate::enter_background` so live
            // serving collective launches retain strict priority. Drop the guard BEFORE blocking
            // on intermediate chunk completion to preserve the lock-ordering invariant.
            let bg_guard =
                (priority == CopyPriority::Background).then(crate::driver_gate::enter_background);
            // SAFETY: forwarded from `CopyEngine::submit_ops` caller contract.
            let points = unsafe { self.submit_chunk(&chunk, priority) }?;
            drop(bg_guard);

            total_ops += chunk_ops;
            total_strided += chunk_strided;
            total_bytes = total_bytes.saturating_add(chunk_bytes);

            if idx < last_idx {
                for point in points {
                    point.wait()?;
                }
            } else {
                final_points = points;
            }
        }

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
    let Some(enable_peer) = PeerCopyApi::get().and_then(|api| api.ctx_enable_peer_access) else {
        return Ok(());
    };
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
            let status = unsafe { enable_peer(src_ctx.raw(), 0) };
            if status != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                drv.check(status, "cuCtxEnablePeerAccess")?;
            }
        }
    }
    Ok(())
}

/// Resident single-process CUDA backend implementing [`DeviceRuntime`].
pub struct CudaRuntime {
    devices: Vec<DeviceId>,
    contexts: Arc<BTreeMap<DeviceId, PrimaryContext>>,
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
        let contexts = Arc::new(contexts);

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

    /// Borrowed reference to a device's permanently retained [`PrimaryContext`].
    pub fn primary_context(&self, device: DeviceId) -> Option<&PrimaryContext> {
        self.contexts.get(&device)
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
        for (&device, context) in self.contexts.iter() {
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

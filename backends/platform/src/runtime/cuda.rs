//! Concrete CUDA implementation of [`DeviceRuntime`] (`CudaRuntime`).
//!
//! Holds the process's resident CUDA primary contexts, peer-to-peer access configuration,
//! physical VMM [`ManagedSlabPool`], process-wide [`Library`] module cache, reusable
//! [`Communicator`] topology pool, and persistent low-priority / critical-priority copy streams
//! for intra-process weight derivation, precopy, and switchover.

use std::any::Any;
use std::collections::BTreeMap;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::slab::{ManagedSlabPool, PhysicalSlab, SlabAllocator, SlabId, SlabPool};
use super::{
    CommCache, CommLease, CommTopology, CopyEngine, CopyOp, CopyPriority, CopyStats, CopyTicket,
    CopyWaiter, DeviceHealth, DeviceKind, DeviceRuntime, LoadedModule, ModuleCache, ModuleKey,
    PooledCommCache, RuntimeConfig,
};
use crate::driver::{CuResult, Handle, driver};
use crate::memory::lease::{Event, Pending};
use crate::sys::cuda as sys;
use crate::{
    Communicator, CopyBatch, Device, DeviceId, Error, Library, PhysicalAllocation, PitchedBatch,
    Point, PrimaryContext, Result, Stream, lock, reclaim,
};

/// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` (`cuda.h`): returned when two contexts already have
/// peer access enabled; treated as success during idempotent runtime startup.
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CuResult = 704;

/// Optional peer-access and peer-copy entry points resolved dynamically from `libcuda.so.1`.
struct PeerCopyApi {
    ctx_enable_peer_access: Option<unsafe extern "C" fn(Handle, u32) -> CuResult>,
    memcpy_peer_async:
        Option<unsafe extern "C" fn(u64, Handle, u64, Handle, usize, Handle) -> CuResult>,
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
            // SAFETY: prototypes match `<cuda.h>` `cuCtxEnablePeerAccess` and `cuMemcpyPeerAsync`.
            unsafe {
                Some(Self {
                    ctx_enable_peer_access: drv.optional_symbol(b"cuCtxEnablePeerAccess\0"),
                    memcpy_peer_async: drv.optional_symbol(b"cuMemcpyPeerAsync\0"),
                })
            }
        })
        .as_ref()
    }
}

/// One CUDA VMM physical slab backed by a resident [`PhysicalAllocation`] and its cold-start
/// exported POSIX descriptor.
struct CudaPhysicalSlab {
    id: SlabId,
    allocation: Arc<PhysicalAllocation>,
    descriptor: OwnedFd,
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

    fn raw_handle(&self) -> Option<u64> {
        self.allocation.raw_handle()
    }

    fn physical_allocation(&self) -> Option<Arc<PhysicalAllocation>> {
        Some(Arc::clone(&self.allocation))
    }

    fn export_descriptor(&self) -> Result<Option<OwnedFd>> {
        self.descriptor
            .try_clone()
            .map(Some)
            .map_err(|error| Error::invalid(format!("duplicating slab descriptor failed: {error}")))
    }

    fn fabric_handle(&self) -> Option<[u8; 64]> {
        self.allocation.fabric_handle()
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
        let (allocation, descriptor) = PhysicalAllocation::create(device, bytes)?;
        Ok(Arc::new(CudaPhysicalSlab {
            id,
            allocation: Arc::new(allocation),
            descriptor,
        }))
    }

    fn granularity(&self, device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(device)
    }

    fn total_memory(&self, device: DeviceId) -> Result<u64> {
        device.total_memory()
    }
}

/// Single-flight module slot deduplicating concurrent `cuLibraryLoadData` calls per key.
type ModuleSlot = Arc<OnceLock<Arc<LoadedModule>>>;

/// Process-wide CUDA module cache deduplicating `cuLibraryLoadData` by `(DeviceId, ModuleKey)`.
struct CudaModuleCache {
    /// Per-`(device, key)` single-flight slot so concurrent misses on the same module never run
    /// duplicate `cuLibraryLoadData` calls or hold the map lock across driver calls.
    entries: Mutex<BTreeMap<(DeviceId, ModuleKey), ModuleSlot>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl CudaModuleCache {
    fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }
}

impl ModuleCache for CudaModuleCache {
    fn get(&self, device: DeviceId, key: &ModuleKey) -> Option<Arc<LoadedModule>> {
        let slot = lock(&self.entries).get(&(device, key.clone())).cloned()?;
        let loaded = slot.get().cloned()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(loaded)
    }

    fn get_or_load(
        &self,
        device: DeviceId,
        key: &ModuleKey,
        image: &[u8],
    ) -> Result<Arc<LoadedModule>> {
        let map_key = (device, key.clone());
        let slot = {
            let mut entries = lock(&self.entries);
            if let Some(existing) = entries.get(&map_key)
                && let Some(loaded) = existing.get()
            {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(loaded));
            }
            Arc::clone(
                entries
                    .entry(map_key.clone())
                    .or_insert_with(|| Arc::new(OnceLock::new())),
            )
        };

        if let Some(loaded) = slot.get() {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::clone(loaded));
        }

        let dev = Device::new(device)?;
        let library = match Library::load(&dev, image) {
            Ok(library) => library,
            Err(error) => {
                // Remove uninitialized slot on load failure so a future attempt can retry.
                let mut entries = lock(&self.entries);
                if let Some(cur) = entries.get(&map_key)
                    && Arc::ptr_eq(cur, &slot)
                    && cur.get().is_none()
                {
                    entries.remove(&map_key);
                }
                return Err(error);
            }
        };
        let loaded = Arc::new(LoadedModule::new(key.clone(), device, Arc::new(library)));
        match slot.set(Arc::clone(&loaded)) {
            Ok(()) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                Ok(loaded)
            }
            Err(_) => {
                // Another thread completed loading the exact same `(device, key)` first; share its
                // canonical loaded instance and drop the duplicate outside the map lock.
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok(slot.get().cloned().unwrap_or(loaded))
            }
        }
    }

    fn len(&self) -> usize {
        lock(&self.entries)
            .values()
            .filter(|slot| slot.get().is_some())
            .count()
    }

    fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    fn prune_unused(&self) -> usize {
        let evicted: Vec<ModuleSlot> = {
            let mut entries = lock(&self.entries);
            let removable: Vec<(DeviceId, ModuleKey)> = entries
                .iter()
                .filter_map(|(k, slot)| {
                    let loaded = slot.get()?;
                    (Arc::strong_count(loaded) == 1).then(|| k.clone())
                })
                .collect();
            removable
                .into_iter()
                .filter_map(|k| entries.remove(&k))
                .collect()
        };
        let count = evicted.len();
        drop(evicted);
        count
    }

    fn clear(&self) {
        let evicted: Vec<ModuleSlot> = std::mem::take(&mut *lock(&self.entries))
            .into_values()
            .collect();
        drop(evicted);
    }
}

/// CUDA communicator cache pooling healthy [`Communicator`] instances by `(CommTopology, rank)`
/// and supporting `ncclCommSplit` from pooled or active parent communicators.
struct CudaCommCache {
    pool: PooledCommCache,
}

impl CudaCommCache {
    fn new() -> Self {
        Self {
            pool: PooledCommCache::new(
                Arc::new(|boxed| {
                    if let Ok(comm) = boxed.downcast::<Communicator>() {
                        let _ = comm.abort();
                    }
                }),
                Arc::new(|boxed| {
                    if let Ok(comm) = boxed.downcast::<Communicator>() {
                        comm.abort()?;
                    }
                    Ok(())
                }),
            ),
        }
    }
}

impl CommCache for CudaCommCache {
    fn checkout(&self, topology: &CommTopology, rank: usize) -> Option<CommLease> {
        self.pool.checkout(topology, rank)
    }

    fn wrap(&self, topology: CommTopology, rank: usize, comm: Box<dyn Any + Send>) -> CommLease {
        self.pool.wrap(topology, rank, comm)
    }

    fn split_from(
        &self,
        parent: &CommLease,
        sub_ranks: &[i32],
        new_topology: CommTopology,
    ) -> Result<Option<CommLease>> {
        let parent_comm = parent
            .backend_ref::<Communicator>()
            .ok_or_else(|| Error::invalid("parent CommLease does not hold a CUDA Communicator"))?;
        let parent_rank = i32::try_from(parent.rank())
            .map_err(|_| Error::invalid("parent communicator rank exceeds i32"))?;
        let Some(child) = parent_comm.split(sub_ranks, parent_rank)? else {
            return Ok(None);
        };
        let child_rank = usize::try_from(child.rank())
            .map_err(|_| Error::invalid("split child rank is negative"))?;
        Ok(Some(self.pool.wrap(
            new_topology,
            child_rank,
            Box::new(child),
        )))
    }

    fn pooled_count(&self, topology: &CommTopology) -> usize {
        self.pool.pooled_count(topology)
    }

    fn total_pooled(&self) -> usize {
        self.pool.total_pooled()
    }

    fn hits(&self) -> u64 {
        self.pool.hits()
    }

    fn clear(&self) -> Result<()> {
        self.pool.clear()
    }
}

/// Persistent per-device copy stream pair owned by [`CudaCopyEngine`].
struct DeviceCopyStreams {
    background: Stream,
    critical: Stream,
}

struct CudaEventWaiter {
    event: Option<Event<Pending>>,
}

impl CopyWaiter for CudaEventWaiter {
    fn wait(&mut self) -> Result<()> {
        let Some(event) = self.event.take() else {
            return Ok(());
        };
        event.wait().map(drop)
    }

    fn is_complete(&mut self) -> Result<bool> {
        let Some(event) = self.event.as_mut() else {
            return Ok(true);
        };
        let complete = event.is_complete()?;
        if complete {
            self.event = None;
        }
        Ok(complete)
    }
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

/// Maximum entries passed to a single `cuMemcpyBatchAsync_v2` call inside [`CudaCopyEngine`].
const MAX_RAW_BATCH_OPS: usize = 256;

/// Intra-process same-context CUDA copy engine reusing one least-priority background stream and
/// one normal-priority critical copy stream per device, supporting both same-device batched copies
/// and cross-device P2P copies (`cuMemcpyPeerAsync`).
struct CudaCopyEngine {
    contexts: Arc<BTreeMap<DeviceId, PrimaryContext>>,
    streams: Mutex<BTreeMap<DeviceId, DeviceCopyStreams>>,
    batches_submitted: AtomicU64,
    pitched_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    bytes_submitted: AtomicU64,
}

impl CudaCopyEngine {
    fn new(contexts: Arc<BTreeMap<DeviceId, PrimaryContext>>) -> Self {
        Self {
            contexts,
            streams: Mutex::new(BTreeMap::new()),
            batches_submitted: AtomicU64::new(0),
            pitched_submitted: AtomicU64::new(0),
            ops_submitted: AtomicU64::new(0),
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
}

impl CopyEngine for CudaCopyEngine {
    fn submit_batch(
        &self,
        device: DeviceId,
        batch: &CopyBatch,
        priority: CopyPriority,
    ) -> Result<CopyTicket> {
        if batch.is_empty() {
            return Ok(CopyTicket::completed());
        }
        let stream = self.stream_for(device, priority)?;
        let pending = batch.submit(&stream)?.record()?;
        self.batches_submitted.fetch_add(1, Ordering::Relaxed);
        self.ops_submitted
            .fetch_add(batch.len() as u64, Ordering::Relaxed);
        Ok(CopyTicket::from_waiter(Box::new(CudaEventWaiter {
            event: Some(pending),
        })))
    }

    fn submit_pitched(
        &self,
        device: DeviceId,
        batch: &PitchedBatch,
        priority: CopyPriority,
    ) -> Result<CopyTicket> {
        if batch.is_empty() {
            return Ok(CopyTicket::completed());
        }
        let stream = self.stream_for(device, priority)?;
        let pending = batch.submit(&stream)?.record()?;
        self.pitched_submitted.fetch_add(1, Ordering::Relaxed);
        self.ops_submitted
            .fetch_add(batch.len() as u64, Ordering::Relaxed);
        Ok(CopyTicket::from_waiter(Box::new(CudaEventWaiter {
            event: Some(pending),
        })))
    }

    unsafe fn submit_ops(&self, ops: &[CopyOp], priority: CopyPriority) -> Result<CopyTicket> {
        // Group non-empty ops by destination device so cross-GPU copies fan out concurrently across
        // each destination device's persistent copy stream.
        let mut by_dst: BTreeMap<DeviceId, Vec<CopyOp>> = BTreeMap::new();
        let mut total_ops = 0u64;
        let mut total_bytes = 0u64;
        for &op in ops {
            if op.bytes == 0 {
                continue;
            }
            by_dst.entry(op.dst_device).or_default().push(op);
            total_ops += 1;
            total_bytes = total_bytes.saturating_add(op.bytes as u64);
        }
        if by_dst.is_empty() {
            return Ok(CopyTicket::completed());
        }

        let drv = driver()?;
        let peer_fn = PeerCopyApi::get().and_then(|api| api.memcpy_peer_async);
        let mut points = Vec::with_capacity(by_dst.len());

        for (dst_device, device_ops) in by_dst {
            let stream = self.stream_for(dst_device, priority)?;
            let _scope = stream.enter()?;
            let dst_ctx = self.context_for(dst_device)?;

            let mut same_device: Vec<CopyOp> = Vec::new();
            let mut peer_ops: Vec<CopyOp> = Vec::new();
            for op in device_ops {
                if op.src_device == op.dst_device {
                    same_device.push(op);
                } else {
                    peer_ops.push(op);
                }
            }

            // Same-device copies issue via `cuMemcpyBatchAsync_v2` in bounded chunks.
            for chunk in same_device.chunks(MAX_RAW_BATCH_OPS) {
                let mut dsts: Vec<u64> = chunk.iter().map(|op| op.dst_ptr).collect();
                let mut srcs: Vec<u64> = chunk.iter().map(|op| op.src_ptr).collect();
                let mut sizes: Vec<usize> = chunk.iter().map(|op| op.bytes).collect();
                let mut attrs = sys::CUmemcpyAttributes {
                    srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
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

            // Cross-device copies issue via `cuMemcpyPeerAsync` (falling back to UVA
            // `cuMemcpyAsync` if the peer symbol is unavailable).
            for op in peer_ops {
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
                                op.bytes,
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
                            (drv.memcpy_async)(op.dst_ptr, op.src_ptr, op.bytes, stream.handle())
                        },
                        "cuMemcpyAsync",
                    )?;
                }
            }

            points.push(Point::record_blocking(&stream)?);
        }

        self.batches_submitted.fetch_add(1, Ordering::Relaxed);
        self.ops_submitted.fetch_add(total_ops, Ordering::Relaxed);
        self.bytes_submitted
            .fetch_add(total_bytes, Ordering::Relaxed);
        Ok(CopyTicket::from_waiter(Box::new(CudaMultiPointWaiter {
            points,
        })))
    }

    fn stats(&self) -> CopyStats {
        CopyStats {
            batches_submitted: self.batches_submitted.load(Ordering::Relaxed),
            pitched_submitted: self.pitched_submitted.load(Ordering::Relaxed),
            ops_submitted: self.ops_submitted.load(Ordering::Relaxed),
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
    modules: CudaModuleCache,
    comms: CudaCommCache,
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
            modules: CudaModuleCache::new(),
            comms: CudaCommCache::new(),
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

    fn module_cache(&self) -> &dyn ModuleCache {
        &self.modules
    }

    fn comm_cache(&self) -> &dyn CommCache {
        &self.comms
    }

    fn copy_engine(&self) -> &dyn CopyEngine {
        &self.copies
    }

    fn shutdown(&self) -> Result<()> {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let comm_res = self.comms.clear();
        self.modules.clear();
        self.copies.clear();
        self.slabs.clear();
        let flush_res = reclaim::flush();
        comm_res.and(flush_res)
    }

    unsafe fn reset_devices_on_exit(&self) -> Result<Vec<DeviceId>> {
        let _ = self.shutdown();
        let _ = reclaim::discard();
        // SAFETY: forwarded from caller's contract that no active slot or device thread remains.
        unsafe { PrimaryContext::reset_all() }
    }
}

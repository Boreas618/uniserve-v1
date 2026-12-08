//! Pluggable hardware device runtime layer (`DeviceRuntime`).
//!
//! Decouples the resident `hlse engine` host and logical epoch slots from any vendor-specific GPU
//! driver:
//!
//! - [`DeviceRuntime`] exposes vendor-neutral capabilities: device health / sticky-fault
//!   detection, [`SlabPool`], and [`CopyEngine`].
//! - [`RuntimeRegistry`] dispatches runtime construction by [`DeviceKind`] (`Cuda`, `Cpu`, `Meta`,
//!   with explicit registration slots for future `Rocm` and `Metal` backends).
//! - [`CudaRuntime`] implements the CUDA backend over resident primary contexts, pre-allocated VMM
//!   slabs, and same-context P2P copy streams.
//! - [`MockRuntime`] implements a complete pure-CPU in-memory backend backing `DeviceKind::Cpu`
//!   and `DeviceKind::Meta` as well as deterministic fault-injection and pluggability tests.

mod cuda;
mod slab;

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub use cuda::CudaRuntime;
pub use slab::{
    EpochId, MAX_SLAB_BYTES, MIN_SLAB_BYTES, ManagedSlabPool, PhysicalSlab, SLAB_HBM_DIVISOR,
    SlabAllocator, SlabDeviceStats, SlabId, SlabLease, SlabPool, adaptive_slab_bytes,
};

use crate::{DeviceId, Error, Result, lock};

/// Hardware execution backend family registered in [`RuntimeRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceKind {
    Cuda,
    Cpu,
    Meta,
    /// Open extension slot for future AMD ROCm backend plugins.
    Rocm,
    /// Open extension slot for future Apple Metal backend plugins.
    Metal,
}

impl DeviceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
            Self::Meta => "meta",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
        }
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for DeviceKind {
    type Err = Error;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda" => Ok(Self::Cuda),
            "cpu" => Ok(Self::Cpu),
            "meta" => Ok(Self::Meta),
            "rocm" => Ok(Self::Rocm),
            "metal" => Ok(Self::Metal),
            other => Err(Error::invalid(format!("unknown device kind `{other}`"))),
        }
    }
}

/// Device-wide health reported by [`DeviceRuntime::health`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceHealth {
    /// Every retained device context is healthy and accepting work.
    Healthy,
    /// At least one device entered an unrecoverable sticky fault; the host process must exit so
    /// the daemon can respawn a clean host and replay in-flight work from the WAL.
    StickyFault { device: DeviceId, message: String },
}

impl DeviceHealth {
    pub const fn is_healthy(&self) -> bool {
        matches!(self, Self::Healthy)
    }
}

/// Priority lane selected for an intra-process [`CopyEngine`] submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyPriority {
    /// Background weight derivation or precopy: scheduled on a persistent least-priority stream.
    Background,
    /// Latency-critical switchover tail import: scheduled on a dedicated normal-priority stream.
    Critical,
}

/// One contiguous device-to-device (same-GPU or cross-GPU P2P) copy descriptor for
/// [`CopyEngine::submit_ops`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub src_device: DeviceId,
    pub src_ptr: u64,
    pub dst_device: DeviceId,
    pub dst_ptr: u64,
    pub bytes: usize,
}

/// Cumulative counters recorded by a [`CopyEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyStats {
    pub batches_submitted: u64,
    pub ops_submitted: u64,
    pub bytes_submitted: u64,
}

/// Backend completion waiter wrapped inside [`CopyTicket`].
pub(crate) trait CopyWaiter: Send {
    fn wait(&mut self) -> Result<()>;
    fn is_complete(&mut self) -> Result<bool>;
}

/// Vendor-neutral asynchronous completion handle returned by [`CopyEngine`].
pub struct CopyTicket {
    waiter: Option<Box<dyn CopyWaiter>>,
}

impl CopyTicket {
    /// An already-completed ticket (used for empty batches and synchronous CPU/mock engines).
    #[must_use]
    pub fn completed() -> Self {
        Self { waiter: None }
    }

    pub(crate) fn from_waiter(waiter: Box<dyn CopyWaiter>) -> Self {
        Self {
            waiter: Some(waiter),
        }
    }

    /// Blocks until every copy associated with this ticket has completed on its device stream(s).
    pub fn wait(mut self) -> Result<()> {
        if let Some(mut waiter) = self.waiter.take() {
            waiter.wait()?;
        }
        Ok(())
    }

    /// Non-blocking completion check; returns `Ok(true)` once every copy has finished.
    pub fn is_complete(&mut self) -> Result<bool> {
        let Some(waiter) = self.waiter.as_mut() else {
            return Ok(true);
        };
        let done = waiter.is_complete()?;
        if done {
            self.waiter = None;
        }
        Ok(done)
    }
}

impl fmt::Debug for CopyTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopyTicket")
            .field("pending", &self.waiter.is_some())
            .finish()
    }
}

/// Intra-process same-context device copy engine supporting same-GPU batched and cross-GPU P2P
/// copy lists.
pub trait CopyEngine: Send + Sync {
    /// Submits raw same-device and cross-device P2P [`CopyOp`]s concurrently across each
    /// destination device's persistent `priority` copy stream, returning one [`CopyTicket`] that
    /// completes once every destination stream finishes.
    ///
    /// # Safety
    ///
    /// Every `[op.src_ptr, op.src_ptr + op.bytes)` on `op.src_device` and
    /// `[op.dst_ptr, op.dst_ptr + op.bytes)` on `op.dst_device` must remain validly mapped and
    /// free of conflicting concurrent writes until the returned [`CopyTicket`] completes.
    unsafe fn submit_ops(&self, ops: &[CopyOp], priority: CopyPriority) -> Result<CopyTicket>;

    /// Cumulative copy submission counters.
    fn stats(&self) -> CopyStats;
}

/// Configuration passed to [`RuntimeRegistry::create`] / [`open_runtime`].
#[derive(Clone, Debug, Default)]
pub struct RuntimeConfig {
    /// Physical devices managed by this resident runtime.
    pub devices: Vec<DeviceId>,
    /// Optional fixed coarse slab size override; `None` computes [`adaptive_slab_bytes`].
    pub slab_bytes: Option<usize>,
    /// Optional per-device cold-start preallocation byte targets.
    pub preallocate_bytes: Vec<(DeviceId, usize)>,
}

/// Layer 1 pluggable hardware device runtime owned once per resident `hlse engine` process.
pub trait DeviceRuntime: Send + Sync {
    /// Backend kind (`Cuda`, `Cpu`, `Meta`, `Rocm`, `Metal`).
    fn kind(&self) -> DeviceKind;

    /// Ordered physical devices managed by this runtime.
    fn devices(&self) -> &[DeviceId];

    /// Probes every retained device context for unrecoverable sticky faults.
    fn health(&self) -> DeviceHealth;

    /// Total physical memory capacity of `device` in bytes.
    fn total_memory(&self, device: DeviceId) -> Result<u64>;

    /// Minimum VMM allocation granularity of `device` in bytes.
    fn granularity(&self, device: DeviceId) -> Result<usize>;

    /// Resident physical slab pool recycling VMM slabs across epoch slots.
    fn slab_pool(&self) -> &dyn SlabPool;

    /// Intra-process same-context copy engine (same-GPU batched and cross-GPU P2P).
    fn copy_engine(&self) -> &dyn CopyEngine;

    /// Releases pooled resources (copy streams, free slabs) when the last epoch slot retires.
    /// Non-last slots must never call this; they only drop their leases.
    fn shutdown(&self) -> Result<()>;

    /// Destroys backend device contexts immediately prior to final process exit (only invoked
    /// after the last active epoch slot has retired).
    ///
    /// # Safety
    ///
    /// Caller guarantees no active epoch slot or device thread remains in the process.
    unsafe fn reset_devices_on_exit(&self) -> Result<Vec<DeviceId>>;
}

/// Factory function constructing a [`DeviceRuntime`] for one [`DeviceKind`].
pub type RuntimeFactory =
    Arc<dyn Fn(&RuntimeConfig) -> Result<Arc<dyn DeviceRuntime>> + Send + Sync>;

/// Registry mapping [`DeviceKind`] values to pluggable [`DeviceRuntime`] factories.
pub struct RuntimeRegistry {
    factories: Mutex<BTreeMap<DeviceKind, RuntimeFactory>>,
}

impl RuntimeRegistry {
    /// Creates an empty registry with no backends registered.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            factories: Mutex::new(BTreeMap::new()),
        }
    }

    /// Creates a registry pre-populated with built-in `Cuda`, `Cpu`, and `Meta` backends, leaving
    /// `Rocm` and `Metal` as open plugin slots via [`Self::register`].
    #[must_use]
    pub fn with_defaults() -> Self {
        let registry = Self::empty();
        registry.register(
            DeviceKind::Cuda,
            Arc::new(|config| Ok(Arc::new(CudaRuntime::open(config)?))),
        );
        registry.register(
            DeviceKind::Cpu,
            Arc::new(|config| Ok(Arc::new(MockRuntime::open(DeviceKind::Cpu, config)?))),
        );
        registry.register(
            DeviceKind::Meta,
            Arc::new(|config| Ok(Arc::new(MockRuntime::open(DeviceKind::Meta, config)?))),
        );
        registry
    }

    /// Registers or replaces the factory for `kind` (e.g., plugging in a `Rocm` or `Metal`
    /// backend).
    pub fn register(&self, kind: DeviceKind, factory: RuntimeFactory) {
        lock(&self.factories).insert(kind, factory);
    }

    /// Returns whether a factory is registered for `kind`.
    pub fn supports(&self, kind: DeviceKind) -> bool {
        lock(&self.factories).contains_key(&kind)
    }

    /// Constructs a [`DeviceRuntime`] of `kind` using `config`.
    pub fn create(
        &self,
        kind: DeviceKind,
        config: &RuntimeConfig,
    ) -> Result<Arc<dyn DeviceRuntime>> {
        let factory = lock(&self.factories).get(&kind).cloned().ok_or_else(|| {
            Error::invalid(format!(
                "no DeviceRuntime backend registered for `{kind}`; register one via \
                 platform::runtime::register_runtime"
            ))
        })?;
        factory(config)
    }
}

fn default_registry() -> &'static RuntimeRegistry {
    static REGISTRY: OnceLock<RuntimeRegistry> = OnceLock::new();
    REGISTRY.get_or_init(RuntimeRegistry::with_defaults)
}

/// Registers a custom [`DeviceRuntime`] factory in the process-wide default registry (for example,
/// a `Rocm` or `Metal` backend plugin).
pub fn register_runtime(kind: DeviceKind, factory: RuntimeFactory) {
    default_registry().register(kind, factory);
}

/// Opens a [`DeviceRuntime`] for `kind` using the process-wide default registry.
pub fn open_runtime(kind: DeviceKind, config: &RuntimeConfig) -> Result<Arc<dyn DeviceRuntime>> {
    default_registry().create(kind, config)
}

// ---------------------------------------------------------------------------
// Pure-CPU in-memory runtime (`MockRuntime`, backing `Cpu` / `Meta` and tests)
// ---------------------------------------------------------------------------

/// Default simulated HBM capacity per device for [`MockRuntime`] (192 GiB, matching GB200).
const MOCK_DEFAULT_TOTAL_MEMORY: u64 = 192u64 << 30;

/// Default simulated VMM granularity for [`MockRuntime`] (2 MiB).
const MOCK_DEFAULT_GRANULARITY: usize = 2 << 20;

struct MockPhysicalSlab {
    id: SlabId,
    device: DeviceId,
    bytes: usize,
}

impl PhysicalSlab for MockPhysicalSlab {
    fn id(&self) -> SlabId {
        self.id
    }

    fn device(&self) -> DeviceId {
        self.device
    }

    fn bytes(&self) -> usize {
        self.bytes
    }
}

struct MockSlabAllocator {
    total_memory: u64,
    granularity: usize,
}

impl SlabAllocator for MockSlabAllocator {
    fn allocate_slab(
        &self,
        id: SlabId,
        device: DeviceId,
        bytes: usize,
    ) -> Result<Arc<dyn PhysicalSlab>> {
        Ok(Arc::new(MockPhysicalSlab { id, device, bytes }))
    }

    fn granularity(&self, _device: DeviceId) -> Result<usize> {
        Ok(self.granularity)
    }

    fn total_memory(&self, _device: DeviceId) -> Result<u64> {
        Ok(self.total_memory)
    }
}

struct MockCopyEngine {
    batches_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    bytes_submitted: AtomicU64,
    recorded_ops: Mutex<Vec<(CopyPriority, CopyOp)>>,
}

impl MockCopyEngine {
    fn new() -> Self {
        Self {
            batches_submitted: AtomicU64::new(0),
            ops_submitted: AtomicU64::new(0),
            bytes_submitted: AtomicU64::new(0),
            recorded_ops: Mutex::new(Vec::new()),
        }
    }

    fn recorded_ops(&self) -> Vec<(CopyPriority, CopyOp)> {
        lock(&self.recorded_ops).clone()
    }
}

impl CopyEngine for MockCopyEngine {
    unsafe fn submit_ops(&self, ops: &[CopyOp], priority: CopyPriority) -> Result<CopyTicket> {
        let mut count = 0u64;
        let mut bytes = 0u64;
        let mut log = lock(&self.recorded_ops);
        for &op in ops {
            if op.bytes == 0 {
                continue;
            }
            log.push((priority, op));
            count += 1;
            bytes = bytes.saturating_add(op.bytes as u64);
        }
        if count > 0 {
            self.batches_submitted.fetch_add(1, Ordering::Relaxed);
            self.ops_submitted.fetch_add(count, Ordering::Relaxed);
            self.bytes_submitted.fetch_add(bytes, Ordering::Relaxed);
        }
        Ok(CopyTicket::completed())
    }

    fn stats(&self) -> CopyStats {
        CopyStats {
            batches_submitted: self.batches_submitted.load(Ordering::Relaxed),
            ops_submitted: self.ops_submitted.load(Ordering::Relaxed),
            bytes_submitted: self.bytes_submitted.load(Ordering::Relaxed),
        }
    }
}

/// Complete pure-CPU [`DeviceRuntime`] backing `DeviceKind::Cpu`, `DeviceKind::Meta`, and
/// deterministic multi-backend / sticky-fault tests.
pub struct MockRuntime {
    kind: DeviceKind,
    devices: Vec<DeviceId>,
    total_memory: u64,
    granularity: usize,
    slabs: ManagedSlabPool,
    copies: MockCopyEngine,
    fault: Mutex<Option<(DeviceId, String)>>,
    reset_called: AtomicBool,
}

impl MockRuntime {
    /// Opens a pure-CPU runtime of `kind` with default simulated 192 GiB / 2 MiB device geometry.
    pub fn open(kind: DeviceKind, config: &RuntimeConfig) -> Result<Self> {
        Self::open_with_memory(
            kind,
            config,
            MOCK_DEFAULT_TOTAL_MEMORY,
            MOCK_DEFAULT_GRANULARITY,
        )
    }

    /// Opens a pure-CPU runtime with explicit simulated `total_memory` and VMM `granularity`.
    pub fn open_with_memory(
        kind: DeviceKind,
        config: &RuntimeConfig,
        total_memory: u64,
        granularity: usize,
    ) -> Result<Self> {
        let allocator = Arc::new(MockSlabAllocator {
            total_memory,
            granularity,
        });
        let slabs = ManagedSlabPool::new(allocator, config.slab_bytes);
        for &(device, target_bytes) in &config.preallocate_bytes {
            slabs.preallocate(device, target_bytes)?;
        }
        Ok(Self {
            kind,
            devices: config.devices.clone(),
            total_memory,
            granularity,
            slabs,
            copies: MockCopyEngine::new(),
            fault: Mutex::new(None),
            reset_called: AtomicBool::new(false),
        })
    }

    /// Injects a synthetic sticky fault on `device` so callers can unit-test sticky-fault exit
    /// without GPU hardware.
    pub fn inject_fault(&self, device: DeviceId, message: impl Into<String>) {
        *lock(&self.fault) = Some((device, message.into()));
    }

    /// Whether [`DeviceRuntime::reset_devices_on_exit`] has been invoked.
    pub fn was_reset(&self) -> bool {
        self.reset_called.load(Ordering::Acquire)
    }

    /// Recorded raw [`CopyOp`] submissions (for unit-test assertions).
    pub fn recorded_copy_ops(&self) -> Vec<(CopyPriority, CopyOp)> {
        self.copies.recorded_ops()
    }
}

impl DeviceRuntime for MockRuntime {
    fn kind(&self) -> DeviceKind {
        self.kind
    }

    fn devices(&self) -> &[DeviceId] {
        &self.devices
    }

    fn health(&self) -> DeviceHealth {
        match lock(&self.fault).clone() {
            Some((device, message)) => DeviceHealth::StickyFault { device, message },
            None => DeviceHealth::Healthy,
        }
    }

    fn total_memory(&self, _device: DeviceId) -> Result<u64> {
        Ok(self.total_memory)
    }

    fn granularity(&self, _device: DeviceId) -> Result<usize> {
        Ok(self.granularity)
    }

    fn slab_pool(&self) -> &dyn SlabPool {
        &self.slabs
    }

    fn copy_engine(&self) -> &dyn CopyEngine {
        &self.copies
    }

    fn shutdown(&self) -> Result<()> {
        self.slabs.clear();
        Ok(())
    }

    unsafe fn reset_devices_on_exit(&self) -> Result<Vec<DeviceId>> {
        let _ = self.shutdown();
        self.reset_called.store(true, Ordering::Release);
        Ok(self.devices.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_slab_bytes_clamps_and_aligns_to_vmm_granularity() {
        let mib = 1usize << 20;
        let gib = 1u64 << 30;

        // 8 GiB / 1536 -> clamped up to 16 MiB.
        assert_eq!(adaptive_slab_bytes(8 * gib, 2 * mib).ok(), Some(16 * mib));
        // 24 GiB / 1536 = 16 MiB -> exact 16 MiB.
        assert_eq!(adaptive_slab_bytes(24 * gib, 2 * mib).ok(), Some(16 * mib));
        // 80 GiB (H100) / 1536 = 53.3 MiB -> power-of-2 multiple of 2 MiB = 64 MiB.
        assert_eq!(adaptive_slab_bytes(80 * gib, 2 * mib).ok(), Some(64 * mib));
        // 180 GiB & 192 GiB (GB200) / 1536 = 120..128 MiB -> 128 MiB.
        assert_eq!(
            adaptive_slab_bytes(180 * gib, 2 * mib).ok(),
            Some(128 * mib)
        );
        assert_eq!(
            adaptive_slab_bytes(192 * gib, 2 * mib).ok(),
            Some(128 * mib)
        );
        // Custom 64 MiB granularity on 24 GiB -> 64 MiB (single granule).
        assert_eq!(adaptive_slab_bytes(24 * gib, 64 * mib).ok(), Some(64 * mib));
        // Zero granularity is refused.
        assert!(adaptive_slab_bytes(80 * gib, 0).is_err());
    }

    #[test]
    fn slab_pool_recycles_across_epochs_with_zero_driver_allocs_and_exact_accounting() {
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        let mib = 1usize << 20;
        let slab = 128 * mib;
        let config = RuntimeConfig {
            devices: vec![dev0, dev1],
            slab_bytes: None,
            preallocate_bytes: vec![(dev0, 4 * slab)],
        };
        let rt = MockRuntime::open(DeviceKind::Cpu, &config).ok();
        assert!(rt.is_some());
        let Some(rt) = rt else {
            return;
        };

        let pool = rt.slab_pool();
        assert_eq!(pool.slab_bytes(dev0).ok(), Some(slab));
        let cold = pool.stats(dev0);
        assert_eq!(cold.total_slabs, 4);
        assert_eq!(cold.free_slabs, 4);
        assert_eq!(cold.total_physical_bytes, (4 * slab) as u64);
        assert_eq!(cold.free_bytes, (4 * slab) as u64);
        assert_eq!(cold.driver_allocs, 4);
        assert_eq!(cold.driver_releases, 0);

        // Epoch 1 acquires 3 coarse slabs (384 MiB) from preallocated free list -> 0 new allocs.
        let mut e1_lease = match pool.acquire_slabs(EpochId(1), dev0, 3) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(e1_lease.len(), 3);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), (3 * slab) as u64);
        assert_eq!(pool.stats(dev0).driver_allocs, 4);
        assert_eq!(pool.stats(dev0).reuse_hits, 3);
        assert_eq!(pool.stats(dev0).free_bytes, slab as u64);

        // Epoch 1 shrinks 1 tail slab during cross-layout handoff; Epoch 2 immediately reuses it.
        let freed = e1_lease.split_tail(1);
        assert_eq!(freed, slab as u64);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), (2 * slab) as u64);

        let e2_lease = match pool.acquire_slabs(EpochId(2), dev0, 2) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(pool.epoch_bytes(EpochId(2), dev0), (2 * slab) as u64);
        assert_eq!(pool.stats(dev0).driver_allocs, 4);
        assert_eq!(pool.stats(dev0).driver_releases, 0);
        assert_eq!(pool.stats(dev0).free_slabs, 0);

        // Exact-size 16 MiB bucket (for smaller unsegmented state planes) works alongside coarse
        // 128 MiB slabs with zero cross-bucket contamination and zero driver allocs on reuse.
        let seg_e1 = match pool.acquire_sized(EpochId(1), dev0, 16 * mib, 2) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(
            pool.epoch_bytes(EpochId(1), dev0),
            (2 * slab + 2 * 16 * mib) as u64
        );
        drop(seg_e1);
        let allocs_before_e3 = pool.stats(dev0).driver_allocs;
        let seg_e3 = match pool.acquire_sized(EpochId(3), dev0, 16 * mib, 2) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(pool.stats(dev0).driver_allocs, allocs_before_e3);
        assert_eq!(pool.epoch_bytes(EpochId(3), dev0), (2 * 16 * mib) as u64);

        // Retiring all epoch leases returns every byte cleanly with zero `cuMemRelease`.
        drop(e1_lease);
        drop(e2_lease);
        drop(seg_e3);
        assert_eq!(pool.epoch_total_bytes(EpochId(1)), 0);
        assert_eq!(pool.epoch_total_bytes(EpochId(2)), 0);
        assert_eq!(pool.epoch_total_bytes(EpochId(3)), 0);
        let after_retire = pool.stats(dev0);
        assert_eq!(after_retire.leased_slabs, 0);
        assert_eq!(after_retire.free_bytes, after_retire.total_physical_bytes);
        assert_eq!(after_retire.driver_releases, 0);

        // Final runtime shutdown releases all resident slabs.
        assert!(rt.shutdown().is_ok());
        assert_eq!(pool.stats(dev0).driver_releases, 6);
        assert_eq!(pool.stats(dev0).total_physical_bytes, 0);
    }

    #[test]
    fn copy_engine_submits_same_device_and_cross_device_p2p_ops() {
        let rt = match MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let engine = rt.copy_engine();

        let ops = [
            CopyOp {
                src_device: DeviceId(0),
                src_ptr: 0x10_0000,
                dst_device: DeviceId(0),
                dst_ptr: 0x20_0000,
                bytes: 4096,
            },
            CopyOp {
                src_device: DeviceId(2),
                src_ptr: 0x30_0000,
                dst_device: DeviceId(0),
                dst_ptr: 0x40_0000,
                bytes: 8192,
            },
        ];
        // SAFETY: `MockRuntime` records descriptors without dereferencing device pointers.
        let mut op_ticket = match unsafe { engine.submit_ops(&ops, CopyPriority::Background) } {
            Ok(t) => t,
            Err(_) => return,
        };
        assert_eq!(op_ticket.is_complete().ok(), Some(true));
        assert!(op_ticket.wait().is_ok());

        let stats = engine.stats();
        assert_eq!(stats.batches_submitted, 1);
        assert_eq!(stats.ops_submitted, 2);
        assert_eq!(stats.bytes_submitted, 12_288);
        assert_eq!(rt.recorded_copy_ops().len(), 2);
    }

    #[test]
    fn runtime_registry_supports_pluggable_non_cuda_backends_and_sticky_faults() {
        let registry = RuntimeRegistry::with_defaults();
        assert!(registry.supports(DeviceKind::Cuda));
        assert!(registry.supports(DeviceKind::Cpu));
        assert!(registry.supports(DeviceKind::Meta));
        assert!(!registry.supports(DeviceKind::Rocm));
        assert!(!registry.supports(DeviceKind::Metal));

        let config = RuntimeConfig {
            devices: vec![DeviceId(0), DeviceId(1)],
            slab_bytes: None,
            preallocate_bytes: Vec::new(),
        };
        // Unregistered plugin slot refuses cleanly with a descriptive error.
        assert!(registry.create(DeviceKind::Rocm, &config).is_err());

        // Plugging in a custom `DeviceKind::Rocm` backend requires zero CUDA types.
        registry.register(
            DeviceKind::Rocm,
            Arc::new(|cfg| Ok(Arc::new(MockRuntime::open(DeviceKind::Rocm, cfg)?))),
        );
        assert!(registry.supports(DeviceKind::Rocm));

        let rocm = match registry.create(DeviceKind::Rocm, &config) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        assert_eq!(rocm.kind(), DeviceKind::Rocm);
        assert_eq!(rocm.devices(), &[DeviceId(0), DeviceId(1)]);
        assert_eq!(rocm.health(), DeviceHealth::Healthy);

        // Sticky fault detection transitions runtime health so the host exits cleanly for WAL
        // recovery.
        let faultable = match MockRuntime::open(DeviceKind::Metal, &config) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        assert!(faultable.health().is_healthy());
        faultable.inject_fault(DeviceId(1), "synthetic illegal address");
        assert_eq!(
            faultable.health(),
            DeviceHealth::StickyFault {
                device: DeviceId(1),
                message: "synthetic illegal address".to_owned(),
            }
        );

        // SAFETY: no active device threads in this pure-CPU unit test.
        let reset = unsafe { faultable.reset_devices_on_exit() };
        assert_eq!(reset.ok(), Some(vec![DeviceId(0), DeviceId(1)]));
        assert!(faultable.was_reset());
    }
}

//! Pluggable hardware device runtime layer (`DeviceRuntime`).
//!
//! Decouples the resident `hlse engine` host and logical epoch slots from any vendor-specific GPU
//! driver:
//!
//! - [`DeviceRuntime`] exposes vendor-neutral capabilities: device health / sticky-fault
//!   detection, [`SlabPool`], [`ModuleCache`], [`CommCache`], and [`CopyEngine`].
//! - [`RuntimeRegistry`] dispatches runtime construction by [`DeviceKind`] (`Cuda`, `Cpu`, `Meta`,
//!   with explicit registration slots for future `Rocm` and `Metal` backends).
//! - [`CudaRuntime`] implements the CUDA backend over resident primary contexts, pre-allocated VMM
//!   slabs, process-wide library caching, topology-pooled NCCL communicators, and same-context P2P
//!   copy streams.
//! - [`MockRuntime`] implements a complete pure-CPU in-memory backend backing `DeviceKind::Cpu`
//!   and `DeviceKind::Meta` as well as deterministic fault-injection and pluggability tests.

mod cuda;
mod slab;

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub use cuda::CudaRuntime;
pub use slab::{
    EpochId, MAX_SLAB_BYTES, MIN_SLAB_BYTES, ManagedSlabPool, PhysicalSlab, SLAB_HBM_DIVISOR,
    SharedArenaKey, SharedArenaView, SlabAllocator, SlabDeviceStats, SlabId, SlabLease, SlabPool,
    adaptive_slab_bytes,
};

use crate::{CopyBatch, DeviceId, Error, Library, PitchedBatch, Result, lock};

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

/// Content-addressed key for a compiled device module in [`ModuleCache`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModuleKey(pub String);

impl ModuleKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for ModuleKey {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ModuleKey {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

/// One loaded device module held in [`ModuleCache`] and shared by `Arc` across coexisting epochs.
pub struct LoadedModule {
    key: ModuleKey,
    device: DeviceId,
    inner: Arc<dyn Any + Send + Sync>,
}

impl LoadedModule {
    /// Wraps a backend-specific loaded module handle (`Library` on CUDA, mock metadata on CPU).
    pub fn new<T: Any + Send + Sync>(key: ModuleKey, device: DeviceId, inner: Arc<T>) -> Self {
        Self { key, device, inner }
    }

    pub fn key(&self) -> &ModuleKey {
        &self.key
    }

    pub const fn device(&self) -> DeviceId {
        self.device
    }

    /// Downcasts the backend-specific module handle.
    pub fn downcast_ref<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.inner.downcast_ref::<T>()
    }

    /// Convenience accessor for CUDA callers retrieving the underlying [`Library`].
    pub fn as_cuda_library(&self) -> Option<&Library> {
        self.downcast_ref::<Library>()
    }
}

impl fmt::Debug for LoadedModule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LoadedModule")
            .field("key", &self.key)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

/// Process-wide compiled module cache shared across all epoch slots in one resident host.
pub trait ModuleCache: Send + Sync {
    /// Returns an already-loaded module for `(device, key)`, if present.
    fn get(&self, device: DeviceId, key: &ModuleKey) -> Option<Arc<LoadedModule>>;

    /// Returns the cached module for `(device, key)`, loading `image` once on a miss.
    fn get_or_load(
        &self,
        device: DeviceId,
        key: &ModuleKey,
        image: &[u8],
    ) -> Result<Arc<LoadedModule>>;

    /// Number of loaded modules currently cached.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Cumulative cache hits.
    fn hits(&self) -> u64;

    /// Cumulative cache misses that loaded a new module.
    fn misses(&self) -> u64;

    /// Evicts cached modules held by no active epoch (`Arc::strong_count == 1`), returning the
    /// number of evicted entries.
    fn prune_unused(&self) -> usize;

    /// Clears every cached module (called during final runtime shutdown).
    fn clear(&self);
}

/// Topology identity of a collective communicator group pooled in [`CommCache`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CommTopology {
    /// Ordered participating devices (rank index equals position in `devices`).
    pub devices: Vec<DeviceId>,
    /// Logical collective scope (such as `"tp"`, `"ep"`, or `"pp"`).
    pub scope: String,
}

impl CommTopology {
    pub fn new(devices: Vec<DeviceId>, scope: impl Into<String>) -> Self {
        Self {
            devices,
            scope: scope.into(),
        }
    }

    pub fn size(&self) -> usize {
        self.devices.len()
    }
}

type BoxedComm = Box<dyn Any + Send>;
type CommPoolMap = BTreeMap<(CommTopology, usize), Vec<BoxedComm>>;
type CommDiscardFn = Arc<dyn Fn(BoxedComm) + Send + Sync>;
type CommClearFn = Arc<dyn Fn(BoxedComm) -> Result<()> + Send + Sync>;

struct CommPoolInner {
    pooled: Mutex<CommPoolMap>,
    hits: AtomicU64,
    discard_faulted: CommDiscardFn,
    destroy_on_clear: CommClearFn,
}

impl CommPoolInner {
    fn return_or_discard(
        &self,
        topology: CommTopology,
        rank: usize,
        comm: Box<dyn Any + Send>,
        faulted: bool,
    ) {
        if faulted {
            (self.discard_faulted)(comm);
            return;
        }
        lock(&self.pooled)
            .entry((topology, rank))
            .or_default()
            .push(comm);
    }
}

/// Reusable generic communicator pool shared by [`CudaRuntime`] and [`MockRuntime`].
pub(crate) struct PooledCommCache {
    inner: Arc<CommPoolInner>,
}

impl PooledCommCache {
    pub(crate) fn new(discard_faulted: CommDiscardFn, destroy_on_clear: CommClearFn) -> Self {
        Self {
            inner: Arc::new(CommPoolInner {
                pooled: Mutex::new(BTreeMap::new()),
                hits: AtomicU64::new(0),
                discard_faulted,
                destroy_on_clear,
            }),
        }
    }

    pub(crate) fn checkout(&self, topology: &CommTopology, rank: usize) -> Option<CommLease> {
        let comm = {
            let mut map = lock(&self.inner.pooled);
            let bucket = map.get_mut(&(topology.clone(), rank))?;
            let popped = bucket.pop();
            if bucket.is_empty() {
                map.remove(&(topology.clone(), rank));
            }
            popped?
        };
        self.inner.hits.fetch_add(1, Ordering::Relaxed);
        Some(self.wrap(topology.clone(), rank, comm))
    }

    pub(crate) fn wrap(
        &self,
        topology: CommTopology,
        rank: usize,
        comm: Box<dyn Any + Send>,
    ) -> CommLease {
        CommLease {
            topology,
            rank,
            comm: Some(comm),
            faulted: false,
            pool: Arc::clone(&self.inner),
        }
    }

    pub(crate) fn pooled_count(&self, topology: &CommTopology) -> usize {
        lock(&self.inner.pooled)
            .iter()
            .filter(|&((topo, _), _)| topo == topology)
            .map(|(_, entries)| entries.len())
            .sum()
    }

    pub(crate) fn total_pooled(&self) -> usize {
        lock(&self.inner.pooled).values().map(Vec::len).sum()
    }

    pub(crate) fn hits(&self) -> u64 {
        self.inner.hits.load(Ordering::Relaxed)
    }

    pub(crate) fn clear(&self) -> Result<()> {
        let drained: Vec<Box<dyn Any + Send>> = std::mem::take(&mut *lock(&self.inner.pooled))
            .into_values()
            .flatten()
            .collect();
        let mut first_err = Ok(());
        for comm in drained {
            if let Err(err) = (self.inner.destroy_on_clear)(comm)
                && first_err.is_ok()
            {
                first_err = Err(err);
            }
        }
        first_err
    }
}

/// Exclusive `Send` lease of one rank's collective communicator checked out from [`CommCache`].
///
/// Dropping a healthy lease returns the communicator to the cache for instant zero-init reuse by a
/// later epoch of the same [`CommTopology`]. Calling [`Self::mark_faulted`] discards/aborts the
/// communicator on drop instead of returning it to the pool.
pub struct CommLease {
    topology: CommTopology,
    rank: usize,
    comm: Option<Box<dyn Any + Send>>,
    faulted: bool,
    pool: Arc<CommPoolInner>,
}

impl CommLease {
    pub fn topology(&self) -> &CommTopology {
        &self.topology
    }

    pub const fn rank(&self) -> usize {
        self.rank
    }

    pub fn size(&self) -> usize {
        self.topology.size()
    }

    pub fn mark_faulted(&mut self) {
        self.faulted = true;
    }

    pub const fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// Borrows the underlying backend communicator (`platform::Communicator` on CUDA).
    pub fn backend_ref<T: Any + Send>(&self) -> Option<&T> {
        self.comm.as_deref()?.downcast_ref::<T>()
    }

    /// Mutably borrows the underlying backend communicator.
    pub fn backend_mut<T: Any + Send>(&mut self) -> Option<&mut T> {
        self.comm.as_deref_mut()?.downcast_mut::<T>()
    }

    /// Permanently detaches the underlying backend communicator from the cache without returning
    /// it on drop.
    pub fn into_inner<T: Any + Send>(mut self) -> Option<T> {
        let boxed = self.comm.take()?;
        boxed.downcast::<T>().ok().map(|value| *value)
    }
}

impl Drop for CommLease {
    fn drop(&mut self) {
        if let Some(comm) = self.comm.take() {
            self.pool
                .return_or_discard(self.topology.clone(), self.rank, comm, self.faulted);
        }
    }
}

impl fmt::Debug for CommLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CommLease")
            .field("topology", &self.topology)
            .field("rank", &self.rank)
            .field("faulted", &self.faulted)
            .finish_non_exhaustive()
    }
}

/// Topology-keyed communicator cache pooling healthy communicators across epochs and supporting
/// sub-topology splitting (`ncclCommSplit`).
pub trait CommCache: Send + Sync {
    /// Checks out a pooled healthy communicator for `(topology, rank)`, if one is idle.
    fn checkout(&self, topology: &CommTopology, rank: usize) -> Option<CommLease>;

    /// Wraps a newly initialized backend communicator so dropping the returned [`CommLease`]
    /// returns it to the pool.
    fn wrap(&self, topology: CommTopology, rank: usize, comm: Box<dyn Any + Send>) -> CommLease;

    /// Splits a sub-topology communicator from `parent` over `sub_ranks`, returning `Ok(None)`
    /// when `parent.rank()` does not participate in `sub_ranks`.
    fn split_from(
        &self,
        parent: &CommLease,
        sub_ranks: &[i32],
        new_topology: CommTopology,
    ) -> Result<Option<CommLease>>;

    /// Number of idle pooled rank communicators matching `topology`.
    fn pooled_count(&self, topology: &CommTopology) -> usize;

    /// Total idle pooled rank communicators across all topologies.
    fn total_pooled(&self) -> usize;

    /// Cumulative warm-checkout hits.
    fn hits(&self) -> u64;

    /// Destroys every pooled communicator (called on final runtime shutdown).
    fn clear(&self) -> Result<()>;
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
    pub pitched_submitted: u64,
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

/// Intra-process same-context device copy engine supporting contiguous lease batches, strided
/// 2D/3D pitched batches, and cross-GPU P2P copy lists.
pub trait CopyEngine: Send + Sync {
    /// Submits a lease-checked [`CopyBatch`] on `device`'s persistent `priority` copy stream.
    fn submit_batch(
        &self,
        device: DeviceId,
        batch: &CopyBatch,
        priority: CopyPriority,
    ) -> Result<CopyTicket>;

    /// Submits a lease-checked [`PitchedBatch`] on `device`'s persistent `priority` copy stream.
    fn submit_pitched(
        &self,
        device: DeviceId,
        batch: &PitchedBatch,
        priority: CopyPriority,
    ) -> Result<CopyTicket>;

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

    /// Resident physical slab pool and shared same-layout arena registry.
    fn slab_pool(&self) -> &dyn SlabPool;

    /// Process-wide loaded module cache.
    fn module_cache(&self) -> &dyn ModuleCache;

    /// Topology-keyed reusable collective communicator cache.
    fn comm_cache(&self) -> &dyn CommCache;

    /// Intra-process same-context copy engine (same-GPU batched and cross-GPU P2P).
    fn copy_engine(&self) -> &dyn CopyEngine;

    /// Releases pooled caches (comms, modules, copy streams, free slabs) when the last epoch slot
    /// retires. Non-last slots must never call this; they only drop their leases and call
    /// `slab_pool().detach_epoch(epoch)`.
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

    fn raw_handle(&self) -> Option<u64> {
        Some(self.id.0)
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

/// Metadata stored inside a [`LoadedModule`] created by [`MockRuntime`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MockLoadedImage {
    pub image_len: usize,
    pub load_seq: u64,
}

struct MockModuleCache {
    entries: Mutex<BTreeMap<(DeviceId, ModuleKey), Arc<LoadedModule>>>,
    next_seq: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl MockModuleCache {
    fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            next_seq: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }
}

impl ModuleCache for MockModuleCache {
    fn get(&self, device: DeviceId, key: &ModuleKey) -> Option<Arc<LoadedModule>> {
        let found = lock(&self.entries).get(&(device, key.clone())).cloned()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(found)
    }

    fn get_or_load(
        &self,
        device: DeviceId,
        key: &ModuleKey,
        image: &[u8],
    ) -> Result<Arc<LoadedModule>> {
        if image.is_empty() {
            return Err(Error::invalid("a module image must be non-empty"));
        }
        let mut map = lock(&self.entries);
        if let Some(existing) = map.get(&(device, key.clone())) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let loaded = Arc::new(LoadedModule::new(
            key.clone(),
            device,
            Arc::new(MockLoadedImage {
                image_len: image.len(),
                load_seq: seq,
            }),
        ));
        map.insert((device, key.clone()), Arc::clone(&loaded));
        self.misses.fetch_add(1, Ordering::Relaxed);
        Ok(loaded)
    }

    fn len(&self) -> usize {
        lock(&self.entries).len()
    }

    fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    fn prune_unused(&self) -> usize {
        let mut map = lock(&self.entries);
        let before = map.len();
        map.retain(|_, loaded| Arc::strong_count(loaded) > 1);
        before - map.len()
    }

    fn clear(&self) {
        lock(&self.entries).clear();
    }
}

/// Backend communicator value stored inside [`CommLease`] by [`MockRuntime`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MockComm {
    pub rank: usize,
    pub size: usize,
    pub split_depth: u32,
}

struct MockCommCache {
    pool: PooledCommCache,
    discarded: Arc<AtomicU64>,
}

impl MockCommCache {
    fn new() -> Self {
        let discarded = Arc::new(AtomicU64::new(0));
        let discarded_hook = Arc::clone(&discarded);
        Self {
            pool: PooledCommCache::new(
                Arc::new(move |_| {
                    discarded_hook.fetch_add(1, Ordering::Relaxed);
                }),
                Arc::new(|_| Ok(())),
            ),
            discarded,
        }
    }

    fn discarded_count(&self) -> u64 {
        self.discarded.load(Ordering::Relaxed)
    }
}

impl CommCache for MockCommCache {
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
            .backend_ref::<MockComm>()
            .ok_or_else(|| Error::invalid("parent CommLease does not hold a MockComm"))?;
        let parent_rank = i32::try_from(parent_comm.rank)
            .map_err(|_| Error::invalid("mock parent rank exceeds i32"))?;
        let Some(pos) = sub_ranks.iter().position(|&r| r == parent_rank) else {
            return Ok(None);
        };
        let child = MockComm {
            rank: pos,
            size: sub_ranks.len(),
            split_depth: parent_comm.split_depth + 1,
        };
        Ok(Some(self.pool.wrap(new_topology, pos, Box::new(child))))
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

struct MockCopyEngine {
    batches_submitted: AtomicU64,
    pitched_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    bytes_submitted: AtomicU64,
    recorded_ops: Mutex<Vec<(CopyPriority, CopyOp)>>,
}

impl MockCopyEngine {
    fn new() -> Self {
        Self {
            batches_submitted: AtomicU64::new(0),
            pitched_submitted: AtomicU64::new(0),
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
    fn submit_batch(
        &self,
        _device: DeviceId,
        batch: &CopyBatch,
        _priority: CopyPriority,
    ) -> Result<CopyTicket> {
        if batch.is_empty() {
            return Ok(CopyTicket::completed());
        }
        self.batches_submitted.fetch_add(1, Ordering::Relaxed);
        self.ops_submitted
            .fetch_add(batch.len() as u64, Ordering::Relaxed);
        Ok(CopyTicket::completed())
    }

    fn submit_pitched(
        &self,
        _device: DeviceId,
        batch: &PitchedBatch,
        _priority: CopyPriority,
    ) -> Result<CopyTicket> {
        if batch.is_empty() {
            return Ok(CopyTicket::completed());
        }
        self.pitched_submitted.fetch_add(1, Ordering::Relaxed);
        self.ops_submitted
            .fetch_add(batch.len() as u64, Ordering::Relaxed);
        Ok(CopyTicket::completed())
    }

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
            pitched_submitted: self.pitched_submitted.load(Ordering::Relaxed),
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
    modules: MockModuleCache,
    comms: MockCommCache,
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
            modules: MockModuleCache::new(),
            comms: MockCommCache::new(),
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

    /// Number of faulted communicators discarded instead of returned to the pool.
    pub fn discarded_comms(&self) -> u64 {
        self.comms.discarded_count()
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
        let comm_res = self.comms.clear();
        self.modules.clear();
        self.slabs.clear();
        comm_res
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
    use crate::{DevicePtr, DeviceRange, Lease, Pitched};

    fn test_device_lease(address: u64, bytes: usize) -> Lease {
        let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
        // SAFETY: synthetic address used only with `MockRuntime`, never dereferenced.
        unsafe { Lease::new(Arc::new(()), range) }
    }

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
        let mut e1_lease = match pool.acquire(EpochId(1), dev0, 3 * slab) {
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
        assert_eq!(pool.preallocate_sized(dev0, 16 * mib, 4).ok(), Some(4));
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
        assert_eq!(pool.stats(dev0).driver_releases, 8);
        assert_eq!(pool.stats(dev0).total_physical_bytes, 0);
    }

    #[test]
    fn shared_same_layout_arena_refcounts_by_epoch_and_evicts_on_last_detach() {
        let dev0 = DeviceId(0);
        let rt = match MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let pool = rt.slab_pool();
        let key = SharedArenaKey::new(dev0, "kv_ro", 0xABCD_1234);

        let backing = Arc::new(String::from("same-layout-kv-ro-owner"));
        let view_e1 = match pool.attach_shared_arena(EpochId(1), key.clone(), || {
            Ok(SharedArenaView::new(
                key.clone(),
                0x1000_0000,
                Some(0x2000_0000),
                64 << 20,
                Arc::clone(&backing),
            ))
        }) {
            Ok(view) => view,
            Err(_) => return,
        };
        assert_eq!(pool.shared_arena_epochs(&key), 1);

        // Second coexisting epoch shares the exact same `Arc<SharedArenaView>` with zero rebuild.
        let view_e2 = match pool.attach_shared_arena(EpochId(2), key.clone(), || {
            Err(Error::invalid("must not recreate existing shared arena"))
        }) {
            Ok(view) => view,
            Err(_) => return,
        };
        assert!(Arc::ptr_eq(&view_e1, &view_e2));
        assert_eq!(view_e2.ro_va(), 0x1000_0000);
        assert_eq!(view_e2.rw_va(), Some(0x2000_0000));
        assert_eq!(
            view_e2.owner_as::<String>().map(String::as_str),
            Some("same-layout-kv-ro-owner")
        );
        assert_eq!(pool.shared_arena_epochs(&key), 2);

        // Retiring Epoch 1 leaves Epoch 2 attached.
        pool.detach_epoch(EpochId(1));
        assert_eq!(pool.shared_arena_epochs(&key), 1);
        assert!(pool.get_shared_arena(EpochId(2), &key).is_some());

        // Retiring Epoch 2 evicts the registry entry cleanly.
        pool.detach_epoch(EpochId(2));
        assert_eq!(pool.shared_arena_epochs(&key), 0);
        drop(view_e1);
        drop(view_e2);
        assert_eq!(Arc::strong_count(&backing), 1);
    }

    #[test]
    fn module_cache_deduplicates_loads_and_prunes_unused_entries() {
        let dev0 = DeviceId(0);
        let rt = match MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let cache = rt.module_cache();
        let key_a = ModuleKey::new("digest-a");
        let key_b = ModuleKey::new("digest-b");

        let mod_a1 = match cache.get_or_load(dev0, &key_a, b"cubin-a") {
            Ok(m) => m,
            Err(_) => return,
        };
        let mod_a2 = match cache.get_or_load(dev0, &key_a, b"cubin-a") {
            Ok(m) => m,
            Err(_) => return,
        };
        assert!(Arc::ptr_eq(&mod_a1, &mod_a2));
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);

        let mod_b = match cache.get_or_load(dev0, &key_b, b"cubin-b") {
            Ok(m) => m,
            Err(_) => return,
        };
        assert_eq!(cache.len(), 2);
        drop(mod_b);

        // Pruning evicts unreferenced `key_b` while keeping `key_a` held by an active epoch.
        assert_eq!(cache.prune_unused(), 1);
        assert_eq!(cache.len(), 1);
        assert!(cache.get(dev0, &key_a).is_some());
        assert!(cache.get(dev0, &key_b).is_none());
    }

    #[test]
    fn comm_cache_reuses_topologies_splits_subgroups_and_discards_faulted() {
        let rt = match MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let comms = rt.comm_cache();
        let tp4 = CommTopology::new(
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            "tp",
        );
        let tp2 = CommTopology::new(vec![DeviceId(0), DeviceId(1)], "tp");

        // Epoch 1 wraps its TP4 rank 0 comm and splits a TP2 child comm.
        let lease_tp4 = comms.wrap(
            tp4.clone(),
            0,
            Box::new(MockComm {
                rank: 0,
                size: 4,
                split_depth: 0,
            }),
        );
        let child = match comms.split_from(&lease_tp4, &[0, 1], tp2.clone()) {
            Ok(Some(c)) => c,
            _ => return,
        };
        assert_eq!(child.rank(), 0);
        assert_eq!(child.size(), 2);
        assert_eq!(
            child.backend_ref::<MockComm>().map(|c| c.split_depth),
            Some(1)
        );

        // Dropping healthy leases parks both back into the cache.
        drop(child);
        drop(lease_tp4);
        assert_eq!(comms.pooled_count(&tp4), 1);
        assert_eq!(comms.pooled_count(&tp2), 1);

        // Epoch 3 checks out the warm TP4 comm with zero re-init.
        let mut reused = match comms.checkout(&tp4, 0) {
            Some(lease) => lease,
            None => return,
        };
        assert_eq!(comms.hits(), 1);
        assert_eq!(comms.pooled_count(&tp4), 0);

        // A faulted comm is discarded on drop rather than returned to the pool.
        reused.mark_faulted();
        drop(reused);
        assert_eq!(comms.pooled_count(&tp4), 0);
        assert_eq!(rt.discarded_comms(), 1);
    }

    #[test]
    fn copy_engine_submits_batches_pitched_and_cross_device_p2p_ops() {
        let rt = match MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let engine = rt.copy_engine();

        let mut batch = CopyBatch::new();
        assert!(
            batch
                .push(
                    test_device_lease(0x1000, 128),
                    test_device_lease(0x2000, 128)
                )
                .is_ok()
        );
        let ticket = match engine.submit_batch(DeviceId(0), &batch, CopyPriority::Background) {
            Ok(t) => t,
            Err(_) => return,
        };
        assert!(ticket.wait().is_ok());

        let mut pitched = PitchedBatch::new();
        assert!(
            pitched
                .push(Pitched {
                    destination: test_device_lease(0x3000, 64),
                    destination_pitch: 16,
                    destination_layer: 2,
                    source: test_device_lease(0x4000, 64),
                    source_pitch: 16,
                    source_layer: 2,
                    width: 16,
                    height: 2,
                    depth: 2,
                })
                .is_ok()
        );
        let p_ticket = match engine.submit_pitched(DeviceId(0), &pitched, CopyPriority::Critical) {
            Ok(t) => t,
            Err(_) => return,
        };
        assert!(p_ticket.wait().is_ok());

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
        assert_eq!(stats.batches_submitted, 2);
        assert_eq!(stats.pitched_submitted, 1);
        assert_eq!(stats.ops_submitted, 4);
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

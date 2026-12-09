//! Hardware device runtime layer (`DeviceRuntime`).
//!
//! Decouples the resident `hlse engine` host and logical epoch slots from backend initialization:
//!
//! - [`DeviceRuntime`] exposes device health / sticky-fault detection, [`SlabPool`], and
//!   [`CopyEngine`].
//! - [`open_runtime`] constructs a [`DeviceRuntime`] directly for [`DeviceKind`] (`Cuda`, `Cpu`,
//!   `Meta`).
//! - [`CudaRuntime`] implements the CUDA backend over resident primary contexts, pre-allocated VMM
//!   slabs, and same-context P2P copy streams.
//! - [`MockRuntime`] implements a pure-CPU in-memory backend backing `DeviceKind::Cpu` /
//!   `DeviceKind::Meta` (without recording unbounded copy logs) and deterministic unit tests.

mod cuda;
mod slab;

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub use cuda::CudaRuntime;
pub use slab::{
    EpochId, MAX_SLAB_BYTES, MIN_SLAB_BYTES, PhysicalSlab, SLAB_HBM_DIVISOR, SlabDeviceStats,
    SlabLease, SlabPool, adaptive_slab_bytes,
};

use crate::{DeviceId, Error, Point, PrimaryContext, Result, lock};

/// Hardware execution backend family selected by [`open_runtime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceKind {
    Cuda,
    Cpu,
    Meta,
}

impl DeviceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
            Self::Meta => "meta",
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

/// Maximum coalesced operations submitted per background copy chunk before yielding back to
/// [`crate::driver_gate::enter_background`] so live serving collective submissions retain strict
/// priority without blind sleeping.
pub const MAX_BACKGROUND_CHUNK_OPS: usize = 64;

/// Maximum bytes submitted per background copy chunk (`64 MiB`), bounding peak background DMA
/// occupancy on NVLink/HBM during concurrent decode.
pub const MAX_BACKGROUND_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// One device-to-device (same-GPU or cross-GPU P2P) linear or 2D strided copy descriptor for
/// [`CopyEngine::submit_ops`].
///
/// Row `r` (`0..rows`) copies `row_bytes` bytes from `src_ptr + r * src_pitch` on `src_device`
/// to `dst_ptr + r * dst_pitch` on `dst_device`. Contiguous 1D transfers have `rows == 1` and
/// `src_pitch == dst_pitch == row_bytes` (constructed via [`CopyOp::linear`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub src_device: DeviceId,
    pub src_ptr: u64,
    pub dst_device: DeviceId,
    pub dst_ptr: u64,
    pub row_bytes: usize,
    pub rows: usize,
    pub src_pitch: usize,
    pub dst_pitch: usize,
}

impl CopyOp {
    /// Constructs a contiguous 1D device-to-device copy of `bytes` bytes.
    #[must_use]
    pub const fn linear(
        src_device: DeviceId,
        src_ptr: u64,
        dst_device: DeviceId,
        dst_ptr: u64,
        bytes: usize,
    ) -> Self {
        Self {
            src_device,
            src_ptr,
            dst_device,
            dst_ptr,
            row_bytes: bytes,
            rows: if bytes == 0 { 0 } else { 1 },
            src_pitch: bytes,
            dst_pitch: bytes,
        }
    }

    /// Total bytes transferred by this copy (`row_bytes * rows`).
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.row_bytes.saturating_mul(self.rows)
    }

    /// Returns `true` when this copy transfers a single contiguous byte range.
    #[must_use]
    pub const fn is_linear(&self) -> bool {
        self.rows <= 1 || (self.src_pitch == self.row_bytes && self.dst_pitch == self.row_bytes)
    }

    /// Validates row/pitch geometry so strided copies never read or write overlapping rows.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.row_bytes == 0 || self.rows == 0 {
            return Ok(());
        }
        if self.rows > 1 && (self.src_pitch < self.row_bytes || self.dst_pitch < self.row_bytes) {
            return Err(Error::invalid(format!(
                "strided CopyOp row_bytes {} exceeds pitches (src={}, dst={})",
                self.row_bytes, self.src_pitch, self.dst_pitch
            )));
        }
        Ok(())
    }

    /// Normalizes a valid non-empty op into canonical contiguous-1D or 2D-strided form.
    #[must_use]
    pub const fn normalized(self) -> Self {
        if self.row_bytes == 0 || self.rows == 0 {
            return Self::linear(
                self.src_device,
                self.src_ptr,
                self.dst_device,
                self.dst_ptr,
                0,
            );
        }
        if self.rows == 1 {
            return Self::linear(
                self.src_device,
                self.src_ptr,
                self.dst_device,
                self.dst_ptr,
                self.row_bytes,
            );
        }
        if self.src_pitch == self.row_bytes
            && self.dst_pitch == self.row_bytes
            && let Some(total) = self.row_bytes.checked_mul(self.rows)
        {
            return Self::linear(
                self.src_device,
                self.src_ptr,
                self.dst_device,
                self.dst_ptr,
                total,
            );
        }
        self
    }
}

/// Normalizes and coalesces non-empty [`CopyOp`]s: tightly-packed 2D ops collapse to 1D, adjacent
/// contiguous 1D ops between the same `(src_device, dst_device)` merge into a single transfer, and
/// adjacent identical-stride 2D ops merge along `rows`.
///
/// Safe because [`CopyEngine::submit_ops`] guarantees all destinations in one submission are
/// disjoint and non-conflicting with sources.
pub(crate) fn coalesce_copy_ops(ops: &[CopyOp]) -> Result<Vec<CopyOp>> {
    let mut active: Vec<CopyOp> = Vec::with_capacity(ops.len());
    for &op in ops {
        op.validate()?;
        let norm = op.normalized();
        if norm.row_bytes == 0 || norm.rows == 0 {
            continue;
        }
        active.push(norm);
    }
    if active.len() <= 1 {
        return Ok(active);
    }

    // Group linear ops first (by device pair, dst_ptr, src_ptr) and strided ops by identical
    // `(row_bytes, src_pitch, dst_pitch)` so adjacent row runs coalesce in one linear pass.
    active.sort_unstable_by_key(|op| {
        let linear = op.is_linear();
        let stride_key = if linear {
            (0usize, 0usize, 0usize)
        } else {
            (op.row_bytes, op.src_pitch, op.dst_pitch)
        };
        (
            op.dst_device,
            op.src_device,
            !linear,
            stride_key,
            op.dst_ptr,
            op.src_ptr,
        )
    });

    let mut merged: Vec<CopyOp> = Vec::with_capacity(active.len());
    for next in active {
        if let Some(prev) = merged.last_mut()
            && prev.dst_device == next.dst_device
            && prev.src_device == next.src_device
        {
            if prev.is_linear() && next.is_linear() {
                let prev_bytes = prev.total_bytes();
                let next_bytes = next.total_bytes();
                let contiguous = prev
                    .src_ptr
                    .checked_add(prev_bytes as u64)
                    .is_some_and(|end| end == next.src_ptr)
                    && prev
                        .dst_ptr
                        .checked_add(prev_bytes as u64)
                        .is_some_and(|end| end == next.dst_ptr);
                if contiguous && let Some(combined) = prev_bytes.checked_add(next_bytes) {
                    *prev = CopyOp::linear(
                        prev.src_device,
                        prev.src_ptr,
                        prev.dst_device,
                        prev.dst_ptr,
                        combined,
                    );
                    continue;
                }
            } else if !prev.is_linear()
                && !next.is_linear()
                && prev.row_bytes == next.row_bytes
                && prev.src_pitch == next.src_pitch
                && prev.dst_pitch == next.dst_pitch
            {
                let src_step = (prev.rows as u64).checked_mul(prev.src_pitch as u64);
                let dst_step = (prev.rows as u64).checked_mul(prev.dst_pitch as u64);
                let adjacent = src_step
                    .and_then(|s| prev.src_ptr.checked_add(s))
                    .is_some_and(|end| end == next.src_ptr)
                    && dst_step
                        .and_then(|d| prev.dst_ptr.checked_add(d))
                        .is_some_and(|end| end == next.dst_ptr);
                if adjacent && let Some(rows) = prev.rows.checked_add(next.rows) {
                    prev.rows = rows;
                    continue;
                }
            }
        }
        merged.push(next);
    }
    Ok(merged)
}

/// Partitions coalesced [`CopyOp`]s into chunks bounded by `(max_ops, max_bytes)` for
/// [`CopyPriority::Background`] submission, splitting individual oversized 1D or 2D ops along
/// byte/row boundaries so no single background chunk saturates NVLink/HBM ahead of live decode.
pub(crate) fn chunk_background_ops(
    ops: Vec<CopyOp>,
    max_ops: usize,
    max_bytes: usize,
) -> Vec<Vec<CopyOp>> {
    let max_ops = max_ops.max(1);
    let max_bytes = max_bytes.max(1);
    let mut chunks: Vec<Vec<CopyOp>> = Vec::new();
    let mut cur: Vec<CopyOp> = Vec::new();
    let mut cur_bytes: usize = 0;

    let flush = |chunks: &mut Vec<Vec<CopyOp>>, cur: &mut Vec<CopyOp>, cur_bytes: &mut usize| {
        if !cur.is_empty() {
            chunks.push(std::mem::take(cur));
            *cur_bytes = 0;
        }
    };

    for op in ops {
        let total = op.total_bytes();
        if total == 0 {
            continue;
        }
        if total <= max_bytes {
            if !cur.is_empty()
                && (cur.len() >= max_ops || cur_bytes.saturating_add(total) > max_bytes)
            {
                flush(&mut chunks, &mut cur, &mut cur_bytes);
            }
            cur.push(op);
            cur_bytes = cur_bytes.saturating_add(total);
        } else if op.is_linear() {
            flush(&mut chunks, &mut cur, &mut cur_bytes);
            let mut done = 0usize;
            while done < total {
                let take = (total - done).min(max_bytes);
                chunks.push(vec![CopyOp::linear(
                    op.src_device,
                    op.src_ptr + done as u64,
                    op.dst_device,
                    op.dst_ptr + done as u64,
                    take,
                )]);
                done += take;
            }
        } else {
            flush(&mut chunks, &mut cur, &mut cur_bytes);
            let rows_per_slab = (max_bytes / op.row_bytes).max(1);
            let mut row = 0usize;
            while row < op.rows {
                let take = (op.rows - row).min(rows_per_slab);
                chunks.push(vec![
                    CopyOp {
                        src_device: op.src_device,
                        src_ptr: op.src_ptr + (row as u64) * (op.src_pitch as u64),
                        dst_device: op.dst_device,
                        dst_ptr: op.dst_ptr + (row as u64) * (op.dst_pitch as u64),
                        row_bytes: op.row_bytes,
                        rows: take,
                        src_pitch: op.src_pitch,
                        dst_pitch: op.dst_pitch,
                    }
                    .normalized(),
                ]);
                row += take;
            }
        }
    }
    flush(&mut chunks, &mut cur, &mut cur_bytes);
    chunks
}

/// Cumulative counters recorded by a [`CopyEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyStats {
    pub batches_submitted: u64,
    pub ops_submitted: u64,
    pub strided_ops_submitted: u64,
    pub background_chunks: u64,
    pub bytes_submitted: u64,
}

/// Asynchronous completion handle returned by [`CopyEngine`].
pub struct CopyTicket {
    points: Vec<Point>,
}

impl CopyTicket {
    /// An already-completed ticket (used for empty batches and synchronous CPU/mock engines).
    #[must_use]
    pub fn completed() -> Self {
        Self { points: Vec::new() }
    }

    pub(crate) fn from_points(points: Vec<Point>) -> Self {
        Self { points }
    }

    /// Blocks until every copy associated with this ticket has completed on its device stream(s).
    ///
    /// Drains all remaining stream points even if an earlier point returns an error so callers do
    /// not tear down buffers still referenced by peer streams.
    pub fn wait(mut self) -> Result<()> {
        let mut first_err = None;
        for point in std::mem::take(&mut self.points) {
            if let Err(err) = point.wait()
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Non-blocking completion check; returns `Ok(true)` once every copy has finished.
    pub fn is_complete(&mut self) -> Result<bool> {
        if self.points.is_empty() {
            return Ok(true);
        }
        let mut unpassed = Vec::new();
        let mut iter = std::mem::take(&mut self.points).into_iter();
        while let Some(point) = iter.next() {
            match point.poll() {
                Ok(Ok(_observed)) => {}
                Ok(Err(pending)) => unpassed.push(pending),
                Err(err) => {
                    unpassed.extend(iter);
                    self.points = unpassed;
                    return Err(err);
                }
            }
        }
        let done = unpassed.is_empty();
        self.points = unpassed;
        Ok(done)
    }
}

impl fmt::Debug for CopyTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopyTicket")
            .field("pending", &!self.points.is_empty())
            .finish()
    }
}

enum CopyBackend {
    Cuda(cuda::CudaCopyBackend),
    Simulated {
        /// Only enabled for direct unit-test `MockRuntime::open` instances; disabled for
        /// production `open_runtime(Cpu | Meta)` so submitted copy descriptors never leak
        /// unboundedly.
        record_ops: bool,
        recorded_ops: Mutex<Vec<(CopyPriority, CopyOp)>>,
    },
}

/// Intra-process same-context device copy engine supporting same-GPU batched and cross-GPU P2P
/// copy lists.
pub struct CopyEngine {
    backend: CopyBackend,
    batches_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    strided_ops_submitted: AtomicU64,
    background_chunks: AtomicU64,
    bytes_submitted: AtomicU64,
}

impl CopyEngine {
    pub(crate) fn cuda(contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>) -> Self {
        Self::new(CopyBackend::Cuda(cuda::CudaCopyBackend::new(contexts)))
    }

    pub(crate) fn simulated(record_ops: bool) -> Self {
        Self::new(CopyBackend::Simulated {
            record_ops,
            recorded_ops: Mutex::new(Vec::new()),
        })
    }

    fn new(backend: CopyBackend) -> Self {
        Self {
            backend,
            batches_submitted: AtomicU64::new(0),
            ops_submitted: AtomicU64::new(0),
            strided_ops_submitted: AtomicU64::new(0),
            background_chunks: AtomicU64::new(0),
            bytes_submitted: AtomicU64::new(0),
        }
    }

    /// Submits raw same-device and cross-device P2P [`CopyOp`]s concurrently across each
    /// destination device's persistent `priority` copy stream, returning one [`CopyTicket`] that
    /// completes once every destination stream finishes.
    ///
    /// # Safety
    ///
    /// Every `[op.src_ptr, op.src_ptr + op.bytes)` on `op.src_device` and
    /// `[op.dst_ptr, op.dst_ptr + op.bytes)` on `op.dst_device` must remain validly mapped and
    /// free of conflicting concurrent writes until the returned [`CopyTicket`] completes.
    pub unsafe fn submit_ops(&self, ops: &[CopyOp], priority: CopyPriority) -> Result<CopyTicket> {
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
        let mut total_ops = 0u64;
        let mut total_strided = 0u64;
        let mut total_bytes = 0u64;
        for chunk in &chunks {
            for op in chunk {
                total_ops += 1;
                if !op.is_linear() {
                    total_strided += 1;
                }
                total_bytes = total_bytes.saturating_add(op.total_bytes() as u64);
            }
        }

        let ticket = match &self.backend {
            CopyBackend::Cuda(cuda) => {
                // SAFETY: forwarded from `CopyEngine::submit_ops` caller contract.
                unsafe { cuda.submit_chunks(&chunks, priority)? }
            }
            CopyBackend::Simulated {
                record_ops,
                recorded_ops,
            } => {
                for chunk in chunks {
                    let _bg = (priority == CopyPriority::Background)
                        .then(|| crate::driver_gate::enter_background("runtime_bg_copy"));
                    if *record_ops {
                        let mut log = lock(recorded_ops);
                        for op in chunk {
                            log.push((priority, op));
                        }
                    }
                }
                CopyTicket::completed()
            }
        };

        if total_ops > 0 {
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
        }
        Ok(ticket)
    }

    /// Cumulative copy submission counters.
    pub fn stats(&self) -> CopyStats {
        CopyStats {
            batches_submitted: self.batches_submitted.load(Ordering::Relaxed),
            ops_submitted: self.ops_submitted.load(Ordering::Relaxed),
            strided_ops_submitted: self.strided_ops_submitted.load(Ordering::Relaxed),
            background_chunks: self.background_chunks.load(Ordering::Relaxed),
            bytes_submitted: self.bytes_submitted.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn clear(&self) {
        if let CopyBackend::Cuda(cuda) = &self.backend {
            cuda.clear();
        }
    }

    fn recorded_ops(&self) -> Vec<(CopyPriority, CopyOp)> {
        match &self.backend {
            CopyBackend::Cuda(_) => Vec::new(),
            CopyBackend::Simulated { recorded_ops, .. } => lock(recorded_ops).clone(),
        }
    }
}

/// Configuration passed to [`open_runtime`] / [`CudaRuntime::open`].
#[derive(Clone, Debug, Default)]
pub struct RuntimeConfig {
    /// Physical devices managed by this resident runtime.
    pub devices: Vec<DeviceId>,
    /// Optional fixed coarse slab size override; `None` computes [`adaptive_slab_bytes`].
    pub slab_bytes: Option<usize>,
    /// Optional per-device cold-start preallocation byte targets.
    pub preallocate_bytes: Vec<(DeviceId, usize)>,
}

/// Hardware device runtime owned once per resident `hlse engine` process.
pub trait DeviceRuntime: Send + Sync {
    /// Backend kind (`Cuda`, `Cpu`, `Meta`).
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
    fn slab_pool(&self) -> &SlabPool;

    /// Intra-process same-context copy engine (same-GPU batched and cross-GPU P2P).
    fn copy_engine(&self) -> &CopyEngine;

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

/// Opens a [`DeviceRuntime`] for `kind` using `config`.
///
/// `DeviceKind::Cpu` and `DeviceKind::Meta` open a non-recording host stub so production CPU/Meta
/// processes never accumulate unbounded copy logs in memory.
pub fn open_runtime(kind: DeviceKind, config: &RuntimeConfig) -> Result<Arc<dyn DeviceRuntime>> {
    match kind {
        DeviceKind::Cuda => Ok(Arc::new(CudaRuntime::open(config)?)),
        DeviceKind::Cpu | DeviceKind::Meta => Ok(Arc::new(MockRuntime::open_host(kind, config)?)),
    }
}

// ---------------------------------------------------------------------------
// Pure-CPU in-memory runtime (`MockRuntime`, backing `Cpu` / `Meta` and tests)
// ---------------------------------------------------------------------------

/// Default simulated HBM capacity per device for [`MockRuntime`] (192 GiB, matching GB200).
const MOCK_DEFAULT_TOTAL_MEMORY: u64 = 192u64 << 30;

/// Default simulated VMM granularity for [`MockRuntime`] (2 MiB).
const MOCK_DEFAULT_GRANULARITY: usize = 2 << 20;

/// Pure-CPU [`DeviceRuntime`] backing `DeviceKind::Cpu`, `DeviceKind::Meta`, and deterministic
/// sticky-fault unit tests.
pub struct MockRuntime {
    kind: DeviceKind,
    devices: Vec<DeviceId>,
    total_memory: u64,
    granularity: usize,
    slabs: SlabPool,
    copies: CopyEngine,
    fault: Mutex<Option<(DeviceId, String)>>,
    reset_called: AtomicBool,
}

impl MockRuntime {
    /// Opens a recording pure-CPU runtime of `kind` for unit tests (192 GiB / 2 MiB simulated
    /// device capacity).
    pub fn open(kind: DeviceKind, config: &RuntimeConfig) -> Result<Self> {
        Self::open_inner(kind, config, true)
    }

    /// Opens a non-recording pure-CPU host stub for production `DeviceKind::Cpu` / `Meta` paths so
    /// copy submissions never accumulate in memory.
    fn open_host(kind: DeviceKind, config: &RuntimeConfig) -> Result<Self> {
        Self::open_inner(kind, config, false)
    }

    fn open_inner(kind: DeviceKind, config: &RuntimeConfig, record_ops: bool) -> Result<Self> {
        let total_memory = MOCK_DEFAULT_TOTAL_MEMORY;
        let granularity = MOCK_DEFAULT_GRANULARITY;
        let slabs = SlabPool::simulated(total_memory, granularity, config.slab_bytes);
        for &(device, target_bytes) in &config.preallocate_bytes {
            slabs.preallocate(device, target_bytes)?;
        }
        Ok(Self {
            kind,
            devices: config.devices.clone(),
            total_memory,
            granularity,
            slabs,
            copies: CopyEngine::simulated(record_ops),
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

    fn slab_pool(&self) -> &SlabPool {
        &self.slabs
    }

    fn copy_engine(&self) -> &CopyEngine {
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
        let e1_lease = match pool.acquire_slabs(EpochId(1), dev0, 3) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(e1_lease.len(), 3);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), (3 * slab) as u64);
        assert_eq!(pool.stats(dev0).driver_allocs, 4);
        assert_eq!(pool.stats(dev0).reuse_hits, 3);
        assert_eq!(pool.stats(dev0).free_bytes, slab as u64);

        // Epoch 1 releases its lease; Epoch 2 immediately reuses slabs with zero driver allocs.
        drop(e1_lease);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), 0);

        let e2_lease = match pool.acquire_slabs(EpochId(2), dev0, 4) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(pool.epoch_bytes(EpochId(2), dev0), (4 * slab) as u64);
        assert_eq!(pool.stats(dev0).driver_allocs, 4);
        assert_eq!(pool.stats(dev0).driver_releases, 0);
        assert_eq!(pool.stats(dev0).free_slabs, 0);

        // Exact-size 16 MiB bucket (for smaller unsegmented state planes) works alongside coarse
        // 128 MiB slabs with zero cross-bucket contamination and zero driver allocs on reuse.
        let seg_e1 = match pool.acquire_sized(EpochId(1), dev0, 16 * mib, 2) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), (2 * 16 * mib) as u64);
        drop(seg_e1);
        let allocs_before_e3 = pool.stats(dev0).driver_allocs;
        let seg_e3 = match pool.acquire_sized(EpochId(3), dev0, 16 * mib, 2) {
            Ok(lease) => lease,
            Err(_) => return,
        };
        assert_eq!(pool.stats(dev0).driver_allocs, allocs_before_e3);
        assert_eq!(pool.epoch_bytes(EpochId(3), dev0), (2 * 16 * mib) as u64);

        // Retiring all epoch leases returns every byte cleanly with zero `cuMemRelease`.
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
            CopyOp::linear(DeviceId(0), 0x10_0000, DeviceId(0), 0x20_0000, 4096),
            CopyOp::linear(DeviceId(2), 0x30_0000, DeviceId(0), 0x40_0000, 8192),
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
        assert_eq!(stats.strided_ops_submitted, 0);
        assert_eq!(stats.background_chunks, 1);
        assert_eq!(stats.bytes_submitted, 12_288);
        assert_eq!(rt.recorded_copy_ops().len(), 2);
    }

    #[test]
    fn copy_engine_coalesces_linear_and_strided_ops_and_chunks_background_with_driver_gate() {
        // Verify contiguous 1D merging, tightly-packed 2D collapse, and adjacent identical-stride
        // 2D merging.
        let raw = [
            CopyOp::linear(DeviceId(1), 0x1000, DeviceId(0), 0x2000, 512),
            CopyOp::linear(DeviceId(1), 0x1200, DeviceId(0), 0x2200, 1024),
            // Tightly packed 2D collapses to contiguous 1D and merges with the preceding run!
            CopyOp {
                src_device: DeviceId(1),
                src_ptr: 0x1600,
                dst_device: DeviceId(0),
                dst_ptr: 0x2600,
                row_bytes: 256,
                rows: 4,
                src_pitch: 256,
                dst_pitch: 256,
            }
            .normalized(),
            // Two adjacent 2D strided ops with matching pitches merge along `rows`.
            CopyOp {
                src_device: DeviceId(1),
                src_ptr: 0x8000,
                dst_device: DeviceId(0),
                dst_ptr: 0x9000,
                row_bytes: 128,
                rows: 3,
                src_pitch: 512,
                dst_pitch: 256,
            }
            .normalized(),
            CopyOp {
                src_device: DeviceId(1),
                src_ptr: 0x8000 + 3 * 512,
                dst_device: DeviceId(0),
                dst_ptr: 0x9000 + 3 * 256,
                row_bytes: 128,
                rows: 5,
                src_pitch: 512,
                dst_pitch: 256,
            }
            .normalized(),
        ];
        let coalesced = coalesce_copy_ops(&raw).expect("valid ops coalesce");
        assert_eq!(coalesced.len(), 2);
        assert_eq!(
            coalesced[0],
            CopyOp::linear(DeviceId(1), 0x1000, DeviceId(0), 0x2000, 2560)
        );
        assert_eq!(
            coalesced[1],
            CopyOp {
                src_device: DeviceId(1),
                src_ptr: 0x8000,
                dst_device: DeviceId(0),
                dst_ptr: 0x9000,
                row_bytes: 128,
                rows: 8,
                src_pitch: 512,
                dst_pitch: 256,
            }
            .normalized()
        );

        // Verify invalid overlapping pitch is rejected.
        let invalid = [CopyOp {
            src_device: DeviceId(0),
            src_ptr: 0x1000,
            dst_device: DeviceId(0),
            dst_ptr: 0x2000,
            row_bytes: 256,
            rows: 2,
            src_pitch: 128,
            dst_pitch: 256,
        }];
        assert!(coalesce_copy_ops(&invalid).is_err());

        // Verify background chunking splits an oversized 2D op along row boundaries cleanly.
        let giant_2d = vec![
            CopyOp {
                src_device: DeviceId(1),
                src_ptr: 0x10_0000,
                dst_device: DeviceId(0),
                dst_ptr: 0x20_0000,
                row_bytes: 1024,
                rows: 10,
                src_pitch: 4096,
                dst_pitch: 2048,
            }
            .normalized(),
        ];
        let chunks = chunk_background_ops(giant_2d, 64, 3072);
        assert_eq!(chunks.len(), 4, "10 rows at 3 rows/slab => 3+3+3+1");
        assert_eq!(chunks[0][0].rows, 3);
        assert_eq!(chunks[1][0].src_ptr, 0x10_0000 + 3 * 4096);
        assert_eq!(chunks[1][0].dst_ptr, 0x20_0000 + 3 * 2048);
        assert_eq!(chunks[3][0].rows, 1);

        // Verify serving collective submission preempts `CopyPriority::Background` via
        // `driver_gate::enter_background()` without busy waiting or sleeping.
        let rt = MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()).expect("open mock");
        let rt = Arc::new(rt);
        crate::driver_gate::enter_collective_submit();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let rt_bg = Arc::clone(&rt);
        let bg_handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            let bg_ops = [CopyOp {
                src_device: DeviceId(1),
                src_ptr: 0x1_0000,
                dst_device: DeviceId(0),
                dst_ptr: 0x2_0000,
                row_bytes: 1024,
                rows: 4,
                src_pitch: 2048,
                dst_pitch: 2048,
            }
            .normalized()];
            // SAFETY: `MockRuntime` records descriptors without touching device memory.
            let ticket = unsafe {
                rt_bg
                    .copy_engine()
                    .submit_ops(&bg_ops, CopyPriority::Background)
            }
            .expect("background submit");
            ticket.wait().expect("wait");
            let _ = done_tx.send(());
        });
        started_rx.recv().expect("bg thread started");
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(30))
                .is_err(),
            "Background CopyEngine chunk must defer while a serving collective submit is active"
        );
        crate::driver_gate::exit_collective_submit();
        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("background submit completes once serving collective exits");
        bg_handle.join().expect("join bg thread");
        let stats = rt.copy_engine().stats();
        assert_eq!(stats.strided_ops_submitted, 1);
        assert_eq!(stats.background_chunks, 1);
        assert_eq!(stats.bytes_submitted, 4096);
    }

    #[test]
    fn open_runtime_dispatches_host_stubs_without_unbounded_copy_log_and_supports_faults() {
        let config = RuntimeConfig {
            devices: vec![DeviceId(0), DeviceId(1)],
            slab_bytes: None,
            preallocate_bytes: Vec::new(),
        };
        // Production `Cpu` / `Meta` host stubs do not retain submitted copy descriptors in memory.
        let host_stub = MockRuntime::open_host(DeviceKind::Cpu, &config).expect("open host stub");
        let op = [CopyOp::linear(
            DeviceId(0),
            0x1000,
            DeviceId(0),
            0x2000,
            4096,
        )];
        // SAFETY: host stub does not dereference device pointers.
        let ticket = unsafe {
            host_stub
                .copy_engine()
                .submit_ops(&op, CopyPriority::Critical)
        }
        .expect("submit");
        assert!(ticket.wait().is_ok());
        assert_eq!(host_stub.copy_engine().stats().ops_submitted, 1);
        assert!(
            host_stub.recorded_copy_ops().is_empty(),
            "production host stub must not retain unbounded copy logs"
        );

        let meta = open_runtime(DeviceKind::Meta, &config).expect("open meta runtime");
        assert_eq!(meta.kind(), DeviceKind::Meta);
        assert_eq!(meta.devices(), &[DeviceId(0), DeviceId(1)]);
        assert_eq!(meta.health(), DeviceHealth::Healthy);
        assert!("rocm".parse::<DeviceKind>().is_err());

        // Sticky fault detection transitions runtime health so the host exits cleanly for WAL
        // recovery.
        let faultable = MockRuntime::open(DeviceKind::Cpu, &config).expect("open mock");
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

    #[test]
    fn slab_pool_drops_stale_leases_after_clear_and_prevents_concurrent_prealloc_overcommit() {
        let dev0 = DeviceId(0);
        let mib = 1usize << 20;
        let slab = 128 * mib;
        let rt = MockRuntime::open(DeviceKind::Cpu, &RuntimeConfig::default()).expect("open mock");
        let pool = rt.slab_pool();

        // Acquire a lease, then clear the pool while the lease is still in flight.
        let lease = pool
            .acquire_slabs(EpochId(1), dev0, 2)
            .expect("acquire slabs");
        assert_eq!(pool.stats(dev0).total_slabs, 2);
        pool.clear();
        assert_eq!(pool.stats(dev0).free_slabs, 0);
        assert_eq!(pool.stats(dev0).total_slabs, 2);

        // Dropping the pre-clear lease must release its slabs directly rather than re-populating
        // `bucket.free`, and account them in `driver_releases`.
        drop(lease);
        let after = pool.stats(dev0);
        assert_eq!(after.free_slabs, 0);
        assert_eq!(after.total_slabs, 0);
        assert_eq!(after.driver_releases, 2);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), 0);

        // Concurrent `preallocate` calls targeting the same bucket must never double-allocate.
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let rt = Arc::new(rt);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let rt = Arc::clone(&rt);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                rt.slab_pool()
                    .preallocate(dev0, 6 * slab)
                    .expect("concurrent preallocate")
            }));
        }
        let created_total: usize = handles
            .into_iter()
            .map(|h| h.join().expect("join thread"))
            .sum();
        assert_eq!(created_total, 6);
        let stats = rt.slab_pool().stats(dev0);
        assert_eq!(stats.total_slabs, 6);
        assert_eq!(stats.free_slabs, 6);
    }
}

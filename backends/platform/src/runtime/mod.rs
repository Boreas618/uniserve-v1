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
pub use slab::{EpochId, PhysicalSlab, SlabDeviceStats, SlabLease, SlabPool, align_slab_bytes};

use crate::Background;
use crate::memory::copy::COPY_BATCH_CAPACITY;
use crate::memory::lease::{Access, Event, Pending};
use crate::{DeviceId, Error, Pitched, PrimaryContext, Result, lock};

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

/// Recorded simulated copy tuple for unit-test assertions:
/// `(priority, src_device, src_addr, dst_device, dst_addr, width, height, src_pitch, dst_pitch)`.
pub type RecordedCopy = (
    CopyPriority,
    DeviceId,
    u64,
    DeviceId,
    u64,
    usize,
    usize,
    usize,
    usize,
);

/// Normalizes and coalesces non-empty [`Pitched`] copies: tightly packed 2D (`depth == 1`) copies
/// collapse to contiguous 1D, adjacent contiguous 1D copies between the same `(src_device,
/// dst_device)` sharing backing owners merge into a single transfer, and adjacent identical-stride
/// 2D copies sharing backing owners merge along `height`.
///
/// Safe because [`CopyEngine::submit`] guarantees all destinations in one submission are disjoint
/// and non-conflicting with sources, and every merged [`Lease`] spans only the union of the
/// original leases from the exact same owner.
pub(crate) fn coalesce_pitched<A: Access>(
    ops: &[(DeviceId, DeviceId, Pitched<A>)],
) -> Result<Vec<(DeviceId, DeviceId, Pitched<A>)>> {
    let mut active: Vec<(DeviceId, DeviceId, Pitched<A>)> = Vec::with_capacity(ops.len());
    for (src_device, dst_device, op) in ops {
        op.validate()?;
        if !op.between_devices() {
            return Err(Error::invalid(
                "CopyEngine only accepts device-to-device Pitched leases",
            ));
        }
        let norm = op.clone().normalized();
        if norm.total_bytes() == 0 {
            continue;
        }
        active.push((*src_device, *dst_device, norm));
    }
    if active.len() <= 1 {
        return Ok(active);
    }

    // Group linear ops first (by device pair, dst address, src address) and strided ops by
    // identical `(depth, width, source_pitch, destination_pitch)` so adjacent runs coalesce in one
    // linear pass.
    active.sort_unstable_by_key(|(src_dev, dst_dev, op)| {
        let linear = op.is_linear();
        let stride_key = if linear {
            (0usize, 0usize, 0usize, 0usize)
        } else {
            (op.depth, op.width, op.source_pitch, op.destination_pitch)
        };
        (
            *dst_dev,
            *src_dev,
            !linear,
            stride_key,
            op.dst_address(),
            op.src_address(),
        )
    });

    let mut merged: Vec<(DeviceId, DeviceId, Pitched<A>)> = Vec::with_capacity(active.len());
    // Per-run `AddressSpace` bounds for `merged.last()`, valid for the duration of this pass
    // because the leases in `merged` pin their backing owners and prevent unmap/rebind.
    let mut prev_src_region: crate::memory::lease::CachedRegionBounds = None;
    let mut prev_dst_region: crate::memory::lease::CachedRegionBounds = None;
    for (src_dev, dst_dev, next) in active {
        if let Some((prev_src, prev_dst, prev)) = merged.last_mut()
            && *prev_dst == dst_dev
            && *prev_src == src_dev
        {
            if prev.is_linear() && next.is_linear() {
                let contiguous = prev
                    .src_address()
                    .checked_add(prev.source.bytes())
                    .is_some_and(|end| end == next.src_address())
                    && prev
                        .dst_address()
                        .checked_add(prev.destination.bytes())
                        .is_some_and(|end| end == next.dst_address());
                if contiguous
                    && let Some(combined) = prev.total_bytes().checked_add(next.total_bytes())
                    && let Some(merged_src) = prev.source.merge_contiguous_cached(
                        &next.source,
                        Some(src_dev),
                        &mut prev_src_region,
                    )
                    && let Some(merged_dst) = prev.destination.merge_contiguous_cached(
                        &next.destination,
                        Some(dst_dev),
                        &mut prev_dst_region,
                    )
                {
                    *prev = Pitched {
                        destination: merged_dst,
                        destination_pitch: combined,
                        destination_layer: 1,
                        source: merged_src,
                        source_pitch: combined,
                        source_layer: 1,
                        width: combined,
                        height: 1,
                        depth: 1,
                    };
                    continue;
                }
            } else if !prev.is_linear()
                && !next.is_linear()
                && prev.depth == 1
                && next.depth == 1
                && prev.width == next.width
                && prev.source_pitch == next.source_pitch
                && prev.destination_pitch == next.destination_pitch
            {
                let src_step = (prev.height as u64).checked_mul(prev.source_pitch as u64);
                let dst_step = (prev.height as u64).checked_mul(prev.destination_pitch as u64);
                let adjacent = src_step
                    .and_then(|s| prev.src_address().checked_add(s))
                    .is_some_and(|end| end == next.src_address())
                    && dst_step
                        .and_then(|d| prev.dst_address().checked_add(d))
                        .is_some_and(|end| end == next.dst_address());
                if adjacent
                    && let Some(rows) = prev.height.checked_add(next.height)
                    && let Some(src_span) = (rows - 1)
                        .checked_mul(prev.source_pitch)
                        .and_then(|v| v.checked_add(prev.width))
                    && let Some(dst_span) = (rows - 1)
                        .checked_mul(prev.destination_pitch)
                        .and_then(|v| v.checked_add(prev.width))
                    && let Some(merged_src) = prev.source.extend_same_owner_cached(
                        &next.source,
                        src_span,
                        Some(src_dev),
                        &mut prev_src_region,
                    )
                    && let Some(merged_dst) = prev.destination.extend_same_owner_cached(
                        &next.destination,
                        dst_span,
                        Some(dst_dev),
                        &mut prev_dst_region,
                    )
                {
                    prev.source = merged_src;
                    prev.destination = merged_dst;
                    prev.height = rows;
                    prev.source_layer = rows;
                    prev.destination_layer = rows;
                    continue;
                }
            }
        }
        prev_src_region = None;
        prev_dst_region = None;
        merged.push((src_dev, dst_dev, next));
    }
    Ok(merged)
}

/// Splits tall cross-device strided [`Pitched`] ops into row/layer strips of at most
/// [`COPY_BATCH_CAPACITY`] rows so no single background `cuMemcpy3DPeerAsync` driver call holds
/// the CUDA context lock or fills the copy-engine pushbuffer across thousands of rows.
pub(super) fn split_background_peer_slices<A: Access>(
    ops: Vec<(DeviceId, DeviceId, Pitched<A>)>,
) -> Result<Vec<(DeviceId, DeviceId, Pitched<A>)>> {
    let mut sliced = Vec::with_capacity(ops.len());
    for (src_dev, dst_dev, op) in ops {
        let rows_total = op.height.saturating_mul(op.depth);
        if src_dev == dst_dev || op.is_linear() || rows_total <= COPY_BATCH_CAPACITY {
            sliced.push((src_dev, dst_dev, op));
            continue;
        }
        if op.depth == 1 {
            let mut row = 0usize;
            while row < op.height {
                let rows = (op.height - row).min(COPY_BATCH_CAPACITY);
                let src_off = (row as u64)
                    .checked_mul(op.source_pitch as u64)
                    .ok_or_else(|| Error::invalid("peer slice source offset overflow"))?;
                let dst_off = (row as u64)
                    .checked_mul(op.destination_pitch as u64)
                    .ok_or_else(|| Error::invalid("peer slice destination offset overflow"))?;
                let src_extent = ((rows - 1) as u64)
                    .checked_mul(op.source_pitch as u64)
                    .and_then(|v| v.checked_add(op.width as u64))
                    .ok_or_else(|| Error::invalid("peer slice source extent overflow"))?;
                let dst_extent = ((rows - 1) as u64)
                    .checked_mul(op.destination_pitch as u64)
                    .and_then(|v| v.checked_add(op.width as u64))
                    .ok_or_else(|| Error::invalid("peer slice destination extent overflow"))?;
                let strip = Pitched {
                    destination: op.destination.slice(dst_off, dst_extent)?,
                    destination_pitch: op.destination_pitch,
                    destination_layer: rows,
                    source: op.source.slice(src_off, src_extent)?,
                    source_pitch: op.source_pitch,
                    source_layer: rows,
                    width: op.width,
                    height: rows,
                    depth: 1,
                }
                .normalized();
                sliced.push((src_dev, dst_dev, strip));
                row += rows;
            }
            continue;
        }

        // 3D strided cross-device copy: partition along depth layers (and rows when a single layer
        // exceeds `COPY_BATCH_CAPACITY`).
        let src_layer_bytes = (op.source_layer as u64)
            .checked_mul(op.source_pitch as u64)
            .ok_or_else(|| Error::invalid("peer 3D slice source layer stride overflow"))?;
        let dst_layer_bytes = (op.destination_layer as u64)
            .checked_mul(op.destination_pitch as u64)
            .ok_or_else(|| Error::invalid("peer 3D slice destination layer stride overflow"))?;
        let layers_per_chunk = (COPY_BATCH_CAPACITY / op.height.max(1)).max(1);
        let mut layer = 0usize;
        while layer < op.depth {
            let layers = (op.depth - layer).min(layers_per_chunk);
            if layers == 1 && op.height > COPY_BATCH_CAPACITY {
                let src_layer_base = (layer as u64)
                    .checked_mul(src_layer_bytes)
                    .ok_or_else(|| Error::invalid("peer 3D slice source offset overflow"))?;
                let dst_layer_base = (layer as u64)
                    .checked_mul(dst_layer_bytes)
                    .ok_or_else(|| Error::invalid("peer 3D slice destination offset overflow"))?;
                let mut row = 0usize;
                while row < op.height {
                    let rows = (op.height - row).min(COPY_BATCH_CAPACITY);
                    let src_off = src_layer_base
                        .checked_add((row as u64).saturating_mul(op.source_pitch as u64))
                        .ok_or_else(|| Error::invalid("peer 3D row slice source overflow"))?;
                    let dst_off = dst_layer_base
                        .checked_add((row as u64).saturating_mul(op.destination_pitch as u64))
                        .ok_or_else(|| Error::invalid("peer 3D row slice destination overflow"))?;
                    let src_extent = ((rows - 1) as u64)
                        .checked_mul(op.source_pitch as u64)
                        .and_then(|v| v.checked_add(op.width as u64))
                        .ok_or_else(|| {
                            Error::invalid("peer 3D row slice source extent overflow")
                        })?;
                    let dst_extent = ((rows - 1) as u64)
                        .checked_mul(op.destination_pitch as u64)
                        .and_then(|v| v.checked_add(op.width as u64))
                        .ok_or_else(|| {
                            Error::invalid("peer 3D row slice destination extent overflow")
                        })?;
                    let strip = Pitched {
                        destination: op.destination.slice(dst_off, dst_extent)?,
                        destination_pitch: op.destination_pitch,
                        destination_layer: rows,
                        source: op.source.slice(src_off, src_extent)?,
                        source_pitch: op.source_pitch,
                        source_layer: rows,
                        width: op.width,
                        height: rows,
                        depth: 1,
                    }
                    .normalized();
                    sliced.push((src_dev, dst_dev, strip));
                    row += rows;
                }
            } else {
                let src_off = (layer as u64)
                    .checked_mul(src_layer_bytes)
                    .ok_or_else(|| Error::invalid("peer 3D chunk source offset overflow"))?;
                let dst_off = (layer as u64)
                    .checked_mul(dst_layer_bytes)
                    .ok_or_else(|| Error::invalid("peer 3D chunk destination offset overflow"))?;
                let src_extent = ((layers - 1) as u64)
                    .checked_mul(src_layer_bytes)
                    .and_then(|v| {
                        v.checked_add(((op.height - 1) as u64) * (op.source_pitch as u64))
                    })
                    .and_then(|v| v.checked_add(op.width as u64))
                    .ok_or_else(|| Error::invalid("peer 3D chunk source extent overflow"))?;
                let dst_extent = ((layers - 1) as u64)
                    .checked_mul(dst_layer_bytes)
                    .and_then(|v| {
                        v.checked_add(((op.height - 1) as u64) * (op.destination_pitch as u64))
                    })
                    .and_then(|v| v.checked_add(op.width as u64))
                    .ok_or_else(|| Error::invalid("peer 3D chunk destination extent overflow"))?;
                let strip = Pitched {
                    destination: op.destination.slice(dst_off, dst_extent)?,
                    destination_pitch: op.destination_pitch,
                    destination_layer: op.destination_layer,
                    source: op.source.slice(src_off, src_extent)?,
                    source_pitch: op.source_pitch,
                    source_layer: op.source_layer,
                    width: op.width,
                    height: op.height,
                    depth: layers,
                }
                .normalized();
                sliced.push((src_dev, dst_dev, strip));
            }
            layer += layers;
        }
    }
    Ok(sliced)
}

/// Partitions sliced background [`Pitched`] ops into bounded waves across destination devices so
/// each destination device issues at most [`COPY_BATCH_CAPACITY`] work units (same-device ops or
/// peer rows) per wave, draining copy-engine pushbuffers between waves outside `driver_gate`.
pub(super) fn partition_background_waves<A: Access>(
    ops: Vec<(DeviceId, DeviceId, Pitched<A>)>,
) -> Vec<Vec<(DeviceId, DeviceId, Pitched<A>)>> {
    use std::collections::VecDeque;

    let mut queues: BTreeMap<DeviceId, VecDeque<(DeviceId, Pitched<A>)>> = BTreeMap::new();
    for (src_dev, dst_dev, op) in ops {
        queues.entry(dst_dev).or_default().push_back((src_dev, op));
    }

    let mut waves = Vec::new();
    while !queues.is_empty() {
        let mut wave = Vec::new();
        let dsts: Vec<DeviceId> = queues.keys().copied().collect();
        for dst_dev in dsts {
            let Some(queue) = queues.get_mut(&dst_dev) else {
                continue;
            };
            let mut weight = 0usize;
            while let Some((src_dev, op)) = queue.front() {
                let op_weight = if *src_dev != dst_dev && !op.is_linear() {
                    op.height.saturating_mul(op.depth).max(1)
                } else {
                    1
                };
                if weight > 0 && weight.saturating_add(op_weight) > COPY_BATCH_CAPACITY {
                    break;
                }
                let Some((src_dev, op)) = queue.pop_front() else {
                    break;
                };
                weight = weight.saturating_add(op_weight);
                wave.push((src_dev, dst_dev, op));
            }
            if queue.is_empty() {
                queues.remove(&dst_dev);
            }
        }
        if !wave.is_empty() {
            waves.push(wave);
        }
    }
    waves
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

/// Asynchronous completion handle returned by [`CopyEngine`], keeping every submitted
/// source/destination [`crate::Lease`] pinned until every touched destination stream passes its
/// recorded point.
pub struct CopyTicket {
    event: Event<Pending>,
}

impl CopyTicket {
    /// An already-completed ticket (used for empty batches and synchronous CPU/mock engines).
    #[must_use]
    pub fn completed() -> Self {
        Self {
            event: Event::empty(),
        }
    }

    pub(crate) fn from_event(event: Event<Pending>) -> Self {
        Self { event }
    }

    /// Combines another [`CopyTicket`] into `self` so `self` completes only once both tickets'
    /// streams have passed and retains all leases of both.
    pub fn join(&mut self, other: Self) {
        self.event.join(other.event);
    }

    /// Blocks until every copy associated with this ticket has completed on its device stream(s),
    /// returning every held [`crate::Lease`] only after hardware completion.
    pub fn wait(self) -> Result<()> {
        self.event.wait().map(drop)
    }

    /// Non-blocking completion check; returns `Ok(true)` once every copy has finished.
    pub fn is_complete(&mut self) -> Result<bool> {
        self.event.is_complete()
    }
}

impl fmt::Debug for CopyTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopyTicket")
            .field("event", &self.event)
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
        recorded_ops: Mutex<Vec<RecordedCopy>>,
    },
}

/// Intra-process same-context device copy engine selecting destination-device priority streams
/// (`Background` / `Critical`) for lease-backed [`Pitched`] copies.
pub struct CopyEngine {
    backend: CopyBackend,
    batches_submitted: AtomicU64,
    ops_submitted: AtomicU64,
    strided_ops_submitted: AtomicU64,
    background_chunks: AtomicU64,
    bytes_submitted: AtomicU64,
}

impl CopyEngine {
    pub(crate) fn cuda(
        contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>,
        sm_copiers: BTreeMap<DeviceId, Arc<Mutex<crate::memory::copy::SmCopier>>>,
    ) -> Self {
        Self::new(CopyBackend::Cuda(cuda::CudaCopyBackend::new(
            contexts, sm_copiers,
        )))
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

    /// Submits background same-device and cross-device P2P [`Pitched`] copies on each destination
    /// device's persistent low-priority copy stream in bounded [`COPY_BATCH_CAPACITY`] row/op waves
    /// so background weight derivation never stalls concurrent online serving steps. Context-explicit
    /// `cuMemcpyPeerAsync` / `cuMemcpy3DPeerAsync` fallbacks execute without holding process-wide
    /// `driver_gate` Side B.
    pub fn submit_background<A: Access>(
        &self,
        background: &Background,
        ops: &[(DeviceId, DeviceId, Pitched<A>)],
    ) -> Result<CopyTicket> {
        self.submit_inner(Some(background), ops, CopyPriority::Background, true)
    }

    /// Like [`Self::submit_background`], for page-tracked KV/state arenas whose source contents
    /// were written in `Range::Page` space rather than `Range::Address` space: keeps every source
    /// and destination [`Lease`] held until completion and traces every destination write in
    /// `Range::Address` space without double-tracing source reads as `Range::Address`.
    pub fn submit_background_paged<A: Access>(
        &self,
        background: &Background,
        ops: &[(DeviceId, DeviceId, Pitched<A>)],
    ) -> Result<CopyTicket> {
        self.submit_inner(Some(background), ops, CopyPriority::Background, false)
    }

    /// Submits latency-critical same-device and cross-device P2P [`Pitched`] copies directly on
    /// each destination device's persistent critical-priority copy stream without background
    /// wave throttling.
    pub fn submit_critical<A: Access>(
        &self,
        ops: &[(DeviceId, DeviceId, Pitched<A>)],
    ) -> Result<CopyTicket> {
        self.submit_inner(None, ops, CopyPriority::Critical, true)
    }

    /// Like [`Self::submit_critical`], for page-tracked KV/state arenas (such as in-process PD
    /// `LocalCopy` transfers) whose source contents were written in `Range::Page` space rather
    /// than `Range::Address` space.
    pub fn submit_critical_paged<A: Access>(
        &self,
        ops: &[(DeviceId, DeviceId, Pitched<A>)],
    ) -> Result<CopyTicket> {
        self.submit_inner(None, ops, CopyPriority::Critical, false)
    }

    fn submit_inner<A: Access>(
        &self,
        background: Option<&Background>,
        ops: &[(DeviceId, DeviceId, Pitched<A>)],
        priority: CopyPriority,
        trace_source: bool,
    ) -> Result<CopyTicket> {
        let coalesced = coalesce_pitched(ops)?;
        if coalesced.is_empty() {
            return Ok(CopyTicket::completed());
        }
        let prepared = match priority {
            CopyPriority::Background => split_background_peer_slices(coalesced)?,
            CopyPriority::Critical => coalesced,
        };
        let mut total_ops = 0u64;
        let mut total_strided = 0u64;
        let mut total_bytes = 0u64;
        for (_, _, op) in &prepared {
            total_ops += 1;
            if !op.is_linear() {
                total_strided += 1;
            }
            total_bytes = total_bytes.saturating_add(op.total_bytes() as u64);
        }

        let (ticket, bg_chunks) = match &self.backend {
            CopyBackend::Cuda(cuda) => match (priority, background) {
                (CopyPriority::Background, Some(background)) => {
                    cuda.submit_background(background, prepared, trace_source)?
                }
                _ => (cuda.submit_critical(prepared, trace_source)?, 0),
            },
            CopyBackend::Simulated {
                record_ops,
                recorded_ops,
            } => {
                let waves = match priority {
                    CopyPriority::Background => partition_background_waves(prepared),
                    CopyPriority::Critical => vec![prepared],
                };
                let bg_chunks = match priority {
                    CopyPriority::Background => waves.len() as u64,
                    CopyPriority::Critical => 0,
                };
                if *record_ops {
                    let mut log = lock(recorded_ops);
                    for wave in waves {
                        for (src_dev, dst_dev, op) in wave {
                            log.push((
                                priority,
                                src_dev,
                                op.src_address(),
                                dst_dev,
                                op.dst_address(),
                                op.width,
                                op.height,
                                op.source_pitch,
                                op.destination_pitch,
                            ));
                        }
                    }
                }
                (CopyTicket::completed(), bg_chunks)
            }
        };

        if total_ops > 0 {
            self.batches_submitted.fetch_add(1, Ordering::Relaxed);
            self.ops_submitted.fetch_add(total_ops, Ordering::Relaxed);
            self.strided_ops_submitted
                .fetch_add(total_strided, Ordering::Relaxed);
            if bg_chunks > 0 {
                self.background_chunks
                    .fetch_add(bg_chunks, Ordering::Relaxed);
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

    fn recorded_copies(&self) -> Vec<RecordedCopy> {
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
    /// Optional fixed coarse slab size override; `None` derives the smallest power-of-two
    /// multiple of VMM granularity keeping total slabs per device `<= RLIMIT_NOFILE`.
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
    fn granularity(&self, background: &Background, device: DeviceId) -> Result<usize>;

    /// Resident physical slab pool recycling VMM slabs across epoch slots.
    fn slab_pool(&self) -> &SlabPool;

    /// Intra-process same-context copy engine (same-GPU batched and cross-GPU P2P).
    fn copy_engine(&self) -> &CopyEngine;

    /// Ensures primary contexts are retained and symmetric local peer-to-peer access is enabled
    /// across every device managed by this runtime (no-op on CPU/Meta backends).
    fn ensure_peer_access(&self) -> Result<()> {
        Ok(())
    }

    /// Releases pooled resources (copy streams, free slabs) when the last epoch slot retires.
    /// Non-last slots must never call this; they only drop their leases.
    fn shutdown(&self, background: &Background) -> Result<()>;

    /// Destroys backend device contexts immediately prior to final process exit (only invoked
    /// after the last active epoch slot has retired).
    ///
    /// # Safety
    ///
    /// Caller guarantees no active epoch slot or device thread remains in the process.
    unsafe fn reset_devices_on_exit(&self, background: &Background) -> Result<Vec<DeviceId>>;
}

/// Opens a [`DeviceRuntime`] for `kind` using `config`.
///
/// `DeviceKind::Cpu` and `DeviceKind::Meta` open a pure production [`HostRuntime`] without any
/// test-only fault injection or copy-recording state.
pub fn open_runtime(
    background: &Background,
    kind: DeviceKind,
    config: &RuntimeConfig,
) -> Result<Arc<dyn DeviceRuntime>> {
    match kind {
        DeviceKind::Cuda => Ok(Arc::new(CudaRuntime::open(background, config)?)),
        DeviceKind::Cpu | DeviceKind::Meta => {
            Ok(Arc::new(HostRuntime::open(background, kind, config)?))
        }
    }
}

/// Opens a [`DeviceRuntime`] for `kind` using `config` with deferred CUDA context retention.
///
/// Preserves the non-empty `config.devices` list and enables symmetric P2P access whenever
/// contexts are retained or [`DeviceRuntime::ensure_peer_access`] is invoked.
pub fn open_runtime_deferred(
    background: &Background,
    kind: DeviceKind,
    config: &RuntimeConfig,
) -> Result<Arc<dyn DeviceRuntime>> {
    match kind {
        DeviceKind::Cuda => Ok(Arc::new(CudaRuntime::open_deferred(config)?)),
        DeviceKind::Cpu | DeviceKind::Meta => {
            Ok(Arc::new(HostRuntime::open(background, kind, config)?))
        }
    }
}

// ---------------------------------------------------------------------------
// Production pure-CPU / Meta host runtime (`HostRuntime`)
// ---------------------------------------------------------------------------

/// Production pure-CPU [`DeviceRuntime`] backing `DeviceKind::Cpu` and `DeviceKind::Meta`.
///
/// Carries no test-only fault injection, reset tracking, or copy-recording state.
pub struct HostRuntime {
    kind: DeviceKind,
    devices: Vec<DeviceId>,
    total_memory: u64,
    granularity: usize,
    slabs: SlabPool,
    copies: CopyEngine,
}

impl HostRuntime {
    fn open(background: &Background, kind: DeviceKind, config: &RuntimeConfig) -> Result<Self> {
        let total_memory = crate::host::available_memory()
            .map_err(|error| Error::invalid(format!("reading host available memory: {error}")))?;
        let granularity = crate::host::page_size();
        let slabs = SlabPool::simulated(granularity, total_memory, config.slab_bytes);
        for &(device, target_bytes) in &config.preallocate_bytes {
            slabs.preallocate(background, device, target_bytes)?;
        }
        Ok(Self {
            kind,
            devices: config.devices.clone(),
            total_memory,
            granularity,
            slabs,
            copies: CopyEngine::simulated(false),
        })
    }
}

impl DeviceRuntime for HostRuntime {
    fn kind(&self) -> DeviceKind {
        self.kind
    }

    fn devices(&self) -> &[DeviceId] {
        &self.devices
    }

    fn health(&self) -> DeviceHealth {
        DeviceHealth::Healthy
    }

    fn total_memory(&self, _device: DeviceId) -> Result<u64> {
        Ok(self.total_memory)
    }

    fn granularity(&self, _background: &Background, _device: DeviceId) -> Result<usize> {
        Ok(self.granularity)
    }

    fn slab_pool(&self) -> &SlabPool {
        &self.slabs
    }

    fn copy_engine(&self) -> &CopyEngine {
        &self.copies
    }

    fn shutdown(&self, _background: &Background) -> Result<()> {
        self.slabs.clear();
        Ok(())
    }

    unsafe fn reset_devices_on_exit(&self, background: &Background) -> Result<Vec<DeviceId>> {
        let _ = self.shutdown(background);
        Ok(self.devices.clone())
    }
}

// ---------------------------------------------------------------------------
// Test double runtime (`MockRuntime`, for deterministic unit/integration tests)
// ---------------------------------------------------------------------------

/// Test-double [`DeviceRuntime`] with deterministic copy recording and synthetic fault injection.
///
/// Never instantiated on production [`open_runtime`] / [`open_runtime_deferred`] paths (which use
/// [`HostRuntime`] for `Cpu` / `Meta`).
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
    /// Opens a recording pure-CPU runtime of `kind` using live host memory and OS page size
    /// (for deterministic unit tests with synthetic capacity, use [`Self::open_with_capacity`]).
    pub fn open(background: &Background, kind: DeviceKind, config: &RuntimeConfig) -> Result<Self> {
        let total = crate::host::available_memory()
            .map_err(|error| Error::invalid(format!("reading host available memory: {error}")))?;
        Self::open_inner(background, kind, config, total, crate::host::page_size())
    }

    /// Opens a recording pure-CPU runtime with explicit simulated `total_memory` and `granularity`.
    pub fn open_with_capacity(
        background: &Background,
        kind: DeviceKind,
        config: &RuntimeConfig,
        total_memory: u64,
        granularity: usize,
    ) -> Result<Self> {
        Self::open_inner(background, kind, config, total_memory, granularity)
    }

    fn open_inner(
        background: &Background,
        kind: DeviceKind,
        config: &RuntimeConfig,
        total_memory: u64,
        granularity: usize,
    ) -> Result<Self> {
        let slabs = SlabPool::simulated(granularity, total_memory, config.slab_bytes);
        for &(device, target_bytes) in &config.preallocate_bytes {
            slabs.preallocate(background, device, target_bytes)?;
        }
        Ok(Self {
            kind,
            devices: config.devices.clone(),
            total_memory,
            granularity,
            slabs,
            copies: CopyEngine::simulated(true),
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

    /// Recorded [`Pitched`] copy submissions (for unit-test assertions).
    pub fn recorded_copies(&self) -> Vec<RecordedCopy> {
        self.copies.recorded_copies()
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

    fn granularity(&self, _background: &Background, _device: DeviceId) -> Result<usize> {
        Ok(self.granularity)
    }

    fn slab_pool(&self) -> &SlabPool {
        &self.slabs
    }

    fn copy_engine(&self) -> &CopyEngine {
        &self.copies
    }

    fn shutdown(&self, _background: &Background) -> Result<()> {
        self.slabs.clear();
        Ok(())
    }

    unsafe fn reset_devices_on_exit(&self, background: &Background) -> Result<Vec<DeviceId>> {
        let _ = self.shutdown(background);
        self.reset_called.store(true, Ordering::Release);
        Ok(self.devices.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_slab_bytes_satisfies_os_fd_bound_and_validates_explicit_override() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let mib = 1usize << 20;
            let gib = 1u64 << 30;
            let synthetic_bound = 1024u128;

            // Deterministic FD-bound derivation: minimal power-of-two multiple of `granularity`
            // keeping `total_device_bytes.div_ceil(slab) <= fd_bound`.
            let cases: &[(usize, u64, usize)] = &[
                (2 * mib, 192 * gib, 256 * mib),
                (2 * mib, 180 * gib, 256 * mib),
                (2 * mib, 80 * gib, 128 * mib),
                (2 * mib, 24 * gib, 32 * mib),
                (2 * mib, 2 * gib, 2 * mib),
                (2 * mib, 2 * gib + 1, 4 * mib),
                (2 * mib, gib, 2 * mib),
                (2 * mib, 0, 2 * mib),
                (64 * mib, 160 * gib, 256 * mib),
                (3 * mib, 128 * gib, 192 * mib),
            ];
            for &(granularity, total, expected) in cases {
                let slab = slab::align_slab_bytes_for_fd_bound(granularity, total, synthetic_bound)
                    .expect("derived slab");
                assert_eq!(slab, expected, "granularity={granularity} total={total}");
                assert!(slab >= granularity && slab.is_multiple_of(granularity));
                assert!((slab / granularity).is_power_of_two());
                assert!(
                    u128::from(total).div_ceil(slab as u128) <= synthetic_bound,
                    "handles exceed fd_bound for granularity={granularity} total={total}: slab={slab}"
                );
                if slab > granularity {
                    assert!(
                        u128::from(total).div_ceil((slab / 2) as u128) > synthetic_bound,
                        "derived slab={slab} is not minimal for granularity={granularity} total={total}"
                    );
                }
            }

            // Tighter process limits (below `FD_SETSIZE`) scale slabs up to avoid `EMFILE`.
            assert_eq!(
                slab::align_slab_bytes_for_fd_bound(2 * mib, 192 * gib, 256)
                    .expect("tight fd bound"),
                1024 * mib
            );

            // Live `align_slab_bytes` bounds by `min(RLIMIT_NOFILE, FD_SETSIZE)` so containers
            // with high `ulimit -n` still derive coarse 256 MiB slabs on 180–192 GiB GPUs.
            let live_fd_bound = slab::effective_fd_bound().expect("query effective fd bound");
            let posix_baseline = slab::posix_fd_baseline().expect("posix fd baseline");
            assert!(live_fd_bound <= posix_baseline);
            let live_slab = align_slab_bytes(2 * mib, 192 * gib, None).expect("live derived slab");
            assert!(live_slab >= 2 * mib && live_slab.is_multiple_of(2 * mib));
            assert!((live_slab / (2 * mib)).is_power_of_two());
            assert!(u128::from(192 * gib).div_ceil(live_slab as u128) <= live_fd_bound);
            if slab::process_fd_limit().expect("query RLIMIT_NOFILE") >= posix_baseline {
                assert_eq!(live_slab, 256 * mib);
                assert_eq!(
                    align_slab_bytes(2 * mib, 180 * gib, None).expect("180 GiB derived slab"),
                    256 * mib
                );
            }

            // Extreme capacity (`u64::MAX`) uses checked u128 math without overflow or panic.
            let extreme = align_slab_bytes(2 * mib, u64::MAX, None).expect("u64::MAX capacity");
            assert!(extreme.is_multiple_of(2 * mib));
            assert!((extreme / (2 * mib)).is_power_of_two());
            assert!(u128::from(u64::MAX).div_ceil(extreme as u128) <= live_fd_bound);

            // Explicit positive multiples of granularity are accepted verbatim regardless of capacity.
            assert_eq!(
                align_slab_bytes(2 * mib, 192 * gib, Some(16 * mib)).expect("16 MiB"),
                16 * mib
            );
            assert_eq!(
                align_slab_bytes(2 * mib, 192 * gib, Some(64 * mib)).expect("64 MiB"),
                64 * mib
            );
            // Misaligned, zero, or zero-granularity inputs are refused.
            assert!(align_slab_bytes(2 * mib, 192 * gib, Some(3 * mib)).is_err());
            assert!(align_slab_bytes(2 * mib, 192 * gib, Some(0)).is_err());
            assert!(align_slab_bytes(0, 192 * gib, None).is_err());

            // `MockRuntime` passes its registered capacity into `SlabPool::slab_bytes(device)`.
            for total in [192 * gib, 80 * gib, 24 * gib, gib] {
                let expected = align_slab_bytes(2 * mib, total, None).expect("expected slab");
                let config = RuntimeConfig {
                    devices: vec![DeviceId(0)],
                    slab_bytes: None,
                    preallocate_bytes: Vec::new(),
                };
                let rt = MockRuntime::open_with_capacity(
                    background,
                    DeviceKind::Cpu,
                    &config,
                    total,
                    2 * mib,
                )
                .expect("open mock runtime");
                assert_eq!(
                    rt.slab_pool()
                        .slab_bytes(background, DeviceId(0))
                        .expect("slab_bytes"),
                    expected
                );
            }
        })
    }

    #[test]
    fn slab_pool_recycles_across_epochs_with_zero_driver_allocs_and_exact_accounting() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let dev0 = DeviceId(0);
            let dev1 = DeviceId(1);
            let mib = 1usize << 20;
            let slab = 64 * mib;
            let config = RuntimeConfig {
                devices: vec![dev0, dev1],
                slab_bytes: Some(slab),
                preallocate_bytes: vec![(dev0, 4 * slab)],
            };
            let rt = MockRuntime::open_with_capacity(
                background,
                DeviceKind::Cpu,
                &config,
                64 << 30,
                2 * mib,
            )
            .expect("open mock runtime");

            let pool = rt.slab_pool();
            assert_eq!(pool.slab_bytes(background, dev0).expect("slab_bytes"), slab);
            let cold = pool.stats(dev0);
            assert_eq!(cold.total_slabs, 4);
            assert_eq!(cold.free_slabs, 4);
            assert_eq!(cold.total_physical_bytes, (4 * slab) as u64);
            assert_eq!(cold.free_bytes, (4 * slab) as u64);
            assert_eq!(cold.driver_allocs, 4);
            assert_eq!(cold.driver_releases, 0);

            // Epoch 1 acquires 3 coarse slabs from preallocated free list -> 0 new allocs.
            let e1_lease = pool
                .acquire_slabs(background, EpochId(1), dev0, 3)
                .expect("acquire epoch 1 slabs");
            assert_eq!(e1_lease.len(), 3);
            assert_eq!(pool.epoch_bytes(EpochId(1), dev0), (3 * slab) as u64);
            assert_eq!(pool.stats(dev0).driver_allocs, 4);
            assert_eq!(pool.stats(dev0).reuse_hits, 3);
            assert_eq!(pool.stats(dev0).free_bytes, slab as u64);

            // Epoch 1 releases its lease; Epoch 2 immediately reuses slabs with zero driver allocs.
            drop(e1_lease);
            assert_eq!(pool.epoch_bytes(EpochId(1), dev0), 0);

            let e2_lease = pool
                .acquire_slabs(background, EpochId(2), dev0, 4)
                .expect("acquire epoch 2 slabs");
            assert_eq!(pool.epoch_bytes(EpochId(2), dev0), (4 * slab) as u64);
            assert_eq!(pool.stats(dev0).driver_allocs, 4);
            assert_eq!(pool.stats(dev0).driver_releases, 0);
            assert_eq!(pool.stats(dev0).free_slabs, 0);

            // Exact-size 16 MiB bucket works alongside coarse slabs with zero cross-bucket
            // contamination and zero driver allocs on reuse.
            let seg_e1 = pool
                .acquire_sized(background, EpochId(1), dev0, 16 * mib, 2)
                .expect("acquire epoch 1 sized");
            assert_eq!(pool.epoch_bytes(EpochId(1), dev0), (2 * 16 * mib) as u64);
            drop(seg_e1);
            let allocs_before_e3 = pool.stats(dev0).driver_allocs;
            let seg_e3 = pool
                .acquire_sized(background, EpochId(3), dev0, 16 * mib, 2)
                .expect("acquire epoch 3 sized");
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
            rt.shutdown(background).expect("shutdown runtime");
            assert_eq!(pool.stats(dev0).driver_releases, 6);
            assert_eq!(pool.stats(dev0).total_physical_bytes, 0);
        })
    }

    fn synthetic_lease(owner: &Arc<()>, address: u64, bytes: usize) -> crate::Lease {
        let range = crate::DeviceRange::new(crate::DevicePtr::from_address(address), bytes);
        // SAFETY: pure-CPU test lease never dereferenced on a device.
        unsafe { crate::Lease::new(Arc::clone(owner), range) }
    }

    #[test]
    fn copy_engine_submits_same_device_and_cross_device_p2p_ops() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let rt = MockRuntime::open(background, DeviceKind::Cpu, &RuntimeConfig::default())
                .expect("open mock runtime");
            let engine = rt.copy_engine();
            let owner_a = Arc::new(());
            let owner_b = Arc::new(());

            let ops = [
                (
                    DeviceId(0),
                    DeviceId(0),
                    Pitched::linear(
                        synthetic_lease(&owner_b, 0x20_0000, 4096),
                        synthetic_lease(&owner_a, 0x10_0000, 4096),
                    )
                    .expect("linear pitched"),
                ),
                (
                    DeviceId(2),
                    DeviceId(0),
                    Pitched::linear(
                        synthetic_lease(&owner_b, 0x40_0000, 8192),
                        synthetic_lease(&owner_a, 0x30_0000, 8192),
                    )
                    .expect("peer linear pitched"),
                ),
            ];
            let mut op_ticket = engine
                .submit_background(background, &ops)
                .expect("submit copy ops");
            assert!(op_ticket.is_complete().expect("poll ticket"));
            op_ticket.wait().expect("wait ticket");

            let stats = engine.stats();
            assert_eq!(stats.batches_submitted, 1);
            assert_eq!(stats.ops_submitted, 2);
            assert_eq!(stats.strided_ops_submitted, 0);
            assert_eq!(stats.background_chunks, 1);
            assert_eq!(stats.bytes_submitted, 12_288);
            assert_eq!(rt.recorded_copies().len(), 2);
        })
    }

    #[test]
    fn copy_engine_coalesces_linear_and_strided_ops_and_chunks_background_with_driver_gate() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let src_owner = Arc::new(());
            let dst_owner = Arc::new(());

            // Verify contiguous 1D merging, tightly-packed 2D collapse, and adjacent identical-stride
            // 2D merging when sharing backing owners.
            let raw = [
                (
                    DeviceId(1),
                    DeviceId(0),
                    Pitched::linear(
                        synthetic_lease(&dst_owner, 0x2000, 512),
                        synthetic_lease(&src_owner, 0x1000, 512),
                    )
                    .unwrap(),
                ),
                (
                    DeviceId(1),
                    DeviceId(0),
                    Pitched::linear(
                        synthetic_lease(&dst_owner, 0x2200, 1024),
                        synthetic_lease(&src_owner, 0x1200, 1024),
                    )
                    .unwrap(),
                ),
                // Tightly packed 2D collapses to contiguous 1D and merges with the preceding run!
                (
                    DeviceId(1),
                    DeviceId(0),
                    Pitched {
                        destination: synthetic_lease(&dst_owner, 0x2600, 1024),
                        destination_pitch: 256,
                        destination_layer: 4,
                        source: synthetic_lease(&src_owner, 0x1600, 1024),
                        source_pitch: 256,
                        source_layer: 4,
                        width: 256,
                        height: 4,
                        depth: 1,
                    },
                ),
                // Two adjacent 2D strided ops with matching pitches merge along `height`.
                (
                    DeviceId(1),
                    DeviceId(0),
                    Pitched {
                        destination: synthetic_lease(&dst_owner, 0x9000, 2 * 256 + 128),
                        destination_pitch: 256,
                        destination_layer: 3,
                        source: synthetic_lease(&src_owner, 0x8000, 2 * 512 + 128),
                        source_pitch: 512,
                        source_layer: 3,
                        width: 128,
                        height: 3,
                        depth: 1,
                    },
                ),
                (
                    DeviceId(1),
                    DeviceId(0),
                    Pitched {
                        destination: synthetic_lease(&dst_owner, 0x9000 + 3 * 256, 4 * 256 + 128),
                        destination_pitch: 256,
                        destination_layer: 5,
                        source: synthetic_lease(&src_owner, 0x8000 + 3 * 512, 4 * 512 + 128),
                        source_pitch: 512,
                        source_layer: 5,
                        width: 128,
                        height: 5,
                        depth: 1,
                    },
                ),
            ];
            let coalesced = coalesce_pitched(&raw).expect("valid ops coalesce");
            assert_eq!(coalesced.len(), 2);
            assert_eq!(coalesced[0].0, DeviceId(1));
            assert_eq!(coalesced[0].1, DeviceId(0));
            assert!(coalesced[0].2.is_linear());
            assert_eq!(coalesced[0].2.src_address(), 0x1000);
            assert_eq!(coalesced[0].2.dst_address(), 0x2000);
            assert_eq!(coalesced[0].2.total_bytes(), 2560);
            assert_eq!(coalesced[0].2.source.bytes(), 2560);
            assert_eq!(coalesced[0].2.destination.bytes(), 2560);

            assert_eq!(coalesced[1].2.src_address(), 0x8000);
            assert_eq!(coalesced[1].2.dst_address(), 0x9000);
            assert_eq!(coalesced[1].2.width, 128);
            assert_eq!(coalesced[1].2.height, 8);
            assert_eq!(coalesced[1].2.source_pitch, 512);
            assert_eq!(coalesced[1].2.destination_pitch, 256);

            // Verify invalid overlapping pitch is rejected.
            let invalid = [(
                DeviceId(0),
                DeviceId(0),
                Pitched {
                    destination: synthetic_lease(&dst_owner, 0x2000, 1024),
                    destination_pitch: 256,
                    destination_layer: 2,
                    source: synthetic_lease(&src_owner, 0x1000, 1024),
                    source_pitch: 128,
                    source_layer: 2,
                    width: 256,
                    height: 2,
                    depth: 1,
                },
            )];
            assert!(coalesce_pitched(&invalid).is_err());

            let rt = MockRuntime::open(background, DeviceKind::Cpu, &RuntimeConfig::default())
                .expect("open mock");
            let bg_ops = [(
                DeviceId(1),
                DeviceId(0),
                Pitched {
                    destination: synthetic_lease(&dst_owner, 0x2_0000, 3 * 2048 + 1024),
                    destination_pitch: 2048,
                    destination_layer: 4,
                    source: synthetic_lease(&src_owner, 0x1_0000, 3 * 2048 + 1024),
                    source_pitch: 2048,
                    source_layer: 4,
                    width: 1024,
                    height: 4,
                    depth: 1,
                },
            )];
            let ticket = rt
                .copy_engine()
                .submit_background(background, &bg_ops)
                .expect("background submit");
            ticket.wait().expect("wait");
            let stats = rt.copy_engine().stats();
            assert_eq!(stats.strided_ops_submitted, 1);
            assert_eq!(stats.background_chunks, 1);
            assert_eq!(stats.bytes_submitted, 4096);

            // Tall cross-device 2D strided ops slice into `COPY_BATCH_CAPACITY`-row strips and
            // partition into multiple background waves with exact byte/address preservation.
            let tall_rows = COPY_BATCH_CAPACITY * 2 + 88;
            let tall_span = (tall_rows - 1) * 2048 + 1024;
            let tall_ops = [(
                DeviceId(1),
                DeviceId(0),
                Pitched {
                    destination: synthetic_lease(&dst_owner, 0x100_0000, tall_span),
                    destination_pitch: 2048,
                    destination_layer: tall_rows,
                    source: synthetic_lease(&src_owner, 0x200_0000, tall_span),
                    source_pitch: 2048,
                    source_layer: tall_rows,
                    width: 1024,
                    height: tall_rows,
                    depth: 1,
                },
            )];
            let tall_ticket = rt
                .copy_engine()
                .submit_background(background, &tall_ops)
                .expect("tall background submit");
            tall_ticket.wait().expect("wait tall");
            let stats = rt.copy_engine().stats();
            assert_eq!(stats.strided_ops_submitted, 4);
            assert_eq!(stats.background_chunks, 4);
            let recorded = rt.recorded_copies();
            assert_eq!(recorded.len(), 4);
            assert_eq!(recorded[1].2, 0x200_0000);
            assert_eq!(recorded[1].4, 0x100_0000);
            assert_eq!(recorded[1].6, COPY_BATCH_CAPACITY);
            assert_eq!(
                recorded[2].2,
                0x200_0000 + (COPY_BATCH_CAPACITY * 2048) as u64
            );
            assert_eq!(
                recorded[2].4,
                0x100_0000 + (COPY_BATCH_CAPACITY * 2048) as u64
            );
            assert_eq!(recorded[2].6, COPY_BATCH_CAPACITY);
            assert_eq!(
                recorded[3].2,
                0x200_0000 + (COPY_BATCH_CAPACITY * 2 * 2048) as u64
            );
            assert_eq!(
                recorded[3].4,
                0x100_0000 + (COPY_BATCH_CAPACITY * 2 * 2048) as u64
            );
            assert_eq!(recorded[3].6, 88);
        })
    }

    #[test]
    fn open_runtime_dispatches_host_stubs_without_unbounded_copy_log_and_supports_faults() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let config = RuntimeConfig {
                devices: vec![DeviceId(0), DeviceId(1)],
                slab_bytes: None,
                preallocate_bytes: Vec::new(),
            };
            let owner = Arc::new(());
            // Production `Cpu` / `Meta` host runtime does not retain submitted copy descriptors.
            let host_rt =
                open_runtime(background, DeviceKind::Cpu, &config).expect("open host runtime");
            let op = [(
                DeviceId(0),
                DeviceId(0),
                Pitched::linear(
                    synthetic_lease(&owner, 0x2000, 4096),
                    synthetic_lease(&owner, 0x1000, 4096),
                )
                .unwrap(),
            )];
            let ticket = host_rt.copy_engine().submit_critical(&op).expect("submit");
            assert!(ticket.wait().is_ok());
            assert_eq!(host_rt.copy_engine().stats().ops_submitted, 1);
            assert!(
                host_rt.copy_engine().recorded_copies().is_empty(),
                "production HostRuntime must not retain unbounded copy logs"
            );

            let meta =
                open_runtime(background, DeviceKind::Meta, &config).expect("open meta runtime");
            assert_eq!(meta.kind(), DeviceKind::Meta);
            assert_eq!(meta.devices(), &[DeviceId(0), DeviceId(1)]);
            assert_eq!(meta.health(), DeviceHealth::Healthy);
            assert!("rocm".parse::<DeviceKind>().is_err());

            // Sticky fault detection transitions runtime health so the host exits cleanly for WAL
            // recovery.
            let faultable =
                MockRuntime::open(background, DeviceKind::Cpu, &config).expect("open mock");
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
            let reset = unsafe { faultable.reset_devices_on_exit(background) };
            assert_eq!(reset.ok(), Some(vec![DeviceId(0), DeviceId(1)]));
            assert!(faultable.was_reset());
        })
    }

    #[test]
    fn slab_pool_drops_stale_leases_after_clear_and_prevents_concurrent_prealloc_overcommit() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let dev0 = DeviceId(0);
            let mib = 1usize << 20;
            let slab = 64 * mib;
            let config = RuntimeConfig {
                devices: vec![dev0],
                slab_bytes: Some(slab),
                preallocate_bytes: Vec::new(),
            };
            let rt = MockRuntime::open_with_capacity(
                background,
                DeviceKind::Cpu,
                &config,
                64 << 30,
                2 * mib,
            )
            .expect("open mock");
            let pool = rt.slab_pool();

            // Acquire a lease, then clear the pool while the lease is still in flight.
            let lease = pool
                .acquire_slabs(background, EpochId(1), dev0, 2)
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
                handles.push(crate::background::spawn_immediate(move |background| {
                    barrier.wait();
                    rt.slab_pool()
                        .preallocate(background, dev0, 6 * slab)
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
        })
    }

    /// Child entry point invoked by [`pitched_copy_carries_real_leases_through_live_device_ledger`]
    /// with `HLSE_DEVICE_LEDGER=1` (pure CPU, zero GPU opened): verifies that `Pitched` copies
    /// carrying real `Lease` / `Lease<ReadWrite>` handles register non-zero trace lease IDs and
    /// pass `trace::try_issue_batch` through the live `DeviceMonitor` with **0 refusals**, whereas
    /// `lease: 0` is refused with `Rule::Lease` and writing a `ReadOnly`
    /// region is refused with `Rule::ReadOnly`.
    #[test]
    #[ignore = "[hw:helper] child helper invoked by pitched_copy_carries_real_leases_through_live_device_ledger"]
    fn pitched_copy_live_device_ledger_child() {
        if std::env::var("HLSE_TEST_PITCHED_LEDGER_CHILD").as_deref() != Ok("1") {
            return;
        }
        use crate::ledger::{DeviceRuleError, Rule};
        use crate::regions::{Region, RegionAccess};
        use crate::{DevicePtr, DeviceRange, Lease, ReadWrite};

        let stream_raw = 0x5555_0001usize;
        let src_addr = 0x4000_0000u64;
        let dst_ro_addr = 0x5000_0000u64;
        let dst_rw_addr = 0x6000_0000u64;
        let len = 16 * 1024usize;

        // Register real `AddressSpace` regions (RO source + RO kernel VA + RW write alias) and
        // trace their explicit mappings.
        let src_region =
            Region::map(DeviceId(0), src_addr, len, RegionAccess::ReadOnly).expect("map src RO");
        crate::trace::map(crate::trace::Range::Address(src_addr));
        let dst_ro_region =
            Region::map(DeviceId(1), dst_ro_addr, len, RegionAccess::ReadOnly).expect("map dst RO");
        crate::trace::map(crate::trace::Range::Address(dst_ro_addr));
        let dst_rw_region = Region::map(DeviceId(1), dst_rw_addr, len, RegionAccess::ReadWrite)
            .expect("map dst RW");
        crate::trace::map(crate::trace::Range::Address(dst_rw_addr));

        let src_owner = Arc::new(());
        let dst_owner = Arc::new(());

        // 1. Real `Lease` (source) + real `Lease<ReadWrite>` (destination alias) for both linear
        //    and 2D strided `Pitched` copies carry non-zero traced lease IDs and pass live
        //    `DeviceMonitor` with zero refusals.
        // SAFETY: synthetic pure-CPU addresses mapped in `AddressSpace` above; never dereferenced.
        let src_base = unsafe {
            Lease::new(
                Arc::clone(&src_owner),
                DeviceRange::new(DevicePtr::from_address(src_addr), len),
            )
        };
        // SAFETY: synthetic pure-CPU RW alias mapped in `AddressSpace` above; never dereferenced.
        let dst_rw_base = unsafe {
            Lease::<ReadWrite>::new_read_write(
                Arc::clone(&dst_owner),
                DeviceRange::new(DevicePtr::from_address(dst_rw_addr), len),
            )
        };

        let linear_op = Pitched::linear(
            dst_rw_base.slice(0, 1024).unwrap(),
            src_base.slice(0, 1024).unwrap(),
        )
        .unwrap();
        let linear_cont = Pitched::linear(
            dst_rw_base.slice(1024, 1024).unwrap(),
            src_base.slice(1024, 1024).unwrap(),
        )
        .unwrap();
        let strided_op = Pitched {
            destination: dst_rw_base.slice(4096, 3 * 512 + 128).unwrap(),
            destination_pitch: 512,
            destination_layer: 4,
            source: src_base.slice(4096, 3 * 256 + 128).unwrap(),
            source_pitch: 256,
            source_layer: 4,
            width: 128,
            height: 4,
            depth: 1,
        };
        let coalesced = coalesce_pitched(&[
            (DeviceId(0), DeviceId(1), linear_op),
            (DeviceId(0), DeviceId(1), linear_cont),
            (DeviceId(0), DeviceId(1), strided_op),
        ])
        .expect("coalesce pitched with real leases");
        assert_eq!(coalesced.len(), 2);

        let device_ops: Vec<(DeviceId, Pitched<ReadWrite>)> = coalesced
            .into_iter()
            .map(|(src_dev, _, op)| (src_dev, op))
            .collect();
        let issue_ops = cuda::issue_ops_for_pitched(&device_ops, true);
        assert_eq!(issue_ops.len(), 4);
        for op in &issue_ops {
            assert_ne!(
                op.lease, 0,
                "Pitched IssueOp must carry a real non-zero held lease id"
            );
        }
        crate::trace::try_issue_batch(stream_raw, &issue_ops)
            .expect("live DeviceMonitor must accept Pitched copies with real leases");

        let device_checker = crate::trace::conformance()
            .into_iter()
            .find(|c| c.checker == "device_model")
            .expect("live device_model ledger active");
        assert_eq!(
            device_checker.refusals, 0,
            "local copy with real leases must incur 0 DeviceMonitor refusals"
        );

        // 2. Regression proof: issuing the exact same range with `lease: 0` (an unleased raw
        //    address copy) is immediately refused by `DeviceMonitor` with `Rule::Lease`.
        let mut zero_lease_ops = issue_ops;
        zero_lease_ops[0].lease = 0;
        let err = crate::trace::try_issue_batch(stream_raw, &zero_lease_ops)
            .expect_err("lease: 0 must be refused with Rule::Lease");
        assert!(
            matches!(
                err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::Lease,
                })
            ),
            "expected Rule::Lease for lease=0, got: {err}"
        );

        // 3. Writing into the hardware read-only VA via `Pitched<ReadOnly>` is refused with
        //    `Rule::ReadOnly` before any CUDA call.
        // SAFETY: synthetic pure-CPU RO range mapped in `AddressSpace` above; never dereferenced.
        let dst_ro_lease = unsafe {
            Lease::new(
                Arc::clone(&dst_owner),
                DeviceRange::new(DevicePtr::from_address(dst_ro_addr), 1024),
            )
        };
        let ro_write = Pitched::linear(dst_ro_lease, src_base.slice(0, 1024).unwrap()).unwrap();
        let ro_ops = [(DeviceId(0), ro_write)];
        let ro_issue = cuda::issue_ops_for_pitched(&ro_ops, true);
        let err = crate::trace::try_issue_batch(stream_raw, &ro_issue)
            .expect_err("writing ReadOnly region must be refused with Rule::ReadOnly");
        assert!(
            matches!(
                err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly, got: {err}"
        );

        // 3b. Paged mode (`trace_source = false`, used by in-process PD `LocalCopy` for
        //     page-tracked KV/state arenas): an unwritten-in-Address-space source passes without
        //     `Rule::Unwritten`, while `trace_source = true` refuses it and `Rule::ReadOnly` on
        //     the destination remains enforced.
        let unwritten_src_addr = 0x6800_0000u64;
        let _unwritten_src_reg = Region::map(
            DeviceId(0),
            unwritten_src_addr,
            len,
            RegionAccess::ReadWrite,
        )
        .expect("map unwritten paged src region");
        crate::trace::map(crate::trace::Range::Address(unwritten_src_addr));
        let unwritten_owner = Arc::new(());
        // SAFETY: synthetic pure-CPU address mapped in `AddressSpace` above; never dereferenced.
        let unwritten_src_lease = unsafe {
            Lease::new(
                Arc::clone(&unwritten_owner),
                DeviceRange::new(DevicePtr::from_address(unwritten_src_addr), 1024),
            )
        };
        let paged_op = Pitched::linear(
            dst_rw_base.slice(0, 1024).unwrap(),
            unwritten_src_lease.clone(),
        )
        .unwrap();
        let paged_ops = [(DeviceId(0), paged_op)];
        let direct_err = crate::trace::try_issue_batch(
            stream_raw,
            &cuda::issue_ops_for_pitched(&paged_ops, true),
        )
        .expect_err("trace_source=true must refuse unwritten Range::Address source");
        assert!(
            matches!(
                direct_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::Unwritten,
                })
            ),
            "expected Rule::Unwritten, got: {direct_err}"
        );
        let paged_issue = cuda::issue_ops_for_pitched(&paged_ops, false);
        assert_eq!(paged_issue.len(), 1);
        crate::trace::try_issue_batch(stream_raw, &paged_issue)
            .expect("trace_source=false must accept page-tracked source while tracing dst write");
        let ro_paged_err =
            crate::trace::try_issue_batch(stream_raw, &cuda::issue_ops_for_pitched(&ro_ops, false))
                .expect_err("trace_source=false must still refuse writing a ReadOnly destination");
        assert!(
            matches!(
                ro_paged_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly, got: {ro_paged_err}"
        );

        // 4. Regression proof (P1-2): two adjacent independent `AddressSpace` regions sharing the
        //    exact same backing owner `Arc` (RW immediately followed by RO, as across adjacent
        //    `DualMapping` segments) must NEVER coalesce across the region boundary in either
        //    linear (`merge_contiguous`) or 2D strided (`extend_same_owner`) copies: both retain
        //    their own non-zero `TraceId`, and issuing the write targeting the RO region is refused
        //    with `Rule::ReadOnly`.
        let seg_a_addr = 0x7000_0000u64;
        let seg_len = 4096usize;
        let seg_b_addr = seg_a_addr + seg_len as u64;
        let seg_a =
            Region::map(DeviceId(1), seg_a_addr, seg_len, RegionAccess::ReadWrite).expect("seg A");
        crate::trace::map(crate::trace::Range::Address(seg_a_addr));
        let seg_b =
            Region::map(DeviceId(1), seg_b_addr, seg_len, RegionAccess::ReadOnly).expect("seg B");
        crate::trace::map(crate::trace::Range::Address(seg_b_addr));
        let shared_owner = Arc::new(());
        // SAFETY: synthetic pure-CPU ranges mapped in `AddressSpace` above; never dereferenced.
        let seg_a_lease = unsafe {
            Lease::new(
                Arc::clone(&shared_owner),
                DeviceRange::new(DevicePtr::from_address(seg_a_addr), seg_len),
            )
        };
        // SAFETY: synthetic pure-CPU range mapped in `AddressSpace` above; never dereferenced.
        let seg_b_lease = unsafe {
            Lease::new(
                Arc::clone(&shared_owner),
                DeviceRange::new(DevicePtr::from_address(seg_b_addr), seg_len),
            )
        };

        let cross_lin_a = Pitched::linear(
            seg_a_lease.slice((seg_len - 1024) as u64, 1024).unwrap(),
            src_base.slice(0, 1024).unwrap(),
        )
        .unwrap();
        let cross_lin_b = Pitched::linear(
            seg_b_lease.slice(0, 1024).unwrap(),
            src_base.slice(1024, 1024).unwrap(),
        )
        .unwrap();
        let cross_lin = coalesce_pitched(&[
            (DeviceId(0), DeviceId(1), cross_lin_a),
            (DeviceId(0), DeviceId(1), cross_lin_b),
        ])
        .expect("coalesce adjacent cross-region linear ops");
        assert_eq!(
            cross_lin.len(),
            2,
            "coalesce_pitched must not merge linear leases across independent AddressSpace regions"
        );
        let cross_lin_ops: Vec<(DeviceId, Pitched)> = cross_lin
            .into_iter()
            .map(|(src_dev, _, op)| (src_dev, op))
            .collect();
        let cross_lin_issues = cuda::issue_ops_for_pitched(&cross_lin_ops, true);
        assert_eq!(cross_lin_issues.len(), 4);
        assert!(
            cross_lin_issues.iter().all(|op| op.lease != 0),
            "every cross-region copy operand must retain its own non-zero TraceId"
        );
        let cross_err = crate::trace::try_issue_batch(stream_raw, &cross_lin_issues)
            .expect_err("second op writing ReadOnly segment must be refused with Rule::ReadOnly");
        assert!(
            matches!(
                cross_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly on adjacent RO segment, got: {cross_err}"
        );

        let cross_strided_a = Pitched {
            destination: seg_a_lease.slice((seg_len - 512) as u64, 128).unwrap(),
            destination_pitch: 512,
            destination_layer: 1,
            source: src_base.slice(0, 128).unwrap(),
            source_pitch: 256,
            source_layer: 1,
            width: 128,
            height: 1,
            depth: 1,
        };
        let cross_strided_b = Pitched {
            destination: seg_b_lease.slice(0, 128).unwrap(),
            destination_pitch: 512,
            destination_layer: 1,
            source: src_base.slice(256, 128).unwrap(),
            source_pitch: 256,
            source_layer: 1,
            width: 128,
            height: 1,
            depth: 1,
        };
        let cross_strided = coalesce_pitched(&[
            (DeviceId(0), DeviceId(1), cross_strided_a),
            (DeviceId(0), DeviceId(1), cross_strided_b),
        ])
        .expect("coalesce adjacent cross-region strided ops");
        assert_eq!(
            cross_strided.len(),
            2,
            "coalesce_pitched must not merge strided 2D leases across independent AddressSpace regions"
        );
        let cross_strided_ops: Vec<(DeviceId, Pitched)> = cross_strided
            .into_iter()
            .map(|(src_dev, _, op)| (src_dev, op))
            .collect();
        let cross_strided_issues = cuda::issue_ops_for_pitched(&cross_strided_ops, true);
        assert_eq!(cross_strided_issues.len(), 4);
        assert!(
            cross_strided_issues.iter().all(|op| op.lease != 0),
            "every cross-region strided copy operand must retain its own non-zero TraceId"
        );
        let cross_strided_err = crate::trace::try_issue_batch(stream_raw, &cross_strided_issues)
            .expect_err("strided op writing ReadOnly segment must be refused with Rule::ReadOnly");
        assert!(
            matches!(
                cross_strided_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly on adjacent strided RO segment, got: {cross_strided_err}"
        );

        // Observe stream completion before leases drop so `DeviceMonitor` sees valid return order.
        let point = crate::trace::try_record(stream_raw).expect("record stream point");
        crate::trace::try_observe(point).expect("observe stream point");

        drop(seg_b_lease);
        drop(seg_a_lease);
        drop(dst_rw_base);
        drop(src_base);
        for addr in [seg_b_addr, seg_a_addr, dst_rw_addr, dst_ro_addr, src_addr] {
            let range = crate::trace::Range::Address(addr);
            crate::trace::release(range);
            crate::trace::unmap(range);
        }
        seg_b.retire_and_unmap().expect("unmap seg B");
        seg_a.retire_and_unmap().expect("unmap seg A");
        dst_rw_region.retire_and_unmap().expect("unmap dst RW");
        dst_ro_region.retire_and_unmap().expect("unmap dst RO");
        src_region.retire_and_unmap().expect("unmap src RO");
    }

    #[test]
    fn pitched_copy_carries_real_leases_through_live_device_ledger() {
        let exe = std::env::current_exe().expect("current test binary");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "runtime::tests::pitched_copy_live_device_ledger_child",
                "--ignored",
                "--nocapture",
            ])
            .env(crate::ledger::ENV, "1")
            .env("HLSE_TEST_PITCHED_LEDGER_CHILD", "1")
            .status()
            .expect("spawn pitched live ledger child");
        assert!(
            status.success(),
            "pitched_copy_live_device_ledger_child failed: {status}"
        );
    }
}

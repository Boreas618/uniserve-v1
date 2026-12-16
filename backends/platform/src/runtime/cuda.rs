//! Concrete CUDA implementation of [`DeviceRuntime`] (`CudaRuntime`).
//!
//! Holds the process's resident CUDA primary contexts, peer-to-peer access configuration,
//! physical VMM [`SlabPool`], and persistent low-priority / critical-priority copy streams
//! for intra-process weight derivation, precopy, and switchover.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::slab::SlabPool;
use super::{
    CopyEngine, CopyPriority, CopyTicket, DeviceHealth, DeviceKind, DeviceRuntime, RuntimeConfig,
};
use crate::Background;
use crate::driver::driver;
use crate::memory::copy::{CopyBatch, PitchedBatch, SmCopier, SmCopyBatch};
use crate::memory::lease::{Access, Event, HeldLease};
use crate::sys::cuda as sys;
use crate::{
    DeviceId, PhysicalAllocation, Pitched, Point, PrimaryContext, Result, Stream, lock, reclaim,
};

/// `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` (`cuda.h`): hints that batched background copies
/// should route through asynchronous copy engines rather than competing with SMs running live
/// decode compute.
const CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: u32 = 1;

/// Persistent per-device copy stream pair owned by [`CudaCopyBackend`].
struct DeviceCopyStreams {
    background: Stream,
    critical: Stream,
}

/// Builds the [`crate::trace::IssueOp`] list for a destination device's [`Pitched`] copies,
/// carrying each operand's real held [`crate::Lease`] trace identifier so `DeviceMonitor` validates
/// live ownership and read-only / guard rules with zero `Rule::Lease` refusals.
pub(super) fn issue_ops_for_pitched<A: Access>(
    ops: &[(DeviceId, Pitched<A>)],
    trace_source: bool,
) -> Vec<crate::trace::IssueOp> {
    let mut issue_ops = Vec::with_capacity(ops.len() * if trace_source { 2 } else { 1 });
    for (_, op) in ops {
        if trace_source {
            issue_ops.push(crate::trace::IssueOp {
                range: crate::trace::Range::Address(op.src_address()),
                write: false,
                fill: false,
                moved: false,
                lease: op.src_trace_id(),
            });
        }
        issue_ops.push(crate::trace::IssueOp {
            range: crate::trace::Range::Address(op.dst_address()),
            write: true,
            fill: op.is_linear(),
            moved: false,
            lease: op.dst_trace_id(),
        });
    }
    issue_ops
}

/// RAII guard over one [`CudaCopyBackend::submit_batch`] call: it holds every operand lease the
/// call submitted and every stream that already received asynchronous DMA. If a later device or
/// chunk fails before a [`CopyTicket`] can be returned, its drop parks the leases behind a point
/// recorded on each of those streams ([`reclaim::park`]), so no source or destination buffer is
/// torn down while queued DMA still addresses it, and the failing thread waits for nothing.
struct DrainOnError {
    streams: Vec<Stream>,
    held: Vec<HeldLease>,
    armed: bool,
}

impl DrainOnError {
    fn new(leases: usize) -> Self {
        Self {
            streams: Vec::new(),
            held: Vec::with_capacity(leases),
            armed: true,
        }
    }

    fn track(&mut self, stream: &Stream) {
        let handle = stream.raw();
        if self.streams.iter().all(|s| s.raw() != handle) {
            self.streams.push(stream.clone());
        }
    }

    /// The call returns its ticket: hands the leases over to it.
    fn disarm(mut self) -> Vec<HeldLease> {
        self.armed = false;
        self.streams.clear();
        std::mem::take(&mut self.held)
    }
}

impl Drop for DrainOnError {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let held = std::mem::take(&mut self.held);
        let points: Result<Vec<Point>> = self.streams.iter().map(Point::record).collect();
        match points {
            Ok(points) => reclaim::park(points, held),
            // No point records behind work a faulted stream holds: what it uses is kept.
            Err(_) => reclaim::quarantine(held),
        }
    }
}

/// Low-level peer-copy submission interface for context-explicit fallback cross-device DMA
/// (`cuMemcpyPeerAsync` / `cuMemcpy3DPeerAsync`) when a source VMM mapping does not grant peer
/// access to the destination device.
trait PeerCopySubmit {
    /// Submits one contiguous 1D peer copy (`cuMemcpyPeerAsync`) on `stream`.
    ///
    /// # Safety
    /// Both operand ranges must lie inside validated leases pinned until `stream` completes, and
    /// both device contexts must remain retained for the duration of the call.
    unsafe fn submit_peer_linear(
        &self,
        dst_address: u64,
        dst_ctx: crate::driver::Handle,
        src_address: u64,
        src_ctx: crate::driver::Handle,
        bytes: usize,
        stream: crate::driver::Handle,
    ) -> Result<()>;

    /// Submits one 2D/3D strided peer copy (`cuMemcpy3DPeerAsync`) on `stream`.
    ///
    /// # Safety
    /// Both strided operand ranges in `params` must lie inside validated leases pinned until
    /// `stream` completes, and both device contexts must remain retained for the duration of the
    /// call.
    unsafe fn submit_peer_strided(
        &self,
        params: &sys::CUDA_MEMCPY3D_PEER,
        stream: crate::driver::Handle,
    ) -> Result<()>;
}

impl PeerCopySubmit for crate::driver::Driver {
    unsafe fn submit_peer_linear(
        &self,
        dst_address: u64,
        dst_ctx: crate::driver::Handle,
        src_address: u64,
        src_ctx: crate::driver::Handle,
        bytes: usize,
        stream: crate::driver::Handle,
    ) -> Result<()> {
        self.check(
            // SAFETY: forwarded from `PeerCopySubmit::submit_peer_linear`.
            unsafe {
                self.memcpy_peer_async(dst_address, dst_ctx, src_address, src_ctx, bytes, stream)
            },
            "cuMemcpyPeerAsync",
        )
    }

    unsafe fn submit_peer_strided(
        &self,
        params: &sys::CUDA_MEMCPY3D_PEER,
        stream: crate::driver::Handle,
    ) -> Result<()> {
        self.check(
            // SAFETY: forwarded from `PeerCopySubmit::submit_peer_strided`.
            unsafe { self.memcpy_3d_peer_async(params, stream) },
            "cuMemcpy3DPeerAsync",
        )
    }
}

/// Submits fallback cross-device 1D (`cuMemcpyPeerAsync`) and 2D/3D strided
/// (`cuMemcpy3DPeerAsync`) copies on a dedicated copy stream.
///
/// Intentionally takes no [`Background`] / `driver_gate` Side B token: these calls enqueue
/// asynchronous DMA on an independent copy stream without mutating VMM page tables or triggering
/// GPU TLB shootdowns. Holding process-wide `driver_gate` Side B here would let CUDA driver-mutex
/// contention (for example during concurrent `cuLibraryLoadData`) cascade into blocking foreground
/// `collective_submit` across every GPU in the process.
///
/// # Safety
/// Every operand in `peer_linear` and `peer_strided` must remain pinned by live leases until
/// `stream` completes, and every context handle returned by `src_ctx_for` as well as `dst_ctx`
/// must remain retained for the duration of the call.
unsafe fn submit_peer_fallback_copies<A: Access, S: PeerCopySubmit>(
    submit: &S,
    dst_ctx: crate::driver::Handle,
    stream: crate::driver::Handle,
    src_ctx_for: impl Fn(DeviceId) -> crate::driver::Handle,
    peer_linear: &[(DeviceId, Pitched<A>)],
    peer_strided: &[(DeviceId, Pitched<A>)],
) -> Result<()> {
    for (src_device, op) in peer_linear {
        let bytes = op.total_bytes();
        let src_ctx = src_ctx_for(*src_device);
        // SAFETY: forwarded from caller contract.
        unsafe {
            submit.submit_peer_linear(
                op.dst_address(),
                dst_ctx,
                op.src_address(),
                src_ctx,
                bytes,
                stream,
            )?;
        }
    }

    for (src_device, op) in peer_strided {
        let src_ctx = src_ctx_for(*src_device);
        let params = sys::CUDA_MEMCPY3D_PEER {
            srcMemoryType: sys::CU_MEMORYTYPE_DEVICE,
            srcDevice: op.src_address(),
            srcContext: src_ctx.cast(),
            srcPitch: if op.height > 1 {
                op.source_pitch
            } else {
                op.width
            },
            srcHeight: if op.depth > 1 {
                op.source_layer
            } else {
                op.height
            },
            dstMemoryType: sys::CU_MEMORYTYPE_DEVICE,
            dstDevice: op.dst_address(),
            dstContext: dst_ctx.cast(),
            dstPitch: if op.height > 1 {
                op.destination_pitch
            } else {
                op.width
            },
            dstHeight: if op.depth > 1 {
                op.destination_layer
            } else {
                op.height
            },
            WidthInBytes: op.width,
            Height: op.height,
            Depth: op.depth,
            ..Default::default()
        };
        // SAFETY: forwarded from caller contract.
        unsafe {
            submit.submit_peer_strided(&params, stream)?;
        }
    }

    Ok(())
}

/// Intra-process same-context CUDA copy backend reusing one least-priority background stream and
/// one normal-priority critical copy stream per device, routing same-device and peer-accessible
/// cross-device copies through [`CopyBatch`] (`cuMemcpyBatchAsync_v2`) / [`PitchedBatch`]
/// (`cuMemcpy3DBatchAsync_v2`) and falling back to context-explicit `cuMemcpyPeerAsync` /
/// `cuMemcpy3DPeerAsync` only for cross-device sources whose VMM mapping does not grant peer
/// access to the destination GPU.
pub(super) struct CudaCopyBackend {
    contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>,
    streams: Mutex<BTreeMap<DeviceId, DeviceCopyStreams>>,
    peer_caps: Mutex<BTreeMap<(DeviceId, DeviceId), bool>>,
    sm_copiers: Mutex<BTreeMap<DeviceId, Arc<Mutex<SmCopier>>>>,
}

impl CudaCopyBackend {
    pub(super) fn new(
        contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>,
        sm_copiers: BTreeMap<DeviceId, Arc<Mutex<SmCopier>>>,
    ) -> Self {
        Self {
            contexts,
            streams: Mutex::new(BTreeMap::new()),
            peer_caps: Mutex::new(BTreeMap::new()),
            sm_copiers: Mutex::new(sm_copiers),
        }
    }

    /// Ensures a per-device [`SmCopier`] exists for `device` when a background capability is
    /// available (used by `CudaRuntime::open_deferred` on its first background submission so
    /// subsequent critical switchover bursts launch SM copy kernels with zero VRAM allocation).
    fn ensure_sm_copier(&self, background: &Background, device: DeviceId) {
        if lock(&self.sm_copiers).contains_key(&device) {
            return;
        }
        if let Ok(copier) = SmCopier::new(background, device) {
            lock(&self.sm_copiers)
                .entry(device)
                .or_insert_with(|| Arc::new(Mutex::new(copier)));
        }
    }

    fn sm_copier_for(&self, device: DeviceId) -> Option<Arc<Mutex<SmCopier>>> {
        lock(&self.sm_copiers).get(&device).cloned()
    }

    fn can_access_peer_cached(&self, dst_device: DeviceId, src_device: DeviceId) -> Result<bool> {
        if dst_device == src_device {
            return Ok(true);
        }
        let key = (dst_device, src_device);
        if let Some(&cached) = lock(&self.peer_caps).get(&key) {
            return Ok(cached);
        }
        // Ensure both contexts are retained and symmetric `cuCtxEnablePeerAccess` has been run
        // before advertising peer batching capability.
        let _ = self.context_for(src_device)?;
        let _ = self.context_for(dst_device)?;
        let can_peer = dst_device.can_access_peer(src_device)?;
        lock(&self.peer_caps).insert(key, can_peer);
        Ok(can_peer)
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
        let background = Stream::with_transfer_priority(device)?;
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
        enable_peer_access_with_existing(device, &ctx, &contexts)?;
        contexts.insert(device, ctx.clone());
        Ok(ctx)
    }

    pub(super) fn clear(&self) {
        lock(&self.streams).clear();
        lock(&self.sm_copiers).clear();
    }

    /// Submits one destination device's chunk of [`Pitched`] copies on `stream`, returning every
    /// lease already handed to asynchronous CUDA work alongside the recorded completion [`Point`].
    ///
    /// Returning `held` even on error guarantees callers park every already-submitted lease behind
    /// `stream` before propagating the error.
    fn submit_device_ops<A: Access>(
        &self,
        drv: &crate::driver::Driver,
        target: (DeviceId, &Stream, &PrimaryContext, Option<&Mutex<SmCopier>>),
        device_ops: Vec<(DeviceId, Pitched<A>)>,
        options: (u32, bool, bool, Option<&Background>),
    ) -> (Vec<HeldLease>, Result<Point>) {
        let (dst_device, stream, dst_ctx, sm_copier) = target;
        let (batch_flags, trace_issue, trace_source, background) = options;
        let mut held = Vec::with_capacity(device_ops.len() * 2);
        let res = (|| {
            let _scope = stream.enter()?;

            // Cache unique source contexts and peer-batch capability once per destination device
            // rather than locking `self.contexts` on every op.
            let mut peer_batchable: BTreeMap<DeviceId, bool> = BTreeMap::new();
            let mut src_contexts: BTreeMap<DeviceId, PrimaryContext> = BTreeMap::new();

            let use_sm = background.is_none() && sm_copier.is_some();
            let mut sm_linear = SmCopyBatch::new();
            let mut batched_linear = CopyBatch::new();
            let mut batched_strided: PitchedBatch<A> = PitchedBatch::new();
            let mut peer_linear: Vec<(DeviceId, Pitched<A>)> = Vec::new();
            let mut peer_strided: Vec<(DeviceId, Pitched<A>)> = Vec::new();

            for (src_device, op) in device_ops {
                let use_batch = if src_device == dst_device {
                    true
                } else if op.source.is_accessible_from(dst_device) {
                    if let Some(&can) = peer_batchable.get(&src_device) {
                        can
                    } else {
                        let can = self.can_access_peer_cached(dst_device, src_device)?;
                        peer_batchable.insert(src_device, can);
                        can
                    }
                } else {
                    false
                };

                if use_batch {
                    if op.is_linear() {
                        let bytes = op.total_bytes() as u64;
                        let dst_lease = if op.destination.bytes() == bytes {
                            op.destination
                        } else {
                            op.destination.slice(0, bytes)?
                        };
                        let src_lease = if op.source.bytes() == bytes {
                            op.source
                        } else {
                            op.source.slice(0, bytes)?
                        };
                        if use_sm {
                            sm_linear.push(dst_lease, src_lease)?;
                        } else {
                            batched_linear.push(dst_lease, src_lease)?;
                        }
                    } else {
                        batched_strided.push(op)?;
                    }
                } else {
                    if let std::collections::btree_map::Entry::Vacant(slot) =
                        src_contexts.entry(src_device)
                    {
                        slot.insert(self.context_for(src_device)?);
                    }
                    if op.is_linear() {
                        peer_linear.push((src_device, op));
                    } else {
                        peer_strided.push((src_device, op));
                    }
                }
            }

            if use_sm {
                if let Some(copier_mutex) = sm_copier
                    && (!sm_linear.is_empty() || !batched_strided.is_empty())
                {
                    let mut copier = lock(copier_mutex);
                    if !sm_linear.is_empty() {
                        let mut rec = if trace_source {
                            copier.submit(&sm_linear, stream)?
                        } else {
                            copier.submit_paged(&sm_linear, stream)?
                        };
                        held.extend(rec.take_leases());
                    }
                    if !batched_strided.is_empty() {
                        let mut rec = if trace_source {
                            copier.submit_pitched(batched_strided.copies(), stream)?
                        } else {
                            copier.submit_pitched_paged(batched_strided.copies(), stream)?
                        };
                        held.extend(rec.take_leases());
                    }
                }
            } else {
                // Same-device and peer-accessible cross-device 1D copies via `CopyBatch`
                // (`cuMemcpyBatchAsync_v2`, coalesced and chunked by `COPY_BATCH_CAPACITY`).
                if !batched_linear.is_empty() {
                    let mut rec = batched_linear.submit_with(
                        stream,
                        batch_flags,
                        background,
                        trace_source,
                    )?;
                    held.extend(rec.take_leases());
                }

                // Same-device and peer-accessible cross-device 2D/3D strided copies via
                // `PitchedBatch` (`cuMemcpy3DBatchAsync_v2`, chunked by `COPY_BATCH_CAPACITY`).
                if !batched_strided.is_empty() {
                    let mut rec = batched_strided.submit_with(
                        stream,
                        batch_flags,
                        background,
                        trace_source,
                    )?;
                    held.extend(rec.take_leases());
                }
            }

            if !peer_linear.is_empty() || !peer_strided.is_empty() {
                // Hold every fallback operand's lease BEFORE tracing or submitting DMA so even a
                // mid-batch ledger error parks every already-traced lease behind `stream` via
                // `DrainOnError` instead of dropping it unobserved (`Rule::Return`).
                for (_, op) in peer_linear.iter().chain(&peer_strided) {
                    held.push(op.source.clone().into_held());
                    held.push(op.destination.clone().into_held());
                }

                if trace_issue {
                    let mut fallback_ops =
                        Vec::with_capacity(peer_linear.len() + peer_strided.len());
                    fallback_ops.extend(
                        peer_linear
                            .iter()
                            .chain(&peer_strided)
                            .map(|(dev, op)| (*dev, op.clone())),
                    );
                    let issue_ops = issue_ops_for_pitched(&fallback_ops, trace_source);
                    crate::trace::try_issue_batch(stream.raw(), &issue_ops)?;
                }

                // Fallback cross-device 1D (`cuMemcpyPeerAsync`) and 2D/3D strided
                // (`cuMemcpy3DPeerAsync`) copies when source VMM access does not include
                // `dst_device`. Submitted directly without `driver_gate` Side B.
                //
                // SAFETY: all peer operand leases were pushed into `held` above and stay pinned
                // until `CopyTicket` completes (or `drain` parks them on error); `dst_ctx` and all
                // `src_contexts` remain retained for the call.
                unsafe {
                    submit_peer_fallback_copies(
                        drv,
                        dst_ctx.raw(),
                        stream.handle(),
                        |src_device| src_contexts[&src_device].raw(),
                        &peer_linear,
                        &peer_strided,
                    )?;
                }
            }

            Point::record_blocking(stream)
        })();
        (held, res)
    }

    /// Submits one already-validated, coalesced chunk of [`Pitched`] copies fanned out by
    /// destination device stream and returns an [`Event<Pending>`] holding every submitted
    /// source/destination lease behind one blocking completion [`Point`] per touched stream.
    ///
    /// For critical multi-GPU fanout (`background.is_none()` and `by_dst.len() > 1`), destination
    /// GPUs submit concurrently via scoped threads so 4-GPU / 8-GPU handoff bursts do not
    /// serialize driver batch setup and event recording on one thread.
    ///
    /// Every stream that receives asynchronous DMA is registered with `drain` before submission so
    /// any partial failure parks all submitted leases behind their streams.
    fn submit_chunk<A: Access>(
        &self,
        ops: Vec<(DeviceId, DeviceId, Pitched<A>)>,
        priority: CopyPriority,
        background: Option<&Background>,
        trace_source: bool,
        drain: &mut DrainOnError,
    ) -> Result<Vec<Point>> {
        let mut by_dst: BTreeMap<DeviceId, Vec<(DeviceId, Pitched<A>)>> = BTreeMap::new();
        for (src_device, dst_device, op) in ops {
            if op.total_bytes() == 0 {
                continue;
            }
            by_dst.entry(dst_device).or_default().push((src_device, op));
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

        // Pre-resolve every destination stream, context, and optional per-device `SmCopier` and
        // register all streams with `drain` before spawning or submitting any DMA.
        let mut prepared = Vec::with_capacity(by_dst.len());
        for (dst_device, device_ops) in by_dst {
            let stream = self.stream_for(dst_device, priority)?;
            let dst_ctx = self.context_for(dst_device)?;
            if let Some(bg) = background {
                self.ensure_sm_copier(bg, dst_device);
            }
            let sm_copier = if background.is_none() {
                self.sm_copier_for(dst_device)
            } else {
                None
            };
            drain.track(&stream);
            prepared.push((dst_device, stream, dst_ctx, sm_copier, device_ops));
        }

        let outcomes: Vec<(Vec<HeldLease>, Result<Point>)> =
            if prepared.len() > 1 && background.is_none() {
                let mut iter = prepared.into_iter();
                let Some(first) = iter.next() else {
                    return Ok(Vec::new());
                };
                std::thread::scope(|scope| {
                    let handles: Vec<_> = iter
                        .map(|(dst_device, stream, dst_ctx, sm_copier, device_ops)| {
                            scope.spawn(move || {
                                self.submit_device_ops(
                                    drv,
                                    (dst_device, &stream, &dst_ctx, sm_copier.as_deref()),
                                    device_ops,
                                    (batch_flags, trace_issue, trace_source, None),
                                )
                            })
                        })
                        .collect();
                    let first_outcome = self.submit_device_ops(
                        drv,
                        (first.0, &first.1, &first.2, first.3.as_deref()),
                        first.4,
                        (batch_flags, trace_issue, trace_source, None),
                    );
                    let mut all = Vec::with_capacity(1 + handles.len());
                    all.push(first_outcome);
                    for handle in handles {
                        match handle.join() {
                            Ok(outcome) => all.push(outcome),
                            Err(_) => all.push((
                                Vec::new(),
                                Err(crate::Error::invalid(
                                    "per-device CopyEngine submit thread panicked",
                                )),
                            )),
                        }
                    }
                    all
                })
            } else {
                prepared
                    .into_iter()
                    .map(|(dst_device, stream, dst_ctx, sm_copier, device_ops)| {
                        self.submit_device_ops(
                            drv,
                            (dst_device, &stream, &dst_ctx, sm_copier.as_deref()),
                            device_ops,
                            (batch_flags, trace_issue, trace_source, background),
                        )
                    })
                    .collect()
            };

        // Always transfer every submitted lease into `drain.held` BEFORE propagating any error so
        // `DrainOnError::drop` parks all streams' leases safely.
        let mut points = Vec::with_capacity(outcomes.len());
        let mut first_error = None;
        for (held, res) in outcomes {
            drain.held.extend(held);
            match res {
                Ok(point) => points.push(point),
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }

        Ok(points)
    }

    /// Submits already-coalesced, row-sliced background `ops` in bounded [`COPY_BATCH_CAPACITY`]
    /// waves, draining each intermediate wave outside `driver_gate` so copy-engine pushbuffers
    /// never stall online serving steps. Context-explicit `cuMemcpyPeerAsync` /
    /// `cuMemcpy3DPeerAsync` fallbacks execute without acquiring process-wide `driver_gate` Side B.
    pub(super) fn submit_background<A: Access>(
        &self,
        background: &Background,
        ops: Vec<(DeviceId, DeviceId, Pitched<A>)>,
        trace_source: bool,
    ) -> Result<(CopyTicket, u64)> {
        if ops.is_empty() {
            return Ok((CopyTicket::completed(), 0));
        }
        let waves = super::partition_background_waves(ops);
        let wave_count = waves.len();
        for (idx, wave) in waves.into_iter().enumerate() {
            let mut drain = DrainOnError::new(wave.len() * 2);
            let points = self.submit_chunk(
                wave,
                CopyPriority::Background,
                Some(background),
                trace_source,
                &mut drain,
            )?;
            let is_last = idx + 1 == wave_count;
            if is_last {
                let held_leases = drain.disarm();
                return Ok((
                    CopyTicket::from_event(Event::pending_erased((), held_leases, points)),
                    wave_count as u64,
                ));
            }
            // Wait outside `driver_gate` while `drain` still pins every operand lease so the GPU
            // copy-engine pushbuffer drains cleanly before submitting the next wave.
            for point in points {
                point.wait()?;
            }
            let _ = drain.disarm();
        }
        Ok((CopyTicket::completed(), wave_count as u64))
    }

    /// Submits already-coalesced critical `ops` directly onto the destination device critical copy
    /// streams and returns a [`CopyTicket`] holding all operand leases behind every touched
    /// destination stream's completion point.
    pub(super) fn submit_critical<A: Access>(
        &self,
        ops: Vec<(DeviceId, DeviceId, Pitched<A>)>,
        trace_source: bool,
    ) -> Result<CopyTicket> {
        if ops.is_empty() {
            return Ok(CopyTicket::completed());
        }
        let mut drain = DrainOnError::new(ops.len() * 2);
        let points =
            self.submit_chunk(ops, CopyPriority::Critical, None, trace_source, &mut drain)?;
        let held_leases = drain.disarm();
        Ok(CopyTicket::from_event(Event::pending_erased(
            (),
            held_leases,
            points,
        )))
    }
}

/// Enables unidirectional peer access (`dst_dev -> src_dev`) when `dst_dev.can_access_peer(src_dev)`
/// holds, ignoring `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED`.
fn enable_peer_access_pair(
    drv: &crate::driver::Driver,
    dst_dev: DeviceId,
    dst_ctx: &PrimaryContext,
    src_dev: DeviceId,
    src_ctx: &PrimaryContext,
) -> Result<()> {
    if dst_dev == src_dev || !dst_dev.can_access_peer(src_dev)? {
        return Ok(());
    }
    let _guard = dst_ctx.enter()?;
    // SAFETY: `dst_ctx` is current on this thread and `src_ctx` is retained for the call.
    let status = unsafe { drv.ctx_enable_peer_access(src_ctx.raw(), 0) };
    if status != sys::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
        drv.check(status, "cuCtxEnablePeerAccess")?;
    }
    Ok(())
}

/// Enables symmetric peer access (`cuCtxEnablePeerAccess`) between a newly retained `(device, ctx)`
/// and every already-retained peer context in `existing`.
fn enable_peer_access_with_existing(
    device: DeviceId,
    ctx: &PrimaryContext,
    existing: &BTreeMap<DeviceId, PrimaryContext>,
) -> Result<()> {
    if existing.is_empty() {
        return Ok(());
    }
    let drv = driver()?;
    for (&peer_dev, peer_ctx) in existing {
        enable_peer_access_pair(drv, device, ctx, peer_dev, peer_ctx)?;
        enable_peer_access_pair(drv, peer_dev, peer_ctx, device, ctx)?;
    }
    Ok(())
}

/// Enables symmetric peer access (`cuCtxEnablePeerAccess`) once between every ordered pair of
/// local devices that report `can_access_peer == true`.
fn enable_local_peer_access(contexts: &BTreeMap<DeviceId, PrimaryContext>) -> Result<()> {
    if contexts.len() < 2 {
        return Ok(());
    }
    let drv = driver()?;
    let entries: Vec<(DeviceId, &PrimaryContext)> =
        contexts.iter().map(|(&dev, ctx)| (dev, ctx)).collect();
    for &(dst_dev, dst_ctx) in &entries {
        for &(src_dev, src_ctx) in &entries {
            enable_peer_access_pair(drv, dst_dev, dst_ctx, src_dev, src_ctx)?;
        }
    }
    Ok(())
}

/// Deduplicates `config.devices` while rejecting empty device lists.
fn normalize_cuda_devices(devices: &[DeviceId]) -> Result<Vec<DeviceId>> {
    if devices.is_empty() {
        return Err(crate::Error::invalid(
            "CudaRuntime requires at least one CUDA device",
        ));
    }
    let mut unique = Vec::with_capacity(devices.len());
    for &device in devices {
        if !unique.contains(&device) {
            unique.push(device);
        }
    }
    Ok(unique)
}

/// Resident single-process CUDA backend implementing [`DeviceRuntime`].
pub struct CudaRuntime {
    devices: Vec<DeviceId>,
    contexts: Arc<Mutex<BTreeMap<DeviceId, PrimaryContext>>>,
    slabs: SlabPool,
    copies: CopyEngine,
    latched_fault: Mutex<Option<(DeviceId, String)>>,
    shut_down: AtomicBool,
}

impl CudaRuntime {
    /// Opens a resident CUDA runtime over `config.devices`, retaining every device's primary
    /// context for the runtime's lifetime, enabling local peer-to-peer access across reachable
    /// device pairs, and pre-allocating any configured coarse slabs.
    ///
    /// # Errors
    ///
    /// Fails with [`crate::Error::InvalidArgument`] when `config.devices` is empty, or if
    /// primary-context retention, peer-access enablement, or slab preallocation fails.
    pub fn open(background: &Background, config: &RuntimeConfig) -> Result<Self> {
        let devices = normalize_cuda_devices(&config.devices)?;
        let mut contexts = BTreeMap::new();
        for &device in &devices {
            let ctx = PrimaryContext::retain(device)?;
            contexts.insert(device, ctx);
        }
        enable_local_peer_access(&contexts)?;
        let contexts = Arc::new(Mutex::new(contexts));

        let slabs = SlabPool::cuda(config.slab_bytes);
        for &(device, target_bytes) in &config.preallocate_bytes {
            slabs.preallocate(background, device, target_bytes)?;
        }

        let mut sm_copiers = BTreeMap::new();
        for &device in &devices {
            let copier = SmCopier::new(background, device)?;
            sm_copiers.insert(device, Arc::new(Mutex::new(copier)));
        }

        let copies = CopyEngine::cuda(Arc::clone(&contexts), sm_copiers);

        Ok(Self {
            devices,
            contexts,
            slabs,
            copies,
            latched_fault: Mutex::new(None),
            shut_down: AtomicBool::new(false),
        })
    }

    /// Opens a resident CUDA runtime over `config.devices` without eagerly retaining primary
    /// contexts during startup (used when an earlier epoch fills the GPU before Storage Server
    /// reclaim runs).
    ///
    /// Unlike the removed empty-device-list fallback, `config.devices` must be non-empty: every
    /// device remains tracked in [`DeviceRuntime::devices`], every lazily retained context enables
    /// symmetric P2P access with already-retained peers, and [`DeviceRuntime::ensure_peer_access`]
    /// enables P2P across every configured device once reclaim frees room.
    pub fn open_deferred(config: &RuntimeConfig) -> Result<Self> {
        let devices = normalize_cuda_devices(&config.devices)?;
        let contexts = Arc::new(Mutex::new(BTreeMap::new()));
        let slabs = SlabPool::cuda(config.slab_bytes);
        let copies = CopyEngine::cuda(Arc::clone(&contexts), BTreeMap::new());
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
            // `normalize_cuda_devices` guarantees `self.devices` is non-empty.
            let device = self.devices[0];
            return DeviceHealth::StickyFault {
                device,
                message: "CUDA primary contexts have already been reset".to_owned(),
            };
        }
        // Snapshot both startup-retained and lazily touched contexts so any GPU used by the copy
        // engine is checked for sticky device faults.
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

    fn granularity(&self, background: &Background, device: DeviceId) -> Result<usize> {
        PhysicalAllocation::granularity(background, device)
    }

    fn slab_pool(&self) -> &SlabPool {
        &self.slabs
    }

    fn copy_engine(&self) -> &CopyEngine {
        &self.copies
    }

    fn ensure_peer_access(&self) -> Result<()> {
        let mut contexts = lock(&self.contexts);
        for &device in &self.devices {
            if let std::collections::btree_map::Entry::Vacant(slot) = contexts.entry(device) {
                slot.insert(PrimaryContext::retain(device)?);
            }
        }
        enable_local_peer_access(&contexts)
    }

    fn shutdown(&self, background: &Background) -> Result<()> {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        self.copies.clear();
        self.slabs.clear();
        reclaim::flush(background)
    }

    unsafe fn reset_devices_on_exit(&self, background: &Background) -> Result<Vec<DeviceId>> {
        let _ = self.shutdown(background);
        let _ = reclaim::discard();
        // SAFETY: forwarded from caller's contract that no active slot or device thread remains.
        unsafe { PrimaryContext::reset_all() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_runtime_rejects_empty_device_list_for_eager_and_deferred_open() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let empty = RuntimeConfig::default();
            assert!(matches!(
                CudaRuntime::open(background, &empty),
                Err(crate::Error::InvalidArgument(_))
            ));
            assert!(matches!(
                CudaRuntime::open_deferred(&empty),
                Err(crate::Error::InvalidArgument(_))
            ));
        })
    }

    #[test]
    fn deferred_cuda_runtime_preserves_deduplicated_devices_without_empty_fallback() {
        let config = RuntimeConfig {
            devices: vec![DeviceId(0), DeviceId(2), DeviceId(0), DeviceId(1)],
            slab_bytes: None,
            preallocate_bytes: Vec::new(),
        };
        let rt = CudaRuntime::open_deferred(&config).expect("open deferred CUDA runtime");
        assert_eq!(rt.devices(), &[DeviceId(0), DeviceId(2), DeviceId(1)]);
        assert_eq!(rt.kind(), DeviceKind::Cuda);
    }

    #[derive(Debug, PartialEq, Eq)]
    struct RecordedLinearPeerCopy {
        dst_address: u64,
        dst_ctx: usize,
        src_address: u64,
        src_ctx: usize,
        bytes: usize,
        stream: usize,
    }

    #[derive(Debug, Default)]
    struct RecordedPeerSubmissions {
        linear: Mutex<Vec<RecordedLinearPeerCopy>>,
        strided: Mutex<Vec<(sys::CUDA_MEMCPY3D_PEER, usize)>>,
        fail_on_strided: bool,
    }

    impl PeerCopySubmit for RecordedPeerSubmissions {
        unsafe fn submit_peer_linear(
            &self,
            dst_address: u64,
            dst_ctx: crate::driver::Handle,
            src_address: u64,
            src_ctx: crate::driver::Handle,
            bytes: usize,
            stream: crate::driver::Handle,
        ) -> Result<()> {
            lock(&self.linear).push(RecordedLinearPeerCopy {
                dst_address,
                dst_ctx: dst_ctx as usize,
                src_address,
                src_ctx: src_ctx as usize,
                bytes,
                stream: stream as usize,
            });
            Ok(())
        }

        unsafe fn submit_peer_strided(
            &self,
            params: &sys::CUDA_MEMCPY3D_PEER,
            stream: crate::driver::Handle,
        ) -> Result<()> {
            if self.fail_on_strided {
                return Err(crate::Error::invalid(
                    "injected cuMemcpy3DPeerAsync failure",
                ));
            }
            lock(&self.strided).push((*params, stream as usize));
            Ok(())
        }
    }

    fn test_lease(owner: &Arc<()>, address: u64, bytes: usize) -> crate::Lease {
        let range = crate::DeviceRange::new(crate::DevicePtr::from_address(address), bytes);
        // SAFETY: pure-CPU test lease never dereferenced on any device.
        unsafe { crate::Lease::new(Arc::clone(owner), range) }
    }

    #[test]
    fn peer_fallback_copies_bypass_driver_gate_while_preserving_1d_and_3d_descriptors() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let src_owner = Arc::new(());
            let dst_owner = Arc::new(());
            let dst_ctx = 0xD000_usize as crate::driver::Handle;
            let src_ctx_1 = 0x5100_usize as crate::driver::Handle;
            let src_ctx_2 = 0x5200_usize as crate::driver::Handle;
            let stream = 0xCAFE_usize as crate::driver::Handle;

            let linear_op = Pitched::linear(
                test_lease(&dst_owner, 0x2000_0000, 4096),
                test_lease(&src_owner, 0x1000_0000, 4096),
            )
            .expect("valid 1D op");
            let single_row_2d = Pitched {
                destination: test_lease(&dst_owner, 0x2010_0000, 256),
                destination_pitch: 512,
                destination_layer: 1,
                source: test_lease(&src_owner, 0x1010_0000, 256),
                source_pitch: 1024,
                source_layer: 1,
                width: 256,
                height: 1,
                depth: 1,
            };
            let multi_row_2d = Pitched {
                destination: test_lease(&dst_owner, 0x2020_0000, 3 * 512 + 256),
                destination_pitch: 512,
                destination_layer: 4,
                source: test_lease(&src_owner, 0x1020_0000, 3 * 1024 + 256),
                source_pitch: 1024,
                source_layer: 4,
                width: 256,
                height: 4,
                depth: 1,
            };
            let strided_3d = Pitched {
                destination: test_lease(&dst_owner, 0x2030_0000, 2 * 6 * 512),
                destination_pitch: 512,
                destination_layer: 6,
                source: test_lease(&src_owner, 0x1030_0000, 2 * 8 * 1024),
                source_pitch: 1024,
                source_layer: 8,
                width: 256,
                height: 3,
                depth: 2,
            };

            let peer_linear = vec![(DeviceId(1), linear_op)];
            let peer_strided = vec![
                (DeviceId(1), single_row_2d),
                (DeviceId(2), multi_row_2d),
                (DeviceId(2), strided_3d),
            ];
            let recorder = RecordedPeerSubmissions::default();

            // Hold foreground `driver_gate` Side A (`GroupMode::Eager`) on the calling thread so
            // any accidental `driver_gate::enter_driver_op` inside peer-copy submission fails
            // immediately with `GateError::DriverOpWhileSubmit`.
            {
                let _foreground_group =
                    crate::driver_gate::GroupHold::enter(crate::driver_gate::GroupMode::Eager);
                assert_eq!(
                    crate::driver_gate::try_enter_driver_op(background, "cuLibraryLoadData").err(),
                    Some(crate::driver_gate::GateError::DriverOpWhileSubmit),
                    "cuLibraryLoadData and VMM mutations must remain gated behind driver_gate Side B"
                );

                // SAFETY: pure-CPU recorder never dereferences pointers or device handles.
                unsafe {
                    submit_peer_fallback_copies(
                        &recorder,
                        dst_ctx,
                        stream,
                        |dev| match dev {
                            DeviceId(1) => src_ctx_1,
                            DeviceId(2) => src_ctx_2,
                            other => panic!("unexpected source device {other:?}"),
                        },
                        &peer_linear,
                        &peer_strided,
                    )
                    .expect("peer fallback copies must not acquire driver_gate Side B");
                }
            }

            let linear = lock(&recorder.linear);
            assert_eq!(
                linear.as_slice(),
                &[RecordedLinearPeerCopy {
                    dst_address: 0x2000_0000,
                    dst_ctx: 0xD000,
                    src_address: 0x1000_0000,
                    src_ctx: 0x5100,
                    bytes: 4096,
                    stream: 0xCAFE,
                }]
            );
            drop(linear);

            let strided = lock(&recorder.strided);
            assert_eq!(strided.len(), 3);

            // height == 1, depth == 1 -> pitches clamp to width and heights to 1.
            let (p0, s0) = strided[0];
            assert_eq!(s0, 0xCAFE);
            assert_eq!(p0.srcMemoryType, sys::CU_MEMORYTYPE_DEVICE);
            assert_eq!(p0.dstMemoryType, sys::CU_MEMORYTYPE_DEVICE);
            assert_eq!(p0.srcDevice, 0x1010_0000);
            assert_eq!(p0.dstDevice, 0x2010_0000);
            assert_eq!(p0.srcContext as usize, 0x5100);
            assert_eq!(p0.dstContext as usize, 0xD000);
            assert_eq!(p0.srcPitch, 256);
            assert_eq!(p0.dstPitch, 256);
            assert_eq!(p0.srcHeight, 1);
            assert_eq!(p0.dstHeight, 1);
            assert_eq!(p0.WidthInBytes, 256);
            assert_eq!(p0.Height, 1);
            assert_eq!(p0.Depth, 1);

            // height > 1, depth == 1 -> explicit row pitches, height == op.height.
            let (p1, _) = strided[1];
            assert_eq!(p1.srcContext as usize, 0x5200);
            assert_eq!(p1.srcPitch, 1024);
            assert_eq!(p1.dstPitch, 512);
            assert_eq!(p1.srcHeight, 4);
            assert_eq!(p1.dstHeight, 4);
            assert_eq!(p1.WidthInBytes, 256);
            assert_eq!(p1.Height, 4);
            assert_eq!(p1.Depth, 1);

            // depth > 1 -> explicit layer heights (`source_layer` / `destination_layer`).
            let (p2, _) = strided[2];
            assert_eq!(p2.srcPitch, 1024);
            assert_eq!(p2.dstPitch, 512);
            assert_eq!(p2.srcHeight, 8);
            assert_eq!(p2.dstHeight, 6);
            assert_eq!(p2.WidthInBytes, 256);
            assert_eq!(p2.Height, 3);
            assert_eq!(p2.Depth, 2);
            drop(strided);

            // Error propagation on strided peer failure.
            let failing = RecordedPeerSubmissions {
                fail_on_strided: true,
                ..Default::default()
            };
            // SAFETY: pure-CPU recorder never dereferences pointers or device handles.
            let err = unsafe {
                submit_peer_fallback_copies(
                    &failing,
                    dst_ctx,
                    stream,
                    |_| src_ctx_1,
                    &[],
                    &peer_strided[..1],
                )
            };
            assert!(matches!(err, Err(crate::Error::InvalidArgument(_))));
        });
    }
}

//! Stream-ordered publisher from `MutableArena` (`arena_rw`) into hardware read-only
//! `ImmutableArena` (`arena_ro`) via the base-private `immut_rw` `Lease<ReadWrite>` alias.
//!
//! Locked to the shared [`platform::SmCopier`] batched SM copy kernel (`pdl: false` unconditionally)
//! per the GB200 hardware gate: intra-GPU D2D `cuMemcpyBatchAsync_v2` falls back to SM on driver
//! 580.82.07 and breaches TTFT/P2P redlines, whereas `SmCopier` publishes 61.4 MiB in ~26 µs with
//! zero P2P interference and full static CUDA graph compatibility.
//!
//! Ordering invariants enforced here:
//! 1. **Trial isolation**: while a trial generation is active (`trial_generation == Some(gen)`),
//!    any [`PublishOp`] tagged with `gen` is refused before any GPU work is issued — trial blocks
//!    stay in `MutableArena` and never cross into `ImmutableArena` before `generation::commit`.
//! 2. **Write-after-write hazard drain**: before overwriting any destination byte range in
//!    `immut_rw`, every prior in-flight `Event<Pending>` lease overlapping that range is drained.
//! 3. **Cross-stream ordering without host stalls**: `E_ready` is recorded on `compute_stream`
//!    before `copy_stream` waits on `E_ready` and launches `SmCopier` (`pdl: false`), and
//!    `E_published` is recorded on `copy_stream` before `compute_stream` waits on `E_published`.

use std::collections::VecDeque;

use platform::{CudaEvent, DeviceId, Event, EventFlags, Pending, SmCopier, SmCopyBatch, Stream};
use storage::runtime::Page;

use super::PerPage;
use super::arena::Arena;
use super::layout::CacheLayout;
use crate::error::{Error, Result};

/// Device descriptor ring size for the publisher's [`SmCopier`] (256 KiB = 10,922 `SmCopyDesc`
/// entries per launch, covering an entire 64 KiB-aligned multi-block publish batch in one launch).
pub(crate) const PUBLISHER_RING_BYTES: usize = 256 << 10;

/// One logical block publication from `MutableArena` (`arena_rw`) into `ImmutableArena`
/// (`arena_ro`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishOp {
    /// Source page in `MutableArena` (`arena_rw`-relative byte offset and byte length).
    pub src: Page,
    /// Destination page in `ImmutableArena` (`arena_ro`-relative byte offset and byte length).
    pub dst: Page,
    /// Kernel generation that produced `src`. Refused while `generation` is in an uncommitted
    /// trial.
    pub generation: u64,
}

impl PublishOp {
    /// A publication op for a committed (non-trial) generation `0`.
    pub const fn new(src: Page, dst: Page) -> Self {
        Self {
            src,
            dst,
            generation: 0,
        }
    }

    /// A publication op tagged with the producing kernel `generation`.
    pub const fn for_generation(src: Page, dst: Page, generation: u64) -> Self {
        Self {
            src,
            dst,
            generation,
        }
    }
}

/// Summary of one submitted publish batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishResult {
    /// Number of logical block ops published.
    pub published: usize,
    /// Total KV/state payload bytes published (excluding per-page flag/scale metadata).
    pub bytes: u64,
    /// Monotonic publication sequence number for [`Publisher::poll_published`] /
    /// [`Publisher::wait_published`] before releasing `src` in `MutableArena`.
    pub seq: u64,
}

/// One in-flight publish batch tracked for WAW hazard draining before reusing `immut_rw` ranges.
struct InFlightPublish {
    seq: u64,
    dst_ranges: Vec<(u64, u64)>,
    pending: Event<Pending>,
}

/// Device resources backing a live [`Publisher`].
struct DevicePublisher {
    copier: SmCopier,
    copy_stream: Stream,
    e_ready: CudaEvent,
    e_published: CudaEvent,
    /// In-flight publish batches in submission order. Each `Event<Pending>` retains the
    /// `Lease<ReadWrite>` (`immut_rw`), source `Lease` (`MutableArena`), and per-page metadata
    /// leases until `copy_stream` completes.
    in_flight: VecDeque<InFlightPublish>,
}

/// Stream-ordered `MutableArena -> ImmutableArena` publisher locked to [`SmCopier`].
pub(crate) struct Publisher {
    device: Option<DevicePublisher>,
    /// Active uncommitted trial generation whose blocks must not cross into `ImmutableArena`.
    trial_generation: Option<u64>,
    next_seq: u64,
    completed_seq: u64,
}

impl Publisher {
    /// A host-only publisher for meta arenas or modes that never publish (`"off"`).
    pub(crate) fn none() -> Self {
        Self {
            device: None,
            trial_generation: None,
            next_seq: 1,
            completed_seq: 0,
        }
    }

    /// A device publisher on `device` owning a dedicated `copy_stream`, `E_ready`/`E_published`
    /// events, and an [`SmCopier`] locked to `batched_sm_copy` (`pdl: false`), with its device
    /// descriptor ring allocated from `device`'s ledger-accounted private VMM region.
    pub(crate) fn new(device: DeviceId) -> Result<Self> {
        let ring = platform::private::allocate(device, PUBLISHER_RING_BYTES)?;
        let copier = SmCopier::with_device_ring(device, ring.lease())?;
        // Async `kv_rw -> kv_ro` promotion runs at least priority so live serving decode kernels
        // (`serving_priority`) retain strict GPU scheduling priority.
        let copy_stream = Stream::with_least_priority(device)?;
        let e_ready = CudaEvent::new(EventFlags::default());
        let e_published = CudaEvent::new(EventFlags::default());
        Ok(Self {
            device: Some(DevicePublisher {
                copier,
                copy_stream,
                e_ready,
                e_published,
                in_flight: VecDeque::new(),
            }),
            trial_generation: None,
            next_seq: 1,
            completed_seq: 0,
        })
    }

    /// Marks `generation` as an uncommitted trial: any [`PublishOp`] tagged with `generation` is
    /// refused until [`Self::commit_trial`] or [`Self::rollback_trial`].
    pub(crate) fn begin_trial(&mut self, generation: u64) {
        self.trial_generation = Some(generation);
    }

    /// Lifts the trial publication barrier once `generation::commit` succeeds.
    pub(crate) fn commit_trial(&mut self, generation: u64) {
        if self.trial_generation == Some(generation) {
            self.trial_generation = None;
        }
    }

    /// Lifts the trial publication barrier after `generation` rolls back and its `MutableState` is
    /// discarded.
    pub(crate) fn rollback_trial(&mut self, generation: u64) {
        if self.trial_generation == Some(generation) {
            self.trial_generation = None;
        }
    }

    /// Exposes the underlying [`SmCopier`] for intra-GPU copy-on-publish and page-move batches so
    /// every dual-arena device copy shares the same SM copy kernel and descriptor staging.
    pub(crate) fn copier_mut(&mut self) -> Option<&mut SmCopier> {
        self.device.as_mut().map(|dev| &mut dev.copier)
    }

    /// Polls completed in-flight publishes and frees their retained [`Event<Pending>`] leases
    /// without blocking.
    pub(crate) fn reclaim_completed(&mut self) -> Result<()> {
        let Some(dev) = &mut self.device else {
            return Ok(());
        };
        while let Some(entry) = dev.in_flight.front_mut() {
            if !entry.pending.is_complete()? {
                break;
            }
            self.completed_seq = self.completed_seq.max(entry.seq);
            dev.in_flight.pop_front();
        }
        dev.copier.reclaim_completed()?;
        Ok(())
    }

    /// Returns whether publication sequence `seq` has completed on the device (safe to release
    /// `src` pages in `MutableArena`).
    pub(crate) fn poll_published(&mut self, seq: u64) -> Result<bool> {
        self.reclaim_completed()?;
        Ok(seq <= self.completed_seq)
    }

    /// Waits until publication sequence `seq` has completed on the device.
    pub(crate) fn wait_published(&mut self, seq: u64) -> Result<()> {
        if seq <= self.completed_seq {
            return Ok(());
        }
        let Some(dev) = &mut self.device else {
            self.completed_seq = self.completed_seq.max(seq);
            return Ok(());
        };
        while let Some(entry) = dev.in_flight.pop_front() {
            entry.pending.wait()?;
            self.completed_seq = self.completed_seq.max(entry.seq);
            if entry.seq >= seq {
                break;
            }
        }
        dev.copier.reclaim_completed()?;
        Ok(())
    }

    /// Non-blocking check: advances completed in-flight publish batches and returns whether zero
    /// publish operations remain in flight.
    pub(crate) fn is_drained(&mut self) -> Result<bool> {
        self.poll_published(u64::MAX)?;
        Ok(self.device.as_ref().is_none_or(|d| d.in_flight.is_empty()))
    }

    /// Drains every in-flight publish batch (e.g. before shrinking/migrating `ImmutableArena`).
    pub(crate) fn drain(&mut self) -> Result<()> {
        let Some(dev) = &mut self.device else {
            return Ok(());
        };
        while let Some(entry) = dev.in_flight.pop_front() {
            entry.pending.wait()?;
            self.completed_seq = self.completed_seq.max(entry.seq);
        }
        dev.copier.reclaim_completed()?;
        Ok(())
    }

    /// Publishes `ops` from `MutableArena` (`src`) into `ImmutableArena` (`dst`) via `immut_rw`
    /// using [`SmCopier`] (`pdl: false`), ordered after `compute_stream` via `E_ready` and before
    /// subsequent `compute_stream` reads via `E_published`.
    ///
    /// Also copies per-page `written` flags and FP8 `scales` for appended-class blocks in the same
    /// batched SM kernel launch.
    ///
    /// # Errors
    ///
    /// Refuses any op produced by an uncommitted trial generation, mismatched src/dst byte sizes,
    /// pages outside `MutableArena`/`ImmutableArena` held bounds, or any driver error.
    pub(crate) fn publish(
        &mut self,
        ops: &[PublishOp],
        arena: &Arena,
        layout: &CacheLayout,
        per_page: &[PerPage],
        compute_stream: Option<&Stream>,
    ) -> Result<PublishResult> {
        if ops.is_empty() {
            return Ok(PublishResult {
                published: 0,
                bytes: 0,
                seq: self.completed_seq,
            });
        }

        // Validate every op upfront before draining or launching anything.
        let mut total_bytes = 0u64;
        let mut dst_ranges = Vec::with_capacity(ops.len());
        let mut resolved = Vec::with_capacity(ops.len());
        for op in ops {
            if let Some(trial) = self.trial_generation
                && op.generation == trial
            {
                return Err(Error::State(
                    "trial blocks must stay in MutableArena and never publish to ImmutableArena \
                     before generation::commit",
                ));
            }
            if op.src.bytes == 0 || op.src.bytes != op.dst.bytes {
                return Err(Error::Invalid(format!(
                    "publish requires matching non-zero src ({}) and dst ({}) bytes",
                    op.src.bytes, op.dst.bytes
                )));
            }
            let src_off = arena.mutable_offset(op.src.offset, op.src.bytes)?;
            let dst_off = arena.immutable_offset(op.dst.offset, op.dst.bytes)?;
            total_bytes = total_bytes
                .checked_add(op.src.bytes)
                .ok_or_else(|| Error::Invalid("publish byte count overflow".into()))?;
            dst_ranges.push((dst_off, dst_off + op.dst.bytes));
            resolved.push((src_off, dst_off, op.src.bytes));
        }

        let seq = self.next_seq;
        self.next_seq += 1;

        let (Some(dev), Some(compute_stream)) = (&mut self.device, compute_stream) else {
            // Host-only / meta arena: all invariants validated above.
            self.completed_seq = seq;
            return Ok(PublishResult {
                published: ops.len(),
                bytes: total_bytes,
                seq,
            });
        };

        // Reclaim completed batches and wait-drain any in-flight `Event<Pending>` whose `immut_rw`
        // destination range overlaps a destination in this batch (prevents WAW hazard when an
        // evicted `ImmutableArena` address is reused).
        while let Some(entry) = dev.in_flight.front_mut() {
            if !entry.pending.is_complete()? {
                break;
            }
            self.completed_seq = self.completed_seq.max(entry.seq);
            dev.in_flight.pop_front();
        }
        let mut last_overlap: Option<usize> = None;
        for (idx, entry) in dev.in_flight.iter().enumerate() {
            if ranges_overlap(&entry.dst_ranges, &dst_ranges) {
                last_overlap = Some(idx);
            }
        }
        if let Some(drain_through) = last_overlap {
            for _ in 0..=drain_through {
                if let Some(entry) = dev.in_flight.pop_front() {
                    entry.pending.wait()?;
                    self.completed_seq = self.completed_seq.max(entry.seq);
                }
            }
        }

        // Build one batched SM copy (`pdl: false` enforced by `SmCopier`) carrying all KV/state
        // blocks (`MutableArena` Lease -> `immut_rw` Lease<ReadWrite>) plus appended per-page
        // metadata.
        let mut batch = SmCopyBatch::new();
        for &(src_off, dst_off, bytes) in &resolved {
            let dst_write = arena.write_lease_at(dst_off, bytes)?;
            let src_read = arena.range(src_off, bytes)?;
            batch.push(dst_write, src_read)?;

            for meta in per_page {
                let Some((_, appended)) = layout.appended().find(|(class, _)| *class == meta.class)
                else {
                    continue;
                };
                if appended.block_bytes() != bytes
                    || !src_off.is_multiple_of(appended.align)
                    || !dst_off.is_multiple_of(appended.align)
                {
                    continue;
                }
                if appended.bytes == appended.align && appended.layers > 0 {
                    let src_idx = src_off / appended.align;
                    let dst_idx = dst_off / appended.align;
                    meta.push_sm_move_range(
                        &mut batch,
                        dst_idx,
                        src_idx,
                        u64::from(appended.layers),
                    )?;
                } else {
                    for layer in 0..appended.layers {
                        let layer_off = appended.layer_offset(layer);
                        let src_idx = (src_off + layer_off) / appended.align;
                        let dst_idx = (dst_off + layer_off) / appended.align;
                        meta.push_sm_move(&mut batch, dst_idx, src_idx)?;
                    }
                }
            }
        }

        // Stream ordering: compute_stream -> E_ready -> copy_stream (SmCopier, pdl=false) ->
        // E_published -> compute_stream. Zero host stall on the hot path.
        dev.e_ready.record(compute_stream)?;
        let issued = dev.copier.submit_ordered(
            &batch,
            &dev.copy_stream,
            Some(&dev.e_ready),
            Some(&dev.e_published),
        )?;
        compute_stream.wait_event(&dev.e_published)?;

        let pending = issued.record()?;
        dev.in_flight.push_back(InFlightPublish {
            seq,
            dst_ranges,
            pending,
        });

        Ok(PublishResult {
            published: ops.len(),
            bytes: total_bytes,
            seq,
        })
    }
}

/// Whether any half-open interval `[a0, a1)` in `lhs` overlaps any `[b0, b1)` in `rhs`.
pub(crate) fn ranges_overlap(lhs: &[(u64, u64)], rhs: &[(u64, u64)]) -> bool {
    lhs.iter()
        .any(|&(a0, a1)| rhs.iter().any(|&(b0, b1)| a0 < b1 && b0 < a1))
}

#[cfg(test)]
mod tests {
    use super::ranges_overlap;

    #[test]
    fn ranges_overlap_checks_half_open_intervals() {
        assert!(!ranges_overlap(&[(0, 64)], &[(64, 128)]));
        assert!(ranges_overlap(&[(0, 64)], &[(63, 128)]));
        assert!(ranges_overlap(&[(128, 256)], &[(0, 64), (200, 300)]));
        assert!(!ranges_overlap(&[], &[(0, 64)]));
    }
}

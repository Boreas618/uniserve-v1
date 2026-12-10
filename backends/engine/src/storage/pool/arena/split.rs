//! Detached out-of-lock VMM segment release, restore, import, and initial split setup.
//!
//! Work packets (`SplitRelease`, `SplitRestore`) are prepared under `KvStorage`'s lock and executed
//! outside it so in-flight GPU work drains and VMM unmap/remap chunks interleave cleanly with live
//! serving steps.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use hlse_core::dual_pool::{DualPool, DualPoolInput, Subregion};
use hlse_core::machine::Machine;
use platform::{DeviceId, Event, Recording, SegmentKind, Stream};
use proto::config::WriteProtection;
use service::lock;

use super::dual::DualShell;
use super::extent::Extent;
use super::{ARENA, ArenaProtection, SPARES, Segments};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::exclusive::{
    CachePlaneRun, CacheSegment, ExclusiveStorage, SegmentPart, SegmentedConfig,
};
use crate::storage::pool::segments::PlaneSegment;

/// Target segmented storage shared by [`SplitRelease`] and [`SplitRestore`].
pub(super) struct SegmentTarget {
    pub(super) device: DeviceId,
    pub(super) peers: Vec<DeviceId>,
    pub(super) parts: Vec<SegmentPart>,
    pub(super) storage: Arc<Storage>,
    pub(super) dual: bool,
}

impl SegmentTarget {
    /// Builds a [`SegmentedConfig`] for releasing, restoring, or importing parts without reserving
    /// new address space.
    pub(super) fn segmented_config(&self) -> SegmentedConfig<'_> {
        SegmentedConfig {
            name: ARENA,
            device: self.device,
            parts: &self.parts,
            access: &self.peers,
            spares: &[],
            dual: self.dual,
        }
    }
}

/// Mode-specific segment teardown actions for [`SplitRelease`].
pub(super) enum ReleaseMode {
    /// Single-arena mode (`"off"`): unmap tail segments directly.
    Single,
    /// Dual-arena mode (`"always"`): optionally release parked free handles and park borrowed peer
    /// tail handles before unmapping owned segments.
    Dual {
        /// Borrowed peer tail `(start, count, park_front)` to park back into `DualMapping::parked`.
        park_tail: Option<(usize, usize, bool)>,
        /// Parked free-pool indices to release (matches `DualPool::detach` Step 1).
        release_parked_indices: Vec<usize>,
    },
}

/// Extent-drain target awaited by [`SplitRelease::run`] before unmapping physical segments.
pub(super) struct ExtentWait {
    pub(super) extent: Extent,
    pub(super) held: u64,
    pub(super) wait_ro: bool,
}

/// Detached segment-release work returned by [`super::Arena::detach_release_subregion`].
pub(crate) struct SplitRelease {
    pub(super) target: SegmentTarget,
    pub(super) mode: ReleaseMode,
    /// Mapped VA segment indices to unmap paired 1-to-1 with each slot's retained Storage Server
    /// `parts` index (`Some(part_index)` when retained, `None` when unretained).
    ///
    /// Keeping each mapped VA slot paired directly with its `part_index` preserves strict
    /// unmap-before-unretain ordering per chunk even after dual-arena migrations where a handle's
    /// original `part_index` differs from its current VA slot index.
    pub(super) mapped_segments: Vec<(usize, Option<usize>)>,
    /// Retained Storage Server `parts` indices for already-parked free-pool handles released in
    /// Step 1 (`ReleaseMode::Dual::release_parked_indices`), unretained in bounded chunks after
    /// their local handles are dropped.
    pub(super) parked_key_parts: Vec<usize>,
    pub(super) first: u32,
    pub(super) units: u32,
    /// The arena's extent, already shrunk to `held` bytes: the launches issued before it shrank
    /// may still lease the units given back.
    pub(super) wait: ExtentWait,
    /// In-flight GPU publish/fill/copy `Event<Pending>` handles detached from `KvStorage` so
    /// [`Self::run`] awaits and releases their leases outside `KvStorage`'s mutex before
    /// `Extent::wait_returned` / `wait_ro_returned`.
    pub(super) pending_work: Mutex<Vec<platform::Event<platform::Pending>>>,
}

/// How long a give-back waits for the launches that still lease its units: a replay or an eager
/// forward ends in milliseconds, so one that has not ended by then is stuck, and the give-back is
/// refused rather than unmap memory it may still write.
const RETURN_BOUND: Duration = Duration::from_secs(60);

impl SplitRelease {
    /// Attaches in-flight GPU work whose `Extent` and storage leases must be awaited and dropped
    /// before [`Self::run`] waits for `Extent` lease drainage.
    pub(crate) fn with_pending_work(&mut self, work: Vec<platform::Event<platform::Pending>>) {
        self.pending_work
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(work);
    }

    /// Waits for every launch that still leases the units given back, then executes the ordered
    /// `DualPool::detach` physical teardown (parked free handles -> borrowed peer tail park ->
    /// owned mapped segments unmap & key drop).
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let began = std::time::Instant::now();
        // Wait and drop detached in-flight GPU fills/copies outside `KvStorage`'s mutex so their
        // `Extent` leases return before `wait_returned` / `wait_ro_returned`.
        let pending = std::mem::take(
            &mut *self
                .pending_work
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for work in pending {
            work.wait()?;
        }
        if self.wait.wait_ro {
            self.wait
                .extent
                .wait_ro_returned(self.wait.held, RETURN_BOUND)?;
        } else {
            self.wait
                .extent
                .wait_returned(self.wait.held, RETURN_BOUND)?;
        }
        let (parked_count, parked_back) = match &self.mode {
            ReleaseMode::Single => (0usize, 0usize),
            ReleaseMode::Dual {
                park_tail,
                release_parked_indices,
            } => {
                // Step 1 (matching `DualPool::detach`): release subregion-owned parked handles first.
                if !release_parked_indices.is_empty() {
                    self.target
                        .storage
                        .release_parked_indices(release_parked_indices)?;
                }
                // Step 2: drain active `LocalCopy` leases and park borrowed peer tail handles back
                // into `DualMapping::parked` in one batched VMM call.
                let mut parked_back = 0usize;
                if let Some((start, count, park_front)) = *park_tail {
                    let range_indices: Vec<usize> = (start..start + count).collect();
                    self.target
                        .storage
                        .prepare_unmap_segments(&range_indices, false)?;
                    self.target
                        .storage
                        .park_range(start, count, park_front, true)?;
                    parked_back = count;
                }
                (release_parked_indices.len(), parked_back)
            }
        };
        // Step 3: unmap subregion-owned mapped tail segments and drop all corresponding Storage
        // Server keys (both parked-only and mapped) in one coalesced VMM + retention update.
        if !self.mapped_segments.is_empty() || !self.parked_key_parts.is_empty() {
            let config = self.target.segmented_config();
            let segs: Vec<usize> = self.mapped_segments.iter().map(|&(idx, _)| idx).collect();
            let mut keys: Vec<usize> =
                Vec::with_capacity(self.parked_key_parts.len() + self.mapped_segments.len());
            keys.extend_from_slice(&self.parked_key_parts);
            for &(_, key_part) in &self.mapped_segments {
                if let Some(key_idx) = key_part {
                    keys.push(key_idx);
                }
            }
            if !segs.is_empty() {
                self.target.storage.prepare_unmap_segments(&segs, true)?;
            }
            owner.release_segments_with_keys(&config, &self.target.storage, &segs, &keys)?;
        }

        tracing::info!(
            first = self.first,
            segments = self.mapped_segments.len(),
            parked = parked_count,
            parked_back,
            units = self.units,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "gave back segments of the arena"
        );
        Ok(())
    }
}

/// Mode-specific segment restoration behavior for [`SplitRestore`].
#[derive(Clone, Copy, Debug)]
pub(super) enum RestoreMode {
    /// Single-arena mode (`"off"`).
    Single,
    /// Dual-arena mode (`"always"`).
    Dual {
        /// Whether restored segments belong to hardware read-only `ImmutableArena`.
        immutable: bool,
        /// When `Some(front)`, park newly created handles into `DualMapping::parked` right after
        /// creation (`front` selects front/back) instead of leaving them mapped directly.
        park_into_free: Option<bool>,
    },
}

/// Detached segment-restore work returned by [`super::Arena::prepare_restore_subregion`].
pub(crate) struct SplitRestore {
    pub(super) target: SegmentTarget,
    pub(super) mode: RestoreMode,
    pub(super) indices: Vec<usize>,
    pub(super) from: u32,
    pub(super) count: u32,
    /// The byte range of the arena the segments hold.
    pub(super) range: (u64, u64),
}

impl SplitRestore {
    /// The held-segment count to commit once [`Self::run`] succeeds.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Whether [`Self::run`] parks restored handles into `free_slots` (`Some(front)`) rather than
    /// leaving them mapped directly (`None`).
    pub(crate) fn parked(&self) -> Option<bool> {
        match self.mode {
            RestoreMode::Single => None,
            RestoreMode::Dual { park_into_free, .. } => park_into_free,
        }
    }

    /// Exact `Segments::parts` indices created (and published to Storage Server) by [`Self::run`].
    pub(crate) fn part_indices(&self) -> &[usize] {
        &self.indices
    }

    /// Creates the segments again at their addresses in one atomic Storage Server + VMM batch,
    /// then either parks them into the free pool (`park_into_free.is_some()`) or zeroes them on
    /// `stream` and synchronizes it (via `Lease<ReadWrite>` for hardware-RO `DualReadOnly`
    /// segments). Any failure rolls back every restored/parked segment atomically.
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage, stream: &Stream) -> Result<()> {
        let began = std::time::Instant::now();
        let config = self.target.segmented_config();

        let (dual_ro, park_into_free) = match self.mode {
            RestoreMode::Single => (false, None),
            RestoreMode::Dual {
                immutable,
                park_into_free,
            } => (immutable, park_into_free),
        };

        owner.restore_segments(&config, &self.target.storage, &self.indices)?;

        if let Some(park_front) = park_into_free {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for &index in &self.indices {
                match runs.last_mut() {
                    Some((start, len)) if *start + *len == index => *len += 1,
                    _ => runs.push((index, 1)),
                }
            }
            // When parking at the front (`Immutable`), process runs in reverse with
            // `reverse = true` so `DualMapping::parked` preserves ascending `handle_id` order
            // matching `DualPool::free_slots`.
            if park_front {
                runs.reverse();
            }
            let mut parked = 0usize;
            let park_res: Result<()> = (|| {
                for &(start, len) in &runs {
                    self.target
                        .storage
                        .park_range(start, len, park_front, park_front)?;
                    parked += len;
                }
                Ok(())
            })();
            if let Err(error) = park_res {
                let mut undo_errors = Vec::new();
                if parked > 0
                    && let Err(undo) = self.target.storage.release_parked(parked, park_front)
                {
                    undo_errors.push(format!("release_parked({parked}): {undo}"));
                }
                if let Err(undo) =
                    owner.release_segments(&config, &self.target.storage, &self.indices)
                {
                    undo_errors.push(format!("release_segments: {undo}"));
                }
                if !undo_errors.is_empty() {
                    return Err(Error::Invariant(format!(
                        "a parked wake failed ({error}), and rolling back restored segments \
                         failed too ({})",
                        undo_errors.join("; ")
                    )));
                }
                return Err(error);
            }
            tracing::info!(
                first = self.from,
                segments = self.count - self.from,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "created and parked dual-arena segments into free pool"
            );
            return Ok(());
        }

        let (first, _bytes) = self.range;
        let zero_res: Result<()> = (|| {
            let mut filled = platform::Event::recording(stream);
            let mut pos = first;
            for &index in &self.indices {
                let length = self.target.parts[index].length as u64;
                if dual_ro {
                    let write = self.target.storage.write_lease_at(pos, length)?;
                    filled.join(platform::fill_u8(&write, 0, stream)?)?;
                } else {
                    let range = self.target.storage.lease().slice(pos, length)?;
                    filled.join(platform::fill_u8(&range, 0, stream)?)?;
                }
                pos += length;
            }
            filled.wait()?;
            Ok(())
        })();
        if let Err(error) = zero_res {
            owner
                .release_segments(&config, &self.target.storage, &self.indices)
                .map_err(|undo| {
                    Error::Invariant(format!(
                        "a wake failed ({error}), and giving the segments it restored back \
                         failed too ({undo})"
                    ))
                })?;
            return Err(error);
        }

        tracing::info!(
            first = self.from,
            segments = self.count - self.from,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "created the arena's segments again"
        );
        Ok(())
    }

    /// Atomically rolls back every segment created (and parked, if applicable) by a completed
    /// [`Self::run`] before [`super::super::KvStorage::commit_wake`] is applied, used by
    /// `WeightBinding::create_of` when a sibling rank fails mid-round (e.g. `Quota` deferral) so
    /// all ranks remain strictly lockstep in `DualPool` ownership.
    pub(crate) fn rollback(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let config = self.target.segmented_config();
        if let Some(park_front) = self.parked() {
            self.target
                .storage
                .release_parked(self.indices.len(), park_front)?;
        }
        owner.release_segments(&config, &self.target.storage, &self.indices)
    }

    /// Zero-copy imports existing retained predecessor segments in `[from, count)` without
    /// allocating new physical memory or zeroing live prefix-cache contents, returning the new
    /// contiguous held segment count (`from + imported`).
    pub(crate) fn run_import(&self, owner: &dyn ExclusiveStorage) -> Result<u32> {
        let began = std::time::Instant::now();
        let config = self.target.segmented_config();
        let imported =
            owner.import_existing_segments(&config, &self.target.storage, &self.indices)?;
        let held = self.from.saturating_add(imported as u32);
        if imported > 0 {
            tracing::info!(
                first = self.from,
                segments = imported,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "zero-copy imported shared segments of the arena"
            );
        }
        Ok(held)
    }
}

/// Chunked VMM backing layout for arena step pages (`column = 1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepLayout {
    /// Total reserved byte span of step pages from `step_va_start`.
    pub total_bytes: u64,
    /// Per-chunk byte lengths in VA order, summing to `total_bytes`.
    pub chunk_lengths: Vec<u64>,
    /// Optional cap on leading chunks mapped immediately during `Arena::open` (`None` maps all).
    pub initial_chunks: Option<usize>,
}

/// Shared atomic + mutex state for incremental `column = 1` step-page chunk mapping on one rank.
///
/// Lock hierarchy invariant: `StepGrowHandle::map_to` and `StepGrowHandle::release_all` execute
/// completely outside `Mutex<KvStorage>`, and `release_all` NEVER holds `gate` while waiting on
/// [`Extent::wait_all_returned`] so in-flight forward launches and concurrent demand-paging calls
/// cannot self-deadlock on `gate`.
pub(crate) struct StepChunkState {
    gate: Mutex<()>,
    mapped: AtomicUsize,
    /// Number of active `release_all` invocations draining step-page leases; background growth
    /// (`wait == true`) yields cleanly rather than racing a drain release.
    releasing: AtomicUsize,
    /// Number of active `release_all` invocations currently awaiting `Extent::wait_all_returned`
    /// outside `gate`.
    waiting_leases: AtomicUsize,
    /// Number of active foreground on-demand `map_to(..., wait == false)` calls; background growth
    /// yields between chunks so it never stalls a serving step behind multi-chunk pre-mapping.
    foreground_waiters: AtomicUsize,
}

impl StepChunkState {
    pub(crate) fn new(mapped: usize) -> Self {
        Self {
            gate: Mutex::new(()),
            mapped: AtomicUsize::new(mapped),
            releasing: AtomicUsize::new(0),
            waiting_leases: AtomicUsize::new(0),
            foreground_waiters: AtomicUsize::new(0),
        }
    }

    pub(crate) fn mapped(&self) -> usize {
        self.mapped.load(Ordering::Acquire)
    }
}

/// RAII counter decrementing an [`AtomicUsize`] on every exit path (normal return, `?`, or panic).
struct AtomicCounterGuard<'a>(&'a AtomicUsize);

impl<'a> AtomicCounterGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for AtomicCounterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Lock-free handle for mapping unmapped trailing `column = 1` step-page chunks into an arena's
/// reserved virtual address space, either on demand on the worker stream or off worker threads
/// during `epoch::settle_warm` / `epoch::grow_round`.
#[derive(Clone)]
pub(crate) struct StepGrowHandle {
    storage: Option<Arc<Storage>>,
    part_start: usize,
    step_va_start: u64,
    chunk_lengths: Arc<[u64]>,
    state: Arc<StepChunkState>,
    extent: Extent,
    own_epoch: u64,
    dual_storage: bool,
}

impl StepGrowHandle {
    pub(super) fn new(
        storage: Option<Arc<Storage>>,
        (part_start, step_va_start, chunk_lengths): (usize, u64, Arc<[u64]>),
        (state, extent): (Arc<StepChunkState>, Extent),
        (own_epoch, dual_storage): (u64, bool),
    ) -> Self {
        Self {
            storage,
            part_start,
            step_va_start,
            chunk_lengths,
            state,
            extent,
            own_epoch,
            dual_storage,
        }
    }

    /// Total number of step-page chunks in this arena.
    pub(crate) fn total_chunks(&self) -> usize {
        self.chunk_lengths.len()
    }

    /// Number of leading step-page chunks currently mapped and zeroed.
    pub(crate) fn mapped_chunks(&self) -> usize {
        self.state.mapped()
    }

    /// Per-chunk byte lengths in VA order.
    pub(crate) fn chunk_lengths(&self) -> &[u64] {
        &self.chunk_lengths
    }

    /// Total physical bytes currently mapped across leading step-page chunks.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        let mapped = self.mapped_chunks().min(self.chunk_lengths.len());
        self.chunk_lengths[..mapped].iter().sum()
    }

    /// Whether a `release_all` call is currently parked in `Extent::wait_all_returned` outside
    /// `StepChunkState::gate`.
    #[cfg(test)]
    pub(crate) fn is_waiting_for_leases(&self) -> bool {
        self.state.waiting_leases.load(Ordering::Acquire) > 0
    }

    /// Number of foreground `map_to(..., wait = false)` callers currently active.
    #[cfg(test)]
    pub(crate) fn foreground_waiters(&self) -> usize {
        self.state.foreground_waiters.load(Ordering::Acquire)
    }

    /// Acquires `StepChunkState::gate` directly so tests can deterministically hold a concurrent
    /// `map_to` at the VMM gate while asserting `Mutex<KvStorage>` stays unlocked.
    #[cfg(test)]
    pub(crate) fn lock_gate(&self) -> std::sync::MutexGuard<'_, ()> {
        lock(&self.state.gate)
    }

    /// Maps and zeroes any unmapped leading step-page chunks up to `target_chunks`.
    ///
    /// - When `wait` is `true` (off-worker background growth on `rank.stream`), awaits each chunk's
    ///   zeroing `Event` before publishing `state.mapped` and `extent.step_end` so subsequent
    ///   kernels on the worker stream observe completely zeroed memory across streams.
    /// - When `wait` is `false` (on-demand worker path on the serving stream), queues stream-ordered
    ///   `fill_u8` without stalling the host and returns the recorded `Event<Recording>` for the
    ///   caller to retain in `in_flight_work`.
    pub(crate) fn map_to(
        &self,
        target_chunks: usize,
        stream: Option<&Stream>,
        wait: bool,
    ) -> Result<(usize, Option<Event<Recording>>)> {
        let target = target_chunks.min(self.chunk_lengths.len());
        if self.state.mapped() >= target {
            return Ok((0, None));
        }

        let _fg_guard = (!wait).then(|| AtomicCounterGuard::enter(&self.state.foreground_waiters));
        let mut mapped_now = 0usize;
        let mut pending_zero: Option<Event<Recording>> = None;

        // Acquire `state.gate` one chunk at a time so background `grow_step_pages` (`wait == true`)
        // yields cleanly between chunks whenever a foreground demand-paging call or drain
        // `release_all` arrives.
        loop {
            if self.state.mapped() >= target {
                break;
            }
            if wait
                && (self.state.releasing.load(Ordering::Acquire) > 0
                    || self.state.foreground_waiters.load(Ordering::Acquire) > 0)
            {
                break;
            }

            let _guard = lock(&self.state.gate);
            let current = self.state.mapped();
            if current >= target {
                break;
            }
            if wait && self.state.releasing.load(Ordering::Acquire) > 0 {
                break;
            }

            let offset =
                self.step_va_start + self.chunk_lengths[..current].iter().copied().sum::<u64>();
            let length = self.chunk_lengths[current];
            if let Some(storage) = &self.storage {
                let part_idx = self.part_start + current;
                // A chunk may already be physically mapped if a prior `release_all` failed
                // partway through leaving a non-prefix residual chunk mapped; reuse its physical
                // backing and still zero it on `stream` before publishing `extent.step_end`.
                if !storage.segment_mapped(part_idx)? {
                    let length_usize = usize::try_from(length)
                        .map_err(|_| Error::Invalid("step-page chunk exceeds usize".into()))?;
                    let map_res = if self.dual_storage {
                        storage.create_segment_local_pooled(part_idx, self.own_epoch, length_usize)
                    } else {
                        storage.create_segment(part_idx).map(|_| ())
                    };
                    if let Err(error) = map_res {
                        if let Some(event) = pending_zero {
                            let _ = event.wait();
                        }
                        return Err(error);
                    }
                }
                if let Some(stream) = stream {
                    let range = storage.lease().slice(offset, length)?;
                    let fill = platform::fill_u8(&range, 0, stream)?;
                    if wait {
                        let mut event = Event::recording(stream);
                        event.join(fill)?;
                        event.wait()?;
                    } else {
                        match &mut pending_zero {
                            Some(event) => event.join(fill)?,
                            None => {
                                let mut event = Event::recording(stream);
                                event.join(fill)?;
                                pending_zero = Some(event);
                            }
                        }
                    }
                }
            }

            let next = current + 1;
            mapped_now += 1;
            self.state.mapped.store(next, Ordering::Release);
            self.extent.set_step_end(offset + length);
        }

        if mapped_now > 0 {
            tracing::info!(
                mapped_now,
                mapped_chunks = self.state.mapped(),
                total_chunks = self.chunk_lengths.len(),
                mapped_bytes = self.mapped_bytes(),
                background = wait,
                "mapped chunked VMM step pages"
            );
        }
        Ok((mapped_now, pending_zero))
    }

    /// Unmaps and releases all currently mapped `column = 1` step-page chunks (`0..mapped`),
    /// resetting `state.mapped` to `0` and `extent.step_end` to `step_va_start` while preserving
    /// the virtual address reservation for transparent on-demand re-mapping if the epoch is ever
    /// resumed (`KvStorage::ensure_step_slots`).
    ///
    /// Callers must ensure no forward batch or GPU kernel on this rank is accessing step pages
    /// (`running == 0 && in_flight == 0` and worker stream drained) before calling. Any blocking
    /// wait on [`Extent::wait_all_returned`] executes strictly outside `state.gate` so concurrent
    /// demand-paging or resumption never deadlocks behind an in-flight lease.
    pub(crate) fn release_all(&self) -> Result<(usize, u64)> {
        self.release_all_within(RETURN_BOUND)
    }

    /// [`Self::release_all`] with an explicit lease-drain timeout bound (used by deterministic
    /// unit tests without 60-second waits).
    pub(crate) fn release_all_within(&self, bound: std::time::Duration) -> Result<(usize, u64)> {
        let _releasing = AtomicCounterGuard::enter(&self.state.releasing);
        let deadline = std::time::Instant::now() + bound;

        loop {
            let guard = lock(&self.state.gate);
            let current = self.state.mapped();
            let chunks_to_release = match &self.storage {
                Some(storage) => {
                    collect_step_release_chunks(current, self.chunk_lengths.len(), |i| {
                        storage.segment_mapped(self.part_start + i).unwrap_or(false)
                    })
                }
                None => (0..current).collect(),
            };
            if chunks_to_release.is_empty() {
                return Ok((0, 0));
            }

            let released_bytes: u64 = chunks_to_release
                .iter()
                .map(|&i| self.chunk_lengths[i])
                .sum();

            // Atomically check for zero live leases and hide `extent.step_end` under `Extent`'s
            // `ledger` mutex (the same mutex held by `Extent::lease`) before zeroing `state.mapped`.
            // When any launch lease is still live, neither `extent.step_end` nor `state.mapped` is
            // modified; drop `state.gate` immediately and await `wait_all_returned` completely
            // outside the mutex so concurrent steps and `map_to` never see a transient zero bound
            // or stall for `RETURN_BOUND`.
            if !self.extent.try_clear_step_end_if_idle(self.step_va_start) {
                let _waiting = AtomicCounterGuard::enter(&self.state.waiting_leases);
                drop(guard);

                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                self.extent.wait_all_returned(remaining)?;
                continue;
            }
            self.state.mapped.store(0, Ordering::SeqCst);

            if let Some(storage) = &self.storage {
                let indices: Vec<usize> = chunks_to_release
                    .iter()
                    .map(|&i| self.part_start + i)
                    .collect();
                if let Err(error) = storage.release_segments(&indices) {
                    // Expose only the contiguous leading mapped prefix to `Extent::step_end` so
                    // kernels can never fault on an unmapped lower chunk; any non-prefix residual
                    // chunk past a hole is picked up cleanly by a retry `release_all` or reused
                    // and zeroed by `map_to`.
                    let surviving = contiguous_mapped_prefix(self.chunk_lengths.len(), |i| {
                        storage.segment_mapped(self.part_start + i).unwrap_or(false)
                    });
                    let surviving_bytes: u64 =
                        self.chunk_lengths[..surviving].iter().copied().sum();
                    self.state.mapped.store(surviving, Ordering::Release);
                    self.extent
                        .set_step_end(self.step_va_start + surviving_bytes);
                    return Err(error);
                }
            }

            let released_chunks = chunks_to_release.len();
            tracing::info!(
                released_chunks,
                total_chunks = self.chunk_lengths.len(),
                released_bytes,
                "released idle chunked VMM step pages"
            );
            return Ok((released_chunks, released_bytes));
        }
    }
}

/// Returns every step-page chunk index in `0..total` that is either within the published prefix
/// `0..current` or still physically mapped (e.g. a non-prefix residual chunk left behind by an
/// earlier partial `release_all` failure).
pub(super) fn collect_step_release_chunks(
    current: usize,
    total: usize,
    is_mapped: impl Fn(usize) -> bool,
) -> Vec<usize> {
    (0..total)
        .filter(|&i| i < current || is_mapped(i))
        .collect()
}

/// Returns the length of the longest contiguous mapped leading prefix `0..k` across `0..total`.
pub(super) fn contiguous_mapped_prefix(total: usize, is_mapped: impl Fn(usize) -> bool) -> usize {
    (0..total).take_while(|&i| is_mapped(i)).count()
}

/// Computes the exact newly created bytes `Arena::open` must pre-reclaim across `column == 0`
/// (newly minted KV segments where `!existing`) and `column == 1` (initially mapped step-page
/// chunks where `create == true`, even though `local == true`).
pub(super) fn pre_reclaim_created_bytes(
    parts: &[PlaneSegment],
    segment_parts: &[SegmentPart],
) -> u64 {
    segment_parts
        .iter()
        .enumerate()
        .filter(|&(idx, p)| {
            p.create
                && match p.column {
                    1 => true,
                    0 if !p.local => parts.get(idx).is_some_and(|part| !part.existing),
                    _ => false,
                }
        })
        .map(|(_, p)| p.length as u64)
        .sum()
}

/// What [`split`] takes: the storage, its segments, the primary/immutable runs, the mutable runs
/// (in `"always"` mode), the byte ranges created for this rank (`(offset, bytes, is_dual_ro)`),
/// and `(step_part_start, initial_mapped_step_chunks)`.
pub(super) type Split = (
    Arc<Storage>,
    Option<Segments>,
    Vec<CachePlaneRun>,
    Vec<CachePlaneRun>,
    Vec<(u64, u64, bool)>,
    (usize, usize),
);

/// Symmetric 1:1 bisection target for `MutableArena` (`kv_rw`) within `total` physical segments:
/// `0` when empty, `1` when `total == 1` (writable workspace takes precedence over read-only
/// prefix cache for a single segment), and `total / 2` otherwise so `ImmutableArena` (`ro`) and
/// `MutableArena` (`rw`) split capacity equally.
pub(crate) const fn balanced_dual_rw(total: u32) -> u32 {
    if total == 0 {
        0
    } else if total == 1 {
        1
    } else {
        total / 2
    }
}

/// Computes the physical segment count for `MutableArena` (`kv_rw`) derived purely from the
/// rank's [`CacheLayout`], active `slots`, pipeline `queue_depth`, physical segment size
/// `seg_bytes`, and total dual-arena capacity `total_segments` (zero magic numbers, zero model or
/// hardware special cases).
///
/// `MutableArena` holds only active in-flight mutable working pages — not long-lived prefix cache
/// (which publishes into zero-copy shareable `ImmutableArena`). Each active request slot holds up
/// to `1 + queue_depth.max(1)` concurrent pages per context class (its live page plus in-flight
/// newly grown and retiring checkpoint/tail pages awaiting async GPU completion). Grouping by
/// distinct slab page size and adding one spare headroom segment per distinct page size accounts
/// for per-size slab-cell isolation without hoarding 50% of a large GPU in idle `kv_rw`. Clamped
/// to `[1, balanced_dual_rw(total_segments)]` so small pools never starve `ImmutableArena`.
pub(crate) fn dual_rw_working_segments(
    layout: &crate::storage::pool::CacheLayout,
    slots: u32,
    queue_depth: usize,
    seg_bytes: u64,
    total_segments: u32,
) -> u32 {
    if total_segments == 0 {
        return 0;
    }
    let ceiling = balanced_dual_rw(total_segments);
    if total_segments == 1 || seg_bytes == 0 {
        return ceiling;
    }

    let concurrent_pages_per_slot =
        u64::from(slots.max(1)).saturating_mul((queue_depth.max(1) as u64).saturating_add(1));
    let mut pages_by_size: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    for class in &layout.classes {
        for (page_bytes, _) in class.pages() {
            if page_bytes == 0 {
                continue;
            }
            *pages_by_size.entry(page_bytes).or_insert(0) = pages_by_size
                .get(&page_bytes)
                .copied()
                .unwrap_or(0)
                .saturating_add(concurrent_pages_per_slot);
        }
    }
    if pages_by_size.is_empty() {
        return 1_u32.min(ceiling);
    }

    let mut working_segs: u64 = 0;
    for (page_bytes, total_pages) in pages_by_size {
        let segs_for_size = if page_bytes > seg_bytes {
            total_pages.saturating_mul(page_bytes.div_ceil(seg_bytes))
        } else {
            let pages_per_seg = (seg_bytes / page_bytes).max(1);
            total_pages.div_ceil(pages_per_seg)
        };
        // Add one spare headroom segment per distinct page size so the slab allocator can open a
        // fresh cell while an earlier cell retires without stalling active decode.
        working_segs = working_segs.saturating_add(segs_for_size).saturating_add(1);
    }
    u32::try_from(working_segs)
        .unwrap_or(u32::MAX)
        .max(1)
        .min(ceiling)
}

/// Computes the maximum number of leading `ImmutableArena` (`column = 0`) segments `Arena::open`
/// may map during initial split, preserving exact physical budget room (`count - rw_n`) for
/// `MutableArena` (`initial_rw_segments`) even when `defer_shared_prefix` is `None` (e.g.
/// same-epoch rollback over a near-full `ro_table`).
pub(super) fn dual_ro_create_cap(
    protection: ArenaProtection,
    count: u32,
    requested_total: u32,
) -> u32 {
    match (protection.mode, protection.initial_rw_segments) {
        (WriteProtection::Always, Some(rw_n)) => count.saturating_sub(rw_n),
        (WriteProtection::Always, None) => {
            let rw_cap = protection
                .rw_warm_segments
                .map(|warm| {
                    warm.min(balanced_dual_rw(requested_total))
                        .max(u32::from(requested_total > 0))
                })
                .unwrap_or_else(|| balanced_dual_rw(requested_total));
            requested_total.saturating_sub(rw_cap)
        }
        (WriteProtection::Off, _) => count,
    }
}

/// Takes the arena of `parts` segments of units of `unit_bytes` and chunked `step_layout` of step
/// pages, keyed by `epoch`, the rank's own, on `device`, which `peers` address, from `owner`,
/// honoring `protection` (`"always"` or `"off"`).
pub(super) fn split(
    (parts, unit_bytes, step_layout, epoch): (&[PlaneSegment], u64, &StepLayout, u64),
    protection: ArenaProtection,
    guard_bytes: u64,
    (device, peers, spare): (DeviceId, &[DeviceId], usize),
    owner: &dyn ExclusiveStorage,
) -> Result<Split> {
    let count = parts.len();
    let dual_storage = protection.mode == WriteProtection::Always;
    let region_bytes: u64 = parts
        .iter()
        .map(|part| u64::from(part.segment.units) * unit_bytes)
        .sum();

    let requested_total = parts.iter().filter(|p| p.create).count() as u32;
    let ro_create_cap = dual_ro_create_cap(protection, count as u32, requested_total);

    let mut segment_parts: Vec<SegmentPart> = Vec::new();
    let rw_start_index;

    let defer_shared_part = |part: &PlaneSegment, index: usize| {
        protection
            .defer_shared_prefix
            .is_some_and(|keep| part.segment.epoch != epoch && (index as u32) >= keep)
    };

    match protection.mode {
        WriteProtection::Always => {
            // [ImmutableArena (N DualReadOnly, retained) | GuardPage (Guard) | MutableArena (N ReadWrite, local)]
            for (i, part) in parts.iter().enumerate() {
                segment_parts.push(SegmentPart {
                    length: (u64::from(part.segment.units) * unit_bytes) as usize,
                    column: 0,
                    segment: part.segment,
                    create: part.create
                        && (i as u32) < ro_create_cap
                        && !defer_shared_part(part, i),
                    kind: SegmentKind::DualReadOnly,
                    local: false,
                });
            }
            segment_parts.push(SegmentPart {
                length: guard_bytes as usize,
                column: 2,
                segment: CacheSegment {
                    epoch,
                    ordinal: 0,
                    units: 0,
                },
                create: false,
                kind: SegmentKind::Guard,
                local: true,
            });
            rw_start_index = segment_parts.len();
            for (i, part) in parts.iter().enumerate() {
                // MutableArena segments are retained at the Storage Server under this epoch's own
                // key (`column = 3`, own `epoch`, monotonic ordinal `i`) so TransferServer handoff
                // imports read/write `kv_rw` spans directly and give-back drops all keys in one
                // `retain` RPC. Keeping `create: false` prevents hard-fault relaunches from ever
                // re-importing a crashed process's `MutableArena` (`take_parts` purges any stale
                // column-3 storages of this epoch before fresh `restore_segments` allocation
                // below), and sizing after `ro_held` ensures `ro_held + rw_held <= initial_total`.
                segment_parts.push(SegmentPart {
                    length: (u64::from(part.segment.units) * unit_bytes) as usize,
                    column: 3,
                    segment: CacheSegment {
                        epoch,
                        ordinal: i as u32,
                        units: part.segment.units,
                    },
                    create: false,
                    kind: SegmentKind::ReadWrite,
                    local: false,
                });
            }
        }
        WriteProtection::Off => {
            rw_start_index = 0;
            for (i, part) in parts.iter().enumerate() {
                segment_parts.push(SegmentPart {
                    length: (u64::from(part.segment.units) * unit_bytes) as usize,
                    column: 0,
                    segment: part.segment,
                    create: part.create && !defer_shared_part(part, i),
                    kind: SegmentKind::ReadWrite,
                    local: false,
                });
            }
        }
    }

    // Step pages: epoch-private `column = 1` chunk-of-slots-major VMM segments (`local: true`),
    // never mapped by any other epoch or exported to TransferServer. Full VA is reserved up front
    // so `spares[field, slot, spare]` offsets and CUDA Graph pointers never change, while only
    // `initial_chunks` leading chunks are backed at `Arena::open`.
    let step_part_start = segment_parts.len();
    let step_chunk_count = step_layout.chunk_lengths.len();
    let initial_step_chunks = step_layout
        .initial_chunks
        .map_or(step_chunk_count, |n| n.min(step_chunk_count));
    for (chunk_idx, &chunk_len) in step_layout.chunk_lengths.iter().enumerate() {
        segment_parts.push(SegmentPart {
            length: chunk_len as usize,
            column: 1,
            segment: CacheSegment {
                epoch,
                ordinal: chunk_idx as u32,
                units: 1,
            },
            create: chunk_idx < initial_step_chunks,
            kind: SegmentKind::ReadWrite,
            local: true,
        });
    }

    let spares = match spare {
        0 => Vec::new(),
        length => vec![length; SPARES],
    };
    let config = SegmentedConfig {
        name: ARENA,
        device,
        parts: &segment_parts,
        access: peers,
        spares: &spares,
        dual: dual_storage,
    };
    // Request exact reclaim for all physical allocations `Arena::open` is about to make across
    // EVERY write-protection mode (`Off`, `Trial`, `Always`): own-epoch retained parts (such as
    // `step_pages` — up to multi-GB at 128K context — or cross-layout segments) plus local
    // `MutableArena` segments in `"always"` mode (recurrent `spares` are VA-only reservations with
    // zero initial physical backing) BEFORE `owner.segmented(&config)` maps any predecessor
    // segments, so the predecessor frees the full exact deficit from unshared tail segments before
    // any segment enters `epochs = [predecessor, successor]`.
    {
        let existing_ro = parts.iter().filter(|p| p.existing).count() as u32;
        let rw_bytes: u64 = if protection.mode == WriteProtection::Always {
            let planned_rw = match protection.initial_rw_segments {
                Some(rw_n) => rw_n.min(count as u32) as usize,
                None => {
                    let planned_ro = existing_ro.max(ro_create_cap.min(requested_total));
                    requested_total.saturating_sub(planned_ro) as usize
                }
            };
            segment_parts[rw_start_index..rw_start_index + planned_rw]
                .iter()
                .map(|p| p.length as u64)
                .sum()
        } else {
            0
        };
        // Only count physical allocations this `Arena::open` will actually create: initially
        // mapped `column == 1` step-page chunks (`create == true`) plus `column == 0` segments
        // newly minted by this open (`!existing`). Segments already present in the Storage Server
        // table (`existing == true`) are zero-copy imported even on same-epoch rollback where
        // `part.segment.epoch == epoch`.
        let own_created_bytes = pre_reclaim_created_bytes(parts, &segment_parts);
        let needed_bytes = rw_bytes.saturating_add(own_created_bytes);
        if needed_bytes > 0 {
            owner.pre_reclaim(device, needed_bytes)?;
        }
    }
    let (storage, mut made) = owner.segmented(&config)?;

    // In `"always"` mode, count mapped `ImmutableArena` segments (zero-copy imported on hard-fault
    // respawn or newly created on fresh start), then allocate `MutableArena` locally for the
    // remaining physical budget (`ro_held + rw_held <= initial_total`, zero HBM overshoot).
    let (dual_ro_held, dual_rw_target) = if protection.mode == WriteProtection::Always {
        let mut ro_held = count as u32;
        for seg in 0..count {
            if !storage.segment_mapped(seg)? {
                ro_held = seg as u32;
                break;
            }
        }
        for seg in ro_held as usize..count {
            if storage.segment_mapped(seg)? {
                return Err(Error::Invalid(format!(
                    "ImmutableArena segment {seg} is mapped past ro_held {ro_held}"
                )));
            }
        }
        let rw_target = match protection.initial_rw_segments {
            Some(rw_n) => rw_n.min((count as u32).saturating_sub(ro_held)),
            None => {
                let physical_target = requested_total.max(ro_held).min(count as u32);
                physical_target.saturating_sub(ro_held)
            }
        };
        let rw_indices: Vec<usize> = (0..rw_target as usize)
            .map(|i| rw_start_index + i)
            .collect();
        if !rw_indices.is_empty() {
            owner.restore_segments(&config, &storage, &rw_indices)?;
            for &idx in &rw_indices {
                if let Some(flag) = made.get_mut(idx) {
                    *flag = true;
                }
            }
        }
        (Some(ro_held), rw_target)
    } else {
        (None, 0)
    };

    // Every retained segment's run, mapped or given back: a segment created again later keeps its
    // key, so the runs of the segments held at any time are the first ones (`Arena::runs_of`).
    let mut runs = Vec::with_capacity(count);
    let mut keyed = true;
    let mut runs_rw = Vec::with_capacity(if dual_ro_held.is_some() { count } else { 0 });
    let mut keyed_rw = dual_ro_held.is_some();
    let mut created = Vec::new();
    let mut first = 0;
    let mut first_rw = 0;
    let mut offset = 0;
    for (index, part) in segment_parts.iter().enumerate() {
        if index < count {
            match owner.segment_key(&config, index)? {
                Some((key, gpu)) => runs.push(CachePlaneRun {
                    field: format!("{ARENA}/0"),
                    key,
                    gpu,
                    first,
                    count: part.segment.units,
                    offset: 0,
                    bytes: unit_bytes,
                }),
                None => keyed = false,
            }
            first += part.segment.units;
        } else if dual_ro_held.is_some()
            && index >= rw_start_index
            && index < rw_start_index + count
        {
            match owner.segment_key(&config, index)? {
                Some((key, gpu)) => runs_rw.push(CachePlaneRun {
                    field: format!("{ARENA}/0"),
                    key,
                    gpu,
                    first: first_rw,
                    count: part.segment.units,
                    offset: 0,
                    bytes: unit_bytes,
                }),
                None => keyed_rw = false,
            }
            first_rw += part.segment.units;
        }
        if made.get(index).copied().unwrap_or(false) {
            created.push((
                offset,
                part.length as u64,
                part.kind == SegmentKind::DualReadOnly,
            ));
        }
        offset += part.length as u64;
    }

    if !keyed {
        runs.clear();
    }
    if !keyed_rw {
        runs_rw.clear();
    }

    let all_ro_segments: Vec<CacheSegment> = parts.iter().map(|part| part.segment).collect();
    let dual = if let Some(ro_held) = dual_ro_held {
        let total_segs = count as u32;
        let rw_warm_segments = protection
            .rw_warm_segments
            .map(|warm| {
                warm.max(u32::from(total_segs > 0))
                    .min(balanced_dual_rw(total_segs))
            })
            .unwrap_or_else(|| balanced_dual_rw(total_segs));
        let mut shell = DualShell {
            pool: DualPool::new(count),
            mut_va_start: region_bytes + guard_bytes,
            meta: HashMap::new(),
            next_handle_id: 1,
            ro_runs: Vec::new(),
            rw_runs: Vec::new(),
            ro_table_segments: Vec::new(),
            rw_table_segments: Vec::new(),
            rw_warm_segments,
            rw_demand_segments: 0,
            last_detach: None,
            vmm_in_flight: false,
        };
        for (i, &seg) in all_ro_segments.iter().enumerate().take(ro_held as usize) {
            let handle = shell.alloc_handle(Subregion::Immutable, seg, i, runs.get(i).cloned());
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle,
            });
            let _ = shell.pool.next();
        }
        for (i, &ro_seg) in all_ro_segments
            .iter()
            .enumerate()
            .take(dual_rw_target as usize)
        {
            let seg = CacheSegment {
                epoch,
                ordinal: i as u32,
                units: ro_seg.units,
            };
            let handle = shell.alloc_handle(
                Subregion::Mutable,
                seg,
                rw_start_index + i,
                runs_rw.get(i).cloned(),
            );
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle,
            });
            let _ = shell.pool.next();
        }
        shell.sync_views(&all_ro_segments, epoch);
        Some(shell)
    } else {
        None
    };

    let released_from = if let Some(dual) = &dual {
        dual.pool.total_held() as u32
    } else {
        let mut released_from = count as u32;
        for segment in 0..count {
            if !storage.segment_mapped(segment)? {
                released_from = segment as u32;
                break;
            }
        }
        for segment in released_from as usize..count {
            if storage.segment_mapped(segment)? {
                return Err(Error::Invalid(format!(
                    "segment {segment} of the arena is mapped while it is given back from segment \
                     {released_from}"
                )));
            }
        }
        released_from
    };

    let mut mapped_step_chunks = 0usize;
    for chunk_idx in 0..step_chunk_count {
        if !storage.segment_mapped(step_part_start + chunk_idx)? {
            break;
        }
        mapped_step_chunks = chunk_idx + 1;
    }
    for chunk_idx in mapped_step_chunks..step_chunk_count {
        if storage.segment_mapped(step_part_start + chunk_idx)? {
            return Err(Error::Invalid(format!(
                "step-page chunk {chunk_idx} is mapped past mapped prefix {mapped_step_chunks}"
            )));
        }
    }

    let segments = Segments {
        segments: all_ro_segments,
        own_epoch: epoch,
        released_from,
        parts: segment_parts,
        spares,
        dual_storage,
        dual,
    };
    Ok((
        storage,
        Some(segments),
        runs,
        runs_rw,
        created,
        (step_part_start, mapped_step_chunks),
    ))
}

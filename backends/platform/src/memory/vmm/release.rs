//! Batched VMM unmap coalescing, serialized driver-op pacing, and out-of-lock physical handle release.

use std::sync::{Arc, Mutex, MutexGuard};

use super::dual::SegmentBacking;
use super::handle::OwnedAllocationHandle;
use super::physical::{PhysicalAllocation, count_created};
use super::range::VirtualRange;
use crate::driver::driver;
use crate::driver_gate::DriverOpGuard;
use crate::{DeviceId, Result, lock, reclaim};

/// Maximum bytes unmapped in a single `cuMemUnmap` call (8 MiB), bounding each
/// [`crate::driver_gate::enter_driver_op`] hold and GPU MMU TLB shootdown so collective graph
/// launches interleave promptly without tens-of-milliseconds stalls.
pub(super) const UNMAP_CHUNK_BYTES: usize = 8 << 20;

/// Maximum bytes granted in a single coalesced `cuMemSetAccess` call (32 MiB), bounding each
/// [`crate::driver_gate::enter_driver_op`] hold during large shared-segment imports and arena
/// permission transitions so foreground collectives interleave cleanly.
/// Coalescing never splits an individual segment.
pub(super) const SET_ACCESS_CHUNK_BYTES: usize = 32 << 20;

/// Number of `cuMemRelease` operations batched per [`crate::driver_gate::enter_driver_op`] entry.
///
/// Kept small (2 handles per gate entry) so retiring multi-hundred-segment arenas releases
/// `driver_gate` every few hundred microseconds rather than holding the gate across 16 consecutive
/// kernel RM handle frees.
pub(super) const RELEASE_DRIVER_BATCH: usize = 2;

/// Process-wide leaf serializer for heavy VMM driver mutations (`cuMemUnmap`, `cuMemAddressFree`,
/// `cuMemRelease`, `cuMemSetAccess`, `cuMemMap`, `cuMemCreate`, `cuMemExportToShareableHandle`,
/// `cuMemRetainAllocationHandle`, `cuMulticastUnbind`, `cuMemAlloc_v2`, `cuMemFree_v2`).
///
/// Lock order is strictly acyclic:
/// `background_lane < capture_plan_gate < private::lock_device_window(device) < VMM_DRIVER_LOCK < driver_gate < CUDA driver locks`.
///
/// Without serialization outside `driver_gate`, multiple rank threads and `cuda-reclaim` enter
/// `enter_driver_op` concurrently (`active_b > 1`), pile up inside the kernel RM/MMU lock, and
/// block waiting foreground `collective_submit` (Side A) for the sum of all piled-up ops.
/// Holding `VMM_DRIVER_LOCK` outside `driver_gate` ensures at most one VMM op holds `active_b` at
/// a time and `DriverOpGuard` drops first (waking serving before releasing the next VMM caller).
static VMM_DRIVER_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard serializing a leaf CUDA driver operation outside `driver_gate`.
///
/// Field drop order is load-bearing: `_gate` drops FIRST (decrementing `active_b` and waking any
/// waiting foreground `collective_submit` on `driver_gate`) BEFORE `_serial` unlocks the next
/// queued background thread, preventing Side-B convoys from starving Side A.
pub(crate) struct SerializedDriverOp {
    _gate: DriverOpGuard,
    _serial: MutexGuard<'static, ()>,
}

impl Drop for SerializedDriverOp {
    fn drop(&mut self) {
        // Explicit `Drop` impl allows opaque `impl Drop` return types across sibling modules while
        // preserving field drop order (`_gate` drops before `_serial`).
    }
}

impl SerializedDriverOp {
    /// Acquires `serializer` first and then `driver_gate::enter_driver_op(tag)`, preserving caller
    /// attribution via `#[track_caller]`.
    #[track_caller]
    pub(crate) fn enter(serializer: &'static Mutex<()>, tag: &'static str) -> Self {
        let serial = lock(serializer);
        let gate = crate::driver_gate::enter_driver_op(tag);
        Self {
            _gate: gate,
            _serial: serial,
        }
    }
}

/// Enters the serialized VMM driver gate for one bounded leaf VMM CUDA call, preserving caller
/// source attribution for slow-op diagnostics.
#[track_caller]
pub(crate) fn enter_vmm_driver_op(tag: &'static str) -> SerializedDriverOp {
    SerializedDriverOp::enter(&VMM_DRIVER_LOCK, tag)
}

/// Coalesces ascending `(offset, bytes, tag)` spans into contiguous runs capped at
/// `max_run_bytes` (without ever splitting an individual span) whenever adjacent spans carry the
/// same `tag` (e.g. [`super::Protection`]), bounding each `cuMemSetAccess` `driver_gate` hold.
pub(super) fn coalesce_access_runs<T: Copy + Eq>(
    spans: impl IntoIterator<Item = (usize, usize, T)>,
    max_run_bytes: usize,
) -> Vec<(usize, usize, T)> {
    let cap = max_run_bytes.max(1);
    let mut runs: Vec<(usize, usize, T)> = Vec::new();
    for (offset, bytes, tag) in spans {
        if bytes == 0 {
            continue;
        }
        match runs.last_mut() {
            Some((start, len, run_tag))
                if start.checked_add(*len) == Some(offset)
                    && *run_tag == tag
                    && len.checked_add(bytes).is_some_and(|total| total <= cap) =>
            {
                *len += bytes;
            }
            _ => runs.push((offset, bytes, tag)),
        }
    }
    runs
}

/// Coalesces an arbitrary set of `(address, bytes)` virtual-address spans into sorted contiguous
/// runs capped at `max_run_bytes` (without ever splitting an individual span) so `cuMemUnmap`
/// amortizes TLB shootdowns while bounding each [`crate::driver_gate::enter_driver_op`] hold.
pub(super) fn coalesce_unmap_runs(
    mut spans: Vec<(u64, usize)>,
    max_run_bytes: usize,
) -> Vec<(u64, usize)> {
    spans.retain(|&(_, len)| len > 0);
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable_by_key(|&(addr, _)| addr);
    let cap = max_run_bytes.max(1);
    let mut runs: Vec<(u64, usize)> = Vec::with_capacity(spans.len());
    for (addr, len) in spans {
        match runs.last_mut() {
            Some((run_addr, run_len))
                if run_addr.checked_add(*run_len as u64) == Some(addr)
                    && run_len.checked_add(len).is_some_and(|total| total <= cap) =>
            {
                *run_len += len;
            }
            _ => runs.push((addr, len)),
        }
    }
    runs
}

/// As [`coalesce_unmap_runs`], preserving each coalesced run's constituent caller-supplied tags
/// so callers commit metadata and physical handle detachment only for segments whose `cuMemUnmap`
/// run actually succeeded.
pub(super) fn coalesce_unmap_runs_indexed(
    mut spans: Vec<(u64, usize, usize)>,
    max_run_bytes: usize,
) -> Vec<(u64, usize, Vec<usize>)> {
    spans.retain(|&(_, len, _)| len > 0);
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable_by_key(|&(addr, _, _)| addr);
    let cap = max_run_bytes.max(1);
    let mut runs: Vec<(u64, usize, Vec<usize>)> = Vec::with_capacity(spans.len());
    for (addr, len, tag) in spans {
        match runs.last_mut() {
            Some((run_addr, run_len, tags))
                if run_addr.checked_add(*run_len as u64) == Some(addr)
                    && run_len.checked_add(len).is_some_and(|total| total <= cap) =>
            {
                *run_len += len;
                tags.push(tag);
            }
            _ => runs.push((addr, len, vec![tag])),
        }
    }
    runs
}

pub(super) enum ReleasedItem {
    Dual {
        backing: SegmentBacking,
        reservation: Option<crate::private::PrivateReservation>,
    },
    Single {
        handle: Arc<OwnedAllocationHandle>,
        created: Option<Arc<PhysicalAllocation>>,
        reservation: Option<crate::private::PrivateReservation>,
    },
}

/// Already-unmapped physical handles detached from a [`super::SegmentedMapping`] or
/// [`super::DualMapping`].
///
/// Calling [`Self::release`] runs `cuMemRelease` outside the mapping mutex so concurrent decode
/// and transfer threads are never blocked on physical handle release. Dropping a non-empty batch
/// without calling [`Self::release`] still releases every handle cleanly.
pub struct ReleasedSegments {
    pub(super) device: DeviceId,
    pub(super) unmap_result: Result<()>,
    pub(super) items: Vec<ReleasedItem>,
}

impl ReleasedSegments {
    pub(super) fn empty(device: DeviceId) -> Self {
        Self {
            device,
            unmap_result: Ok(()),
            items: Vec::new(),
        }
    }

    /// Runs `cuMemRelease` on every detached handle in batches of [`RELEASE_DRIVER_BATCH`] per
    /// `driver_gate` background entry and drops each private reservation only after its handle
    /// returns to the driver.
    pub fn release(mut self) -> Result<()> {
        self.release_in_place()
    }

    fn release_in_place(&mut self) -> Result<()> {
        let mut result = std::mem::replace(&mut self.unmap_result, Ok(()));
        let mut items = std::mem::take(&mut self.items);
        if items.is_empty() || reclaim::discarding() {
            return result;
        }
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return result.and(Err(error)),
        };

        let mut drained = items.drain(..).peekable();
        let mut raw_handles: Vec<(u64, usize)> = Vec::with_capacity(RELEASE_DRIVER_BATCH * 2);
        let mut reservations = Vec::with_capacity(RELEASE_DRIVER_BATCH);
        while drained.peek().is_some() {
            if reclaim::discarding() {
                break;
            }
            raw_handles.clear();
            reservations.clear();

            // Extract raw handles outside `VMM_DRIVER_LOCK` and `driver_gate` so neither
            // `OwnedAllocationHandle::drop` nor `PhysicalAllocation::drop` can ever re-enter the
            // serializer lock, and shared `SlabPool` clones (refcount > 1) never touch `driver_gate`.
            for item in drained.by_ref().take(RELEASE_DRIVER_BATCH) {
                extract_release_handles(item, &mut raw_handles, &mut reservations);
            }

            let chunks = raw_handles.chunks(RELEASE_DRIVER_BATCH);
            let chunk_count = chunks.len();
            for (chunk_idx, chunk) in chunks.enumerate() {
                if reclaim::discarding() {
                    break;
                }
                let mut released_created = 0_usize;
                let batch_result = {
                    let _op = enter_vmm_driver_op("cuMemRelease");
                    let mut batch_res = Ok(());
                    for &(raw, created_bytes) in chunk {
                        // SAFETY: caller detached the sole remaining handle reference after all
                        // virtual mappings were unmapped.
                        let released =
                            driver.check(unsafe { driver.mem_release(raw) }, "cuMemRelease");
                        if released.is_ok() && created_bytes > 0 {
                            released_created = released_created.saturating_add(created_bytes);
                        }
                        batch_res = batch_res.and(released);
                    }
                    batch_res
                };
                if released_created > 0 {
                    count_created(self.device, released_created, false);
                }
                result = result.and(batch_result);
                if chunk_idx + 1 < chunk_count {
                    std::thread::yield_now();
                }
            }

            // Drop reservations strictly after `cuMemRelease` completes and outside `driver_gate`
            // so `Item::Private` lowers only once physical HBM has returned to the driver.
            reservations.clear();
            if drained.peek().is_some() && !raw_handles.is_empty() {
                std::thread::yield_now();
            }
        }
        result
    }
}

impl Drop for ReleasedSegments {
    fn drop(&mut self) {
        if !self.items.is_empty() {
            let _ = self.release_in_place();
        }
    }
}

/// Extracts raw `(handle, created_bytes)` pairs owned solely by `item` and moves any attached
/// private-ledger reservation into `reservations` without invoking any CUDA driver calls.
///
/// Shared slab handles whose [`crate::runtime::SlabPool`] still retains an `Arc` contribute zero
/// entries so releasing parked/shared slabs skips `driver_gate` completely.
fn extract_release_handles(
    item: ReleasedItem,
    out_handles: &mut Vec<(u64, usize)>,
    out_reservations: &mut Vec<crate::private::PrivateReservation>,
) {
    match item {
        ReleasedItem::Dual {
            backing,
            reservation,
        } => {
            extract_backing_handles(backing, out_handles);
            if let Some(res) = reservation {
                out_reservations.push(res);
            }
        }
        ReleasedItem::Single {
            handle,
            created,
            reservation,
        } => {
            if let Some(owned) = Arc::into_inner(handle) {
                let raw = owned.into_raw();
                if raw != 0 {
                    out_handles.push((raw, 0));
                }
            }
            if let Some(created) = created {
                extract_physical_arc_handle(created, out_handles);
            }
            if let Some(res) = reservation {
                out_reservations.push(res);
            }
        }
    }
}

fn extract_backing_handles(backing: SegmentBacking, out_handles: &mut Vec<(u64, usize)>) {
    match backing {
        SegmentBacking::Owned(handle) => {
            if let Some(owned) = Arc::into_inner(handle) {
                let raw = owned.into_raw();
                if raw != 0 {
                    out_handles.push((raw, 0));
                }
            }
        }
        SegmentBacking::Created(created) => extract_physical_arc_handle(created, out_handles),
        SegmentBacking::Slabs(slabs) => {
            for slab in slabs {
                extract_physical_arc_handle(slab, out_handles);
            }
        }
    }
}

fn extract_physical_arc_handle(
    created: Arc<PhysicalAllocation>,
    out_handles: &mut Vec<(u64, usize)>,
) {
    if let Some(mut unique) = Arc::into_inner(created) {
        let (creating, created_bytes) = unique.take_created();
        if let Some(creating) = creating
            && creating != 0
        {
            out_handles.push((creating, created_bytes));
        }
        drop(unique);
    }
}

/// Defers release of a physical handle and its private reservation onto `range`.
pub(super) fn defer_backing(
    range: &mut VirtualRange,
    backing: SegmentBacking,
    reservation: Option<crate::private::PrivateReservation>,
) {
    match backing {
        SegmentBacking::Owned(handle) => {
            if let Some(owned) = Arc::into_inner(handle) {
                range.adopt(owned.into_raw());
            }
        }
        SegmentBacking::Created(created) => defer_physical_arc(range, created),
        SegmentBacking::Slabs(slabs) => {
            for slab in slabs {
                defer_physical_arc(range, slab);
            }
        }
    }
    if let Some(reservation) = reservation {
        range.defer_private_reservation(reservation);
    }
}

fn defer_physical_arc(range: &mut VirtualRange, created: Arc<PhysicalAllocation>) {
    if let Some(mut unique) = Arc::into_inner(created) {
        let (creating, created_bytes) = unique.take_created();
        if let Some(creating) = creating {
            range.adopt(creating);
        }
        if created_bytes > 0 {
            range.track_created(created_bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_unmap_runs_merges_contiguous_spans_regardless_of_order() {
        // Descending order (typical tail shrink) collapses to a single cuMemUnmap run when under cap.
        let desc = vec![(0x3000, 0x1000), (0x2000, 0x1000), (0x1000, 0x1000)];
        assert_eq!(
            coalesce_unmap_runs(desc.clone(), UNMAP_CHUNK_BYTES),
            vec![(0x1000, 0x3000)]
        );

        // Cap splits contiguous runs strictly on segment boundaries (never mid-segment).
        assert_eq!(
            coalesce_unmap_runs(desc, 0x2000),
            vec![(0x1000, 0x2000), (0x3000, 0x1000)]
        );

        // A single segment larger than max_run_bytes stays intact without splitting.
        assert_eq!(
            coalesce_unmap_runs(vec![(0x1000, 0x4000), (0x5000, 0x1000)], 0x2000),
            vec![(0x1000, 0x4000), (0x5000, 0x1000)]
        );

        // Scattered runs with a gap coalesce per contiguous range and ignore zero-length spans.
        let mixed = vec![
            (0x8000, 0x2000),
            (0x1000, 0x1000),
            (0x4000, 0),
            (0xA000, 0x1000),
            (0x2000, 0x2000),
        ];
        assert_eq!(
            coalesce_unmap_runs(mixed, UNMAP_CHUNK_BYTES),
            vec![(0x1000, 0x3000), (0x8000, 0x3000)]
        );

        assert!(coalesce_unmap_runs(vec![], UNMAP_CHUNK_BYTES).is_empty());
    }

    #[test]
    fn coalesce_unmap_runs_indexed_tracks_exact_segment_membership_across_chunks() {
        let spans = vec![
            (0x3000, 0x1000, 3),
            (0x1000, 0x1000, 1),
            (0x2000, 0x1000, 2),
            (0x8000, 0x2000, 8),
        ];
        assert_eq!(
            coalesce_unmap_runs_indexed(spans, 0x2000),
            vec![
                (0x1000, 0x2000, vec![1, 2]),
                (0x3000, 0x1000, vec![3]),
                (0x8000, 0x2000, vec![8]),
            ]
        );
    }

    #[test]
    fn coalesce_access_runs_bounds_run_length_without_splitting_spans() {
        // 5 contiguous 16 MiB segments under the 32 MiB cap coalesce into [32M, 32M, 16M].
        let small = 16 << 20;
        let small_spans = (0..5).map(|i| (i * small, small, true));
        assert_eq!(
            coalesce_access_runs(small_spans, SET_ACCESS_CHUNK_BYTES),
            vec![
                (0, 2 * small, true),
                (2 * small, 2 * small, true),
                (4 * small, small, true),
            ]
        );

        // 128 MiB segments exceed the 32 MiB cap so each stays intact without coalescing into a
        // 256+ MiB cuMemSetAccess hold and without ever splitting mid-segment.
        let large = 128 << 20;
        let large_spans = (0..3).map(|i| (i * large, large, true));
        assert_eq!(
            coalesce_access_runs(large_spans, SET_ACCESS_CHUNK_BYTES),
            vec![
                (0, large, true),
                (large, large, true),
                (2 * large, large, true)
            ]
        );

        // Differing tags, gaps, zero-length spans, and spans larger than cap stay intact.
        let mixed = vec![
            (0, 64, 1),
            (64, 64, 1),
            (128, 64, 2),
            (192, 0, 2),
            (192, 64, 2),
            (512, 300, 1),
            (812, 64, 1),
        ];
        assert_eq!(
            coalesce_access_runs(mixed, 128),
            vec![(0, 128, 1), (128, 128, 2), (512, 300, 1), (812, 64, 1)]
        );
    }

    #[test]
    fn chunk_and_batch_constants_stay_tightly_bounded() {
        assert_eq!(UNMAP_CHUNK_BYTES, 8 << 20);
        assert_eq!(SET_ACCESS_CHUNK_BYTES, 32 << 20);
        assert_eq!(RELEASE_DRIVER_BATCH, 2);

        // Eight 4 MiB segments coalesce into four 8 MiB unmap runs (never 32 MiB).
        let seg = 4 << 20;
        let spans: Vec<(u64, usize)> = (0..8).map(|i| ((i * seg) as u64, seg)).collect();
        let runs = coalesce_unmap_runs(spans, UNMAP_CHUNK_BYTES);
        assert_eq!(runs.len(), 4);
        assert!(runs.iter().all(|&(_, len)| len == UNMAP_CHUNK_BYTES));
    }

    #[test]
    fn extract_release_handles_skips_shared_arcs_and_disarms_unique_owned_handles() {
        // Shared `OwnedAllocationHandle` (simulating a `SlabPool` clone) yields zero raw handles.
        // SAFETY: sentinel raw value is disarmed via `into_raw` below before drop so no CUDA call
        // runs on a CPU-only test host.
        let shared = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x1111) });
        let shared_clone = Arc::clone(&shared);
        let mut raw_handles = Vec::new();
        let mut reservations = Vec::new();
        extract_release_handles(
            ReleasedItem::Single {
                handle: shared_clone,
                created: None,
                reservation: None,
            },
            &mut raw_handles,
            &mut reservations,
        );
        assert!(raw_handles.is_empty());

        // Unique `OwnedAllocationHandle` extracts its raw value and disarms Drop.
        extract_release_handles(
            ReleasedItem::Single {
                handle: shared,
                created: None,
                reservation: None,
            },
            &mut raw_handles,
            &mut reservations,
        );
        assert_eq!(raw_handles, vec![(0x1111, 0)]);
    }

    #[test]
    fn serialized_driver_op_prevents_side_b_convoy_and_yields_to_collective_submit() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        static TEST_SERIAL: Mutex<()> = Mutex::new(());

        // 1. Strict single-active serialization across concurrent background threads.
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::new();
        for _ in 0..4 {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            workers.push(std::thread::spawn(move || {
                for _ in 0..50 {
                    let _op = SerializedDriverOp::enter(&TEST_SERIAL, "test_vmm_op");
                    let cur = active.fetch_add(1, Ordering::AcqRel) + 1;
                    peak.fetch_max(cur, Ordering::AcqRel);
                    std::thread::yield_now();
                    active.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for w in workers {
            w.join().ok();
        }
        assert_eq!(peak.load(Ordering::Acquire), 1);

        // 2. When thread 1 holds `SerializedDriverOp` and both a foreground `collective_submit`
        //    and a queued background thread 2 are waiting, dropping thread 1's guard wakes
        //    `collective_submit` BEFORE thread 2 can acquire `driver_gate`.
        let (t1_entered_tx, t1_entered_rx) = mpsc::sync_channel(1);
        let (t1_release_tx, t1_release_rx) = mpsc::sync_channel(1);
        let t1 = std::thread::spawn(move || {
            let _op = SerializedDriverOp::enter(&TEST_SERIAL, "test_t1");
            let _ = t1_entered_tx.send(());
            let _ = t1_release_rx.recv();
        });
        assert!(t1_entered_rx.recv_timeout(Duration::from_secs(2)).is_ok());

        let (t2_queued_tx, t2_queued_rx) = mpsc::sync_channel(1);
        let submit_done = Arc::new(AtomicBool::new(false));
        let submit_done_for_t2 = Arc::clone(&submit_done);
        let t2_jumped_ahead = Arc::new(AtomicBool::new(false));
        let t2_jumped_flag = Arc::clone(&t2_jumped_ahead);
        let t2 = std::thread::spawn(move || {
            let _ = t2_queued_tx.send(());
            let _op = SerializedDriverOp::enter(&TEST_SERIAL, "test_t2");
            if !submit_done_for_t2.load(Ordering::Acquire) {
                t2_jumped_flag.store(true, Ordering::Release);
            }
        });
        assert!(t2_queued_rx.recv_timeout(Duration::from_secs(2)).is_ok());

        let submit_done_for_fg = Arc::clone(&submit_done);
        let (fg_started_tx, fg_started_rx) = mpsc::sync_channel(1);
        let fg = std::thread::spawn(move || {
            let _ = fg_started_tx.send(());
            crate::driver_gate::enter_collective_submit();
            submit_done_for_fg.store(true, Ordering::Release);
            crate::driver_gate::exit_collective_submit();
        });
        assert!(fg_started_rx.recv_timeout(Duration::from_secs(2)).is_ok());

        // Give both waiters a moment to park on `TEST_SERIAL` / `driver_gate` using a condvar
        // timeout rather than sleeping in a polling loop.
        let park_cv = std::sync::Condvar::new();
        let park_mu = Mutex::new(false);
        let _ = park_cv.wait_timeout(lock(&park_mu), Duration::from_millis(15));

        let _ = t1_release_tx.send(());
        let _ = t1.join();
        let _ = fg.join();
        let _ = t2.join();

        assert!(submit_done.load(Ordering::Acquire));
        assert!(
            !t2_jumped_ahead.load(Ordering::Acquire),
            "queued serialized background op jumped ahead of waiting foreground collective_submit"
        );
    }
}

//! Batched VMM unmap coalescing and out-of-lock physical handle release.

use std::sync::Arc;

use super::dual::SegmentBacking;
use super::handle::OwnedAllocationHandle;
use super::physical::{PhysicalAllocation, count_created};
use super::range::VirtualRange;
use crate::driver::{Driver, driver};
use crate::{DeviceId, Result};

/// Maximum bytes unmapped in a single `cuMemUnmap` call (32 MiB), bounding each
/// [`crate::driver_gate::enter_driver_op`] hold so collective graph launches interleave promptly.
pub(super) const UNMAP_CHUNK_BYTES: usize = 32 << 20;

/// Maximum bytes granted in a single coalesced `cuMemSetAccess` call (256 MiB), bounding each
/// [`crate::driver_gate::enter_driver_op`] hold during large shared-segment imports and arena
/// permission transitions so foreground collectives interleave without multi-tens-of-ms stalls.
/// Coalescing never splits an individual segment.
pub(super) const SET_ACCESS_CHUNK_BYTES: usize = 256 << 20;

/// Number of `cuMemRelease` operations batched per [`crate::driver_gate::enter_driver_op`] entry.
pub(super) const RELEASE_DRIVER_BATCH: usize = 16;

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
        if items.is_empty() {
            return result;
        }
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return result.and(Err(error)),
        };
        let mut drained = items.drain(..);
        let mut reservations = Vec::with_capacity(RELEASE_DRIVER_BATCH);
        loop {
            let mut batch_count = 0usize;
            let batch_result = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                let mut batch_res = Ok(());
                for item in drained.by_ref().take(RELEASE_DRIVER_BATCH) {
                    batch_count += 1;
                    match item {
                        ReleasedItem::Dual {
                            backing,
                            reservation,
                        } => {
                            batch_res =
                                batch_res.and(release_backing_locked(self.device, driver, backing));
                            if let Some(res) = reservation {
                                reservations.push(res);
                            }
                        }
                        ReleasedItem::Single {
                            handle,
                            created,
                            reservation,
                        } => {
                            if let Some(owned) = Arc::into_inner(handle) {
                                // SAFETY: this was the last segment referencing the imported handle.
                                let released = driver.check(
                                    unsafe { driver.mem_release(owned.into_raw()) },
                                    "cuMemRelease",
                                );
                                batch_res = batch_res.and(released);
                            }
                            if let Some(created) = created {
                                // Release the creating handle synchronously when this mapping is
                                // its last owner, avoiding a flood of per-segment reclaimer
                                // closures.
                                if let Some(mut unique) = Arc::into_inner(created) {
                                    let (creating, created_bytes) = unique.take_created();
                                    if let Some(creating) = creating {
                                        // SAFETY: `unique` was the sole owner of the creating
                                        // handle.
                                        let creating_released = driver.check(
                                            unsafe { driver.mem_release(creating) },
                                            "cuMemRelease",
                                        );
                                        if creating_released.is_ok() && created_bytes > 0 {
                                            count_created(self.device, created_bytes, false);
                                        }
                                        batch_res = batch_res.and(creating_released);
                                    }
                                    drop(unique);
                                }
                            }
                            if let Some(res) = reservation {
                                reservations.push(res);
                            }
                        }
                    }
                }
                batch_res
            };
            result = result.and(batch_result);
            // Drop reservations strictly after `cuMemRelease` completes and outside `driver_gate`
            // so `Item::Private` lowers only once physical HBM has returned to the driver.
            reservations.clear();
            if batch_count < RELEASE_DRIVER_BATCH {
                break;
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

/// Immediately releases an already-unmapped physical handle (`cuMemRelease` + `count_created`)
/// while the caller already holds `driver_gate`. Shared slab handles whose [`crate::runtime::SlabPool`]
/// retains an `Arc` execute zero `cuMemRelease` calls.
fn release_backing_locked(
    device: DeviceId,
    driver: &Driver,
    backing: SegmentBacking,
) -> Result<()> {
    match backing {
        SegmentBacking::Owned(handle) => {
            if let Some(owned) = Arc::into_inner(handle) {
                // SAFETY: last owner of this physical handle after all aliases unmapped.
                driver.check(
                    unsafe { driver.mem_release(owned.into_raw()) },
                    "cuMemRelease",
                )
            } else {
                Ok(())
            }
        }
        SegmentBacking::Created(created) => release_physical_arc_locked(device, driver, created),
        SegmentBacking::Slabs(slabs) => {
            let mut result = Ok(());
            for slab in slabs {
                result = result.and(release_physical_arc_locked(device, driver, slab));
            }
            result
        }
    }
}

fn release_physical_arc_locked(
    device: DeviceId,
    driver: &Driver,
    created: Arc<PhysicalAllocation>,
) -> Result<()> {
    if let Some(mut unique) = Arc::into_inner(created) {
        let (creating, created_bytes) = unique.take_created();
        let res = if let Some(creating) = creating {
            // SAFETY: sole owner of creating handle after all aliases unmapped.
            let released = driver.check(unsafe { driver.mem_release(creating) }, "cuMemRelease");
            if released.is_ok() && created_bytes > 0 {
                count_created(device, created_bytes, false);
            }
            released
        } else {
            Ok(())
        };
        drop(unique);
        res
    } else {
        Ok(())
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
        let seg = 128 << 20;
        // 5 contiguous 128 MiB segments under a 256 MiB cap coalesce into [256M, 256M, 128M].
        let spans = (0..5).map(|i| (i * seg, seg, true));
        assert_eq!(
            coalesce_access_runs(spans, SET_ACCESS_CHUNK_BYTES),
            vec![
                (0, 2 * seg, true),
                (2 * seg, 2 * seg, true),
                (4 * seg, seg, true)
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
            vec![(0, 128, 1), (128, 128, 2), (512, 300, 1), (812, 64, 1),]
        );
    }
}

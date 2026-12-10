//! Batched VMM unmap/access coalescing and out-of-lock physical handle release.

use std::sync::Arc;

use super::dual::SegmentBacking;
use super::handle::OwnedAllocationHandle;
use super::physical::{PhysicalAllocation, count_created};
use super::range::VirtualRange;
use crate::driver::driver;
use crate::{DeviceId, Result, reclaim};

/// Coalesces ascending `(offset, bytes, tag)` spans into maximal contiguous runs whenever adjacent
/// spans carry the same `tag` (e.g. [`super::Protection`]), amortizing `cuMemSetAccess` calls.
pub(super) fn coalesce_access_runs<T: Copy + Eq>(
    spans: impl IntoIterator<Item = (usize, usize, T)>,
) -> Vec<(usize, usize, T)> {
    let mut runs: Vec<(usize, usize, T)> = Vec::new();
    for (offset, bytes, tag) in spans {
        if bytes == 0 {
            continue;
        }
        match runs.last_mut() {
            Some((start, len, run_tag))
                if start.checked_add(*len) == Some(offset)
                    && *run_tag == tag
                    && len.checked_add(bytes).is_some() =>
            {
                *len += bytes;
            }
            _ => runs.push((offset, bytes, tag)),
        }
    }
    runs
}

/// Coalesces an arbitrary set of `(address, bytes)` virtual-address spans into sorted maximal
/// contiguous runs so `cuMemUnmap` amortizes GPU MMU TLB shootdowns.
pub(super) fn coalesce_unmap_runs(mut spans: Vec<(u64, usize)>) -> Vec<(u64, usize)> {
    spans.retain(|&(_, len)| len > 0);
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable_by_key(|&(addr, _)| addr);
    let mut runs: Vec<(u64, usize)> = Vec::with_capacity(spans.len());
    for (addr, len) in spans {
        match runs.last_mut() {
            Some((run_addr, run_len))
                if run_addr.checked_add(*run_len as u64) == Some(addr)
                    && run_len.checked_add(len).is_some() =>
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
) -> Vec<(u64, usize, Vec<usize>)> {
    spans.retain(|&(_, len, _)| len > 0);
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable_by_key(|&(addr, _, _)| addr);
    let mut runs: Vec<(u64, usize, Vec<usize>)> = Vec::with_capacity(spans.len());
    for (addr, len, tag) in spans {
        match runs.last_mut() {
            Some((run_addr, run_len, tags))
                if run_addr.checked_add(*run_len as u64) == Some(addr)
                    && run_len.checked_add(len).is_some() =>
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

    /// Runs `cuMemRelease` on every detached handle under `driver_gate::enter_driver_op` and drops
    /// each private reservation strictly after its handle returns to the driver.
    pub fn release(mut self) -> Result<()> {
        self.release_in_place()
    }

    fn release_in_place(&mut self) -> Result<()> {
        let mut result = std::mem::replace(&mut self.unmap_result, Ok(()));
        let items = std::mem::take(&mut self.items);
        if items.is_empty() || reclaim::discarding() {
            return result;
        }
        let driver = match driver() {
            Ok(driver) => driver,
            Err(error) => return result.and(Err(error)),
        };

        let mut raw_handles: Vec<(u64, usize)> = Vec::with_capacity(items.len());
        let mut reservations = Vec::with_capacity(items.len());
        for item in items {
            extract_release_handles(item, &mut raw_handles, &mut reservations);
        }

        let mut released_created = 0_usize;
        for (raw, created_bytes) in raw_handles {
            if reclaim::discarding() {
                break;
            }
            let released = {
                let _gate = crate::driver_gate::enter_driver_op("cuMemRelease");
                // SAFETY: caller detached the sole remaining handle reference after all
                // virtual mappings were unmapped.
                driver.check(unsafe { driver.mem_release(raw) }, "cuMemRelease")
            };
            if released.is_ok() && created_bytes > 0 {
                released_created = released_created.saturating_add(created_bytes);
            }
            result = result.and(released);
        }
        if released_created > 0 {
            count_created(self.device, released_created, false);
        }
        // Drop reservations strictly after `cuMemRelease` completes and outside `driver_gate`
        // so `Item::Private` lowers only once physical HBM has returned to the driver.
        drop(reservations);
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
        let desc = vec![(0x3000, 0x1000), (0x2000, 0x1000), (0x1000, 0x1000)];
        assert_eq!(coalesce_unmap_runs(desc), vec![(0x1000, 0x3000)]);

        let mixed = vec![
            (0x8000, 0x2000),
            (0x1000, 0x1000),
            (0x4000, 0),
            (0xA000, 0x1000),
            (0x2000, 0x2000),
        ];
        assert_eq!(
            coalesce_unmap_runs(mixed),
            vec![(0x1000, 0x3000), (0x8000, 0x3000)]
        );
        assert!(coalesce_unmap_runs(vec![]).is_empty());
    }

    #[test]
    fn coalesce_unmap_runs_indexed_tracks_exact_segment_membership() {
        let spans = vec![
            (0x3000, 0x1000, 3),
            (0x1000, 0x1000, 1),
            (0x2000, 0x1000, 2),
            (0x8000, 0x2000, 8),
        ];
        assert_eq!(
            coalesce_unmap_runs_indexed(spans),
            vec![(0x1000, 0x3000, vec![1, 2, 3]), (0x8000, 0x2000, vec![8])]
        );
    }

    #[test]
    fn coalesce_access_runs_merges_contiguous_same_tag_spans() {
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
            coalesce_access_runs(mixed),
            vec![(0, 128, 1), (128, 128, 2), (512, 364, 1)]
        );
    }

    #[test]
    fn extract_release_handles_skips_shared_arcs_and_disarms_unique_owned_handles() {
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
}

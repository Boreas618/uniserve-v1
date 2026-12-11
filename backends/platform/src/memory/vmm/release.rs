//! Out-of-lock physical VMM handle release and deferred handle transfer.

use std::sync::Arc;

use super::dual::SegmentBacking;
use super::physical::{PhysicalAllocation, count_created};
use super::range::VirtualRange;
use crate::driver::driver;
use crate::{DeviceId, Result, reclaim};

pub(super) enum ReleasedItem {
    Dual {
        backing: SegmentBacking,
        reservation: Option<crate::private::PrivateReservation>,
    },
}

/// Already-unmapped physical handles detached from a [`super::DualMapping`].
///
/// Calling [`Self::release`] extracts uniquely owned physical handles in pure CPU code (dropping
/// shared slab `Arc` clones immediately so `SlabPool` refcounts stay exact) and defers every
/// `cuMemRelease` call asynchronously onto the `cuda-reclaim` background thread so calling and
/// inference threads never invoke the CUDA driver during handle teardown. Dropping a non-empty
/// batch without calling [`Self::release`] uses the same asynchronous deferral path so `Drop`
/// never executes `cuMemRelease` on the calling thread.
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

    /// Extracts detached physical handles on the calling thread (zero CUDA driver calls) and
    /// queues `cuMemRelease` + private-reservation teardown asynchronously onto `cuda-reclaim`.
    ///
    /// Returns the synchronous unmap status; any asynchronous `cuMemRelease` failure is recorded
    /// explicitly in `reclaim` and surfaced by [`reclaim::flush`].
    pub fn release(mut self) -> Result<()> {
        self.defer_release()
    }

    fn defer_release(&mut self) -> Result<()> {
        self.defer_release_with(|device, raw_handles, reservations| {
            reclaim::defer(move || release_handles_on_reclaimer(device, raw_handles, reservations));
        })
    }

    fn defer_release_with(
        &mut self,
        schedule: impl FnOnce(DeviceId, Vec<(u64, usize)>, Vec<crate::private::PrivateReservation>),
    ) -> Result<()> {
        let result = std::mem::replace(&mut self.unmap_result, Ok(()));
        let items = std::mem::take(&mut self.items);
        if items.is_empty() || reclaim::discarding() {
            return result;
        }

        let mut raw_handles: Vec<(u64, usize)> = Vec::with_capacity(items.len());
        let mut reservations = Vec::with_capacity(items.len());
        for item in items {
            extract_release_handles(item, &mut raw_handles, &mut reservations);
        }
        if raw_handles.is_empty() {
            drop(reservations);
            return result;
        }

        schedule(self.device, raw_handles, reservations);
        result
    }
}

/// Runs `cuMemRelease` on every uniquely owned detached handle on the `cuda-reclaim` thread under
/// `driver_gate::enter_driver_op`, updates `created_bytes`, and drops private reservations
/// strictly after physical HBM returns to the driver.
fn release_handles_on_reclaimer(
    device: DeviceId,
    raw_handles: Vec<(u64, usize)>,
    reservations: Vec<crate::private::PrivateReservation>,
) -> Result<()> {
    if raw_handles.is_empty() || reclaim::discarding() {
        drop(reservations);
        return Ok(());
    }
    let driver = driver()?;
    let mut result = Ok(());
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
        count_created(device, released_created, false);
    }
    // Drop reservations strictly after `cuMemRelease` completes and outside `driver_gate`
    // so `Item::Private` lowers only once physical HBM has returned to the driver.
    drop(reservations);
    result
}

impl Drop for ReleasedSegments {
    fn drop(&mut self) {
        let _ = self.defer_release();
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
    use super::super::handle::OwnedAllocationHandle;
    use super::*;

    #[test]
    fn extract_release_handles_skips_shared_arcs_and_disarms_unique_owned_handles() {
        // SAFETY: sentinel raw value is disarmed via `into_raw` below before drop so no CUDA call
        // runs on a CPU-only test host.
        let shared = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x1111) });
        let shared_clone = Arc::clone(&shared);
        let mut raw_handles = Vec::new();
        let mut reservations = Vec::new();
        extract_release_handles(
            ReleasedItem::Dual {
                backing: SegmentBacking::Owned(shared_clone),
                reservation: None,
            },
            &mut raw_handles,
            &mut reservations,
        );
        assert!(raw_handles.is_empty());

        extract_release_handles(
            ReleasedItem::Dual {
                backing: SegmentBacking::Owned(shared),
                reservation: None,
            },
            &mut raw_handles,
            &mut reservations,
        );
        assert_eq!(raw_handles, vec![(0x1111, 0)]);
    }

    #[test]
    fn shared_arc_release_skips_defer_and_unique_handle_defers_off_calling_thread() {
        // Shared slab handle: `Arc::into_inner` yields `None`, so `defer_release_with` never
        // schedules a background `cuMemRelease` and drops the mapping's `Arc` clone immediately.
        // SAFETY: synthetic dummy handle used only to verify `Arc` refcount behavior without CUDA.
        let shared = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x2222) });
        let mut batch = ReleasedSegments {
            device: DeviceId(0),
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(Arc::clone(&shared)),
                reservation: None,
            }],
        };
        let mut scheduled = false;
        batch
            .defer_release_with(|_, _, _| {
                scheduled = true;
            })
            .unwrap();
        assert!(
            !scheduled,
            "shared slab handles must not schedule cuMemRelease"
        );
        assert_eq!(Arc::strong_count(&shared), 1);
        let _ = Arc::into_inner(shared).unwrap().into_raw();

        // Unique handle: `defer_release_with` extracts the raw handle synchronously and hands it
        // to the asynchronous reclaim scheduler without invoking any CUDA driver call inline.
        // SAFETY: synthetic dummy handle passed to a test closure that never invokes CUDA.
        let unique = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x3333) });
        let mut batch = ReleasedSegments {
            device: DeviceId(2),
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(unique),
                reservation: None,
            }],
        };
        let mut deferred: Option<(DeviceId, Vec<(u64, usize)>)> = None;
        batch
            .defer_release_with(|device, handles, _reservations| {
                deferred = Some((device, handles));
            })
            .unwrap();
        assert_eq!(deferred, Some((DeviceId(2), vec![(0x3333, 0)])));

        // Verify `reclaim::defer` runs the scheduled release strictly on the background
        // `cuda-reclaim` thread rather than on the calling thread.
        let caller_tid = std::thread::current().id();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        // SAFETY: synthetic dummy handle inspected in a test closure without invoking CUDA.
        let unique_async = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x4444) });
        let mut async_batch = ReleasedSegments {
            device: DeviceId(0),
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(unique_async),
                reservation: None,
            }],
        };
        async_batch
            .defer_release_with(move |_device, handles, _reservations| {
                reclaim::defer(move || {
                    let _ = tx.send((std::thread::current().id(), handles));
                    Ok(())
                });
            })
            .unwrap();
        let (worker_tid, handles) = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("deferred release must execute on background reclaimer thread");
        assert_ne!(
            worker_tid, caller_tid,
            "physical handle release must execute off the calling/inference thread"
        );
        assert_eq!(handles, vec![(0x4444, 0)]);
    }
}

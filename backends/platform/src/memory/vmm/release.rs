//! Out-of-lock physical VMM handle release and deferred handle transfer.

use std::sync::Arc;

use super::dual::SegmentBacking;
use super::handle::OwnedAllocationHandle;
use super::physical::{PhysicalAllocation, count_created};
use super::range::VirtualRange;
use crate::driver::driver;
use crate::{DeviceId, Result, reclaim};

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

//! Out-of-lock physical VMM handle release and deferred handle transfer.

use std::sync::Arc;

use super::dual::SegmentBacking;
use super::physical::PhysicalAllocation;
use super::range::VirtualRange;
use crate::Background;
use crate::context::DeviceState;
use crate::driver::driver;
use crate::{Result, reclaim};

/// One detached VMM physical handle queued for asynchronous `cuMemRelease` on `cuda-reclaim`.
///
/// Handles extracted from a [`PhysicalAllocation`] retain the exact originating `Arc<DeviceState>`
/// so `created_bytes` is decremented on that state directly even though `cuda-reclaim` runs off
/// the originating thread (and without any test-scoped thread-local state).
struct ReleaseHandle {
    raw: u64,
    created_bytes: usize,
    state: Option<Arc<DeviceState>>,
}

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
    pub(super) unmap_result: Result<()>,
    pub(super) items: Vec<ReleasedItem>,
}

impl ReleasedSegments {
    /// Start a release batch for private leases whose mapping has already
    /// gone away, including a mapping that failed to install.
    pub fn empty() -> Self {
        Self {
            unmap_result: Ok(()),
            items: Vec::new(),
        }
    }

    /// Retire a private lease with its unmapped segments. The final handle
    /// and its charge follow the same completion even when the lease and
    /// the detached mapping carried references to the same allocation.
    pub fn retire_private(
        &mut self,
        lease: crate::runtime::SlabLease,
        reservation: crate::private::PrivateReservation,
    ) {
        self.items.push(ReleasedItem::Dual {
            backing: SegmentBacking::Slabs(lease.retire()),
            reservation: Some(reservation),
        });
    }

    /// Extracts detached physical handles on the calling thread (zero CUDA driver calls) and
    /// queues `cuMemRelease` + private-reservation teardown asynchronously onto `cuda-reclaim`.
    ///
    /// Returns the [`reclaim::Completion`] the release thread signals once every `cuMemRelease`
    /// of this batch ran (at once when the batch holds no uniquely owned handle): a caller that
    /// states the release to the Storage Server waits on it first, so the driver has the storage
    /// back before anyone is granted it. A caller that drops the completion leaves an
    /// asynchronous `cuMemRelease` failure to [`reclaim::flush`].
    ///
    /// # Errors
    ///
    /// The synchronous unmap status. The handles that were unmapped are queued for release all
    /// the same.
    pub fn release(mut self) -> Result<reclaim::Completion> {
        self.defer_release()
    }

    fn defer_release(&mut self) -> Result<reclaim::Completion> {
        let mut released = reclaim::Completion::done();

        let unmapped = self.defer_release_with(|raw_handles, reservations| {
            released = reclaim::defer_observed(move |background| {
                release_handles_on_reclaimer(background, raw_handles, reservations)
            });
        });

        unmapped.map(|()| released)
    }

    fn defer_release_with(
        &mut self,
        schedule: impl FnOnce(Vec<ReleaseHandle>, Vec<crate::private::PrivateReservation>),
    ) -> Result<()> {
        let result = std::mem::replace(&mut self.unmap_result, Ok(()));
        let items = std::mem::take(&mut self.items);
        if items.is_empty() || reclaim::discarding() {
            return result;
        }

        let mut raw_handles: Vec<ReleaseHandle> = Vec::with_capacity(items.len());
        let mut reservations = Vec::with_capacity(items.len());
        for item in items {
            extract_release_handles(item, &mut raw_handles, &mut reservations);
        }
        if raw_handles.is_empty() {
            drop(reservations);
            return result;
        }

        schedule(raw_handles, reservations);
        result
    }
}

/// Runs `release_handle` on every uniquely owned detached handle on the `cuda-reclaim` thread,
/// decrements each handle's captured `DeviceState::created_bytes` strictly after its release
/// succeeds, and drops private reservations strictly after physical HBM returns to the driver.
fn release_handles_with(
    raw_handles: Vec<ReleaseHandle>,
    reservations: Vec<crate::private::PrivateReservation>,
    mut release_handle: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    if raw_handles.is_empty() || reclaim::discarding() {
        drop(reservations);
        return Ok(());
    }
    let mut result = Ok(());
    for entry in raw_handles {
        if reclaim::discarding() {
            break;
        }
        let released = release_handle(entry.raw);
        if released.is_ok()
            && entry.created_bytes > 0
            && let Some(state) = entry.state
        {
            state.sub_created_bytes(entry.created_bytes);
        }
        result = result.and(released);
    }
    // Drop reservations strictly after `cuMemRelease` completes and outside `driver_gate`
    // so `Item::Private` lowers only once physical HBM has returned to the driver.
    drop(reservations);
    result
}

/// Runs `cuMemRelease` on every uniquely owned detached handle on the `cuda-reclaim` thread under
/// `driver_gate::enter_driver_op`, updates each handle's originating `DeviceState::created_bytes`,
/// and drops private reservations strictly after physical HBM returns to the driver.
fn release_handles_on_reclaimer(
    background: &Background,
    raw_handles: Vec<ReleaseHandle>,
    reservations: Vec<crate::private::PrivateReservation>,
) -> Result<()> {
    if raw_handles.is_empty() || reclaim::discarding() {
        drop(reservations);
        return Ok(());
    }
    let driver = driver()?;
    release_handles_with(raw_handles, reservations, |raw| {
        let _gate = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
        // SAFETY: caller detached the sole remaining handle reference after all
        // virtual mappings were unmapped.
        driver.check(unsafe { driver.mem_release(raw) }, "cuMemRelease")
    })
}

impl Drop for ReleasedSegments {
    fn drop(&mut self) {
        let _ = self.defer_release();
    }
}

/// Extracts raw detached handles owned solely by `item` and moves any attached private-ledger
/// reservation into `reservations` without invoking any CUDA driver calls.
///
/// Shared slab handles whose [`crate::runtime::SlabPool`] still retains an `Arc` contribute zero
/// entries so releasing parked/shared slabs skips `driver_gate` completely.
fn extract_release_handles(
    item: ReleasedItem,
    out_handles: &mut Vec<ReleaseHandle>,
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

fn extract_backing_handles(backing: SegmentBacking, out_handles: &mut Vec<ReleaseHandle>) {
    match backing {
        SegmentBacking::Owned(handle) => {
            if let Some(owned) = Arc::into_inner(handle) {
                let raw = owned.into_raw();
                if raw != 0 {
                    out_handles.push(ReleaseHandle {
                        raw,
                        created_bytes: 0,
                        state: None,
                    });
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
    out_handles: &mut Vec<ReleaseHandle>,
) {
    if let Some(mut unique) = Arc::into_inner(created) {
        let (creating, created_bytes, state) = unique.take_created();
        if let Some(creating) = creating
            && creating != 0
        {
            out_handles.push(ReleaseHandle {
                raw: creating,
                created_bytes,
                state: Some(state),
            });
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
        let (creating, created_bytes, _state) = unique.take_created();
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
    use crate::DeviceId;
    use crate::context::TestDeviceScope;

    fn handle_pairs(handles: &[ReleaseHandle]) -> Vec<(u64, usize)> {
        handles
            .iter()
            .map(|entry| (entry.raw, entry.created_bytes))
            .collect()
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
        assert_eq!(handle_pairs(&raw_handles), vec![(0x1111, 0)]);
        assert!(raw_handles[0].state.is_none());
    }

    #[test]
    fn shared_arc_release_skips_defer_and_unique_handle_defers_off_calling_thread() {
        // Shared slab handle: `Arc::into_inner` yields `None`, so `defer_release_with` never
        // schedules a background `cuMemRelease` and drops the mapping's `Arc` clone immediately.
        // SAFETY: synthetic dummy handle used only to verify `Arc` refcount behavior without CUDA.
        let shared = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x2222) });
        let mut batch = ReleasedSegments {
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(Arc::clone(&shared)),
                reservation: None,
            }],
        };
        let mut scheduled = false;
        batch
            .defer_release_with(|_, _| {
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
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(unique),
                reservation: None,
            }],
        };
        let mut deferred: Option<Vec<(u64, usize)>> = None;
        batch
            .defer_release_with(|handles, _reservations| {
                deferred = Some(handle_pairs(&handles));
            })
            .unwrap();
        assert_eq!(deferred, Some(vec![(0x3333, 0)]));

        // Verify `reclaim::defer` runs the scheduled release strictly on the background
        // `cuda-reclaim` thread rather than on the calling thread.
        let caller_tid = std::thread::current().id();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        // SAFETY: synthetic dummy handle inspected in a test closure without invoking CUDA.
        let unique_async = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x4444) });
        let mut async_batch = ReleasedSegments {
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(unique_async),
                reservation: None,
            }],
        };
        async_batch
            .defer_release_with(move |handles, _reservations| {
                reclaim::defer(move |_background| {
                    let _ = tx.send((std::thread::current().id(), handle_pairs(&handles)));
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

    #[test]
    fn released_segments_decrements_originating_device_state_on_reclaimer_without_touching_process_table()
     {
        crate::background::run(crate::Admission::Immediate, |background| {
            let device = DeviceId(0);
            let process_before = crate::created_bytes(device);

            let scope = TestDeviceScope::new();
            let _entered = scope.enter();
            let alloc = Arc::new(PhysicalAllocation::synthetic_for_test(device, 0x5555, 8192));
            assert_eq!(crate::created_bytes(device), 8192);

            let caller_tid = std::thread::current().id();
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let mut batch = ReleasedSegments {
                unmap_result: Ok(()),
                items: vec![ReleasedItem::Dual {
                    backing: SegmentBacking::Created(alloc),
                    reservation: None,
                }],
            };
            batch
                .defer_release_with(move |handles, reservations| {
                    reclaim::defer(move |_background| {
                        let mut released_raws = Vec::new();
                        let outcome = release_handles_with(handles, reservations, |raw| {
                            released_raws.push(raw);
                            Ok(())
                        });
                        let _ = tx.send((std::thread::current().id(), released_raws));
                        outcome
                    });
                })
                .unwrap();

            let (worker_tid, released_raws) = rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("reclaimer thread must complete deferred physical release");
            reclaim::flush(background).unwrap();

            assert_ne!(worker_tid, caller_tid);
            assert_eq!(released_raws, vec![0x5555]);
            assert_eq!(
                crate::created_bytes(device),
                0,
                "originating TestDeviceScope DeviceState::created_bytes must return to 0"
            );

            drop(_entered);
            assert_eq!(
                crate::created_bytes(device),
                process_before,
                "PROCESS_DEVICES created_bytes must remain completely untouched"
            );
        })
    }
}

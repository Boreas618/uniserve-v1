//! Out-of-lock physical VMM handle release and deferred handle transfer.

use std::any::Any;
use std::sync::Arc;

use super::dual::SegmentBacking;
use super::physical::PhysicalAllocation;
use super::range::VirtualRange;
use crate::context::DeviceState;
use crate::driver::driver;
use crate::{Background, Completed, DeviceId, Event, Quiet, Reclaim, Result, Stream, reclaim};

/// Compile-time proof that all GPU stream work accessing VMM segments on [`Self::device`] has
/// completed (or that the segments were never exposed to any GPU stream or had all GPU leases
/// returned).
///
/// Every destructive [`super::DualMapping`] operation that issues `cuMemUnmap` (`release_segment`,
/// `release_segments`, `take_release_segments*`, `park_range*`, `move_segment*`) requires a
/// `&StreamFence` whose device matches the mapping's device, making un-fenced VMM unmaps
/// unrepresentable at compile time.
///
/// External code cannot forge a `StreamFence` via struct literal:
///
/// ```compile_fail,E0451
/// let _fence = platform::StreamFence { device: platform::DeviceId(0) };
/// ```
///
/// Nor mint one from an un-awaited [`Event<Pending>`]:
///
/// ```compile_fail,E0308
/// let pending = platform::Event::empty();
/// let _fence = platform::StreamFence::from_completed(platform::DeviceId(0), &pending);
/// ```
///
/// Nor call [`platform::DualMapping::release_segments`] without a `&StreamFence`:
///
/// ```compile_fail,E0061
/// fn unmap_without_fence(
///     mapping: &mut platform::DualMapping,
///     reclaim: &platform::Reclaim,
/// ) -> platform::Result<()> {
///     let _ = mapping.release_segments(reclaim, &[0])?;
///     Ok(())
/// }
/// ```
///
/// Nor block on [`StreamFence::fence_device`] from a `cuda-reclaim` callback (which holds only
/// `&Reclaim`, not `&Background`):
///
/// ```compile_fail,E0308
/// platform::reclaim::defer(|reclaim| {
///     let _fence = platform::StreamFence::fence_device(reclaim, platform::DeviceId(0))?;
///     Ok(())
/// });
/// ```
#[must_use = "a StreamFence proves GPU completion for VMM unmap, park, and move operations"]
#[derive(Debug)]
pub struct StreamFence {
    device: DeviceId,
}

impl StreamFence {
    /// Mints a fence proof for `device` from a hardware-observed [`Event<Completed, T>`].
    pub fn from_completed<T>(device: DeviceId, _completed: &Event<Completed, T>) -> Self {
        Self { device }
    }

    /// Mints a fence proof from a device-wide [`Quiet`] observation ([`crate::quiesce`]).
    pub fn from_quiet(quiet: &Quiet) -> Self {
        Self {
            device: quiet.device(),
        }
    }

    /// Synchronizes `stream` (requiring `&Background`) and mints a fence proof for
    /// `stream.device()`.
    ///
    /// # Errors
    ///
    /// Returns any device fault reported by `cuStreamSynchronize`.
    pub fn synchronize_stream(_background: &Background, stream: &Stream) -> Result<Self> {
        stream.synchronize()?;
        Ok(Self {
            device: stream.device(),
        })
    }

    /// Records a fence across every non-capturing stream of `device` in the active
    /// [`crate::StreamScope`], awaits completion on the calling background thread, and mints a
    /// fence proof.
    ///
    /// # Errors
    ///
    /// Returns any device fault reported while recording or awaiting the fence.
    pub fn fence_device(_background: &Background, device: DeviceId) -> Result<Self> {
        let completed = crate::fence_streams(device)?.wait()?;
        Ok(Self::from_completed(device, &completed))
    }

    /// Explicit typed fence proof for storage that was never exposed to any GPU stream, kernel,
    /// page table, or `LocalCopy` buffer registry (such as freshly allocated segments rolled back
    /// before publication, or segments whose every GPU [`crate::Lease`] has already dropped after
    /// hardware completion).
    pub fn unexposed(device: DeviceId) -> Self {
        Self { device }
    }

    /// The device whose stream work this fence covers.
    pub fn device(&self) -> DeviceId {
        self.device
    }
}

/// Linear release handle pairing one or more asynchronous `cuMemRelease` [`reclaim::Completion`]s
/// with a caller payload `T` that must not be acted on (such as Storage Server key unretention or
/// external capacity release notifications) until `cuda-reclaim` finishes returning physical HBM
/// to the CUDA driver.
///
/// The inner payload `T` is unreachable until [`Self::wait`] consumes `self` with `&Background`
/// (excluding deferred `cuda-reclaim` callbacks that hold only `&Reclaim` at compile time):
///
/// ```compile_fail,E0616
/// fn steal_payload(pending: platform::PendingRelease<u64>) -> u64 {
///     pending.payload
/// }
/// ```
///
/// ```compile_fail,E0308
/// platform::reclaim::defer(|reclaim| {
///     let pending = platform::PendingRelease::ready(());
///     pending.wait(reclaim)
/// });
/// ```
#[must_use = "await PendingRelease::wait(background) before notifying external owners or call into_detached()"]
pub struct PendingRelease<T = ()> {
    completions: Vec<reclaim::Completion>,
    payload: T,
}

impl<T> PendingRelease<T> {
    /// A release with no pending `cuMemRelease` work: [`Self::wait`] returns `payload` immediately.
    pub fn ready(payload: T) -> Self {
        Self {
            completions: Vec::new(),
            payload,
        }
    }

    /// Pairs a single [`reclaim::Completion`] with `payload`.
    pub fn from_completion(completion: reclaim::Completion, payload: T) -> Self {
        Self {
            completions: vec![completion],
            payload,
        }
    }

    /// Combines multiple pending releases behind one barrier carrying `payload`.
    pub fn combine<I>(releases: I, payload: T) -> Self
    where
        I: IntoIterator<Item = PendingRelease<()>>,
    {
        let mut completions = Vec::new();
        for release in releases {
            completions.extend(release.completions);
        }
        Self {
            completions,
            payload,
        }
    }

    /// Blocks until every underlying `cuMemRelease` has completed on `cuda-reclaim`, then returns
    /// the guarded `payload`.
    ///
    /// # Errors
    ///
    /// Returns the first release or reclaimer failure; all remaining completions are still awaited
    /// so no `cuMemRelease` is left running behind an error return.
    pub fn wait(self, background: &Background) -> Result<T> {
        let mut first_error = None;
        for completion in self.completions {
            if let Err(error) = completion.wait(background)
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(self.payload),
        }
    }

    /// Explicitly detaches asynchronous `cuMemRelease` completion (leaving any failure to
    /// [`reclaim::flush`]) and returns `payload`. Use only when no external owner waits for
    /// physical HBM to return to the driver (for example, teardown running on `cuda-reclaim` or
    /// error-rollback orphans).
    pub fn into_detached(self) -> T {
        drop(self.completions);
        self.payload
    }
}

impl PendingRelease<()> {
    /// Attaches a post-release payload `payload` that will become accessible only after
    /// [`Self::wait`] observes `cuMemRelease` completion.
    pub fn with_payload<U>(self, payload: U) -> PendingRelease<U> {
        PendingRelease {
            completions: self.completions,
            payload,
        }
    }
}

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
    pub(super) deferred_payloads: Vec<Box<dyn Any + Send>>,
}

impl ReleasedSegments {
    /// Start a release batch for private leases whose mapping has already
    /// gone away, including a mapping that failed to install.
    pub fn empty() -> Self {
        Self {
            unmap_result: Ok(()),
            items: Vec::new(),
            deferred_payloads: Vec::new(),
        }
    }

    /// Attaches an arbitrary caller payload to drop on `cuda-reclaim` strictly AFTER every
    /// `cuMemRelease` and private-reservation lowering of this batch has completed.
    pub fn defer_payload<T: Send + 'static>(&mut self, payload: T) {
        self.deferred_payloads.push(Box::new(payload));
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
    /// Returns a linear [`PendingRelease`] that resolves once every `cuMemRelease` of this batch
    /// ran (at once when the batch holds no uniquely owned handle): a caller that states the
    /// release to the Storage Server awaits [`PendingRelease::wait`] first so the driver has the
    /// storage back before anyone is granted it. A caller that opts into fire-and-forget teardown
    /// calls [`PendingRelease::into_detached`], leaving any asynchronous failure to
    /// [`reclaim::flush`].
    ///
    /// # Errors
    ///
    /// The synchronous unmap status. The handles that were unmapped are queued for release all
    /// the same.
    pub fn release(mut self) -> Result<PendingRelease<()>> {
        self.defer_release()
            .map(|completion| PendingRelease::from_completion(completion, ()))
    }

    /// Like [`Self::release`], guarding caller `payload` inside the returned [`PendingRelease<T>`]
    /// until `cuda-reclaim` finishes every `cuMemRelease`.
    pub fn release_with<T>(mut self, payload: T) -> Result<PendingRelease<T>> {
        self.defer_release()
            .map(|completion| PendingRelease::from_completion(completion, payload))
    }

    fn defer_release(&mut self) -> Result<reclaim::Completion> {
        let mut released = reclaim::Completion::done();

        let unmapped = self.defer_release_with(|raw_handles, reservations, payloads| {
            released = reclaim::defer_observed(move |background| {
                let outcome = release_handles_on_reclaimer(background, raw_handles, reservations);
                // Drop caller payloads strictly after `cuMemRelease` and private reservations.
                drop(payloads);
                outcome
            });
        });

        unmapped.map(|()| released)
    }

    fn defer_release_with(
        &mut self,
        schedule: impl FnOnce(
            Vec<ReleaseHandle>,
            Vec<crate::private::PrivateReservation>,
            Vec<Box<dyn Any + Send>>,
        ),
    ) -> Result<()> {
        let result = std::mem::replace(&mut self.unmap_result, Ok(()));
        let items = std::mem::take(&mut self.items);
        let deferred_payloads = std::mem::take(&mut self.deferred_payloads);
        if (items.is_empty() && deferred_payloads.is_empty()) || reclaim::discarding() {
            drop(deferred_payloads);
            return result;
        }

        let mut raw_handles: Vec<ReleaseHandle> = Vec::with_capacity(items.len());
        let mut reservations = Vec::with_capacity(items.len());
        for item in items {
            extract_release_handles(item, &mut raw_handles, &mut reservations);
        }
        if raw_handles.is_empty() {
            drop(reservations);
            drop(deferred_payloads);
            return result;
        }

        schedule(raw_handles, reservations, deferred_payloads);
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
    reclaim: &Reclaim,
    raw_handles: Vec<ReleaseHandle>,
    reservations: Vec<crate::private::PrivateReservation>,
) -> Result<()> {
    if raw_handles.is_empty() || reclaim::discarding() {
        drop(reservations);
        return Ok(());
    }
    let driver = driver()?;
    release_handles_with(raw_handles, reservations, |raw| {
        let gate = crate::driver_gate::enter_driver_op(reclaim, "cuMemRelease");
        // SAFETY: caller detached the sole remaining handle reference after all
        // virtual mappings were unmapped.
        driver.check(unsafe { driver.mem_release(&gate, raw) }, "cuMemRelease")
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
            deferred_payloads: Vec::new(),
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
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(unique),
                reservation: None,
            }],
            deferred_payloads: Vec::new(),
        };
        let mut deferred: Option<Vec<(u64, usize)>> = None;
        batch
            .defer_release_with(|handles, _reservations, _payloads| {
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
            deferred_payloads: Vec::new(),
        };
        async_batch
            .defer_release_with(move |handles, _reservations, _payloads| {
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
                deferred_payloads: Vec::new(),
            };
            batch
                .defer_release_with(move |handles, reservations, payloads| {
                    reclaim::defer(move |_background| {
                        let mut released_raws = Vec::new();
                        let outcome = release_handles_with(handles, reservations, |raw| {
                            released_raws.push(raw);
                            Ok(())
                        });
                        drop(payloads);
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

    #[test]
    fn stream_fence_binds_exact_device_from_completed_event() {
        let completed = Event::empty().wait().expect("empty event completes");
        let fence = StreamFence::from_completed(DeviceId(3), &completed);
        assert_eq!(fence.device(), DeviceId(3));

        let unexposed = StreamFence::unexposed(DeviceId(1));
        assert_eq!(unexposed.device(), DeviceId(1));
    }

    #[test]
    fn pending_release_delivers_payload_only_after_reclaimer_completion() {
        use std::sync::atomic::{AtomicBool, Ordering};

        crate::background::run(crate::Admission::Immediate, |background| {
            let ran = Arc::new(AtomicBool::new(false));
            let ran_bg = Arc::clone(&ran);
            let completion = reclaim::defer_observed(move |_reclaim| {
                ran_bg.store(true, Ordering::Release);
                Ok(())
            });
            let pending = PendingRelease::from_completion(completion, "keys-ready");
            let payload = pending
                .wait(background)
                .expect("observed release completion must succeed");
            assert!(
                ran.load(Ordering::Acquire),
                "reclaimer closure must finish before PendingRelease::wait returns payload"
            );
            assert_eq!(payload, "keys-ready");

            let combined = PendingRelease::combine(
                [PendingRelease::ready(()), PendingRelease::ready(())],
                42usize,
            );
            assert_eq!(combined.wait(background).unwrap(), 42);
        });
    }

    #[test]
    fn deferred_payloads_drop_strictly_after_handle_release() {
        use std::sync::Mutex;

        struct DropProbe {
            events: Arc<Mutex<Vec<&'static str>>>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.events.lock().unwrap().push("payload_dropped");
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        // SAFETY: synthetic dummy handle disarmed inside the test closure without CUDA calls.
        let unique = Arc::new(unsafe { OwnedAllocationHandle::from_raw(0x6666) });
        let mut batch = ReleasedSegments {
            unmap_result: Ok(()),
            items: vec![ReleasedItem::Dual {
                backing: SegmentBacking::Owned(unique),
                reservation: None,
            }],
            deferred_payloads: Vec::new(),
        };
        batch.defer_payload(DropProbe {
            events: Arc::clone(&events),
        });
        let events_release = Arc::clone(&events);
        batch
            .defer_release_with(move |handles, reservations, payloads| {
                release_handles_with(handles, reservations, |_| {
                    events_release.lock().unwrap().push("mem_release");
                    Ok(())
                })
                .unwrap();
                drop(payloads);
            })
            .unwrap();
        assert_eq!(
            *events.lock().unwrap(),
            vec!["mem_release", "payload_dropped"],
            "caller payload must drop strictly after cuMemRelease completes"
        );
    }
}

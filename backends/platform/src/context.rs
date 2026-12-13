//! Primary context retention, per-device state ownership, and per-thread selection.

#[cfg(test)]
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError};

use crate::driver::{Handle, driver, in_context};
use crate::kernel::library::DeviceLibraryCache;
use crate::memory::private::DeviceEntry;
use crate::memory::vmm::HandleType;
use crate::regions::DeviceRegions;
use crate::stream::GreenContext;
use crate::sys::cuda as sys;
use crate::trace::{RefusalLog, Refused};
use crate::{DeviceId, Error, Result, lock};

/// Serializes [`PrimaryContext::reset_all`] without blocking lock-free [`PrimaryContext::is_reset`]
/// queries from teardown drops.
static RESET_LOCK: Mutex<()> = Mutex::new(());

/// Whether [`PrimaryContext::reset_all`] has begun tearing down primary contexts.
static RESET_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

/// Explicit per-device mutable state tied to the primary-context lifecycle on one GPU.
///
/// Consolidates the device-scoped tables (region permission map, private memory accounting and
/// segment pool, VMM created-byte accounting, shareable-handle probe cache, background Green
/// Context cache, and content-addressed CUDA library cache) under one owner so
/// [`PrimaryContext::reset_all`] tears down every device deterministically without unordered global
/// reset hooks, and unit tests can bind an isolated [`DeviceTable`] without synthetic device
/// ordinals.
pub(crate) struct DeviceState {
    device: DeviceId,
    regions: Arc<DeviceRegions>,
    private: Arc<DeviceEntry>,
    created_bytes: AtomicU64,
    probed_handle_type: Mutex<Option<HandleType>>,
    background_green_ctx: Mutex<Option<Arc<GreenContext>>>,
    libraries: DeviceLibraryCache,
}

impl DeviceState {
    fn new(device: DeviceId) -> Self {
        Self {
            device,
            regions: Arc::new(DeviceRegions::new(device)),
            private: Arc::new(DeviceEntry::new(device)),
            created_bytes: AtomicU64::new(0),
            probed_handle_type: Mutex::new(None),
            background_green_ctx: Mutex::new(None),
            libraries: DeviceLibraryCache::new(),
        }
    }

    pub(crate) fn device(&self) -> DeviceId {
        self.device
    }

    pub(crate) fn regions(&self) -> Arc<DeviceRegions> {
        Arc::clone(&self.regions)
    }

    pub(crate) fn private(&self) -> Arc<DeviceEntry> {
        Arc::clone(&self.private)
    }

    pub(crate) fn created_bytes(&self) -> u64 {
        self.created_bytes.load(Ordering::Acquire)
    }

    pub(crate) fn add_created_bytes(&self, bytes: usize) {
        let delta = bytes as u64;
        if delta == 0 {
            return;
        }
        let mut cur = self.created_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(delta);
            match self.created_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    pub(crate) fn sub_created_bytes(&self, bytes: usize) {
        let delta = bytes as u64;
        if delta == 0 {
            return;
        }
        let mut cur = self.created_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(delta);
            match self.created_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    pub(crate) fn probed_handle_type(&self) -> &Mutex<Option<HandleType>> {
        &self.probed_handle_type
    }

    pub(crate) fn background_green_ctx(&self) -> &Mutex<Option<Arc<GreenContext>>> {
        &self.background_green_ctx
    }

    pub(crate) fn libraries(&self) -> &DeviceLibraryCache {
        &self.libraries
    }

    /// Releases every retained handle and resets mutable caches on this device outside all locks.
    ///
    /// Explicitly drops cached [`GreenContext`] and [`LoadedLibrary`](crate::kernel::library)
    /// entries so no `DeviceState -> PrimaryContext -> ContextRetain -> DeviceState` reference
    /// cycle can survive context reset.
    fn reset(&self) -> (u64, RefusalLog) {
        let retired_regions = self.regions.take_stats_and_clear();
        self.private.reset();
        self.created_bytes.store(0, Ordering::Release);
        *lock(&self.probed_handle_type) = None;
        let green = lock(&self.background_green_ctx).take();
        drop(green);
        self.libraries.clear();
        retired_regions
    }
}

/// Process-level or test-scoped table mapping each touched [`DeviceId`] to its [`DeviceState`].
pub(crate) struct DeviceTable {
    devices: Mutex<BTreeMap<DeviceId, Arc<DeviceState>>>,
    /// Region permission-map stats folded from devices cleared by [`Self::reset_all`] so
    /// [`crate::regions::conformance`] remains monotone across context resets.
    retired_regions: Mutex<(u64, RefusalLog)>,
}

impl DeviceTable {
    pub(crate) fn new() -> Self {
        Self {
            devices: Mutex::new(BTreeMap::new()),
            retired_regions: Mutex::new((0, RefusalLog::default())),
        }
    }

    pub(crate) fn device(&self, device: DeviceId) -> Arc<DeviceState> {
        let mut guard = lock(&self.devices);
        Arc::clone(
            guard
                .entry(device)
                .or_insert_with(|| Arc::new(DeviceState::new(device))),
        )
    }

    pub(crate) fn existing_device(&self, device: DeviceId) -> Option<Arc<DeviceState>> {
        lock(&self.devices).get(&device).cloned()
    }

    pub(crate) fn all_devices(&self) -> Vec<Arc<DeviceState>> {
        lock(&self.devices).values().cloned().collect()
    }

    /// Deterministically resets and removes every [`DeviceState`] in this table, folding region
    /// conformance totals into `retired_regions` and dropping all per-device state outside locks.
    pub(crate) fn reset_all(&self) {
        let drained = std::mem::take(&mut *lock(&self.devices));
        let mut retired_inputs = 0u64;
        let mut retired_refusals = RefusalLog::default();
        for state in drained.values() {
            let (inputs, refusals) = state.reset();
            retired_inputs = retired_inputs.saturating_add(inputs);
            retired_refusals.merge(&refusals);
        }
        if retired_inputs > 0 || retired_refusals.total() > 0 {
            let mut retired = lock(&self.retired_regions);
            retired.0 = retired.0.saturating_add(retired_inputs);
            retired.1.merge(&retired_refusals);
        }
        drop(drained);
    }

    /// Aggregates region permission-map conformance counts across all retired and live devices in
    /// this table without nesting locks.
    pub(crate) fn regions_conformance(&self) -> (u64, u64, Vec<Refused>) {
        let (mut inputs, mut refusals) = {
            let retired = lock(&self.retired_regions);
            let mut merged = RefusalLog::default();
            merged.merge(&retired.1);
            (retired.0, merged)
        };
        for state in self.all_devices() {
            state.regions.merge_stats_into(&mut inputs, &mut refusals);
        }
        (inputs, refusals.total(), refusals.kept().to_vec())
    }
}

impl Drop for DeviceTable {
    fn drop(&mut self) {
        self.reset_all();
    }
}

/// Process-wide table of per-device primary-context state.
static PROCESS_DEVICES: LazyLock<Arc<DeviceTable>> = LazyLock::new(|| Arc::new(DeviceTable::new()));

#[cfg(test)]
thread_local! {
    static TEST_DEVICES: RefCell<Option<Arc<DeviceTable>>> = const { RefCell::new(None) };
}

/// Returns the active [`DeviceTable`] for the calling thread (an isolated [`TestDeviceScope`] when
/// entered in unit tests, otherwise the process-wide table).
pub(crate) fn active_table() -> Arc<DeviceTable> {
    #[cfg(test)]
    {
        if let Some(table) = TEST_DEVICES.with(|slot| slot.borrow().as_ref().cloned()) {
            return table;
        }
    }
    Arc::clone(&PROCESS_DEVICES)
}

/// Returns the [`DeviceState`] owning `device`'s per-GPU mutable tables in the active scope.
pub(crate) fn device_state(device: DeviceId) -> Arc<DeviceState> {
    active_table().device(device)
}

/// Isolated per-test [`DeviceTable`] scope allowing unit tests to exercise real device ordinals
/// (`DeviceId(0)`, `DeviceId(1)`, ...) concurrently without cross-test interference.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestDeviceScope {
    table: Arc<DeviceTable>,
}

#[cfg(test)]
impl TestDeviceScope {
    pub(crate) fn new() -> Self {
        Self {
            table: Arc::new(DeviceTable::new()),
        }
    }

    pub(crate) fn enter(&self) -> TestDeviceGuard {
        let previous = TEST_DEVICES.with(|slot| slot.borrow_mut().replace(Arc::clone(&self.table)));
        TestDeviceGuard { previous }
    }

    pub(crate) fn table(&self) -> &Arc<DeviceTable> {
        &self.table
    }
}

#[cfg(test)]
pub(crate) struct TestDeviceGuard {
    previous: Option<Arc<DeviceTable>>,
}

#[cfg(test)]
impl Drop for TestDeviceGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        TEST_DEVICES.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

/// A retained reference to a device's primary context.
///
/// Cloning shares one driver reference; the last clone releases it with
/// `cuDevicePrimaryCtxRelease`. The driver destroys the primary context when
/// its final reference is released, so the worker keeps one `PrimaryContext`
/// per placed device for its whole lifetime, and the process destroys its
/// contexts explicitly at exit ([`PrimaryContext::reset_all`]).
#[derive(Clone)]
pub struct PrimaryContext {
    retained: Arc<ContextRetain>,
}

struct ContextRetain {
    device: DeviceId,
    handle: i32,
    raw: Handle,
    state: Arc<DeviceState>,
    /// The stream [`PrimaryContext::sticky_error`] probes, created on first use
    /// and never given work; stored as an address because it is destroyed by
    /// hand in `Drop`.
    probe: OnceLock<usize>,
}

// SAFETY: retaining, pushing and releasing a primary context are thread-safe
// driver operations. The raw handle is only passed to the driver.
unsafe impl Send for ContextRetain {}
// SAFETY: as for Send above; shared references only copy the immutable fields
// out for those driver calls.
unsafe impl Sync for ContextRetain {}

impl PrimaryContext {
    /// Retains the device's primary context, creating it if needed.
    pub fn retain(device: DeviceId) -> Result<Self> {
        let driver = driver()?;
        let handle = device.handle()?;
        let mut raw = std::ptr::null_mut();
        driver.check(
            // SAFETY: the driver writes the context handle to the local `raw` for
            // `handle`, a valid device from `DeviceId::handle`.
            unsafe { (driver.primary_ctx_retain)(&mut raw, handle) },
            "cuDevicePrimaryCtxRetain",
        )?;

        let state = device_state(device);
        Ok(Self {
            retained: Arc::new(ContextRetain {
                device,
                handle,
                raw,
                state,
                probe: OnceLock::new(),
            }),
        })
    }

    pub fn device(&self) -> DeviceId {
        self.retained.device
    }

    pub(crate) fn state(&self) -> &Arc<DeviceState> {
        &self.retained.state
    }

    pub(crate) fn raw(&self) -> Handle {
        self.retained.raw
    }

    /// The `CUcontext` handle, as the CUPTI profiling APIs take it.
    pub fn handle(&self) -> usize {
        self.retained.raw as usize
    }

    /// The error that left this context unusable, if any: the context's sticky
    /// state, read without waiting for any queued work.
    ///
    /// CUDA has no sticky-error query. Once a context has one, every call that
    /// touches it returns that error, so the probe is a non-blocking
    /// `cuStreamQuery` on a stream this context owns and never issues work to:
    /// while the context is healthy the stream is empty and the call succeeds
    /// at once, and once the context has gone sticky the call returns the error
    /// that poisoned it.
    ///
    /// This is a probe, not a synchronization: a clean result means only that
    /// the context has not gone sticky, never that the job's work finished or
    /// succeeded. A caller waiting for a job synchronizes its stream; this
    /// responds to the watchdog's question while the job still runs.
    pub fn sticky_error(&self) -> Result<Option<Error>> {
        let probe = match self.retained.probe.get() {
            Some(probe) => *probe as Handle,
            // Creating an object in a context that has gone sticky returns the
            // sticky error itself; any other failure here is reported the same
            // way, since a context that cannot create a stream cannot run work.
            None => match self.probe_stream() {
                Ok(probe) => probe,
                Err(error) => return Ok(Some(error)),
            },
        };
        // The probe runs on whichever thread asks, which for the control
        // thread is a thread that has never had this context current, so the
        // context is entered for the query: `cuStreamQuery` on a stream of a
        // context that is not current returns with an invalid-context status,
        // which would read as a poisoned context.
        let result = in_context(self.raw(), |driver| {
            driver.check(
                // SAFETY: `probe` is the stream created above for this
                // context, which is current here and outlives the call; the
                // query waits for nothing.
                unsafe { (driver.stream_query)(probe) },
                "cuStreamQuery",
            )
        });
        // A context that cannot even be made current, or whose query fails,
        // cannot be running the job's work, and the status that says so is the
        // result.
        Ok(result.err())
    }

    /// The probe stream, created on first use. Creating an object in a context
    /// that has gone sticky returns the sticky error, which is the result.
    fn probe_stream(&self) -> Result<Handle> {
        let mut raw = std::ptr::null_mut();
        let created = in_context(self.raw(), |driver| {
            // SAFETY: the driver writes one stream handle in the context this
            // call made current.
            let status = unsafe {
                (driver.stream_create_with_priority)(&mut raw, sys::CU_STREAM_NON_BLOCKING, 0)
            };
            // The name says this call is the probe's own, not an application's stream being
            // created: a sticky context refuses every creation, so a line reading
            // `cuStreamCreateWithPriority failed` would read as "a stream was created here" when
            // what happened is that this question was asked and the result was the fault already
            // in the context.
            driver.check(
                status,
                "cuStreamCreateWithPriority (the sticky-error probe)",
            )
        });
        created?;
        let shared = *self.retained.probe.get_or_init(|| raw as usize);
        if shared == raw as usize {
            return Ok(raw);
        }
        // Another thread stored its stream first; this one is ours to destroy.
        let _ = in_context(self.raw(), |driver| {
            driver.check(
                // SAFETY: the stream was created above for this context and is
                // destroyed once here.
                unsafe { (driver.stream_destroy)(raw) },
                "cuStreamDestroy_v2",
            )
        });
        Ok(shared as Handle)
    }

    /// Makes this context current on the calling thread until the guard drops.
    pub fn enter(&self) -> Result<DeviceGuard> {
        let driver = driver()?;
        driver.check(
            // SAFETY: `self` retains the context, and the guard keeps a clone of it
            // while the context is current.
            unsafe { (driver.ctx_push)(self.raw()) },
            "cuCtxPushCurrent_v2",
        )?;

        Ok(DeviceGuard {
            _context: self.clone(),
            _thread_bound: PhantomData,
        })
    }

    /// Whether [`PrimaryContext::reset_all`] has begun or completed tearing down this process's
    /// primary contexts. Lock-free so reset hooks and teardown drops never deadlock.
    pub fn is_reset() -> bool {
        RESET_IN_PROGRESS.load(Ordering::Acquire)
    }

    /// Destroys every active primary context of this process with
    /// `cuDevicePrimaryCtxReset`, whatever references to it remain, and
    /// returns the devices whose context was destroyed.
    ///
    /// Some driver state outlives the process unless its context is
    /// destroyed: the driver backs the interprocess events a library of the
    /// process creates (`CU_EVENT_INTERPROCESS`) with a POSIX shared-memory
    /// object named for the process (`/dev/shm/cuda.shm.<uid>.<pid>.<n>`, ids
    /// in hexadecimal) and unlinks it only when the context is destroyed.
    /// Destroying the events does not unlink it, and neither does the
    /// process's exit, by `exit` or `_exit`. A context retained by an external
    /// CUDA runtime library may remain alive until process exit, so the rank
    /// destroys its contexts as the last step of an orderly end.
    ///
    /// Any release already in flight on the reclaimer finishes and queued
    /// releases are discarded before contexts are reset, since the process uses
    /// no device afterwards and exits immediately (freeing VMM handles in the
    /// kernel driver). Destroying a context waits for the work queued in it, so
    /// the call does not return while some of that work cannot complete. A
    /// process that never used the driver through this crate has no context
    /// to destroy here, and the call loads nothing. Every active context is
    /// reset, one thread per device so that a multi-GPU process does not pay
    /// each device's teardown in turn, even when a reset or a prior deferred
    /// release failed; the first failure is returned. The contexts are
    /// destroyed at most once: a later call returns no device.
    ///
    /// # Safety
    ///
    /// Nothing in the process uses any device afterwards: every owner of
    /// device state, in Rust or in any loaded native library, has been
    /// closed or is never used again, and no other thread makes driver
    /// calls meanwhile. The handles of every context's objects, including
    /// this crate's owners still alive, dangle once it is destroyed.
    pub unsafe fn reset_all() -> Result<Vec<DeviceId>> {
        let _reset_guard = RESET_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        if RESET_IN_PROGRESS.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }
        let Some(driver) = crate::driver::initialized() else {
            return Ok(Vec::new());
        };
        RESET_IN_PROGRESS.store(true, Ordering::Release);

        // Join `platform`'s own background daemon threads (`cupti-flush` and
        // `cuda-reclaim`) and tear down process-wide and per-device state in an
        // explicit deterministic order before calling `cuDevicePrimaryCtxReset_v2`:
        // 1. Join `cupti-flush` and `cuda-reclaim` (finishing any in-flight
        //    deferred release and dropping closures holding `PrimaryContext`s).
        // 2. Drain process-wide stream scopes so idle streams release their
        //    `PrimaryContext` / `GreenContext` clones before per-device reset.
        // 3. Clear cross-device caches (pinned NUMA domains, multicast probe
        //    matrix, and shared NVML session).
        // 4. Reset every per-device `DeviceState` owned by `PROCESS_DEVICES`
        //    (regions, private accounting/segments, created bytes, handle
        //    probes, background Green Contexts, and loaded CUDA libraries).
        crate::cupti::subscriber::shutdown();
        let mut result = crate::reclaim::discard();
        crate::stream::clear_all_scopes();
        crate::memory::pinned::clear_domains();
        crate::nccl::clear_multicast_probed();
        crate::memory::private::clear_shared_nvml();
        PROCESS_DEVICES.reset_all();

        let mut count = 0;
        // SAFETY: the driver writes the number of visible devices.
        let counted = driver.check(
            unsafe { (driver.device_get_count)(&mut count) },
            "cuDeviceGetCount",
        );
        result = result.and(counted);

        let mut active_devices = Vec::new();
        for ordinal in 0..count {
            let device = DeviceId(ordinal);
            match device.handle().and_then(|handle| {
                let (mut flags, mut active) = (0u32, 0i32);
                driver.check(
                    // SAFETY: the driver writes the state of a valid device's
                    // primary context to the locals `flags` and `active`.
                    unsafe { (driver.primary_ctx_get_state)(handle, &mut flags, &mut active) },
                    "cuDevicePrimaryCtxGetState",
                )?;
                Ok((handle, active != 0))
            }) {
                Ok((handle, true)) => active_devices.push((device, handle)),
                Ok((_, false)) => {}
                Err(error) => result = result.and(Err(error)),
            }
        }

        let outcomes: Vec<(DeviceId, Result<()>)> = std::thread::scope(|scope| {
            let resets: Vec<_> = active_devices
                .into_iter()
                .map(|(device, handle)| {
                    let reset = scope.spawn(move || {
                        driver.check(
                            // SAFETY: the caller guarantees that nothing uses the context
                            // again; each thread resets a distinct device's context.
                            unsafe { (driver.primary_ctx_reset)(handle) },
                            "cuDevicePrimaryCtxReset_v2",
                        )
                    });
                    (device, reset)
                })
                .collect();
            resets
                .into_iter()
                .map(|(device, reset)| {
                    let outcome = reset.join().unwrap_or_else(|_| {
                        Err(Error::invalid("a device context reset thread panicked"))
                    });
                    (device, outcome)
                })
                .collect()
        });

        let mut reset = Vec::with_capacity(outcomes.len());
        for (device, outcome) in outcomes {
            match outcome {
                Ok(()) => reset.push(device),
                Err(error) => result = result.and(Err(error)),
            }
        }
        result.map(|()| reset)
    }
}

impl Drop for ContextRetain {
    fn drop(&mut self) {
        if crate::reclaim::discarding() {
            return;
        }
        if let Some(probe) = self.probe.get() {
            // The probe stream belongs to this context: destroy it while the
            // context is still retained.
            let _ = in_context(self.raw, |driver| {
                driver.check(
                    // SAFETY: the stream was created for this context and is
                    // destroyed once, after its last owner.
                    unsafe { (driver.stream_destroy)(*probe as Handle) },
                    "cuStreamDestroy_v2",
                )
            });
        }
        if let Ok(driver) = driver() {
            // SAFETY: releases exactly the reference retained at construction.
            // A failure cannot be reported from drop and leaves one reference.
            let _ = unsafe { (driver.primary_ctx_release)(self.handle) };
        }
    }
}

/// Selects a device's primary context on the calling thread.
///
/// A fresh host thread has no current driver context, and driver calls that
/// allocate or create objects need one. The guard pushes the primary context
/// and pops it on drop, restoring the thread's previous context without
/// affecting stream state.
///
/// The guard is neither `Send` nor `Sync`: the context stack is per thread
/// and must be popped by the thread that pushed it.
pub struct DeviceGuard {
    _context: PrimaryContext,
    _thread_bound: PhantomData<*const ()>,
}

impl DeviceGuard {
    /// Retains and enters `device`'s primary context.
    pub fn new(device: DeviceId) -> Result<Self> {
        PrimaryContext::retain(device)?.enter()
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if crate::reclaim::discarding() {
            return;
        }
        if let Ok(driver) = driver() {
            let mut popped = std::ptr::null_mut();
            // SAFETY: pops the context this guard pushed on this thread.
            let _ = unsafe { (driver.ctx_pop)(&mut popped) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_all_is_a_noop_when_driver_was_never_initialized() {
        // SAFETY: no CUDA driver has been loaded in unit tests.
        let devices = unsafe { PrimaryContext::reset_all() }.unwrap();
        assert!(devices.is_empty());
    }

    #[test]
    fn is_reset_does_not_deadlock_while_reset_lock_is_held() {
        let _guard = RESET_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        assert!(!PrimaryContext::is_reset());
    }

    #[test]
    fn device_table_reset_all_clears_per_device_state_and_preserves_region_conformance() {
        let scope = TestDeviceScope::new();
        let _entered = scope.enter();
        let device = DeviceId(0);

        let region = crate::regions::Region::map(
            device,
            0x10_0000,
            0x1000,
            crate::regions::RegionAccess::ReadWrite,
        )
        .unwrap();
        // Overlap refusal is recorded in conformance.
        assert!(
            crate::regions::Region::map(
                device,
                0x10_0800,
                0x1000,
                crate::regions::RegionAccess::ReadWrite,
            )
            .is_err()
        );
        device_state(device).add_created_bytes(4096);
        *lock(device_state(device).probed_handle_type()) = Some(HandleType::Descriptor);
        crate::memory::private::set_process_bytes(device, 8192);
        let res = crate::memory::private::reserve(
            device,
            2048,
            crate::memory::private::NvmlPresence::Counted,
        )
        .unwrap();
        res.mark_nvml_live();

        let pre_reset_private = device_state(device).private();
        assert_eq!(crate::created_bytes(device), 4096);
        assert_eq!(crate::memory::private::process_bytes(device), 8192);
        assert_eq!(crate::memory::private::reserved_bytes(device), 2048);
        assert_eq!(crate::memory::private::nvml_counted_bytes(device), 2048);

        // Resetting the device table clears every per-device cache and VA map while keeping
        // monotone permission-map conformance counts.
        scope.table().reset_all();

        assert_eq!(crate::created_bytes(device), 0);
        assert_eq!(crate::memory::private::process_bytes(device), 0);
        assert_eq!(crate::memory::private::reserved_bytes(device), 0);
        assert_eq!(crate::memory::private::nvml_counted_bytes(device), 0);
        assert_eq!(*lock(device_state(device).probed_handle_type()), None);
        assert!(crate::regions::lookup(0x10_0000).is_none());

        // Same VA range can be mapped again after reset, and conformance includes pre-reset ops.
        let remapped = crate::regions::Region::map(
            device,
            0x10_0000,
            0x1000,
            crate::regions::RegionAccess::ReadWrite,
        )
        .unwrap();
        let (inputs, refusals, refused) = crate::regions::conformance();
        assert_eq!(inputs, 3);
        assert_eq!(refusals, 1);
        assert_eq!(refused.len(), 1);

        remapped.retire_and_unmap().unwrap();
        // Dropping pre-reset `region` and `res` after table reset must remain clean no-ops and
        // never underflow the reset `DeviceEntry`'s atomic counters.
        drop(region);
        drop(res);
        assert_eq!(pre_reset_private.nvml_counted_bytes_for_test(), 0);
    }

    #[test]
    fn test_device_scopes_isolate_same_device_ordinal_across_scopes() {
        let scope_a = TestDeviceScope::new();
        let scope_b = TestDeviceScope::new();
        let device = DeviceId(0);

        let region_a = {
            let _a = scope_a.enter();
            device_state(device).add_created_bytes(1024);
            crate::memory::private::set_process_bytes(device, 4096);
            crate::regions::Region::map(
                device,
                0x20_0000,
                0x1000,
                crate::regions::RegionAccess::ReadWrite,
            )
            .unwrap()
        };

        {
            let _b = scope_b.enter();
            assert_eq!(crate::created_bytes(device), 0);
            assert_eq!(crate::memory::private::process_bytes(device), 0);
            assert!(crate::regions::lookup(0x20_0000).is_none());
            // Same VA on the same ordinal `DeviceId(0)` succeeds in `scope_b`.
            let region_b = crate::regions::Region::map(
                device,
                0x20_0000,
                0x1000,
                crate::regions::RegionAccess::ReadOnly,
            )
            .unwrap();
            assert_eq!(
                crate::regions::lookup(0x20_0000),
                Some((0x20_0000, 0x1000, crate::regions::RegionAccess::ReadOnly))
            );
            region_b.retire_and_unmap().unwrap();
        }

        // `scope_a` state is completely untouched by `scope_b`.
        let _a = scope_a.enter();
        assert_eq!(crate::created_bytes(device), 1024);
        assert_eq!(crate::memory::private::process_bytes(device), 4096);
        assert_eq!(
            crate::regions::lookup(0x20_0000),
            Some((0x20_0000, 0x1000, crate::regions::RegionAccess::ReadWrite))
        );
        region_a.retire_and_unmap().unwrap();
    }
}

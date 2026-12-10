//! Per-GPU private-storage accounting bridge between `platform::private` and Storage Server.
//!
//! Provides the serving-rank accounting multiplexer ([`DeviceAccounting`]), dedicated
//! measurement-window connection ([`ServingAccounting`]), sanitizer shadow accounting
//! ([`ShadowAccounting`]), and per-slot RAII unregister guard ([`SlotAccountingGuard`]).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use platform::DeviceId;
use platform::private::{AccountingGuard, StorageAccounting};
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::ErrorKind;
use storage::{Segment, StorageTag};

use super::StorageClient;
use super::transport::FullDuplex;

thread_local! {
    /// Storage Server `ErrorKind::Quota` refusal detail recorded by the most recent
    /// `StorageAccounting::charge` on this thread so callers across the closed `platform::Error`
    /// boundary can re-surface typed `ErrorKind::Quota` without message substring matching.
    static LAST_QUOTA_REFUSAL: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Consumes any `ErrorKind::Quota` refusal detail captured by the most recent
/// [`StorageAccounting::charge`] on this thread.
pub(crate) fn take_last_quota_refusal() -> Option<String> {
    LAST_QUOTA_REFUSAL.with(|slot| slot.borrow_mut().take())
}

fn record_quota_refusal(detail: String) {
    LAST_QUOTA_REFUSAL.with(|slot| *slot.borrow_mut() = Some(detail));
}

/// Per-GPU Storage Server reclaim context read in one `usage(vec![gpu])` round-trip.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ReclaimGpuInfo {
    /// Calibrated host-link transfer rate (`bytes/s`) reported by the Storage Server for `gpu`.
    pub host_link_bytes_per_second: Option<u64>,
    /// [`Segment`]s on `gpu` currently held by more than one epoch (`epochs.len() > 1`).
    /// Releasing a shared segment from one epoch frees 0 physical GPU bytes in the ledger.
    pub shared_cache_segments: BTreeSet<Segment>,
    /// Whether another epoch of this deployment currently holds any GPU reservation on `gpu`.
    pub has_other_epoch: bool,
}

/// Dedicated Storage Server connection implementing [`StorageAccounting`] for a serving rank's GPU.
///
/// Uses its own server-side `WindowOwner` connection identity so `WindowEnd` settles directly
/// against the measurement window's owner while still running over [`FullDuplex`].
pub(super) struct ServingAccounting {
    pub(super) this: Arc<StorageClient>,
    pub(super) tag: StorageTag,
    pub(super) gpu: [u8; 16],
    pub(super) total: u64,
    pub(super) client: FullDuplex,
    /// Whether this slot currently owns the shared OS process's `StorageTag::Private` and
    /// `StorageTag::Process` reservations on `gpu` inside [`DeviceAccounting`].
    pub(super) active: AtomicBool,
}

impl ServingAccounting {
    pub(super) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Zeroes this slot's process-owned reservations on BOTH its main rank connection (`this`:
    /// `StorageTag::Private` / any fallback `Process`) and its dedicated measurement-window
    /// connection (`client`: `StorageTag::Process`) before either socket closes, so
    /// `StorageServer::DisconnectProc` records `0` `lost` bytes on both connections.
    pub(super) fn clear_reservations(&self) {
        let _ = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Process, 0), (self.tag, 0)],
        );
        let _ = self.client.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Process, 0)],
        );
    }

    /// Re-books the live process's `StorageTag::Private` onto this active owner's main rank
    /// connection (`this`) and settles `StorageTag::Process` strictly through its dedicated window
    /// connection (`WindowBegin`/`WindowEnd`) so `StorageTag::Process` never leaves a stale peak
    /// on the main rank connection that would mask later `settle_process` reductions.
    ///
    /// Uses `MeasuredWindow::settle_observed` so live NVML driver bytes are sampled whenever NVML
    /// is available (falling back to `process_bytes(device)` in pure-CPU tests), and clears this
    /// slot if a newer co-resident slot assumed ownership concurrently.
    pub(super) fn sync_owner(&self, device: DeviceId) {
        if !self.is_active() {
            return;
        }
        let private = platform::private::reserved_bytes(device);
        let _ = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(self.tag, private)],
        );
        if !self.is_active() {
            self.clear_reservations();
            return;
        }
        let process = platform::private::process_bytes(device);
        if let Ok(window) = platform::private::MeasuredWindow::enter(
            device,
            platform::private::StorageTag::Process,
            process,
        ) {
            let _ = window.settle_observed();
        }
        if !self.is_active() {
            self.clear_reservations();
        }
    }
}

impl StorageAccounting for ServingAccounting {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        // Do NOT clear `LAST_QUOTA_REFUSAL` on `Ok(_)`: `platform::private::reserve` calls
        // `prev_backend.charge(device, committed)` to roll back a multi-round reserve AFTER a
        // later round's `ErrorKind::Quota` failure on this same thread. Clearing upfront is done
        // at each outer `allocation.rs` reserve entry and on non-quota `Err` below.
        // Wave-2 note: once `backends/platform` unlocks, replace this TLS bridge with typed
        // `platform::Error::Quota`.
        match self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(self.tag, bytes)],
        ) {
            Ok(_) => Ok(()),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => {
                let detail = format!(
                    "the {} storage on {device} does not fit its quota: {message}",
                    self.tag.name()
                );
                record_quota_refusal(detail.clone());
                Err(platform::Error::InvalidArgument(detail))
            }
            Err(error) => {
                let _ = take_last_quota_refusal();
                Err(platform::Error::InvalidArgument(error.to_string()))
            }
        }
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.client
            .window_end(self.gpu, self.total, tag, bytes)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
        match self.client.request_reclaim(self.gpu, bytes) {
            Ok(freed) => Ok(freed > 0),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }) => Ok(false),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }
}

/// Process-wide per-device multiplexer keeping `platform::private` accounting live across
/// overlapping `EpochSlot`s inside one `hlse engine` host.
///
/// Enforces a strict single-owner invariant per `(OS PID, GPU)`: at any instant, only the newest
/// registered slot (`slots.last()`) holds `StorageTag::Process` and `StorageTag::Private`
/// reservations at the Storage Server, so co-resident epochs in the same OS process never double-
/// or triple-count the process's shared CUDA/NCCL/VMM footprint against the GPU quota:
/// 1. when a newer co-resident epoch slot registers on `device`, every earlier co-resident slot
///    is marked inactive and zeroes its `StorageTag::Process` and `StorageTag::Private` entries
///    before live bytes transfer onto the new owner (so reclaim targeting also sees the newest
///    `caller_epoch` and targets only older epochs);
/// 2. when any slot retires while a sibling slot remains on `device`, the retiring slot zeroes its
///    reservations on both its main and dedicated window connections (leaving `0` `lost` bytes on
///    `DisconnectProc`), ownership promotes to the surviving newest slot, and live `Private` +
///    observed `Process` bytes sync onto that survivor;
/// 3. `platform::private`'s underlying `AccountingGuard` drops only when the last slot on `device`
///    exits.
///
/// `window_holder` pins the exact slot backend that called [`StorageAccounting::begin_window`] so
/// the paired [`StorageAccounting::end_window`] always routes to the same Storage Server
/// `WindowOwner` even if a sibling slot registers or exits while the window is open.
pub(super) struct DeviceAccounting {
    pub(super) device: DeviceId,
    pub(super) slots: Mutex<Vec<(u64, u64, Arc<ServingAccounting>)>>,
    pub(super) window_holder: Mutex<Option<Arc<ServingAccounting>>>,
    pub(super) platform_guard: Mutex<Option<AccountingGuard>>,
}

impl DeviceAccounting {
    pub(super) fn for_device(device: DeviceId) -> Arc<Self> {
        static HUBS: OnceLock<Mutex<BTreeMap<i32, Arc<DeviceAccounting>>>> = OnceLock::new();
        let map = HUBS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut guard = lock(map);
        Arc::clone(guard.entry(device.0).or_insert_with(|| {
            Arc::new(Self {
                device,
                slots: Mutex::new(Vec::new()),
                window_holder: Mutex::new(None),
                platform_guard: Mutex::new(None),
            })
        }))
    }

    /// Registers `backend` for `epoch` as the single active accounting owner of `self.device`.
    ///
    /// Atomically demotes every earlier co-resident slot under `lock_device_window(self.device)`,
    /// clears their Storage Server `Process`/`Private` reservations outside the lock, and
    /// transfers live bytes onto `backend`. Returns `Ok(None)` if `epoch` is already registered.
    pub(super) fn register_slot(
        self: &Arc<Self>,
        epoch: u64,
        backend: Arc<ServingAccounting>,
    ) -> platform::Result<Option<SlotAccountingGuard>> {
        let token = NEXT_ACCOUNTING_TOKEN.fetch_add(1, Ordering::Relaxed);
        let superseded: Vec<Arc<ServingAccounting>> = {
            // Wait for any active in-process `MeasuredWindow` on `self.device` to complete before
            // switching active ownership, then release the local window lock prior to RPCs.
            let _window = platform::private::lock_device_window(self.device);
            let mut slots = lock(&self.slots);
            if slots.iter().any(|(_, existing, _)| *existing == epoch) {
                return Ok(None);
            }
            let prevs: Vec<Arc<ServingAccounting>> =
                slots.iter().map(|(_, _, slot)| Arc::clone(slot)).collect();
            for prev in &prevs {
                prev.active.store(false, Ordering::Release);
            }
            backend.active.store(true, Ordering::Release);
            slots.push((token, epoch, Arc::clone(&backend)));
            prevs
        };
        {
            let mut platform_guard = lock(&self.platform_guard);
            if platform_guard.is_none() {
                let hub_backend: Arc<dyn StorageAccounting> =
                    Arc::clone(self) as Arc<dyn StorageAccounting>;
                match platform::private::register(self.device, hub_backend) {
                    Ok(guard) => *platform_guard = Some(guard),
                    Err(error) => {
                        let _window = platform::private::lock_device_window(self.device);
                        let mut slots = lock(&self.slots);
                        slots.retain(|(t, _, _)| *t != token);
                        if let Some((_, _, last)) = slots.last() {
                            last.active.store(true, Ordering::Release);
                        }
                        return Err(error);
                    }
                }
            }
        }
        if !superseded.is_empty() {
            for prev in superseded {
                prev.clear_reservations();
            }
            backend.sync_owner(self.device);
        }
        Ok(Some(SlotAccountingGuard::serving(Arc::clone(self), token)))
    }

    pub(super) fn active(&self) -> platform::Result<Arc<ServingAccounting>> {
        lock(&self.slots)
            .last()
            .map(|(_, _, backend)| Arc::clone(backend))
            .ok_or_else(|| {
                platform::Error::InvalidArgument(format!(
                    "no active epoch slot accounting registered for {}",
                    self.device
                ))
            })
    }
}

impl StorageAccounting for DeviceAccounting {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        loop {
            let slot = self.active()?;
            if !slot.is_active() {
                continue;
            }
            let result = slot.charge(device, bytes);
            if !slot.is_active() {
                // Ownership moved while this RPC was in flight: zero the superseded slot so it
                // never double-counts, and replay a succeeded reservation onto the current owner.
                slot.clear_reservations();
                if result.is_ok() {
                    continue;
                }
            }
            return result;
        }
    }

    fn begin_window(&self, device: DeviceId) -> platform::Result<()> {
        let slot = self.active()?;
        slot.begin_window(device)?;
        *lock(&self.window_holder) = Some(slot);
        Ok(())
    }

    fn end_window(&self, device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        let slot = match lock(&self.window_holder).take() {
            Some(slot) => slot,
            None => self.active()?,
        };
        let result = slot.end_window(device, tag, bytes);
        if !slot.is_active() {
            slot.clear_reservations();
        }
        result
    }

    fn reclaim(&self, device: DeviceId, bytes: u64) -> platform::Result<bool> {
        self.active()?.reclaim(device, bytes)
    }
}

pub(super) static NEXT_ACCOUNTING_TOKEN: AtomicU64 = AtomicU64::new(1);

/// RAII accounting registration for one rank of one `EpochSlot` (or a standalone sanitizer child).
pub(crate) struct SlotAccountingGuard {
    _standalone: Option<AccountingGuard>,
    slot: Option<(Arc<DeviceAccounting>, u64)>,
}

impl SlotAccountingGuard {
    pub(super) fn standalone(guard: AccountingGuard) -> Self {
        Self {
            _standalone: Some(guard),
            slot: None,
        }
    }

    pub(super) fn serving(hub: Arc<DeviceAccounting>, token: u64) -> Self {
        Self {
            _standalone: None,
            slot: Some((hub, token)),
        }
    }
}

impl Drop for SlotAccountingGuard {
    fn drop(&mut self) {
        let Some((hub, token)) = self.slot.take() else {
            return;
        };
        // Flush deferred CUDA unmaps (`GraphPool`, `VirtualRange`, `PhysicalAllocation`) before
        // detaching this slot so its `GraphPool` zeroing, `PrivateReservation` drops, and
        // `created_bytes` decrements complete before we sample `reserved_bytes` for the survivor.
        let _ = platform::reclaim::flush();
        let (removed, survivor) = {
            // Wait for any active in-process `MeasuredWindow` on `hub.device` to complete before
            // detaching the retiring slot, then release the local window lock prior to RPCs.
            let _window = platform::private::lock_device_window(hub.device);
            let mut slots = lock(&hub.slots);
            let removed = slots
                .iter()
                .position(|(t, _, _)| *t == token)
                .map(|idx| slots.remove(idx).2);
            if let Some(ref retiring) = removed {
                retiring.active.store(false, Ordering::Release);
            }
            let last_idx = slots.len().checked_sub(1);
            for (idx, (_, _, slot)) in slots.iter().enumerate() {
                slot.active.store(Some(idx) == last_idx, Ordering::Release);
            }
            let survivor = slots.last().map(|(_, _, b)| Arc::clone(b));
            (removed, survivor)
        };
        // Zero the retiring slot's process/private reservations on BOTH its main and dedicated
        // window connections BEFORE they disconnect so `StorageServer::DisconnectProc` records `0`
        // `lost` bytes and immediately deducts that retiring session's `ProcessQuota`.
        if let Some(retiring) = removed {
            retiring.clear_reservations();
        }
        if let Some(survivor) = survivor {
            // Re-book live `Private` on the surviving slot's main connection and settle live
            // `Process` strictly through its dedicated window connection so later `settle_process`
            // calls can lower `Item::Process` without hitting a stale peak on the main connection.
            survivor.sync_owner(hub.device);
        } else {
            // Last slot on this device exited: release the underlying `platform::private` hook.
            drop(lock(&hub.platform_guard).take());
        }
    }
}

/// Dedicated Storage Server connection for a shadow sandbox worker's GPU, combining both private
/// VMM allocations (`charge`) and driver-measured context/module bytes (`end_window`) into the
/// single [`StorageTag::Sanitizer`] reservation (outside deployment quota, bounded by whole-GPU
/// room).
pub(super) struct ShadowAccounting {
    pub(super) gpu: [u8; 16],
    pub(super) total: u64,
    pub(super) private_bytes: AtomicU64,
    pub(super) driver_bytes: AtomicU64,
    pub(super) client: FullDuplex,
}

impl StorageAccounting for ShadowAccounting {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.private_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.driver_bytes.load(Ordering::Acquire));
        match self.client.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Sanitizer, total_shadow)],
        ) {
            Ok(_) => Ok(()),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => {
                let detail = format!(
                    "the {} storage on {device} does not fit its quota: {message}",
                    StorageTag::Sanitizer.name()
                );
                record_quota_refusal(detail.clone());
                Err(platform::Error::InvalidArgument(detail))
            }
            Err(error) => {
                let _ = take_last_quota_refusal();
                Err(platform::Error::InvalidArgument(error.to_string()))
            }
        }
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, _tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.driver_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.private_bytes.load(Ordering::Acquire));
        self.client
            .window_end(self.gpu, self.total, StorageTag::Sanitizer, total_shadow)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
        match self.client.request_reclaim(self.gpu, bytes) {
            Ok(freed) => Ok(freed > 0),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }) => Ok(false),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }
}

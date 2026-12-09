//! Per-GPU private-storage accounting bridge between `platform::private` and Storage Server.
//!
//! Provides the serving-rank accounting hub ([`DeviceAccountingHub`]), dedicated measurement-window
//! connection ([`ServingAccounting`]), sanitizer shadow accounting ([`ShadowAccounting`]), and
//! per-slot RAII unregister guard ([`SlotAccountingGuard`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use platform::DeviceId;
use platform::private::{AccountingGuard, StorageAccounting};
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::ErrorKind;
use storage::{Segment, StorageTag};

use super::StorageClient;
use super::transport::FullDuplex;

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
}

impl ServingAccounting {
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

    /// Re-books the live process's `StorageTag::Private` onto this surviving slot's main rank
    /// connection (`this`) and routes `StorageTag::Process` strictly through its dedicated window
    /// connection (`WindowBegin`/`WindowEnd`) so `StorageTag::Process` never leaves a stale peak
    /// on the main rank connection that would mask later `settle_process` reductions.
    pub(super) fn sync_survivor(&self, device: DeviceId) {
        let private = platform::private::reserved_bytes(device);
        let _ = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(self.tag, private)],
        );
        let process = platform::private::process_bytes(device);
        if let Ok(window) = platform::private::MeasuredWindow::enter(
            device,
            platform::private::StorageTag::Process,
            process,
        ) {
            let _ = window.settle_total(process);
        }
    }
}

impl StorageAccounting for ServingAccounting {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.this
            .reserve_tag(device, self.total, self.tag, bytes)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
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
/// When an earlier epoch slot shuts down while a successor slot is still serving on `device`:
/// 1. the retiring slot zeroes its own `StorageTag::Process` and `StorageTag::Private` entries at
///    the Storage Server before its worker socket closes so `DisconnectProc` leaves `0` bytes in
///    `lost` and immediately releases that retiring epoch's `ProcessQuota`;
/// 2. the hub transfers active `StorageAccounting` ownership to the surviving slot and re-books
///    current process/private bytes onto the surviving slot's `StorageClient`;
/// 3. `platform::private`'s underlying `AccountingGuard` drops only when the last slot on `device`
///    exits.
///
/// `window_holder` pins the exact slot backend that called [`StorageAccounting::begin_window`] so
/// the paired [`StorageAccounting::end_window`] always routes to the same Storage Server
/// `WindowOwner` even if a sibling slot registers or exits while the window is open.
pub(super) struct DeviceAccountingHub<B: StorageAccounting = ServingAccounting> {
    pub(super) device: DeviceId,
    pub(super) slots: Mutex<Vec<(u64, u64, Arc<B>)>>,
    pub(super) window_holder: Mutex<Option<Arc<B>>>,
    pub(super) platform_guard: Mutex<Option<AccountingGuard>>,
}

impl DeviceAccountingHub<ServingAccounting> {
    pub(super) fn for_device(device: DeviceId) -> Arc<Self> {
        static HUBS: OnceLock<Mutex<BTreeMap<i32, Arc<DeviceAccountingHub>>>> = OnceLock::new();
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
}

impl<B: StorageAccounting> DeviceAccountingHub<B> {
    pub(super) fn active(&self) -> platform::Result<Arc<B>> {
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

impl<B: StorageAccounting> StorageAccounting for DeviceAccountingHub<B> {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.active()?.charge(device, bytes)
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
        slot.end_window(device, tag, bytes)
    }

    fn reclaim(&self, device: DeviceId, bytes: u64) -> platform::Result<bool> {
        self.active()?.reclaim(device, bytes)
    }
}

pub(super) static NEXT_ACCOUNTING_TOKEN: AtomicU64 = AtomicU64::new(1);

/// RAII accounting registration for one rank of one `EpochSlot` (or a standalone sanitizer child).
pub(crate) struct SlotAccountingGuard(pub(super) SlotAccountingKind);

pub(super) enum SlotAccountingKind {
    /// Standalone non-MPS sanitizer process directly owning `platform::private::AccountingGuard`.
    Standalone { _guard: AccountingGuard },
    /// Co-resident serving `EpochSlot` registered in [`DeviceAccountingHub`].
    Multiplexed {
        hub: Arc<DeviceAccountingHub>,
        token: u64,
    },
}

impl Drop for SlotAccountingGuard {
    fn drop(&mut self) {
        let SlotAccountingKind::Multiplexed { hub, token } = &self.0 else {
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
                .position(|(t, _, _)| *t == *token)
                .map(|idx| slots.remove(idx).2);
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
            // Re-book live `Private` on the surviving slot's main connection and `Process`
            // strictly through the dedicated window connection so later `settle_process` calls
            // can lower `Item::Process` without hitting a stale peak on the main connection.
            survivor.sync_survivor(hub.device);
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
    fn charge(&self, _device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.private_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.driver_bytes.load(Ordering::Acquire));
        self.client
            .reserve(
                self.gpu,
                self.total,
                None,
                None,
                vec![(StorageTag::Sanitizer, total_shadow)],
            )
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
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

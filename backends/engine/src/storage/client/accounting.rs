//! Per-GPU private-storage accounting bridge between `platform::private` and Storage Server.
//!
//! Provides the serving-rank accounting multiplexer ([`DeviceAccounting`]), dedicated
//! measurement-window connection ([`ServingAccounting`]), sanitizer shadow accounting
//! ([`ShadowAccounting`]), and per-slot RAII unregister guard ([`AccountingGuard`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use platform::DeviceId;
use platform::private::StorageAccounting;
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

/// Idempotent sequenced-delta ledger maintaining the exact net private VMM bytes booked on one
/// device while compacting applied sequence numbers into a sliding watermark.
#[derive(Debug, Default)]
pub(super) struct DeltaLedger {
    acked_through: u64,
    applied_above: BTreeSet<u64>,
    committed_bytes: u64,
}

impl DeltaLedger {
    fn is_applied(&self, seq: u64) -> bool {
        seq == 0 || seq <= self.acked_through || self.applied_above.contains(&seq)
    }

    fn mark_applied(&mut self, seq: u64) {
        if seq == 0 || seq <= self.acked_through {
            return;
        }
        self.applied_above.insert(seq);
        while self.applied_above.remove(&(self.acked_through + 1)) {
            self.acked_through += 1;
        }
    }

    /// Computes the target cumulative total for a positive sequenced delta without mutating
    /// `committed_bytes` yet. Returns `Ok(None)` when `seq` was already applied (idempotent).
    fn prepare_positive(&self, seq: u64, add: u64) -> platform::Result<Option<u64>> {
        if self.is_applied(seq) {
            return Ok(None);
        }
        self.committed_bytes
            .checked_add(add)
            .map(Some)
            .ok_or_else(|| platform::Error::InvalidArgument("private delta budget overflow".into()))
    }

    /// Records a succeeded positive sequenced delta. Returns `Some(net_total)` if a concurrent
    /// negative delta lowered `committed_bytes` while the positive RPC was in flight so the
    /// caller can immediately sync the lower net total to Storage Server.
    fn commit_positive(&mut self, seq: u64, add: u64, charged_target: u64) -> Option<u64> {
        if self.is_applied(seq) {
            return None;
        }
        self.mark_applied(seq);
        self.committed_bytes = self.committed_bytes.saturating_add(add);
        (self.committed_bytes < charged_target).then_some(self.committed_bytes)
    }

    /// Records a negative sequenced delta idempotently and returns `Some(new_total)` when `seq`
    /// had not yet been applied.
    fn apply_negative(&mut self, seq: u64, release: u64) -> Option<u64> {
        if self.is_applied(seq) {
            return None;
        }
        self.mark_applied(seq);
        self.committed_bytes = self.committed_bytes.saturating_sub(release);
        Some(self.committed_bytes)
    }

    fn committed_bytes(&self) -> u64 {
        self.committed_bytes
    }
}

/// Applies one sequenced signed delta through `ledger` and `send_total` with idempotent sequence
/// deduplication so positive raises pre-book before `cuMemCreate` and concurrent lowers never
/// inflate the Storage Server's booked total.
fn apply_sequenced_delta(
    ledger: &Mutex<DeltaLedger>,
    seq: u64,
    delta_bytes: i64,
    mut send_total: impl FnMut(u64) -> platform::Result<()>,
) -> platform::Result<()> {
    if delta_bytes == 0 {
        return Ok(());
    }
    if delta_bytes < 0 {
        let release = delta_bytes.unsigned_abs();
        let target = {
            let mut guard = lock(ledger);
            guard.apply_negative(seq, release)
        };
        if let Some(total) = target {
            send_total(total)?;
        }
        return Ok(());
    }
    let add = delta_bytes as u64;
    let Some(target) = lock(ledger).prepare_positive(seq, add)? else {
        return Ok(());
    };
    send_total(target)?;
    let reconcile = lock(ledger).commit_positive(seq, add, target);
    if let Some(lower_total) = reconcile {
        let _ = send_total(lower_total);
    }
    Ok(())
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
    pub(super) fn reserve_total(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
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
            }) => Err(platform::Error::Quota(format!(
                "the {} storage on {device} does not fit its quota: {message}",
                self.tag.name()
            ))),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }

    pub(super) fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    pub(super) fn end_window(
        &self,
        _device: DeviceId,
        tag: StorageTag,
        bytes: u64,
    ) -> platform::Result<()> {
        self.client
            .window_end(self.gpu, self.total, tag, bytes)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    pub(super) fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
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
/// overlapping co-resident epochs inside one `hlse engine` host.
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
    pub(super) platform_guard: Mutex<Option<platform::private::AccountingGuard>>,
    pub(super) ledger: Mutex<DeltaLedger>,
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
                ledger: Mutex::new(DeltaLedger::default()),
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
    ) -> platform::Result<Option<AccountingGuard>> {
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
        Ok(Some(AccountingGuard::serving(Arc::clone(self), token)))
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
    fn apply_delta(&self, device: DeviceId, seq: u64, delta_bytes: i64) -> platform::Result<()> {
        apply_sequenced_delta(&self.ledger, seq, delta_bytes, |total| {
            loop {
                let slot = self.active()?;
                if !slot.is_active() {
                    continue;
                }
                let result = slot.reserve_total(device, total);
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
        })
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

/// RAII accounting registration for one rank of one epoch (or a standalone sanitizer child).
pub(crate) struct AccountingGuard {
    _standalone: Option<platform::private::AccountingGuard>,
    slot: Option<(Arc<DeviceAccounting>, u64)>,
}

impl AccountingGuard {
    pub(super) fn standalone(guard: platform::private::AccountingGuard) -> Self {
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

impl Drop for AccountingGuard {
    fn drop(&mut self) {
        let Some((hub, token)) = self.slot.take() else {
            return;
        };
        // Flush deferred CUDA unmaps (`GraphPool`, `VirtualRange`, `PhysicalAllocation`) before
        // detaching this slot so its `GraphPool` zeroing, `PrivateReservation` drops, and
        // `created_bytes` decrements complete before we sample `reserved_bytes` for the survivor.
        let _ = platform::reclaim::flush();
        platform::private::flush_releases();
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
    pub(super) ledger: Mutex<DeltaLedger>,
    pub(super) driver_bytes: AtomicU64,
    pub(super) client: FullDuplex,
}

impl StorageAccounting for ShadowAccounting {
    fn apply_delta(&self, device: DeviceId, seq: u64, delta_bytes: i64) -> platform::Result<()> {
        apply_sequenced_delta(&self.ledger, seq, delta_bytes, |private_total| {
            let total_shadow =
                private_total.saturating_add(self.driver_bytes.load(Ordering::Acquire));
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
                }) => Err(platform::Error::Quota(format!(
                    "the {} storage on {device} does not fit its quota: {message}",
                    StorageTag::Sanitizer.name()
                ))),
                Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
            }
        })
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, _tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.driver_bytes.store(bytes, Ordering::Release);
        let private_total = lock(&self.ledger).committed_bytes();
        let total_shadow = bytes.saturating_add(private_total);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_ledger_is_idempotent_compacts_contiguous_watermarks_and_ignores_refused_raises() {
        let ledger = Mutex::new(DeltaLedger::default());
        let mut sent = Vec::new();

        apply_sequenced_delta(&ledger, 1, 2048, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();
        // Duplicate seq=1 is an idempotent no-op (no extra RPC).
        apply_sequenced_delta(&ledger, 1, 2048, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();

        // Out-of-order seq=3 arrives before seq=2; seq=2 fails quota and is NOT recorded.
        apply_sequenced_delta(&ledger, 3, -512, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();
        let err = apply_sequenced_delta(&ledger, 2, 4096, |total| {
            sent.push(total);
            Err(platform::Error::Quota("full".to_owned()))
        })
        .unwrap_err();
        assert!(err.is_quota());

        // Retrying seq=2 with room compacts the sliding watermark through 3.
        apply_sequenced_delta(&ledger, 2, 1024, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();

        let guard = lock(&ledger);
        assert_eq!(guard.committed_bytes(), 2560);
        assert_eq!(guard.acked_through, 3);
        assert!(guard.applied_above.is_empty());
        assert_eq!(sent, vec![2048, 1536, 5632, 2560]);
    }
}

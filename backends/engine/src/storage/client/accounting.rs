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

/// Idempotent sequenced-delta ledger maintaining the exact signed net private VMM bytes booked on
/// one device while compacting applied sequence numbers into a sliding watermark.
///
/// Using signed `i128` net balance guarantees out-of-order negative deltas arriving ahead of an
/// earlier positive delta never lose bytes to unsigned `saturating_sub`, while holding the
/// ledger mutex across `send_total` linearizes cumulative `reserve_total` RPCs so concurrent
/// positive raises cannot bypass quota and older lowerings can never overwrite newer raises.
#[derive(Debug, Default)]
pub(super) struct DeltaLedger {
    acked_through: u64,
    applied_above: BTreeSet<u64>,
    net_bytes: i128,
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

    fn clamped_total(net: i128) -> platform::Result<u64> {
        if net <= 0 {
            return Ok(0);
        }
        u64::try_from(net)
            .map_err(|_| platform::Error::InvalidArgument("private delta budget overflow".into()))
    }

    fn committed_bytes(&self) -> u64 {
        if self.net_bytes <= 0 {
            0
        } else {
            u64::try_from(self.net_bytes).unwrap_or(u64::MAX)
        }
    }
}

/// Applies one sequenced signed delta through `ledger` and `send_total` with strict serialization
/// and idempotent sequence deduplication.
///
/// - Positive raises pre-book `net_bytes + delta` at the Storage Server before committing `seq`
///   into `ledger`, so concurrent positive raises cannot penetrate quota and rejected raises leave
///   `net_bytes` untouched.
/// - Negative releases commit `seq` into signed `net_bytes` before issuing `send_total` so an
///   out-of-order release arriving ahead of a positive delta never loses bytes, and holding the
///   ledger lock across `send_total` ensures an older `0` can never overwrite a newer raise.
/// - `PrivateReservation::drop` never calls this function synchronously (drops enqueue onto the
///   dedicated `private-accounting` worker thread), so serializing RPCs here never blocks `Drop`.
fn apply_sequenced_delta(
    ledger: &Mutex<DeltaLedger>,
    seq: u64,
    delta_bytes: i64,
    mut send_total: impl FnMut(u64) -> platform::Result<()>,
) -> platform::Result<()> {
    if delta_bytes == 0 {
        return Ok(());
    }
    let mut guard = lock(ledger);
    if guard.is_applied(seq) {
        return Ok(());
    }
    let next_net = guard
        .net_bytes
        .checked_add(i128::from(delta_bytes))
        .ok_or_else(|| platform::Error::InvalidArgument("private delta budget overflow".into()))?;
    let target = DeltaLedger::clamped_total(next_net)?;
    if delta_bytes < 0 {
        guard.mark_applied(seq);
        guard.net_bytes = next_net;
        send_total(target)?;
        return Ok(());
    }
    send_total(target)?;
    guard.mark_applied(seq);
    guard.net_bytes = next_net;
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
    pub(super) fn sync_owner(&self, device: DeviceId, ledger: &Mutex<DeltaLedger>) {
        if !self.is_active() {
            return;
        }
        {
            let guard = lock(ledger);
            if !self.is_active() {
                return;
            }
            let private = guard.committed_bytes();
            let _ = self.this.inner.transport.reserve(
                self.gpu,
                self.total,
                None,
                None,
                vec![(self.tag, private)],
            );
        }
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
            backend.sync_owner(self.device, &self.ledger);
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
            survivor.sync_owner(hub.device, &hub.ledger);
        } else {
            // Last slot on this device exited: serialize against concurrent `register_slot` under
            // `hub.platform_guard` and re-check `hub.slots` inside the lock so a concurrently
            // registering epoch slot cannot be unregistered out from under itself.
            let late_survivor = {
                let mut platform_guard = lock(&hub.platform_guard);
                let late = lock(&hub.slots).last().map(|(_, _, b)| Arc::clone(b));
                if late.is_none() {
                    // Release the underlying `platform::private` hook, drain any queued background
                    // releases targeting the old registration, and reset `hub.ledger` before
                    // releasing `platform_guard` so a subsequent epoch re-registration starts from
                    // a clean ledger matching `install_backend`'s fresh sync delta (never
                    // double-counting cross-epoch resident private allocations such as `SlabPool`).
                    drop(platform_guard.take());
                    platform::private::flush_releases();
                    *lock(&hub.ledger) = DeltaLedger::default();
                }
                late
            };
            if let Some(survivor) = late_survivor {
                survivor.sync_owner(hub.device, &hub.ledger);
            }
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

    #[test]
    fn delta_ledger_preserves_signed_out_of_order_negative_deltas_without_dropping_bytes() {
        let ledger = Mutex::new(DeltaLedger::default());
        let mut sent = Vec::new();

        // Start at 2048 bytes (`seq=1`).
        apply_sequenced_delta(&ledger, 1, 2048, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();

        // `seq=3 (-2560)` arrives ahead of `seq=2 (+1024)`: net balance drops to `-512`, booked
        // wire total clamps to `0`, and `-512` is preserved without unsigned saturation loss.
        apply_sequenced_delta(&ledger, 3, -2560, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();
        assert_eq!(lock(&ledger).committed_bytes(), 0);

        // `seq=2 (+1024)` arrives next: net balance resolves to exactly `512` (not `1024`).
        apply_sequenced_delta(&ledger, 2, 1024, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();

        let guard = lock(&ledger);
        assert_eq!(guard.committed_bytes(), 512);
        assert_eq!(guard.acked_through, 3);
        assert!(guard.applied_above.is_empty());
        assert_eq!(sent, vec![2048, 0, 512]);
    }

    #[test]
    fn delta_ledger_serializes_concurrent_positive_raises_against_quota_and_concurrent_releases() {
        use std::sync::Barrier;

        const GIB: i64 = 1 << 30;
        const QUOTA: u64 = (3 * (1u64 << 30)) / 2; // 1.5 GiB

        let ledger = Arc::new(Mutex::new(DeltaLedger::default()));
        let server_booked = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(Barrier::new(2));

        // Two concurrent threads each try to reserve 1 GiB against a 1.5 GiB quota.
        let mut handles = Vec::new();
        for seq in [1u64, 2u64] {
            let ledger = Arc::clone(&ledger);
            let server_booked = Arc::clone(&server_booked);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                apply_sequenced_delta(&ledger, seq, GIB, |total| {
                    if total > QUOTA {
                        return Err(platform::Error::Quota("quota exceeded".to_owned()));
                    }
                    // Yield briefly while holding the RPC in flight to stress ordering.
                    std::thread::yield_now();
                    server_booked.store(total, Ordering::Release);
                    Ok(())
                })
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            results.iter().filter(|r| r.is_ok()).count(),
            1,
            "exactly one 1 GiB reservation may succeed within a 1.5 GiB quota: {results:?}"
        );
        assert_eq!(
            results
                .iter()
                .filter(|r| matches!(r, Err(e) if e.is_quota()))
                .count(),
            1
        );
        assert_eq!(lock(&ledger).committed_bytes(), GIB as u64);
        assert_eq!(server_booked.load(Ordering::Acquire), GIB as u64);

        // Interleave a negative release (`seq=3, -1 GiB`) with a fresh positive reserve
        // (`seq=4, +1 GiB`): final Storage Server booked total must equal the final ledger total
        // (`1 GiB`) and never be overwritten to `0` by a delayed release RPC.
        let barrier2 = Arc::new(Barrier::new(2));
        let l1 = Arc::clone(&ledger);
        let b1 = Arc::clone(&server_booked);
        let bar1 = Arc::clone(&barrier2);
        let release_thread = std::thread::spawn(move || {
            bar1.wait();
            apply_sequenced_delta(&l1, 3, -GIB, |total| {
                std::thread::yield_now();
                b1.store(total, Ordering::Release);
                Ok(())
            })
            .unwrap();
        });
        let l2 = Arc::clone(&ledger);
        let b2 = Arc::clone(&server_booked);
        let bar2 = Arc::clone(&barrier2);
        let reserve_thread = std::thread::spawn(move || {
            bar2.wait();
            apply_sequenced_delta(&l2, 4, GIB, |total| {
                std::thread::yield_now();
                b2.store(total, Ordering::Release);
                Ok(())
            })
            .unwrap();
        });
        release_thread.join().unwrap();
        reserve_thread.join().unwrap();

        assert_eq!(lock(&ledger).committed_bytes(), GIB as u64);
        assert_eq!(
            server_booked.load(Ordering::Acquire),
            GIB as u64,
            "stale release RPC must never overwrite live 1 GiB booking with 0"
        );
    }
}

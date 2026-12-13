//! Per-GPU private-storage accounting bridge between `platform::private` and Storage Server.
//!
//! Provides the serving-rank accounting multiplexer ([`DeviceAccounting`]), one epoch's
//! connections ([`ServingAccounting`]) and the backend of its serving private scope
//! ([`EpochPrivate`]), isolated sanitizer accounting ([`SanitizerAccounting`]), and per-slot RAII
//! unregister guard ([`AccountingGuard`]).
//!
//! Two epochs of one deployment can share a resident engine OS process. Their storage is booked by
//! who it belongs to:
//!
//! - The private storage an epoch's threads create (its step pages, local segments, graph update
//!   memory, communicator arenas) is booked in the epoch's serving private scope
//!   ([`platform::private::PrivateScope::serving`]) on the epoch's own rank connection, as
//!   [`StorageTag::Private`] of that epoch. It stays there for the epoch's whole life, so the
//!   Storage Server answers a raise of an older epoch as that epoch's own: an epoch that drains or
//!   is promoted again never asks the Storage Server to reclaim from itself.
//! - The driver memory of the process ([`StorageTag::Process`]) cannot be told apart by epoch, and
//!   neither can private storage created outside every serving scope (the process default scope).
//!   Both are booked once per process and device, on the dedicated window connection of the newest
//!   registered epoch ([`DeviceAccounting`]).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use platform::private::StorageAccounting;
use platform::{Background, DeviceId};
use serde::{Deserialize, Serialize};
use service::lock;
use storage::protocol::ErrorKind;
use storage::{Segment, StorageTag};

use super::StorageClient;
use super::transport::FullDuplex;
use crate::storage::capacity::CoResidentPredecessor;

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
/// The signed `i128` net balance guarantees that an out-of-order negative delta arriving ahead of
/// an earlier positive delta never loses bytes to unsigned `saturating_sub`. The ledger's mutex is
/// held while a delta is committed and while a lowering states its total, and never while a raise
/// waits for the Storage Server's answer ([`apply_sequenced_delta`]).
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

    pub(super) fn committed_bytes(&self) -> u64 {
        if self.net_bytes <= 0 {
            0
        } else {
            u64::try_from(self.net_bytes).unwrap_or(u64::MAX)
        }
    }
}

/// Applies one sequenced signed delta of a device's private bytes: commits it to `ledger` once
/// and states the device's cumulative total to the Storage Server through `send_total`.
///
/// The Storage Server answers a lowering at once, and may suspend a raise that does not fit until
/// other holders of the GPU give memory back. Those holders include this process: an epoch that
/// drains beside the epoch that raises releases private storage of the same device, and every
/// release of the process is stated by the one `private-accounting` thread
/// (`platform::private`). A lowering therefore never waits for a raise:
///
/// - A lowering commits `seq` into the signed net balance and states the committed total while
///   it holds `ledger`, so lowerings reach the Storage Server in the order they were committed.
///   The committed total leaves out a raise that still waits for its answer.
/// - A raise holds `raising` from its first statement to its commit, so the raises of one device
///   state their totals one after another and cannot pass the quota together. It states the
///   committed total plus its own bytes without holding `ledger`, and commits when the answer
///   arrives. A lowering committed meanwhile stated a total without the raise, before or after
///   the Storage Server admitted the raise, so the raise states its total again over the new
///   balance until no lowering intervened: the Storage Server then holds exactly the committed
///   total. Its caller creates the storage only after this returns, so the bytes of a raise the
///   Storage Server admitted and a lowering's total then left out are held by nobody meanwhile.
/// - A refused raise commits nothing, and a `seq` already committed is stated no second time.
fn apply_sequenced_delta(
    ledger: &Mutex<DeltaLedger>,
    raising: &Mutex<()>,
    seq: u64,
    delta_bytes: i64,
    mut send_total: impl FnMut(u64) -> platform::Result<()>,
) -> platform::Result<()> {
    if delta_bytes == 0 {
        return Ok(());
    }
    let delta = i128::from(delta_bytes);
    let overflow = || platform::Error::InvalidArgument("private delta budget overflow".into());

    if delta_bytes < 0 {
        let mut guard = lock(ledger);
        if guard.is_applied(seq) {
            return Ok(());
        }
        let next_net = guard.net_bytes.checked_add(delta).ok_or_else(overflow)?;
        let target = DeltaLedger::clamped_total(next_net)?;
        guard.mark_applied(seq);
        guard.net_bytes = next_net;
        return send_total(target);
    }

    let _raising = lock(raising);
    loop {
        let (base_net, target) = {
            let guard = lock(ledger);
            if guard.is_applied(seq) {
                return Ok(());
            }
            let next_net = guard.net_bytes.checked_add(delta).ok_or_else(overflow)?;
            (guard.net_bytes, DeltaLedger::clamped_total(next_net)?)
        };

        send_total(target)?;

        let mut guard = lock(ledger);
        if guard.net_bytes == base_net {
            guard.mark_applied(seq);
            guard.net_bytes = base_net + delta;
            return Ok(());
        }
    }
}

/// One epoch's Storage Server connections for a serving rank's GPU.
///
/// `this` is the epoch's rank connection: it books the epoch's own private storage (`tag`) as the
/// epoch's serving private scope states it ([`EpochPrivate`]). `client` is a dedicated connection
/// with its own server-side `WindowOwner` identity, so `WindowEnd` settles directly against the
/// measurement window's owner: while the slot is the newest of its device ([`DeviceAccounting`]),
/// it books the process's driver memory (`StorageTag::Process`) and the private storage of the
/// process default scope.
pub(super) struct ServingAccounting {
    pub(super) this: Arc<StorageClient>,
    pub(super) tag: StorageTag,
    pub(super) gpu: [u8; 16],
    pub(super) total: u64,
    pub(super) client: FullDuplex,
    /// Signed net private bytes of the epoch's serving private scope on this device, as committed
    /// on `this` ([`apply_sequenced_delta`]).
    pub(super) ledger: Mutex<DeltaLedger>,
    /// Held by the one raise of the epoch's private bytes that is being stated.
    pub(super) raising: Mutex<()>,
    /// The epoch's serving private scope, when the epoch runs in one.
    pub(super) scope: Option<platform::private::PrivateScope>,
}

impl ServingAccounting {
    /// Zeroes the process-owned reservations this slot holds while it is the newest of its device:
    /// any fallback `StorageTag::Process` on its rank connection (`this`), and the process's
    /// `StorageTag::Process` and default-scope private storage on its dedicated window connection
    /// (`client`), so another slot can book them, or `StorageServer::DisconnectProc` records `0`
    /// `lost` bytes for them.
    ///
    /// The epoch's own private storage on `this` is not touched: it is the epoch's, and its
    /// reservations lower it as they end ([`EpochPrivate`]).
    pub(super) fn clear_reservations(&self) {
        let _ = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Process, 0)],
        );
        let _ = self.client.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Process, 0), (self.tag, 0)],
        );
    }

    /// Re-books the default scope's private storage onto this active owner's dedicated window
    /// connection (`client`) and settles `StorageTag::Process` strictly through the same connection
    /// (`WindowBegin`/`WindowEnd`) so `StorageTag::Process` never leaves a stale peak on the rank
    /// connection that would mask later `settle_process` reductions.
    ///
    /// Uses `MeasuredWindow::settle_observed` so live NVML driver bytes are sampled whenever NVML
    /// is available (falling back to `process_bytes(device)` in pure-CPU tests), and clears this
    /// slot if a newer co-resident slot assumed ownership concurrently.
    pub(super) fn sync_owner(
        &self,
        background: &Background,
        device: DeviceId,
        ledger: &Mutex<DeltaLedger>,
        is_current: impl Fn() -> bool,
    ) {
        if !is_current() {
            return;
        }
        {
            let guard = lock(ledger);
            if !is_current() {
                return;
            }
            let private = guard.committed_bytes();
            let _ =
                self.client
                    .reserve(self.gpu, self.total, None, None, vec![(self.tag, private)]);
        }
        if !is_current() {
            self.clear_reservations();
            return;
        }
        let process = platform::private::process_bytes(device);
        if let Ok(window) = platform::private::MeasuredWindow::enter(
            background,
            device,
            platform::private::StorageTag::Process,
            process,
        ) {
            let _ = window.settle_observed();
        }
        if !is_current() {
            self.clear_reservations();
        }
    }
    /// States `bytes` as the epoch's own private storage on its rank connection.
    pub(super) fn reserve_epoch_total(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        let answer = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(self.tag, bytes)],
        );
        self.private_answer(device, answer)
    }

    /// States `bytes` as the private storage of the process default scope on the dedicated window
    /// connection.
    pub(super) fn reserve_process_total(
        &self,
        device: DeviceId,
        bytes: u64,
    ) -> platform::Result<()> {
        let answer = self
            .client
            .reserve(self.gpu, self.total, None, None, vec![(self.tag, bytes)]);
        self.private_answer(device, answer)
    }

    fn private_answer<T>(
        &self,
        device: DeviceId,
        answer: storage::Result<T>,
    ) -> platform::Result<()> {
        match answer {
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

/// Per-device baseline and co-resident predecessor byte snapshots inside [`DeviceAccounting`].
///
/// Always locked as a leaf behind `slots` (never held across RPCs or `lock_device_window`).
#[derive(Debug, Default)]
pub(super) struct PredecessorTracking {
    /// CUDA primary-context driver bytes recorded once when the first serving slot on `device`
    /// initializes (stays resident across epochs in this OS process).
    baseline_process: Option<u64>,
    /// Snapshotted retiring-predecessor driver bytes keyed by the newer epoch that superseded
    /// them, so every rank of that epoch excludes the same co-resident predecessor footprint from
    /// `alone` sizing and a failed newer epoch never erases an earlier epoch's entry. A
    /// predecessor's private storage needs no snapshot: it stays booked under the predecessor's
    /// own epoch, where `CapacityPlanner::held_elsewhere` counts it.
    snapshots: BTreeMap<u64, CoResidentPredecessor>,
}

impl PredecessorTracking {
    /// Updates co-resident predecessor snapshots when `retired_epoch` exits, leaving `min_epoch`
    /// as the oldest remaining active epoch (if any).
    ///
    /// Because each snapshot `snapshots[ep]` records the cumulative retiring footprint of all
    /// active epochs strictly older than `ep` at the moment `ep` registered, the marginal footprint
    /// contributed by `retired_epoch` equals `snapshots[next_ep] - snapshots[retired_epoch]` for
    /// the smallest surviving `next_ep > retired_epoch`. Subtracting that marginal delta from
    /// every `ep >= next_ep` preserves exact predecessor accounting across arbitrary retirement
    /// orders for any number of co-resident epochs.
    pub(super) fn retire_epoch(&mut self, retired_epoch: u64, min_epoch: Option<u64>) {
        let retired_below = self.snapshots.remove(&retired_epoch).unwrap_or_default();
        if let Some((&next_ep, &next_snap)) = self
            .snapshots
            .range((Bound::Excluded(retired_epoch), Bound::Unbounded))
            .next()
        {
            let delta_process = next_snap.process.saturating_sub(retired_below.process);
            for (_, snap) in self.snapshots.range_mut(next_ep..) {
                snap.process = snap.process.saturating_sub(delta_process);
            }
        }
        self.snapshots
            .retain(|&ep, _| min_epoch.is_some_and(|min| min < ep));
    }
}

/// Process-wide per-device multiplexer for the storage of a resident `hlse engine` OS process that
/// no epoch owns alone: the process's driver memory (`StorageTag::Process`) and the private storage
/// of the process default scope. It is the default scope's [`StorageAccounting`] backend, and the
/// one every serving scope's measurement windows go through ([`EpochPrivate`]).
///
/// Enforces a strict single-owner invariant per `(OS PID, GPU)`: at any instant, only the newest
/// registered slot (`slots.last()`) holds these reservations, on its dedicated window connection,
/// so co-resident epochs in the same OS process never double- or triple-count the process's shared
/// CUDA/NCCL footprint against the GPU quota:
/// 1. when a newer co-resident epoch slot registers on `device`, every earlier co-resident slot
///    is marked inactive and zeroes these entries before live bytes transfer onto the new owner;
/// 2. when any slot retires while a sibling slot remains on `device`, the retiring slot zeroes
///    these entries (leaving `0` `lost` bytes on `DisconnectProc`), ownership promotes to the
///    surviving newest slot, and the default scope's private bytes + observed `Process` bytes sync
///    onto that survivor;
/// 3. `platform::private`'s underlying `AccountingGuard` drops only when the last slot on `device`
///    exits.
///
/// Each epoch's own private storage is not among them: it stays booked by the epoch itself.
///
/// `window_holder` pins the exact slot backend that called [`StorageAccounting::begin_window`] so
/// the paired [`StorageAccounting::end_window`] always routes to the same Storage Server
/// `WindowOwner` even if a sibling slot registers or exits while the window is open.
pub(super) struct DeviceAccounting {
    pub(super) device: DeviceId,
    pub(super) slots: Mutex<Vec<(u64, u64, Arc<ServingAccounting>)>>,
    pub(super) window_holder: Mutex<Option<(u64, Arc<ServingAccounting>)>>,
    pub(super) platform_guard: Mutex<Option<platform::private::AccountingGuard>>,
    pub(super) ledger: Mutex<DeltaLedger>,
    /// Held by the one raise of the device's private bytes that is being stated
    /// ([`apply_sequenced_delta`]).
    pub(super) raising: Mutex<()>,
    pub(super) predecessor: Mutex<PredecessorTracking>,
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
                raising: Mutex::new(()),
                predecessor: Mutex::new(PredecessorTracking::default()),
            })
        }))
    }

    /// Records the process's CUDA primary-context driver baseline on `self.device` once on initial
    /// startup (idempotent; subsequent calls while slots remain active leave the baseline intact).
    pub(super) fn record_baseline_process(&self, bytes: u64) {
        let mut tracking = lock(&self.predecessor);
        tracking.baseline_process.get_or_insert(bytes);
    }

    /// Returns the retiring same-process predecessor driver bytes snapshotted when `epoch`
    /// registered over an active older epoch on `self.device`, or zero when `epoch` has no older
    /// co-resident epoch in this process.
    pub(super) fn co_resident_predecessor(&self, epoch: u64) -> CoResidentPredecessor {
        lock(&self.predecessor)
            .snapshots
            .get(&epoch)
            .copied()
            .unwrap_or_default()
    }

    fn capture_predecessor_snapshot(&self, epoch: u64) {
        let live_process = platform::private::process_bytes(self.device);
        let mut tracking = lock(&self.predecessor);
        let baseline = tracking.baseline_process.unwrap_or(0);
        tracking.snapshots.insert(
            epoch,
            CoResidentPredecessor {
                process: live_process.saturating_sub(baseline),
            },
        );
    }

    /// Registers `backend` for `epoch` as the single active accounting owner of `self.device`.
    ///
    /// Atomically demotes every earlier co-resident slot under `lock_device_window(self.device)`,
    /// clears their Storage Server `Process`/`Private` reservations outside the lock, and
    /// transfers live bytes onto `backend`. Returns `Ok(None)` if `epoch` is already registered.
    pub(super) fn register_slot(
        self: &Arc<Self>,
        background: &Background,
        epoch: u64,
        backend: Arc<ServingAccounting>,
    ) -> platform::Result<Option<AccountingGuard>> {
        let token = NEXT_ACCOUNTING_TOKEN.fetch_add(1, Ordering::Relaxed);
        let superseded: Vec<Arc<ServingAccounting>> = {
            // Wait for any active in-process `MeasuredWindow` on `self.device` to complete before
            // switching active ownership, then release the local window lock prior to RPCs.
            let _window = platform::private::lock_device_window(background, self.device);
            let mut slots = lock(&self.slots);
            if slots.iter().any(|(_, existing, _)| *existing == epoch) {
                return Ok(None);
            }
            let prevs: Vec<Arc<ServingAccounting>> =
                slots.iter().map(|(_, _, slot)| Arc::clone(slot)).collect();
            if slots.iter().any(|(_, existing, _)| *existing < epoch) {
                self.capture_predecessor_snapshot(epoch);
            }
            slots.push((token, epoch, Arc::clone(&backend)));
            prevs
        };
        {
            let mut platform_guard = lock(&self.platform_guard);
            if platform_guard.is_none() {
                let hub_backend: Arc<dyn StorageAccounting> =
                    Arc::clone(self) as Arc<dyn StorageAccounting>;
                match platform::private::register_default(self.device, hub_backend) {
                    Ok(guard) => *platform_guard = Some(guard),
                    Err(error) => {
                        let _window =
                            platform::private::lock_device_window(background, self.device);
                        let mut slots = lock(&self.slots);
                        slots.retain(|(t, _, _)| *t != token);
                        lock(&self.predecessor).snapshots.remove(&epoch);
                        return Err(error);
                    }
                }
            }
        }
        // The epoch's own private storage is booked in the serving private scope its threads run
        // in, by the epoch's own connection, and so is the storage of the process's threads that
        // run in no scope while the epoch is the newest: the Storage Server keeps one figure of an
        // epoch's private storage per scope, so the epoch's storage is stated whole by one
        // connection. Outside a serving scope (a process that hosts one epoch without an epoch
        // context, as unit tests do) everything books in the default scope.
        let epoch_private = match &backend.scope {
            Some(scope) => {
                let backend: Arc<dyn StorageAccounting> = Arc::new(EpochPrivate {
                    slot: Arc::clone(&backend),
                    hub: Arc::clone(self),
                });
                let _entered = scope.enter();
                match platform::private::register(self.device, backend) {
                    Ok(guard) => {
                        platform::private::set_process_scope(self.device, Some(scope));
                        Some(guard)
                    }
                    Err(error) => {
                        // Unregister the slot exactly as a retiring epoch does.
                        AccountingGuard::serving(Arc::clone(self), token, None).retire(background);
                        return Err(error);
                    }
                }
            }
            None => None,
        };
        if !superseded.is_empty() {
            for prev in superseded {
                prev.clear_reservations();
            }
            backend.sync_owner(background, self.device, &self.ledger, || {
                self.is_current(token)
            });
            // Refresh the snapshot with the live NVML process bytes settled by `sync_owner`
            // (still strictly before the new epoch loads NCCL, modules, or private allocations)
            // if an older co-resident epoch is still registered alongside `epoch`.
            let slots = lock(&self.slots);
            if slots.iter().any(|(_, existing, _)| *existing < epoch)
                && slots.last().is_some_and(|(_, latest, _)| *latest == epoch)
            {
                self.capture_predecessor_snapshot(epoch);
            }
        }
        Ok(Some(AccountingGuard::serving(
            Arc::clone(self),
            token,
            epoch_private,
        )))
    }

    pub(super) fn active_with_token(&self) -> platform::Result<(u64, Arc<ServingAccounting>)> {
        lock(&self.slots)
            .last()
            .map(|(token, _, backend)| (*token, Arc::clone(backend)))
            .ok_or_else(|| {
                platform::Error::InvalidArgument(format!(
                    "no active epoch slot accounting registered for {}",
                    self.device
                ))
            })
    }

    pub(super) fn is_current(&self, token: u64) -> bool {
        lock(&self.slots)
            .last()
            .is_some_and(|(t, _, _)| *t == token)
    }

    pub(super) fn active(&self) -> platform::Result<Arc<ServingAccounting>> {
        self.active_with_token().map(|(_, backend)| backend)
    }
}

impl StorageAccounting for DeviceAccounting {
    fn apply_delta(&self, device: DeviceId, seq: u64, delta_bytes: i64) -> platform::Result<()> {
        apply_sequenced_delta(&self.ledger, &self.raising, seq, delta_bytes, |total| {
            loop {
                let (token, slot) = self.active_with_token()?;
                let result = slot.reserve_process_total(device, total);
                if !self.is_current(token) {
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
        let (token, slot) = self.active_with_token()?;
        slot.begin_window(device)?;
        *lock(&self.window_holder) = Some((token, slot));
        Ok(())
    }

    fn end_window(&self, device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        let (token, slot) = match lock(&self.window_holder).take() {
            Some(held) => held,
            None => self.active_with_token()?,
        };
        let result = slot.end_window(device, tag, bytes);
        if !self.is_current(token) {
            slot.clear_reservations();
        }
        result
    }

    fn reclaim(&self, device: DeviceId, bytes: u64) -> platform::Result<bool> {
        self.active()?.reclaim(device, bytes)
    }
}

/// [`StorageAccounting`] backend of one epoch's serving private scope on one device.
///
/// The epoch's private storage is stated on the epoch's own rank connection, so the Storage Server
/// books it under the epoch for the epoch's whole life, whichever epochs share the process. A
/// raise therefore asks for room as the epoch itself: the Storage Server reclaims for it only from
/// epochs older than it, and refuses it at once when none can give the bytes, instead of reclaiming
/// from the epoch on behalf of a newer epoch's name. Measurement windows settle the process's
/// driver memory, which no epoch owns alone, through the device's [`DeviceAccounting`]: the
/// platform opens the windows of a serving scope on the process default scope's backend, which is
/// that [`DeviceAccounting`], so a thread of a retiring epoch still settles the process's figure
/// after this backend is unregistered. The window methods below name the same owner.
pub(super) struct EpochPrivate {
    pub(super) slot: Arc<ServingAccounting>,
    pub(super) hub: Arc<DeviceAccounting>,
}

impl StorageAccounting for EpochPrivate {
    fn apply_delta(&self, device: DeviceId, seq: u64, delta_bytes: i64) -> platform::Result<()> {
        apply_sequenced_delta(
            &self.slot.ledger,
            &self.slot.raising,
            seq,
            delta_bytes,
            |total| self.slot.reserve_epoch_total(device, total),
        )
    }

    fn begin_window(&self, device: DeviceId) -> platform::Result<()> {
        self.hub.begin_window(device)
    }

    fn end_window(&self, device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.hub.end_window(device, tag, bytes)
    }

    fn reclaim(&self, device: DeviceId, bytes: u64) -> platform::Result<bool> {
        self.slot.reclaim(device, bytes)
    }
}

pub(super) static NEXT_ACCOUNTING_TOKEN: AtomicU64 = AtomicU64::new(1);

/// The accounting registration of one rank of one epoch or of an isolated sanitizer scope, which
/// its owner retires ([`AccountingGuard::retire`]) once the rank's storage was released.
///
/// Retiring waits for the release thread, the private-accounting thread and the device's
/// measurement window, so it takes the capability of background work, which a drop cannot be
/// given: a guard dropped unretired leaves its registration in place, still counted, and logs
/// the omission.
pub(crate) struct AccountingGuard {
    /// What retiring undoes; empty once retired, so a second retirement does nothing.
    registration: Mutex<Option<Registration>>,
}

/// The registration an [`AccountingGuard`] holds until it is retired.
enum Registration {
    /// An isolated sanitizer scope's accounting hook and its backend.
    Sanitizer(platform::private::AccountingGuard, Arc<SanitizerAccounting>),
    /// A serving rank's slot of its device's accounting, by its token.
    Serving {
        hub: Arc<DeviceAccounting>,
        token: u64,
        /// The epoch's serving private scope registration ([`EpochPrivate`]), when the epoch
        /// runs in one.
        epoch_private: Option<platform::private::AccountingGuard>,
    },
}

impl AccountingGuard {
    pub(super) fn sanitizer(
        guard: platform::private::AccountingGuard,
        backend: Arc<SanitizerAccounting>,
    ) -> Self {
        Self {
            registration: Mutex::new(Some(Registration::Sanitizer(guard, backend))),
        }
    }

    pub(super) fn serving(
        hub: Arc<DeviceAccounting>,
        token: u64,
        epoch_private: Option<platform::private::AccountingGuard>,
    ) -> Self {
        Self {
            registration: Mutex::new(Some(Registration::Serving {
                hub,
                token,
                epoch_private,
            })),
        }
    }

    /// Ends the registration: the scope's or slot's reservations are zeroed at the Storage
    /// Server, and a surviving slot of the device takes over its ledger. Any holder of the guard
    /// may retire it, once the rank's storage was released; retiring it again does nothing.
    pub(crate) fn retire(&self, background: &Background) {
        let Some(registration) = lock(&self.registration).take() else {
            return;
        };
        match registration {
            Registration::Sanitizer(guard, backend) => {
                Self::retire_sanitizer(background, guard, &backend);
            }
            Registration::Serving {
                hub,
                token,
                epoch_private,
            } => Self::retire_serving(background, &hub, token, epoch_private),
        }
    }

    /// Returns whether this guard has already been retired.
    #[cfg(test)]
    pub(crate) fn is_retired(&self) -> bool {
        lock(&self.registration).is_none()
    }

    /// Registers an isolated sanitizer accounting hook for `device` backed by `client` so
    /// pure-CPU tests outside `storage::client` can verify real `AccountingGuard` retirement.
    #[cfg(test)]
    pub(crate) fn register_sanitizer_for_test(
        device: DeviceId,
        gpu: [u8; 16],
        total: u64,
        client: storage::Client,
    ) -> Self {
        let duplex = FullDuplex::from_client(client, false).expect("full duplex");
        let backend = Arc::new(SanitizerAccounting::new(gpu, total, duplex, None));
        let hook =
            platform::private::register(device, Arc::clone(&backend) as Arc<dyn StorageAccounting>)
                .expect("registering sanitizer accounting hook in isolated scope");
        Self::sanitizer(hook, backend)
    }

    fn retire_sanitizer(
        background: &Background,
        guard: platform::private::AccountingGuard,
        backend: &SanitizerAccounting,
    ) {
        // Flush deferred sanitizer VMM unmaps and queued private-accounting releases, detach
        // the isolated scope's accounting hook, drain any final release queued before detach,
        // and zero `StorageTag::Sanitizer` on the dedicated connection before disconnecting so
        // `StorageServer::DisconnectProc` records zero lost bytes.
        let _ = platform::reclaim::flush(background);
        platform::private::flush_releases(background);
        drop(guard);
        platform::private::flush_releases(background);
        backend.clear_reservations();
    }

    fn retire_serving(
        background: &Background,
        hub: &DeviceAccounting,
        token: u64,
        epoch_private: Option<platform::private::AccountingGuard>,
    ) {
        // Flush deferred CUDA unmaps (`GraphPool`, `VirtualRange`, `PhysicalAllocation`) before
        // detaching this slot so its `GraphPool` zeroing, `PrivateReservation` drops, and
        // `created_bytes` decrements complete before we sample `reserved_bytes` for the survivor.
        let _ = platform::reclaim::flush(background);
        platform::private::flush_releases(background);
        // The epoch's own private storage was lowered by its reservations as they ended; what
        // still lives past the epoch stays booked under it until its connection closes.
        drop(epoch_private);
        let (removed, survivor) = {
            // Wait for any active in-process `MeasuredWindow` on `hub.device` to complete before
            // detaching the retiring slot, then release the local window lock prior to RPCs.
            let _window = platform::private::lock_device_window(background, hub.device);
            let mut slots = lock(&hub.slots);
            let removed = slots
                .iter()
                .position(|(t, _, _)| *t == token)
                .map(|idx| slots.remove(idx));
            if let Some((_, retired_epoch, _)) = &removed {
                let min_epoch = slots.iter().map(|(_, ep, _)| *ep).min();
                lock(&hub.predecessor).retire_epoch(*retired_epoch, min_epoch);
            }
            let survivor = slots
                .last()
                .map(|(surv_token, _, b)| (*surv_token, Arc::clone(b)));
            // The threads that run in no scope book their storage under the newest epoch left.
            platform::private::set_process_scope(
                hub.device,
                survivor.as_ref().and_then(|(_, slot)| slot.scope.as_ref()),
            );
            (removed.map(|(_, _, retiring)| retiring), survivor)
        };
        // Zero the retiring slot's process/private reservations on BOTH its main and dedicated
        // window connections BEFORE they disconnect so `StorageServer::DisconnectProc` records `0`
        // `lost` bytes and immediately deducts that retiring session's `ProcessQuota`.
        if let Some(retiring) = removed {
            retiring.clear_reservations();
        }
        if let Some((surv_token, survivor)) = survivor {
            // Re-book live `Private` on the surviving slot's main connection and settle live
            // `Process` strictly through its dedicated window connection so later `settle_process`
            // calls can lower `Item::Process` without hitting a stale peak on the main connection.
            survivor.sync_owner(background, hub.device, &hub.ledger, || {
                hub.is_current(surv_token)
            });
        } else {
            // Last slot on this device exited: serialize against concurrent `register_slot` under
            // `hub.platform_guard` and re-check `hub.slots` inside the lock so a concurrently
            // registering epoch slot cannot be unregistered out from under itself.
            let late_survivor = {
                let mut platform_guard = lock(&hub.platform_guard);
                let late = lock(&hub.slots)
                    .last()
                    .map(|(token, _, b)| (*token, Arc::clone(b)));
                if late.is_none() {
                    // Release the underlying `platform::private` hook, drain any queued background
                    // releases targeting the old registration, and reset `hub.ledger` before
                    // releasing `platform_guard` so a subsequent epoch re-registration starts from
                    // a clean ledger matching `install_backend`'s fresh sync delta (never
                    // double-counting cross-epoch resident private allocations such as `SlabPool`).
                    drop(platform_guard.take());
                    platform::private::flush_releases(background);
                    *lock(&hub.ledger) = DeltaLedger::default();
                    *lock(&hub.predecessor) = PredecessorTracking::default();
                }
                late
            };
            if let Some((survivor_token, survivor)) = late_survivor {
                survivor.sync_owner(background, hub.device, &hub.ledger, || {
                    hub.is_current(survivor_token)
                });
            }
        }
    }
}

impl Drop for AccountingGuard {
    fn drop(&mut self) {
        let registration = self
            .registration
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if registration.is_some() {
            tracing::error!(
                "an accounting registration was dropped unretired: its reservations stay counted \
                 at the Storage Server until this process exits"
            );
        }
    }
}

#[derive(Default)]
pub(super) struct SanitizerLedger {
    pub(super) delta: DeltaLedger,
    pub(super) driver_bytes: u64,
    pub(super) explicit_bytes: u64,
}

/// The outside-quota cap every sanitizer reservation states: none. `Some(0)` clears a cap an
/// earlier statement of the deployment left on the GPU, so the Storage Server admits the
/// sanitizer's storage against the GPU's room alone (`DeviceBound`), reclaiming from older epochs
/// of the deployment through its admission queue when the room is short.
const NO_OUTSIDE_CAP: Option<u64> = Some(0);

/// Makes room among the free bytes of each device (by GPU UUID) for the bytes there by the
/// serving epoch's own reclaim pass, for a raise of the sanitizer's storage the Storage Server
/// refused for want of room: `Ok` once the room is made, or the statement of the bytes running
/// requests still hold.
pub(crate) type RoomMaker =
    Arc<dyn Fn(BTreeMap<[u8; 16], u64>) -> std::result::Result<(), String> + Send + Sync>;

/// Dedicated Storage Server connection for an isolated in-process sanitizer scope on one GPU,
/// combining sequenced private VMM allocations (`apply_delta`), delta-measured driver bytes
/// (`end_window`), and explicit `reserve_sanitizer` reservations into one single-owner
/// [`StorageTag::Sanitizer`] reservation on one Storage Server `ClientId` (outside deployment
/// quota, bounded by the GPU's room alone).
///
/// Every raising statement is the exact total the sanitizer holds once the allocation or the
/// measured growth it books is made, and serializes private deltas, driver-window settlements,
/// and explicit reservations under one `ledger` lock so refused RPCs never drift committed
/// state. A raise the Storage Server refuses for want of room asks `room`, when the session has
/// one, for the exact bytes the raise adds, and is made once more when the room is made: the
/// Storage Server reclaims from older epochs of the deployment by itself, but a sanitizer that
/// verifies a generation of the serving epoch takes its room from that epoch's own KV cache. A
/// refusal states the exact bytes asked, what the sanitizer held, and what the GPU lacked.
pub(super) struct SanitizerAccounting {
    pub(super) gpu: [u8; 16],
    pub(super) total: u64,
    pub(super) ledger: Mutex<SanitizerLedger>,
    pub(super) client: FullDuplex,
    pub(super) room: Option<RoomMaker>,
}

impl SanitizerAccounting {
    pub(super) fn new(
        gpu: [u8; 16],
        total: u64,
        client: FullDuplex,
        room: Option<RoomMaker>,
    ) -> Self {
        Self {
            gpu,
            total,
            ledger: Mutex::new(SanitizerLedger::default()),
            client,
            room,
        }
    }

    /// Zeroes `StorageTag::Sanitizer` on this dedicated connection so closing the session leaves
    /// zero lost bytes in the Storage Server ledger.
    pub(super) fn clear_reservations(&self) {
        let mut ledger = lock(&self.ledger);
        let _ = self.client.reserve(
            self.gpu,
            self.total,
            None,
            NO_OUTSIDE_CAP,
            vec![(StorageTag::Sanitizer, 0)],
        );
        ledger.delta = DeltaLedger::default();
        ledger.driver_bytes = 0;
        ledger.explicit_bytes = 0;
    }

    /// The sanitizer's whole storage on the GPU as the ledger last committed it.
    fn held(ledger: &SanitizerLedger) -> u64 {
        ledger
            .delta
            .committed_bytes()
            .saturating_add(ledger.driver_bytes)
            .max(ledger.explicit_bytes)
    }

    /// Reserves `bytes`, the sanitizer's whole storage on the GPU, where it held `held`. A raise
    /// the Storage Server refuses for want of room asks [`Self::room`] for the bytes it adds and
    /// is made once more when the room is made; every other refusal, and the room's, is the
    /// outcome. Returns the Storage Server's quota refusal as `Err(Ok(message))` and any other
    /// failure as `Err(Err(error))`.
    fn reserve_with_room(
        &self,
        bytes: u64,
        held: u64,
    ) -> std::result::Result<(), std::result::Result<String, storage::Error>> {
        let reserve = || {
            self.client.reserve(
                self.gpu,
                self.total,
                None,
                NO_OUTSIDE_CAP,
                vec![(StorageTag::Sanitizer, bytes)],
            )
        };
        let quota = |error: storage::Error| match error {
            storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            } => Ok(message),
            other => Err(other),
        };
        let refused = match reserve() {
            Ok(_) => return Ok(()),
            Err(error) => quota(error).map_err(Err)?,
        };
        let (Some(room), Some(adds)) = (self.room.as_ref(), bytes.checked_sub(held)) else {
            return Err(Ok(refused));
        };
        if adds == 0 {
            return Err(Ok(refused));
        }
        // The serving epoch's own pass gives back the tail of its KV cache until the device has
        // the bytes this raise adds free; the raise is then made again, once.
        room(BTreeMap::from([(self.gpu, adds)]))
            .map_err(|lacks| Ok(format!("{refused}; making room for it: {lacks}")))?;
        reserve().map(|_| ()).map_err(quota)
    }

    fn reserve_rpc(&self, device: DeviceId, bytes: u64, held: u64) -> platform::Result<()> {
        self.reserve_with_room(bytes, held)
            .map_err(|refused| match refused {
                Ok(message) => platform::Error::Quota(format!(
                    "the {} storage on {device} was refused at {bytes} bytes (it held {held}): \
                 {message}",
                    StorageTag::Sanitizer.name()
                )),
                Err(error) => platform::Error::InvalidArgument(error.to_string()),
            })
    }

    /// Applies an explicit sanitizer reservation (`StorageClient::reserve_sanitizer`) on the exact
    /// same Storage Server connection (`WindowOwner`) that owns this device's private VMM deltas
    /// and measurement windows: the sanitizer holds the larger of `bytes` and what its allocations
    /// and measured driver growth already hold, and `0` returns it to those.
    pub(super) fn reserve_explicit(
        &self,
        device: DeviceId,
        bytes: u64,
    ) -> crate::error::Result<()> {
        let mut ledger = lock(&self.ledger);
        let held = Self::held(&ledger);
        let tracked = ledger
            .delta
            .committed_bytes()
            .saturating_add(ledger.driver_bytes);
        let combined = bytes.max(tracked);
        self.reserve_with_room(combined, held)
            .map_err(|refused| match refused {
                Ok(message) => crate::error::Error::Unsupported(format!(
                    "the sanitizer's reservation of {combined} bytes on {device} (it held \
                     {held}) was refused: {message}"
                )),
                Err(other) => super::storage_error("reserving sanitizer storage", other),
            })?;
        ledger.explicit_bytes = bytes;
        Ok(())
    }
}

impl StorageAccounting for SanitizerAccounting {
    fn apply_delta(&self, device: DeviceId, seq: u64, delta_bytes: i64) -> platform::Result<()> {
        if delta_bytes == 0 {
            return Ok(());
        }
        let mut ledger = lock(&self.ledger);
        if ledger.delta.is_applied(seq) {
            return Ok(());
        }
        let next_net = ledger
            .delta
            .net_bytes
            .checked_add(i128::from(delta_bytes))
            .ok_or_else(|| {
                platform::Error::InvalidArgument("sanitizer private delta budget overflow".into())
            })?;
        let next_private = DeltaLedger::clamped_total(next_net)?;
        let total_sanitizer = next_private
            .saturating_add(ledger.driver_bytes)
            .max(ledger.explicit_bytes);
        let held = Self::held(&ledger);
        if delta_bytes < 0 {
            ledger.delta.mark_applied(seq);
            ledger.delta.net_bytes = next_net;
            return self.reserve_rpc(device, total_sanitizer, held);
        }
        // A refused raise leaves `ledger.delta` untouched, so refused raises never drift
        // committed bytes.
        self.reserve_rpc(device, total_sanitizer, held)?;
        ledger.delta.mark_applied(seq);
        ledger.delta.net_bytes = next_net;
        Ok(())
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, device: DeviceId, _tag: StorageTag, bytes: u64) -> platform::Result<()> {
        let mut ledger = lock(&self.ledger);
        let private = ledger.delta.committed_bytes();
        let held = Self::held(&ledger);
        // The measured driver growth is booked at its exact size beside what the sanitizer's
        // allocations hold.
        let total_sanitizer = bytes.saturating_add(private).max(ledger.explicit_bytes);
        self.client
            .window_end(self.gpu, self.total, StorageTag::Sanitizer, total_sanitizer)
            .map(|_| ())
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => platform::Error::Quota(format!(
                    "the {} storage on {device} was refused at {total_sanitizer} bytes \
                     ({private} private + {bytes} measured driver bytes; it held {held}): \
                     {message}",
                    StorageTag::Sanitizer.name()
                )),
                other => platform::Error::InvalidArgument(other.to_string()),
            })?;
        // Commit `driver_bytes` ONLY after `window_end` succeeds at the Storage Server.
        ledger.driver_bytes = bytes;
        Ok(())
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
        let raising = Mutex::new(());
        let mut sent = Vec::new();

        apply_sequenced_delta(&ledger, &raising, 1, 2048, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();
        // Duplicate seq=1 is an idempotent no-op (no extra RPC).
        apply_sequenced_delta(&ledger, &raising, 1, 2048, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();

        // Out-of-order seq=3 arrives before seq=2; seq=2 fails quota and is NOT recorded.
        apply_sequenced_delta(&ledger, &raising, 3, -512, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();
        let err = apply_sequenced_delta(&ledger, &raising, 2, 4096, |total| {
            sent.push(total);
            Err(platform::Error::Quota("full".to_owned()))
        })
        .unwrap_err();
        assert!(err.is_quota());

        // Retrying seq=2 with room compacts the sliding watermark through 3.
        apply_sequenced_delta(&ledger, &raising, 2, 1024, |total| {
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
        let raising = Mutex::new(());
        let mut sent = Vec::new();

        // Start at 2048 bytes (`seq=1`).
        apply_sequenced_delta(&ledger, &raising, 1, 2048, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();

        // `seq=3 (-2560)` arrives ahead of `seq=2 (+1024)`: net balance drops to `-512`, booked
        // wire total clamps to `0`, and `-512` is preserved without unsigned saturation loss.
        apply_sequenced_delta(&ledger, &raising, 3, -2560, |total| {
            sent.push(total);
            Ok(())
        })
        .unwrap();
        assert_eq!(lock(&ledger).committed_bytes(), 0);

        // `seq=2 (+1024)` arrives next: net balance resolves to exactly `512` (not `1024`).
        apply_sequenced_delta(&ledger, &raising, 2, 1024, |total| {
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
        let raising = Arc::new(Mutex::new(()));
        let server_booked = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(Barrier::new(2));

        // Two concurrent threads each try to reserve 1 GiB against a 1.5 GiB quota.
        let mut handles = Vec::new();
        for seq in [1u64, 2u64] {
            let ledger = Arc::clone(&ledger);
            let raising = Arc::clone(&raising);
            let server_booked = Arc::clone(&server_booked);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                apply_sequenced_delta(&ledger, &raising, seq, GIB, |total| {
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
        let r1 = Arc::clone(&raising);
        let b1 = Arc::clone(&server_booked);
        let bar1 = Arc::clone(&barrier2);
        let release_thread = std::thread::spawn(move || {
            bar1.wait();
            apply_sequenced_delta(&l1, &r1, 3, -GIB, |total| {
                std::thread::yield_now();
                b1.store(total, Ordering::Release);
                Ok(())
            })
            .unwrap();
        });
        let l2 = Arc::clone(&ledger);
        let r2 = Arc::clone(&raising);
        let b2 = Arc::clone(&server_booked);
        let bar2 = Arc::clone(&barrier2);
        let reserve_thread = std::thread::spawn(move || {
            bar2.wait();
            apply_sequenced_delta(&l2, &r2, 4, GIB, |total| {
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

    /// The Storage Server's side of one owner's private total on one GPU of `quota` bytes, as
    /// `Request::Quota` treats it: a statement that does not raise the total is taken at once,
    /// and a raise that does not fit waits until the owner's own later statements make room
    /// (`lower_pending_reservations` moves the waiting total with them) or the server refuses it.
    struct Quota {
        quota: u64,
        state: Mutex<QuotaState>,
        changed: std::sync::Condvar,
    }

    #[derive(Default)]
    struct QuotaState {
        booked: u64,
        /// The total a raise waits to be admitted with.
        waiting: Option<u64>,
        refused: bool,
    }

    impl Quota {
        fn new(quota: u64) -> Arc<Self> {
            Arc::new(Self {
                quota,
                state: Mutex::new(QuotaState::default()),
                changed: std::sync::Condvar::new(),
            })
        }

        fn state(&self, total: u64) -> platform::Result<()> {
            let mut state = lock(&self.state);
            if total <= state.booked {
                // A lowering moves the waiting raise's total with it and is answered at once.
                let lowered = state.booked - total;
                state.booked = total;
                state.waiting = state.waiting.map(|waiting| waiting - lowered);
                self.changed.notify_all();
                return Ok(());
            }

            state.waiting = Some(total);
            self.changed.notify_all();
            loop {
                let waiting = state.waiting.expect("the raise waits until it is answered");
                if waiting <= self.quota {
                    state.booked = waiting;
                    state.waiting = None;
                    return Ok(());
                }
                if state.refused {
                    state.waiting = None;
                    return Err(platform::Error::Quota("no holder gives memory back".into()));
                }
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }

        /// Blocks until a raise waits for its answer.
        fn await_waiting(&self) {
            let mut state = lock(&self.state);
            while state.waiting.is_none() {
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }

        fn refuse(&self) {
            lock(&self.state).refused = true;
            self.changed.notify_all();
        }

        fn booked(&self) -> u64 {
            lock(&self.state).booked
        }
    }

    /// A raise the Storage Server holds until memory comes back must not keep the process from
    /// stating the release that gives it back: an epoch that drains beside the epoch that raises
    /// releases private storage of the same device in the same process. The lowering is stated
    /// while the raise waits, the raise is then admitted, and the Storage Server ends with
    /// exactly the committed total.
    #[test]
    fn a_lowering_is_stated_while_a_raise_waits_for_memory() {
        const CHUNK: i64 = 1 << 20;

        let ledger = Arc::new(Mutex::new(DeltaLedger::default()));
        let raising = Arc::new(Mutex::new(()));
        // The device holds three chunks: the draining epoch's two fill it with the third.
        let server = Quota::new(3 * CHUNK as u64);

        for seq in 1..=3 {
            let server = Arc::clone(&server);
            apply_sequenced_delta(&ledger, &raising, seq, CHUNK, |total| server.state(total))
                .unwrap();
        }
        assert_eq!(server.booked(), 3 * CHUNK as u64);

        // The epoch that serves next raises by one chunk, which does not fit: the raise waits.
        let raise = {
            let (ledger, raising, server) = (
                Arc::clone(&ledger),
                Arc::clone(&raising),
                Arc::clone(&server),
            );
            std::thread::spawn(move || {
                apply_sequenced_delta(&ledger, &raising, 4, CHUNK, |total| server.state(total))
            })
        };
        server.await_waiting();

        // The draining epoch releases two chunks. The statement returns while the raise waits.
        {
            let server = Arc::clone(&server);
            apply_sequenced_delta(&ledger, &raising, 5, -2 * CHUNK, |total| {
                server.state(total)
            })
            .unwrap();
        }

        raise.join().unwrap().unwrap();
        assert_eq!(lock(&ledger).committed_bytes(), 2 * CHUNK as u64);
        assert_eq!(server.booked(), 2 * CHUNK as u64);
    }

    /// A raise the Storage Server refuses after a lowering was stated beside it commits nothing:
    /// the committed total and the Storage Server's are the lowered total.
    #[test]
    fn a_refused_raise_leaves_the_total_a_lowering_stated_beside_it() {
        const CHUNK: i64 = 1 << 20;

        let ledger = Arc::new(Mutex::new(DeltaLedger::default()));
        let raising = Arc::new(Mutex::new(()));
        let server = Quota::new(2 * CHUNK as u64);

        for seq in 1..=2 {
            let server = Arc::clone(&server);
            apply_sequenced_delta(&ledger, &raising, seq, CHUNK, |total| server.state(total))
                .unwrap();
        }

        // Three more chunks never fit, even once one chunk is released.
        let raise = {
            let (ledger, raising, server) = (
                Arc::clone(&ledger),
                Arc::clone(&raising),
                Arc::clone(&server),
            );
            std::thread::spawn(move || {
                apply_sequenced_delta(&ledger, &raising, 3, 3 * CHUNK, |total| server.state(total))
            })
        };
        server.await_waiting();
        {
            let server = Arc::clone(&server);
            apply_sequenced_delta(&ledger, &raising, 4, -CHUNK, |total| server.state(total))
                .unwrap();
        }
        server.refuse();

        assert!(raise.join().unwrap().unwrap_err().is_quota());
        assert_eq!(lock(&ledger).committed_bytes(), CHUNK as u64);
        assert_eq!(server.booked(), CHUNK as u64);
    }

    /// The Storage Server may admit a raise before the lowering stated beside it arrives: the
    /// lowering's total, which leaves the raise out, then takes the raise's bytes away again.
    /// The raise states its total over the new balance before it returns, so its caller creates
    /// storage only for bytes the Storage Server holds for it.
    #[test]
    fn a_raise_admitted_before_a_lowering_arrives_is_stated_again() {
        let ledger = Mutex::new(DeltaLedger::default());
        let raising = Mutex::new(());
        let booked = AtomicU64::new(0);
        let mut statements = Vec::new();

        apply_sequenced_delta(&ledger, &raising, 1, 4096, |total| {
            booked.store(total, Ordering::Release);
            Ok(())
        })
        .unwrap();

        // While the raise of 1024 is in flight, already admitted, a lowering of 2048 is
        // committed and stated: the server's total drops to 2048, without the raise.
        apply_sequenced_delta(&ledger, &raising, 2, 1024, |total| {
            statements.push(total);
            booked.store(total, Ordering::Release);
            if statements.len() == 1 {
                let mut guard = lock(&ledger);
                guard.mark_applied(3);
                guard.net_bytes -= 2048;
                booked.store(2048, Ordering::Release);
            }
            Ok(())
        })
        .unwrap();

        assert_eq!(statements, vec![5120, 3072]);
        assert_eq!(lock(&ledger).committed_bytes(), 3072);
        assert_eq!(booked.load(Ordering::Acquire), 3072);
    }
}

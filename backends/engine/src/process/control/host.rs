//! Resident multi-epoch engine `Process` supervisor and per-epoch execution context.
//!
//! A single `hlse engine` OS process owns one pluggable hardware [`DeviceRuntime`] (resident
//! primary contexts, coarse physical [`platform::runtime::SlabPool`], and intra-process
//! [`platform::runtime::CopyEngine`]) and hosts one or more concurrent logical [`Epoch`]s
//! multiplexed over the daemon's `--host-control` Unix socketpair (`proto::process::ToHost` /
//! `proto::process::FromHost`).
//!
//! Invariants enforced here:
//! - `HostHello` is delivered over `--host-control` immediately before CUDA runtime initialization
//!   so the daemon knows the process is live without waiting on driver init.
//! - Every epoch runs in an isolated [`EpochContext`] binding its own [`ops::SourceScope`], serving
//!   [`platform::private::PrivateScope`], [`CancelSignal`], and [`DeviceRuntime`] reference across
//!   its control thread, job pools, rank startup threads, and schedulers.
//! - Active epochs and model signatures are keyed by `(deployment, epoch, engine_id)` so distinct
//!   launches never overwrite or prematurely erase one another's metadata.
//! - Non-last epoch exit drops only that epoch's state (returning its `SlabLease`s to `SlabPool`),
//!   and never shuts down or resets the shared [`DeviceRuntime`].
//! - Last active epoch exit sets `exiting = true`, refuses any racing `SpawnEpoch` with a
//!   non-empty error so the daemon falls back to spawning a fresh host, shuts down pooled
//!   resources, and calls `DeviceRuntime::reset_devices_on_exit` cleanly.
//! - Only a true sticky fault (`Input::Faulted`, `FaultKind::Device`, `Report::Stalled`,
//!   `FaultKind::Operations`, unexpected peer loss while active, sanitizer memory-tampering
//!   `poison_tampered_bytes > 0`, unhealthy `DeviceRuntime`, or failed epoch teardown leaving a
//!   wedged `Engine`) sends `EpochExited { sticky_fault: true }`, states shared memory for
//!   `/dev/shm/nccl-*` cleanup, and terminates the process immediately without waiting on
//!   potentially wedged device threads. Non-sticky failures (such as candidate sanitizer numerical
//!   refusal or start/promotion quota failures) close only that epoch cleanly so co-resident
//!   serving epochs stay live without interruption.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::os::fd::{AsRawFd as _, FromRawFd as _, IntoRawFd as _, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Sender};
use platform::DeviceId;
use platform::runtime::{DeviceKind, DeviceRuntime, RuntimeConfig};
use proto::config::EngineArgs;
use proto::process::{
    EpochExited, EpochSpawned, FromHost, HostHello, SpawnEpoch, ToHost, from_host, to_host,
};
use service::{Connection, lock};
use storage::runtime::GroupId;

use super::collective_lease::CollectiveLeaseClient;
use super::sanitizer_slot::SanitizerSlotRegistry;
use super::{Input, state_shared_memory};
use crate::executor::route::Route;
use crate::executor::upstream::SlotAsks;
use crate::storage::pool::local_copy::DeviceBufferRegistry;
use crate::storage::weights::WeightStore;
use platform::Background;

/// Serializes in-place remaps of weight mappings a colocated read-only borrower (an in-process
/// sanitizer) shares with a serving store against the borrower's own GPU submissions.
///
/// A borrower submits each GPU step under a [`LaunchPermit`]; a serving store remapping a shared
/// virtual address in place (`WeightStore::rebind`) holds a [`RemapPermit`] from before it
/// quiesces the borrower's streams until the address is mapped again. A remap admits no new
/// launch and waits for every launch already admitted to finish submitting, so no borrower kernel
/// is ever submitted against an unmapped address: kernels submitted before the remap are drained
/// by the borrower's stream-scope quiesce, and kernels submitted after it read the remapped
/// allocation (same address and length). Launches that were already committed across hosts still
/// run once the remap ends, so no peer host waits forever on a skipped collective.
///
/// Lock order is `RemapGate` before `driver_gate` for every taker: a remapper holds its permit while
/// `Storage::rebind` enters the driver gate, a single-rank launch takes its permit before entering
/// its `GroupHold`, and a multi-rank step takes one permit for the whole step before acquiring its
/// host-shared `GroupHold` (`sanitizer_slot::StepHold`), so no rank takes a permit while a gate is
/// held and no sibling rank of a launched collective waits on the gate.
#[derive(Default)]
pub(crate) struct RemapGate {
    state: Mutex<RemapState>,
    changed: Condvar,
}

#[derive(Default)]
struct RemapState {
    /// Borrower launches admitted and still submitting.
    launching: usize,
    /// Remaps in progress (several serving stores may remap concurrently on distinct devices).
    remapping: usize,
}

impl RemapGate {
    /// Admits one borrower GPU submission, waiting while any remap is in progress.
    pub(crate) fn launch(self: &Arc<Self>) -> LaunchPermit {
        let mut state = lock(&self.state);
        while state.remapping > 0 {
            state = service::wait(&self.changed, state);
        }
        state.launching += 1;
        LaunchPermit {
            gate: Arc::clone(self),
        }
    }

    /// Starts a remap: admits no further launch and waits until every admitted launch finished
    /// submitting. The remap lasts until the returned permit drops.
    pub(crate) fn remap(self: &Arc<Self>) -> RemapPermit {
        let mut state = lock(&self.state);
        state.remapping += 1;
        while state.launching > 0 {
            state = service::wait(&self.changed, state);
        }
        RemapPermit {
            gate: Arc::clone(self),
        }
    }
}

/// One admitted borrower GPU submission ([`RemapGate::launch`]); dropping it ends the submission.
pub(crate) struct LaunchPermit {
    gate: Arc<RemapGate>,
}

impl Drop for LaunchPermit {
    fn drop(&mut self) {
        let mut state = lock(&self.gate.state);
        state.launching -= 1;
        if state.launching == 0 {
            self.gate.changed.notify_all();
        }
    }
}

/// One in-progress remap ([`RemapGate::remap`]); dropping it admits launches again.
pub(crate) struct RemapPermit {
    gate: Arc<RemapGate>,
}

impl Drop for RemapPermit {
    fn drop(&mut self) {
        let mut state = lock(&self.gate.state);
        state.remapping -= 1;
        if state.remapping == 0 {
            self.gate.changed.notify_all();
        }
    }
}

/// Single event-driven cancellation primitive shared by an epoch's control loop, peer liveness,
/// rank startup, and host-group collectives.
///
/// Triggering sets the atomic flag, increments the non-blocking `eventfd` (delivering an immediate
/// level-triggered `POLLIN` wakeup to every `poll`/`wait_until` waiter), and notifies every
/// `Condvar` waiter.
static NEXT_CANCEL_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct CancelSignal {
    id: u64,
    cancelled: AtomicBool,
    wake_fd: Option<OwnedFd>,
    service_cancel: Option<(service::Cancel, service::Cancellation)>,
    state: Mutex<bool>,
    condvar: Condvar,
    listeners: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
    channel: OnceLock<crossbeam_channel::Receiver<()>>,
    /// The remap gate of the borrower this signal cancels; shared with every child signal, so a
    /// remap registered against any signal of the family waits for launches under any of them.
    remaps: Arc<RemapGate>,
}

impl std::fmt::Debug for CancelSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelSignal")
            .field("cancelled", &self.cancelled.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl Default for CancelSignal {
    fn default() -> Self {
        // SAFETY: `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)` is a valid Linux syscall; negative
        // return values leave `wake_fd` as `None` without panicking.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        let wake_fd = (fd >= 0).then(|| {
            // SAFETY: `fd` is a newly created valid file descriptor owned exclusively here.
            unsafe { OwnedFd::from_raw_fd(fd) }
        });
        Self {
            id: NEXT_CANCEL_ID.fetch_add(1, Ordering::Relaxed),
            cancelled: AtomicBool::new(false),
            wake_fd,
            service_cancel: service::Cancel::new().ok(),
            state: Mutex::new(false),
            condvar: Condvar::new(),
            listeners: Mutex::new(Vec::new()),
            channel: OnceLock::new(),
            remaps: Arc::default(),
        }
    }
}

impl CancelSignal {
    /// Creates a new [`CancelSignal`] backed by a non-blocking `eventfd`.
    ///
    /// # Errors
    ///
    /// Returns the OS error if `eventfd(2)` fails.
    pub(crate) fn new() -> std::io::Result<Self> {
        // SAFETY: `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)` is a valid Linux syscall.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd >= 0` is a newly created valid file descriptor owned exclusively here.
        let wake_fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let service_cancel = service::Cancel::new().ok();
        Ok(Self {
            id: NEXT_CANCEL_ID.fetch_add(1, Ordering::Relaxed),
            cancelled: AtomicBool::new(false),
            wake_fd: Some(wake_fd),
            service_cancel,
            state: Mutex::new(false),
            condvar: Condvar::new(),
            listeners: Mutex::new(Vec::new()),
            channel: OnceLock::new(),
            remaps: Arc::default(),
        })
    }

    /// Stable process-unique identifier for deduplicating long-lived listener registrations.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Number of currently queued cancellation listeners (test observability).
    #[cfg(test)]
    pub(crate) fn listener_count(&self) -> usize {
        lock(&self.listeners).len()
    }

    /// The remap gate shared by this signal's family ([`RemapGate`]).
    pub(crate) fn remap_gate(&self) -> &Arc<RemapGate> {
        &self.remaps
    }

    /// Registers a one-shot callback invoked immediately if already cancelled, or synchronously
    /// when [`Self::trigger`] fires (for waking `crossbeam_channel::select!` waiters or linking
    /// child cancellation tokens with zero polling).
    pub(crate) fn on_cancel(&self, callback: impl FnOnce() + Send + 'static) {
        let mut listeners = lock(&self.listeners);
        if self.cancelled.load(Ordering::Acquire) {
            drop(listeners);
            callback();
        } else {
            listeners.push(Box::new(callback));
        }
    }

    /// Creates a child [`CancelSignal`] automatically triggered whenever `self` triggers, sharing
    /// `self`'s [`RemapGate`].
    pub(crate) fn child(&self) -> Arc<Self> {
        let child = Arc::new(Self {
            remaps: Arc::clone(&self.remaps),
            ..Self::default()
        });
        let linked = Arc::clone(&child);
        self.on_cancel(move || linked.trigger());
        child
    }

    /// Disconnecting a single sender wakes every receiver, including later subscribers.
    /// Repeated scheduler waits therefore retain only one callback for the epoch.
    pub(crate) fn channel(&self) -> crossbeam_channel::Receiver<()> {
        self.channel
            .get_or_init(|| {
                let (tx, rx) = crossbeam_channel::bounded(0);
                self.on_cancel(move || drop(tx));
                rx
            })
            .clone()
    }

    /// Whether cancellation has been triggered.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Raw pollable `eventfd` descriptor that becomes level-triggered readable (`POLLIN`) once
    /// [`Self::trigger`] fires.
    pub(crate) fn wake_fd(&self) -> Option<RawFd> {
        self.wake_fd.as_ref().map(OwnedFd::as_raw_fd)
    }

    /// The `eventfd` of [`Self::wake_fd`], borrowed for a wait that also watches a socket
    /// (`service::Connection::wait_or`).
    pub(crate) fn wake(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.wake_fd.as_ref().map(std::os::fd::AsFd::as_fd)
    }

    /// Cloneable [`service::Cancellation`] handle linked to this signal, so `builder::Jobs` and
    /// `builder::child::Child` subprocesses cancel immediately when [`Self::trigger`] fires.
    pub(crate) fn cancellation(&self) -> Option<service::Cancellation> {
        self.service_cancel
            .as_ref()
            .map(|(_, cancellation)| cancellation.clone())
    }

    /// Triggers cancellation once, waking every `poll`/`wait_until`, `service::Cancellation`, and
    /// `Condvar` waiter.
    pub(crate) fn trigger(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            if let Some((cancel, _)) = &self.service_cancel {
                cancel.cancel();
            }
            if let Some(fd) = &self.wake_fd {
                let one: u64 = 1;
                // SAFETY: `fd` is a valid non-blocking eventfd owned by `self` and `&one` is an
                // initialized 8-byte counter increment as required by `eventfd(2)`.
                let _ = unsafe {
                    libc::write(
                        fd.as_raw_fd(),
                        std::ptr::from_ref(&one).cast::<libc::c_void>(),
                        std::mem::size_of::<u64>(),
                    )
                };
            }
            *lock(&self.state) = true;
            self.condvar.notify_all();
            let callbacks = std::mem::take(&mut *lock(&self.listeners));
            for callback in callbacks {
                callback();
            }
        }
    }

    /// Blocks the calling thread on the internal `Condvar` until [`Self::trigger`] fires.
    #[cfg(test)]
    pub(crate) fn wait(&self) {
        let state = lock(&self.state);
        drop(
            self.condvar
                .wait_while(state, |cancelled| !*cancelled)
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
    }
}

/// Unique identity of one hosted epoch instance inside [`Process`]: `(deployment, epoch, engine)`.
type EpochKey = (String, u64, u64);

/// Weights and KV-encoding identity of one epoch hosted inside [`Process`].
///
/// Cross-layout shared-prefix seeding (`scheduler::prefix_seed`) requires both the target and
/// predecessor epochs to match identically on weights (`model`, `base`, `lora_path`, `locks`,
/// `dtype`), KV storage element types (`kv_dtype`, `kv_dtypes`), and `prefix_caching == true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefixCompatibility {
    model: String,
    base: Option<String>,
    lora_path: Option<String>,
    locks: proto::checkpoint::Locks,
    dtype: proto::request::ModelDtype,
    kv_dtype: Option<proto::request::PrefixCacheDtype>,
    kv_dtypes:
        std::collections::BTreeMap<proto::config::ContextKind, proto::request::PrefixCacheDtype>,
    prefix_caching: bool,
}

impl PrefixCompatibility {
    pub(crate) fn of(config: &proto::config::EngineConfig) -> Self {
        Self {
            model: config.model.model.clone(),
            base: config.model.base.clone(),
            lora_path: config.model.lora_path.clone(),
            locks: config.model.locks.clone(),
            dtype: config.model.dtype,
            kv_dtype: config.kv_cache.dtype,
            kv_dtypes: config.kv_cache.dtypes.clone(),
            prefix_caching: config.kv_cache.prefix_caching,
        }
    }

    /// Whether two epochs share identical model weights and KV storage element types, so KV
    /// blocks produced by one epoch remain numerically valid in the other (independent of whether
    /// prefix caching is enabled).
    pub(crate) fn kv_compatible(&self, other: &Self) -> bool {
        self.model == other.model
            && self.base == other.base
            && self.lora_path == other.lora_path
            && self.locks == other.locks
            && self.dtype == other.dtype
            && self.kv_dtype == other.kv_dtype
            && self.kv_dtypes == other.kv_dtypes
    }

    pub(crate) fn compatible(&self, other: &Self) -> bool {
        self.prefix_caching && other.prefix_caching && self.kv_compatible(other)
    }
}

struct DispatchCounterGuard(Arc<(Mutex<usize>, Condvar)>);

impl Drop for DispatchCounterGuard {
    fn drop(&mut self) {
        let (counter, cv) = &*self.0;
        let mut count = lock(counter);
        *count = count.saturating_sub(1);
        if *count == 0 {
            cv.notify_all();
        }
    }
}

/// RAII lease returned alongside an upgraded serving [`Arc<Route>`] so [`ActiveEpochs::clear_route`]
/// waits until every brief synchronous `SanitizerSlot` fan-out finishes and drops its `Arc<Route>`
/// before `Engine::close` checks unique worker ownership (`Arc::into_inner`).
pub(crate) struct RouteDispatchLease {
    // Field declaration order guarantees `route` drops strictly BEFORE `_guard` decrements
    // `in_dispatch` and wakes `ActiveEpochs::clear_route`.
    route: Arc<Route>,
    _guard: DispatchCounterGuard,
}

impl RouteDispatchLease {
    pub(crate) fn route(&self) -> &Route {
        &self.route
    }
}

/// Serving route metadata published by a live epoch inside [`ActiveEpochs`].
///
/// Holds only a [`Weak`] reference to [`Route`] so [`ActiveEpochs`] never extends worker or route
/// teardown lifetimes.
struct ServingRouteInfo {
    route_id: u64,
    route: Weak<Route>,
    in_dispatch: Arc<(Mutex<usize>, Condvar)>,
    /// `None` on the scheduler node (whose `Route` drives both local workers and remote peers);
    /// on a peer host driven by `Upstream`, the engine number of the scheduler node's main
    /// process (`World::scheduler`). Each host of a multi-host engine numbers its own process,
    /// so the scheduler node's number is the one name every host of the engine shares
    /// ([`Self::engine`]).
    driven_by: Option<u64>,
    /// Local GPUs served by this epoch's workers on this host, mapped to their worker `GroupId`.
    local_devices: BTreeMap<DeviceId, GroupId>,
    /// Worker groups in this route that span remote peer hosts.
    remote_groups: BTreeSet<GroupId>,
    /// On a peer host, how a sanitizer of this process asks the epoch's scheduler node for a
    /// sanitizer slot on the route that drives these workers, once the peer link serves
    /// ([`ActiveEpochs::publish_slot_asks`]); `None` on the scheduler node.
    slot_asks: Option<Arc<SlotAsks>>,
}

/// Snapshot of live serving routes overlapping a set of sanitizer GPUs on this host.
#[derive(Default)]
pub(crate) struct ServingOverlapSnapshot {
    /// For each local sanitizer GPU overlapping at least one live serving epoch on this host, the
    /// exact set of local serving `route_id`s expected to fence that GPU.
    pub(crate) expected_routes: BTreeMap<DeviceId, BTreeSet<u64>>,
    /// `(epoch_key, group_id)` pairs of peer-driven (`!is_scheduler_node`) live serving epochs
    /// overlapping this host's sanitizer GPUs, shared across hosts so the scheduler node includes
    /// remote-only overlapping groups.
    pub(crate) peer_driven_groups: Vec<(EpochKey, GroupId)>,
    /// Local scheduler-node serving routes overlapping local sanitizer GPUs or any remote
    /// `extra_peer_groups`, paired with their sorted overlapping `GroupId`s and dispatch leases.
    pub(crate) scheduler_routes: Vec<(RouteDispatchLease, Vec<GroupId>)>,
    /// The epochs whose scheduler node this host is, overlapping or not: a sanitizer session
    /// that spans this host has it enqueue the slots of those epochs' peer-driven groups.
    pub(crate) scheduler_epochs: Vec<EpochKey>,
    /// For each peer-driven serving epoch overlapping local sanitizer GPUs, how to ask its
    /// scheduler node for a slot (`None` while the peer link does not serve yet).
    pub(crate) peer_asks: Vec<(EpochKey, Option<Arc<SlotAsks>>)>,
}

/// Outcome of asking a live serving predecessor epoch to voluntarily release strictly-unheld
/// (`past_running == 0 && past_unowned == 0 && pending_demand == 0`) KV tail segments so a
/// preparing successor can pre-map a leading step-page chunk without entering Storage Server
/// reclaim or request handover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdleTrimResult {
    /// Total device bytes released across trimmed regions (`0` when nothing was released).
    pub(crate) freed_bytes: u64,
    /// Whether live GPU room already covers every requested GPU deficit without trimming further
    /// (for example, after a sibling group's concurrent trim freed the same shared GPU).
    pub(crate) already_satisfied: bool,
}

/// Voluntary predecessor callback invoked by a preparing successor when a leading step-page chunk
/// does not fit in live unreclaimed GPU room. Holds only weak references to the predecessor's
/// `WeightBinding` and handover/reclaim state and is drained before route teardown or epoch exit.
pub(crate) type IdleTailTrimmer = Arc<
    dyn Fn(&platform::Background, &BTreeMap<[u8; 16], u64>) -> anyhow::Result<IdleTrimResult>
        + Send
        + Sync,
>;

/// Published voluntary idle-tail trimmer and active-call counter for a live serving epoch.
struct IdleTailTrimmerInfo {
    trimmer: IdleTailTrimmer,
    in_trim: Arc<(Mutex<usize>, Condvar)>,
}

struct ActiveEpochEntry {
    compatibility: PrefixCompatibility,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    serving_route: Option<ServingRouteInfo>,
    idle_tail_trimmer: Option<IdleTailTrimmerInfo>,
    weights: BTreeMap<DeviceId, Weak<WeightStore>>,
}

/// Process-owned table of live epochs hosted inside one [`Process`], binding each epoch's
/// [`PrefixCompatibility`] at spawn, its live serving [`WeightStore`]s and [`Route`] once started,
/// and its serving scheduler inboxes upon promotion, and removing entries automatically when epochs
/// exit.
#[derive(Default)]
pub(crate) struct ActiveEpochs {
    entries: Mutex<HashMap<EpochKey, ActiveEpochEntry>>,
}

impl ActiveEpochs {
    pub(crate) fn register(&self, key: EpochKey, compatibility: PrefixCompatibility) {
        lock(&self.entries).insert(
            key,
            ActiveEpochEntry {
                compatibility,
                schedulers: Vec::new(),
                serving_route: None,
                idle_tail_trimmer: None,
                weights: BTreeMap::new(),
            },
        );
    }

    pub(crate) fn publish_schedulers(
        &self,
        key: &EpochKey,
        schedulers: Vec<Sender<crate::scheduler::Message>>,
    ) {
        if let Some(entry) = lock(&self.entries).get_mut(key) {
            entry.schedulers = schedulers;
        }
    }

    /// Publishes `key`'s voluntary strictly-unheld KV tail trimmer once admission opens.
    pub(crate) fn publish_idle_tail_trimmer(&self, key: &EpochKey, trimmer: IdleTailTrimmer) {
        let previous = lock(&self.entries).get_mut(key).and_then(|entry| {
            entry.idle_tail_trimmer.replace(IdleTailTrimmerInfo {
                trimmer,
                in_trim: Arc::new((Mutex::new(0), Condvar::new())),
            })
        });
        if let Some(previous) = previous {
            Self::drain_idle_tail_trimmer(&previous);
        }
    }

    /// Clears `key`'s published voluntary idle-tail trimmer and waits until any in-flight call
    /// drops its temporary upgrades, guaranteeing zero leaked `Arc<WeightBinding>` references on
    /// drain or epoch exit.
    pub(crate) fn clear_idle_tail_trimmer(&self, key: &EpochKey) {
        let info = lock(&self.entries)
            .get_mut(key)
            .and_then(|entry| entry.idle_tail_trimmer.take());
        if let Some(info) = info {
            Self::drain_idle_tail_trimmer(&info);
        }
    }

    pub(crate) fn publish_weights(&self, key: &EpochKey, stores: &[(DeviceId, Arc<WeightStore>)]) {
        if let Some(entry) = lock(&self.entries).get_mut(key) {
            for (device, store) in stores {
                entry.weights.insert(*device, Arc::downgrade(store));
            }
        }
    }

    pub(crate) fn publish_route(
        &self,
        key: &EpochKey,
        route: &Arc<Route>,
        driven_by: Option<u64>,
        local_devices: BTreeMap<DeviceId, GroupId>,
        remote_groups: BTreeSet<GroupId>,
    ) {
        if let Some(entry) = lock(&self.entries).get_mut(key) {
            entry.serving_route = Some(ServingRouteInfo {
                route_id: route.id(),
                route: Arc::downgrade(route),
                in_dispatch: Arc::new((Mutex::new(0), Condvar::new())),
                driven_by,
                local_devices,
                remote_groups,
                slot_asks: None,
            });
        }
    }

    /// States how a sanitizer of this process asks the scheduler node of peer epoch `key` for
    /// sanitizer slots, once the epoch's peer link serves.
    pub(crate) fn publish_slot_asks(&self, key: &EpochKey, slot_asks: Arc<SlotAsks>) {
        if let Some(info) = lock(&self.entries)
            .get_mut(key)
            .and_then(|entry| entry.serving_route.as_mut())
        {
            info.slot_asks = Some(slot_asks);
        }
    }

    /// Clears `key`'s published serving route, waits until any in-progress synchronous
    /// `SanitizerSlot` dispatch drops its [`RouteDispatchLease`] (`< 50us`), drains any in-flight
    /// voluntary idle-tail trim, and returns its `route_id`.
    pub(crate) fn clear_route(&self, key: &EpochKey) -> Option<u64> {
        let (route, trimmer) = {
            let mut guard = lock(&self.entries);
            let entry = guard.get_mut(key)?;
            (entry.serving_route.take(), entry.idle_tail_trimmer.take())
        };
        if let Some(trimmer) = trimmer {
            Self::drain_idle_tail_trimmer(&trimmer);
        }
        let info = route?;
        Self::drain_route_dispatches(&info);
        Some(info.route_id)
    }

    /// Removes `key` from the table, waits until any active dispatch or idle-tail trim lease
    /// drops, and returns the `route_id` of any serving route still bound.
    pub(crate) fn remove(&self, key: &EpochKey) -> Option<u64> {
        let entry = lock(&self.entries).remove(key)?;
        if let Some(trimmer) = entry.idle_tail_trimmer {
            Self::drain_idle_tail_trimmer(&trimmer);
        }
        let info = entry.serving_route?;
        Self::drain_route_dispatches(&info);
        Some(info.route_id)
    }

    /// Waits until every in-flight voluntary idle-tail trim on `info` finishes and drops its
    /// temporary `WeightBinding` upgrade.
    fn drain_idle_tail_trimmer(info: &IdleTailTrimmerInfo) {
        let (counter, cv) = &*info.in_trim;
        let mut count = lock(counter);
        while *count > 0 {
            count = cv
                .wait(count)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Waits until no sanitizer of this process dispatches a slot on the unpublished route, and
    /// until no peer's ask for one is handled on it ([`Route::stop_peer_slot_asks`]).
    fn drain_route_dispatches(info: &ServingRouteInfo) {
        let (counter, cv) = &*info.in_dispatch;
        let mut count = lock(counter);
        while *count > 0 {
            count = cv
                .wait(count)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(count);

        if let Some(route) = info.route.upgrade() {
            route.stop_peer_slot_asks();
        }
    }

    /// Returns live serving [`WeightStore`]s currently mapped on `device` across all active epochs
    /// hosted in this process (newest epoch first) for zero-copy colocated sanitizer reuse.
    pub(crate) fn weight_stores_on(&self, device: DeviceId) -> Vec<Arc<WeightStore>> {
        let guard = lock(&self.entries);
        let mut by_epoch: BTreeMap<(u64, u64), Arc<WeightStore>> = BTreeMap::new();
        for ((_, epoch, engine), entry) in &*guard {
            if let Some(store) = entry.weights.get(&device).and_then(Weak::upgrade) {
                by_epoch.insert((*epoch, *engine), store);
            }
        }
        by_epoch.into_values().rev().collect()
    }

    /// Snapshots all live serving routes on this host overlapping `local_devices` or matching any
    /// `(epoch_key, group_id)` in `extra_peer_groups`.
    pub(crate) fn overlapping_routes(
        &self,
        local_devices: &[DeviceId],
        extra_peer_groups: &[(EpochKey, GroupId)],
    ) -> ServingOverlapSnapshot {
        let guard = lock(&self.entries);
        let mut snapshot = ServingOverlapSnapshot::default();
        let mut sorted_keys: Vec<&EpochKey> = guard.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let Some(entry) = guard.get(key) else {
                continue;
            };
            let Some(info) = &entry.serving_route else {
                continue;
            };
            let Some(route) = info.route.upgrade() else {
                continue;
            };
            // The serving engine as every one of its hosts names it. The hosts of a sanitizer
            // session exchange these names, so a name that held this host's own engine number
            // would match on no other host.
            let engine = info.engine(key);
            if info.driven_by.is_none() {
                snapshot.scheduler_epochs.push(engine.clone());
            }

            let mut matched_groups: BTreeSet<GroupId> = BTreeSet::new();
            for &device in local_devices {
                if let Some(&group_id) = info.local_devices.get(&device) {
                    snapshot
                        .expected_routes
                        .entry(device)
                        .or_default()
                        .insert(info.route_id);
                    matched_groups.insert(group_id);
                }
            }

            if info.driven_by.is_some() {
                if !matched_groups.is_empty() {
                    snapshot
                        .peer_asks
                        .push((engine.clone(), info.slot_asks.clone()));
                }
                for group_id in matched_groups {
                    snapshot.peer_driven_groups.push((engine.clone(), group_id));
                }
                continue;
            }

            // Include any group of this scheduler-node route that overlapped sanitizer GPUs on a
            // remote peer host (including remote-only groups with zero local GPUs on this host).
            for (peer_key, peer_group) in extra_peer_groups {
                if *peer_key == engine && info.remote_groups.contains(peer_group) {
                    matched_groups.insert(*peer_group);
                }
            }
            if !matched_groups.is_empty() {
                let (counter, _) = &*info.in_dispatch;
                *lock(counter) += 1;
                let lease = RouteDispatchLease {
                    route,
                    _guard: DispatchCounterGuard(Arc::clone(&info.in_dispatch)),
                };
                snapshot
                    .scheduler_routes
                    .push((lease, matched_groups.into_iter().collect()));
            }
        }

        snapshot
    }

    /// Returns all live serving predecessors for `target_key` that belong to the same deployment,
    /// carry a different epoch number, have published non-empty serving schedulers, and satisfy
    /// [`PrefixCompatibility::compatible`] with `target_key`.
    ///
    /// Aggregates all compatible DP replica engines that share the same `pred_epoch` into a
    /// single merged scheduler list (ordered deterministically by `pred_engine`), and orders the
    /// resulting `(pred_epoch, schedulers)` entries newest predecessor epoch first so cross-layout
    /// prefix seeding (`DP4/DP2 -> TP4`, etc.) pins from every replica of the latest serving
    /// predecessor epoch without dropping sibling DP replicas.
    pub(crate) fn compatible_predecessors(
        &self,
        target_key: &EpochKey,
    ) -> Vec<(u64, Vec<Sender<crate::scheduler::Message>>)> {
        let guard = lock(&self.entries);
        let Some(target) = guard.get(target_key) else {
            return Vec::new();
        };
        let (target_deployment, target_epoch, _) = target_key;
        let mut by_epoch: std::collections::BTreeMap<
            u64,
            std::collections::BTreeMap<u64, Vec<Sender<crate::scheduler::Message>>>,
        > = std::collections::BTreeMap::new();
        for ((deployment, pred_epoch, pred_engine), entry) in &*guard {
            if deployment != target_deployment
                || *pred_epoch == *target_epoch
                || entry.schedulers.is_empty()
                || !target.compatibility.compatible(&entry.compatibility)
            {
                continue;
            }
            by_epoch
                .entry(*pred_epoch)
                .or_default()
                .insert(*pred_engine, entry.schedulers.clone());
        }
        by_epoch
            .into_iter()
            .rev()
            .map(|(pred_epoch, engines)| {
                let schedulers = engines.into_values().flatten().collect();
                (pred_epoch, schedulers)
            })
            .collect()
    }

    /// Returns all live serving scheduler inboxes of the newest predecessor epoch for
    /// `target_key`'s deployment (regardless of weight or KV-dtype compatibility), aggregating
    /// sibling DP replica engines in deterministic `pred_engine` order.
    pub(crate) fn latest_predecessor_schedulers(
        &self,
        target_key: &EpochKey,
    ) -> Vec<Sender<crate::scheduler::Message>> {
        type EngineSchedulers =
            std::collections::BTreeMap<u64, Vec<Sender<crate::scheduler::Message>>>;
        let guard = lock(&self.entries);
        let (target_deployment, target_epoch, _) = target_key;
        let mut latest: Option<(u64, EngineSchedulers)> = None;
        for ((deployment, pred_epoch, pred_engine), entry) in &*guard {
            if deployment != target_deployment
                || *pred_epoch == *target_epoch
                || entry.schedulers.is_empty()
            {
                continue;
            }
            match &mut latest {
                Some((best_epoch, _)) if *pred_epoch < *best_epoch => {}
                Some((best_epoch, engines)) if *pred_epoch == *best_epoch => {
                    engines.insert(*pred_engine, entry.schedulers.clone());
                }
                _ => {
                    let mut engines = std::collections::BTreeMap::new();
                    engines.insert(*pred_engine, entry.schedulers.clone());
                    latest = Some((*pred_epoch, engines));
                }
            }
        }
        latest
            .map(|(_, engines)| engines.into_values().flatten().collect())
            .unwrap_or_default()
    }

    /// Asks all live serving engines of the newest strictly-older predecessor epoch
    /// (`pred_epoch < target_epoch`) for `target_key`'s deployment to voluntarily release
    /// strictly-unheld KV tail segments covering `needed_by_gpu`.
    ///
    /// Strict epoch ordering (`pred_epoch < target_epoch`) keeps structural lock acquisition
    /// acyclic (`newer_epoch -> older_epoch`), and each invocation holds an `in_trim` lease
    /// outside `self.entries` so drain/exit cleanly awaits completion before `Arc::into_inner`.
    pub(crate) fn trim_latest_predecessor_idle_tail(
        &self,
        target_key: &EpochKey,
        background: &platform::Background,
        needed_by_gpu: &BTreeMap<[u8; 16], u64>,
    ) -> anyhow::Result<IdleTrimResult> {
        if needed_by_gpu.is_empty() {
            return Ok(IdleTrimResult {
                freed_bytes: 0,
                already_satisfied: true,
            });
        }
        let leases: Vec<(IdleTailTrimmer, DispatchCounterGuard)> = {
            type EngineTrimmers =
                std::collections::BTreeMap<u64, (IdleTailTrimmer, Arc<(Mutex<usize>, Condvar)>)>;
            let guard = lock(&self.entries);
            let (target_deployment, target_epoch, _) = target_key;
            let mut latest: Option<(u64, EngineTrimmers)> = None;
            for ((deployment, pred_epoch, pred_engine), entry) in &*guard {
                if deployment != target_deployment || *pred_epoch >= *target_epoch {
                    continue;
                }
                let Some(info) = entry.idle_tail_trimmer.as_ref() else {
                    continue;
                };
                match &mut latest {
                    Some((best_epoch, _)) if *pred_epoch < *best_epoch => {}
                    Some((best_epoch, engines)) if *pred_epoch == *best_epoch => {
                        engines.insert(
                            *pred_engine,
                            (Arc::clone(&info.trimmer), Arc::clone(&info.in_trim)),
                        );
                    }
                    _ => {
                        let mut engines = std::collections::BTreeMap::new();
                        engines.insert(
                            *pred_engine,
                            (Arc::clone(&info.trimmer), Arc::clone(&info.in_trim)),
                        );
                        latest = Some((*pred_epoch, engines));
                    }
                }
            }
            latest
                .map(|(_, engines)| {
                    engines
                        .into_values()
                        .map(|(trimmer, in_trim)| {
                            *lock(&in_trim.0) += 1;
                            (trimmer, DispatchCounterGuard(in_trim))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

        if leases.is_empty() {
            return Ok(IdleTrimResult::default());
        }
        let mut total_freed = 0u64;
        let mut any_satisfied = false;
        for (trimmer, _lease) in leases {
            let outcome = trimmer(background, needed_by_gpu)?;
            total_freed = total_freed.saturating_add(outcome.freed_bytes);
            any_satisfied |= outcome.already_satisfied;
        }
        Ok(IdleTrimResult {
            freed_bytes: total_freed,
            already_satisfied: any_satisfied,
        })
    }

    /// Counts how many live in-process engine instances are registered for `target_key`'s
    /// `(deployment, epoch)` (at least `1`). Multi-DP deployments host one engine per DP replica
    /// under the same `(deployment, epoch)`, so dividing deployment-wide predecessor concurrency by
    /// this count avoids over-sizing each replica's pre-mapped step-page chunks.
    pub(crate) fn target_epoch_engines(&self, target_key: &EpochKey) -> usize {
        let guard = lock(&self.entries);
        let (target_deployment, target_epoch, _) = target_key;
        guard
            .keys()
            .filter(|(deployment, epoch, _)| {
                deployment == target_deployment && *epoch == *target_epoch
            })
            .count()
            .max(1)
    }

    /// Whether running-request KV pre-copy (`precopy_beside`) is numerically valid against the
    /// live in-process predecessor epochs of `target_key`'s deployment.
    ///
    /// Returns `true` if no in-process predecessor epoch exists for this deployment (e.g. a
    /// cross-process predecessor whose compatibility is decided by the buffer pool's weight-rooted
    /// block keys) or if at least one live in-process predecessor satisfies
    /// [`PrefixCompatibility::kv_compatible`]. Returns `false` when live in-process predecessor(s)
    /// exist for the deployment and none match on weights and KV storage element types (such as a
    /// model-file update loading different weights).
    pub(crate) fn predecessor_kv_compatible(&self, target_key: &EpochKey) -> bool {
        let guard = lock(&self.entries);
        let Some(target) = guard.get(target_key) else {
            return true;
        };
        let (target_deployment, target_epoch, _) = target_key;
        let mut saw_predecessor = false;
        for ((deployment, pred_epoch, _), entry) in &*guard {
            if deployment != target_deployment || *pred_epoch == *target_epoch {
                continue;
            }
            saw_predecessor = true;
            if target.compatibility.kv_compatible(&entry.compatibility) {
                return true;
            }
        }
        !saw_predecessor
    }
}

thread_local! {
    /// Per-thread epoch execution context inherited explicitly across every thread spawned for an
    /// epoch (`JobQueue`, rank loaders, schedulers).
    static CURRENT_CONTEXT: RefCell<EpochContext> = RefCell::new(EpochContext::default());
}

/// Cloneable thread-local execution context propagated from an epoch's control thread into every
/// worker, loader, scheduler, and job-pool thread belonging to that epoch.
#[derive(Clone, Default)]
pub(crate) struct EpochContext {
    pub(crate) source_scope: Option<ops::SourceScope>,
    pub(crate) stream_scope: Option<platform::StreamScope>,
    pub(crate) private_scope: Option<platform::private::PrivateScope>,
    pub(crate) runtime: Option<Arc<dyn DeviceRuntime>>,
    pub(crate) device_buffers: Option<Arc<DeviceBufferRegistry>>,
    pub(crate) host_parts: Option<Arc<crate::storage::pool::host_pages::HostParts>>,
    pub(crate) active_epochs: Option<Arc<ActiveEpochs>>,
    pub(crate) sanitizer_slots: Option<Arc<SanitizerSlotRegistry>>,
    pub(crate) collective_lease: Option<Arc<CollectiveLeaseClient>>,
    pub(crate) host_name: Option<String>,
    pub(crate) epoch_key: Option<EpochKey>,
    pub(crate) cancel: Option<Arc<CancelSignal>>,
    /// The scope of an epoch that prepares beside a serving predecessor in this process: the
    /// driver calls of its threads enter in the slack of the predecessor's online steps
    /// ([`platform::step_slack`]) until the epoch serves ([`platform::step_slack::StepSlack::stop`]).
    pub(crate) step_slack: Option<platform::step_slack::StepSlack>,
    /// Epoch-scoped strong references to opened [`weights::Checkpoint`] handles so sequential
    /// loads inside one epoch share mmaps/FDs via the weak checkpoint table and drop them
    /// automatically when the epoch exits.
    checkpoints: Option<Arc<Mutex<Vec<Arc<weights::Checkpoint>>>>>,
    /// The accounting guards of this epoch's ranks ([`crate::storage::client::AccountingGuard`]),
    /// which the epoch's thread retires with its capability once the epoch ended
    /// ([`Self::retire_accounting`]): a guard's retirement waits for the release thread and
    /// settles its device's measurement window, which no `Drop` may do.
    accounting: Option<Arc<Mutex<Vec<Arc<crate::storage::client::AccountingGuard>>>>>,
}

/// RAII guard that retires all [`AccountingGuard`](crate::storage::client::AccountingGuard)s
/// collected in its [`EpochContext`] when dropped, ensuring rank accounting registrations are
/// flushed and zeroed on every exit path (including startup cancellation, early `?` unwind, and
/// panics) while the context's scopes remain entered.
pub(crate) struct AccountingRetirement<'a> {
    context: &'a EpochContext,
    background: &'a platform::Background,
}

impl Drop for AccountingRetirement<'_> {
    fn drop(&mut self) {
        self.context.retire_accounting(self.background);
    }
}

/// RAII guard restoring the calling thread's previous [`EpochContext`], [`ops::SourceScope`],
/// [`platform::StreamScope`], and [`platform::private::PrivateScope`] on drop.
pub(crate) struct ContextGuard {
    previous: EpochContext,
    _source: Option<ops::ScopeGuard>,
    _stream: Option<platform::StreamScopeGuard>,
    _private: Option<platform::private::PrivateScopeGuard>,
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        let previous = std::mem::take(&mut self.previous);
        CURRENT_CONTEXT.with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }
}

impl ServingRouteInfo {
    /// The serving engine of the route published under `key`, as every host of the engine
    /// names it: the deployment, the epoch, and the engine number of its scheduler node's
    /// process, which is this process's own on the scheduler node.
    fn engine(&self, key: &EpochKey) -> EpochKey {
        (key.0.clone(), key.1, self.driven_by.unwrap_or(key.2))
    }
}

impl EpochContext {
    /// Captures the calling thread's active execution context (inheriting `ops::current_scope()`
    /// and `platform::current_stream_scope()` when unset on the context itself).
    pub(crate) fn current() -> Self {
        let mut ctx = CURRENT_CONTEXT.with(|cell| cell.borrow().clone());
        if ctx.source_scope.is_none() {
            ctx.source_scope = ops::current_scope();
        }
        if ctx.stream_scope.is_none() {
            ctx.stream_scope = platform::current_stream_scope();
        }
        if ctx.private_scope.is_none() {
            ctx.private_scope = platform::private::current_scope();
        }
        ctx
    }

    /// Returns the process-wide shared [`HostParts`] registry when running inside a hosted
    /// [`Process`], or a fresh standalone registry in isolated unit tests.
    pub(crate) fn shared_host_parts(&self) -> Arc<crate::storage::pool::host_pages::HostParts> {
        self.host_parts
            .clone()
            .unwrap_or_else(|| Arc::new(crate::storage::pool::host_pages::HostParts::default()))
    }

    /// Builds an explicit [`crate::storage::client::StorageContext`] from this epoch context so
    /// storage constructors receive host runtime, device buffer registry, and cancellation handles
    /// directly without consulting thread-local state.
    pub(crate) fn storage_context(&self) -> crate::storage::client::StorageContext {
        crate::storage::client::StorageContext::new(
            self.runtime.clone(),
            self.device_buffers.clone(),
            self.cancel.clone(),
        )
    }

    /// Initializes a fresh epoch-owned checkpoint retention slot and accounting retirement scope
    /// on this context so opened checkpoints remain live for the duration of the epoch and drop
    /// automatically on exit.
    pub(crate) fn with_checkpoint_scope(mut self) -> Self {
        self.checkpoints = Some(Arc::new(Mutex::new(Vec::new())));
        self.with_accounting_scope()
    }

    /// Initializes a fresh accounting retirement scope on this context, detached from any
    /// enclosing epoch's accounting scope so independent lifecycles (such as in-process sanitizer
    /// workers and standalone `control::serve` runs) own and retire their own rank
    /// [`AccountingGuard`](crate::storage::client::AccountingGuard)s.
    pub(crate) fn with_accounting_scope(mut self) -> Self {
        self.accounting = Some(Arc::new(Mutex::new(Vec::new())));
        self
    }

    /// Keeps `guard`, the accounting guard of one of this scope's ranks, for the owning epoch or
    /// sanitizer worker thread to retire once every rank's storage was released.
    ///
    /// Returns `true` when an enclosing accounting scope took ownership of `guard`, or `false`
    /// outside an accounting scope so the caller retires `guard` itself.
    pub(crate) fn keep_accounting(guard: &Arc<crate::storage::client::AccountingGuard>) -> bool {
        CURRENT_CONTEXT.with(|cell| {
            if let Some(kept) = &cell.borrow().accounting {
                lock(kept).push(Arc::clone(guard));
                true
            } else {
                false
            }
        })
    }

    /// Returns an RAII guard that calls [`Self::retire_accounting`] with `background` on drop.
    pub(crate) fn retire_accounting_on_drop<'a>(
        &'a self,
        background: &'a platform::Background,
    ) -> AccountingRetirement<'a> {
        AccountingRetirement {
            context: self,
            background,
        }
    }

    /// Retires the accounting guards this scope's ranks registered, once everything that books
    /// device storage under them (the ranks' communicators, weights and pools) was released:
    /// each retirement waits for the release thread, then settles its device's window.
    pub(crate) fn retire_accounting(&self, background: &platform::Background) {
        let kept = self
            .accounting
            .as_ref()
            .map(|kept| std::mem::take(&mut *lock(kept)))
            .unwrap_or_default();
        for guard in kept {
            guard.retire(background);
        }
    }

    /// Retains `checkpoint` for the lifetime of the active epoch (deduplicated by pointer
    /// identity); outside an epoch context this is a no-op so standalone opens drop immediately.
    pub(crate) fn retain_checkpoint(checkpoint: &Arc<weights::Checkpoint>) {
        CURRENT_CONTEXT.with(|cell| {
            let borrowed = cell.borrow();
            let Some(retained) = &borrowed.checkpoints else {
                return;
            };
            let mut guard = lock(retained);
            if !guard
                .iter()
                .any(|existing| Arc::ptr_eq(existing, checkpoint))
            {
                guard.push(Arc::clone(checkpoint));
            }
        });
    }

    /// Enters this context on the calling thread until the returned guard is dropped.
    pub(crate) fn enter(&self) -> ContextGuard {
        let source_guard = self.source_scope.as_ref().map(ops::SourceScope::enter);
        let stream_guard = self.stream_scope.as_ref().map(platform::StreamScope::enter);
        let private_guard = self
            .private_scope
            .as_ref()
            .map(platform::private::PrivateScope::enter);
        let previous = CURRENT_CONTEXT.with(|cell| cell.replace(self.clone()));
        ContextGuard {
            previous,
            _source: source_guard,
            _stream: stream_guard,
            _private: private_guard,
        }
    }

    /// When the driver calls of this epoch's background threads enter the driver's gate: in the
    /// slack of the serving predecessor's online steps while the epoch prepares beside it, at
    /// once otherwise ([`platform::Admission`]).
    pub(crate) fn admission(&self) -> platform::Admission {
        match &self.step_slack {
            Some(slack) => platform::Admission::Slack(slack.clone()),
            None => platform::Admission::Immediate,
        }
    }

    /// Spawns `work` inside `scope` with a capability of its own, whose driver calls enter the
    /// gate as `admission` states (the epoch's own is [`Self::admission`]), while inheriting this
    /// [`EpochContext`]: the thread of a loader, a rank's opening or any other background work of
    /// the epoch, which maps, registers and waits for devices.
    pub(crate) fn spawn_background_scoped<'scope, 'env, F, T>(
        &self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        admission: platform::Admission,
        work: F,
    ) -> std::thread::ScopedJoinHandle<'scope, T>
    where
        F: FnOnce(&platform::Background) -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let ctx = self.clone();
        // A capability exists only on a thread the platform starts for it: the scoped thread
        // waits for that one, which runs the work inside this context.
        scope.spawn(move || {
            platform::background::run(admission, move |background| {
                let _guard = ctx.enter();
                work(background)
            })
        })
    }

    /// Spawns `work` inside `scope` while inheriting this [`EpochContext`] (including its
    /// [`ops::SourceScope`], [`DeviceRuntime`], [`CancelSignal`], and [`DeviceBufferRegistry`]).
    pub(crate) fn spawn_scoped<'scope, 'env, F, T>(
        &self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        work: F,
    ) -> std::thread::ScopedJoinHandle<'scope, T>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let ctx = self.clone();
        scope.spawn(move || {
            let _guard = ctx.enter();
            work()
        })
    }

    /// Spawns named `work` inside `scope` while inheriting this [`EpochContext`].
    pub(crate) fn spawn_scoped_named<'scope, 'env, F, T>(
        &self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        name: String,
        work: F,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, T>>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        let ctx = self.clone();
        std::thread::Builder::new()
            .name(name)
            .spawn_scoped(scope, move || {
                let _guard = ctx.enter();
                work()
            })
    }
}

/// Returns the resident [`Process`]'s shared [`SanitizerSlotRegistry`] bound to the calling
/// thread's [`EpochContext`], if any.
pub(crate) fn current_sanitizer_slots() -> Option<Arc<SanitizerSlotRegistry>> {
    CURRENT_CONTEXT.with(|cell| cell.borrow().sanitizer_slots.clone())
}

/// Returns the calling epoch's cluster-wide GPU [`CollectiveLeaseClient`], if active.
pub(crate) fn current_collective_lease() -> Option<Arc<CollectiveLeaseClient>> {
    CURRENT_CONTEXT.with(|cell| cell.borrow().collective_lease.clone())
}

/// Returns the canonical host name of the calling engine process, if bound.
pub(crate) fn current_host_name() -> Option<String> {
    CURRENT_CONTEXT.with(|cell| cell.borrow().host_name.clone())
}

/// Publishes the calling epoch's serving [`WeightStore`]s into [`ActiveEpochs`] once loaded so
/// colocated in-process sanitizers reuse existing read-only device mappings with zero IPC or
/// `cuMemSetAccess`.
pub(crate) fn publish_serving_weights(stores: &[(DeviceId, Arc<WeightStore>)]) {
    if stores.is_empty() {
        return;
    }
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) {
            active.publish_weights(key, stores);
        }
    });
}

/// Returns live serving [`WeightStore`]s currently mapped on `device` inside this process (newest
/// epoch first).
pub(crate) fn serving_weight_stores(device: DeviceId) -> Vec<Arc<WeightStore>> {
    CURRENT_CONTEXT.with(|cell| {
        cell.borrow()
            .active_epochs
            .as_ref()
            .map_or_else(Vec::new, |active| active.weight_stores_on(device))
    })
}

/// Publishes the calling epoch's live serving [`Route`] and local/remote group topology into
/// [`ActiveEpochs`] so colocated multi-GPU sanitizers fence collectives through `Route`.
pub(crate) fn publish_serving_route(
    route: &Arc<Route>,
    driven_by: Option<u64>,
    local_devices: BTreeMap<DeviceId, GroupId>,
    remote_groups: BTreeSet<GroupId>,
) {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) {
            active.publish_route(key, route, driven_by, local_devices, remote_groups);
        }
    });
}

/// States how a sanitizer of this process asks the calling peer epoch's scheduler node for
/// sanitizer slots on the route that drives the epoch's ranks here ([`SlotAsks`]).
pub(crate) fn publish_slot_asks(slot_asks: Arc<SlotAsks>) {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) {
            active.publish_slot_asks(key, slot_asks);
        }
    });
}

/// Removes the calling epoch's serving [`Route`] from [`ActiveEpochs`] and notifies the process
/// [`SanitizerSlotRegistry`] so any already-committed sanitizer slot on its devices hands off to
/// direct execution immediately.
pub(crate) fn clear_serving_route() {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key)
            && let Some(route_id) = active.clear_route(key)
            && let Some(slots) = &ctx.sanitizer_slots
        {
            slots.note_serving_route_closed(route_id);
        }
    });
}

/// Snapshots live serving routes overlapping `local_devices` or `extra_peer_groups` in this
/// process's [`ActiveEpochs`] table.
pub(crate) fn overlapping_serving_routes(
    local_devices: &[DeviceId],
    extra_peer_groups: &[(EpochKey, GroupId)],
) -> ServingOverlapSnapshot {
    CURRENT_CONTEXT.with(|cell| {
        cell.borrow()
            .active_epochs
            .as_ref()
            .map_or_else(ServingOverlapSnapshot::default, |active| {
                active.overlapping_routes(local_devices, extra_peer_groups)
            })
    })
}

/// Returns the active [`CancelSignal`] bound to the calling thread's [`EpochContext`], if any.
pub(crate) fn current_cancel() -> Option<Arc<CancelSignal>> {
    CURRENT_CONTEXT.with(|cell| cell.borrow().cancel.clone())
}

/// Publishes the calling epoch's serving scheduler inboxes into its owning [`Process`]'s
/// [`ActiveEpochs`] table once admission opens (`epoch::promote`).
pub(crate) fn publish_serving_schedulers(schedulers: &[Sender<crate::scheduler::Message>]) {
    if schedulers.is_empty() {
        return;
    }
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) {
            active.publish_schedulers(key, schedulers.to_vec());
        }
    });
}

/// Publishes the calling serving epoch's voluntary strictly-unheld KV tail trimmer into its
/// owning [`Process`]'s [`ActiveEpochs`] table once admission opens.
pub(crate) fn publish_idle_tail_trimmer(trimmer: IdleTailTrimmer) {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) {
            active.publish_idle_tail_trimmer(key, trimmer);
        }
    });
}

/// Clears the calling epoch's published voluntary idle-tail trimmer and drains any in-flight call
/// (called at drain start and before teardown).
pub(crate) fn clear_idle_tail_trimmer() {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        if let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) {
            active.clear_idle_tail_trimmer(key);
        }
    });
}

/// Asks live serving engines of the newest strictly-older in-process predecessor epoch for the
/// calling epoch's deployment to voluntarily release strictly-unheld KV tail segments covering
/// `needed_by_gpu`.
pub(crate) fn trim_latest_predecessor_idle_tail(
    background: &platform::Background,
    needed_by_gpu: &BTreeMap<[u8; 16], u64>,
) -> anyhow::Result<IdleTrimResult> {
    let target = CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        match (&ctx.active_epochs, &ctx.epoch_key) {
            (Some(active), Some(key)) => Some((Arc::clone(active), key.clone())),
            _ => None,
        }
    });
    let Some((active, key)) = target else {
        return Ok(IdleTrimResult::default());
    };
    active.trim_latest_predecessor_idle_tail(&key, background, needed_by_gpu)
}

/// Returns compatible live serving predecessor schedulers for the calling epoch from its owning
/// [`Process`]'s [`ActiveEpochs`] table, ordered newest predecessor epoch first.
pub(crate) fn compatible_predecessor_schedulers()
-> Vec<(u64, Vec<Sender<crate::scheduler::Message>>)> {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) else {
            return Vec::new();
        };
        active.compatible_predecessors(key)
    })
}

/// Returns all live serving scheduler inboxes of the newest in-process predecessor epoch for the
/// calling epoch's deployment (regardless of weight or KV-dtype compatibility).
pub(crate) fn latest_predecessor_schedulers() -> Vec<Sender<crate::scheduler::Message>> {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) else {
            return Vec::new();
        };
        active.latest_predecessor_schedulers(key)
    })
}

/// Counts how many live in-process engine instances are registered for the calling epoch's
/// `(deployment, epoch)` (at least `1`).
pub(crate) fn target_epoch_engines() -> usize {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) else {
            return 1;
        };
        active.target_epoch_engines(key)
    })
}

/// Whether live in-process predecessor epochs for the calling epoch's deployment have compatible
/// model weights and KV storage element types for running-request pre-copy (`precopy_beside`).
pub(crate) fn predecessor_kv_compatible() -> bool {
    CURRENT_CONTEXT.with(|cell| {
        let ctx = cell.borrow();
        let (Some(active), Some(key)) = (&ctx.active_epochs, &ctx.epoch_key) else {
            return true;
        };
        active.predecessor_kv_compatible(key)
    })
}

/// Returns `true` when the calling thread belongs to an epoch whose orderly shutdown
/// (`StopEpoch`, `SIGTERM`, or `Shutdown`) has begun.
pub(crate) fn epoch_shutting_down() -> bool {
    CURRENT_CONTEXT.with(|cell| {
        cell.borrow()
            .cancel
            .as_deref()
            .is_some_and(CancelSignal::is_cancelled)
    })
}

/// Unpacked payload delivered for one logical epoch (either the initial `--launch` epoch or a
/// subsequent `ToHost::SpawnEpoch` frame).
pub(crate) struct SpawnPayload {
    pub(crate) launch: EngineArgs,
    pub(crate) req_conn: Option<Connection>,
    pub(crate) proc_conn: Option<Connection>,
    /// Reserved world TCP listener fds (`[channel, store]`) kept owned until validation passes.
    inherited_world: Vec<OwnedFd>,
}

impl SpawnPayload {
    /// Creates a payload for the initial `--launch` epoch (whose world listeners, if any, were
    /// already inherited via `launch.world.inherited` by the daemon).
    pub(crate) fn initial(launch: EngineArgs) -> Self {
        Self {
            launch,
            req_conn: None,
            proc_conn: None,
            inherited_world: Vec::new(),
        }
    }

    /// Commits any attached `SCM_RIGHTS` world listener fds into `launch.world.inherited` right
    /// before launching the epoch thread so validation failures never leak descriptors.
    pub(crate) fn into_parts(mut self) -> (EngineArgs, Option<Connection>, Option<Connection>) {
        if self.inherited_world.len() == 2
            && let Some(world) = self.launch.world.as_mut()
        {
            let mut fds = self.inherited_world.into_iter();
            if let (Some(channel), Some(store)) = (fds.next(), fds.next()) {
                world.inherited = Some(proto::config::Sockets {
                    channel: channel.into_raw_fd(),
                    store: store.into_raw_fd(),
                });
            }
        }
        (self.launch, self.req_conn, self.proc_conn)
    }
}

/// Running handle for one active epoch tracked by [`Process`].
pub(crate) struct Epoch {
    pub(crate) inbox: Sender<Input>,
    /// Shared event-driven cancellation primitive triggered synchronously before queuing
    /// [`Input::Terminate`] so peer liveness suppresses spurious disconnects and in-flight host
    /// collectives unwind immediately via `eventfd`.
    pub(crate) cancel: Arc<CancelSignal>,
    pub(crate) thread: JoinHandle<()>,
}

/// Terminal notification delivered by an epoch thread when its control loop finishes.
pub(crate) struct EpochExit {
    pub(crate) deployment: String,
    pub(crate) engine: u64,
    pub(crate) epoch: u64,
    pub(crate) code: i32,
    pub(crate) reason: String,
    pub(crate) sticky_fault: bool,
    /// Started `Engine` kept alive (never dropped on a sticky fault) until the process exits via
    /// `_exit(1)` so wedged worker/device threads are never joined during fault teardown.
    pub(crate) wedged_engine: Option<Box<super::Engine>>,
}

/// Failure outcome returned by [`Process::run_with_runtime`].
pub(crate) struct ProcessFault {
    pub(crate) reason: String,
    pub(crate) sticky_fault: bool,
    pub(crate) _wedged_engine: Option<Box<super::Engine>>,
}

impl std::fmt::Debug for ProcessFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProcessFault")
            .field("reason", &self.reason)
            .field("sticky_fault", &self.sticky_fault)
            .field("has_wedged_engine", &self._wedged_engine.is_some())
            .finish()
    }
}

enum ProcessEvent {
    Control(ToHost, Vec<OwnedFd>),
    ControlClosed,
    EpochExited(EpochExit),
    Terminate,
}

/// Maps the engine's configured [`proto::config::DeviceKind`] onto Layer 1's pluggable
/// [`platform::runtime::DeviceKind`].
fn runtime_device_kind(launch: &EngineArgs) -> DeviceKind {
    match launch.engine_config.device.device {
        proto::config::DeviceKind::Cuda => DeviceKind::Cuda,
        proto::config::DeviceKind::Cpu => DeviceKind::Cpu,
        proto::config::DeviceKind::Meta => DeviceKind::Meta,
    }
}

/// Resolves the non-empty CUDA device list for `launch`: uses `launch.devices` when stated, or
/// enumerates every CUDA device visible to this process (`0..DeviceId::count()`) so a CUDA host
/// runtime never opens with an empty device list.
fn resolve_host_devices(kind: DeviceKind, launch: &EngineArgs) -> Result<Vec<DeviceId>> {
    let devices: Vec<DeviceId> = launch
        .devices
        .iter()
        .filter_map(|&ordinal| i32::try_from(ordinal).ok())
        .map(DeviceId)
        .collect();
    if !devices.is_empty() || kind != DeviceKind::Cuda {
        return Ok(devices);
    }
    let count = DeviceId::count().context("querying visible CUDA device count")?;
    if count <= 0 {
        bail!("opening Cuda DeviceRuntime requires at least one visible CUDA device");
    }
    Ok((0..count).map(DeviceId).collect())
}

/// Opens the hardware [`DeviceRuntime`] for `launch`.
///
/// On CUDA, if eager primary-context retention hits OOM because a predecessor process currently
/// fills the GPU before Storage Server reclaim has run, opens a deferred `CudaRuntime` carrying
/// the exact same non-empty device list (never an empty `RuntimeConfig::default()`) so
/// `load_ranks` Step 1 can reclaim via `MeasuredWindow` while symmetric P2P access is enabled
/// across every configured device as contexts are retained.
pub(crate) fn open_host_runtime(
    background: &Background,
    launch: &EngineArgs,
) -> Result<Arc<dyn DeviceRuntime>> {
    let kind = runtime_device_kind(launch);
    let devices = resolve_host_devices(kind, launch)?;
    let config = RuntimeConfig {
        devices,
        slab_bytes: None,
        preallocate_bytes: Vec::new(),
    };
    match platform::runtime::open_runtime(background, kind, &config) {
        Ok(runtime) => Ok(runtime),
        Err(error) if kind == DeviceKind::Cuda && error.is_out_of_memory() => {
            tracing::info!(
                %error,
                devices = ?config.devices,
                "resident CudaRuntime context preload hit OOM; opening deferred CudaRuntime \
                 preserving all devices so rank startup reclaim retry can free room and enable P2P"
            );
            platform::runtime::open_runtime_deferred(background, kind, &config)
                .context("opening deferred CudaRuntime")
        }
        Err(error) => Err(error).with_context(|| format!("opening {kind} DeviceRuntime")),
    }
}

/// Parses a `ToHost::SpawnEpoch` frame and its attached `SCM_RIGHTS` file descriptors into a
/// validated [`SpawnPayload`].
fn parse_spawn_epoch(req: SpawnEpoch, fds: Vec<OwnedFd>) -> Result<SpawnPayload> {
    let mut fds = fds.into_iter();
    let launch: EngineArgs = if req.launch.is_empty() {
        let memfd = fds.next().context(
            "SpawnEpoch carried neither inline launch bytes nor an attached SCM_RIGHTS memfd",
        )?;
        let mut file = std::fs::File::from(memfd);
        file.seek(SeekFrom::Start(0))
            .context("rewinding SpawnEpoch launch memfd")?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .context("reading SpawnEpoch launch memfd")?;
        serde_json::from_slice(&bytes).context("decoding SpawnEpoch launch JSON from memfd")?
    } else {
        serde_json::from_slice(&req.launch)
            .context("decoding SpawnEpoch inline launch JSON payload")?
    };

    if req.engine != 0 && launch.engine != req.engine {
        bail!(
            "SpawnEpoch engine id {} disagrees with launch.engine {}",
            req.engine,
            launch.engine
        );
    }

    let inherited_count = req.inherited_count as usize;
    if inherited_count != 0 && inherited_count != 2 {
        bail!(
            "SpawnEpoch inherited_count must be 0 or 2 reserved world sockets, got {inherited_count}"
        );
    }
    if inherited_count == 2 && launch.world.is_none() {
        bail!("SpawnEpoch attached 2 world listener descriptors for a single-host launch");
    }

    let mut inherited_world = Vec::with_capacity(inherited_count);
    for idx in 0..inherited_count {
        let fd = fds.next().with_context(|| {
            format!(
                "SpawnEpoch declared {inherited_count} inherited world sockets but lacked fd {idx}"
            )
        })?;
        inherited_world.push(fd);
    }

    let req_conn = if req.has_req_fd {
        let fd = fds
            .next()
            .context("SpawnEpoch set has_req_fd=true without attaching a request socket fd")?;
        let conn = Connection::new(UnixStream::from(fd))
            .context("wrapping SpawnEpoch pre-connected request socket")?;
        Some(conn)
    } else {
        None
    };

    let proc_conn = if req.has_proc_fd {
        let fd = fds
            .next()
            .context("SpawnEpoch set has_proc_fd=true without attaching a process socket fd")?;
        let conn = Connection::new(UnixStream::from(fd))
            .context("wrapping SpawnEpoch pre-connected process socket")?;
        Some(conn)
    } else {
        None
    };

    if fds.next().is_some() {
        bail!("SpawnEpoch attached unexpected trailing SCM_RIGHTS descriptors");
    }

    Ok(SpawnPayload {
        launch,
        req_conn,
        proc_conn,
        inherited_world,
    })
}

/// Sends a [`FromHost`] frame over `control_writer` when connected, logging transport failures
/// without panicking.
fn send_from_host(control_writer: &mut Option<Connection>, kind: from_host::Kind) {
    let Some(writer) = control_writer.as_mut() else {
        return;
    };
    let frame = FromHost { kind: Some(kind) };
    if let Err(error) = writer.deliver(&frame) {
        tracing::warn!(%error, "sending FromHost frame over --host-control failed");
    }
}

/// Paired reader and writer halves of `--host-control` after `HostHello` has been delivered.
struct GreetedControl {
    reader: Connection,
    writer: Connection,
}

/// Splits `host_control` and delivers `HostHello` immediately so the daemon observes host
/// liveness before CUDA primary context retention or device runtime initialization runs.
fn greet_control(
    host_control: Option<Connection>,
    initial_engine: u64,
) -> std::result::Result<Option<GreetedControl>, ProcessFault> {
    let Some(control) = host_control else {
        return Ok(None);
    };
    let mut writer = control.writer().map_err(|error| ProcessFault {
        reason: format!("duplicating --host-control socket writer: {error}"),
        sticky_fault: false,
        _wedged_engine: None,
    })?;
    let hello = FromHost {
        kind: Some(from_host::Kind::Hello(HostHello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: builder::sysroot::engine_build(),
            initial_engine,
        })),
    };
    if let Err(error) = writer.deliver(&hello) {
        tracing::warn!(%error, "sending HostHello over --host-control failed");
    }
    Ok(Some(GreetedControl {
        reader: control,
        writer,
    }))
}

/// Resident OS-process supervisor owning the shared [`DeviceRuntime`] and multiplexing one or
/// more concurrent [`Epoch`] instances over `--host-control`.
pub(crate) struct Process;

impl Process {
    /// Runs the resident [`Process`] event loop over an already-opened [`DeviceRuntime`] and a
    /// pluggable epoch spawner.
    ///
    /// Used directly by pure-CPU unit tests with `MockRuntime` + `UnixStream::pair()`. The
    /// calling test thread lends its own capability (`background`) to the event loop, as the
    /// control thread [`Self::run_session`] starts lends its own.
    #[cfg(test)]
    pub(crate) fn run_with_runtime<F>(
        background: &Background,
        runtime: Arc<dyn DeviceRuntime>,
        initial_launch: EngineArgs,
        host_control: Option<Connection>,
        install_sigterm: bool,
        spawn_epoch: F,
    ) -> std::result::Result<(), ProcessFault>
    where
        F: FnMut(
            SpawnPayload,
            Arc<dyn DeviceRuntime>,
            ops::SourceScope,
            Sender<EpochExit>,
        ) -> Result<Epoch>,
    {
        let greeted = greet_control(host_control, initial_launch.engine)?;
        Self::run_with_greeted_control(
            background,
            runtime,
            initial_launch,
            greeted,
            install_sigterm,
            spawn_epoch,
        )
    }

    /// Runs the resident [`Process`] event loop over a pre-greeted `--host-control` channel and
    /// an already-opened [`DeviceRuntime`].
    fn run_with_greeted_control<F>(
        background: &Background,
        runtime: Arc<dyn DeviceRuntime>,
        initial_launch: EngineArgs,
        greeted_control: Option<GreetedControl>,
        install_sigterm: bool,
        mut spawn_epoch: F,
    ) -> std::result::Result<(), ProcessFault>
    where
        F: FnMut(
            SpawnPayload,
            Arc<dyn DeviceRuntime>,
            ops::SourceScope,
            Sender<EpochExit>,
        ) -> Result<Epoch>,
    {
        let device_buffers = Arc::new(DeviceBufferRegistry::new());
        let host_parts = Arc::new(crate::storage::pool::host_pages::HostParts::default());
        let active_epochs = Arc::new(ActiveEpochs::default());
        let sanitizer_slots = Arc::new(SanitizerSlotRegistry::default());
        let _runtime_scope = {
            let mut ctx = EpochContext::current();
            ctx.runtime = Some(Arc::clone(&runtime));
            ctx.device_buffers = Some(Arc::clone(&device_buffers));
            ctx.host_parts = Some(Arc::clone(&host_parts));
            ctx.active_epochs = Some(Arc::clone(&active_epochs));
            ctx.sanitizer_slots = Some(Arc::clone(&sanitizer_slots));
            ctx.enter()
        };
        let (events_tx, events_rx): (Sender<ProcessEvent>, Receiver<ProcessEvent>) =
            crossbeam_channel::unbounded();

        let _sigterm_watch = if install_sigterm {
            let tx = events_tx.clone();
            match service::SignalWatch::once(libc::SIGTERM, "host-sigterm-watch", move || {
                let _ = tx.send(ProcessEvent::Terminate);
            }) {
                Ok(watch) => Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "failed to install process SIGTERM watcher");
                    None
                }
            }
        } else {
            None
        };

        let (epoch_exit_tx, epoch_exit_rx): (Sender<EpochExit>, Receiver<EpochExit>) =
            crossbeam_channel::unbounded();
        let forward_tx = events_tx.clone();
        let exit_forwarder = std::thread::Builder::new()
            .name("host-epoch-exit".to_owned())
            .spawn(move || {
                for done in epoch_exit_rx {
                    if forward_tx.send(ProcessEvent::EpochExited(done)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|error| ProcessFault {
                reason: format!("spawning epoch-exit forwarder thread: {error}"),
                sticky_fault: false,
                _wedged_engine: None,
            })?;

        let (mut control_writer, control_reader_conn) = match greeted_control {
            Some(GreetedControl { reader, writer }) => (Some(writer), Some(reader)),
            None => (None, None),
        };

        let mut epochs: HashMap<EpochKey, Epoch> = HashMap::new();
        let initial_engine = initial_launch.engine;
        let initial_key: EpochKey = (
            initial_launch.deployment.clone(),
            initial_launch.epoch,
            initial_engine,
        );
        active_epochs.register(
            initial_key.clone(),
            PrefixCompatibility::of(&initial_launch.engine_config),
        );
        let initial_scope = ops::SourceScope::new();
        let initial_epoch = match spawn_epoch(
            SpawnPayload::initial(initial_launch),
            Arc::clone(&runtime),
            initial_scope,
            epoch_exit_tx.clone(),
        ) {
            Ok(epoch) => epoch,
            Err(error) => {
                if let Some(route_id) = active_epochs.remove(&initial_key) {
                    sanitizer_slots.note_serving_route_closed(route_id);
                }
                let reason = format!("spawning initial epoch {initial_engine}: {error:#}");
                send_from_host(
                    &mut control_writer,
                    from_host::Kind::EpochExited(EpochExited {
                        engine: initial_engine,
                        code: 1,
                        reason: reason.clone(),
                        sticky_fault: false,
                    }),
                );
                if let Some(writer) = control_writer.take() {
                    writer.shutdown();
                }
                drop(control_reader_conn);
                drop(epoch_exit_tx);
                let _ = exit_forwarder.join();
                return Err(ProcessFault {
                    reason,
                    sticky_fault: false,
                    _wedged_engine: None,
                });
            }
        };
        epochs.insert(initial_key, initial_epoch);

        let mut control_reader: Option<JoinHandle<()>> = None;
        if let Some(mut reader) = control_reader_conn {
            let reader_tx = events_tx.clone();
            let thread = std::thread::Builder::new()
                .name("host-control-reader".to_owned())
                .spawn(move || {
                    loop {
                        match reader.recv_next_with::<ToHost>() {
                            Ok((message, fds)) => {
                                if reader_tx.send(ProcessEvent::Control(message, fds)).is_err() {
                                    return;
                                }
                            }
                            Err(error) => {
                                tracing::info!(
                                    %error,
                                    "host-control reader stopped; active epochs continue until \
                                     natural exit"
                                );
                                let _ = reader_tx.send(ProcessEvent::ControlClosed);
                                return;
                            }
                        }
                    }
                })
                .map_err(|error| ProcessFault {
                    reason: format!("spawning host-control reader thread: {error}"),
                    sticky_fault: false,
                    _wedged_engine: None,
                })?;
            control_reader = Some(thread);
        }

        let mut exiting = false;
        let mut sticky_faulted = false;

        while let Ok(event) = events_rx.recv() {
            match event {
                ProcessEvent::ControlClosed => {
                    // Daemon hot-restart closes the control socket while serving epochs stay live:
                    // stop accepting new SpawnEpochs, never kill active epochs.
                    control_writer = None;
                }
                ProcessEvent::Terminate => {
                    tracing::info!(
                        active_epochs = epochs.len(),
                        "engine process received SIGTERM; broadcasting orderly stop to active epochs"
                    );
                    exiting = true;
                    for epoch in epochs.values() {
                        epoch.cancel.trigger();
                        let _ = epoch.inbox.send(Input::Terminate);
                    }
                }
                ProcessEvent::Control(message, fds) => match message.kind {
                    Some(to_host::Kind::SpawnEpoch(req)) => {
                        let request_id = req.request_id;
                        let engine = req.engine;
                        if exiting || sticky_faulted {
                            drop(fds);
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id,
                                    engine,
                                    error: "process is exiting and cannot accept new epochs"
                                        .to_owned(),
                                }),
                            );
                            continue;
                        }
                        let health = runtime.health();
                        if !health.is_healthy() {
                            sticky_faulted = true;
                            drop(fds);
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id,
                                    engine,
                                    error: format!("device runtime has sticky fault: {health:?}"),
                                }),
                            );
                            continue;
                        }
                        let payload = match parse_spawn_epoch(req, fds) {
                            Ok(payload) => payload,
                            Err(error) => {
                                send_from_host(
                                    &mut control_writer,
                                    from_host::Kind::EpochSpawned(EpochSpawned {
                                        request_id,
                                        engine,
                                        error: format!("{error:#}"),
                                    }),
                                );
                                continue;
                            }
                        };
                        let target_engine = payload.launch.engine;
                        if epochs.keys().any(|(_, _, id)| *id == target_engine) {
                            send_from_host(
                                &mut control_writer,
                                from_host::Kind::EpochSpawned(EpochSpawned {
                                    request_id,
                                    engine: target_engine,
                                    error: format!(
                                        "epoch {target_engine} is already active in this process"
                                    ),
                                }),
                            );
                            continue;
                        }

                        let target_key: EpochKey = (
                            payload.launch.deployment.clone(),
                            payload.launch.epoch,
                            target_engine,
                        );
                        active_epochs.register(
                            target_key.clone(),
                            PrefixCompatibility::of(&payload.launch.engine_config),
                        );
                        let scope = ops::SourceScope::new();
                        match spawn_epoch(
                            payload,
                            Arc::clone(&runtime),
                            scope,
                            epoch_exit_tx.clone(),
                        ) {
                            Ok(handle) => {
                                epochs.insert(target_key, handle);
                                send_from_host(
                                    &mut control_writer,
                                    from_host::Kind::EpochSpawned(EpochSpawned {
                                        request_id,
                                        engine: target_engine,
                                        error: String::new(),
                                    }),
                                );
                            }
                            Err(error) => {
                                if let Some(route_id) = active_epochs.remove(&target_key) {
                                    sanitizer_slots.note_serving_route_closed(route_id);
                                }
                                send_from_host(
                                    &mut control_writer,
                                    from_host::Kind::EpochSpawned(EpochSpawned {
                                        request_id,
                                        engine: target_engine,
                                        error: format!("{error:#}"),
                                    }),
                                );
                            }
                        }
                    }
                    Some(to_host::Kind::StopEpoch(stop)) => {
                        if let Some(epoch) = epochs
                            .iter()
                            .find(|((_, _, id), _)| *id == stop.engine)
                            .map(|(_, epoch)| epoch)
                        {
                            tracing::info!(
                                engine = stop.engine,
                                reason = %stop.reason,
                                "stopping epoch inside resident engine process"
                            );
                            epoch.cancel.trigger();
                            let _ = epoch.inbox.send(Input::Terminate);
                        } else {
                            tracing::debug!(
                                engine = stop.engine,
                                "ignoring StopEpoch for already-exited epoch"
                            );
                        }
                    }
                    None => {}
                },
                ProcessEvent::EpochExited(done) => {
                    let exited_deployment = done.deployment.clone();
                    let key: EpochKey = (done.deployment, done.epoch, done.engine);
                    let removed = epochs.remove(&key);
                    if let Some(route_id) = active_epochs.remove(&key) {
                        sanitizer_slots.note_serving_route_closed(route_id);
                    }

                    let health = runtime.health();
                    let is_sticky = done.sticky_fault || !health.is_healthy();
                    if is_sticky {
                        let reason = if !done.reason.is_empty() {
                            done.reason
                        } else {
                            format!("device runtime entered sticky gpu fault: {health:?}")
                        };
                        let code = if done.code != 0 { done.code } else { 1 };
                        send_from_host(
                            &mut control_writer,
                            from_host::Kind::EpochExited(EpochExited {
                                engine: done.engine,
                                code,
                                reason: reason.clone(),
                                sticky_fault: true,
                            }),
                        );
                        if let Some(writer) = control_writer.take() {
                            writer.shutdown();
                        }
                        state_shared_memory();
                        // Do not join potentially wedged epoch threads or call
                        // `reset_devices_on_exit` on a sticky device fault; return immediately so
                        // the process exits.
                        return Err(ProcessFault {
                            reason,
                            sticky_fault: true,
                            _wedged_engine: done.wedged_engine,
                        });
                    }

                    if let Some(handle) = removed {
                        let _ = handle.thread.join();
                    }
                    // Release every retained `HostPart` of `exited_deployment` as soon as its last
                    // epoch in this process has joined so zero pinned host mappings outlive the
                    // deployment.
                    if !epochs.keys().any(|(dep, ..)| dep == &exited_deployment) {
                        host_parts.evict_deployment(&exited_deployment);
                    }
                    if done.code != 0 && !epochs.is_empty() {
                        tracing::warn!(
                            engine = done.engine,
                            epoch = done.epoch,
                            remaining_epochs = epochs.len(),
                            reason = %done.reason,
                            "failed epoch retired cleanly without tainting process; active \
                             sibling epochs continue serving"
                        );
                    }
                    send_from_host(
                        &mut control_writer,
                        from_host::Kind::EpochExited(EpochExited {
                            engine: done.engine,
                            code: done.code,
                            reason: done.reason.clone(),
                            sticky_fault: false,
                        }),
                    );

                    if epochs.is_empty() {
                        // Reject any SpawnEpoch already queued in `events_rx` before closing the
                        // control channel so the daemon immediately falls back to spawning a fresh
                        // host without racing on EOF.
                        while let Ok(queued) = events_rx.try_recv() {
                            if let ProcessEvent::Control(
                                ToHost {
                                    kind: Some(to_host::Kind::SpawnEpoch(req)),
                                },
                                fds,
                            ) = queued
                            {
                                drop(fds);
                                send_from_host(
                                    &mut control_writer,
                                    from_host::Kind::EpochSpawned(EpochSpawned {
                                        request_id: req.request_id,
                                        engine: req.engine,
                                        error: "process is exiting after last epoch retired"
                                            .to_owned(),
                                    }),
                                );
                            }
                        }
                        if let Some(writer) = control_writer.take() {
                            writer.shutdown();
                        }
                        if let Err(error) = runtime.shutdown(background) {
                            tracing::warn!(%error, "DeviceRuntime::shutdown reported an error");
                        }
                        // SAFETY: every active epoch has exited and its control/worker/scheduler
                        // threads have joined; no device work remains in this process.
                        if let Err(error) = unsafe { runtime.reset_devices_on_exit(background) } {
                            tracing::warn!(
                                %error,
                                "DeviceRuntime::reset_devices_on_exit reported an error"
                            );
                        }
                        drop(epoch_exit_tx);
                        drop(events_tx);
                        if let Some(reader) = control_reader.take() {
                            let _ = reader.join();
                        }
                        let _ = exit_forwarder.join();
                        if done.code != 0 {
                            return Err(ProcessFault {
                                reason: done.reason,
                                sticky_fault: false,
                                _wedged_engine: done.wedged_engine,
                            });
                        }
                        return Ok(());
                    }
                }
            }
        }

        Ok(())
    }

    /// Runs a session using a custom runtime opener so tests can observe that `HostHello` is
    /// delivered on `--host-control` strictly before device runtime initialization begins.
    fn run_session_with<R, F>(
        background: &Background,
        initial_launch: EngineArgs,
        host_control: Option<Connection>,
        install_sigterm: bool,
        open_runtime: R,
        spawn_epoch: F,
    ) -> std::result::Result<(), (String, bool, Option<Box<super::Engine>>)>
    where
        R: FnOnce(&Background, &EngineArgs) -> Result<Arc<dyn DeviceRuntime>>,
        F: FnMut(
            SpawnPayload,
            Arc<dyn DeviceRuntime>,
            ops::SourceScope,
            Sender<EpochExit>,
        ) -> Result<Epoch>,
    {
        // Send `HostHello` over `--host-control` immediately before opening CUDA/device runtimes
        // so the daemon learns host liveness without waiting on driver context retention.
        let mut greeted = greet_control(host_control, initial_launch.engine)
            .map_err(|fault| (fault.reason, fault.sticky_fault, fault._wedged_engine))?;

        let runtime = match open_runtime(background, &initial_launch) {
            Ok(runtime) => runtime,
            Err(error) => {
                let reason = format!("{error:#}");
                if let Some(control) = greeted.as_mut() {
                    let frame = FromHost {
                        kind: Some(from_host::Kind::EpochExited(EpochExited {
                            engine: initial_launch.engine,
                            code: 1,
                            reason: reason.clone(),
                            sticky_fault: false,
                        })),
                    };
                    let _ = control.writer.deliver(&frame);
                    control.writer.shutdown();
                }
                return Err((reason, false, None));
            }
        };

        Self::run_with_greeted_control(
            background,
            runtime,
            initial_launch,
            greeted,
            install_sigterm,
            spawn_epoch,
        )
        .map_err(|fault| (fault.reason, fault.sticky_fault, fault._wedged_engine))
    }

    /// Runs the production resident engine [`Process`] session for `initial_launch` and optional
    /// `--host-control` Unix socketpair `host_control`, returning the terminal outcome without
    /// terminating the OS process.
    ///
    /// `command::serve` owns the fast `libc::_exit` boundary so library callers and tests receive
    /// a normal `Result`. On error, the tuple carries `(reason, sticky_fault, wedged_engine)`.
    pub(crate) fn run_session(
        initial_launch: EngineArgs,
        host_control: Option<Connection>,
    ) -> std::result::Result<(), (String, bool, Option<Box<super::Engine>>)> {
        // A deployment that checks its device interface checks every device operation of the
        // process, so the ledger starts before the first one.
        if initial_launch.engine_config.worker.device_check
            && let Err(error) = platform::trace::check_device_interface()
                .context("checking the device interface (`worker_config.device_check`)")
        {
            return Err((format!("{error:#}"), false, None));
        }
        // Every media probe of the process holds to the deployment's bound, whichever request asks.
        crate::package::media::configure_probes(&initial_launch.engine_config.media);

        // The process's control thread holds the capability of the process's background work:
        // it opens the device runtime and retires it, and it serves no online step. It runs on
        // the thread the platform starts for it, which this thread waits for.
        platform::background::run(platform::Admission::Immediate, |background| {
            Self::run_session_with(
                background,
                initial_launch,
                host_control,
                true,
                open_host_runtime,
                Self::spawn_epoch,
            )
        })
    }

    /// Starts the thread of the epoch `payload` launches, which loads, prepares and serves the
    /// epoch. Its driver calls enter the gate in the slack of the predecessor's online steps
    /// while the epoch prepares beside a predecessor that still serves
    /// ([`EpochContext::admission`]).
    fn spawn_epoch(
        payload: SpawnPayload,
        runtime: Arc<dyn DeviceRuntime>,
        source_scope: ops::SourceScope,
        done_tx: Sender<EpochExit>,
    ) -> Result<Epoch> {
        let (launch, req_conn, proc_conn) = payload.into_parts();
        let engine = launch.engine;
        let (inbox_tx, inbox_rx) = crossbeam_channel::unbounded();
        let epoch_inbox = inbox_tx.clone();
        let cancel = Arc::new(
            CancelSignal::new()
                .with_context(|| format!("creating cancel signal for epoch {engine}"))?,
        );
        let epoch_cancel = Arc::clone(&cancel);
        let mut ctx = EpochContext::current().with_checkpoint_scope();
        ctx.source_scope = Some(source_scope);
        ctx.stream_scope = Some(platform::StreamScope::new());
        // The private storage the epoch's threads create is booked under the epoch itself,
        // apart from any other epoch this process hosts (`storage::client::accounting`).
        ctx.private_scope = Some(platform::private::PrivateScope::serving());
        ctx.runtime = Some(runtime);
        ctx.epoch_key = Some((launch.deployment.clone(), launch.epoch, engine));
        ctx.cancel = Some(Arc::clone(&epoch_cancel));
        // An update's target loads, maps and captures beside the predecessor that still
        // serves from this process: its driver calls yield to the predecessor's steps and pace
        // any slack-overrunning driver calls under the deployment's configured overlap budget.
        ctx.step_slack = launch.predecessor.is_some().then(|| {
            platform::step_slack::StepSlack::with_duty_fraction(
                launch.engine_config.sanitizer.gpu_budget_fraction,
            )
        });
        let admission = ctx.admission();
        let thread = platform::background::spawn(
            std::thread::Builder::new().name(format!("epoch-{engine}")),
            admission,
            move |background| {
                let done = super::run_epoch(
                    background,
                    launch,
                    (req_conn, proc_conn),
                    ctx,
                    (inbox_tx, inbox_rx),
                    epoch_cancel,
                );
                let _ = done_tx.send(done);
            },
        )
        .with_context(|| format!("spawning epoch {engine} thread"))?;
        Ok(Epoch {
            inbox: epoch_inbox,
            cancel,
            thread,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::os::fd::AsFd as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use std::num::NonZeroUsize;

    use platform::runtime::{EpochId, MockRuntime};
    use proto::config::{EngineConfig, ModelConfig, ParallelConfig, World};

    use super::*;

    fn test_launch(engine: u64, epoch: u64) -> EngineArgs {
        let config = EngineConfig {
            executable: proto::BUILD.to_owned(),
            model: ModelConfig {
                model: "test-model".to_owned(),
                root: None,
                locks: proto::checkpoint::Locks::default(),
                base: None,
                lora_path: None,
                max_model_len: 64,
                dtype: proto::request::ModelDtype::BFloat16,
                generation_limits: Default::default(),
                bos: 1,
                eos: vec![2],
            },
            parallel: ParallelConfig {
                tensor_parallel_size: NonZeroUsize::MIN,
                data_parallel_size: NonZeroUsize::MIN,
                engine_host: "test-host".to_owned(),
                worker_groups: Vec::new(),
                role: proto::config::ReplicaRole::Unified,
                replicas: Vec::new(),
            },
            max_running_requests: NonZeroUsize::MIN,
            max_num_batched_tokens: None,
            max_logprobs: 1,
            device: proto::config::DeviceConfig {
                device: proto::config::DeviceKind::Cpu,
                ..Default::default()
            },
            scheduler: Default::default(),
            media: Default::default(),
            mem_fraction_static: 0.9,
            load: Default::default(),
            kv_cache: Default::default(),
            moe: Default::default(),
            cuda_graph: Default::default(),
            builder: Default::default(),
            worker: Default::default(),
            sanitizer: Default::default(),
            speculative: Default::default(),
            video: Default::default(),
            processor_options: Default::default(),
            chat: Default::default(),
            profiling: Default::default(),
            kv_events: Default::default(),
            package: None,
            builtins: Default::default(),
        };
        let mut launch = EngineArgs::new(config);
        launch.engine = engine;
        launch.epoch = epoch;
        launch.host = "test-host".to_owned();
        launch.deployment = "test-deployment".to_owned();
        launch
    }

    fn sealed_launch_memfd(launch: &EngineArgs) -> OwnedFd {
        let bytes = serde_json::to_vec(launch).expect("serialize test EngineArgs");
        let name = std::ffi::CString::new("test-spawn-launch").expect("valid CString");
        // SAFETY: valid nul-terminated name and supported memfd flags on Linux.
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        assert!(fd >= 0, "memfd_create failed");
        // SAFETY: `fd` is a newly created valid file descriptor owned here.
        let owned = unsafe { <OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(fd) };
        let mut file = std::fs::File::from(owned);
        file.write_all(&bytes).expect("write launch memfd");
        file.seek(SeekFrom::Start(0)).expect("rewind launch memfd");
        // SAFETY: valid memfd descriptor with `MFD_ALLOW_SEALING`.
        unsafe {
            libc::fcntl(
                std::os::fd::AsRawFd::as_raw_fd(&file),
                libc::F_ADD_SEALS,
                libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE,
            );
        }
        OwnedFd::from(file)
    }

    fn mock_runtime(background: &platform::Background) -> Arc<MockRuntime> {
        let config = RuntimeConfig {
            devices: vec![DeviceId(0), DeviceId(1)],
            slab_bytes: None,
            preallocate_bytes: Vec::new(),
        };
        Arc::new(MockRuntime::open(background, DeviceKind::Cpu, &config).expect("open MockRuntime"))
    }

    #[test]
    fn multi_slot_coexistence_refcounts_runtime_reset_and_recycles_slabs() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = mock_runtime(background);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");

            let slab_bytes = rt
                .slab_pool()
                .slab_bytes(background, DeviceId(0))
                .expect("default slab size") as u64;

            let mut launch1 = test_launch(1, 10);
            launch1.deployment = "test-deployment-coexist".to_owned();
            launch1.engine_config.kv_cache.prefix_caching = true;

            let (ctx_tx, ctx_rx) = crossbeam_channel::unbounded::<EpochContext>();
            let (leased_tx, leased_rx) = crossbeam_channel::unbounded::<u64>();
            let rt_host = Arc::clone(&rt_dyn);
            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_with_runtime(
                        background,
                        rt_host,
                        launch1,
                        Some(host_conn),
                        false,
                        move |payload, runtime, scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, rx) = crossbeam_channel::unbounded();
                            let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
                            let epoch_cancel = Arc::clone(&cancel);
                            let mut ctx = EpochContext::current();
                            ctx.source_scope = Some(scope);
                            ctx.runtime = Some(Arc::clone(&runtime));
                            ctx.cancel = Some(Arc::clone(&epoch_cancel));
                            let _ = ctx_tx.send(ctx.clone());
                            let leased_tx = leased_tx.clone();
                            let thread = platform::background::spawn(
                        std::thread::Builder::new(),
                        platform::Admission::Immediate,
                        move |background| {
                        let _ctx = ctx.enter();
                        let storage_ctx = EpochContext::current().storage_context();
                        assert!(storage_ctx.runtime.is_some());
                        assert!(storage_ctx.device_buffers.is_some());
                        assert!(ops::current_scope().is_some());
                        // Lease one physical slab for this epoch; dropping the lease on epoch
                        // exit returns it to `SlabPool` with zero driver deallocations.
                        let _lease = runtime
                            .slab_pool()
                            .acquire_slabs(background, EpochId(epoch), DeviceId(0), 1)
                            .expect("acquire slab for epoch");
                        let _ = leased_tx.send(engine);
                        // Wait until StopEpoch sends Input::Terminate; `cancel` must already be
                        // triggered synchronously by `Process` before the wakeup arrives.
                        while let Ok(input) = rx.recv() {
                            if matches!(input, Input::Terminate) {
                                assert!(
                                    epoch_cancel.is_cancelled(),
                                    "Process must trigger cancel synchronously before queuing \
                                     Input::Terminate"
                                );
                                assert!(epoch_shutting_down());
                                break;
                            }
                        }
                        let _ = done_tx.send(EpochExit {
                            deployment,
                            engine,
                            epoch,
                            code: 0,
                            reason: String::new(),
                            sticky_fault: false,
                            wedged_engine: None,
                        });
                        },
                    )
                    .expect("the operating system starts the epoch thread");
                            Ok(Epoch {
                                inbox: tx,
                                cancel,
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            // 1. Expect HostHello for initial_engine = 1.
            let hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello")
                .expect("HostHello frame");
            match hello.kind {
                Some(from_host::Kind::Hello(h)) => {
                    assert_eq!(h.initial_engine, 1);
                    assert_eq!(h.newest, proto::ENGINE_INTERFACE.newest());
                }
                other => panic!("expected HostHello, got {other:?}"),
            }

            // 2. Spawn Epoch 2 via sealed memfd over SCM_RIGHTS.
            let mut launch2 = test_launch(2, 20);
            launch2.deployment = "test-deployment-coexist".to_owned();
            launch2.engine_config.kv_cache.prefix_caching = true;
            let memfd = sealed_launch_memfd(&launch2);
            let spawn_msg = ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                    request_id: 7,
                    engine: 2,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: Vec::new(),
                })),
            };
            daemon
                .send_with(&spawn_msg, &[memfd.as_fd()])
                .expect("send SpawnEpoch");
            daemon.flush().expect("flush SpawnEpoch");

            let spawned: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv EpochSpawned")
                .expect("EpochSpawned frame");
            match spawned.kind {
                Some(from_host::Kind::EpochSpawned(ack)) => {
                    assert_eq!(ack.request_id, 7);
                    assert_eq!(ack.engine, 2);
                    assert!(
                        ack.error.is_empty(),
                        "unexpected spawn error: {}",
                        ack.error
                    );
                }
                other => panic!("expected EpochSpawned, got {other:?}"),
            }

            // Wait deterministically for both epochs to hold their leased slabs.
            let _ = leased_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("first epoch leased slab");
            let _ = leased_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("second epoch leased slab");
            assert_eq!(rt.slab_pool().stats(DeviceId(0)).leased_slabs, 2);
            assert_eq!(
                rt.slab_pool().epoch_bytes(EpochId(10), DeviceId(0)),
                slab_bytes
            );
            assert_eq!(
                rt.slab_pool().epoch_bytes(EpochId(20), DeviceId(0)),
                slab_bytes
            );
            // Outside the process's EpochContext, the runtime does not leak globally.
            assert!(EpochContext::current().runtime.is_none());
            let _host_ctx = ctx_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("process epoch context");
            assert!(!rt.was_reset());

            // 3. Stop Epoch 1 (non-last): runtime MUST NOT reset; Epoch 1's slab returns to free list.
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                        engine: 1,
                        reason: "handoff retired".to_owned(),
                    })),
                })
                .expect("send StopEpoch(1)");

            let exited1: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv EpochExited(1)")
                .expect("EpochExited(1) frame");
            match exited1.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert_eq!(ex.engine, 1);
                    assert_eq!(ex.code, 0);
                    assert!(!ex.sticky_fault);
                }
                other => panic!("expected EpochExited(1), got {other:?}"),
            }
            assert!(
                !rt.was_reset(),
                "non-last epoch exit must NEVER reset DeviceRuntime"
            );
            assert_eq!(rt.slab_pool().epoch_bytes(EpochId(10), DeviceId(0)), 0);
            assert_eq!(
                rt.slab_pool().epoch_bytes(EpochId(20), DeviceId(0)),
                slab_bytes
            );
            assert_eq!(rt.slab_pool().stats(DeviceId(0)).free_slabs, 1);

            // 4. Stop Epoch 2 (last): runtime MUST reset cleanly and process thread exits Ok(()).
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                        engine: 2,
                        reason: "planned stop".to_owned(),
                    })),
                })
                .expect("send StopEpoch(2)");

            let exited2: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv EpochExited(2)")
                .expect("EpochExited(2) frame");
            match exited2.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert_eq!(ex.engine, 2);
                    assert_eq!(ex.code, 0);
                    assert!(!ex.sticky_fault);
                }
                other => panic!("expected EpochExited(2), got {other:?}"),
            }

            host_thread
                .join()
                .expect("join process thread")
                .expect("process exited cleanly");
            assert!(rt.was_reset(), "last epoch exit MUST reset DeviceRuntime");
            assert_eq!(rt.slab_pool().stats(DeviceId(0)).total_slabs, 0);
        })
    }

    #[test]
    fn sticky_fault_exits_host_immediately_with_sticky_flag() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = mock_runtime(background);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");

            let fault_rt = Arc::clone(&rt);
            let rt_host = Arc::clone(&rt_dyn);
            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_with_runtime(
                        background,
                        rt_host,
                        test_launch(1, 10),
                        Some(host_conn),
                        false,
                        move |payload, _runtime, _scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, rx) = crossbeam_channel::unbounded();
                            let fault_rt = Arc::clone(&fault_rt);
                            let thread = std::thread::spawn(move || {
                                let _ = rx.recv();
                                fault_rt
                                    .inject_fault(DeviceId(0), "synthetic CUDA illegal address");
                                let _ = done_tx.send(EpochExit {
                                    deployment,
                                    engine,
                                    epoch,
                                    code: 1,
                                    reason: "device 0 sticky fault".to_owned(),
                                    sticky_fault: true,
                                    wedged_engine: None,
                                });
                            });
                            Ok(Epoch {
                                inbox: tx,
                                cancel: Arc::new(CancelSignal::new().expect("cancel signal")),
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            let _hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello")
                .expect("HostHello");

            // Trigger the epoch fault via StopEpoch wakeup.
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                        engine: 1,
                        reason: "trigger fault".to_owned(),
                    })),
                })
                .expect("send trigger");

            let exited: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv sticky EpochExited")
                .expect("EpochExited");
            match exited.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert_eq!(ex.engine, 1);
                    assert_eq!(ex.code, 1);
                    assert!(ex.sticky_fault);
                    assert!(ex.reason.contains("sticky fault"));
                }
                other => panic!("expected sticky EpochExited, got {other:?}"),
            }

            let fault = host_thread
                .join()
                .expect("join process thread")
                .expect_err("sticky fault must return Err(ProcessFault)");
            assert!(fault.sticky_fault);
            assert!(
                !rt.was_reset(),
                "sticky fault must terminate immediately without blocking on reset_devices_on_exit"
            );
        })
    }

    #[test]
    fn non_last_clean_slot_failure_keeps_sibling_alive_and_control_eof_does_not_kill_slots() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = mock_runtime(background);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon_probe = daemon_sock.try_clone().expect("clone daemon socket");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");

            let release_epoch1 = Arc::new(CancelSignal::new().expect("release signal"));
            let release_epoch1_child = Arc::clone(&release_epoch1);

            let rt_host = Arc::clone(&rt_dyn);
            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_with_runtime(
                        background,
                        rt_host,
                        test_launch(1, 10),
                        Some(host_conn),
                        false,
                        move |payload, _runtime, _scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, _rx) = crossbeam_channel::unbounded();
                            let release = Arc::clone(&release_epoch1_child);
                            let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
                            let thread = std::thread::spawn(move || {
                                if engine == 2 {
                                    // Clean start failure before Engine existed (e.g. claim refused).
                                    let _ = done_tx.send(EpochExit {
                                        deployment,
                                        engine,
                                        epoch,
                                        code: 1,
                                        reason: "claim refused".to_owned(),
                                        sticky_fault: false,
                                        wedged_engine: None,
                                    });
                                    return;
                                }
                                release.wait();
                                let _ = done_tx.send(EpochExit {
                                    deployment,
                                    engine,
                                    epoch,
                                    code: 0,
                                    reason: String::new(),
                                    sticky_fault: false,
                                    wedged_engine: None,
                                });
                            });
                            Ok(Epoch {
                                inbox: tx,
                                cancel,
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            let _hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello")
                .expect("HostHello");

            // Spawn Epoch 2 (inline JSON fallback), which fails cleanly without sticky fault.
            let launch2 = test_launch(2, 20);
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                        request_id: 99,
                        engine: 2,
                        inherited_count: 0,
                        has_req_fd: false,
                        has_proc_fd: false,
                        launch: serde_json::to_vec(&launch2).expect("json"),
                    })),
                })
                .expect("send SpawnEpoch(2)");

            let ack: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv ack")
                .expect("ack");
            assert!(matches!(
                ack.kind,
                Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. })) if error.is_empty()
            ));

            let ex2: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv ex2")
                .expect("ex2");
            match ex2.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert_eq!(ex.engine, 2);
                    assert_eq!(ex.code, 1);
                    assert!(!ex.sticky_fault);
                }
                other => panic!("expected clean EpochExited(2), got {other:?}"),
            }

            // Simulate daemon hot-restart closing `--host-control` while Epoch 1 is still active:
            // half-closing the write side delivers EOF to `host-control-reader`, which causes the
            // process loop to process `ControlClosed` and drop `control_writer` (closing our read end).
            daemon_probe
                .shutdown(std::net::Shutdown::Write)
                .expect("half-close daemon write side");
            drop(daemon);
            daemon_probe
                .set_nonblocking(false)
                .expect("restore blocking mode on probe");
            daemon_probe
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            let mut eof_buf = [0_u8; 1];
            assert_eq!(
                daemon_probe
                    .read(&mut eof_buf)
                    .expect("wait for writer close"),
                0,
                "Process must drop control_writer after ControlClosed"
            );
            assert!(
                !rt.was_reset(),
                "closing --host-control must not kill active Epoch 1 or reset DeviceRuntime"
            );

            // Now let Epoch 1 retire cleanly.
            release_epoch1.trigger();
            host_thread
                .join()
                .expect("join process")
                .expect("clean process exit");
            assert!(rt.was_reset());
        })
    }

    #[test]
    fn parse_spawn_epoch_unpacks_inherited_world_and_preconnected_fds() {
        let mut launch = test_launch(5, 50);
        launch.world = Some(World {
            scheduler: 5,
            channel: "127.0.0.1:0".to_owned(),
            store: "127.0.0.1:0".to_owned(),
            peers: 1,
            inherited: None,
        });
        let memfd = sealed_launch_memfd(&launch);
        let (w1, _w1_peer) = UnixStream::pair().expect("pair");
        let (w2, _w2_peer) = UnixStream::pair().expect("pair");
        let (req_sock, _req_peer) = UnixStream::pair().expect("pair");
        let (proc_sock, _proc_peer) = UnixStream::pair().expect("pair");

        let req = SpawnEpoch {
            request_id: 1,
            engine: 5,
            inherited_count: 2,
            has_req_fd: true,
            has_proc_fd: true,
            launch: Vec::new(),
        };
        let payload = parse_spawn_epoch(
            req,
            vec![
                memfd,
                OwnedFd::from(w1),
                OwnedFd::from(w2),
                OwnedFd::from(req_sock),
                OwnedFd::from(proc_sock),
            ],
        )
        .expect("parse_spawn_epoch");

        let (parsed_launch, req_conn, proc_conn) = payload.into_parts();
        assert_eq!(parsed_launch.engine, 5);
        assert!(req_conn.is_some());
        assert!(proc_conn.is_some());
        let sockets = parsed_launch
            .world
            .expect("world")
            .inherited
            .expect("inherited sockets");
        assert!(sockets.channel >= 0);
        assert!(sockets.store >= 0);
        // Clean up the raw fds created in this unit test.
        // SAFETY: both fds were converted from OwnedFd above and are not referenced elsewhere.
        unsafe {
            libc::close(sockets.channel);
            libc::close(sockets.store);
        }
    }

    #[test]
    fn spawn_epoch_rejected_when_host_has_sticky_fault_or_duplicate_engine() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = mock_runtime(background);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");

            let rt_host = Arc::clone(&rt_dyn);
            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_with_runtime(
                        background,
                        rt_host,
                        test_launch(1, 10),
                        Some(host_conn),
                        false,
                        |payload, _runtime, _scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, rx) = crossbeam_channel::unbounded();
                            let thread = std::thread::spawn(move || {
                                while let Ok(input) = rx.recv() {
                                    if matches!(input, Input::Terminate) {
                                        break;
                                    }
                                }
                                let _ = done_tx.send(EpochExit {
                                    deployment,
                                    engine,
                                    epoch,
                                    code: 0,
                                    reason: String::new(),
                                    sticky_fault: false,
                                    wedged_engine: None,
                                });
                            });
                            Ok(Epoch {
                                inbox: tx,
                                cancel: Arc::new(CancelSignal::new().expect("cancel signal")),
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            let _hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello")
                .expect("HostHello");

            // Duplicate engine id 1 must be refused cleanly.
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                        request_id: 10,
                        engine: 1,
                        inherited_count: 0,
                        has_req_fd: false,
                        has_proc_fd: false,
                        launch: serde_json::to_vec(&test_launch(1, 11)).expect("json"),
                    })),
                })
                .expect("send duplicate SpawnEpoch");
            let dup_ack: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv dup ack")
                .expect("dup ack");
            match dup_ack.kind {
                Some(from_host::Kind::EpochSpawned(ack)) => {
                    assert_eq!(ack.request_id, 10);
                    assert!(ack.error.contains("already active"), "got: {}", ack.error);
                }
                other => panic!("expected duplicate EpochSpawned refusal, got {other:?}"),
            }

            // Inject sticky fault into runtime -> subsequent SpawnEpoch must be refused immediately.
            rt.inject_fault(DeviceId(0), "synthetic fault before spawn");
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                        request_id: 11,
                        engine: 2,
                        inherited_count: 0,
                        has_req_fd: false,
                        has_proc_fd: false,
                        launch: serde_json::to_vec(&test_launch(2, 20)).expect("json"),
                    })),
                })
                .expect("send SpawnEpoch after fault");
            let fault_ack: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv fault ack")
                .expect("fault ack");
            match fault_ack.kind {
                Some(from_host::Kind::EpochSpawned(ack)) => {
                    assert_eq!(ack.request_id, 11);
                    assert!(ack.error.contains("sticky fault"), "got: {}", ack.error);
                }
                other => panic!("expected sticky-fault EpochSpawned refusal, got {other:?}"),
            }

            // Stop Epoch 1 -> because runtime health is sticky faulted, process exits with sticky_fault=true.
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                        engine: 1,
                        reason: "drain".to_owned(),
                    })),
                })
                .expect("send StopEpoch(1)");
            let ex: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv sticky EpochExited")
                .expect("sticky EpochExited");
            match ex.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert!(ex.sticky_fault);
                    assert_eq!(ex.code, 1);
                }
                other => panic!("expected sticky EpochExited, got {other:?}"),
            }
            let fault = host_thread
                .join()
                .expect("join process")
                .expect_err("sticky process fault");
            assert!(fault.sticky_fault);
        })
    }

    /// End-to-end resident `Process` regression for `#1466`: when a co-resident candidate epoch
    /// (`epoch=4`) has already installed its started `Engine` and is refused by the sanitizer with
    /// a numerical bound failure (`poison_tampered_bytes == 0`), `EpochLoop::sanitized` +
    /// `EpochLoop::end` closes only the candidate `Engine` cleanly, emits
    /// `EpochExited { code: 1, sticky_fault: false }`, keeps the serving predecessor epoch
    /// (`epoch=3`) and `Process` alive, and lets `Process` accept a subsequent hot update.
    #[test]
    fn candidate_sanitizer_refusal_keeps_serving_slot_alive_and_accepts_next_update() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = mock_runtime(background);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");

            let candidate_closed = Arc::new(AtomicBool::new(false));
            let candidate_closed_epoch = Arc::clone(&candidate_closed);
            let next_update_served = Arc::new(AtomicBool::new(false));
            let next_update_epoch = Arc::clone(&next_update_served);

            let rt_host = Arc::clone(&rt_dyn);
            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_with_runtime(
                        background,
                        rt_host,
                        test_launch(1, 3),
                        Some(host_conn),
                        false,
                        move |payload, runtime, scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, rx) = crossbeam_channel::unbounded();
                            let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
                            let ctx = EpochContext {
                                source_scope: Some(scope),
                                runtime: Some(runtime),
                                cancel: Some(Arc::clone(&cancel)),
                                ..EpochContext::default()
                            };
                            let candidate_closed = Arc::clone(&candidate_closed_epoch);
                            let next_update = Arc::clone(&next_update_epoch);
                            let thread = platform::background::spawn(
                                std::thread::Builder::new(),
                                platform::Admission::Immediate,
                                move |background| {
                                    let _guard = ctx.enter();
                                    if engine == 2 {
                                        // Exercise the real `EpochLoop::sanitized` -> `EpochLoop::end`
                                        // path with a started `Engine` installed on the candidate epoch.
                                        let (eng_req, _dm_req) = UnixStream::pair().unwrap();
                                        let (eng_proc, _dm_proc) = UnixStream::pair().unwrap();
                                        let mut cand_launch = launch;
                                        // An epoch loads its chat engine from the checkpoint its model
                                        // reads before it serves anything, so the candidate names a
                                        // checkpoint that opens: the testkit's Qwen3-MoE fixture.
                                        cand_launch.engine_config.model.model =
                                            testkit::fixtures::qwen3_moe_bf16()
                                                .to_string_lossy()
                                                .into_owned();
                                        cand_launch.predecessor =
                                            Some(proto::request::wire::Predecessor {
                                                epoch: 3,
                                                ..Default::default()
                                            });
                                        let mut main = super::super::EpochLoop::new(
                                            Connection::new(eng_req).unwrap(),
                                            std::num::NonZeroU32::MIN,
                                            proto::Version(proto::ENGINE_INTERFACE.newest()),
                                            Connection::new(eng_proc).unwrap(),
                                            cand_launch.clone(),
                                        )
                                        .unwrap();
                                        main.engine =
                                            Some(super::super::tests::started_test_engine(
                                                &cand_launch.engine_config,
                                                Box::new(move || {
                                                    candidate_closed.store(true, Ordering::Release);
                                                    Ok(())
                                                }),
                                            ));
                                        main.sanitized(Ok(Some(
                                            super::super::tests::sanitizer_refusal(0),
                                        )));
                                        let ending = main.take_ending().expect("ending error");
                                        let failed = main
                                            .end(background, ending)
                                            .expect_err("candidate refused");
                                        let sticky_fault =
                                            failed.sticky_fault || failed.engine.is_some();
                                        let _ = done_tx.send(EpochExit {
                                            deployment,
                                            engine,
                                            epoch,
                                            code: 1,
                                            reason: format!("{:#}", failed.error),
                                            sticky_fault,
                                            wedged_engine: failed.engine,
                                        });
                                        return;
                                    }
                                    if engine == 3 {
                                        next_update.store(true, Ordering::Release);
                                    }
                                    let _ = rx.recv();
                                    let _ = done_tx.send(EpochExit {
                                        deployment,
                                        engine,
                                        epoch,
                                        code: 0,
                                        reason: String::new(),
                                        sticky_fault: false,
                                        wedged_engine: None,
                                    });
                                },
                            )
                            .expect("the operating system starts the epoch thread");
                            Ok(Epoch {
                                inbox: tx,
                                cancel,
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            let _hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello")
                .expect("HostHello");

            // Spawn candidate Epoch 2 (`epoch=4`), which hits a numerical sanitizer refusal.
            let launch2 = test_launch(2, 4);
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                        request_id: 201,
                        engine: 2,
                        inherited_count: 0,
                        has_req_fd: false,
                        has_proc_fd: false,
                        launch: serde_json::to_vec(&launch2).expect("json"),
                    })),
                })
                .expect("send SpawnEpoch(2)");
            let ack2: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv ack2")
                .expect("ack2");
            assert!(matches!(
                ack2.kind,
                Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. })) if error.is_empty()
            ));

            let ex2: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv ex2")
                .expect("ex2");
            match ex2.kind {
                Some(from_host::Kind::EpochExited(ex)) => {
                    assert_eq!(ex.engine, 2);
                    assert_eq!(ex.code, 1);
                    assert!(!ex.sticky_fault, "numerical refusal must be non-sticky");
                    assert!(ex.reason.contains("d_mean 0.011508"));
                }
                other => panic!("expected clean EpochExited(2), got {other:?}"),
            }
            assert!(
                candidate_closed.load(Ordering::Acquire),
                "candidate Engine::close must run before EpochExited"
            );
            assert!(
                !rt.was_reset(),
                "serving predecessor Epoch 1 must keep Process and DeviceRuntime alive"
            );

            // Process remains healthy and immediately accepts a subsequent hot update (Epoch 3).
            let launch3 = test_launch(3, 5);
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                        request_id: 202,
                        engine: 3,
                        inherited_count: 0,
                        has_req_fd: false,
                        has_proc_fd: false,
                        launch: serde_json::to_vec(&launch3).expect("json"),
                    })),
                })
                .expect("send SpawnEpoch(3)");
            let ack3: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv ack3")
                .expect("ack3");
            assert!(matches!(
                ack3.kind,
                Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. })) if error.is_empty()
            ));

            // Stop Epoch 3 and Epoch 1 cleanly.
            for engine in [3_u64, 1_u64] {
                daemon
                    .deliver(&ToHost {
                        kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                            engine,
                            reason: "orderly stop".to_owned(),
                        })),
                    })
                    .expect("send StopEpoch");
                let ex: FromHost = daemon
                    .recv(Duration::from_secs(5))
                    .expect("recv EpochExited")
                    .expect("EpochExited");
                match ex.kind {
                    Some(from_host::Kind::EpochExited(ex)) => {
                        assert_eq!(ex.engine, engine);
                        assert_eq!(ex.code, 0);
                        assert!(!ex.sticky_fault);
                    }
                    other => panic!("expected clean EpochExited({engine}), got {other:?}"),
                }
            }
            assert!(next_update_served.load(Ordering::Acquire));
            host_thread
                .join()
                .expect("join process")
                .expect("clean process exit");
            assert!(rt.was_reset());
        })
    }

    #[test]
    fn host_hello_is_sent_before_runtime_opens() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");
            let (allow_open_tx, allow_open_rx) = crossbeam_channel::bounded::<()>(1);
            let rt = mock_runtime(background);

            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_session_with(
                        background,
                        test_launch(42, 7),
                        Some(host_conn),
                        false,
                        move |_background, _launch| {
                            // Block runtime initialization until the test has already received HostHello.
                            allow_open_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("HostHello arrived before runtime init completed");
                            Ok(rt as Arc<dyn DeviceRuntime>)
                        },
                        |payload, _runtime, _scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, _rx) = crossbeam_channel::unbounded();
                            let thread = std::thread::spawn(move || {
                                let _ = done_tx.send(EpochExit {
                                    deployment,
                                    engine,
                                    epoch,
                                    code: 0,
                                    reason: String::new(),
                                    sticky_fault: false,
                                    wedged_engine: None,
                                });
                            });
                            Ok(Epoch {
                                inbox: tx,
                                cancel: Arc::new(CancelSignal::new().expect("cancel signal")),
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            // HostHello MUST arrive while `open_runtime` is still blocked on `allow_open_rx`.
            let hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello before runtime open")
                .expect("HostHello frame");
            assert!(matches!(
                hello.kind,
                Some(from_host::Kind::Hello(HostHello {
                    initial_engine: 42,
                    ..
                }))
            ));
            allow_open_tx.send(()).expect("release runtime init");

            let exited: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv EpochExited")
                .expect("EpochExited");
            assert!(matches!(
                exited.kind,
                Some(from_host::Kind::EpochExited(EpochExited {
                    engine: 42,
                    code: 0,
                    ..
                }))
            ));
            let result = host_thread.join().expect("join process");
            assert!(result.is_ok(), "expected clean session exit");
        })
    }

    #[test]
    fn active_epochs_discovers_compatible_predecessors_newest_first_and_cleans_up_on_exit() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let rt = mock_runtime(background);
            let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;
            let (daemon_sock, host_sock) = UnixStream::pair().expect("UnixStream::pair");
            let mut daemon = Connection::new(daemon_sock).expect("daemon Connection");
            let host_conn = Connection::new(host_sock).expect("host Connection");

            // Record the predecessor epoch numbers observed by each spawned epoch thread via
            // Process-owned `ActiveEpochs` + `EpochContext` (zero process-global statics).
            let observed = Arc::new(Mutex::new(HashMap::<u64, Vec<u64>>::new()));
            let observed_bg = Arc::clone(&observed);

            let mut launch1 = test_launch(1, 10);
            launch1.deployment = "dep-a".to_owned();
            launch1.engine_config.kv_cache.prefix_caching = true;

            let rt_host = Arc::clone(&rt_dyn);
            let host_thread = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    Process::run_with_runtime(
                        background,
                        rt_host,
                        launch1,
                        Some(host_conn),
                        false,
                        move |payload, runtime, source_scope, done_tx| {
                            let (launch, _, _) = payload.into_parts();
                            let deployment = launch.deployment.clone();
                            let engine = launch.engine;
                            let epoch = launch.epoch;
                            let (tx, rx) = crossbeam_channel::unbounded();
                            let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
                            let mut ctx = EpochContext::current().with_checkpoint_scope();
                            ctx.source_scope = Some(source_scope);
                            ctx.runtime = Some(runtime);
                            ctx.epoch_key = Some((deployment.clone(), epoch, engine));
                            ctx.cancel = Some(Arc::clone(&cancel));
                            let (started_tx, started_rx) = crossbeam_channel::bounded::<()>(1);
                            let observed_bg = Arc::clone(&observed_bg);
                            let thread = std::thread::spawn(move || {
                                let _guard = ctx.enter();
                                let preds: Vec<u64> = compatible_predecessor_schedulers()
                                    .into_iter()
                                    .map(|(pred_epoch, _)| pred_epoch)
                                    .collect();
                                lock(&observed_bg).insert(engine, preds);

                                // Publish a serving scheduler inbox for this epoch (models `epoch::promote`).
                                let (sched_tx, _sched_rx) = crossbeam_channel::unbounded();
                                publish_serving_schedulers(&[sched_tx]);
                                let _ = started_tx.send(());
                                let _ = rx.recv();
                                let _ = done_tx.send(EpochExit {
                                    deployment,
                                    engine,
                                    epoch,
                                    code: 0,
                                    reason: String::new(),
                                    sticky_fault: false,
                                    wedged_engine: None,
                                });
                            });
                            let _ = started_rx.recv_timeout(Duration::from_secs(5));
                            Ok(Epoch {
                                inbox: tx,
                                cancel,
                                thread,
                            })
                        },
                    )
                },
            )
            .expect("the operating system starts the process thread");

            let _hello: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv HostHello")
                .expect("HostHello");

            let spawn = |daemon: &mut Connection, req_id: u64, launch: &EngineArgs| {
                daemon
                    .deliver(&ToHost {
                        kind: Some(to_host::Kind::SpawnEpoch(SpawnEpoch {
                            request_id: req_id,
                            engine: launch.engine,
                            inherited_count: 0,
                            has_req_fd: false,
                            has_proc_fd: false,
                            launch: serde_json::to_vec(launch).expect("json"),
                        })),
                    })
                    .expect("send SpawnEpoch");
                let ack: FromHost = daemon
                    .recv(Duration::from_secs(5))
                    .expect("recv ack")
                    .expect("ack");
                assert!(matches!(
                    ack.kind,
                    Some(from_host::Kind::EpochSpawned(EpochSpawned { ref error, .. }))
                        if error.is_empty()
                ));
            };

            // Epoch 2 (compatible cross-layout TP2 vs TP1): sees Epoch 1 (epoch 10).
            let mut launch2 = test_launch(2, 20);
            launch2.deployment = "dep-a".to_owned();
            launch2.engine_config.kv_cache.prefix_caching = true;
            launch2.engine_config.parallel.tensor_parallel_size =
                NonZeroUsize::new(2).expect("non-zero");
            spawn(&mut daemon, 1, &launch2);

            // Epoch 3 (compatible cross-layout): sees [20, 10] ordered newest predecessor first.
            let mut launch3 = test_launch(3, 30);
            launch3.deployment = "dep-a".to_owned();
            launch3.engine_config.kv_cache.prefix_caching = true;
            spawn(&mut daemon, 2, &launch3);

            // Epoch 4 (incompatible KV dtype): must discover zero predecessors and must not be
            // discovered by subsequent compatible epochs.
            let mut launch4 = test_launch(4, 40);
            launch4.deployment = "dep-a".to_owned();
            launch4.engine_config.kv_cache.prefix_caching = true;
            launch4.engine_config.kv_cache.dtype =
                Some(proto::request::PrefixCacheDtype::Float8E4m3Fn);
            spawn(&mut daemon, 3, &launch4);

            // Epoch 5 (prefix_caching disabled): must discover zero predecessors.
            let mut launch5 = test_launch(5, 50);
            launch5.deployment = "dep-a".to_owned();
            launch5.engine_config.kv_cache.prefix_caching = false;
            spawn(&mut daemon, 4, &launch5);

            // Epoch 6 (different deployment): must discover zero predecessors.
            let mut launch6 = test_launch(6, 60);
            launch6.deployment = "dep-b".to_owned();
            launch6.engine_config.kv_cache.prefix_caching = true;
            spawn(&mut daemon, 5, &launch6);

            // Retire Epoch 2 (`engine = 2, epoch = 20`) and verify it is removed from `ActiveEpochs`.
            daemon
                .deliver(&ToHost {
                    kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                        engine: 2,
                        reason: "retire predecessor".to_owned(),
                    })),
                })
                .expect("stop epoch 2");
            let ex2: FromHost = daemon
                .recv(Duration::from_secs(5))
                .expect("recv ex2")
                .expect("ex2");
            assert!(matches!(
                ex2.kind,
                Some(from_host::Kind::EpochExited(EpochExited {
                    engine: 2,
                    code: 0,
                    ..
                }))
            ));

            // Epoch 7 (compatible with dep-a): must see [30, 10] — neither retired 20 nor
            // incompatible 40/50/60.
            let mut launch7 = test_launch(7, 70);
            launch7.deployment = "dep-a".to_owned();
            launch7.engine_config.kv_cache.prefix_caching = true;
            spawn(&mut daemon, 6, &launch7);

            let snap = lock(&observed).clone();
            assert_eq!(snap.get(&1), Some(&vec![]));
            assert_eq!(snap.get(&2), Some(&vec![10]));
            assert_eq!(snap.get(&3), Some(&vec![20, 10]));
            assert_eq!(snap.get(&4), Some(&vec![]));
            assert_eq!(snap.get(&5), Some(&vec![]));
            assert_eq!(snap.get(&6), Some(&vec![]));
            assert_eq!(snap.get(&7), Some(&vec![30, 10]));

            // Cleanly stop all remaining epochs.
            for engine in [1_u64, 3, 4, 5, 6, 7] {
                daemon
                    .deliver(&ToHost {
                        kind: Some(to_host::Kind::StopEpoch(proto::process::StopEpoch {
                            engine,
                            reason: "done".to_owned(),
                        })),
                    })
                    .expect("stop remaining epoch");
                let ex: FromHost = daemon
                    .recv(Duration::from_secs(5))
                    .expect("recv EpochExited")
                    .expect("EpochExited");
                assert!(matches!(
                    ex.kind,
                    Some(from_host::Kind::EpochExited(EpochExited { code: 0, .. }))
                ));
            }

            host_thread
                .join()
                .expect("join host")
                .expect("clean process exit");
        })
    }

    #[test]
    fn active_epochs_merges_multi_dp_engines_of_same_predecessor_epoch() {
        let active = ActiveEpochs::default();
        let mut cfg = test_launch(1, 1).engine_config;
        cfg.kv_cache.prefix_caching = true;
        let compat = PrefixCompatibility::of(&cfg);

        // Register 4 DP replicas belonging to predecessor `epoch = 1` (`engine = 1..=4`), plus
        // 1 older compatible replica at `epoch = 0` (`engine = 99`), and 1 target at `epoch = 2`.
        let mut rxs = Vec::new();
        for engine in 1_u64..=4 {
            let key = ("pd-dep".to_owned(), 1, engine);
            active.register(key.clone(), compat.clone());
            let (tx, rx) = crossbeam_channel::unbounded();
            active.publish_schedulers(&key, vec![tx]);
            rxs.push((engine, rx));
        }
        let older_key = ("pd-dep".to_owned(), 0, 99);
        active.register(older_key.clone(), compat.clone());
        let (older_tx, _older_rx) = crossbeam_channel::unbounded();
        active.publish_schedulers(&older_key, vec![older_tx]);

        let target_key = ("pd-dep".to_owned(), 2, 5);
        active.register(target_key.clone(), compat);

        let preds = active.compatible_predecessors(&target_key);
        assert_eq!(preds.len(), 2, "must group by distinct pred_epoch");
        assert_eq!(preds[0].0, 1, "newest predecessor epoch comes first");
        assert_eq!(
            preds[0].1.len(),
            4,
            "all 4 DP replicas of epoch 1 must be merged into one scheduler list"
        );
        assert_eq!(preds[1].0, 0);
        assert_eq!(preds[1].1.len(), 1);

        // Verify every merged sender reaches its distinct DP replica inbox in `engine` order.
        for (sender, (_engine, rx)) in preds[0].1.iter().zip(&rxs) {
            sender
                .send(crate::scheduler::Message::Relist)
                .expect("send to merged DP replica");
            assert!(matches!(
                rx.try_recv(),
                Ok(crate::scheduler::Message::Relist)
            ));
        }

        // Removing one DP replica shrinks only that replica while retaining the remaining 3.
        active.remove(&("pd-dep".to_owned(), 1, 2));
        let preds_after = active.compatible_predecessors(&target_key);
        assert_eq!(preds_after[0].0, 1);
        assert_eq!(preds_after[0].1.len(), 3);
    }

    #[test]
    fn resolve_host_devices_preserves_configured_ordinals_and_refuses_empty_cuda_devices() {
        let mut launch = test_launch(1, 1);
        launch.devices = vec![0, 2];
        assert_eq!(
            resolve_host_devices(DeviceKind::Cuda, &launch).unwrap(),
            vec![DeviceId(0), DeviceId(2)]
        );

        // When no CUDA devices are visible (e.g. CUDA_VISIBLE_DEVICES=), an empty launch device
        // list must fail explicitly rather than falling back to an empty-device CudaRuntime.
        if DeviceId::none_visible() {
            launch.devices.clear();
            let err = resolve_host_devices(DeviceKind::Cuda, &launch).unwrap_err();
            assert!(
                err.to_string().contains("at least one visible CUDA device"),
                "unexpected error: {err:#}"
            );
        }
    }

    #[test]
    fn active_epochs_predecessor_kv_compatible_rejects_different_weights() {
        let active = ActiveEpochs::default();

        let mut cfg_a = test_launch(1, 1).engine_config;
        cfg_a.model.model = "/models/qwen3-base".to_owned();
        cfg_a.kv_cache.prefix_caching = false;
        let compat_a = PrefixCompatibility::of(&cfg_a);

        // No predecessor registered yet -> `true` (allows cross-process / initial start).
        let target_only = ("dep-kv".to_owned(), 1, 1);
        active.register(target_only.clone(), compat_a.clone());
        assert!(active.predecessor_kv_compatible(&target_only));

        // Epoch 2 with different model weights -> `false` (skip incompatible `precopy_beside`).
        let mut cfg_b = cfg_a.clone();
        cfg_b.model.model = "/models/qwen3-rl-iter335".to_owned();
        let target_diff_weights = ("dep-kv".to_owned(), 2, 2);
        active.register(target_diff_weights.clone(), PrefixCompatibility::of(&cfg_b));
        assert!(!active.predecessor_kv_compatible(&target_diff_weights));

        // Epoch 3 with same weights as Epoch 1 (even with `prefix_caching == false`) -> `true`.
        let target_same_weights = ("dep-kv".to_owned(), 3, 3);
        active.register(target_same_weights.clone(), compat_a);
        assert!(active.predecessor_kv_compatible(&target_same_weights));

        // Different KV dtype -> `false` against predecessors with default KV dtype.
        let mut cfg_fp8 = cfg_a.clone();
        cfg_fp8.kv_cache.dtype = Some(proto::request::PrefixCacheDtype::Float8E4m3Fn);
        let target_diff_kv_dtype = ("dep-kv".to_owned(), 4, 4);
        active.register(
            target_diff_kv_dtype.clone(),
            PrefixCompatibility::of(&cfg_fp8),
        );
        assert!(!active.predecessor_kv_compatible(&target_diff_kv_dtype));
    }

    #[test]
    fn active_epochs_latest_predecessor_and_target_engines_cover_dp_and_incompatible() {
        let active = ActiveEpochs::default();

        let mut cfg_v1 = test_launch(1, 1).engine_config;
        cfg_v1.model.model = "/models/qwen3-v1".to_owned();
        cfg_v1.kv_cache.prefix_caching = false;
        let compat_v1 = PrefixCompatibility::of(&cfg_v1);

        // Older epoch 1 (single engine) and newest predecessor epoch 2 (2 DP engines, different
        // weights/dtype from target epoch 3), plus an unrelated deployment at epoch 99.
        let old_key = ("dep-step".to_owned(), 1, 1);
        active.register(old_key.clone(), compat_v1.clone());
        let (old_tx, _old_rx) = crossbeam_channel::unbounded();
        active.publish_schedulers(&old_key, vec![old_tx]);

        let mut dp_rxs = Vec::new();
        for engine in [10_u64, 11] {
            let key = ("dep-step".to_owned(), 2, engine);
            active.register(key.clone(), compat_v1.clone());
            let (tx, rx) = crossbeam_channel::unbounded();
            active.publish_schedulers(&key, vec![tx]);
            dp_rxs.push(rx);
        }

        let other_dep = ("dep-other".to_owned(), 99, 99);
        active.register(other_dep.clone(), compat_v1);
        let (other_tx, _other_rx) = crossbeam_channel::unbounded();
        active.publish_schedulers(&other_dep, vec![other_tx]);

        // Register 3 sibling DP target engines under `(dep-step, epoch=3)` with different weights.
        let mut cfg_v2 = cfg_v1;
        cfg_v2.model.model = "/models/qwen3-v2".to_owned();
        let compat_v2 = PrefixCompatibility::of(&cfg_v2);
        for engine in [20_u64, 21, 22] {
            active.register(("dep-step".to_owned(), 3, engine), compat_v2.clone());
        }

        let target_key = ("dep-step".to_owned(), 3, 20);
        let latest = active.latest_predecessor_schedulers(&target_key);
        assert_eq!(
            latest.len(),
            2,
            "must merge only newest predecessor epoch's DP engines even when weights differ"
        );
        for (sender, rx) in latest.iter().zip(&dp_rxs) {
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            sender
                .send(crate::scheduler::Message::ActiveRequests(reply_tx))
                .expect("send ActiveRequests");
            match rx.try_recv() {
                Ok(crate::scheduler::Message::ActiveRequests(tx)) => tx.send(7).unwrap(),
                other => panic!("expected ActiveRequests, got {other:?}"),
            }
            assert_eq!(reply_rx.try_recv(), Ok(7));
        }
        assert_eq!(active.target_epoch_engines(&target_key), 3);
    }
}

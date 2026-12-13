//! Engine-side client for cluster-wide GPU collective execution leases.
//!
//! Coordinates multi-GPU (`world_size >= 2`) collective execution groups (`Route`, `ExpertUnion`,
//! and cross-process `Sanitizer` sessions) against the leader daemon's Verus-verified
//! [`hlse_core::graph_lease::CollectiveLease`] arbiter over the existing `INTERFACE_PROCESS`
//! connection (`egress::DaemonLink` outbound, `daemon::read_commands` inbound — completely
//! decoupled from `EpochLoop`).
//!
//! Lock hierarchy: `CollectiveLease (-1) < Route::next / LaunchBarrier (0) < DeviceWindow (1) <
//! CapturePlan (2) < GraphDriver (3) < DriverGate (4) < CUDA driver`. Every blocking wait checks
//! `platform::driver_gate::check_enter_launch_barrier()` first so no thread holding a CUDA
//! driver/capture/window gate can ever wait on a collective lease.
//!
//! Steady-state fast path: when a registered group owns its GPU set exclusively (`Exclusive`),
//! [`CollectiveLeaseHolder::acquire_step`] takes a local uncontended count increment with zero
//! RPCs and preserves full pipeline overlap. Whenever an overlapping multi-GPU group registers on
//! any host or OS process, the arbiter revokes fast-path exclusivity; in-flight fast-path batches
//! drain and report `Yielded`, after which overlapping steps acquire and release per-step leases
//! strictly across GPU completion (`Event<Completed>`). Once overlap ends, the surviving holder is
//! automatically promoted back to `Exclusive`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use proto::process::{
    CollectiveLeaseAcquireStep, CollectiveLeaseEvent, CollectiveLeaseRegister,
    CollectiveLeaseReleaseStep, CollectiveLeaseRequest, CollectiveLeaseUnregister,
    CollectiveLeaseYielded, GpuRef, collective_lease_event, collective_lease_request,
};
use service::{lock, wait};

use super::host::CancelSignal;
use crate::error::{Error, Result};
use crate::process::ingress::egress::DaemonLink;

/// Outbound transport for [`CollectiveLeaseRequest`] frames (production [`DaemonLink`] or in-memory
/// test harness).
pub(crate) trait LeaseTransport: Send + Sync {
    fn send(&self, request: CollectiveLeaseRequest) -> std::result::Result<(), String>;
}

impl LeaseTransport for DaemonLink {
    fn send(&self, request: CollectiveLeaseRequest) -> std::result::Result<(), String> {
        self.send_collective_lease(request)
    }
}

/// Process-link client multiplexing GPU collective lease events for one engine's holders.
pub(crate) struct CollectiveLeaseClient {
    transport: Arc<dyn LeaseTransport>,
    next_holder: AtomicU64,
    holders: Mutex<HashMap<u64, Arc<HolderInner>>>,
    closed: AtomicBool,
}

impl CollectiveLeaseClient {
    /// Creates a new collective lease client bound to `transport`.
    pub(crate) fn new(transport: Arc<dyn LeaseTransport>) -> Arc<Self> {
        Arc::new(Self {
            transport,
            next_holder: AtomicU64::new(1),
            holders: Mutex::new(HashMap::new()),
            closed: AtomicBool::new(false),
        })
    }

    /// Creates a holder for the multi-GPU set `gpus` (initially inactive until `activate` or the
    /// first `acquire_step`).
    pub(crate) fn holder(self: &Arc<Self>, gpus: Vec<(String, u32)>) -> Arc<CollectiveLeaseHolder> {
        let id = self.next_holder.fetch_add(1, Ordering::Relaxed);
        let gpus = gpus
            .into_iter()
            .map(|(host, device)| GpuRef { host, device })
            .collect();
        let inner = Arc::new(HolderInner {
            id,
            gpus,
            client: Arc::clone(self),
            state: Mutex::new(HolderState::new()),
            changed: Condvar::new(),
        });
        lock(&self.holders).insert(id, Arc::clone(&inner));
        Arc::new(CollectiveLeaseHolder { inner })
    }

    /// Dispatches one inbound [`CollectiveLeaseEvent`] received on `daemon::read_commands` directly
    /// to its target holder without traversing `EpochLoop`.
    pub(crate) fn handle_event(&self, event: CollectiveLeaseEvent) {
        let Some(kind) = event.kind else {
            return;
        };
        let holder_id = match &kind {
            collective_lease_event::Kind::Registered(m) => m.holder,
            collective_lease_event::Kind::RevokeExclusive(m) => m.holder,
            collective_lease_event::Kind::GrantExclusive(m) => m.holder,
            collective_lease_event::Kind::StepGranted(m) => m.holder,
        };
        let target = lock(&self.holders).get(&holder_id).cloned();
        if let Some(holder) = target {
            holder.apply_event(kind);
        }
    }

    /// Re-registers every active holder after a leader handover attaches a fresh process link.
    pub(crate) fn on_reconnect(&self) {
        self.closed.store(false, Ordering::Release);
        let active: Vec<Arc<HolderInner>> = lock(&self.holders).values().cloned().collect();
        for holder in active {
            holder.reregister_after_reconnect();
        }
    }

    /// Marks the link closed and wakes every waiting holder so teardown never blocks on a lost
    /// leader daemon.
    pub(crate) fn on_disconnect(&self) {
        self.closed.store(true, Ordering::Release);
        let holders: Vec<Arc<HolderInner>> = lock(&self.holders).values().cloned().collect();
        for holder in holders {
            let mut state = lock(&holder.state);
            state.closed = true;
            state.outbound.clear();
            state.pending_seq = None;
            state.granted_seq = None;
            if state.mode == LocalMode::Registering {
                state.mode = LocalMode::Inactive;
            }
            holder.changed.notify_all();
        }
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn send(&self, kind: collective_lease_request::Kind) -> std::result::Result<(), String> {
        self.transport
            .send(CollectiveLeaseRequest { kind: Some(kind) })
    }

    fn remove_holder(&self, id: u64) {
        lock(&self.holders).remove(&id);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalMode {
    Inactive,
    Registering,
    Exclusive,
    Revoking,
    Contended,
}

struct HolderState {
    mode: LocalMode,
    /// Number of fast-path (or superseded pre-reconnect) batches currently executing on GPU.
    in_flight: usize,
    /// Monotonic sequence number for `AcquireStep` requests.
    next_seq: u64,
    /// Active contended step lease currently held on GPU for `epoch_gen`.
    active_seq: Option<u64>,
    /// Queued contended step lease waiting for `StepGranted` for `epoch_gen`.
    pending_seq: Option<u64>,
    /// Sequence number most recently granted by `StepGranted` for `pending_seq`.
    granted_seq: Option<u64>,
    /// True once the process link closed or the holder was dropped.
    closed: bool,
    /// Monotonic connection generation incremented on reconnect so a send failure from a dead
    /// pre-reconnect link never closes a freshly attached link.
    conn_gen: u64,
    /// Monotonic registration/connection epoch incremented on `deactivate` and reconnect so stale
    /// `GuardKind::Contended` tokens release GPU occupancy without emitting stale `ReleaseStep`
    /// frames against a newer registration.
    epoch_gen: u64,
    /// Strictly FIFO outbound wire queue populated atomically under `HolderInner::state` alongside
    /// every state transition. Guarantees that concurrent threads (such as worker
    /// `release_contended` vs scheduler `acquire_step`, `Yielded` vs `AcquireStep`, or
    /// `Unregister` vs `Register`) never invert frame order on the daemon control link.
    outbound: VecDeque<collective_lease_request::Kind>,
    /// True while one thread is actively draining `outbound` via [`LeaseTransport::send`] outside
    /// `HolderInner::state` (preventing both wire-order inversion and re-entrant self-deadlock on
    /// synchronous in-memory test transports).
    flushing: bool,
    /// Deduplicated [`CancelSignal::id`] values that already hold a `Weak<HolderInner>` waker.
    cancel_ids: Vec<u64>,
}

impl HolderState {
    const fn new() -> Self {
        Self {
            mode: LocalMode::Inactive,
            in_flight: 0,
            next_seq: 1,
            active_seq: None,
            pending_seq: None,
            granted_seq: None,
            closed: false,
            conn_gen: 0,
            epoch_gen: 0,
            outbound: VecDeque::new(),
            flushing: false,
            cancel_ids: Vec::new(),
        }
    }
}

struct HolderInner {
    id: u64,
    gpus: Vec<GpuRef>,
    client: Arc<CollectiveLeaseClient>,
    state: Mutex<HolderState>,
    changed: Condvar,
}

impl HolderInner {
    /// Drains `state.outbound` in strict FIFO order without holding `self.state` across
    /// [`LeaseTransport::send`]. Only one thread flushes at a time; concurrent callers that
    /// enqueue while a flush is active rely on the active flusher to drain their frames in order.
    fn flush_outbound(&self) {
        let mut holding = false;
        loop {
            let (req, send_gen) = {
                let mut state = lock(&self.state);
                if !holding {
                    if state.flushing {
                        return;
                    }
                    state.flushing = true;
                    holding = true;
                }
                if state.closed {
                    state.outbound.clear();
                    state.flushing = false;
                    return;
                }
                let Some(req) = state.outbound.pop_front() else {
                    state.flushing = false;
                    return;
                };
                (req, state.conn_gen)
            };

            if self.client.send(req).is_err() {
                let mut state = lock(&self.state);
                if state.conn_gen == send_gen {
                    state.closed = true;
                    state.outbound.clear();
                    state.pending_seq = None;
                    state.granted_seq = None;
                    if state.mode == LocalMode::Registering {
                        state.mode = LocalMode::Inactive;
                    }
                    self.changed.notify_all();
                    state.flushing = false;
                    return;
                }
                // Transport reconnected while sending on the superseded link; continue draining
                // fresh requests queued for the new connection generation.
            }
        }
    }

    /// Registers at most one `Weak<HolderInner>` cancellation waker per distinct [`CancelSignal`]
    /// so repeated contended steps never accumulate closures or keep dropped holders alive.
    fn register_cancel(self: &Arc<Self>, cancel: &CancelSignal) {
        let cancel_id = cancel.id();
        {
            let mut state = lock(&self.state);
            if state.cancel_ids.contains(&cancel_id) {
                return;
            }
            state.cancel_ids.push(cancel_id);
        }
        let weak = Arc::downgrade(self);
        cancel.on_cancel(move || {
            if let Some(inner) = weak.upgrade() {
                let _guard = lock(&inner.state);
                inner.changed.notify_all();
            }
        });
    }

    fn apply_event(&self, kind: collective_lease_event::Kind) {
        let should_flush = {
            let mut state = lock(&self.state);
            let mut send_yielded = false;
            match kind {
                collective_lease_event::Kind::Registered(msg) => {
                    if state.mode == LocalMode::Registering {
                        state.mode = if msg.exclusive {
                            LocalMode::Exclusive
                        } else {
                            LocalMode::Contended
                        };
                        self.changed.notify_all();
                    }
                }
                collective_lease_event::Kind::RevokeExclusive(_) => {
                    if state.mode == LocalMode::Exclusive {
                        if state.in_flight == 0 {
                            state.mode = LocalMode::Contended;
                            send_yielded = true;
                        } else {
                            state.mode = LocalMode::Revoking;
                        }
                        self.changed.notify_all();
                    }
                }
                collective_lease_event::Kind::GrantExclusive(_) => {
                    if matches!(state.mode, LocalMode::Contended | LocalMode::Registering)
                        && state.active_seq.is_none()
                    {
                        state.mode = LocalMode::Exclusive;
                        state.pending_seq = None;
                        state.granted_seq = None;
                        self.changed.notify_all();
                    }
                }
                collective_lease_event::Kind::StepGranted(msg) => {
                    if state.pending_seq == Some(msg.seq) {
                        state.granted_seq = Some(msg.seq);
                        self.changed.notify_all();
                    }
                }
            }
            if send_yielded && !state.closed {
                state
                    .outbound
                    .push_back(collective_lease_request::Kind::Yielded(
                        CollectiveLeaseYielded { holder: self.id },
                    ));
                true
            } else {
                false
            }
        };
        if should_flush {
            self.flush_outbound();
        }
    }

    fn reregister_after_reconnect(&self) {
        let should_flush = {
            let mut state = lock(&self.state);
            state.conn_gen = state.conn_gen.wrapping_add(1);
            state.epoch_gen = state.epoch_gen.wrapping_add(1);
            state.closed = false;
            state.outbound.clear();
            // A contended step that was executing on GPU before leader handover is unknown to the
            // new arbiter; carry its live GPU occupancy in `in_flight` so `RevokeExclusive` still
            // drains it before `Yielded` and `GrantExclusive` on the new arbiter is never ignored.
            if state.active_seq.take().is_some() {
                state.in_flight += 1;
            }
            state.pending_seq = None;
            state.granted_seq = None;
            self.changed.notify_all();
            if state.mode == LocalMode::Inactive {
                false
            } else {
                state.mode = LocalMode::Registering;
                state
                    .outbound
                    .push_back(collective_lease_request::Kind::Register(
                        CollectiveLeaseRegister {
                            holder: self.id,
                            gpus: self.gpus.clone(),
                        },
                    ));
                true
            }
        };
        if should_flush {
            self.flush_outbound();
        }
    }

    fn release_fast_path(&self) {
        let should_flush = {
            let mut state = lock(&self.state);
            state.in_flight = state.in_flight.saturating_sub(1);
            if state.mode == LocalMode::Revoking && state.in_flight == 0 {
                state.mode = LocalMode::Contended;
                let send = !state.closed;
                if send {
                    state
                        .outbound
                        .push_back(collective_lease_request::Kind::Yielded(
                            CollectiveLeaseYielded { holder: self.id },
                        ));
                }
                self.changed.notify_all();
                send
            } else {
                if state.in_flight == 0 {
                    self.changed.notify_all();
                }
                false
            }
        };
        if should_flush {
            self.flush_outbound();
        }
    }

    fn release_contended(&self, seq: u64, epoch_gen: u64) {
        let should_flush = {
            let mut state = lock(&self.state);
            if state.epoch_gen != epoch_gen {
                // Guard outlived a reconnect or deactivate, which moved its live GPU occupancy
                // into `in_flight`. Drain that occupancy without emitting a stale `ReleaseStep`.
                state.in_flight = state.in_flight.saturating_sub(1);
                if state.mode == LocalMode::Revoking && state.in_flight == 0 {
                    state.mode = LocalMode::Contended;
                    let send = !state.closed;
                    if send {
                        state
                            .outbound
                            .push_back(collective_lease_request::Kind::Yielded(
                                CollectiveLeaseYielded { holder: self.id },
                            ));
                    }
                    self.changed.notify_all();
                    send
                } else {
                    if state.in_flight == 0 {
                        self.changed.notify_all();
                    }
                    false
                }
            } else {
                let cleared_active = state.active_seq == Some(seq);
                let cleared_pending = state.pending_seq == Some(seq);
                if cleared_active {
                    state.active_seq = None;
                }
                if cleared_pending {
                    state.pending_seq = None;
                    state.granted_seq = None;
                }
                let send = state.mode != LocalMode::Inactive && !state.closed;
                if send {
                    state
                        .outbound
                        .push_back(collective_lease_request::Kind::ReleaseStep(
                            CollectiveLeaseReleaseStep {
                                holder: self.id,
                                seq,
                            },
                        ));
                }
                if cleared_active || cleared_pending {
                    self.changed.notify_all();
                }
                send
            }
        };
        if should_flush {
            self.flush_outbound();
        }
    }
}

/// Handle representing one coupled multi-GPU collective group's membership in the cluster-wide
/// GPU collective lease arbiter.
pub(crate) struct CollectiveLeaseHolder {
    inner: Arc<HolderInner>,
}

impl Drop for CollectiveLeaseHolder {
    fn drop(&mut self) {
        self.deactivate();
        self.inner.client.remove_holder(self.inner.id);
    }
}

impl CollectiveLeaseHolder {
    /// Registers this holder with the leader daemon and waits for initial `Registered`
    /// classification (`Exclusive` or `Contended`).
    ///
    /// Safe to call multiple times; no-op when already registered or when the link is closed.
    pub(crate) fn activate(&self, cancel: Option<&CancelSignal>) -> Result<()> {
        if self.inner.client.is_closed() {
            return Ok(());
        }
        platform::driver_gate::check_enter_launch_barrier().map_err(|err| {
            Error::Invariant(format!(
                "collective lease activate violated lock order: {err:?}"
            ))
        })?;
        let send_register = {
            let mut state = lock(&self.inner.state);
            if state.closed {
                return Ok(());
            }
            match state.mode {
                LocalMode::Inactive => {
                    state.mode = LocalMode::Registering;
                    state
                        .outbound
                        .push_back(collective_lease_request::Kind::Register(
                            CollectiveLeaseRegister {
                                holder: self.inner.id,
                                gpus: self.inner.gpus.clone(),
                            },
                        ));
                    true
                }
                LocalMode::Registering => false,
                LocalMode::Exclusive | LocalMode::Revoking | LocalMode::Contended => {
                    return Ok(());
                }
            }
        };
        if send_register {
            self.inner.flush_outbound();
        }

        if let Some(sig) = cancel {
            self.inner.register_cancel(sig);
        }

        let mut state = lock(&self.inner.state);
        while state.mode == LocalMode::Registering && !state.closed {
            if cancel.is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::State("collective lease activation cancelled"));
            }
            state = wait(&self.inner.changed, state);
        }
        Ok(())
    }

    /// Unregisters this holder from the leader daemon so surviving overlapping holders immediately
    /// return to `Exclusive` fast-path mode.
    pub(crate) fn deactivate(&self) {
        let should_flush = {
            let mut state = lock(&self.inner.state);
            let was_registered = state.mode != LocalMode::Inactive;
            state.mode = LocalMode::Inactive;
            state.epoch_gen = state.epoch_gen.wrapping_add(1);
            if state.active_seq.take().is_some() {
                state.in_flight += 1;
            }
            state.pending_seq = None;
            state.granted_seq = None;
            let send = was_registered && !state.closed;
            if send {
                state
                    .outbound
                    .push_back(collective_lease_request::Kind::Unregister(
                        CollectiveLeaseUnregister {
                            holder: self.inner.id,
                        },
                    ));
            }
            self.inner.changed.notify_all();
            send
        };
        if should_flush {
            self.inner.flush_outbound();
        }
    }

    /// Attempts a non-blocking fast-path acquisition when this holder currently owns `Exclusive`
    /// access to its GPU set. Returns `None` if inactive, revoking, or contended.
    pub(crate) fn try_acquire_fast(&self) -> Option<StepLeaseGuard> {
        let mut state = lock(&self.inner.state);
        if state.closed {
            return Some(StepLeaseGuard::detached());
        }
        if state.mode == LocalMode::Exclusive {
            state.in_flight += 1;
            return Some(StepLeaseGuard {
                kind: GuardKind::FastPath(Arc::clone(&self.inner)),
            });
        }
        None
    }

    /// Acquires exclusive GPU collective execution for one step of this holder.
    ///
    /// - Under `Exclusive` fast path: zero RPCs, full pipeline overlap.
    /// - Under `Revoking` / `Contended`: blocks (at lock rank `-1`, outside all driver/route locks)
    ///   until the leader daemon grants exclusive GPU access for this step.
    ///
    /// The returned [`StepLeaseGuard`] MUST be held until every participating rank completes GPU
    /// execution of the step (`Event<Completed>`), or dropped immediately on early error/abort.
    pub(crate) fn acquire_step(&self, cancel: Option<&CancelSignal>) -> Result<StepLeaseGuard> {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::State("collective step lease cancelled"));
        }
        if self.inner.client.is_closed() {
            return Ok(StepLeaseGuard::detached());
        }
        platform::driver_gate::check_enter_launch_barrier().map_err(|err| {
            Error::Invariant(format!(
                "collective step lease acquire violated lock order: {err:?}"
            ))
        })?;

        // Fast-path check without cloning or registering callbacks when already Exclusive.
        {
            let mut state = lock(&self.inner.state);
            if state.closed {
                return Ok(StepLeaseGuard::detached());
            }
            if state.mode == LocalMode::Exclusive {
                state.in_flight += 1;
                return Ok(StepLeaseGuard {
                    kind: GuardKind::FastPath(Arc::clone(&self.inner)),
                });
            }
        }

        // Lazily activate if the first step arrives before explicit Promote activation.
        self.activate(cancel)?;

        if let Some(sig) = cancel {
            self.inner.register_cancel(sig);
        }

        loop {
            if cancel.is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::State("collective step lease cancelled"));
            }
            let (seq_to_send, epoch_gen) = {
                let mut state = lock(&self.inner.state);
                if state.closed {
                    return Ok(StepLeaseGuard::detached());
                }
                match state.mode {
                    LocalMode::Inactive => {
                        drop(state);
                        self.activate(cancel)?;
                        continue;
                    }
                    LocalMode::Registering | LocalMode::Revoking => {
                        drop(wait(&self.inner.changed, state));
                        continue;
                    }
                    LocalMode::Exclusive => {
                        state.in_flight += 1;
                        return Ok(StepLeaseGuard {
                            kind: GuardKind::FastPath(Arc::clone(&self.inner)),
                        });
                    }
                    LocalMode::Contended => {
                        if state.in_flight > 0
                            || state.active_seq.is_some()
                            || state.pending_seq.is_some()
                        {
                            drop(wait(&self.inner.changed, state));
                            continue;
                        }
                        let seq = state.next_seq;
                        state.next_seq = state.next_seq.wrapping_add(1).max(1);
                        state.pending_seq = Some(seq);
                        state.granted_seq = None;
                        let epoch_gen = state.epoch_gen;
                        state
                            .outbound
                            .push_back(collective_lease_request::Kind::AcquireStep(
                                CollectiveLeaseAcquireStep {
                                    holder: self.inner.id,
                                    seq,
                                },
                            ));
                        (seq, epoch_gen)
                    }
                }
            };

            self.inner.flush_outbound();

            let mut state = lock(&self.inner.state);
            loop {
                if state.closed {
                    if state.pending_seq == Some(seq_to_send) {
                        state.pending_seq = None;
                        state.granted_seq = None;
                    }
                    return Ok(StepLeaseGuard::detached());
                }
                if state.granted_seq == Some(seq_to_send) && state.epoch_gen == epoch_gen {
                    state.pending_seq = None;
                    state.granted_seq = None;
                    state.active_seq = Some(seq_to_send);
                    return Ok(StepLeaseGuard {
                        kind: GuardKind::Contended {
                            inner: Arc::clone(&self.inner),
                            seq: seq_to_send,
                            epoch_gen,
                        },
                    });
                }
                if state.mode == LocalMode::Exclusive && state.active_seq.is_none() {
                    state.pending_seq = None;
                    state.granted_seq = None;
                    state.in_flight += 1;
                    return Ok(StepLeaseGuard {
                        kind: GuardKind::FastPath(Arc::clone(&self.inner)),
                    });
                }
                if state.mode == LocalMode::Inactive {
                    return Err(Error::State(
                        "collective lease deactivated while waiting for step grant",
                    ));
                }
                if state.pending_seq != Some(seq_to_send) || state.epoch_gen != epoch_gen {
                    // Reconnected while waiting: retry cleanly.
                    break;
                }
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    state.pending_seq = None;
                    state.granted_seq = None;
                    let send_release = state.mode != LocalMode::Inactive && !state.closed;
                    if send_release {
                        state
                            .outbound
                            .push_back(collective_lease_request::Kind::ReleaseStep(
                                CollectiveLeaseReleaseStep {
                                    holder: self.inner.id,
                                    seq: seq_to_send,
                                },
                            ));
                    }
                    self.inner.changed.notify_all();
                    drop(state);
                    if send_release {
                        self.inner.flush_outbound();
                    }
                    return Err(Error::State("collective step lease cancelled"));
                }
                state = wait(&self.inner.changed, state);
            }
        }
    }
}

enum GuardKind {
    Detached,
    FastPath(Arc<HolderInner>),
    Contended {
        inner: Arc<HolderInner>,
        seq: u64,
        epoch_gen: u64,
    },
}

/// RAII token holding cluster-wide GPU collective execution ownership across one multi-GPU step.
pub(crate) struct StepLeaseGuard {
    kind: GuardKind,
}

impl StepLeaseGuard {
    const fn detached() -> Self {
        Self {
            kind: GuardKind::Detached,
        }
    }

    /// Whether this guard was acquired via the uncontended `Exclusive` fast path (or detached).
    #[cfg(test)]
    pub(crate) fn is_fast_path(&self) -> bool {
        matches!(self.kind, GuardKind::Detached | GuardKind::FastPath(_))
    }
}

impl Drop for StepLeaseGuard {
    fn drop(&mut self) {
        match std::mem::replace(&mut self.kind, GuardKind::Detached) {
            GuardKind::Detached => {}
            GuardKind::FastPath(inner) => inner.release_fast_path(),
            GuardKind::Contended {
                inner,
                seq,
                epoch_gen,
            } => inner.release_contended(seq, epoch_gen),
        }
    }
}

/// Countdown tracker that holds a [`StepLeaseGuard`] across a multi-rank `Submission` and drops it
/// immediately when the final executing rank completes GPU execution (independent of scheduler
/// polling).
pub(crate) struct StepLeaseTracker {
    remaining: AtomicUsize,
    guard: Mutex<Option<StepLeaseGuard>>,
}

impl StepLeaseTracker {
    /// Creates a tracker expecting `parts` executing ranks to finish before dropping `guard`.
    /// When `parts == 0`, drops `guard` immediately.
    pub(crate) fn new(parts: usize, guard: StepLeaseGuard) -> Arc<Self> {
        let initial = if parts == 0 {
            drop(guard);
            None
        } else {
            Some(guard)
        };
        Arc::new(Self {
            remaining: AtomicUsize::new(parts),
            guard: Mutex::new(initial),
        })
    }

    /// Notes that one executing rank completed GPU execution; drops the lease when the last rank
    /// finishes.
    pub(crate) fn part_finished(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            drop(lock(&self.guard).take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    use hlse_core::graph_lease::{
        CollectiveLease, CollectiveLeaseInput, CollectiveLeaseOutput, GpuId, HolderId,
    };
    use hlse_core::machine::Machine;
    use proto::process::{
        CollectiveLeaseGrantExclusive, CollectiveLeaseRegistered, CollectiveLeaseRevokeExclusive,
        CollectiveLeaseStepGranted,
    };

    struct InMemoryArbiter {
        machine: CollectiveLease,
        gpu_ids: BTreeMap<(String, u32), GpuId>,
        next_gpu: GpuId,
        client_to_global: BTreeMap<(u64, u64), HolderId>,
        global_to_client: BTreeMap<HolderId, (u64, u64)>,
        next_holder: HolderId,
        clients: BTreeMap<u64, Arc<CollectiveLeaseClient>>,
        rpc_count: AtomicU64,
    }

    impl InMemoryArbiter {
        fn new() -> Arc<Mutex<Self>> {
            Arc::new(Mutex::new(Self {
                machine: CollectiveLease::new(),
                gpu_ids: BTreeMap::new(),
                next_gpu: 1,
                client_to_global: BTreeMap::new(),
                global_to_client: BTreeMap::new(),
                next_holder: 1,
                clients: BTreeMap::new(),
                rpc_count: AtomicU64::new(0),
            }))
        }

        fn intern_gpu(&mut self, host: String, device: u32) -> GpuId {
            if let Some(&id) = self.gpu_ids.get(&(host.clone(), device)) {
                return id;
            }
            let id = self.next_gpu;
            self.next_gpu += 1;
            self.gpu_ids.insert((host, device), id);
            id
        }

        fn dispatch(
            arbiter: &Arc<Mutex<Self>>,
            conn: u64,
            request: CollectiveLeaseRequest,
        ) -> Result<()> {
            let outbound: Vec<(Arc<CollectiveLeaseClient>, CollectiveLeaseEvent)> = {
                let mut guard = lock(arbiter);
                guard.rpc_count.fetch_add(1, Ordering::Relaxed);
                let Some(kind) = request.kind else {
                    return Ok(());
                };
                match kind {
                    collective_lease_request::Kind::Register(reg) => {
                        let gpus: Vec<GpuId> = reg
                            .gpus
                            .into_iter()
                            .map(|g| guard.intern_gpu(g.host, g.device))
                            .collect();
                        let gid = guard.next_holder;
                        guard.next_holder += 1;
                        guard.client_to_global.insert((conn, reg.holder), gid);
                        guard.global_to_client.insert(gid, (conn, reg.holder));
                        guard.machine.take(CollectiveLeaseInput::Register {
                            owner: conn,
                            holder: gid,
                            gpus,
                        });
                    }
                    collective_lease_request::Kind::Unregister(unreg) => {
                        if let Some(gid) = guard.client_to_global.remove(&(conn, unreg.holder)) {
                            guard.global_to_client.remove(&gid);
                            guard.machine.take(CollectiveLeaseInput::Unregister {
                                owner: conn,
                                holder: gid,
                            });
                        }
                    }
                    collective_lease_request::Kind::Yielded(y) => {
                        if let Some(&gid) = guard.client_to_global.get(&(conn, y.holder)) {
                            guard.machine.take(CollectiveLeaseInput::Yielded {
                                owner: conn,
                                holder: gid,
                            });
                        }
                    }
                    collective_lease_request::Kind::AcquireStep(acq) => {
                        if let Some(&gid) = guard.client_to_global.get(&(conn, acq.holder)) {
                            guard.machine.take(CollectiveLeaseInput::AcquireStep {
                                owner: conn,
                                holder: gid,
                                seq: acq.seq,
                            });
                        }
                    }
                    collective_lease_request::Kind::ReleaseStep(rel) => {
                        if let Some(&gid) = guard.client_to_global.get(&(conn, rel.holder)) {
                            guard.machine.take(CollectiveLeaseInput::ReleaseStep {
                                owner: conn,
                                holder: gid,
                                seq: rel.seq,
                            });
                        }
                    }
                }
                let mut out = Vec::new();
                while let Some(ev) = guard.machine.next() {
                    let (owner, gid, kind) = match ev {
                        CollectiveLeaseOutput::Registered {
                            owner,
                            holder,
                            exclusive,
                        } => {
                            let Some(&(_, local)) = guard.global_to_client.get(&holder) else {
                                continue;
                            };
                            (
                                owner,
                                holder,
                                collective_lease_event::Kind::Registered(
                                    CollectiveLeaseRegistered {
                                        holder: local,
                                        exclusive,
                                    },
                                ),
                            )
                        }
                        CollectiveLeaseOutput::RevokeExclusive { owner, holder } => {
                            let Some(&(_, local)) = guard.global_to_client.get(&holder) else {
                                continue;
                            };
                            (
                                owner,
                                holder,
                                collective_lease_event::Kind::RevokeExclusive(
                                    CollectiveLeaseRevokeExclusive { holder: local },
                                ),
                            )
                        }
                        CollectiveLeaseOutput::GrantExclusive { owner, holder } => {
                            let Some(&(_, local)) = guard.global_to_client.get(&holder) else {
                                continue;
                            };
                            (
                                owner,
                                holder,
                                collective_lease_event::Kind::GrantExclusive(
                                    CollectiveLeaseGrantExclusive { holder: local },
                                ),
                            )
                        }
                        CollectiveLeaseOutput::StepGranted { owner, holder, seq } => {
                            let Some(&(_, local)) = guard.global_to_client.get(&holder) else {
                                continue;
                            };
                            (
                                owner,
                                holder,
                                collective_lease_event::Kind::StepGranted(
                                    CollectiveLeaseStepGranted { holder: local, seq },
                                ),
                            )
                        }
                    };
                    let _ = gid;
                    if let Some(client) = guard.clients.get(&owner).cloned() {
                        out.push((client, CollectiveLeaseEvent { kind: Some(kind) }));
                    }
                }
                out
            };
            // Deliver asynchronously on a short detached scope so transport calls never re-enter
            // the caller's holder lock synchronously (matching the real daemon TCP path).
            if !outbound.is_empty() {
                std::thread::spawn(move || {
                    for (client, event) in outbound {
                        client.handle_event(event);
                    }
                });
            }
            Ok(())
        }
    }

    struct MockTransport {
        conn: u64,
        arbiter: Arc<Mutex<InMemoryArbiter>>,
    }

    impl LeaseTransport for MockTransport {
        fn send(&self, request: CollectiveLeaseRequest) -> std::result::Result<(), String> {
            InMemoryArbiter::dispatch(&self.arbiter, self.conn, request).map_err(|e| e.to_string())
        }
    }

    fn make_client(arbiter: &Arc<Mutex<InMemoryArbiter>>, conn: u64) -> Arc<CollectiveLeaseClient> {
        let transport = Arc::new(MockTransport {
            conn,
            arbiter: Arc::clone(arbiter),
        });
        let client = CollectiveLeaseClient::new(transport);
        lock(arbiter).clients.insert(conn, Arc::clone(&client));
        client
    }

    fn gpus(host: &str, devs: &[u32]) -> Vec<(String, u32)> {
        devs.iter().map(|&d| (host.to_owned(), d)).collect()
    }

    #[test]
    fn steady_state_exclusive_fast_path_zero_per_step_rpc_and_pipeline_depth_two() {
        let arbiter = InMemoryArbiter::new();
        let client = make_client(&arbiter, 1);
        let holder = client.holder(gpus("r0", &[0, 1, 2, 3]));
        holder.activate(None).expect("activate succeeds");
        let rpcs_after_activate = lock(&arbiter).rpc_count.load(Ordering::Relaxed);
        assert_eq!(rpcs_after_activate, 1);

        // Two overlapping batches (pipeline depth 2) both acquire via zero-RPC Exclusive fast path.
        let g1 = holder.acquire_step(None).expect("g1");
        let g2 = holder.acquire_step(None).expect("g2");
        assert!(g1.is_fast_path());
        assert!(g2.is_fast_path());
        assert_eq!(
            lock(&arbiter).rpc_count.load(Ordering::Relaxed),
            rpcs_after_activate,
            "Exclusive fast path must send zero per-step RPCs"
        );
        drop(g1);
        drop(g2);
        holder.deactivate();
    }

    #[test]
    fn co_resident_tp8_handover_zero_concurrent_gpu_overlap_adversarial() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let c2 = make_client(&arbiter, 2);
        let all8: Vec<(String, u32)> = (0..4)
            .map(|d| ("r0".to_owned(), d))
            .chain((0..4).map(|d| ("r1".to_owned(), d)))
            .collect();
        let h1 = c1.holder(all8.clone());
        let h2 = c2.holder(all8);

        // Epoch 45 starts in Exclusive mode with 2 batches already in flight before Epoch 46 promotes.
        h1.activate(None).expect("h1 activate");
        let pre1 = h1.acquire_step(None).expect("pre1");
        let pre2 = h1.acquire_step(None).expect("pre2");
        assert!(pre1.is_fast_path() && pre2.is_fast_path());

        let occupancy: Arc<[AtomicUsize; 8]> =
            Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        for slot in occupancy.iter() {
            slot.fetch_add(1, Ordering::AcqRel);
        }

        // Epoch 46 promotes while Epoch 45 still has pre1 + pre2 in flight.
        h2.activate(None).expect("h2 activate");

        let occ_b = Arc::clone(&occupancy);
        let h2_thread = std::thread::spawn(move || {
            for _ in 0..80 {
                let _g = h2.acquire_step(None).expect("h2 acquire");
                for slot in occ_b.iter() {
                    let prev = slot.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(
                        prev, 0,
                        "GPU overlap violation detected during TP8 handover!"
                    );
                }
                std::thread::yield_now();
                for slot in occ_b.iter() {
                    slot.fetch_sub(1, Ordering::AcqRel);
                }
            }
            h2
        });

        // Wait briefly so h2 is genuinely queued behind Revoking before pre1/pre2 finish.
        std::thread::sleep(Duration::from_millis(5));
        for slot in occupancy.iter() {
            slot.fetch_sub(1, Ordering::AcqRel);
        }
        drop(pre1);
        drop(pre2);

        // Epoch 45 continues draining 80 more steps concurrently with Epoch 46.
        for _ in 0..80 {
            let _g = h1.acquire_step(None).expect("h1 acquire");
            for slot in occupancy.iter() {
                let prev = slot.fetch_add(1, Ordering::AcqRel);
                assert_eq!(prev, 0, "GPU overlap violation detected during TP8 drain!");
            }
            std::thread::yield_now();
            for slot in occupancy.iter() {
                slot.fetch_sub(1, Ordering::AcqRel);
            }
        }

        // Epoch 45 finishes drain and unregisters; Epoch 46 finishes and returns to Exclusive.
        h1.deactivate();
        let h2 = h2_thread.join().expect("h2 thread");
        // Allow async GrantExclusive event delivery, then verify Exclusive fast path restored.
        let mut restored = false;
        for _ in 0..50 {
            if let Some(g) = h2.try_acquire_fast() {
                assert!(g.is_fast_path());
                restored = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            restored,
            "surviving holder must re-promote to Exclusive after peer deactivates"
        );
        h2.deactivate();
    }

    #[test]
    fn three_way_partial_overlap_cycle_freedom_and_zero_gpu_overlap() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let c2 = make_client(&arbiter, 2);
        let c3 = make_client(&arbiter, 3);
        let ha = c1.holder(gpus("r0", &[0, 1]));
        let hb = c2.holder(gpus("r0", &[1, 2]));
        let hc = c3.holder(gpus("r0", &[2, 0]));
        ha.activate(None).expect("ha");
        hb.activate(None).expect("hb");
        hc.activate(None).expect("hc");

        let occupancy: Arc<[AtomicUsize; 3]> =
            Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        let run = |holder: Arc<CollectiveLeaseHolder>, devs: [usize; 2]| {
            let occ = Arc::clone(&occupancy);
            std::thread::spawn(move || {
                for _ in 0..60 {
                    let _g = holder.acquire_step(None).expect("acquire");
                    for &d in &devs {
                        assert_eq!(
                            occ[d].fetch_add(1, Ordering::AcqRel),
                            0,
                            "concurrent GPU {d} overlap in 3-way partial overlap!"
                        );
                    }
                    std::thread::yield_now();
                    for &d in &devs {
                        occ[d].fetch_sub(1, Ordering::AcqRel);
                    }
                }
                holder.deactivate();
            })
        };
        let ta = run(ha, [0, 1]);
        let tb = run(hb, [1, 2]);
        let tc = run(hc, [2, 0]);
        ta.join().expect("ta");
        tb.join().expect("tb");
        tc.join().expect("tc");
    }

    #[test]
    fn cancel_signal_wakes_blocked_contended_acquire_immediately() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let c2 = make_client(&arbiter, 2);
        let h1 = c1.holder(gpus("r0", &[0, 1]));
        let h2 = c2.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("h1");
        let hold1 = h1.acquire_step(None).expect("hold1");
        h2.activate(None).expect("h2");

        let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
        let cancel_bg = Arc::clone(&cancel);
        let waiter = std::thread::spawn(move || h2.acquire_step(Some(&cancel_bg)));
        std::thread::sleep(Duration::from_millis(10));
        cancel.trigger();

        let err = waiter.join().expect("waiter joined").err();
        assert!(
            err.is_some(),
            "cancelled acquire_step must return Err immediately"
        );
        drop(hold1);
        h1.deactivate();
    }

    #[test]
    fn step_lease_tracker_releases_only_after_final_part_finishes() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let h1 = c1.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("h1");
        let guard = h1.acquire_step(None).expect("guard");
        let tracker = StepLeaseTracker::new(3, guard);

        assert_eq!(lock(&h1.inner.state).in_flight, 1);
        tracker.part_finished();
        assert_eq!(lock(&h1.inner.state).in_flight, 1);
        tracker.part_finished();
        assert_eq!(lock(&h1.inner.state).in_flight, 1);
        tracker.part_finished();
        assert_eq!(
            lock(&h1.inner.state).in_flight,
            0,
            "guard must drop immediately on final part_finished"
        );
        h1.deactivate();
    }

    #[test]
    fn refuses_acquire_step_when_driver_gate_already_held() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let h1 = c1.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("h1");

        let _gate =
            platform::driver_gate::GroupHold::enter(platform::driver_gate::GroupMode::GraphSubmit);
        let res = h1.acquire_step(None);
        assert!(
            res.is_err(),
            "acquire_step must refuse to run under an already-held driver_gate"
        );
        drop(_gate);
        h1.deactivate();
    }

    type SendHook = Arc<dyn Fn(&collective_lease_request::Kind) + Send + Sync>;

    /// Transport wrapper around [`InMemoryArbiter`] that records every outbound frame in exact
    /// transport-arrival order, optionally injects a gate/pause on a matching frame kind (to
    /// deterministically widen cross-thread races between state mutation and transport send), and
    /// delivers requests through an asynchronous FIFO arbiter thread mirroring `DaemonLink`.
    struct FifoArbiterTransport {
        conn: u64,
        tx: crossbeam_channel::Sender<(u64, CollectiveLeaseRequest)>,
        recorded: Arc<Mutex<Vec<collective_lease_request::Kind>>>,
        on_send: Option<SendHook>,
    }

    impl LeaseTransport for FifoArbiterTransport {
        fn send(&self, request: CollectiveLeaseRequest) -> std::result::Result<(), String> {
            if let Some(kind) = request.kind.as_ref() {
                if let Some(hook) = self.on_send.as_ref() {
                    hook(kind);
                }
                lock(&self.recorded).push(kind.clone());
            }
            self.tx
                .send((self.conn, request))
                .map_err(|_| "fifo arbiter closed".to_owned())
        }
    }

    struct AsyncFifoArbiter {
        arbiter: Arc<Mutex<InMemoryArbiter>>,
        tx: Option<crossbeam_channel::Sender<(u64, CollectiveLeaseRequest)>>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl AsyncFifoArbiter {
        fn new() -> Self {
            let arbiter = InMemoryArbiter::new();
            let (tx, rx) = crossbeam_channel::unbounded::<(u64, CollectiveLeaseRequest)>();
            let bg = Arc::clone(&arbiter);
            let thread = std::thread::spawn(move || {
                while let Ok((conn, req)) = rx.recv() {
                    let _ = InMemoryArbiter::dispatch(&bg, conn, req);
                }
            });
            Self {
                arbiter,
                tx: Some(tx),
                thread: Some(thread),
            }
        }

        fn make_client(
            &self,
            conn: u64,
            on_send: Option<SendHook>,
        ) -> (
            Arc<CollectiveLeaseClient>,
            Arc<Mutex<Vec<collective_lease_request::Kind>>>,
        ) {
            let recorded = Arc::new(Mutex::new(Vec::new()));
            let transport = Arc::new(FifoArbiterTransport {
                conn,
                tx: self.tx.as_ref().expect("arbiter running").clone(),
                recorded: Arc::clone(&recorded),
                on_send,
            });
            let client = CollectiveLeaseClient::new(transport);
            lock(&self.arbiter)
                .clients
                .insert(conn, Arc::clone(&client));
            (client, recorded)
        }
    }

    impl Drop for AsyncFifoArbiter {
        fn drop(&mut self) {
            lock(&self.arbiter).clients.clear();
            drop(self.tx.take());
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    #[test]
    fn contended_pipelined_release_never_inverts_against_waiting_acquire() {
        // Reproduces the exact production queue_depth=2 race: a scheduler thread is already parked
        // in `acquire_step` waiting for `active_seq` to clear while a worker thread drops the
        // previous `StepLeaseGuard` (`StepLeaseTracker::part_finished`). Delaying the worker inside
        // `LeaseTransport::send(ReleaseStep)` previously let `AcquireStep(seq+1)` overtake
        // `ReleaseStep(seq)` on the daemon link, causing the arbiter to silently drop
        // `AcquireStep(seq+1)` and permanently deadlock the scheduler.
        let fifo = AsyncFifoArbiter::new();
        let pause_release = Arc::new(|kind: &collective_lease_request::Kind| {
            if matches!(kind, collective_lease_request::Kind::ReleaseStep(_)) {
                std::thread::yield_now();
                std::thread::sleep(Duration::from_micros(50));
            }
        });
        let (c1, rec1) = fifo.make_client(1, Some(pause_release));
        let (c2, _rec2) = fifo.make_client(2, None);

        let h1 = c1.holder(gpus("r0", &[0, 1]));
        let h2 = c2.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("h1 activate");
        h2.activate(None).expect("h2 activate");

        let occupancy = Arc::new(AtomicUsize::new(0));
        let h2_occ = Arc::clone(&occupancy);
        let h2_done = Arc::new(AtomicBool::new(false));
        let h2_done_bg = Arc::clone(&h2_done);
        let h2_thread = std::thread::spawn(move || {
            for _ in 0..80 {
                let _g = h2.acquire_step(None).expect("h2 acquire");
                assert_eq!(
                    h2_occ.fetch_add(1, Ordering::AcqRel),
                    0,
                    "GPU overlap detected on h2"
                );
                std::thread::yield_now();
                h2_occ.fetch_sub(1, Ordering::AcqRel);
            }
            h2_done_bg.store(true, Ordering::Release);
            h2
        });

        // Pipeline h1 across separate scheduler (acquire) and worker (drop) threads so the next
        // `acquire_step` is continuously parked when `part_finished` drops the active guard.
        let (guard_tx, guard_rx) = crossbeam_channel::bounded::<StepLeaseGuard>(1);
        let worker_occ = Arc::clone(&occupancy);
        let worker = std::thread::spawn(move || {
            while let Ok(guard) = guard_rx.recv() {
                assert_eq!(
                    worker_occ.fetch_add(1, Ordering::AcqRel),
                    0,
                    "GPU overlap detected on h1"
                );
                std::thread::yield_now();
                worker_occ.fetch_sub(1, Ordering::AcqRel);
                let tracker = StepLeaseTracker::new(2, guard);
                tracker.part_finished();
                tracker.part_finished();
            }
        });

        for _ in 0..120 {
            let guard = h1.acquire_step(None).expect("h1 acquire must not deadlock");
            guard_tx.send(guard).expect("worker alive");
        }
        drop(guard_tx);
        worker.join().expect("worker joined");
        let h2 = h2_thread.join().expect("h2 joined");
        assert!(h2_done.load(Ordering::Acquire));

        // Verify strict wire ordering: every `AcquireStep(seq)` after the first must be preceded
        // by `ReleaseStep` of the prior sequence number with zero inversions.
        let frames = lock(&rec1).clone();
        let mut active: Option<u64> = None;
        for frame in &frames {
            match frame {
                collective_lease_request::Kind::AcquireStep(acq) => {
                    assert!(
                        active.is_none(),
                        "wire-order inversion: AcquireStep({}) arrived before ReleaseStep({:?}) in {frames:?}",
                        acq.seq,
                        active
                    );
                    active = Some(acq.seq);
                }
                collective_lease_request::Kind::ReleaseStep(rel) => {
                    assert_eq!(
                        active,
                        Some(rel.seq),
                        "unexpected ReleaseStep({}) while active={active:?}",
                        rel.seq
                    );
                    active = None;
                }
                _ => {}
            }
        }
        assert_eq!(active, None);

        h1.deactivate();
        h2.deactivate();
    }

    #[test]
    fn revoke_yielded_always_precedes_first_contended_acquire() {
        // Part A: `RevokeExclusive` with `in_flight == 1` -> worker drops fast-path guard while
        // scheduler is parked in `acquire_step` (`LocalMode::Revoking`).
        {
            let fifo = AsyncFifoArbiter::new();
            let yielded_entered = Arc::new((Mutex::new(false), Condvar::new()));
            let yielded_release = Arc::new((Mutex::new(false), Condvar::new()));
            let ye = Arc::clone(&yielded_entered);
            let yr = Arc::clone(&yielded_release);
            let hook = Arc::new(move |kind: &collective_lease_request::Kind| {
                if matches!(kind, collective_lease_request::Kind::Yielded(_)) {
                    {
                        let mut entered = lock(&ye.0);
                        *entered = true;
                        ye.1.notify_all();
                    }
                    let mut go = lock(&yr.0);
                    while !*go {
                        go = wait(&yr.1, go);
                    }
                }
            });
            let (c1, rec1) = fifo.make_client(1, Some(hook));
            let (c2, _rec2) = fifo.make_client(2, None);

            let h1 = c1.holder(gpus("r0", &[0, 1]));
            let h2 = c2.holder(gpus("r0", &[0, 1]));
            h1.activate(None).expect("h1 activate");
            let pre = h1.acquire_step(None).expect("fast path");
            assert!(pre.is_fast_path());

            // Register h2 to transition h1 to Revoking.
            h2.activate(None).expect("h2 activate");

            // Park scheduler thread in `acquire_step` while h1 is Revoking.
            let h1_sched = Arc::clone(&h1);
            let sched = std::thread::spawn(move || h1_sched.acquire_step(None));
            std::thread::sleep(Duration::from_millis(5));

            // Worker drops `pre`, which enters `flush_outbound` for `Yielded` and blocks on gate.
            let worker = std::thread::spawn(move || drop(pre));
            {
                let mut entered = lock(&yielded_entered.0);
                while !*entered {
                    entered = wait(&yielded_entered.1, entered);
                }
            }
            // Give scheduler thread time to wake from `notify_all()`, enqueue `AcquireStep`, and
            // hit `flush_outbound()` while `Yielded` is still in flight.
            std::thread::sleep(Duration::from_millis(5));
            {
                let mut go = lock(&yielded_release.0);
                *go = true;
                yielded_release.1.notify_all();
            }

            worker.join().expect("worker joined");
            let guard = sched
                .join()
                .expect("scheduler joined")
                .expect("acquire_step must succeed after Yielded");
            drop(guard);

            let frames = lock(&rec1).clone();
            let yielded_pos = frames
                .iter()
                .position(|k| matches!(k, collective_lease_request::Kind::Yielded(_)))
                .expect("Yielded recorded");
            let acquire_pos = frames
                .iter()
                .position(|k| matches!(k, collective_lease_request::Kind::AcquireStep(_)))
                .expect("AcquireStep recorded");
            assert!(
                yielded_pos < acquire_pos,
                "Yielded must precede AcquireStep on the wire: {frames:?}"
            );

            h1.deactivate();
            h2.deactivate();
        }

        // Part B: `RevokeExclusive` with `in_flight == 0` -> `apply_event` stalls while sending
        // `Yielded` as scheduler concurrently calls `acquire_step`.
        {
            let fifo = AsyncFifoArbiter::new();
            let yielded_entered = Arc::new((Mutex::new(false), Condvar::new()));
            let yielded_release = Arc::new((Mutex::new(false), Condvar::new()));
            let ye = Arc::clone(&yielded_entered);
            let yr = Arc::clone(&yielded_release);
            let hook = Arc::new(move |kind: &collective_lease_request::Kind| {
                if matches!(kind, collective_lease_request::Kind::Yielded(_)) {
                    {
                        let mut entered = lock(&ye.0);
                        *entered = true;
                        ye.1.notify_all();
                    }
                    let mut go = lock(&yr.0);
                    while !*go {
                        go = wait(&yr.1, go);
                    }
                }
            });
            let (c1, rec1) = fifo.make_client(1, Some(hook));
            let (c2, _rec2) = fifo.make_client(2, None);

            let h1 = c1.holder(gpus("r0", &[0, 1]));
            let h2 = c2.holder(gpus("r0", &[0, 1]));
            h1.activate(None).expect("h1 activate");

            // Activating h2 sends RevokeExclusive to h1 (in_flight == 0), stalling in Yielded send.
            let h2_bg = Arc::clone(&h2);
            let h2_thread = std::thread::spawn(move || h2_bg.activate(None));
            {
                let mut entered = lock(&yielded_entered.0);
                while !*entered {
                    entered = wait(&yielded_entered.1, entered);
                }
            }

            // Concurrently call `h1.acquire_step` while `Yielded` is still mid-send.
            let h1_sched = Arc::clone(&h1);
            let sched = std::thread::spawn(move || h1_sched.acquire_step(None));
            std::thread::sleep(Duration::from_millis(5));
            {
                let mut go = lock(&yielded_release.0);
                *go = true;
                yielded_release.1.notify_all();
            }

            h2_thread.join().expect("h2 join").expect("h2 activate");
            let guard = sched
                .join()
                .expect("sched join")
                .expect("acquire_step must succeed after immediate Yielded");
            drop(guard);

            let frames = lock(&rec1).clone();
            let yielded_pos = frames
                .iter()
                .position(|k| matches!(k, collective_lease_request::Kind::Yielded(_)))
                .expect("Yielded recorded");
            let acquire_pos = frames
                .iter()
                .position(|k| matches!(k, collective_lease_request::Kind::AcquireStep(_)))
                .expect("AcquireStep recorded");
            assert!(
                yielded_pos < acquire_pos,
                "Yielded must precede AcquireStep on the wire: {frames:?}"
            );

            h1.deactivate();
            h2.deactivate();
        }
    }

    #[test]
    fn deactivate_then_activate_preserves_unregister_before_register() {
        let fifo = AsyncFifoArbiter::new();
        let unreg_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let unreg_release = Arc::new((Mutex::new(false), Condvar::new()));
        let ue = Arc::clone(&unreg_entered);
        let ur = Arc::clone(&unreg_release);
        let hook = Arc::new(move |kind: &collective_lease_request::Kind| {
            if matches!(kind, collective_lease_request::Kind::Unregister(_)) {
                {
                    let mut entered = lock(&ue.0);
                    *entered = true;
                    ue.1.notify_all();
                }
                let mut go = lock(&ur.0);
                while !*go {
                    go = wait(&ur.1, go);
                }
            }
        });
        let (c1, rec1) = fifo.make_client(1, Some(hook));
        let h1 = c1.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("initial activate");

        let h1_deact = Arc::clone(&h1);
        let deact = std::thread::spawn(move || h1_deact.deactivate());
        {
            let mut entered = lock(&unreg_entered.0);
            while !*entered {
                entered = wait(&unreg_entered.1, entered);
            }
        }

        // Immediately re-activate while Unregister is still mid-send.
        let h1_react = Arc::clone(&h1);
        let react = std::thread::spawn(move || h1_react.activate(None));
        std::thread::sleep(Duration::from_millis(5));
        {
            let mut go = lock(&unreg_release.0);
            *go = true;
            unreg_release.1.notify_all();
        }

        deact.join().expect("deact join");
        react
            .join()
            .expect("react join")
            .expect("re-activate must succeed");

        let frames = lock(&rec1).clone();
        let unreg_pos = frames
            .iter()
            .position(|k| matches!(k, collective_lease_request::Kind::Unregister(_)))
            .expect("Unregister recorded");
        let second_reg_pos = frames
            .iter()
            .enumerate()
            .filter(|(_, k)| matches!(k, collective_lease_request::Kind::Register(_)))
            .nth(1)
            .map(|(idx, _)| idx)
            .expect("second Register recorded");
        assert!(
            unreg_pos < second_reg_pos,
            "Unregister must precede subsequent Register on the wire: {frames:?}"
        );

        let guard = h1.acquire_step(None).expect("re-activated acquire");
        assert!(guard.is_fast_path());
        drop(guard);
        h1.deactivate();
    }

    #[test]
    fn reconnect_with_active_contended_step_accepts_grant_exclusive_and_tracks_in_flight() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let c2 = make_client(&arbiter, 2);
        let h1 = c1.holder(gpus("r0", &[0, 1]));
        let h2 = c2.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("h1");
        h2.activate(None).expect("h2");

        // Acquire a contended step on h1 and hold it across a simulated leader handover reconnect.
        let pre_guard = h1.acquire_step(None).expect("contended step");
        assert!(!pre_guard.is_fast_path());
        assert_eq!(lock(&h1.inner.state).active_seq, Some(1));

        // Simulate leader daemon handover: disconnect, clear server state, reconnect h1 & h2, then
        // deactivate h2 while `pre_guard` is still executing on GPU.
        c1.on_disconnect();
        c2.on_disconnect();
        {
            let mut guard = lock(&arbiter);
            guard.machine = CollectiveLease::new();
            guard.client_to_global.clear();
            guard.global_to_client.clear();
        }
        c2.on_reconnect();
        c1.on_reconnect();

        // Wait for async Registered delivery on h1, then verify pre-reconnect GPU occupancy moved
        // to `in_flight == 1` and `active_seq == None`.
        let wait_mode = |holder: &CollectiveLeaseHolder,
                         target: LocalMode|
         -> (LocalMode, Option<u64>, usize) {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            loop {
                let snap = {
                    let state = lock(&holder.inner.state);
                    (state.mode, state.active_seq, state.in_flight)
                };
                if snap.0 == target || std::time::Instant::now() >= deadline {
                    return snap;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        };

        let (mode, active_seq, in_flight) = wait_mode(&h1, LocalMode::Contended);
        assert_eq!(mode, LocalMode::Contended);
        assert_eq!(active_seq, None);
        assert_eq!(in_flight, 1);

        // Now h2 deactivates while `pre_guard` is still live: h1 MUST accept `GrantExclusive`
        // (rather than ignoring it because of a stale `active_seq`), while still tracking
        // `in_flight == 1` until `pre_guard` drops.
        h2.deactivate();
        let (mode, active_seq, in_flight) = wait_mode(&h1, LocalMode::Exclusive);
        assert_eq!(mode, LocalMode::Exclusive);
        assert_eq!(active_seq, None);
        assert_eq!(in_flight, 1);

        drop(pre_guard);
        let in_flight_after = lock(&h1.inner.state).in_flight;
        assert_eq!(in_flight_after, 0);

        let next = h1.acquire_step(None).expect("post-reconnect fast acquire");
        assert!(next.is_fast_path());
        drop(next);
        h1.deactivate();
    }

    #[test]
    fn contended_steps_do_not_leak_cancel_listeners() {
        let arbiter = InMemoryArbiter::new();
        let c1 = make_client(&arbiter, 1);
        let c2 = make_client(&arbiter, 2);
        let h1 = c1.holder(gpus("r0", &[0, 1]));
        let h2 = c2.holder(gpus("r0", &[0, 1]));
        h1.activate(None).expect("h1");
        h2.activate(None).expect("h2");

        let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
        for _ in 0..50 {
            let guard = h1.acquire_step(Some(&cancel)).expect("contended acquire");
            drop(guard);
        }
        assert_eq!(
            cancel.listener_count(),
            1,
            "repeated contended steps must register at most one CancelSignal listener per holder"
        );

        h1.deactivate();
        h2.deactivate();
        drop(h1);
        drop(c1);
        cancel.trigger();
    }
}

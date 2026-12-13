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

use std::collections::HashMap;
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
    /// Number of fast-path batches currently executing on GPU under `Exclusive` / `Revoking`.
    in_flight: usize,
    /// Monotonic sequence number for `AcquireStep` requests.
    next_seq: u64,
    /// Active contended step lease currently held on GPU.
    active_seq: Option<u64>,
    /// Queued contended step lease waiting for `StepGranted`.
    pending_seq: Option<u64>,
    /// Sequence number most recently granted by `StepGranted` for `pending_seq`.
    granted_seq: Option<u64>,
    /// True once the process link closed or the holder was dropped.
    closed: bool,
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
    fn apply_event(&self, kind: collective_lease_event::Kind) {
        let mut send_yielded = false;
        {
            let mut state = lock(&self.state);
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
        }
        if send_yielded {
            let _ = self.client.send(collective_lease_request::Kind::Yielded(
                CollectiveLeaseYielded { holder: self.id },
            ));
        }
    }

    fn reregister_after_reconnect(&self) {
        let should_send = {
            let mut state = lock(&self.state);
            state.closed = false;
            if state.mode == LocalMode::Inactive {
                false
            } else {
                state.mode = LocalMode::Registering;
                state.pending_seq = None;
                state.granted_seq = None;
                true
            }
        };
        if should_send {
            let _ = self.client.send(collective_lease_request::Kind::Register(
                CollectiveLeaseRegister {
                    holder: self.id,
                    gpus: self.gpus.clone(),
                },
            ));
        }
    }

    fn release_fast_path(&self) {
        let send_yielded = {
            let mut state = lock(&self.state);
            state.in_flight = state.in_flight.saturating_sub(1);
            if state.mode == LocalMode::Revoking && state.in_flight == 0 {
                state.mode = LocalMode::Contended;
                self.changed.notify_all();
                true
            } else {
                false
            }
        };
        if send_yielded {
            let _ = self.client.send(collective_lease_request::Kind::Yielded(
                CollectiveLeaseYielded { holder: self.id },
            ));
        }
    }

    fn release_contended(&self, seq: u64) {
        let should_send = {
            let mut state = lock(&self.state);
            let cleared_active = state.active_seq == Some(seq);
            let cleared_pending = state.pending_seq == Some(seq);
            if cleared_active {
                state.active_seq = None;
            }
            if cleared_pending {
                state.pending_seq = None;
                state.granted_seq = None;
            }
            if cleared_active || cleared_pending {
                self.changed.notify_all();
            }
            state.mode != LocalMode::Inactive
        };
        if should_send {
            let _ = self
                .client
                .send(collective_lease_request::Kind::ReleaseStep(
                    CollectiveLeaseReleaseStep {
                        holder: self.id,
                        seq,
                    },
                ));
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
                    true
                }
                LocalMode::Registering => false,
                LocalMode::Exclusive | LocalMode::Revoking | LocalMode::Contended => {
                    return Ok(());
                }
            }
        };
        if send_register
            && self
                .inner
                .client
                .send(collective_lease_request::Kind::Register(
                    CollectiveLeaseRegister {
                        holder: self.inner.id,
                        gpus: self.inner.gpus.clone(),
                    },
                ))
                .is_err()
        {
            let mut state = lock(&self.inner.state);
            state.mode = LocalMode::Inactive;
            state.closed = true;
            self.inner.changed.notify_all();
            return Ok(());
        }

        if let Some(sig) = cancel {
            let inner = Arc::clone(&self.inner);
            sig.on_cancel(move || {
                let _guard = lock(&inner.state);
                inner.changed.notify_all();
            });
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
        let should_send = {
            let mut state = lock(&self.inner.state);
            let was_registered = state.mode != LocalMode::Inactive;
            state.mode = LocalMode::Inactive;
            state.pending_seq = None;
            state.granted_seq = None;
            state.active_seq = None;
            self.inner.changed.notify_all();
            was_registered && !state.closed
        };
        if should_send {
            let _ = self
                .inner
                .client
                .send(collective_lease_request::Kind::Unregister(
                    CollectiveLeaseUnregister {
                        holder: self.inner.id,
                    },
                ));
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
            let inner = Arc::clone(&self.inner);
            sig.on_cancel(move || {
                let _guard = lock(&inner.state);
                inner.changed.notify_all();
            });
        }

        loop {
            if cancel.is_some_and(CancelSignal::is_cancelled) {
                return Err(Error::State("collective step lease cancelled"));
            }
            let seq_to_send = {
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
                        if state.active_seq.is_some() || state.pending_seq.is_some() {
                            drop(wait(&self.inner.changed, state));
                            continue;
                        }
                        let seq = state.next_seq;
                        state.next_seq = state.next_seq.wrapping_add(1).max(1);
                        state.pending_seq = Some(seq);
                        state.granted_seq = None;
                        seq
                    }
                }
            };

            if self
                .inner
                .client
                .send(collective_lease_request::Kind::AcquireStep(
                    CollectiveLeaseAcquireStep {
                        holder: self.inner.id,
                        seq: seq_to_send,
                    },
                ))
                .is_err()
            {
                let mut state = lock(&self.inner.state);
                if state.pending_seq == Some(seq_to_send) {
                    state.pending_seq = None;
                    state.granted_seq = None;
                }
                state.closed = true;
                self.inner.changed.notify_all();
                return Ok(StepLeaseGuard::detached());
            }

            let mut state = lock(&self.inner.state);
            loop {
                if state.closed {
                    if state.pending_seq == Some(seq_to_send) {
                        state.pending_seq = None;
                        state.granted_seq = None;
                    }
                    return Ok(StepLeaseGuard::detached());
                }
                if state.granted_seq == Some(seq_to_send) {
                    state.pending_seq = None;
                    state.granted_seq = None;
                    state.active_seq = Some(seq_to_send);
                    return Ok(StepLeaseGuard {
                        kind: GuardKind::Contended {
                            inner: Arc::clone(&self.inner),
                            seq: seq_to_send,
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
                if state.pending_seq != Some(seq_to_send) {
                    // Reconnected while waiting: retry cleanly.
                    break;
                }
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    state.pending_seq = None;
                    state.granted_seq = None;
                    self.inner.changed.notify_all();
                    drop(state);
                    let _ = self
                        .inner
                        .client
                        .send(collective_lease_request::Kind::ReleaseStep(
                            CollectiveLeaseReleaseStep {
                                holder: self.inner.id,
                                seq: seq_to_send,
                            },
                        ));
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
    Contended { inner: Arc<HolderInner>, seq: u64 },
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
            GuardKind::Contended { inner, seq } => inner.release_contended(seq),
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
}

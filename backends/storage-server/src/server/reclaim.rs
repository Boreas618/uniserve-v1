//! Non-blocking per-GPU reclaim coordination, FIFO pending admission queue, and exclusive
//! per-GPU device measurement windows for the Storage Server.
//!
//! All state transitions for windows, pending entries, unabsorbed driver overruns, reclaimable
//! engine epochs, and unified standing reclaim demands live in the Verus-verified [`ReclaimQueue`]
//! state machine (`hlse_core::device_storage::ReclaimQueue`). This module is a thin RPC and timer
//! shell around [`ReclaimQueue`]: it holds only the per-request [`Waiter`] payload and monotonic
//! deadline timer while a client is suspended via [`Handling::Held`].

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd};
use std::time::{Duration, Instant};

use ::storage::protocol::{
    ErrorKind, Event, Location, Response, Role, Rounds, Segment, Span, StorageTag, TensorRecord,
    Usage,
};
use hlse_core::device_storage::{
    DeploymentId, Done, ItemId, LocationId, OverrunEntry, ReclaimInput, ReclaimOutput,
    ReclaimQueue, ReclaimRefusal, Refusal, WindowOwner, item_quota_class_exec,
};
use hlse_core::machine::Machine as _;

use super::ledger::{Answer, GPUS, Input, refused};
use super::tensors::{ReserveError, Reserver};
use super::{ClientId, Handling, Server};
use crate::control::{invalid, resource};
use crate::timer::Timer;

/// Default deadline for a pending admission or reclaim request before it expires and lifts its
/// standing reclaim demands.
const DEFAULT_PENDING_DEADLINE: Duration = Duration::from_secs(30);

/// Outcome of re-evaluating a [`Waiter`] at the FIFO head of its GPU's pending queue.
pub(super) enum WaiterOutcome {
    /// Request completed and sent a reply to `client`; resume serving `client`'s queue.
    Replied(ClientId),
    /// Request handed off to an asynchronous Transfer Server follow-up (e.g. device `Allocate`);
    /// remove from [`ReclaimQueue`] while keeping the client held until the follow-up replies.
    HandedOff,
    /// Request still cannot complete; remain at the FIFO head (`quota_refused` is true when
    /// refusal came from `QuotaExceeded`/`DeviceExceeded` so a zero-shortfall head can promote).
    RetryLater { quota_refused: bool },
}

/// Polymorphic pending request suspended in [`ReclaimQueue`] while its client is [`Handling::Held`].
pub(super) trait Waiter: Send {
    /// GPU location this waiter is queued on.
    fn location(&self) -> LocationId;

    /// Whether this waiter belongs to the Transfer Server (dropped on Transfer Server exit).
    fn is_transfer_server(&self) -> bool {
        false
    }

    /// Caller's `(deployment, epoch)` for reclaim target filtering (`None` for Transfer Server).
    fn caller_dep_epoch(&self, server: &Server, client: ClientId) -> Option<(DeploymentId, u64)> {
        server.proc_dep_epoch(client)
    }

    /// Exact additional bytes and whether they count inside deployment quota, used when promoting
    /// a zero-shortfall FIFO head waiter in place (`ReclaimInput::Promote`).
    fn promotion_need(&self, _server: &Server, _client: ClientId) -> Option<(u64, bool)> {
        None
    }

    /// Optional proposed quota limit carried by a reservation waiter (e.g. `QuotaWaiter`).
    fn proposed_limit(&self) -> Option<u64> {
        None
    }

    /// Attempts to complete this waiter immediately against [`Server`] without re-enqueuing.
    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome;

    /// Builds the refusal (or partial reclaim) reply when [`ReclaimQueue`] drops this waiter.
    fn refuse_response(&self, server: &Server, reason_str: &str) -> Response;
}

/// Pending device storage allocation (`Request::Allocate`) waiting in [`ReclaimQueue`].
pub(super) struct AllocateWaiter {
    pub(super) location: LocationId,
    pub(super) gpu: [u8; 16],
    pub(super) bytes: u64,
    pub(super) segment: Option<Segment>,
    pub(super) settlement_retries: u8,
}

impl Waiter for AllocateWaiter {
    fn location(&self) -> LocationId {
        self.location
    }

    fn promotion_need(&self, _server: &Server, _client: ClientId) -> Option<(u64, bool)> {
        Some((self.bytes, true))
    }

    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        let caller = server.proc_dep_epoch(client);
        if server.compute_shortfall(caller, self.location, self.bytes, true, None) > 0 {
            return WaiterOutcome::RetryLater {
                quota_refused: true,
            };
        }
        match server.try_allocate_immediate(
            (client, request_id),
            Location::Device { gpu: self.gpu },
            self.bytes,
            self.segment,
            self.settlement_retries,
        ) {
            Ok(Handling::Held) => WaiterOutcome::HandedOff,
            Ok(Handling::Response(reply, attachments)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, reply, &attachments);
                WaiterOutcome::Replied(client)
            }
            Ok(Handling::Wait) => WaiterOutcome::RetryLater {
                quota_refused: false,
            },
            Err((ErrorKind::Quota, _)) => WaiterOutcome::RetryLater {
                quota_refused: true,
            },
            Err((kind, message)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, Response::Error { kind, message }, &[]);
                WaiterOutcome::Replied(client)
            }
            Ok(_) => WaiterOutcome::Replied(client),
        }
    }

    fn refuse_response(&self, server: &Server, reason_str: &str) -> Response {
        let what = format!("allocating {} bytes of storage ({reason_str})", self.bytes);
        let (kind, message) = server.device_refusal(self.location, &what);
        Response::Error { kind, message }
    }
}

/// Pending atomic batch device allocation (`Request::AllocateBatch`) waiting in [`ReclaimQueue`].
pub(super) struct AllocateBatchWaiter {
    pub(super) location: LocationId,
    pub(super) gpu: [u8; 16],
    pub(super) sizes: Vec<u64>,
    pub(super) total_bytes: u64,
    pub(super) settlement_retries: u8,
}

impl Waiter for AllocateBatchWaiter {
    fn location(&self) -> LocationId {
        self.location
    }

    fn promotion_need(&self, _server: &Server, _client: ClientId) -> Option<(u64, bool)> {
        Some((self.total_bytes, true))
    }

    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        let caller = server.proc_dep_epoch(client);
        if server.compute_shortfall(caller, self.location, self.total_bytes, true, None) > 0 {
            return WaiterOutcome::RetryLater {
                quota_refused: true,
            };
        }
        match server.try_allocate_batch_immediate(
            (client, request_id),
            Location::Device { gpu: self.gpu },
            &self.sizes,
            self.settlement_retries,
        ) {
            Ok(Handling::Held) => WaiterOutcome::HandedOff,
            Ok(Handling::Response(reply, attachments)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, reply, &attachments);
                WaiterOutcome::Replied(client)
            }
            Ok(Handling::Wait) => WaiterOutcome::RetryLater {
                quota_refused: false,
            },
            Err((ErrorKind::Quota, _)) => WaiterOutcome::RetryLater {
                quota_refused: true,
            },
            Err((kind, message)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, Response::Error { kind, message }, &[]);
                WaiterOutcome::Replied(client)
            }
            Ok(_) => WaiterOutcome::Replied(client),
        }
    }

    fn refuse_response(&self, server: &Server, reason_str: &str) -> Response {
        let what = format!(
            "allocating batch of {} storages ({} bytes) ({reason_str})",
            self.sizes.len(),
            self.total_bytes
        );
        let (kind, message) = server.device_refusal(self.location, &what);
        Response::Error { kind, message }
    }
}

/// Pending quota reservation (`Request::Quota`) waiting in [`ReclaimQueue`].
pub(super) struct QuotaWaiter {
    pub(super) reserver: Reserver,
    pub(super) gpu: [u8; 16],
    pub(super) location: LocationId,
    pub(super) total: u64,
    pub(super) limit: Option<u64>,
    pub(super) outside_limit: Option<u64>,
    pub(super) tags: Vec<(StorageTag, u64)>,
}

impl Waiter for QuotaWaiter {
    fn location(&self) -> LocationId {
        self.location
    }

    fn is_transfer_server(&self) -> bool {
        matches!(self.reserver, Reserver::Transfer)
    }

    fn caller_dep_epoch(&self, server: &Server, client: ClientId) -> Option<(DeploymentId, u64)> {
        match self.reserver {
            Reserver::Worker { .. } => server.proc_dep_epoch(client),
            Reserver::Transfer => None,
        }
    }

    fn promotion_need(&self, server: &Server, client: ClientId) -> Option<(u64, bool)> {
        let (add, in_quota) =
            server.reservation_raise_delta(client, &self.reserver, self.location, &self.tags);
        (add > 0).then_some((add, in_quota))
    }

    fn proposed_limit(&self) -> Option<u64> {
        self.limit
    }

    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        match server.try_reserve_immediate(
            client,
            self.reserver.clone(),
            self.gpu,
            (self.total, self.limit, self.outside_limit),
            &self.tags,
        ) {
            Ok(Handling::Response(reply, attachments)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, reply, &attachments);
                WaiterOutcome::Replied(client)
            }
            Err(ReserveError::Reclaimable((ErrorKind::Quota, _))) => WaiterOutcome::RetryLater {
                quota_refused: true,
            },
            Err(
                ReserveError::Reclaimable((kind, message))
                | ReserveError::Immediate((kind, message)),
            ) => {
                server.clear_client_held(client);
                server.respond(client, request_id, Response::Error { kind, message }, &[]);
                WaiterOutcome::Replied(client)
            }
            Ok(_) => WaiterOutcome::Replied(client),
        }
    }

    fn refuse_response(&self, server: &Server, reason_str: &str) -> Response {
        let what = format!(
            "reserving on GPU {} ({reason_str})",
            ::storage::protocol::gpu_name(&self.gpu)
        );
        let (kind, message) = server.device_refusal(self.location, &what);
        Response::Error { kind, message }
    }
}

/// Pending explicit OOM reclaim request (`Request::RequestReclaim`) waiting in [`ReclaimQueue`].
struct ReclaimWaiter {
    location: LocationId,
    bytes: u64,
    baseline: u64,
    is_transfer: bool,
}

impl Waiter for ReclaimWaiter {
    fn location(&self) -> LocationId {
        self.location
    }

    fn is_transfer_server(&self) -> bool {
        self.is_transfer
    }

    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        let current = server.device_total_usage(self.location);
        let freed = self.baseline.saturating_sub(current);
        if freed >= self.bytes {
            server.clear_client_held(client);
            server.respond(client, request_id, Response::ReclaimSettled { freed }, &[]);
            WaiterOutcome::Replied(client)
        } else {
            WaiterOutcome::RetryLater {
                quota_refused: false,
            }
        }
    }

    fn refuse_response(&self, server: &Server, _reason_str: &str) -> Response {
        let freed = self
            .baseline
            .saturating_sub(server.device_total_usage(self.location));
        Response::ReclaimSettled { freed }
    }
}

/// Pending multi-GPU tensor derivation (`Request::Derive`) waiting in [`ReclaimQueue`].
pub(super) struct DeriveWaiter {
    pub(super) location: LocationId,
    pub(super) deployment: String,
    pub(super) tensors: Vec<(Location, TensorRecord)>,
    pub(super) spans: Vec<Span>,
    pub(super) rounds: Rounds,
    pub(super) needed_bytes: u64,
}

impl Waiter for DeriveWaiter {
    fn location(&self) -> LocationId {
        self.location
    }

    fn promotion_need(&self, _server: &Server, _client: ClientId) -> Option<(u64, bool)> {
        Some((self.needed_bytes, true))
    }

    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        let caller = server.proc_dep_epoch(client);
        if server.compute_shortfall(caller, self.location, self.needed_bytes, true, None) > 0 {
            return WaiterOutcome::RetryLater {
                quota_refused: true,
            };
        }
        match server.begin_derive_inner(
            (client, request_id),
            &self.deployment,
            &self.tensors,
            (&self.spans, &self.rounds),
            Some(self.location),
        ) {
            Ok(Handling::Held) => WaiterOutcome::HandedOff,
            Ok(Handling::Response(reply, attachments)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, reply, &attachments);
                WaiterOutcome::Replied(client)
            }
            Ok(Handling::Wait) => WaiterOutcome::RetryLater {
                quota_refused: false,
            },
            Err((kind, message)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, Response::Error { kind, message }, &[]);
                WaiterOutcome::Replied(client)
            }
            Ok(_) => WaiterOutcome::Replied(client),
        }
    }

    fn refuse_response(&self, server: &Server, reason_str: &str) -> Response {
        let what = format!("deriving {} tensors ({reason_str})", self.tensors.len());
        let (kind, message) = server.device_refusal(self.location, &what);
        Response::Error { kind, message }
    }
}

/// Pending host-to-GPU weight restore (`Request::Restore`) waiting in [`ReclaimQueue`].
pub(super) struct RestoreWaiter {
    pub(super) location: LocationId,
    pub(super) deployment: String,
    pub(super) epoch: u64,
    pub(super) needed_bytes: u64,
}

impl Waiter for RestoreWaiter {
    fn location(&self) -> LocationId {
        self.location
    }

    fn caller_dep_epoch(&self, server: &Server, _client: ClientId) -> Option<(DeploymentId, u64)> {
        server
            .names
            .find_deployment(&self.deployment)
            .map(|dep| (dep, 0))
    }

    fn promotion_need(&self, _server: &Server, _client: ClientId) -> Option<(u64, bool)> {
        Some((self.needed_bytes, true))
    }

    fn try_complete(
        &mut self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        let caller = self.caller_dep_epoch(server, client);
        if server.compute_shortfall(caller, self.location, self.needed_bytes, true, None) > 0 {
            return WaiterOutcome::RetryLater {
                quota_refused: true,
            };
        }
        match server.begin_move_inner(
            (client, request_id),
            &self.deployment,
            self.epoch,
            false,
            Some(self.location),
        ) {
            Ok(Handling::Held) => WaiterOutcome::HandedOff,
            Ok(Handling::Response(reply, attachments)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, reply, &attachments);
                WaiterOutcome::Replied(client)
            }
            Ok(Handling::Wait) => WaiterOutcome::RetryLater {
                quota_refused: false,
            },
            Err((kind, message)) => {
                server.clear_client_held(client);
                server.respond(client, request_id, Response::Error { kind, message }, &[]);
                WaiterOutcome::Replied(client)
            }
            Ok(_) => WaiterOutcome::Replied(client),
        }
    }

    fn refuse_response(&self, server: &Server, reason_str: &str) -> Response {
        let what = format!(
            "restoring epoch {}'s weights of {} ({reason_str})",
            self.epoch, self.deployment
        );
        let (kind, message) = server.device_refusal(self.location, &what);
        Response::Error { kind, message }
    }
}

/// Payload held beside a [`ReclaimQueue`] pending entry while its client is [`Handling::Held`].
struct PendingPayload {
    client: ClientId,
    request_id: u64,
    deadline: Instant,
    waiter: Box<dyn Waiter>,
}

/// Thin RPC and timer shell owning [`ReclaimQueue`], suspended [`Waiter`] payloads, and the
/// monotonic deadline timer.
pub(super) struct Coordinator {
    queue: ReclaimQueue,
    next_req: u64,
    pending: BTreeMap<u64, PendingPayload>,
    /// GPUs where device storage or reservations were freed since the last drain.
    freed_gpus: BTreeSet<LocationId>,
    timer: Timer,
    pending_deadline: Duration,
}

impl Coordinator {
    pub(super) fn new() -> io::Result<Self> {
        Ok(Self {
            queue: ReclaimQueue::new(),
            next_req: 1,
            pending: BTreeMap::new(),
            freed_gpus: BTreeSet::new(),
            timer: Timer::new()?,
            pending_deadline: DEFAULT_PENDING_DEADLINE,
        })
    }

    pub(super) fn note_freed_gpu(&mut self, location: LocationId) {
        self.freed_gpus.insert(location);
    }

    pub(super) fn clear_freed_gpu(&mut self, location: LocationId) {
        self.freed_gpus.remove(&location);
    }

    pub(super) fn has_freed_gpus(&self) -> bool {
        !self.freed_gpus.is_empty()
    }

    pub(super) fn timer(&self) -> Option<BorrowedFd<'_>> {
        (!self.pending.is_empty()).then(|| self.timer.as_fd())
    }

    pub(super) fn is_quiescent(&self) -> bool {
        self.pending.is_empty()
            && self.queue.pending_len() == 0
            && !(0..GPUS).any(|g| self.queue.window_holder(g).is_some())
    }

    pub(super) fn overruns(&self) -> &[OverrunEntry] {
        self.queue.overruns()
    }

    pub(super) fn overrun_on(&self, location: LocationId) -> u64 {
        self.queue.overrun_on(location)
    }

    fn arm_timer(&self) {
        let Some(earliest) = self.pending.values().map(|e| e.deadline).min() else {
            self.timer.disarm();
            return;
        };
        let remaining = earliest.saturating_duration_since(Instant::now());
        let _ = self.timer.arm(remaining);
    }

    /// Re-registers a connected worker or engine head after an `exec` thaw.
    pub(super) fn note_connected_proc(
        &mut self,
        proc_id: ClientId,
        deployment: DeploymentId,
        epoch: u64,
        is_engine_head: bool,
    ) {
        self.queue.take(ReclaimInput::ProcConnected {
            proc_id,
            deployment,
            epoch,
            reclaimable: is_engine_head,
        });
        while self.queue.next().is_some() {}
    }
}

impl Server {
    /// Clears `client.held` if `client` is still connected.
    pub(super) fn clear_client_held(&mut self, client: ClientId) {
        if let Some(c) = self.clients.get_mut(&client) {
            c.held = false;
        }
    }

    /// Registers a connected worker or head with [`ReclaimQueue`].
    /// If `is_engine_head` is true, records `(deployment, epoch)` as reclaimable inside
    /// [`ReclaimQueue`] and immediately delivers any standing [`Event::Reclaim`] demand (covering
    /// both pending waits and physical overruns for dead/restarting predecessors).
    pub(super) fn reclaim_proc_connected(
        &mut self,
        proc_id: ClientId,
        deployment: DeploymentId,
        epoch: u64,
        is_engine_head: bool,
    ) {
        self.step_reclaim(ReclaimInput::ProcConnected {
            proc_id,
            deployment,
            epoch,
            reclaimable: is_engine_head,
        });
    }

    /// Cleans up any device windows, pending entries, or overruns owned by disconnected client
    /// `proc_id`, promoting the next window waiter and lifting orphaned reclaim demands.
    pub(super) fn reclaim_client_gone(&mut self, proc_id: ClientId) {
        let owner = WindowOwner::Proc(proc_id);
        let overrun_gpus: BTreeSet<LocationId> = self
            .reclaim
            .queue
            .overruns()
            .iter()
            .filter(|ov| ov.owner == owner)
            .map(|ov| ov.gpu)
            .collect();
        self.reclaim
            .pending
            .retain(|_, entry| entry.client != proc_id);
        self.reclaim.arm_timer();
        self.step_reclaim(ReclaimInput::ProcGone { proc_id });
        for loc in overrun_gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Cleans up any device windows, pending entries, or overruns owned by a lost Transfer Server.
    pub(super) fn reclaim_transfer_server_gone(&mut self) {
        let overrun_gpus: BTreeSet<LocationId> = self
            .reclaim
            .queue
            .overruns()
            .iter()
            .filter(|ov| ov.owner == WindowOwner::TransferServer)
            .map(|ov| ov.gpu)
            .collect();
        self.reclaim
            .pending
            .retain(|_, entry| !entry.waiter.is_transfer_server());
        self.reclaim.arm_timer();
        self.step_reclaim(ReclaimInput::TransferServerGone);
        for loc in overrun_gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Forgets retired `(deployment, epoch)` from [`ReclaimQueue`]'s reclaimable engine epochs.
    pub(super) fn reclaim_epoch_retired(&mut self, deployment: DeploymentId, epoch: u64) {
        self.step_reclaim(ReclaimInput::EpochRetired { deployment, epoch });
    }

    /// Clears any recorded driver overrun for `(owner, location, item)` via [`ReclaimQueue`],
    /// lifting any overrun-only reclaim demands automatically.
    pub(super) fn clear_overrun(&mut self, owner: WindowOwner, location: LocationId, item: ItemId) {
        if self
            .reclaim
            .queue
            .overruns()
            .iter()
            .any(|ov| ov.owner == owner && ov.gpu == location && ov.item == item)
        {
            self.step_reclaim(ReclaimInput::SetOverrun {
                owner,
                gpu: location,
                item,
                bytes: 0,
                targets: Vec::new(),
            });
        }
    }

    /// Called whenever storage or reservations are freed on `location`: absorbs any driver
    /// overruns into [`DeviceStorage`] first, notifies [`ReclaimQueue`] of any target epoch that
    /// no longer holds memory on `location`, and wakes FIFO pending requests on `location`.
    pub(super) fn on_gpu_space_freed(&mut self, location: LocationId) {
        self.absorb_overruns(location);
        let holders: BTreeSet<(DeploymentId, u64)> = self
            .ledger
            .gpu_epoch_holders(location)
            .into_iter()
            .collect();
        let released_targets: Vec<(DeploymentId, u64)> = self
            .reclaim
            .queue
            .demands()
            .iter()
            .filter(|d| d.gpu == location && !holders.contains(&(d.deployment, d.epoch)))
            .map(|d| (d.deployment, d.epoch))
            .collect();
        for (dep, epoch) in released_targets {
            self.step_reclaim(ReclaimInput::TargetReleased {
                gpu: location,
                deployment: dep,
                epoch,
            });
        }
        if !self.reclaim.queue.pending_on(location).is_empty() {
            self.try_resolve_pending(location);
        }
    }

    /// Called on every GPU that has pending entries or overruns after an operation that may have
    /// freed device memory across multiple GPUs (e.g. `Claim { retire }`, `KeepWeights`,
    /// `Unclaim`, `Retain`, worker exit).
    pub(super) fn on_any_gpu_space_freed(&mut self) {
        let mut gpus: BTreeSet<LocationId> = std::mem::take(&mut self.reclaim.freed_gpus);
        for ov in self.reclaim.queue.overruns() {
            gpus.insert(ov.gpu);
        }
        for entry in self.reclaim.pending.values() {
            gpus.insert(entry.waiter.location());
        }
        for loc in gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Drains any GPUs recorded by [`Coordinator::note_freed_gpu`] safely outside
    /// `DeviceStorage::take`.
    pub(super) fn drain_freed_gpus(&mut self) {
        let gpus = std::mem::take(&mut self.reclaim.freed_gpus);
        for loc in gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Advances the pending-request deadline timer during [`Server::turn`].
    pub(super) fn step_reclaim_timer(&mut self) {
        if !self.reclaim.timer.fired() {
            return;
        }
        let now = Instant::now();
        let expired_ids: Vec<u64> = self
            .reclaim
            .pending
            .iter()
            .filter(|(_, entry)| entry.deadline <= now)
            .map(|(&req_id, _)| req_id)
            .collect();
        for req_id in expired_ids {
            self.step_reclaim(ReclaimInput::ExpireOne { id: req_id });
        }
        self.reclaim.arm_timer();
    }

    /// Handles [`Request::WindowBegin`]: enters the exclusive per-GPU device measurement window or
    /// queues FIFO via [`Handling::Held`].
    pub(super) fn window_begin(
        &mut self,
        (_id, request_id): (ClientId, u64),
        owner: WindowOwner,
        gpu: [u8; 16],
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.names.location_id(Location::Device { gpu })?;
        if self.reclaim.queue.window_holder(location) == Some(owner) {
            return Ok(Handling::ok(Response::WindowEntered));
        }
        self.reclaim.queue.take(ReclaimInput::EnterWindow {
            owner,
            gpu: location,
            tag: request_id,
        });
        let mut granted_now = false;
        let mut queued = false;
        let mut refused_window = false;
        let mut other_outputs = Vec::new();
        while let Some(out) = self.reclaim.queue.next() {
            match out {
                ReclaimOutput::WindowGranted {
                    owner: o,
                    gpu: g,
                    tag: t,
                } if o == owner && g == location && t == request_id => {
                    granted_now = true;
                }
                ReclaimOutput::WindowQueued {
                    owner: o,
                    gpu: g,
                    tag: t,
                } if o == owner && g == location && t == request_id => {
                    queued = true;
                }
                ReclaimOutput::WindowRefused {
                    owner: o,
                    gpu: g,
                    tag: t,
                } if o == owner && g == location && t == request_id => {
                    refused_window = true;
                }
                other => other_outputs.push(other),
            }
        }
        self.dispatch_reclaim_outputs(other_outputs);
        if granted_now {
            Ok(Handling::ok(Response::WindowEntered))
        } else if queued {
            Ok(Handling::Held)
        } else if refused_window {
            Err(invalid(
                "window_begin refused: caller is already waiting or not registered",
            ))
        } else {
            Err(invalid("window_begin produced no queue answer"))
        }
    }

    /// Handles [`Request::WindowEnd`]: settles the exact driver-measured `bytes` for `tag`
    /// unconditionally (recording any residual past soft quota or startup room via
    /// [`ReclaimInput::SetOverrun`]), exits the GPU's device window, promotes the next window
    /// waiter, and retries pending entries.
    pub(super) fn window_end(
        &mut self,
        id: ClientId,
        owner: WindowOwner,
        gpu: [u8; 16],
        total: u64,
        tag: StorageTag,
        bytes: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let allowed = match owner {
            WindowOwner::Proc(_) => matches!(
                tag,
                StorageTag::GraphPool
                    | StorageTag::Process
                    | StorageTag::Staging
                    | StorageTag::Sanitizer
                    | StorageTag::Private
            ),
            WindowOwner::TransferServer => {
                matches!(tag, StorageTag::Staging | StorageTag::TransferContext)
            }
        };
        if !allowed {
            return Err(invalid(&format!(
                "window_end does not accept tag {}",
                tag.name()
            )));
        }
        let Some(iid) = tag.slot_id() else {
            return Err(invalid(&format!(
                "tag {} is not process-reserved",
                tag.name()
            )));
        };
        let location = self.names.location_id(Location::Device { gpu })?;
        let prev_total = self.device_total_usage(location);

        // Settle the physically measured bytes unconditionally.
        let overrun = self.settle_measured_item(owner, location, iid, bytes)?;
        if total > 0 {
            self.totals.insert(gpu, total);
            self.note_ledger_change();
        }
        if overrun > 0 {
            let caller = match owner {
                WindowOwner::Proc(proc_id) => self.proc_dep_epoch(proc_id),
                WindowOwner::TransferServer => None,
            };
            let targets = self.reclaim_targets(location, caller, true);
            self.step_reclaim(ReclaimInput::SetOverrun {
                owner,
                gpu: location,
                item: iid,
                bytes: overrun,
                targets,
            });
        } else {
            self.clear_overrun(owner, location, iid);
        }

        // Exit the exclusive window and promote any queued window waiter / retry pending entries.
        self.step_reclaim(ReclaimInput::ExitWindow {
            owner,
            gpu: location,
        });

        let after_total = self.device_total_usage(location);
        if after_total < prev_total {
            self.on_gpu_space_freed(location);
        }

        let deployment = match owner {
            WindowOwner::Proc(pid) => Some(self.deployment_of_proc(pid)),
            WindowOwner::TransferServer => None,
        };
        Ok(Handling::Response(
            Response::WindowSettled(Usage {
                quotas: self.quotas_for(Some(id), &[gpu], deployment.as_deref()),
                host: self.host_storage().map_err(resource)?,
                tasks: Vec::new(),
            }),
            Vec::new(),
        ))
    }

    /// Handles [`Request::Reclaimed`]: records an engine head's progress or exhaustion on `gpu`,
    /// absorbs any unabsorbed overruns, and immediately retries pending entries (or fails any
    /// positive-shortfall pending entry whose targets are all exhausted).
    ///
    /// Ignores `exhausted = true` reports from an engine head whose workers are placed exclusively
    /// on other GPUs (for example, a sibling prefill replica on GPU 0 while a decode replica of
    /// the same `(deployment, epoch)` holds reclaimable KV cache segments on GPU 1).
    pub(super) fn reclaimed(
        &mut self,
        proc_id: ClientId,
        gpu: [u8; 16],
        exhausted: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.names.location_id(Location::Device { gpu })?;
        self.absorb_overruns(location);
        if exhausted && !self.head_handles_gpu(proc_id, location) {
            tracing::debug!(
                proc_id,
                gpu = %platform::DeviceUuid(gpu),
                "ignoring reclaim exhausted report from engine head not resident on GPU"
            );
            return Ok(Handling::ok(Response::ReclaimNoted));
        }
        self.step_reclaim(ReclaimInput::Reclaimed {
            proc_id,
            gpu: location,
            exhausted,
        });
        Ok(Handling::ok(Response::ReclaimNoted))
    }

    /// Handles [`Request::RequestReclaim`]: enqueues an explicit reclaim request (e.g. after a
    /// CUDA OOM inside a driver op) targeting reclaimable engine epochs on `gpu`.
    pub(super) fn request_reclaim(
        &mut self,
        (id, request_id): (ClientId, u64),
        owner: WindowOwner,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        gpu: [u8; 16],
        bytes: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.names.location_id(Location::Device { gpu })?;
        if bytes == 0 {
            return Ok(Handling::ok(Response::ReclaimSettled { freed: 0 }));
        }
        let targets = self.reclaim_targets(location, caller_dep_epoch, true);
        if targets.is_empty() {
            return Ok(Handling::ok(Response::ReclaimSettled { freed: 0 }));
        }
        let baseline = self.device_total_usage(location);
        let waiter = Box::new(ReclaimWaiter {
            location,
            bytes,
            baseline,
            is_transfer: owner == WindowOwner::TransferServer,
        });
        match self.enqueue_pending(
            (id, request_id),
            owner,
            caller_dep_epoch,
            location,
            targets,
            bytes,
            waiter,
        ) {
            Some(held) => Ok(held),
            None => Ok(Handling::ok(Response::ReclaimSettled { freed: 0 })),
        }
    }

    /// Handles [`Request::ExpirePending`]: expires every pending entry owned by
    /// `(deployment, epoch)` and lifts any reclaim demands they alone held.
    pub(super) fn expire_pending_for(
        &mut self,
        deployment: &str,
        epoch: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(dep) = self.names.find_deployment(deployment) else {
            return Ok(Handling::ok(Response::PendingExpired { expired: 0 }));
        };
        let before = self.reclaim.pending.len();
        self.step_reclaim(ReclaimInput::Expire {
            deployment: dep,
            epoch,
        });
        self.reclaim.arm_timer();
        let expired = before.saturating_sub(self.reclaim.pending.len()) as u64;
        Ok(Handling::ok(Response::PendingExpired { expired }))
    }

    /// Whether a guarded admission on `location` by `owner` must wait behind an active device
    /// window, an earlier FIFO pending request on `location`, or an unabsorbed overrun on
    /// `location`.
    pub(super) fn must_queue_on(&self, location: LocationId, owner: WindowOwner) -> bool {
        let window_busy = match self.reclaim.queue.window_holder(location) {
            Some(holder) => holder != owner,
            None => false,
        };
        window_busy
            || !self.reclaim.queue.pending_on(location).is_empty()
            || self.reclaim.overrun_on(location) > 0
    }

    /// Whether `caller_dep_epoch` is currently targeted by an active reclaim demand on `location`
    /// in the Verus-verified [`ReclaimQueue`].
    pub(super) fn is_reclaim_target_on(
        &self,
        location: LocationId,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
    ) -> bool {
        caller_dep_epoch.is_some_and(|(dep, epoch)| {
            self.reclaim
                .queue
                .has_demand_targeting(location, dep, epoch)
        })
    }

    /// Whether `caller_dep_epoch` may suspend and reclaim older engine epochs for a KV cache
    /// segment allocation (`Allocate { segment: Some(_) }`).
    pub(super) fn segment_can_reclaim(
        &self,
        location: LocationId,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
    ) -> bool {
        if self.is_reclaim_target_on(location, caller_dep_epoch) {
            return false;
        }
        self.reclaim_targets(location, caller_dep_epoch, false)
            .into_iter()
            .any(|(t_dep, t_epoch)| match caller_dep_epoch {
                Some((c_dep, c_epoch)) => t_dep != c_dep || t_epoch < c_epoch,
                None => true,
            })
    }

    /// Emits [`Event::LiftReclaim`] to the exact connected engine head `target` after the buffer
    /// pool emitted `Output::RegionCapLifted` for its session, for every GPU serving its
    /// deployment that currently has no active overrun or pending reclaim admission.
    pub(super) fn notify_region_cap_lifted(&mut self, target: &super::sessions::Engine) {
        let (deployment_name, target_epoch, target_generation) = target;
        let Some(dep_id) = self.names.find_deployment(deployment_name) else {
            return;
        };
        let heads: Vec<ClientId> = self
            .clients
            .iter()
            .filter(|(_, client)| {
                client.version >= 51
                    && matches!(
                        &client.role,
                        Some(Role::Head {
                            deployment,
                            epoch,
                            generation,
                            ..
                        }) if deployment == deployment_name
                            && *epoch == *target_epoch
                            && *generation == *target_generation
                    )
            })
            .map(|(&cid, _)| cid)
            .collect();
        if heads.is_empty() {
            return;
        }
        let gpus: Vec<[u8; 16]> = self
            .totals
            .keys()
            .copied()
            .filter(|gpu| {
                let Some(loc) = self.names.find_gpu(gpu) else {
                    return false;
                };
                self.ledger.quota(dep_id, loc).limit.is_some()
                    && self.reclaim.overrun_on(loc) == 0
                    && self.reclaim.queue.pending_on(loc).is_empty()
            })
            .collect();
        for &cid in &heads {
            let head_gpus = self.head_gpu_locations(cid);
            for &gpu in &gpus {
                if let Some(loc) = self.names.find_gpu(&gpu)
                    && !head_gpus.is_empty()
                    && !head_gpus.contains(&loc)
                {
                    continue;
                }
                self.events
                    .push((cid, Event::LiftReclaim { gpu }, Vec::new()));
            }
        }
    }

    /// Attempts to enqueue a refused or window-blocked [`Waiter`] into [`ReclaimQueue`].
    ///
    /// Returns `Some(Handling::Held)` if accepted by [`ReclaimQueue`], or `None` if the request
    /// cannot wait (caller is targeted by a standing demand, or there is neither a transient
    /// window/queue/overrun to wait behind nor a non-exhausted reclaimable target).
    pub(super) fn try_enqueue_admission(
        &mut self,
        (id, request_id): (ClientId, u64),
        owner: WindowOwner,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        location: LocationId,
        (add_bytes, in_quota): (u64, bool),
        waiter: Box<dyn Waiter>,
    ) -> Option<Handling> {
        // Prevent circular wait: never enqueue a caller whose own epoch is already targeted by an
        // active reclaim demand on `location`.
        if let Some((dep, epoch)) = caller_dep_epoch
            && self
                .reclaim
                .queue
                .has_demand_targeting(location, dep, epoch)
        {
            return None;
        }
        let window_busy = matches!(
            self.reclaim.queue.window_holder(location),
            Some(holder) if holder != owner
        );
        let pending_ahead = !self.reclaim.queue.pending_on(location).is_empty();
        let overrun_ahead = self.reclaim.overrun_on(location) > 0;
        let shortfall = self.compute_shortfall(
            caller_dep_epoch,
            location,
            add_bytes,
            in_quota,
            waiter.proposed_limit(),
        );

        // Zero-shortfall FIFO wait behind an active window, queue, or overrun: lets single-epoch
        // admissions (e.g. KV cache segment grow during a transient TransferServer measurement
        // window) wait cleanly without spurious refusal.
        if shortfall == 0 {
            if !window_busy && !pending_ahead && !overrun_ahead {
                return None;
            }
            return self.enqueue_pending(
                (id, request_id),
                owner,
                caller_dep_epoch,
                location,
                Vec::new(),
                0,
                waiter,
            );
        }

        let targets = self.reclaim_targets(location, caller_dep_epoch, false);
        if targets.is_empty() {
            // If a window, earlier waiter, or overrun is active, queue as a zero-shortfall FIFO
            // waiter and re-check (or promote/refuse) once it reaches the head.
            if window_busy || pending_ahead || overrun_ahead {
                return self.enqueue_pending(
                    (id, request_id),
                    owner,
                    caller_dep_epoch,
                    location,
                    Vec::new(),
                    0,
                    waiter,
                );
            }
            return None;
        }

        self.enqueue_pending(
            (id, request_id),
            owner,
            caller_dep_epoch,
            location,
            targets,
            shortfall,
            waiter,
        )
    }

    /// Submits `ReclaimInput::Enqueue` and intercepts any synchronous `PendingRefused` for `id` so
    /// the caller receives `None` (falling through to an immediate refusal) instead of setting
    /// `client.held = true` after a reply.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_pending(
        &mut self,
        (client, request_id): (ClientId, u64),
        requester: WindowOwner,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        gpu: LocationId,
        targets: Vec<(DeploymentId, u64)>,
        bytes: u64,
        waiter: Box<dyn Waiter>,
    ) -> Option<Handling> {
        let id = self.reclaim.next_req;
        self.reclaim.next_req += 1;
        let deadline = Instant::now() + self.reclaim.pending_deadline;
        self.reclaim.pending.insert(
            id,
            PendingPayload {
                client,
                request_id,
                deadline,
                waiter,
            },
        );
        self.reclaim.queue.take(ReclaimInput::Enqueue {
            id,
            requester,
            gpu,
            deployment: caller_dep_epoch.map(|(d, _)| d),
            epoch: caller_dep_epoch.map(|(_, e)| e),
            bytes,
            targets,
        });
        let mut refused_now = false;
        let mut other_outputs = Vec::new();
        while let Some(out) = self.reclaim.queue.next() {
            match out {
                ReclaimOutput::PendingRefused { id: rid, .. } if rid == id => {
                    refused_now = true;
                }
                other => other_outputs.push(other),
            }
        }
        if refused_now {
            self.reclaim.pending.remove(&id);
        }
        self.reclaim.arm_timer();
        self.dispatch_reclaim_outputs(other_outputs);
        (!refused_now).then_some(Handling::Held)
    }

    /// Returns reclaimable `(deployment, epoch)` holders on `location`:
    /// - enforces same-deployment epoch monotonicity for engine epochs (`caller_epoch > 0`): an
    ///   engine epoch never targets itself or any newer epoch of its own deployment
    ///   (`dep == caller_dep ==> epoch < caller_epoch`), while cross-deployment epochs remain
    ///   eligible;
    /// - control-plane callers (`None` for Transfer Server, or `epoch == 0` for daemon `Restore`)
    ///   may reclaim any live engine epoch, targeting only each deployment's oldest epoch when
    ///   multiple epochs coexist;
    /// - if `allow_self_fallback` is true and no older/other epoch holds reclaimable memory
    ///   (single-epoch OOM recovery or overrun absorption), falls back to `caller_dep_epoch`
    ///   itself (never to a newer epoch of the same deployment).
    fn reclaim_targets(
        &self,
        location: LocationId,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        allow_self_fallback: bool,
    ) -> Vec<(DeploymentId, u64)> {
        let is_control_plane = matches!(caller_dep_epoch, None | Some((_, 0)));
        let holders = self.ledger.gpu_epoch_holders(location);
        let mut targets: Vec<(DeploymentId, u64)> = holders
            .iter()
            .copied()
            .filter(|&(dep, epoch)| {
                self.reclaim.queue.is_reclaimable_epoch(dep, epoch)
                    && match caller_dep_epoch {
                        Some((caller_dep, caller_epoch))
                            if caller_epoch > 0 && dep == caller_dep =>
                        {
                            epoch < caller_epoch
                        }
                        _ => true,
                    }
            })
            .collect();
        if targets.is_empty() && allow_self_fallback {
            if let Some((dep, epoch)) = caller_dep_epoch
                && epoch > 0
            {
                if self.reclaim.queue.is_reclaimable_epoch(dep, epoch) {
                    targets.push((dep, epoch));
                }
            } else {
                targets = holders
                    .into_iter()
                    .filter(|&(dep, epoch)| self.reclaim.queue.is_reclaimable_epoch(dep, epoch))
                    .collect();
            }
        }
        // Prefer epochs that actually retain KV cache segments on `location`: a starting successor
        // holding only weights/process/private storage has no KV cache to reclaim, and targeting it
        // on a Transfer Server overrun would block its own admissions from waiting on the
        // predecessor. Fall back to all candidates when none holds `CacheSegment` (such as
        // non-segment test fixtures).
        let cache_holders: Vec<(DeploymentId, u64)> = targets
            .iter()
            .copied()
            .filter(|&(dep, epoch)| self.tally.epoch_holds_cache_segments(dep, location, epoch))
            .collect();
        if !cache_holders.is_empty() {
            targets = cache_holders;
        }
        // When a control-plane caller (such as the Transfer Server retaining its CUDA context or
        // the daemon restoring offloaded weights) triggers reclaim while multiple epochs of the
        // same deployment coexist on `location`, target only each deployment's oldest epoch so a
        // starting successor is never marked as a reclaim target against its own switch.
        if is_control_plane && targets.len() > 1 {
            let mut oldest_by_dep: BTreeMap<DeploymentId, u64> = BTreeMap::new();
            for &(dep, epoch) in &targets {
                oldest_by_dep
                    .entry(dep)
                    .and_modify(|cur| *cur = (*cur).min(epoch))
                    .or_insert(epoch);
            }
            targets.retain(|&(dep, epoch)| oldest_by_dep.get(&dep) == Some(&epoch));
        }
        targets
    }

    /// Exact shortfall for a guarded raise on `location` (exact deficit against calibrated device
    /// room and deployment quota limit plus any unabsorbed overrun and pending derive rounding).
    pub(super) fn compute_shortfall(
        &self,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        location: LocationId,
        add_bytes: u64,
        in_quota: bool,
        proposed_limit: Option<u64>,
    ) -> u64 {
        let overrun = self.reclaim.overrun_on(location);
        let add_bytes = add_bytes.saturating_add(self.pending_derive_rounding(location));
        let core_deficit = match caller_dep_epoch {
            Some((dep, _)) => {
                let mut deficit = self
                    .ledger
                    .shortfall(Some(dep), location, add_bytes, in_quota);
                if in_quota && let Some(limit) = proposed_limit {
                    let q = self.ledger.quota(dep, location);
                    if let Some(used) = q.usage() {
                        let need = u128::from(used) + u128::from(add_bytes);
                        let extra = u64::try_from(need.saturating_sub(u128::from(limit)))
                            .unwrap_or(u64::MAX);
                        deficit = deficit.max(extra);
                    }
                }
                deficit
            }
            None => {
                let mut worst = self.ledger.device(location).room.map_or(0, |room| {
                    self.ledger
                        .device(location)
                        .usage()
                        .unwrap_or(u64::MAX)
                        .saturating_add(add_bytes)
                        .saturating_sub(room)
                });
                for ((dep, loc, _), _) in self.ledger.list_limits() {
                    if *loc == location {
                        worst =
                            worst.max(self.ledger.shortfall(Some(*dep), location, add_bytes, true));
                    }
                }
                worst
            }
        };
        core_deficit.saturating_add(overrun)
    }

    /// Total physical bytes accounted on `location` (ledger device usage + unabsorbed overruns).
    pub(super) fn device_total_usage(&self, location: LocationId) -> u64 {
        let base = self.ledger.device(location).usage().unwrap_or(u64::MAX);
        base.saturating_add(self.reclaim.overrun_on(location))
    }

    /// Settles `bytes` for `(owner, location, item)` into [`DeviceStorage`] unconditionally:
    /// returns `Ok(0)` if booked cleanly in full, or `Ok(overrun)` when `bytes` exceeded soft
    /// quota limit or startup device room and only the available headroom could be booked inside
    /// `DeviceStorage` while `overrun` is recorded in [`ReclaimQueue`].
    fn settle_measured_item(
        &mut self,
        owner: WindowOwner,
        location: LocationId,
        item: ItemId,
        bytes: u64,
    ) -> Result<u64, (ErrorKind, String)> {
        let current_booked = self.current_booked(owner, location, item);
        let delta = bytes.saturating_sub(current_booked);
        let rounding = self.pending_derive_rounding(location);
        if delta > 0 && rounding > 0 {
            let avail = self.available_headroom(owner, location, item);
            if delta > avail {
                let book = current_booked.saturating_add(avail);
                if book != current_booked {
                    let partial_input = match owner {
                        WindowOwner::Proc(proc_id) => Input::Reserve {
                            proc_id,
                            gpu: location,
                            limit: None,
                            items: vec![(item, book)],
                        },
                        WindowOwner::TransferServer => Input::TransferServerReserve {
                            gpu: location,
                            items: vec![(item, book)],
                        },
                    };
                    let _ = self.take(partial_input);
                }
                return Ok(bytes.saturating_sub(book));
            }
        }
        let input = match owner {
            WindowOwner::Proc(proc_id) => Input::Reserve {
                proc_id,
                gpu: location,
                limit: None,
                items: vec![(item, bytes)],
            },
            WindowOwner::TransferServer => Input::TransferServerReserve {
                gpu: location,
                items: vec![(item, bytes)],
            },
        };
        match self.take(input) {
            Answer::Done(Done::Reserved { .. }) => Ok(0),
            Answer::Refused(Refusal::QuotaExceeded | Refusal::DeviceExceeded) => {
                let current_booked = self.current_booked(owner, location, item);
                let delta = bytes.saturating_sub(current_booked);
                let avail = self.available_headroom(owner, location, item);
                let book = current_booked.saturating_add(delta.min(avail));
                if book != current_booked {
                    let fallback_input = match owner {
                        WindowOwner::Proc(proc_id) => Input::Reserve {
                            proc_id,
                            gpu: location,
                            limit: None,
                            items: vec![(item, book)],
                        },
                        WindowOwner::TransferServer => Input::TransferServerReserve {
                            gpu: location,
                            items: vec![(item, book)],
                        },
                    };
                    let _ = self.take(fallback_input);
                }
                Ok(bytes.saturating_sub(book))
            }
            Answer::Refused(reason) => Err(refused(reason, "settling measured GPU storage")),
            _ => Err(invalid(
                "settling measured GPU storage: ledger gave no answer",
            )),
        }
    }

    /// Absorbs any active overruns on `location` back into [`DeviceStorage`] as space frees,
    /// updating or clearing them in [`ReclaimQueue`] so overrun-only demands lift automatically.
    fn absorb_overruns(&mut self, location: LocationId) {
        let entries: Vec<OverrunEntry> = self
            .reclaim
            .queue
            .overruns()
            .iter()
            .filter(|ov| ov.gpu == location)
            .cloned()
            .collect();
        for ov in entries {
            let current = self.current_booked(ov.owner, ov.gpu, ov.item);
            let target = current.saturating_add(ov.bytes);
            match self.settle_measured_item(ov.owner, ov.gpu, ov.item, target) {
                Ok(0) | Err(_) => {
                    self.step_reclaim(ReclaimInput::SetOverrun {
                        owner: ov.owner,
                        gpu: ov.gpu,
                        item: ov.item,
                        bytes: 0,
                        targets: Vec::new(),
                    });
                }
                Ok(remaining) if remaining != ov.bytes => {
                    self.step_reclaim(ReclaimInput::SetOverrun {
                        owner: ov.owner,
                        gpu: ov.gpu,
                        item: ov.item,
                        bytes: remaining,
                        targets: ov.targets,
                    });
                }
                Ok(_) => {}
            }
        }
    }

    fn current_booked(&self, owner: WindowOwner, location: LocationId, item: ItemId) -> u64 {
        match owner {
            WindowOwner::Proc(proc_id) => self
                .ledger
                .list_procs()
                .find(|(id, _)| *id == proc_id)
                .and_then(|(_, proc_state)| {
                    proc_state
                        .reservations
                        .iter()
                        .find(|((loc, it), _)| *loc == location && *it == item)
                        .map(|(_, bytes)| *bytes)
                })
                .unwrap_or(0),
            WindowOwner::TransferServer => self
                .ledger
                .transfer_reservations()
                .iter()
                .find(|((loc, it), _)| *loc == location && *it == item)
                .map_or(0, |(_, bytes)| *bytes),
        }
    }

    fn available_headroom(&self, owner: WindowOwner, location: LocationId, item: ItemId) -> u64 {
        // Protect exact unbooked hardware-granularity rounding bytes already committed to active
        // in-flight derivations on `location` so neither `WindowEnd` nor `absorb_overruns` can
        // consume the slack needed by `Derive::done(observed)`.
        let rounding = self.pending_derive_rounding(location);
        let mut avail = self.ledger.device(location).room.map_or(u64::MAX, |room| {
            room.saturating_sub(
                self.ledger
                    .device(location)
                    .usage()
                    .unwrap_or(u64::MAX)
                    .saturating_add(rounding),
            )
        });
        if item_quota_class_exec(item).in_quota() {
            match owner {
                WindowOwner::Proc(proc_id) => {
                    if let Some((_, proc_state)) =
                        self.ledger.list_procs().find(|(id, _)| *id == proc_id)
                    {
                        let q = self.ledger.quota(proc_state.identity.deployment, location);
                        if let Some(limit) = q.limit {
                            avail = avail.min(limit.saturating_sub(
                                q.usage().unwrap_or(u64::MAX).saturating_add(rounding),
                            ));
                        }
                    }
                }
                WindowOwner::TransferServer => {
                    for ((dep, loc, _), _) in self.ledger.list_limits() {
                        if *loc == location {
                            let q = self.ledger.quota(*dep, location);
                            if let Some(limit) = q.limit {
                                avail = avail.min(limit.saturating_sub(
                                    q.usage().unwrap_or(u64::MAX).saturating_add(rounding),
                                ));
                            }
                        }
                    }
                }
            }
        }
        avail
    }

    /// Connected engine head client IDs (`Role::Head` with `epoch > 0` and protocol `>= 51`) for
    /// `(deployment, epoch)`.
    fn connected_engine_heads(&self, dep: DeploymentId, epoch: u64) -> Vec<ClientId> {
        let dep_name = self.names.deployment(dep);
        self.clients
            .iter()
            .filter(|(_, client)| {
                client.version >= 51
                    && matches!(
                        &client.role,
                        Some(Role::Head {
                            deployment,
                            epoch: head_epoch,
                            ..
                        }) if *head_epoch == epoch && *head_epoch > 0 && deployment == dep_name
                    )
            })
            .map(|(&cid, _)| cid)
            .collect()
    }

    /// Returns the GPU locations where the engine identified by `head_id`
    /// (`Role::Head { deployment, epoch, generation }`, `epoch > 0`) currently holds process
    /// reservations or ledger storages via its matching-generation workers.
    ///
    /// An empty set means this engine head has no placed workers on any GPU yet (for example, a
    /// freshly relaunched head connecting after a crash before its workers reserve).
    fn head_gpu_locations(&self, head_id: ClientId) -> BTreeSet<LocationId> {
        let Some(client) = self.clients.get(&head_id) else {
            return BTreeSet::new();
        };
        let Some(Role::Head {
            deployment,
            epoch,
            generation,
            ..
        }) = &client.role
        else {
            return BTreeSet::new();
        };
        if *epoch == 0 {
            return BTreeSet::new();
        }
        let Some(dep) = self.names.find_deployment(deployment) else {
            return BTreeSet::new();
        };
        let mut gpus = BTreeSet::new();
        for (_, proc_state) in self.ledger.list_procs() {
            if proc_state.identity.deployment == dep
                && proc_state.epoch == *epoch
                && proc_state.identity.generation == *generation
            {
                for &((loc, _), bytes) in &proc_state.reservations {
                    if bytes > 0 && self.names.gpu(loc).is_some() {
                        gpus.insert(loc);
                    }
                }
                let mut scope_locs = BTreeSet::new();
                self.tally.extend_scope_locations(
                    dep,
                    proc_state.identity.scope,
                    *epoch,
                    &mut scope_locs,
                );
                for loc in scope_locs {
                    if self.names.gpu(loc).is_some() {
                        gpus.insert(loc);
                    }
                }
            }
        }
        gpus
    }

    /// Connected engine heads of `(dep, epoch)` responsible for reclaiming `location`:
    /// - if one or more connected heads of `(dep, epoch)` have matching-generation workers holding
    ///   reservations or storages on `location`, returns exactly those resident heads;
    /// - otherwise (for example, a freshly relaunched head whose superseded workers or retained
    ///   segments still occupy `location`), falls back to heads of `(dep, epoch)` with no placed
    ///   workers on any other GPU, excluding heads placed exclusively on other GPUs.
    fn reclaim_heads_for_gpu(
        &self,
        dep: DeploymentId,
        epoch: u64,
        location: LocationId,
    ) -> Vec<ClientId> {
        let mut resident = Vec::new();
        let mut unplaced = Vec::new();
        for cid in self.connected_engine_heads(dep, epoch) {
            let gpus = self.head_gpu_locations(cid);
            if gpus.contains(&location) {
                resident.push(cid);
            } else if gpus.is_empty() {
                unplaced.push(cid);
            }
        }
        if !resident.is_empty() {
            resident
        } else {
            unplaced
        }
    }

    /// Whether connected engine head `head_id` is an eligible reclaim listener and reporter for
    /// `location` under its `(deployment, epoch)`.
    fn head_handles_gpu(&self, head_id: ClientId, location: LocationId) -> bool {
        let Some(client) = self.clients.get(&head_id) else {
            return false;
        };
        let Some(Role::Head {
            deployment, epoch, ..
        }) = &client.role
        else {
            return false;
        };
        if *epoch == 0 || client.version < 51 {
            return false;
        }
        let Some(dep) = self.names.find_deployment(deployment) else {
            return false;
        };
        self.reclaim_heads_for_gpu(dep, *epoch, location)
            .contains(&head_id)
    }

    /// Returns `(DeploymentId, epoch)` for a connected worker `proc_id`.
    pub(super) fn proc_dep_epoch(&self, proc_id: ClientId) -> Option<(DeploymentId, u64)> {
        self.ledger
            .list_procs()
            .find(|(id, _)| *id == proc_id)
            .map(|(_, st)| (st.identity.deployment, st.epoch))
    }

    /// Steps [`ReclaimQueue`] with `input` and dispatches all emitted outputs.
    fn step_reclaim(&mut self, input: ReclaimInput) {
        self.reclaim.queue.take(input);
        let mut outputs = Vec::new();
        while let Some(out) = self.reclaim.queue.next() {
            outputs.push(out);
        }
        self.dispatch_reclaim_outputs(outputs);
    }

    fn dispatch_reclaim_outputs(&mut self, outputs: Vec<ReclaimOutput>) {
        let mut retry_gpus: Vec<LocationId> = Vec::new();
        for out in outputs {
            match out {
                ReclaimOutput::SendReclaim {
                    proc_id,
                    gpu,
                    bytes,
                    ..
                } => {
                    if let Some(gpu_uuid) = self.names.gpu(gpu)
                        && self.head_handles_gpu(proc_id, gpu)
                    {
                        self.events.push((
                            proc_id,
                            Event::Reclaim {
                                gpu: gpu_uuid,
                                bytes,
                            },
                            Vec::new(),
                        ));
                    }
                }
                ReclaimOutput::LiftReclaim {
                    gpu,
                    deployment,
                    epoch,
                } => {
                    if let Some(gpu_uuid) = self.names.gpu(gpu) {
                        for cid in self.reclaim_heads_for_gpu(deployment, epoch, gpu) {
                            self.events.push((
                                cid,
                                Event::LiftReclaim { gpu: gpu_uuid },
                                Vec::new(),
                            ));
                        }
                    }
                }
                ReclaimOutput::WindowGranted { owner, tag, .. } => {
                    let client_id = match owner {
                        WindowOwner::Proc(pid) => Some(pid),
                        WindowOwner::TransferServer => self.transfers.client,
                    };
                    if let Some(client_id) = client_id {
                        self.clear_client_held(client_id);
                        self.respond(client_id, tag, Response::WindowEntered, &[]);
                        self.serve_queue(client_id);
                    }
                }
                ReclaimOutput::PendingRefused { id, reason, .. } => {
                    self.complete_refused_pending(id, reason);
                }
                ReclaimOutput::RetryPending { gpu } => {
                    if !retry_gpus.contains(&gpu) {
                        retry_gpus.push(gpu);
                    }
                }
                ReclaimOutput::WindowQueued { .. }
                | ReclaimOutput::WindowExited { .. }
                | ReclaimOutput::WindowRefused { .. }
                | ReclaimOutput::PendingQueued { .. }
                | ReclaimOutput::PendingGranted { .. } => {}
            }
        }
        for gpu in retry_gpus {
            self.try_resolve_pending(gpu);
        }
    }

    /// Sends the refusal (or partial reclaim result) for a pending entry removed by
    /// [`ReclaimQueue`] (`Exhausted`, `Deadline`, `NothingToReclaim`, `RequesterGone`, `Invalid`).
    fn complete_refused_pending(&mut self, req_id: u64, reason: ReclaimRefusal) {
        let Some(entry) = self.reclaim.pending.remove(&req_id) else {
            return;
        };
        self.reclaim.arm_timer();
        if matches!(reason, ReclaimRefusal::RequesterGone) {
            return;
        }
        let reason_str = match reason {
            ReclaimRefusal::Exhausted => "all reclaimable epochs exhausted",
            ReclaimRefusal::Deadline => "reclaim deadline expired or update cancelled",
            ReclaimRefusal::NothingToReclaim => "no reclaimable epoch holds memory on GPU",
            ReclaimRefusal::RequesterGone => "requester gone",
            ReclaimRefusal::Invalid => "invalid reclaim request",
        };
        let reply = entry.waiter.refuse_response(self, reason_str);
        self.clear_client_held(entry.client);
        self.respond(entry.client, entry.request_id, reply, &[]);
        self.serve_queue(entry.client);
    }

    /// Promotes a zero-shortfall FIFO head entry in place to an active reclaim demand if it now
    /// has a positive shortfall. Returns `true` if `head_id` was removed (refused synchronously)
    /// so the caller should advance to the next queued entry.
    fn promote_head_if_needed(&mut self, location: LocationId, head_id: u64) -> bool {
        let Some((add_bytes, in_quota, caller, proposed_limit)) =
            self.reclaim.pending.get(&head_id).and_then(|p| {
                let (add, iq) = p.waiter.promotion_need(self, p.client)?;
                let caller = p.waiter.caller_dep_epoch(self, p.client);
                let proposed_limit = p.waiter.proposed_limit();
                Some((add, iq, caller, proposed_limit))
            })
        else {
            return false;
        };
        let shortfall =
            self.compute_shortfall(caller, location, add_bytes, in_quota, proposed_limit);
        if shortfall == 0 {
            return false;
        }
        let targets = self.reclaim_targets(location, caller, false);
        self.step_reclaim(ReclaimInput::Promote {
            id: head_id,
            bytes: shortfall,
            targets,
        });
        !self.reclaim.pending.contains_key(&head_id)
    }

    /// Re-notifies all live, non-exhausted engine heads currently targeted for `location` in
    /// [`ReclaimQueue`] with the exact remaining `shortfall` when the FIFO head pending entry
    /// still cannot fit after space freed or a partial reclaim report arrived.
    fn renotify_remaining_shortfall(&mut self, location: LocationId, shortfall: u64) {
        if shortfall == 0 {
            return;
        }
        let Some(gpu) = self.names.gpu(location) else {
            return;
        };
        let targets: Vec<(DeploymentId, u64)> = self
            .reclaim
            .queue
            .demands()
            .iter()
            .filter(|d| d.gpu == location && !d.exhausted)
            .map(|d| (d.deployment, d.epoch))
            .collect();
        for (dep, epoch) in targets {
            for cid in self.reclaim_heads_for_gpu(dep, epoch, location) {
                self.events.push((
                    cid,
                    Event::Reclaim {
                        gpu,
                        bytes: shortfall,
                    },
                    Vec::new(),
                ));
            }
        }
    }

    /// Attempts to resolve pending entries on `location` in strict FIFO order while no device
    /// window is held on `location`.
    fn try_resolve_pending(&mut self, location: LocationId) {
        loop {
            if self.reclaim.queue.window_holder(location).is_some() {
                return;
            }
            let queued = self.reclaim.queue.pending_on(location);
            let Some(&head_id) = queued.first() else {
                return;
            };
            if self.reclaim.overrun_on(location) > 0 {
                if self.reclaim.queue.pending_bytes(head_id) == Some(0)
                    && self.promote_head_if_needed(location, head_id)
                {
                    continue;
                }
                return;
            }
            let Some(mut payload) = self.reclaim.pending.remove(&head_id) else {
                self.step_reclaim(ReclaimInput::Resolve {
                    id: head_id,
                    granted: true,
                });
                continue;
            };
            match payload
                .waiter
                .try_complete(self, payload.client, payload.request_id)
            {
                WaiterOutcome::Replied(cid) => {
                    self.reclaim.arm_timer();
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: head_id,
                        granted: true,
                    });
                    self.serve_queue(cid);
                }
                WaiterOutcome::HandedOff => {
                    self.reclaim.arm_timer();
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: head_id,
                        granted: true,
                    });
                }
                WaiterOutcome::RetryLater { quota_refused } => {
                    let was_zero = self.reclaim.queue.pending_bytes(head_id) == Some(0);
                    let remaining = if quota_refused && !was_zero {
                        payload
                            .waiter
                            .promotion_need(self, payload.client)
                            .map(|(add, iq)| {
                                let caller = payload.waiter.caller_dep_epoch(self, payload.client);
                                let proposed_limit = payload.waiter.proposed_limit();
                                self.compute_shortfall(caller, location, add, iq, proposed_limit)
                            })
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    self.reclaim.pending.insert(head_id, payload);
                    self.reclaim.arm_timer();
                    if quota_refused && was_zero && self.promote_head_if_needed(location, head_id) {
                        continue;
                    }
                    if remaining > 0 {
                        self.renotify_remaining_shortfall(location, remaining);
                    }
                    return;
                }
            }
        }
    }
}

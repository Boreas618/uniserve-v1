//! Non-blocking per-GPU reclaim coordination, FIFO pending admission queue, and exclusive
//! per-GPU device measurement windows for the Storage Server.
//!
//! All state transitions for windows, pending entries, unabsorbed driver overruns, reclaimable
//! engine epochs, and unified standing reclaim demands live in the Verus-verified [`ReclaimQueue`]
//! state machine (`hlse_core::device_storage::ReclaimQueue`). This module is a thin event-driven
//! RPC shell around [`ReclaimQueue`]: it holds only the per-request [`Waiter`] payload while a
//! client is suspended via [`Handling::Held`], converging strictly on protocol and lifecycle
//! events with zero wall-clock deadline timers.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use ::storage::protocol::{
    ErrorKind, Event, Location, Response, Role, Rounds, Segment, Span, StorageTag, TensorRecord,
    Usage,
};
use hlse_core::device_storage::{
    Credit, CreditBook, CreditImage, CreditInput, CreditOutput, DeploymentEpochs, DeploymentId,
    Done, EpochDelta, GivenUp, Handover, ItemId, LocationId, OverrunEntry, ReclaimCoordinator,
    ReclaimCoordinatorImage, ReclaimEvent, ReclaimImage, ReclaimInput, ReclaimOutput,
    ReclaimRefusal, ReclaimStep, Refusal, WindowOwner, item_quota_class,
};
use hlse_core::machine::Machine as _;

use super::ledger::{Answer, Input, refused};
use super::plans::Plans;
use super::succession::{EmptyWitness, MustBeEmpty};
use super::tensors::ReserveError;
use super::{ClientId, Handling, Server};
use crate::control::{invalid, resource};

/// Caller identity for reclaim targeting and shortfall computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Caller {
    /// Host-wide control plane (e.g. Transfer Server) with no deployment or epoch.
    Host,
    /// Unepoched deployment-scoped control plane (e.g. daemon `Restore`).
    Deployment(DeploymentId),
    /// Engine worker or head belonging to a concrete `(deployment, epoch)`.
    Epoch(DeploymentId, u64),
}

impl Caller {
    pub(super) fn deployment(self) -> Option<DeploymentId> {
        match self {
            Self::Host => None,
            Self::Deployment(dep) | Self::Epoch(dep, _) => Some(dep),
        }
    }

    pub(super) fn epoch(self) -> Option<u64> {
        match self {
            Self::Host | Self::Deployment(_) => None,
            Self::Epoch(_, epoch) => Some(epoch),
        }
    }

    fn is_control_plane(self) -> bool {
        self.epoch().is_none()
    }
}

/// Outcome of re-evaluating a [`Waiter`] at the FIFO head of its GPU's pending queue.
pub(super) enum WaiterOutcome {
    /// Request completed and sent a reply to `client`; resume serving `client`'s queue.
    Replied(ClientId),
    /// Request handed off to an asynchronous Transfer Server follow-up (e.g. device `Allocate`);
    /// remove from [`ReclaimQueue`] while keeping the client held until the follow-up replies.
    HandedOff,
    /// Multi-GPU group was aborted and removed while promoting a sibling GPU (error reply already
    /// dispatched); do not re-insert or re-resolve this member entry.
    GroupAborted,
    /// Request still cannot complete; remain at the FIFO head (`quota_refused` is true when
    /// refusal came from `QuotaExceeded`/`DeviceExceeded` so a zero-shortfall head can promote).
    RetryLater { quota_refused: bool },
}

/// Multi-GPU server operation suspended in [`Waiter::Operation`] until every target GPU clears
/// admission and reclaim.
pub(super) enum SuspendedOperation {
    /// Pending single- or multi-GPU tensor derivation (`Request::Derive`).
    Derive {
        deployment: String,
        tensors: Vec<(Location, TensorRecord)>,
        spans: Vec<Span>,
        rounds: Rounds,
    },
    /// Pending single- or multi-GPU host-to-GPU weight restore (`Request::Restore`).
    Restore { deployment: String, epoch: u64 },
}

/// Pending request suspended in [`ReclaimQueue`] while its client is [`Handling::Held`].
pub(super) enum Waiter {
    /// Pending device storage allocation (`Request::Allocate`).
    Allocate {
        location: LocationId,
        gpu: [u8; 16],
        bytes: u64,
        segment: Option<Segment>,
        settlement_retries: u8,
    },
    /// Pending atomic batch device allocation (`Request::AllocateBatch`).
    AllocateBatch {
        location: LocationId,
        gpu: [u8; 16],
        sizes: Vec<u64>,
        segments: Vec<Option<Segment>>,
        total_bytes: u64,
        settlement_retries: u8,
    },
    /// Pending quota reservation (`Request::Quota`).
    Quota {
        owner: WindowOwner,
        gpu: [u8; 16],
        location: LocationId,
        total: u64,
        limit: Option<u64>,
        outside_limit: Option<u64>,
        tags: Vec<(StorageTag, u64)>,
    },
    /// Pending explicit OOM reclaim request (`Request::RequestReclaim`).
    Reclaim {
        location: LocationId,
        bytes: u64,
        baseline: u64,
        is_transfer: bool,
    },
    /// Pending single- or multi-GPU server operation (`Request::Derive` or `Request::Restore`),
    /// stored once under its first target GPU's pending id with `members` mapping every target GPU
    /// to `(pending_id, needed_bytes)`.
    Operation {
        operation: SuspendedOperation,
        members: BTreeMap<LocationId, (u64, u64)>,
    },
    /// Additional target GPU entry belonging to a multi-GPU [`Waiter::Operation`] stored at
    /// `primary`.
    Sibling {
        primary: u64,
        location: LocationId,
        needed_bytes: u64,
    },
}

impl Waiter {
    /// GPU location this waiter is queued on.
    fn location(&self) -> Option<LocationId> {
        match self {
            Self::Allocate { location, .. }
            | Self::AllocateBatch { location, .. }
            | Self::Quota { location, .. }
            | Self::Reclaim { location, .. }
            | Self::Sibling { location, .. } => Some(*location),
            Self::Operation { members, .. } => members.keys().next().copied(),
        }
    }

    /// Member `(pending_id, needed_bytes)` map for a single- or multi-GPU operation waiter.
    fn members(&self) -> Option<&BTreeMap<LocationId, (u64, u64)>> {
        match self {
            Self::Operation { members, .. } => Some(members),
            _ => None,
        }
    }

    /// Whether this waiter belongs to the Transfer Server (dropped on Transfer Server exit).
    fn is_transfer_server(&self) -> bool {
        match self {
            Self::Quota { owner, .. } => matches!(owner, WindowOwner::TransferServer),
            Self::Reclaim { is_transfer, .. } => *is_transfer,
            Self::Allocate { .. }
            | Self::AllocateBatch { .. }
            | Self::Operation { .. }
            | Self::Sibling { .. } => false,
        }
    }

    /// Whether this waiter is a pure transient Transfer Server `StorageTag::Staging` reservation
    /// (`limit == None`, `outside_limit == None`, all tags are `StorageTag::Staging`) whose
    /// physical shortfall on `location` is currently `0`.
    fn is_ready_transient_transfer_staging(
        &self,
        server: &Server,
        client: ClientId,
        location: LocationId,
    ) -> bool {
        let Self::Quota {
            owner: WindowOwner::TransferServer,
            location: waiter_loc,
            limit: None,
            outside_limit: None,
            tags,
            ..
        } = self
        else {
            return false;
        };
        if *waiter_loc != location
            || tags.is_empty()
            || !tags.iter().all(|&(tag, _)| tag == StorageTag::Staging)
        {
            return false;
        }
        let caller = self.caller(server, client);
        let (add, in_quota) =
            server.reservation_raise_delta(WindowOwner::TransferServer, location, tags);
        add == 0 || server.physical_shortfall(caller, location, add, in_quota, None) == 0
    }

    /// Caller identity for reclaim target filtering (`Caller::Host` for Transfer Server,
    /// `Caller::Deployment` for unepoched daemon control-plane operations such as `Restore`).
    fn caller(&self, server: &Server, client: ClientId) -> Caller {
        match self {
            Self::Quota {
                owner: WindowOwner::TransferServer,
                ..
            } => Caller::Host,
            Self::Operation {
                operation: SuspendedOperation::Restore { deployment, .. },
                ..
            } => server
                .store
                .names
                .find_deployment(deployment)
                .map_or(Caller::Host, Caller::Deployment),
            Self::Sibling { primary, .. } => server.reclaim.pending.get(primary).map_or_else(
                || server.proc_caller(client),
                |p| p.waiter.caller(server, p.client),
            ),
            Self::Allocate { .. }
            | Self::AllocateBatch { .. }
            | Self::Quota {
                owner: WindowOwner::Proc(_),
                ..
            }
            | Self::Reclaim { .. }
            | Self::Operation {
                operation: SuspendedOperation::Derive { .. },
                ..
            } => server.proc_caller(client),
        }
    }

    /// Exact additional bytes and whether they count inside deployment quota, used when promoting
    /// a zero-shortfall FIFO head waiter in place (`ReclaimInput::Promote`).
    fn promotion_need(&self, server: &Server, _client: ClientId) -> Option<(u64, bool)> {
        match self {
            Self::Allocate { bytes, .. } => Some((*bytes, true)),
            Self::AllocateBatch { total_bytes, .. } => Some((*total_bytes, true)),
            Self::Quota {
                owner,
                location,
                limit,
                tags,
                ..
            } => {
                let (add, in_quota) = server.reservation_raise_delta(*owner, *location, tags);
                if add > 0 {
                    Some((add, in_quota || limit.is_some()))
                } else if limit.is_some() {
                    Some((0, true))
                } else {
                    None
                }
            }
            Self::Operation { members, .. } => {
                members.values().next().map(|&(_, needed)| (needed, true))
            }
            Self::Sibling { needed_bytes, .. } => Some((*needed_bytes, true)),
            Self::Reclaim { .. } => None,
        }
    }

    /// Optional proposed quota limit carried by a reservation waiter.
    fn proposed_limit(&self) -> Option<u64> {
        match *self {
            Self::Quota { limit, .. } => limit,
            _ => None,
        }
    }

    /// Remaining ledger shortfall on `location` that engine epochs must still reclaim for this
    /// waiter (excluding bytes already freed in the ledger and awaiting `Request::Released` from
    /// the Transfer Server).
    fn remaining_shortfall(&self, server: &Server, client: ClientId, location: LocationId) -> u64 {
        match self {
            Self::Reclaim {
                location: loc,
                bytes,
                baseline,
                ..
            } => {
                let ledger_freed = baseline.saturating_sub(server.device_ledger_usage(*loc));
                bytes.saturating_sub(ledger_freed)
            }
            Self::Operation { members, .. } => {
                let Some(&(_, needed)) = members.get(&location) else {
                    return 0;
                };
                let caller = self.caller(server, client);
                server.compute_shortfall(caller, location, needed, true, None)
            }
            _ => self.promotion_need(server, client).map_or(0, |(add, iq)| {
                let caller = self.caller(server, client);
                server.compute_shortfall(caller, location, add, iq, self.proposed_limit())
            }),
        }
    }

    /// Attempts to complete a single-GPU non-operation waiter immediately against [`Server`]
    /// without re-enqueuing.
    fn try_complete(
        &self,
        server: &mut Server,
        client: ClientId,
        request_id: u64,
    ) -> WaiterOutcome {
        match self {
            Self::Allocate {
                location,
                gpu,
                bytes,
                segment,
                settlement_retries,
            } => {
                let caller = server.proc_caller(client);
                if server.compute_shortfall(caller, *location, *bytes, true, None) > 0 {
                    return WaiterOutcome::RetryLater {
                        quota_refused: true,
                    };
                }
                if server.physical_shortfall(caller, *location, *bytes, true, None) > 0 {
                    return WaiterOutcome::RetryLater {
                        quota_refused: false,
                    };
                }
                let result = server.try_allocate_immediate(
                    (client, request_id),
                    Location::Device { gpu: *gpu },
                    *bytes,
                    *segment,
                    *settlement_retries,
                );
                server.settle_waiter_handling(client, request_id, result, true)
            }
            Self::AllocateBatch {
                location,
                gpu,
                sizes,
                segments,
                total_bytes,
                settlement_retries,
            } => {
                let caller = server.proc_caller(client);
                if server.compute_shortfall(caller, *location, *total_bytes, true, None) > 0 {
                    return WaiterOutcome::RetryLater {
                        quota_refused: true,
                    };
                }
                if server.physical_shortfall(caller, *location, *total_bytes, true, None) > 0 {
                    return WaiterOutcome::RetryLater {
                        quota_refused: false,
                    };
                }
                let result = server.try_allocate_batch_immediate(
                    (client, request_id),
                    Location::Device { gpu: *gpu },
                    sizes,
                    segments,
                    *settlement_retries,
                );
                server.settle_waiter_handling(client, request_id, result, true)
            }
            Self::Quota {
                owner,
                gpu,
                location,
                total,
                limit,
                outside_limit,
                tags,
            } => {
                let caller = self.caller(server, client);
                let (add, in_quota) = server.reservation_raise_delta(*owner, *location, tags);
                let quota_in_scope = in_quota || limit.is_some();
                if (add > 0 || limit.is_some())
                    && server.compute_shortfall(caller, *location, add, quota_in_scope, *limit) == 0
                    && server.physical_shortfall(caller, *location, add, quota_in_scope, *limit) > 0
                {
                    return WaiterOutcome::RetryLater {
                        quota_refused: false,
                    };
                }
                let mapped = server
                    .try_reserve_immediate(
                        client,
                        *owner,
                        *gpu,
                        (*total, *limit, *outside_limit),
                        tags,
                    )
                    .map_err(|err| match err {
                        ReserveError::Reclaimable(e) | ReserveError::Immediate(e) => e,
                    });
                server.settle_waiter_handling(client, request_id, mapped, true)
            }
            Self::Reclaim {
                location,
                bytes,
                baseline,
                ..
            } => {
                let freed = baseline.saturating_sub(server.device_total_usage(*location));
                let waiting_only_on_transfer = server
                    .reclaim
                    .queue
                    .pending_on(*location)
                    .first()
                    .and_then(|&head_id| server.reclaim.queue.pending_bytes(head_id))
                    == Some(0);
                if freed >= *bytes
                    || (waiting_only_on_transfer
                        && !server.awaiting_transfer_context_release(*location)
                        && server.transfers.releasing_bytes_on(*location) == 0)
                {
                    server.clear_client_held(client);
                    server.respond(client, request_id, Response::ReclaimSettled { freed }, &[]);
                    WaiterOutcome::Replied(client)
                } else {
                    let ledger_freed =
                        baseline.saturating_sub(server.device_ledger_usage(*location));
                    let ledger_remaining = bytes.saturating_sub(ledger_freed);
                    WaiterOutcome::RetryLater {
                        quota_refused: ledger_remaining > 0,
                    }
                }
            }
            Self::Operation { .. } | Self::Sibling { .. } => {
                unreachable!("operation waiters are resolved via try_complete_operation")
            }
        }
    }

    /// Builds the refusal (or partial reclaim) reply when [`ReclaimQueue`] drops this waiter,
    /// reporting the actual breached limit (deployment quota limit vs calibrated whole-GPU room).
    fn refuse_response(
        &self,
        server: &Server,
        client: ClientId,
        failed_location: LocationId,
        reason_str: &str,
    ) -> Response {
        if let Self::Reclaim {
            location, baseline, ..
        } = *self
        {
            let freed = baseline.saturating_sub(server.device_total_usage(location));
            return Response::ReclaimSettled { freed };
        }
        let (what, quota_add, device_add, check_quota, proposed_limit) = match self {
            Self::Allocate { bytes, .. } => (
                format!("allocating {bytes} bytes of storage ({reason_str})"),
                *bytes,
                *bytes,
                true,
                None,
            ),
            Self::AllocateBatch {
                sizes, total_bytes, ..
            } => (
                format!(
                    "allocating batch of {} storages ({total_bytes} bytes) ({reason_str})",
                    sizes.len()
                ),
                *total_bytes,
                *total_bytes,
                true,
                None,
            ),
            Self::Quota {
                owner,
                gpu,
                location,
                limit,
                tags,
                ..
            } => {
                let mut q_add: u64 = 0;
                let mut dev_add: u64 = 0;
                for &(tag, new_bytes) in tags {
                    let Some(iid) = tag.slot_id() else {
                        continue;
                    };
                    let cur = server.current_booked(*owner, *location, iid);
                    if new_bytes > cur {
                        let delta = new_bytes - cur;
                        dev_add = dev_add.saturating_add(delta);
                        if tag.in_quota() {
                            q_add = q_add.saturating_add(delta);
                        }
                    }
                }
                (
                    format!(
                        "reserving on GPU {} ({reason_str})",
                        ::storage::protocol::gpu_name(gpu)
                    ),
                    q_add,
                    dev_add,
                    q_add > 0 || limit.is_some(),
                    *limit,
                )
            }
            Self::Operation { operation, members } => {
                let needed = members.get(&failed_location).map_or(0, |&(_, b)| b);
                let what = match operation {
                    SuspendedOperation::Derive { tensors, .. } => {
                        format!("deriving {} tensors ({reason_str})", tensors.len())
                    }
                    SuspendedOperation::Restore {
                        deployment, epoch, ..
                    } => {
                        format!("restoring epoch {epoch}'s weights of {deployment} ({reason_str})")
                    }
                };
                (what, needed, needed, true, None)
            }
            Self::Sibling { .. } | Self::Reclaim { .. } => unreachable!(),
        };
        let caller = self.caller(server, client);
        let (kind, message) = server.refuse_quota_or_device(
            caller,
            failed_location,
            (quota_add, device_add, check_quota),
            proposed_limit,
            &what,
        );
        Response::Error { kind, message }
    }
}

/// Payload held beside a [`ReclaimQueue`] pending entry while its client is [`Handling::Held`].
struct PendingPayload {
    client: ClientId,
    request_id: u64,
    waiter: Waiter,
}

/// Extracts the deployment epoch facts needed by [`CreditBook`] from the ledger.
fn deployment_epochs(
    store: &super::ledger::Store,
    deployment: DeploymentId,
) -> Option<DeploymentEpochs> {
    store
        .ledger()
        .deployment(deployment)
        .map(|dep| DeploymentEpochs {
            claim: dep.claim,
            epochs: dep.epochs.clone(),
            published: dep.published.clone(),
            discarded: dep.discarded.clone(),
        })
}

/// What one ledger input may move on the quota of a deployment's handovers on one GPU, read
/// before the ledger takes the input ([`Coordinator::read`]). Every figure is kept by the ledger
/// or its tally as the storages change, so reading it visits no process and no storage.
pub(super) struct Reading {
    gpu: LocationId,
    deployment: DeploymentId,
    /// The bytes of the deployment's storages on the GPU.
    storages: u64,
    /// The storage bytes each epoch that is party to a handover here alone retains or holds.
    exclusive: Vec<(u64, u64)>,
    /// For an input that states a process's reservations on this GPU, the process's epoch and
    /// the deployment's reservations inside its quota here.
    stated: Option<(u64, u64)>,
}

/// For an input that states the reservations of a process of `deployment` on `gpu`, the
/// process's epoch and the deployment's reservations inside its quota there, as the ledger
/// counts them: the same figure the statement's own admission reads.
fn stated_reservations(
    store: &super::ledger::Store,
    input: &hlse_core::device_storage::Input,
    deployment: DeploymentId,
    gpu: LocationId,
) -> Option<(u64, u64)> {
    let hlse_core::device_storage::Input::Reserve {
        proc_id,
        gpu: stated,
        ..
    } = input
    else {
        return None;
    };
    let process = store.ledger().proc(*proc_id)?;
    if *stated != gpu || process.identity.deployment != deployment {
        return None;
    }
    let reservations = store
        .ledger()
        .quota(deployment, gpu)
        .reservations
        .unwrap_or(u64::MAX);
    Some((process.epoch, reservations))
}

/// Thin event-driven RPC shell owning [`CreditBook`], [`ReclaimCoordinator`], and suspended
/// [`Waiter`] payloads. All protocol-advancing state lives inside the Verus-verified `core/`
/// machines.
pub(super) struct Coordinator {
    /// Verus-verified machine owning all open quota handovers, given-up epochs, and succeeded
    /// predecessor epochs.
    credits: CreditBook,
    /// Verus-verified machine owning device windows, FIFO pending requests, driver overruns,
    /// standing reclaim demands, in-flight notification tracking, deferred exhausted reports,
    /// failure causes, TransferContext release tracking, and freed-GPU markers.
    queue: ReclaimCoordinator,
    /// The release plans of the leaving epochs whose heads speak [`RELEASE_PLANS`] ([`Plans`]).
    pub(super) plans: Plans,
    next_req: u64,
    pending: BTreeMap<u64, PendingPayload>,
}

/// Whole-struct persistent reclaim boundary serialized across live switchover.
///
/// Preserves the exact named MessagePack wire fields across live upgrades and rollbacks while
/// every field is produced from and restored fail-closed through [`CreditBook`] and
/// [`ReclaimCoordinator`].
#[derive(serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct ReclaimBoundary {
    /// The handovers open at the boundary with their credits. A predecessor that knows none
    /// states none, and its successor opens them again with the next demand.
    #[serde(default)]
    credits: Vec<(Handover, Credit)>,
    /// The epochs given up at the boundary. A predecessor that knows none states none.
    #[serde(default)]
    given_up: Vec<GivenUp>,
    /// The epochs succeeded at the boundary and not yet retired. A predecessor that knows none
    /// states none.
    #[serde(default)]
    succeeded: Vec<GivenUp>,
    pub(in crate::server) image: ReclaimImage,
    pub(in crate::server) next_req: u64,
    #[serde(default)]
    pub(in crate::server) in_flight_reclaim: Vec<(LocationId, DeploymentId, u64, u64)>,
    #[serde(default)]
    pub(in crate::server) transfer_reclaim_in_flight: BTreeSet<LocationId>,
    #[serde(default)]
    reclaim_failures: BTreeMap<(LocationId, ClientId), String>,
}

impl MustBeEmpty for Coordinator {
    fn is_empty(&self) -> bool {
        let Self {
            credits: _,
            queue,
            plans,
            next_req: _,
            pending,
        } = self;
        pending.is_empty() && plans.is_quiet() && queue.is_boundary_quiescent()
    }
}

impl Coordinator {
    /// Whether `epoch` of `deployment` is leaving under `store` and this coordinator's verified
    /// [`CreditBook`].
    pub(super) fn leaving(
        &self,
        store: &super::ledger::Store,
        deployment: DeploymentId,
        epoch: u64,
    ) -> bool {
        deployment_epochs(store, deployment)
            .is_some_and(|state| self.credits.is_leaving(deployment, &state, epoch))
    }

    /// Records that `epochs` of `deployment`, under its claim `claim`, were succeeded: an epoch
    /// that left while its successor was prepared keeps leaving once the successor is published,
    /// until it retires.
    pub(super) fn succeed(&mut self, deployment: DeploymentId, claim: u64, epochs: &[u64]) {
        self.credits.take(CreditInput::NoteSucceeded {
            deployment,
            claim,
            epochs: epochs.to_vec(),
        });
        while self.credits.next().is_some() {}
    }

    /// Reads what `input` may move on the quotas the handovers book on, before the ledger takes
    /// it. Without a handover nothing is read.
    pub(super) fn read(
        &self,
        store: &super::ledger::Store,
        input: &hlse_core::device_storage::Input,
    ) -> Vec<Reading> {
        let mut readings: Vec<Reading> = Vec::new();
        for (pair, _) in self.credits.handovers() {
            // The handovers are ordered by GPU and deployment, so those of one quota are adjacent.
            if readings
                .last()
                .is_none_or(|last| (last.gpu, last.deployment) != (pair.gpu, pair.deployment))
            {
                readings.push(Reading {
                    gpu: pair.gpu,
                    deployment: pair.deployment,
                    storages: store.tally().storage_bytes(pair.deployment, pair.gpu),
                    exclusive: Vec::new(),
                    stated: stated_reservations(store, input, pair.deployment, pair.gpu),
                });
            }
            let Some(reading) = readings.last_mut() else {
                continue;
            };
            for epoch in [pair.source, pair.target] {
                if reading.exclusive.iter().all(|&(read, _)| read != epoch) {
                    let bytes = store
                        .tally()
                        .exclusive_bytes(pair.deployment, pair.gpu, epoch);
                    reading.exclusive.push((epoch, bytes));
                }
            }
        }
        readings
    }

    /// Settles the handovers with what the ledger's input changed since `readings`, before any
    /// release or fence the input gave can re-enter admission.
    ///
    /// - A handover that ended is closed: its booking returns to the deployment's quota, and the
    ///   GPU's waiting admissions are judged again.
    /// - The bytes the source's occupancy decreased by, while a reclaim demand stands against
    ///   it, are booked to its target. An epoch's occupancy is the storages it alone retains
    ///   plus, for an input that states reservations, the deployment's reservations inside the
    ///   quota; a storage's bytes count only up to the change of the deployment's storage bytes,
    ///   since a storage passing between epochs or becoming shared frees and takes nothing.
    /// - The bytes the target's occupancy increased by draw on its credit, and those it
    ///   decreased by (a failed or withdrawn allocation) return to it.
    ///
    /// Where one source has several targets, or one target several sources, the bytes are
    /// booked to, drawn from and returned to the handovers in their order, each byte once.
    pub(super) fn settle(&mut self, store: &super::ledger::Store, readings: Vec<Reading>) {
        for reading in readings {
            let (gpu, deployment) = (reading.gpu, reading.deployment);
            let storage_after = store.tally().storage_bytes(deployment, gpu);
            let reservations = reading.stated.map(|(epoch, before)| {
                let after = store
                    .ledger()
                    .quota(deployment, gpu)
                    .reservations
                    .unwrap_or(u64::MAX);
                (epoch, before, after)
            });
            let deltas: Vec<EpochDelta> = reading
                .exclusive
                .iter()
                .map(|&(epoch, exclusive_before)| {
                    let exclusive_after = store.tally().exclusive_bytes(deployment, gpu, epoch);
                    let (reservations_before, reservations_after) = match reservations {
                        Some((stating, before, after)) if stating == epoch => (before, after),
                        _ => (0, 0),
                    };
                    EpochDelta {
                        epoch,
                        exclusive_before,
                        exclusive_after,
                        reservations_before,
                        reservations_after,
                    }
                })
                .collect();
            let demand_targets: Vec<u64> = self
                .queue
                .demands()
                .iter()
                .filter(|d| d.gpu == gpu && d.deployment == deployment)
                .map(|d| d.epoch)
                .collect();

            self.credits.take(CreditInput::Settle {
                gpu,
                deployment,
                state: deployment_epochs(store, deployment),
                storage_before: reading.storages,
                storage_after,
                deltas,
                demand_targets,
            });
            while let Some(out) = self.credits.next() {
                match out {
                    CreditOutput::HandoverEnded { pair, credit, .. } => {
                        tracing::info!(
                            gpu = ?pair.gpu,
                            deployment = ?pair.deployment,
                            source = pair.source,
                            target = pair.target,
                            released = credit.recovered(),
                            unused = credit.remaining(),
                            "a handover ended and its booking returned to the deployment's quota"
                        );
                    }
                    CreditOutput::Booked {
                        pair,
                        bytes,
                        booked,
                        released,
                    } => {
                        tracing::info!(
                            gpu = ?pair.gpu,
                            deployment = ?pair.deployment,
                            source = pair.source,
                            target = pair.target,
                            bytes,
                            booked,
                            released,
                            "booked the bytes a predecessor released to its successor"
                        );
                    }
                    CreditOutput::Settled {
                        pair,
                        before,
                        booked,
                        released,
                    } => {
                        tracing::info!(
                            gpu = ?pair.gpu,
                            deployment = ?pair.deployment,
                            source = pair.source,
                            target = pair.target,
                            before,
                            booked,
                            released,
                            "a successor's occupancy moved the bytes booked to it"
                        );
                    }
                    CreditOutput::GpuAffected { gpu } => {
                        self.note_freed_gpu(gpu);
                    }
                    CreditOutput::GiveUpRefused { .. } | CreditOutput::GivenUp { .. } => {}
                }
            }
        }
    }

    pub(super) fn new() -> io::Result<Self> {
        Ok(Self {
            credits: CreditBook::new(),
            queue: ReclaimCoordinator::new(),
            plans: Plans::default(),
            next_req: 1,
            pending: BTreeMap::new(),
        })
    }

    /// Captures the whole-struct [`ReclaimBoundary`] once transient reclaim state has been proved
    /// empty (`_empty`).
    pub(super) fn checkpoint_boundary(&self, _empty: &EmptyWitness<Self>) -> ReclaimBoundary {
        let Self {
            credits,
            queue,
            plans: _,
            next_req,
            pending: _,
        } = self;
        let CreditImage {
            credits,
            given_up,
            succeeded,
        } = credits.image();
        let ReclaimCoordinatorImage {
            queue,
            in_flight_reclaim,
            transfer_reclaim_in_flight,
            reclaim_failures,
        } = queue.image();
        ReclaimBoundary {
            credits,
            given_up,
            succeeded,
            image: queue,
            next_req: *next_req,
            in_flight_reclaim,
            transfer_reclaim_in_flight: transfer_reclaim_in_flight.into_iter().collect(),
            reclaim_failures: reclaim_failures
                .into_iter()
                .map(|(loc, cid, cause)| ((loc, cid), cause))
                .collect(),
        }
    }

    /// Restores a [`Coordinator`] from a quiescent switchover boundary's [`ReclaimBoundary`],
    /// failing closed if the image violates [`CreditBook::restore`] or
    /// [`ReclaimCoordinator::restore`]'s invariants or carries non-empty windows/pending entries
    /// across the boundary.
    pub(super) fn restore(boundary: ReclaimBoundary) -> io::Result<Self> {
        let ReclaimBoundary {
            credits,
            given_up,
            succeeded,
            image,
            next_req,
            in_flight_reclaim,
            transfer_reclaim_in_flight,
            reclaim_failures,
        } = boundary;
        if !image.windows.is_empty() || !image.pending.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the boundary's reclaim state is not quiescent",
            ));
        }
        let credits = CreditBook::restore(CreditImage {
            credits,
            given_up,
            succeeded,
        })
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "the boundary's credit book does not hold its invariant",
            )
        })?;
        let queue = ReclaimCoordinator::restore(ReclaimCoordinatorImage {
            queue: image,
            in_flight_reclaim,
            transfer_reclaim_in_flight: transfer_reclaim_in_flight.into_iter().collect(),
            reclaim_failures: reclaim_failures
                .into_iter()
                .map(|((loc, cid), cause)| (loc, cid, cause))
                .collect(),
        })
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "the boundary's reclaim coordinator does not hold its invariant",
            )
        })?;
        Ok(Self {
            credits,
            queue,
            plans: Plans::default(),
            next_req: next_req.max(1),
            pending: BTreeMap::new(),
        })
    }

    /// The causes of the failed reclaim passes engine heads reported on `location`, joined for
    /// a refusal's text; `None` when no head's last pass there failed.
    fn failures_on(&self, location: LocationId) -> Option<String> {
        let causes: Vec<&str> = self
            .queue
            .reclaim_failures()
            .iter()
            .filter(|(failed, _, _)| *failed == location)
            .map(|(_, _, cause)| cause.as_str())
            .collect();

        (!causes.is_empty()).then(|| causes.join("; "))
    }

    pub(super) fn note_freed_gpu(&mut self, location: LocationId) {
        self.queue.take(ReclaimStep::NoteFreedGpu { gpu: location });
        while self.queue.next().is_some() {}
    }

    /// Lowers the totals that `owner`'s suspended reservations on `location` state by the bytes
    /// `owner` lowered of the same items, `lowered`, since they were asked.
    ///
    /// A suspended reservation states each item's total over what its owner held when it asked.
    /// A worker's connection is multiplexed, so the worker lowers an item while its raise of
    /// that item waits: a draining epoch releases private storage beside the epoch that raises,
    /// in one process. The raise remains the bytes it asked for above the owner's reservation;
    /// with its total left as stated it would ask again for the bytes the owner just gave back,
    /// and no release of the owner could admit it.
    pub(super) fn lower_pending_reservations(
        &mut self,
        owner: WindowOwner,
        location: LocationId,
        lowered: &[(StorageTag, u64)],
    ) {
        for payload in self.pending.values_mut() {
            let Waiter::Quota {
                owner: asked_by,
                location: asked_on,
                tags,
                ..
            } = &mut payload.waiter
            else {
                continue;
            };
            if *asked_by != owner || *asked_on != location {
                continue;
            }

            for (tag, total) in tags.iter_mut() {
                if let Some(&(_, bytes)) = lowered.iter().find(|(item, _)| item == tag) {
                    *total = total.saturating_sub(bytes);
                }
            }
        }
    }

    pub(super) fn clear_freed_gpu(&mut self, location: LocationId) {
        self.queue
            .take(ReclaimStep::ClearFreedGpu { gpu: location });
        while self.queue.next().is_some() {}
    }

    pub(super) fn has_freed_gpus(&self) -> bool {
        self.queue.has_freed_gpus()
    }

    fn drain_freed_gpu_list(&mut self) -> Vec<LocationId> {
        self.queue.take(ReclaimStep::DrainFreedGpus);
        let mut gpus = Vec::new();
        while let Some(out) = self.queue.next() {
            if let ReclaimEvent::FreedGpu { gpu } = out {
                gpus.push(gpu);
            }
        }
        gpus
    }

    pub(super) fn overruns(&self) -> &[OverrunEntry] {
        self.queue.overruns()
    }

    pub(super) fn overrun_on(&self, location: LocationId) -> u64 {
        self.queue.overrun_on(location)
    }

    /// Re-registers a connected worker or engine head after an `exec` thaw.
    pub(super) fn note_connected_proc(
        &mut self,
        proc_id: ClientId,
        deployment: DeploymentId,
        epoch: u64,
        is_engine_head: bool,
    ) {
        self.queue
            .take(ReclaimStep::Queue(ReclaimInput::ProcConnected {
                proc_id,
                deployment,
                epoch,
                reclaimable: is_engine_head,
            }));
        while self.queue.next().is_some() {}
    }
}

impl Server {
    /// Clears `client.held` if `client` is still connected.
    pub(super) fn clear_client_held(&mut self, client: ClientId) {
        self.connections.clear_held(client);
    }

    /// Maps an immediate request execution result into a [`WaiterOutcome`], replying and clearing
    /// `client.held` when the request settled synchronously.
    fn settle_waiter_handling(
        &mut self,
        client: ClientId,
        request_id: u64,
        result: Result<Handling, (ErrorKind, String)>,
        retry_quota_error: bool,
    ) -> WaiterOutcome {
        match result {
            Ok(Handling::Held) => WaiterOutcome::HandedOff,
            Ok(Handling::Response(reply, attachments)) => {
                self.clear_client_held(client);
                self.respond(client, request_id, reply, &attachments);
                WaiterOutcome::Replied(client)
            }
            Ok(Handling::Wait) => WaiterOutcome::RetryLater {
                quota_refused: false,
            },
            Err((ErrorKind::Quota, _)) if retry_quota_error => WaiterOutcome::RetryLater {
                quota_refused: true,
            },
            Err((kind, message)) => {
                self.clear_client_held(client);
                self.respond(client, request_id, Response::Error { kind, message }, &[]);
                WaiterOutcome::Replied(client)
            }
            Ok(_) => WaiterOutcome::Replied(client),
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
        self.step_reclaim(ReclaimInput::ProcGone { proc_id });
        // Drop any in-flight reclaim markers whose `(gpu, dep, epoch)` no longer has a connected
        // engine head so a reconnecting or surviving head is notified cleanly.
        let orphan_keys: Vec<(LocationId, DeploymentId, u64)> = self
            .reclaim
            .queue
            .in_flight_reclaim()
            .iter()
            .map(|&(loc, dep, ep, _)| (loc, dep, ep))
            .filter(|&(loc, dep, ep)| self.reclaim_heads_for_gpu(dep, ep, loc).is_empty())
            .collect();
        for (gpu, deployment, epoch) in orphan_keys {
            self.step_coordinator(ReclaimStep::ClearInFlightReclaim {
                gpu,
                deployment,
                epoch,
            });
        }
        let orphan_plans: Vec<(LocationId, DeploymentId, u64)> = self
            .reclaim
            .plans
            .keys()
            .into_iter()
            .filter(|&(gpu, dep, ep)| self.reclaim_heads_for_gpu(dep, ep, gpu).is_empty())
            .collect();
        for leaving in orphan_plans {
            self.reclaim.plans.drop_leaving(leaving);
        }
        // A standing demand against an epoch that has no connected head responsible for the GPU
        // any more can never be answered: only a head carries out a reclaim command
        // ([`Self::can_release_on`]). The epoch stops being a target there, so the requests
        // that waited on it are judged again on the GPU and, with no target left, refused with
        // their exact shortfall instead of waiting for a release nobody can make.
        let headless: Vec<(LocationId, DeploymentId, u64)> = self
            .reclaim
            .queue
            .demands()
            .iter()
            .map(|d| (d.gpu, d.deployment, d.epoch))
            .filter(|&(gpu, dep, epoch)| self.reclaim_heads_for_gpu(dep, epoch, gpu).is_empty())
            .collect();
        let mut judged_gpus = overrun_gpus;
        for (gpu, deployment, epoch) in headless {
            self.step_reclaim(ReclaimInput::TargetReleased {
                gpu,
                deployment,
                epoch,
            });
            judged_gpus.insert(gpu);
        }
        let deferred_locs = self.reclaim.queue.deferred_exhausted_gpus();
        for loc in deferred_locs {
            self.replay_deferred_exhausted(loc);
        }
        for loc in judged_gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Cleans up any device windows, pending entries, or overruns owned by a lost Transfer Server.
    pub(super) fn reclaim_transfer_server_gone(&mut self) {
        let mut wake_gpus: BTreeSet<LocationId> = self
            .reclaim
            .queue
            .overruns()
            .iter()
            .filter(|ov| ov.owner == WindowOwner::TransferServer)
            .map(|ov| ov.gpu)
            .collect();
        wake_gpus.extend(
            self.reclaim
                .queue
                .transfer_reclaim_in_flight()
                .iter()
                .copied(),
        );
        self.reclaim
            .pending
            .retain(|_, entry| !entry.waiter.is_transfer_server());
        self.step_reclaim(ReclaimInput::TransferServerGone);
        for loc in wake_gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Forgets retired `(deployment, epoch)` from [`ReclaimQueue`]'s reclaimable engine epochs and
    /// releases any standing demands targeting it so pending waiters converge immediately without
    /// waiting on a retired epoch that can never reply to `Event::Reclaim`.
    pub(super) fn reclaim_epoch_retired(&mut self, deployment: DeploymentId, epoch: u64) {
        // A retired epoch leaves nothing to give up: its storage ended with it, and with it its
        // leaving.
        self.reclaim
            .credits
            .take(CreditInput::EpochRetired { deployment, epoch });
        while self.reclaim.credits.next().is_some() {}
        self.reclaim.plans.drop_epoch(deployment, epoch);
        self.step_reclaim(ReclaimInput::EpochRetired { deployment, epoch });
        let demand_gpus: Vec<LocationId> = self
            .reclaim
            .queue
            .demands()
            .iter()
            .filter(|d| d.deployment == deployment && d.epoch == epoch)
            .map(|d| d.gpu)
            .collect();
        for gpu in demand_gpus {
            self.step_reclaim(ReclaimInput::TargetReleased {
                gpu,
                deployment,
                epoch,
            });
        }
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

    /// Total physical bytes currently accounted to the Transfer Server under `tag` on `location`
    /// (booked ledger reservation plus any unabsorbed driver overrun).
    fn transfer_tag_bytes_on(&self, location: LocationId, tag: StorageTag) -> u64 {
        let Some(item) = tag.slot_id() else {
            return 0;
        };
        let booked = self.current_booked(WindowOwner::TransferServer, location, item);
        let overrun: u64 = self
            .reclaim
            .queue
            .overruns()
            .iter()
            .filter(|ov| {
                ov.owner == WindowOwner::TransferServer && ov.gpu == location && ov.item == item
            })
            .map(|ov| ov.bytes)
            .sum();
        booked.saturating_add(overrun)
    }

    /// Total physical bytes currently accounted to the Transfer Server's CUDA primary context on
    /// `location` (booked ledger reservation plus any unabsorbed driver overrun).
    pub(super) fn transfer_context_bytes_on(&self, location: LocationId) -> u64 {
        self.transfer_tag_bytes_on(location, StorageTag::TransferContext)
    }

    /// Total physical bytes currently accounted to the Transfer Server's peer RDMA staging buffers
    /// on `location` (booked ledger reservation plus any unabsorbed driver overrun).
    pub(super) fn transfer_staging_bytes_on(&self, location: LocationId) -> u64 {
        self.transfer_tag_bytes_on(location, StorageTag::Staging)
    }

    /// Whether the Transfer Server is currently executing any device storage allocation on
    /// `location` (`gpu`) for a worker, weight restore, or tensor derivation.
    fn has_transfer_allocation_on(&self, location: LocationId, gpu: [u8; 16]) -> bool {
        self.transfers
            .in_flight
            .allocating
            .values()
            .any(|p| p.gpu == gpu)
            || self.moves.has_allocating_on(location)
            || self.derives.has_allocating_on(location)
    }

    /// Whether any Transfer Server request (such as peer staging `Request::Quota` or OOM
    /// `Request::RequestReclaim`) is currently suspended in [`ReclaimQueue`] on `location`.
    fn has_pending_transfer_waiter_on(&self, location: LocationId) -> bool {
        self.reclaim.queue.pending_on(location).iter().any(|id| {
            self.reclaim
                .pending
                .get(id)
                .is_some_and(|p| p.waiter.is_transfer_server())
        })
    }

    /// Single source of truth for whether the connected Transfer Server currently holds
    /// `StorageTag::TransferContext > 0` on `location` with no active server-known GPU `Hold`
    /// pinning its CUDA primary context:
    /// - no explicit `Request::OpenSession` covering `gpu`,
    /// - no booked or overrun peer `StorageTag::Staging` on `location`,
    /// - no registering, live, or landing RDMA exposure touching `gpu`,
    /// - no in-flight worker, weight-move, or derivation device allocation on `location`,
    /// - no active transfer task touching `gpu`, and
    /// - no queued or incoming Transfer Server `ReclaimQueue` operation on `location`.
    pub(super) fn transfer_context_releasable_on(&self, location: LocationId) -> bool {
        if self.transfers.client().is_none() || self.transfer_context_bytes_on(location) == 0 {
            return false;
        }
        if self.reclaim.queue.transfer_pinned_transient() == Some(location) {
            return false;
        }
        let Some(gpu) = self.store.names.gpu(location) else {
            return false;
        };
        !self.transfer_session_pins_gpu(gpu)
            && self.transfer_staging_bytes_on(location) == 0
            && !self.transfers.has_exposure_touching_gpu(gpu)
            && !self.has_transfer_allocation_on(location, gpu)
            && !self.transfers.has_task_touching_gpu(gpu)
            && !self.has_pending_transfer_waiter_on(location)
    }

    /// Clears the in-flight `TransferContext` pressure-release marker for `location` without
    /// re-entering [`Self::try_resolve_pending`] (used when a `Hold` is created while already
    /// inside FIFO waiter dispatch).
    pub(super) fn note_transfer_context_pinned(&mut self, location: LocationId) {
        self.step_coordinator(ReclaimStep::ClearTransferReclaim { gpu: location });
    }

    /// Called whenever a server-known Transfer Server `Hold` permanently pins `location`
    /// (`OpenSession`, booked `Staging > 0`, RDMA exposure, or transfer task): clears any
    /// in-flight `TransferContext` release expectation and immediately re-evaluates pending
    /// waiters on `location` so waiters relying solely on `TransferContext` settle or refuse
    /// without hanging.
    pub(super) fn on_transfer_context_pinned(&mut self, location: LocationId) {
        if !self.reclaim.queue.is_transfer_reclaim_in_flight(location) {
            return;
        }
        self.step_coordinator(ReclaimStep::ClearTransferReclaim { gpu: location });
        if !self.reclaim.queue.pending_on(location).is_empty() {
            self.try_resolve_pending(location);
        }
    }

    /// Flushes any `TransferContext`-only waiters on `location` before admitting an incoming
    /// Transfer Server `Request::Quota(Staging > 0)` or `Request::RequestReclaim`, avoiding an
    /// AB-BA deadlock where Transfer Server's request would otherwise queue behind a waiter
    /// waiting for Transfer Server's own `Hold` to drop.
    pub(super) fn on_transfer_context_pinned_transient(&mut self, location: LocationId) {
        if !self.reclaim.queue.is_transfer_reclaim_in_flight(location) {
            return;
        }
        self.step_coordinator(ReclaimStep::ClearTransferReclaim { gpu: location });
        if self.reclaim.queue.pending_on(location).is_empty() {
            return;
        }
        let prev = self.reclaim.queue.transfer_pinned_transient();
        self.step_coordinator(ReclaimStep::SetTransferPinnedTransient {
            gpu: Some(location),
        });
        self.try_resolve_pending(location);
        self.step_coordinator(ReclaimStep::SetTransferPinnedTransient { gpu: prev });
    }

    /// Arms an asynchronous `Event::Reclaim` on the Transfer Server for an active physical
    /// `overrun` on `location` whenever `TransferContext > 0` (even if currently pinned by an
    /// `OpenSession` or staging `Hold`), so Transfer Server sets `release_requested = true` and
    /// tears down its context as soon as its active holds end.
    pub(super) fn arm_transfer_context_release(&mut self, location: LocationId, bytes: u64) {
        if bytes == 0
            || self.transfers.client().is_none()
            || self.store.names.gpu(location).is_none()
        {
            return;
        }
        let context_bytes_nonzero = self.transfer_context_bytes_on(location) > 0;
        self.step_coordinator(ReclaimStep::ArmTransferReclaim {
            gpu: location,
            bytes,
            context_bytes_nonzero,
        });
    }

    /// Whether any live, non-exhausted engine reclaim demand currently stands on `location`.
    pub(super) fn has_active_engine_demand(&self, location: LocationId) -> bool {
        self.reclaim
            .queue
            .demands()
            .iter()
            .any(|demand| demand.gpu == location && !demand.exhausted)
    }

    /// Sends an explicit memory-pressure [`Event::Reclaim`] to the Transfer Server on `location`
    /// when `TransferContext > 0` and no active `Hold` pins the GPU (deduplicated per GPU until
    /// `TransferContext` settles to `0`, becomes pinned, or the Transfer Server disconnects).
    ///
    /// Returns `true` iff `TransferContext` on `location` is currently releasable and a pressure
    /// release is active.
    pub(super) fn request_transfer_context_release(
        &mut self,
        location: LocationId,
        bytes: u64,
    ) -> bool {
        if bytes == 0 {
            return false;
        }
        let context_bytes_nonzero = self.transfer_context_bytes_on(location) > 0;
        let releasable = self.transfer_context_releasable_on(location)
            && self.transfers.client().is_some()
            && self.store.names.gpu(location).is_some();
        self.step_coordinator(ReclaimStep::RequestTransferReclaim {
            gpu: location,
            bytes,
            releasable,
            context_bytes_nonzero,
        });
        releasable
    }

    /// Whether an explicit pressure release of `StorageTag::TransferContext` is currently in
    /// flight on `location` and the context is unpinned and releasable.
    fn awaiting_transfer_context_release(&self, location: LocationId) -> bool {
        self.reclaim.queue.is_transfer_reclaim_in_flight(location)
            && self.transfer_context_releasable_on(location)
    }

    /// Whether a waiter owned by `owner` with no reclaimable engine epoch targets can wait for
    /// the Transfer Server to yield its unpinned `StorageTag::TransferContext` to satisfy
    /// `shortfall`.
    fn can_wait_for_transfer_context(
        &self,
        location: LocationId,
        owner: WindowOwner,
        shortfall: u64,
    ) -> bool {
        if owner == WindowOwner::TransferServer || !self.awaiting_transfer_context_release(location)
        {
            return false;
        }
        shortfall <= self.transfer_context_bytes_on(location)
    }

    /// Whether `location` holds no non-`TransferContext` physical usage (no storages, no worker
    /// reservations, no `Staging`, no other overruns) and has no active Transfer Server `Hold`,
    /// measurement window, or pending admission on `location`.
    fn is_gpu_idle_for_transfer_context(&self, location: LocationId) -> bool {
        if !self.transfer_context_releasable_on(location) {
            return false;
        }
        let ctx_bytes = self.transfer_context_bytes_on(location);
        if self.device_total_usage(location) != ctx_bytes {
            return false;
        }
        self.reclaim.queue.window_holder(location).is_none()
            && self.reclaim.queue.pending_on(location).is_empty()
    }

    /// Releases the Transfer Server's `PrimaryContext` on `location` when no deployment, worker,
    /// storage, reservation, session, or transfer activity remains there (guaranteeing `0 MiB`
    /// on stop across both Fabric and non-Fabric GPUs).
    pub(super) fn maybe_release_idle_transfer_context(&mut self, location: LocationId) {
        if self.is_gpu_idle_for_transfer_context(location) {
            let ctx_bytes = self.transfer_context_bytes_on(location);
            self.request_transfer_context_release(location, ctx_bytes);
        }
    }

    /// Scans all GPUs currently holding `StorageTag::TransferContext > 0` and requests release on
    /// any GPU whose non-`TransferContext` usage and transfer activity have dropped to zero.
    pub(super) fn release_idle_transfer_contexts(&mut self) {
        if self.transfers.client().is_none() {
            return;
        }
        let Some(item) = StorageTag::TransferContext.slot_id() else {
            return;
        };
        let mut locs: Vec<LocationId> = self
            .store
            .ledger()
            .transfer_reservations()
            .iter()
            .filter(|((_, it), bytes)| *it == item && *bytes > 0)
            .map(|((loc, _), _)| *loc)
            .collect();
        for ov in self.reclaim.queue.overruns() {
            if ov.owner == WindowOwner::TransferServer
                && ov.item == item
                && ov.bytes > 0
                && !locs.contains(&ov.gpu)
            {
                locs.push(ov.gpu);
            }
        }
        for loc in locs {
            self.maybe_release_idle_transfer_context(loc);
        }
    }

    /// Called whenever storage or reservations are freed on `location`: absorbs any driver
    /// overruns into [`DeviceStorage`] first, notifies [`ReclaimQueue`] of any target epoch that
    /// no longer holds memory on `location`, wakes FIFO pending requests on `location`, and
    /// releases an idle `TransferContext` if no other usage or work remains on `location`.
    pub(super) fn on_gpu_space_freed(&mut self, location: LocationId) {
        if self.transfer_context_bytes_on(location) == 0 {
            self.step_coordinator(ReclaimStep::ClearTransferReclaim { gpu: location });
        }
        self.absorb_overruns(location);
        let holders = self.gpu_epoch_holders(location);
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
        self.replay_deferred_exhausted(location);
        self.maybe_release_idle_transfer_context(location);
    }

    /// Called on every GPU that has pending entries or overruns after an operation that may have
    /// freed device memory across multiple GPUs (e.g. `Claim { retire }`, `KeepWeights`,
    /// `Unclaim`, `Retain`, worker exit).
    pub(super) fn on_any_gpu_space_freed(&mut self) {
        let mut gpus: BTreeSet<LocationId> =
            self.reclaim.drain_freed_gpu_list().into_iter().collect();
        for ov in self.reclaim.queue.overruns() {
            gpus.insert(ov.gpu);
        }
        for entry in self.reclaim.pending.values() {
            if let Some(loc) = entry.waiter.location() {
                gpus.insert(loc);
            }
        }
        for loc in gpus {
            self.on_gpu_space_freed(loc);
        }
        self.release_idle_transfer_contexts();
    }

    /// Drains any GPUs recorded by [`Coordinator::note_freed_gpu`] safely outside
    /// `DeviceStorage::take`.
    pub(super) fn drain_freed_gpus(&mut self) {
        let gpus = self.reclaim.drain_freed_gpu_list();
        for loc in gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Handles [`Request::WindowBegin`]: enters the exclusive per-GPU device measurement window or
    /// queues FIFO via [`Handling::Held`].
    pub(super) fn window_begin(
        &mut self,
        (_id, request_id): (ClientId, u64),
        owner: WindowOwner,
        gpu: [u8; 16],
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.store.names.location_id(Location::Device { gpu })?;
        if self.reclaim.queue.window_holder(location) == Some(owner) {
            return Ok(Handling::ok(Response::WindowEntered));
        }
        self.reclaim
            .queue
            .take(ReclaimStep::Queue(ReclaimInput::EnterWindow {
                owner,
                gpu: location,
                tag: request_id,
            }));
        let mut granted_now = false;
        let mut queued = false;
        let mut refused_window = false;
        let mut other_outputs = Vec::new();
        while let Some(out) = self.reclaim.queue.next() {
            match out {
                ReclaimEvent::Queue(ReclaimOutput::WindowGranted {
                    owner: o,
                    gpu: g,
                    tag: t,
                }) if o == owner && g == location && t == request_id => {
                    granted_now = true;
                }
                ReclaimEvent::Queue(ReclaimOutput::WindowQueued {
                    owner: o,
                    gpu: g,
                    tag: t,
                }) if o == owner && g == location && t == request_id => {
                    queued = true;
                }
                ReclaimEvent::Queue(ReclaimOutput::WindowRefused {
                    owner: o,
                    gpu: g,
                    tag: t,
                }) if o == owner && g == location && t == request_id => {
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
        let location = self.store.names.location_id(Location::Device { gpu })?;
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
            if self.reclaim.queue.window_holder(location) == Some(owner) {
                self.step_reclaim(ReclaimInput::ExitWindow {
                    owner,
                    gpu: location,
                });
            }
            return Err(invalid(&format!(
                "window_end does not accept tag {}",
                tag.name()
            )));
        }
        let Some(iid) = tag.slot_id() else {
            if self.reclaim.queue.window_holder(location) == Some(owner) {
                self.step_reclaim(ReclaimInput::ExitWindow {
                    owner,
                    gpu: location,
                });
            }
            return Err(invalid(&format!(
                "tag {} is not process-reserved",
                tag.name()
            )));
        };
        let prev_total = self.device_total_usage(location);

        // Settle the physically measured bytes; always exit the exclusive window even when
        // settlement refuses (for example `Refusal::OutsideExceeded`) so a GPU's `MeasuredWindow`
        // can never leak permanently on a refused `window_end`.
        let overrun = match self.settle_measured_item(owner, location, iid, bytes) {
            Ok(overrun) => overrun,
            Err(err) => {
                self.step_reclaim(ReclaimInput::ExitWindow {
                    owner,
                    gpu: location,
                });
                if self.device_total_usage(location) < prev_total {
                    self.on_gpu_space_freed(location);
                }
                return Err(err);
            }
        };
        if total > 0 {
            self.store.record_total(gpu, total);
        }
        if overrun > 0 {
            let caller = match owner {
                WindowOwner::Proc(proc_id) => self.proc_caller(proc_id),
                WindowOwner::TransferServer => Caller::Host,
            };
            let targets = self.reclaim_targets(location, caller, true);
            let no_engine_targets = targets.is_empty();
            self.step_reclaim(ReclaimInput::SetOverrun {
                owner,
                gpu: location,
                item: iid,
                bytes: overrun,
                targets,
            });
            // Only tear down the Transfer Server's CUDA primary context when no reclaimable
            // engine epoch targets exist to cover the overrun (or later after all engine targets
            // exhaust). Releasing the Transfer Server context while engine KV reclaim is already
            // in flight causes unnecessary 200-500ms primary-context teardown/re-retain stalls
            // during live updates.
            if no_engine_targets {
                self.arm_transfer_context_release(location, overrun);
            }
        } else {
            self.clear_overrun(owner, location, iid);
        }

        let staging_pinned =
            owner == WindowOwner::TransferServer && tag == StorageTag::Staging && bytes > 0;
        if self.transfer_context_bytes_on(location) == 0 || staging_pinned {
            self.step_coordinator(ReclaimStep::ClearTransferReclaim { gpu: location });
        }

        // Exit the exclusive window and promote any queued window waiter / retry pending entries.
        self.step_reclaim(ReclaimInput::ExitWindow {
            owner,
            gpu: location,
        });

        let after_total = self.device_total_usage(location);
        if after_total < prev_total {
            self.on_gpu_space_freed(location);
        } else if staging_pinned && !self.reclaim.queue.pending_on(location).is_empty() {
            self.try_resolve_pending(location);
        }

        let deployment = match owner {
            WindowOwner::Proc(pid) => Some(self.deployment_of_proc(pid)),
            WindowOwner::TransferServer => None,
        };
        Ok(Handling::Response(
            Response::WindowSettled(Usage {
                quotas: self.quotas(&[gpu], deployment.as_deref()),
                host: self.host_report(id).map_err(resource)?,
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
        let location = self.store.names.location_id(Location::Device { gpu })?;
        self.note_reclaim_pass(proc_id, location, exhausted)
    }

    /// Asks the head `head` of `(deployment, epoch)` for `bytes` on `gpu`: through the epoch's
    /// release plan when the epoch leaves and the head speaks [`RELEASE_PLANS`], and with
    /// [`Event::Reclaim`] otherwise.
    fn notify_reclaim(
        &mut self,
        head: ClientId,
        (gpu, gpu_uuid): (LocationId, [u8; 16]),
        deployment: DeploymentId,
        epoch: u64,
        bytes: u64,
    ) {
        if self.answers_by_plan(head, deployment, epoch) {
            self.ask_plan(head, (gpu, gpu_uuid), deployment, epoch);
        } else {
            self.connections.push_reclaim_event(head, gpu_uuid, bytes);
        }
    }

    /// Live bytes on `gpu` that pending waiters and driver overruns targeting `(deployment, epoch)`
    /// still lack in the ledger, or `None` when no standing demand targets `(gpu, deployment, epoch)`.
    ///
    /// Computed from the same backing entries as [`ReclaimQueue::demands`] so release plans are
    /// always judged against the current remaining deficit rather than a pre-release snapshot that
    /// sibling-GPU releases or concurrent frees have already reduced.
    pub(super) fn standing_plan_need(
        &self,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: u64,
    ) -> Option<u64> {
        if !self
            .reclaim
            .queue
            .has_demand_targeting(gpu, deployment, epoch)
        {
            return None;
        }
        let target = (deployment, epoch);
        let mut need = 0u64;
        for entry in self.reclaim.queue.pending() {
            if entry.gpu == gpu
                && entry.bytes > 0
                && entry.targets.contains(&target)
                && let Some(payload) = self.reclaim.pending.get(&entry.id)
            {
                let remaining = payload
                    .waiter
                    .remaining_shortfall(self, payload.client, gpu);
                need = need.max(remaining);
            }
        }
        for overrun in self.reclaim.queue.overruns() {
            if overrun.gpu == gpu && overrun.targets.contains(&target) {
                need = need.max(overrun.bytes);
            }
        }
        Some(need)
    }

    /// Records progress of a leaving epoch's plan on `location` as the end of a pass of its head:
    /// a command done, or `exhausted` when the plan gives no more bytes for the demand.
    pub(super) fn note_plan_progress(
        &mut self,
        head: ClientId,
        location: LocationId,
        exhausted: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.note_reclaim_pass(head, location, exhausted)
    }

    /// Records the end of an engine head's reclaim pass on `location` in [`ReclaimCoordinator`]:
    /// `exhausted` when the head frees nothing more for the standing demand.
    fn note_reclaim_pass(
        &mut self,
        proc_id: ClientId,
        location: LocationId,
        exhausted: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.absorb_overruns(location);
        if exhausted && !self.head_handles_gpu(proc_id, location) {
            tracing::debug!(
                proc_id,
                ?location,
                "ignoring reclaim exhausted report from engine head not resident on GPU"
            );
            return Ok(Handling::ok(Response::ReclaimNoted));
        }
        if exhausted && !self.reclaim.queue.pending_on(location).is_empty() {
            // Settle any waiter that already fits both logically and physically before evaluating
            // `exhausted: true`.
            self.try_resolve_pending(location);
        }
        if exhausted && self.has_waiter_awaiting_physical_release(location) {
            // At least one reclaiming waiter on `location` already has `remaining_shortfall == 0`
            // in the ledger and is waiting strictly for Transfer Server `cuMemRelease`
            // (`Request::Released`). Defer `exhausted: true` until `Request::Released` resolves
            // those ledger-satisfied waiters in FIFO order so they are never falsely failed with
            // `ErrorKind::Quota`.
            self.step_coordinator(ReclaimStep::DeferExhausted {
                proc_id,
                gpu: location,
            });
            return Ok(Handling::ok(Response::ReclaimNoted));
        }
        self.step_reclaim(ReclaimInput::Reclaimed {
            proc_id,
            gpu: location,
            exhausted,
        });
        if exhausted {
            self.arm_transfer_context_release_if_overrun_unreclaimable(location);
        }
        Ok(Handling::ok(Response::ReclaimNoted))
    }

    /// Fallback after engine reclaim targets exhaust on `location`: if a physical overrun still
    /// stands and no remaining engine reclaim target can cover it, arm Transfer Server context
    /// release so its primary context memory is yielded as a last resort.
    pub(super) fn arm_transfer_context_release_if_overrun_unreclaimable(
        &mut self,
        location: LocationId,
    ) {
        let overrun = self.reclaim.overrun_on(location);
        if overrun == 0 {
            return;
        }
        if !self.has_active_engine_demand(location) {
            self.arm_transfer_context_release(location, overrun);
        }
    }

    /// Handles [`Request::ReclaimFailed`]: the head's pass on `gpu` failed with `reason`, so it
    /// frees nothing more for the standing demand. The demand ends as it does for an exhausted
    /// head, and `reason` is kept so that a request refused for want of that head's memory is
    /// told the failure ([`Self::complete_refused_pending`]).
    pub(super) fn reclaim_failed(
        &mut self,
        proc_id: ClientId,
        gpu: [u8; 16],
        reason: &str,
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.store.names.location_id(Location::Device { gpu })?;
        tracing::warn!(
            proc_id,
            gpu = %platform::DeviceUuid(gpu),
            reason,
            "an engine head's reclaim pass failed"
        );
        self.absorb_overruns(location);
        if !self.head_handles_gpu(proc_id, location) {
            tracing::debug!(
                proc_id,
                ?location,
                "ignoring reclaim failure report from engine head not resident on GPU"
            );
            return Ok(Handling::ok(Response::ReclaimNoted));
        }
        if !self.reclaim.queue.pending_on(location).is_empty() {
            self.try_resolve_pending(location);
        }
        let defer_exhausted = self.has_waiter_awaiting_physical_release(location);
        self.step_coordinator(ReclaimStep::ReclaimFailed {
            proc_id,
            gpu: location,
            reason: Some(reason.to_owned()),
            defer_exhausted,
        });
        Ok(Handling::ok(Response::ReclaimNoted))
    }

    /// Handles [`Request::RequestReclaim`]: enqueues an explicit reclaim request (e.g. after a
    /// CUDA OOM inside a driver op) targeting reclaimable engine epochs on `gpu`.
    pub(super) fn request_reclaim(
        &mut self,
        (id, request_id): (ClientId, u64),
        owner: WindowOwner,
        caller: Caller,
        gpu: [u8; 16],
        bytes: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.store.names.location_id(Location::Device { gpu })?;
        if bytes == 0 {
            return Ok(Handling::ok(Response::ReclaimSettled { freed: 0 }));
        }
        if owner == WindowOwner::TransferServer {
            self.on_transfer_context_pinned_transient(location);
        }
        let targets = self.reclaim_targets(location, caller, true);
        if targets.is_empty() {
            let asked_transfer = if owner != WindowOwner::TransferServer
                && !self.has_active_engine_demand(location)
            {
                self.request_transfer_context_release(location, bytes)
            } else {
                false
            };
            if asked_transfer {
                let baseline = self.device_total_usage(location);
                let waiter = Waiter::Reclaim {
                    location,
                    bytes,
                    baseline,
                    is_transfer: false,
                };
                return Ok(self
                    .enqueue_pending((id, request_id), owner, caller, Vec::new(), 0, waiter)
                    .unwrap_or_else(|| Handling::ok(Response::ReclaimSettled { freed: 0 })));
            }
            return Ok(Handling::ok(Response::ReclaimSettled { freed: 0 }));
        }
        let baseline = self.device_total_usage(location);
        let waiter = Waiter::Reclaim {
            location,
            bytes,
            baseline,
            is_transfer: owner == WindowOwner::TransferServer,
        };
        match self.enqueue_pending((id, request_id), owner, caller, targets, bytes, waiter) {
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
        let Some(dep) = self.store.names.find_deployment(deployment) else {
            return Ok(Handling::ok(Response::PendingExpired { expired: 0 }));
        };
        let before = self.reclaim.pending.len();
        self.step_reclaim(ReclaimInput::Expire {
            deployment: dep,
            epoch,
        });
        let deferred_locs = self.reclaim.queue.deferred_exhausted_gpus();
        for loc in deferred_locs {
            self.replay_deferred_exhausted(loc);
        }
        let expired = before.saturating_sub(self.reclaim.pending.len()) as u64;
        Ok(Handling::ok(Response::PendingExpired { expired }))
    }

    /// Whether `items` on behalf of `owner` is a pure transient Transfer Server RDMA staging
    /// reservation (`StorageTag::Staging` only, with no quota limit change).
    ///
    /// Transient RDMA staging is freed immediately on transfer completion and is required for a
    /// predecessor epoch's cross-host P/D `StandingLend` to drain and satisfy a waiting successor
    /// epoch's reclaim demand; when `!window_busy && overrun == 0 && physical_shortfall == 0`,
    /// it must not head-of-line block behind an epoch waiting in `ReclaimQueue::pending_on`.
    pub(super) fn is_transient_transfer_staging(
        owner: WindowOwner,
        limit: Option<u64>,
        outside_limit: Option<u64>,
        items: &[(StorageTag, u64)],
    ) -> bool {
        matches!(owner, WindowOwner::TransferServer)
            && limit.is_none()
            && outside_limit.is_none()
            && !items.is_empty()
            && items.iter().all(|&(tag, _)| tag == StorageTag::Staging)
    }

    /// Whether an active device measurement window held by another owner or an unabsorbed overrun
    /// on `location` prevents immediate admission (even for transient Transfer Server staging).
    pub(super) fn window_or_overrun_blocks(
        &self,
        location: LocationId,
        owner: WindowOwner,
    ) -> bool {
        let window_busy = match self.reclaim.queue.window_holder(location) {
            Some(holder) => holder != owner,
            None => false,
        };
        window_busy || self.reclaim.overrun_on(location) > 0
    }

    /// Whether a guarded admission on `location` by `owner` must wait behind an active device
    /// window, an earlier FIFO pending request on `location`, or an unabsorbed overrun on
    /// `location`.
    pub(super) fn must_queue_on(&self, location: LocationId, owner: WindowOwner) -> bool {
        self.window_or_overrun_blocks(location, owner)
            || !self.reclaim.queue.pending_on(location).is_empty()
    }

    /// Whether `caller` is currently targeted by an active reclaim demand on `location` in the
    /// Verus-verified [`ReclaimQueue`].
    pub(super) fn is_reclaim_target_on(&self, location: LocationId, caller: Caller) -> bool {
        matches!(
            caller,
            Caller::Epoch(dep, epoch)
                if self.reclaim.queue.has_demand_targeting(location, dep, epoch)
        )
    }

    /// Whether `caller` may suspend and reclaim older engine epochs for a KV cache segment
    /// allocation (`Allocate { segment: Some(_) }`).
    pub(super) fn segment_can_reclaim(&self, location: LocationId, caller: Caller) -> bool {
        if self.is_reclaim_target_on(location, caller) {
            return false;
        }
        self.reclaim_targets(location, caller, false)
            .into_iter()
            .any(|(t_dep, t_epoch)| match caller {
                Caller::Epoch(c_dep, c_epoch) => t_dep != c_dep || t_epoch < c_epoch,
                Caller::Host | Caller::Deployment(_) => true,
            })
    }

    /// Emits [`Event::LiftReclaim`] to the exact connected engine head `target` after the buffer
    /// pool emitted `Output::RegionCapLifted` for its session, for every GPU serving its
    /// deployment that currently has no active overrun or pending reclaim admission.
    pub(super) fn notify_region_cap_lifted(&mut self, target: &super::sessions::Engine) {
        let (deployment_name, target_epoch, target_generation) = target;
        let Some(dep_id) = self.store.names.find_deployment(deployment_name) else {
            return;
        };
        let heads: Vec<ClientId> = self
            .connections
            .clients
            .iter()
            .filter(|(_, client)| {
                matches!(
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
            .store
            .totals()
            .keys()
            .copied()
            .filter(|gpu| {
                let Some(loc) = self.store.names.find_gpu(gpu) else {
                    return false;
                };
                self.store.ledger().quota(dep_id, loc).limit.is_some()
                    && self.reclaim.overrun_on(loc) == 0
                    && self.reclaim.queue.pending_on(loc).is_empty()
            })
            .collect();
        for &cid in &heads {
            let head_gpus = self.head_gpu_locations(cid);
            for &gpu in &gpus {
                if let Some(loc) = self.store.names.find_gpu(&gpu)
                    && !head_gpus.is_empty()
                    && !head_gpus.contains(&loc)
                {
                    continue;
                }
                self.connections
                    .push_event(cid, Event::LiftReclaim { gpu }, Vec::new());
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
        caller: Caller,
        location: LocationId,
        (add_bytes, in_quota): (u64, bool),
        waiter: Waiter,
    ) -> Option<Handling> {
        // Prevent circular wait: never enqueue a caller whose own epoch is already targeted by an
        // active reclaim demand on `location`.
        if self.is_reclaim_target_on(location, caller) {
            return None;
        }
        let window_busy = matches!(
            self.reclaim.queue.window_holder(location),
            Some(holder) if holder != owner
        );
        let pending_ahead = !self.reclaim.queue.pending_on(location).is_empty();
        let overrun_ahead = self.reclaim.overrun_on(location) > 0;
        let shortfall = self.compute_shortfall(
            caller,
            location,
            add_bytes,
            in_quota,
            waiter.proposed_limit(),
        );
        let releasing_ahead = self.physical_shortfall(
            caller,
            location,
            add_bytes,
            in_quota,
            waiter.proposed_limit(),
        ) > 0;

        // Zero-shortfall FIFO wait behind an active window, queue, overrun, or in-flight Transfer
        // Server physical release: lets admissions wait cleanly until `cuMemRelease` finishes
        // without issuing spurious `Event::Reclaim` or racing `cuMemCreate` into OOM.
        if shortfall == 0 {
            if !window_busy && !pending_ahead && !overrun_ahead && !releasing_ahead {
                return None;
            }
            return self.enqueue_pending((id, request_id), owner, caller, Vec::new(), 0, waiter);
        }

        // Two-stage reclaim: reclaim engine KV/StepPages first; only request `TransferContext`
        // teardown when no reclaimable engine targets exist (or later in Stage 2 after all engine
        // targets exhaust) so live transfers never suffer 300-700ms primary-context thrash mid-switch.
        let targets = self.reclaim_targets(location, caller, false);
        if targets.is_empty() {
            if owner != WindowOwner::TransferServer && !self.has_active_engine_demand(location) {
                self.request_transfer_context_release(location, shortfall);
            }
            // If a window, earlier waiter, overrun, or in-flight TransferContext release is active,
            // queue as a zero-shortfall FIFO waiter and re-check once it reaches the head.
            if window_busy
                || pending_ahead
                || overrun_ahead
                || self.can_wait_for_transfer_context(location, owner, shortfall)
            {
                return self.enqueue_pending(
                    (id, request_id),
                    owner,
                    caller,
                    Vec::new(),
                    0,
                    waiter,
                );
            }
            return None;
        }

        self.enqueue_pending((id, request_id), owner, caller, targets, shortfall, waiter)
    }

    /// Accumulates per-GPU physical allocation demand in deterministic `LocationId` order,
    /// rounding each allocation up to its GPU's exact startup-reported hardware VMM granularity.
    /// Fails explicitly if a target GPU has no reported startup granularity (never falls back to
    /// `1`).
    pub(super) fn align_gpu_demands(
        &self,
        demands: impl IntoIterator<Item = (LocationId, u64)>,
    ) -> Result<BTreeMap<LocationId, u64>, (ErrorKind, String)> {
        let mut per_gpu_bytes: BTreeMap<LocationId, u64> = BTreeMap::new();
        for (loc, bytes) in demands {
            let gpu = self
                .store
                .names
                .gpu(loc)
                .ok_or_else(|| invalid(&format!("unknown GPU location {loc}")))?;
            let gran = self.gpu_granularity(gpu)?;
            let aligned = bytes.max(1).checked_next_multiple_of(gran).ok_or_else(|| {
                (
                    ErrorKind::Resource,
                    format!(
                        "aligning {bytes} bytes on GPU {} overflows u64",
                        platform::DeviceUuid(gpu)
                    ),
                )
            })?;
            let entry = per_gpu_bytes.entry(loc).or_insert(0);
            *entry = entry.saturating_add(aligned);
        }
        Ok(per_gpu_bytes)
    }

    /// Checks whether a single- or multi-GPU operation (`Derive` or `Restore`) must suspend in
    /// [`ReclaimQueue`] on any target GPU not already dequeued via `dequeued_from`, and enqueues
    /// it atomically across all target GPUs via [`Self::try_enqueue_operation`] if so.
    pub(super) fn admit_gpu_operation(
        &mut self,
        request: (ClientId, u64),
        owner: WindowOwner,
        caller: Caller,
        per_gpu_bytes: &BTreeMap<LocationId, u64>,
        dequeued_from: Option<&BTreeSet<LocationId>>,
        build_operation: impl FnOnce() -> SuspendedOperation,
    ) -> Option<Handling> {
        let needs_admission = per_gpu_bytes.iter().any(|(&loc, &needed_bytes)| {
            if dequeued_from.is_some_and(|set| set.contains(&loc)) {
                return false;
            }
            self.physical_shortfall(caller, loc, needed_bytes, true, None) > 0
                || self.must_queue_on(loc, owner)
        });
        if !needs_admission {
            return None;
        }
        self.try_enqueue_operation(request, owner, caller, per_gpu_bytes, build_operation())
    }

    /// Enqueues a single- or multi-GPU `Request::Derive` or `Request::Restore` across all target
    /// GPUs in ascending `LocationId` order so every shortfall GPU emits `Event::Reclaim` in
    /// parallel immediately on submission and already-cleared GPUs hold their FIFO head until all
    /// sibling GPUs are ready.
    ///
    /// Returns `Some(Handling::Held)` if every target GPU was accepted into [`ReclaimQueue`], or
    /// `None` (rolling back any partially enqueued GPUs cleanly) if the operation cannot wait.
    pub(super) fn try_enqueue_operation(
        &mut self,
        (client, request_id): (ClientId, u64),
        owner: WindowOwner,
        caller: Caller,
        per_gpu_bytes: &BTreeMap<LocationId, u64>,
        operation: SuspendedOperation,
    ) -> Option<Handling> {
        if per_gpu_bytes.is_empty() {
            return None;
        }
        type TargetList = Vec<(DeploymentId, u64)>;
        let mut plan: Vec<(LocationId, u64, u64, TargetList)> =
            Vec::with_capacity(per_gpu_bytes.len());
        let mut any_blocked = false;
        for (&loc, &needed_bytes) in per_gpu_bytes {
            if self.is_reclaim_target_on(loc, caller) {
                return None;
            }
            let window_busy = matches!(
                self.reclaim.queue.window_holder(loc),
                Some(holder) if holder != owner
            );
            let pending_ahead = !self.reclaim.queue.pending_on(loc).is_empty();
            let overrun_ahead = self.reclaim.overrun_on(loc) > 0;
            let shortfall = self.compute_shortfall(caller, loc, needed_bytes, true, None);
            let releasing_ahead =
                self.physical_shortfall(caller, loc, needed_bytes, true, None) > 0;
            if shortfall > 0 || window_busy || pending_ahead || overrun_ahead || releasing_ahead {
                any_blocked = true;
            }
            if shortfall == 0 {
                plan.push((loc, needed_bytes, 0, Vec::new()));
            } else {
                let targets = self.reclaim_targets(loc, caller, false);
                if targets.is_empty() {
                    if owner != WindowOwner::TransferServer && !self.has_active_engine_demand(loc) {
                        self.request_transfer_context_release(loc, shortfall);
                    }
                    if window_busy
                        || pending_ahead
                        || overrun_ahead
                        || self.can_wait_for_transfer_context(loc, owner, shortfall)
                    {
                        plan.push((loc, needed_bytes, 0, Vec::new()));
                    } else {
                        return None;
                    }
                } else {
                    plan.push((loc, needed_bytes, shortfall, targets));
                }
            }
        }
        if !any_blocked {
            return None;
        }

        let mut members: BTreeMap<LocationId, (u64, u64)> = BTreeMap::new();
        let mut planned_ids: Vec<(u64, LocationId, u64, u64, TargetList)> =
            Vec::with_capacity(plan.len());
        for (loc, needed_bytes, shortfall, targets) in plan {
            let id = self.reclaim.next_req;
            self.reclaim.next_req += 1;
            members.insert(loc, (id, needed_bytes));
            planned_ids.push((id, loc, needed_bytes, shortfall, targets));
        }
        let primary_id = planned_ids[0].0;
        let primary_waiter = Waiter::Operation { operation, members };

        let mut enqueued_ids: Vec<u64> = Vec::with_capacity(planned_ids.len());
        let mut outputs: Vec<ReclaimEvent> = Vec::new();
        let mut failed = false;
        let mut primary_slot = Some(primary_waiter);
        for (id, loc, needed_bytes, shortfall, targets) in planned_ids {
            let waiter = primary_slot.take().unwrap_or(Waiter::Sibling {
                primary: primary_id,
                location: loc,
                needed_bytes,
            });
            self.reclaim.pending.insert(
                id,
                PendingPayload {
                    client,
                    request_id,
                    waiter,
                },
            );
            self.reclaim
                .queue
                .take(ReclaimStep::Queue(ReclaimInput::Enqueue {
                    id,
                    requester: owner,
                    gpu: loc,
                    deployment: caller.deployment(),
                    epoch: caller.epoch(),
                    bytes: shortfall,
                    targets,
                }));
            let mut refused_now = false;
            while let Some(out) = self.reclaim.queue.next() {
                match out {
                    ReclaimEvent::Queue(ReclaimOutput::PendingRefused { id: rid, .. })
                        if rid == id =>
                    {
                        refused_now = true;
                    }
                    other => outputs.push(other),
                }
            }
            if refused_now {
                self.reclaim.pending.remove(&id);
                failed = true;
                break;
            }
            enqueued_ids.push(id);
        }

        if failed {
            for &sib_id in &enqueued_ids {
                self.reclaim.pending.remove(&sib_id);
            }
            for sib_id in enqueued_ids {
                self.reclaim
                    .queue
                    .take(ReclaimStep::Queue(ReclaimInput::ExpireOne { id: sib_id }));
                while let Some(out) = self.reclaim.queue.next() {
                    if !matches!(
                        out,
                        ReclaimEvent::Queue(ReclaimOutput::PendingRefused { id, .. })
                            if id == sib_id
                    ) {
                        outputs.push(out);
                    }
                }
            }
            self.dispatch_reclaim_outputs(outputs);
            return None;
        }

        self.dispatch_reclaim_outputs(outputs);
        Some(Handling::Held)
    }

    /// Evaluates whether a single- or multi-GPU operation (`Derive` or `Restore`) stored at
    /// `primary_id` can execute atomically now that its `location` entry (`head_id`) reached the
    /// FIFO head.
    fn try_complete_operation(
        &mut self,
        primary_id: u64,
        location: LocationId,
        head_id: u64,
    ) -> WaiterOutcome {
        let Some((caller, needed_bytes)) = self.reclaim.pending.get(&primary_id).and_then(|p| {
            let needed = p.waiter.members()?.get(&location)?.1;
            Some((p.waiter.caller(self, p.client), needed))
        }) else {
            return WaiterOutcome::GroupAborted;
        };
        if self.compute_shortfall(caller, location, needed_bytes, true, None) > 0 {
            return WaiterOutcome::RetryLater {
                quota_refused: true,
            };
        }
        if self.physical_shortfall(caller, location, needed_bytes, true, None) > 0 {
            return WaiterOutcome::RetryLater {
                quota_refused: false,
            };
        }

        let mut all_ready = true;
        let mut promote_siblings: Vec<(LocationId, u64)> = Vec::new();
        if let Some(members) = self
            .reclaim
            .pending
            .get(&primary_id)
            .and_then(|p| p.waiter.members())
        {
            for (&sib_loc, &(sib_req_id, sib_needed)) in members {
                if sib_loc == location {
                    continue;
                }
                let window_free = self.reclaim.queue.window_holder(sib_loc).is_none();
                let no_overrun = self.reclaim.overrun_on(sib_loc) == 0;
                let at_head = self.reclaim.queue.pending_on(sib_loc).first() == Some(&sib_req_id);
                if !window_free || !no_overrun || !at_head {
                    all_ready = false;
                    continue;
                }
                if self.compute_shortfall(caller, sib_loc, sib_needed, true, None) > 0 {
                    all_ready = false;
                    if self.reclaim.queue.pending_bytes(sib_req_id) == Some(0) {
                        promote_siblings.push((sib_loc, sib_req_id));
                    }
                } else if self.physical_shortfall(caller, sib_loc, sib_needed, true, None) > 0 {
                    all_ready = false;
                }
            }
        }

        if !all_ready {
            for (sib_loc, sib_req_id) in promote_siblings {
                if !self.reclaim.pending.contains_key(&primary_id) {
                    return WaiterOutcome::GroupAborted;
                }
                let _ = self.promote_head_if_needed(sib_loc, sib_req_id);
            }
            if !self.reclaim.pending.contains_key(&primary_id) {
                return WaiterOutcome::GroupAborted;
            }
            return WaiterOutcome::RetryLater {
                quota_refused: false,
            };
        }

        let Some(primary) = self.reclaim.pending.remove(&primary_id) else {
            return WaiterOutcome::GroupAborted;
        };
        let dequeued_locs: BTreeSet<LocationId> = primary
            .waiter
            .members()
            .map(|m| m.keys().copied().collect())
            .unwrap_or_default();
        let result = match &primary.waiter {
            Waiter::Operation {
                operation:
                    SuspendedOperation::Derive {
                        deployment,
                        tensors,
                        spans,
                        rounds,
                    },
                ..
            } => self.begin_derive_inner(
                (primary.client, primary.request_id),
                deployment,
                tensors,
                (spans, rounds),
                Some(&dequeued_locs),
            ),
            Waiter::Operation {
                operation: SuspendedOperation::Restore { deployment, epoch },
                ..
            } => self.begin_move_inner(
                (primary.client, primary.request_id),
                deployment,
                *epoch,
                false,
                Some(&dequeued_locs),
            ),
            _ => unreachable!("try_complete_operation only handles Waiter::Operation"),
        };
        let outcome =
            self.settle_waiter_handling(primary.client, primary.request_id, result, false);
        if matches!(outcome, WaiterOutcome::RetryLater { .. }) {
            self.reclaim.pending.insert(primary_id, primary);
            return outcome;
        }
        let other_ids: Vec<u64> = primary
            .waiter
            .members()
            .into_iter()
            .flat_map(|m| m.values().map(|&(rid, _)| rid))
            .filter(|&rid| rid != head_id)
            .collect();
        for &rid in &other_ids {
            self.reclaim.pending.remove(&rid);
        }
        if head_id != primary_id {
            self.reclaim.pending.remove(&head_id);
        }
        for rid in other_ids {
            self.step_reclaim(ReclaimInput::Resolve {
                id: rid,
                granted: true,
            });
        }
        outcome
    }

    /// Submits `ReclaimInput::Enqueue` and intercepts any synchronous `PendingRefused` for `id` so
    /// the caller receives `None` (falling through to an immediate refusal) instead of setting
    /// `client.held = true` after a reply.
    fn enqueue_pending(
        &mut self,
        (client, request_id): (ClientId, u64),
        requester: WindowOwner,
        caller: Caller,
        targets: Vec<(DeploymentId, u64)>,
        bytes: u64,
        waiter: Waiter,
    ) -> Option<Handling> {
        let gpu = waiter.location()?;
        let id = self.reclaim.next_req;
        self.reclaim.next_req += 1;
        self.reclaim.pending.insert(
            id,
            PendingPayload {
                client,
                request_id,
                waiter,
            },
        );
        self.reclaim
            .queue
            .take(ReclaimStep::Queue(ReclaimInput::Enqueue {
                id,
                requester,
                gpu,
                deployment: caller.deployment(),
                epoch: caller.epoch(),
                bytes,
                targets,
            }));
        let mut refused_now = false;
        let mut other_outputs = Vec::new();
        while let Some(out) = self.reclaim.queue.next() {
            match out {
                ReclaimEvent::Queue(ReclaimOutput::PendingRefused { id: rid, .. }) if rid == id => {
                    refused_now = true;
                }
                other => other_outputs.push(other),
            }
        }
        if refused_now {
            self.reclaim.pending.remove(&id);
        }
        self.dispatch_reclaim_outputs(other_outputs);
        (!refused_now).then_some(Handling::Held)
    }

    /// O(active epochs + procs) equivalent of `DeviceStorage::gpu_epoch_holders(location)` backed
    /// by the incremental `Tally` storage index rather than scanning every tensor and storage in
    /// the ledger.
    fn gpu_epoch_holders(&self, location: LocationId) -> BTreeSet<(DeploymentId, u64)> {
        let mut holders = BTreeSet::new();
        self.store
            .tally()
            .extend_gpu_storage_epochs(location, &mut holders);
        for (_, st) in self.store.ledger().list_procs() {
            if st.lifecycle == hlse_core::device_storage::ProcLifecycle::Connected
                && st
                    .reservations
                    .iter()
                    .any(|((loc, _), bytes)| *loc == location && *bytes > 0)
            {
                holders.insert((st.identity.deployment, st.epoch));
            }
        }
        for ((dep, _, epoch), items) in self.store.ledger().list_lost() {
            if items
                .iter()
                .any(|((loc, _), bytes)| *loc == location && *bytes > 0)
            {
                holders.insert((*dep, *epoch));
            }
        }
        holders
    }

    /// The epochs of [`Self::gpu_epoch_holders`] on `location` that can give bytes back there:
    /// those that alone retain or hold a storage there ([`super::quota::Tally::exclusive_bytes`]),
    /// or whose connected or lost processes reserve bytes there. An epoch whose only storages on
    /// `location` are retained by another epoch as well, such as an epoch kept as the weights its
    /// successor maps, gives nothing back by releasing what it retains: the bytes stay counted
    /// while the other epoch retains them, so a reclaim demand against it can never be answered
    /// with bytes, and it is no target.
    fn releasing_holders(&self, location: LocationId) -> BTreeSet<(DeploymentId, u64)> {
        let mut reserving = BTreeSet::new();
        for (_, st) in self.store.ledger().list_procs() {
            if st.lifecycle == hlse_core::device_storage::ProcLifecycle::Connected
                && st
                    .reservations
                    .iter()
                    .any(|((loc, _), bytes)| *loc == location && *bytes > 0)
            {
                reserving.insert((st.identity.deployment, st.epoch));
            }
        }
        for ((dep, _, epoch), items) in self.store.ledger().list_lost() {
            if items
                .iter()
                .any(|((loc, _), bytes)| *loc == location && *bytes > 0)
            {
                reserving.insert((*dep, *epoch));
            }
        }

        let tally = self.store.tally();
        self.gpu_epoch_holders(location)
            .into_iter()
            .filter(|&(dep, epoch)| {
                reserving.contains(&(dep, epoch)) || tally.exclusive_bytes(dep, location, epoch) > 0
            })
            .collect()
    }

    /// Whether `(dep, epoch)` can release bytes on `location` when told to: it is a reclaimable
    /// engine epoch and a connected engine head of it is responsible for `location`
    /// ([`Self::reclaim_heads_for_gpu`]).
    ///
    /// Only a head carries out a reclaim command. An epoch whose engine stopped while the epoch
    /// has not retired keeps its storage until the retirement, and no command reaches it before:
    /// a request waiting for its release would wait for an event nobody was commanded to cause.
    /// Such an epoch is therefore no reclaim target. A request it alone could serve is answered
    /// at once, refused with the exact shortfall, and its storage returns with the retirement.
    fn can_release_on(&self, dep: DeploymentId, epoch: u64, location: LocationId) -> bool {
        self.reclaim.queue.is_reclaimable_epoch(dep, epoch)
            && !self.reclaim_heads_for_gpu(dep, epoch, location).is_empty()
    }

    /// Returns reclaimable `(deployment, epoch)` holders on `location`:
    /// - enforces same-deployment epoch monotonicity for engine epochs (`Caller::Epoch`): an
    ///   engine epoch never targets itself or any newer epoch of its own deployment
    ///   (`dep == caller_dep ==> epoch < caller_epoch`), while cross-deployment epochs remain
    ///   eligible;
    /// - control-plane callers (`Caller::Host` for Transfer Server, or `Caller::Deployment` for
    ///   daemon `Restore`) may reclaim any live engine epoch, targeting only each deployment's
    ///   oldest epoch when multiple epochs coexist;
    /// - if `allow_self_fallback` is true and no older/other epoch holds reclaimable memory
    ///   (single-epoch OOM recovery or overrun absorption), falls back to `caller` itself (never
    ///   to a newer epoch of the same deployment);
    /// - never returns an epoch without a connected engine head responsible for `location`
    ///   ([`Self::can_release_on`]).
    fn reclaim_targets(
        &self,
        location: LocationId,
        caller: Caller,
        allow_self_fallback: bool,
    ) -> Vec<(DeploymentId, u64)> {
        let is_control_plane = caller.is_control_plane();
        let holders = self.releasing_holders(location);
        let mut targets: Vec<(DeploymentId, u64)> = holders
            .iter()
            .copied()
            .filter(|&(dep, epoch)| {
                let older = match caller {
                    Caller::Epoch(caller_dep, caller_epoch) if dep == caller_dep => {
                        epoch < caller_epoch
                    }
                    _ => true,
                };
                older && self.can_release_on(dep, epoch, location)
            })
            .collect();
        if targets.is_empty() && allow_self_fallback {
            if let Caller::Epoch(dep, epoch) = caller {
                if self.can_release_on(dep, epoch, location) {
                    targets.push((dep, epoch));
                }
            } else {
                targets = holders
                    .into_iter()
                    .filter(|&(dep, epoch)| self.can_release_on(dep, epoch, location))
                    .collect();
            }
        }
        // When a control-plane caller (such as the Transfer Server retaining its CUDA context or
        // the daemon restoring offloaded weights) triggers reclaim while multiple epochs of the
        // same deployment coexist on `location`, restrict to each deployment's oldest epoch FIRST
        // so a starting successor can never be chosen over its predecessor even if the predecessor
        // holds only non-`CacheSegment` storage.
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
        // Prefer epochs that actually retain KV cache segments on `location`: a starting successor
        // holding only weights/process/private storage has no KV cache to reclaim, and targeting it
        // on a Transfer Server overrun would block its own admissions from waiting on the
        // predecessor. Fall back to all candidates when none holds `CacheSegment` (such as
        // non-segment test fixtures).
        let cache_holders: Vec<(DeploymentId, u64)> = targets
            .iter()
            .copied()
            .filter(|&(dep, epoch)| {
                self.store
                    .tally()
                    .epoch_holds_cache_segments(dep, location, epoch)
            })
            .collect();
        if !cache_holders.is_empty() {
            targets = cache_holders;
        }
        targets
    }

    /// Chooses [`Self::quota_refusal_with_limit`] vs [`Self::device_refusal`] according to which
    /// bound (deployment quota limit vs calibrated whole-GPU room) the refused request actually
    /// breached on `location`.
    fn refuse_quota_or_device(
        &self,
        caller: Caller,
        location: LocationId,
        (quota_add, device_add, check_quota): (u64, u64, bool),
        proposed_limit: Option<u64>,
        what: &str,
    ) -> (ErrorKind, String) {
        let overrun = self.reclaim.overrun_on(location);
        let dev = self.store.ledger().device(location);
        let device_deficit_for = |extra: u64| {
            dev.room.map_or(0, |room| {
                let need = u128::from(dev.usage().unwrap_or(u64::MAX))
                    + u128::from(device_add)
                    + u128::from(extra);
                u64::try_from(need.saturating_sub(u128::from(room))).unwrap_or(u64::MAX)
            })
        };
        let dev_def = device_deficit_for(0);
        let dev_def_with_overrun = device_deficit_for(overrun);

        match caller.deployment() {
            Some(dep) => {
                let eff_limit = if check_quota {
                    let q = self.store.ledger().quota(dep, location);
                    match (q.limit, proposed_limit) {
                        (Some(existing), Some(proposed)) => Some(existing.min(proposed)),
                        (existing, proposed) => existing.or(proposed),
                    }
                } else {
                    None
                };
                let quota_deficit_for = |extra: u64| {
                    eff_limit.map_or(0, |limit| {
                        let used = self
                            .store
                            .ledger()
                            .quota(dep, location)
                            .usage()
                            .unwrap_or(u64::MAX);
                        let need = u128::from(used) + u128::from(quota_add) + u128::from(extra);
                        u64::try_from(need.saturating_sub(u128::from(limit))).unwrap_or(u64::MAX)
                    })
                };
                let q_def = quota_deficit_for(0);
                let dep_name = self.store.names.deployment(dep);
                if q_def > 0 && q_def >= dev_def {
                    return self.quota_refusal_with_limit(dep_name, location, eff_limit, what);
                }
                if dev_def > 0 {
                    return self.device_refusal(location, what);
                }
                let q_def_over = quota_deficit_for(overrun);
                if q_def_over > 0 && q_def_over >= dev_def_with_overrun {
                    return self.quota_refusal_with_limit(dep_name, location, eff_limit, what);
                }
                if dev_def_with_overrun > 0 {
                    return self.device_refusal(location, what);
                }
                if eff_limit.is_some() {
                    self.quota_refusal_with_limit(dep_name, location, eff_limit, what)
                } else {
                    self.device_refusal(location, what)
                }
            }
            None => {
                let worst_dep_deficit = |extra: u64| -> Option<(DeploymentId, u64, u64)> {
                    if !check_quota {
                        return None;
                    }
                    let mut worst: Option<(DeploymentId, u64, u64)> = None;
                    for ((dep, loc, _), _) in self.store.ledger().list_limits() {
                        if *loc != location {
                            continue;
                        }
                        let q = self.store.ledger().quota(*dep, location);
                        let Some(limit) = q.limit else {
                            continue;
                        };
                        let need = u128::from(q.usage().unwrap_or(u64::MAX))
                            + u128::from(quota_add)
                            + u128::from(extra);
                        let deficit = u64::try_from(need.saturating_sub(u128::from(limit)))
                            .unwrap_or(u64::MAX);
                        if deficit > 0 && worst.is_none_or(|(_, _, prev)| deficit > prev) {
                            worst = Some((*dep, limit, deficit));
                        }
                    }
                    worst
                };
                if let Some((dep, limit, q_def)) = worst_dep_deficit(0)
                    && q_def >= dev_def
                {
                    let dep_name = self.store.names.deployment(dep);
                    return self.quota_refusal_with_limit(dep_name, location, Some(limit), what);
                }
                if dev_def > 0 {
                    return self.device_refusal(location, what);
                }
                if let Some((dep, limit, q_def_over)) = worst_dep_deficit(overrun)
                    && q_def_over >= dev_def_with_overrun
                {
                    let dep_name = self.store.names.deployment(dep);
                    return self.quota_refusal_with_limit(dep_name, location, Some(limit), what);
                }
                self.device_refusal(location, what)
            }
        }
    }

    /// Exact shortfall for a guarded raise on `location` (exact deficit against calibrated device
    /// room and deployment quota limit plus any unabsorbed overrun).
    pub(super) fn compute_shortfall(
        &self,
        caller: Caller,
        location: LocationId,
        add_bytes: u64,
        in_quota: bool,
        proposed_limit: Option<u64>,
    ) -> u64 {
        let overrun = self.reclaim.overrun_on(location);
        let core_deficit = match caller.deployment() {
            Some(dep) => {
                let mut deficit =
                    self.store
                        .ledger()
                        .shortfall(Some(dep), location, add_bytes, in_quota);
                if in_quota && let Some(limit) = proposed_limit {
                    let q = self.store.ledger().quota(dep, location);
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
                let mut worst = self.store.ledger().device(location).room.map_or(0, |room| {
                    self.store
                        .ledger()
                        .device(location)
                        .usage()
                        .unwrap_or(u64::MAX)
                        .saturating_add(add_bytes)
                        .saturating_sub(room)
                });
                for ((dep, loc, _), _) in self.store.ledger().list_limits() {
                    if *loc == location {
                        worst = worst.max(self.store.ledger().shortfall(
                            Some(*dep),
                            location,
                            add_bytes,
                            true,
                        ));
                    }
                }
                worst
            }
        };
        core_deficit.saturating_add(overrun)
    }

    /// Exact physical shortfall for a guarded raise on `location`, adding any bytes still held
    /// physically on the GPU by the Transfer Server awaiting `cuMemRelease` (`Request::Released`)
    /// strictly against the whole-GPU physical room (`device.room`), never against a single
    /// deployment's logical quota limit.
    ///
    /// When [`Self::compute_shortfall`] is `0` while `physical_shortfall > 0`, the ledger already
    /// has sufficient room and the request must wait as a zero-shortfall FIFO waiter until
    /// `Request::Released` clears those bytes — never triggering spurious `Event::Reclaim` and
    /// never racing `cuMemCreate` ahead of `cuMemRelease`.
    pub(super) fn physical_shortfall(
        &self,
        caller: Caller,
        location: LocationId,
        add_bytes: u64,
        in_quota: bool,
        proposed_limit: Option<u64>,
    ) -> u64 {
        let logical = self.compute_shortfall(caller, location, add_bytes, in_quota, proposed_limit);
        let releasing = self.transfers.releasing_bytes_on(location);
        if releasing == 0 || add_bytes == 0 {
            return logical;
        }
        let physical_room = self.store.ledger().device(location).room.or_else(|| {
            self.store
                .names
                .gpu(location)
                .and_then(|gpu| self.store.totals().get(&gpu).copied())
                .filter(|&total| total > 0)
        });
        let physical_room_deficit = physical_room.map_or(0, |room| {
            let need = self
                .store
                .ledger()
                .device(location)
                .usage()
                .unwrap_or(u64::MAX)
                .saturating_add(add_bytes)
                .saturating_add(releasing);
            need.saturating_sub(room)
                .saturating_add(self.reclaim.overrun_on(location))
        });
        logical.max(physical_room_deficit)
    }

    /// Whether `location` currently has in-flight Transfer Server physical releases
    /// (`releasing_bytes > 0`) AND at least one reclaiming pending waiter (`pending_bytes > 0`)
    /// whose logical ledger shortfall is already `0`.
    fn has_waiter_awaiting_physical_release(&self, location: LocationId) -> bool {
        if self.transfers.releasing_bytes_on(location) == 0 {
            return false;
        }
        self.reclaim
            .queue
            .pending_on(location)
            .into_iter()
            .any(|req_id| {
                self.reclaim.queue.pending_bytes(req_id).unwrap_or(0) > 0
                    && self.reclaim.pending.get(&req_id).is_some_and(|payload| {
                        payload
                            .waiter
                            .remaining_shortfall(self, payload.client, location)
                            == 0
                    })
            })
    }

    /// Replays any deferred `Request::Reclaimed { exhausted: true }` reports on `location` once no
    /// reclaiming waiter remains blocked solely on in-flight `Request::Released` physical frees.
    fn replay_deferred_exhausted(&mut self, location: LocationId) {
        if !self.reclaim.queue.has_deferred_exhausted_on(location)
            || self.has_waiter_awaiting_physical_release(location)
        {
            return;
        }
        let eligible_heads: Vec<ClientId> = self
            .reclaim
            .queue
            .deferred_exhausted_heads_on(location)
            .into_iter()
            .filter(|&proc_id| self.head_handles_gpu(proc_id, location))
            .collect();
        self.step_coordinator(ReclaimStep::FlushDeferredExhausted {
            gpu: location,
            eligible_heads,
        });
        self.arm_transfer_context_release_if_overrun_unreclaimable(location);
    }

    /// Ledger-accounted bytes on `location` (ledger device usage + unabsorbed overruns, excluding
    /// freed storages awaiting Transfer Server `cuMemRelease`).
    pub(super) fn device_ledger_usage(&self, location: LocationId) -> u64 {
        let base = self
            .store
            .ledger()
            .device(location)
            .usage()
            .unwrap_or(u64::MAX);
        base.saturating_add(self.reclaim.overrun_on(location))
    }

    /// Total physical bytes currently occupying `location` (ledger device usage + unabsorbed
    /// overruns + freed device storages still awaiting Transfer Server `Request::Released`).
    pub(super) fn device_total_usage(&self, location: LocationId) -> u64 {
        self.device_ledger_usage(location)
            .saturating_add(self.transfers.releasing_bytes_on(location))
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

    pub(super) fn current_booked(
        &self,
        owner: WindowOwner,
        location: LocationId,
        item: ItemId,
    ) -> u64 {
        match owner {
            WindowOwner::Proc(proc_id) => self
                .store
                .ledger()
                .proc(proc_id)
                .and_then(|proc_state| {
                    proc_state
                        .reservations
                        .iter()
                        .find(|((loc, it), _)| *loc == location && *it == item)
                        .map(|(_, bytes)| *bytes)
                })
                .unwrap_or(0),
            WindowOwner::TransferServer => self
                .store
                .ledger()
                .transfer_reservations()
                .iter()
                .find(|((loc, it), _)| *loc == location && *it == item)
                .map_or(0, |(_, bytes)| *bytes),
        }
    }

    fn available_headroom(&self, owner: WindowOwner, location: LocationId, item: ItemId) -> u64 {
        let mut avail = self
            .store
            .ledger()
            .device(location)
            .room
            .map_or(u64::MAX, |room| {
                room.saturating_sub(
                    self.store
                        .ledger()
                        .device(location)
                        .usage()
                        .unwrap_or(u64::MAX),
                )
            });
        if item_quota_class(item).in_quota() {
            match owner {
                WindowOwner::Proc(proc_id) => {
                    if let Some(proc_state) = self.store.ledger().proc(proc_id) {
                        let q = self
                            .store
                            .ledger()
                            .quota(proc_state.identity.deployment, location);
                        if let Some(limit) = q.limit {
                            avail = avail.min(limit.saturating_sub(q.usage().unwrap_or(u64::MAX)));
                        }
                    }
                }
                WindowOwner::TransferServer => {
                    for ((dep, loc, _), _) in self.store.ledger().list_limits() {
                        if *loc == location {
                            let q = self.store.ledger().quota(*dep, location);
                            if let Some(limit) = q.limit {
                                avail =
                                    avail.min(limit.saturating_sub(q.usage().unwrap_or(u64::MAX)));
                            }
                        }
                    }
                }
            }
        }
        avail
    }

    /// Connected engine head client IDs (`Role::Head` with `epoch > 0`) for `(deployment, epoch)`.
    fn connected_engine_heads(&self, dep: DeploymentId, epoch: u64) -> Vec<ClientId> {
        let dep_name = self.store.names.deployment(dep);
        self.connections
            .clients
            .iter()
            .filter(|(_, client)| {
                matches!(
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
        let Some(client) = self.connections.clients.get(&head_id) else {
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
        let Some(dep) = self.store.names.find_deployment(deployment) else {
            return BTreeSet::new();
        };
        let mut gpus = BTreeSet::new();
        for (_, proc_state) in self.store.ledger().list_procs() {
            if proc_state.identity.deployment == dep
                && proc_state.epoch == *epoch
                && proc_state.identity.generation == *generation
            {
                for &((loc, _), bytes) in &proc_state.reservations {
                    if bytes > 0 && self.store.names.gpu(loc).is_some() {
                        gpus.insert(loc);
                    }
                }
                let mut scope_locs = BTreeSet::new();
                self.store.tally().extend_scope_locations(
                    dep,
                    proc_state.identity.scope,
                    *epoch,
                    &mut scope_locs,
                );
                for loc in scope_locs {
                    if self.store.names.gpu(loc).is_some() {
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
        let Some(client) = self.connections.clients.get(&head_id) else {
            return false;
        };
        let Some(Role::Head {
            deployment, epoch, ..
        }) = &client.role
        else {
            return false;
        };
        if *epoch == 0 {
            return false;
        }
        let Some(dep) = self.store.names.find_deployment(deployment) else {
            return false;
        };
        self.reclaim_heads_for_gpu(dep, *epoch, location)
            .contains(&head_id)
    }

    /// Returns the reclaim [`Caller`] for a connected worker `proc_id`.
    pub(super) fn proc_caller(&self, proc_id: ClientId) -> Caller {
        match self.store.ledger().proc(proc_id) {
            Some(st) if st.epoch > 0 => Caller::Epoch(st.identity.deployment, st.epoch),
            Some(st) => Caller::Deployment(st.identity.deployment),
            None => Caller::Host,
        }
    }

    /// Steps [`ReclaimCoordinator`] with a queue input and dispatches all emitted outputs.
    fn step_reclaim(&mut self, input: ReclaimInput) {
        self.step_coordinator(ReclaimStep::Queue(input));
    }

    /// Steps [`ReclaimCoordinator`] with `step` and dispatches all emitted outputs.
    fn step_coordinator(&mut self, step: ReclaimStep) {
        self.reclaim.queue.take(step);
        let mut outputs = Vec::new();
        while let Some(out) = self.reclaim.queue.next() {
            outputs.push(out);
        }
        self.dispatch_reclaim_outputs(outputs);
    }

    /// Opens the handovers a reclaim demand against `source` of `deployment` on `gpu` serves:
    /// one to each later epoch of the same deployment whose waiting request names `source` among
    /// the epochs it reclaims from. A demand another deployment's request raised opens none: its
    /// quota is another one, and the device's room is the only thing the two share.
    fn open_handovers(&mut self, gpu: LocationId, deployment: DeploymentId, source: u64) {
        let Some(state) = deployment_epochs(&self.store, deployment) else {
            return;
        };
        let targets: Vec<u64> = self
            .reclaim
            .queue
            .pending()
            .iter()
            .filter(|request| {
                request.gpu == gpu
                    && request.deployment == Some(deployment)
                    && request.targets.contains(&(deployment, source))
            })
            .filter_map(|request| request.epoch)
            .collect();
        self.reclaim.credits.take(CreditInput::Open {
            gpu,
            deployment,
            source,
            targets,
            state,
        });
        while self.reclaim.credits.next().is_some() {}
    }

    /// `give_up`: see [`Request::GiveUp`](::storage::protocol::Request::GiveUp). Refused unless
    /// the caller holds the deployment's claim and every epoch listed is held and not published.
    ///
    /// Every handover that books to a given-up epoch ends here, its unused bytes returning to the
    /// deployment's quota; on each GPU where the epoch held such a booking, storage of its own, a
    /// reservation of one of its processes or one a lost process of it left, a handover opens
    /// from it to each published epoch of the deployment, so what it releases from now on is
    /// booked to them. The waiting admissions of those GPUs are judged again.
    pub(super) fn give_up(
        &mut self,
        id: ClientId,
        deployment: &str,
        epochs: &[u64],
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.claim_held_by(deployment, id) {
            return Err(invalid(
                "only the claiming head gives up its deployment's epochs",
            ));
        }
        let Some(dep_id) = self.store.names.find_deployment(deployment) else {
            return Err(invalid("the deployment holds no claim on this host"));
        };
        let Some(state) = deployment_epochs(&self.store, dep_id) else {
            return Err(invalid("the deployment holds no claim on this host"));
        };

        let mut gpus: BTreeSet<LocationId> = BTreeSet::new();
        for gpu in self.store.names.gpu_ids() {
            if epochs
                .iter()
                .any(|&epoch| self.store.tally().exclusive_bytes(dep_id, gpu, epoch) > 0)
            {
                gpus.insert(gpu);
            }
        }
        // A process of a given-up epoch reserves on its GPU what the server holds no storage
        // for (its graph pool, process storage and staging), and a lost one leaves that
        // reservation for its relaunch: the epoch is on that GPU as much as where it holds
        // storage, so its releases there are booked the other way too.
        let ledger = self.store.ledger();
        for (_, process) in ledger.list_procs() {
            if process.identity.deployment == dep_id && epochs.contains(&process.epoch) {
                gpus.extend(
                    process
                        .reservations
                        .iter()
                        .filter(|(_, bytes)| *bytes > 0)
                        .map(|((gpu, _), _)| *gpu),
                );
            }
        }
        for ((of, _, epoch), items) in ledger.list_lost() {
            if *of == dep_id && epochs.contains(epoch) {
                gpus.extend(
                    items
                        .iter()
                        .filter(|(_, bytes)| *bytes > 0)
                        .map(|((gpu, _), _)| *gpu),
                );
            }
        }
        self.reclaim.credits.take(CreditInput::GiveUp {
            deployment: dep_id,
            epochs: epochs.to_vec(),
            gpus: gpus.into_iter().collect(),
            state,
        });
        while let Some(out) = self.reclaim.credits.next() {
            match out {
                CreditOutput::GiveUpRefused { epoch } => {
                    while self.reclaim.credits.next().is_some() {}
                    return Err(invalid(&format!(
                        "epoch {epoch} is not an unpublished epoch the head holds: only those are given up"
                    )));
                }
                CreditOutput::HandoverEnded { pair, credit, .. } => {
                    tracing::info!(
                        gpu = ?pair.gpu,
                        deployment,
                        source = pair.source,
                        target = pair.target,
                        released = credit.recovered(),
                        unused = credit.remaining(),
                        "a given-up epoch's booking returned to the deployment's quota"
                    );
                }
                CreditOutput::GpuAffected { gpu } => {
                    self.reclaim.note_freed_gpu(gpu);
                }
                CreditOutput::GivenUp { gpu_count, .. } => {
                    tracing::info!(
                        deployment,
                        ?epochs,
                        gpus = gpu_count,
                        "the head gave up epochs of its deployment"
                    );
                }
                CreditOutput::Booked { .. } | CreditOutput::Settled { .. } => {}
            }
        }
        // Expire any pending `ReclaimQueue` demands still owned by each given-up target epoch
        // immediately on rollback rather than waiting until `Stage::RolledBack`: otherwise those
        // demands keep target engine threads blocked in `StorageServer` and keep standing reclaim
        // demands armed against the rolling-back previous epoch.
        for &epoch in epochs {
            self.step_reclaim(ReclaimInput::Expire {
                deployment: dep_id,
                epoch,
            });
        }
        let deferred_locs = self.reclaim.queue.deferred_exhausted_gpus();
        for loc in deferred_locs {
            self.replay_deferred_exhausted(loc);
        }
        self.on_any_gpu_space_freed();
        Ok(Handling::ok(Response::GivenUp))
    }

    /// The bytes on `gpu` booked away from `source` of `deployment`, which leaves.
    fn booked_against(&self, gpu: LocationId, deployment: DeploymentId, source: u64) -> u64 {
        self.reclaim.credits.booked_against(gpu, deployment, source)
    }

    /// Refuses a raise of `add` bytes inside the quota on `gpu` by a leaving epoch whose released
    /// bytes are booked to an epoch that stays, unless the raise fits beside them: the quota and the device
    /// must hold `add` and the booked bytes together. The refusal states the bytes the raise
    /// lacks. An epoch nothing is booked against, and a caller that is no epoch, pass.
    pub(super) fn check_credit(
        &self,
        caller: Caller,
        gpu: LocationId,
        add: u64,
    ) -> Result<(), (ErrorKind, String)> {
        let Caller::Epoch(deployment, source) = caller else {
            return Ok(());
        };
        if add == 0 || self.reclaim.credits.is_empty() {
            return Ok(());
        }
        let booked = self.booked_against(gpu, deployment, source);
        if booked == 0 {
            return Ok(());
        }
        let missing =
            self.store
                .ledger()
                .shortfall(Some(deployment), gpu, add.saturating_add(booked), true);
        if missing == 0 {
            return Ok(());
        }
        let name = self
            .store
            .names
            .gpu(gpu)
            .map(|uuid| ::storage::protocol::gpu_name(&uuid))
            .unwrap_or_default();
        Err((
            ErrorKind::Quota,
            format!(
                "epoch {source} lacks {missing} bytes on GPU {name} to take {add} more: \
                 {booked} bytes it released are booked to the epoch that stays"
            ),
        ))
    }

    fn dispatch_reclaim_outputs(&mut self, outputs: Vec<ReclaimEvent>) {
        let mut retry_gpus: Vec<LocationId> = Vec::new();
        for out in outputs {
            match out {
                ReclaimEvent::Queue(ReclaimOutput::SendReclaim {
                    proc_id,
                    gpu,
                    deployment,
                    epoch,
                    bytes,
                }) => {
                    if let Some(gpu_uuid) = self.store.names.gpu(gpu)
                        && self.head_handles_gpu(proc_id, gpu)
                    {
                        self.open_handovers(gpu, deployment, epoch);
                        self.notify_reclaim(proc_id, (gpu, gpu_uuid), deployment, epoch, bytes);
                    }
                }
                ReclaimEvent::Queue(ReclaimOutput::LiftReclaim {
                    gpu,
                    deployment,
                    epoch,
                }) => {
                    self.end_plan(gpu, deployment, epoch);
                    if let Some(gpu_uuid) = self.store.names.gpu(gpu) {
                        for cid in self.reclaim_heads_for_gpu(deployment, epoch, gpu) {
                            self.connections.push_event(
                                cid,
                                Event::LiftReclaim { gpu: gpu_uuid },
                                Vec::new(),
                            );
                        }
                    }
                }
                ReclaimEvent::SendTransferReclaim { gpu, bytes } => {
                    if let Some(transfer_client) = self.transfers.client()
                        && let Some(gpu_uuid) = self.store.names.gpu(gpu)
                    {
                        self.connections.push_event(
                            transfer_client,
                            Event::Reclaim {
                                gpu: gpu_uuid,
                                bytes,
                            },
                            Vec::new(),
                        );
                    }
                }
                ReclaimEvent::Queue(ReclaimOutput::WindowGranted { owner, tag, .. }) => {
                    let client_id = match owner {
                        WindowOwner::Proc(pid) => Some(pid),
                        WindowOwner::TransferServer => self.transfers.client(),
                    };
                    if let Some(client_id) = client_id {
                        self.clear_client_held(client_id);
                        self.respond(client_id, tag, Response::WindowEntered, &[]);
                        self.serve_queue(client_id);
                    }
                }
                ReclaimEvent::Queue(ReclaimOutput::PendingRefused { id, reason, .. }) => {
                    self.complete_refused_pending(id, reason);
                }
                ReclaimEvent::Queue(ReclaimOutput::RetryPending { gpu }) => {
                    if !retry_gpus.contains(&gpu) {
                        retry_gpus.push(gpu);
                    }
                }
                ReclaimEvent::Queue(
                    ReclaimOutput::WindowQueued { .. }
                    | ReclaimOutput::WindowExited { .. }
                    | ReclaimOutput::WindowRefused { .. }
                    | ReclaimOutput::PendingQueued { .. }
                    | ReclaimOutput::PendingGranted { .. },
                )
                | ReclaimEvent::FreedGpu { .. } => {}
            }
        }
        for gpu in retry_gpus {
            self.try_resolve_pending(gpu);
        }
    }

    /// Sends the refusal (or partial reclaim result) for a pending entry removed by
    /// [`ReclaimQueue`] (`Exhausted`, `Deadline`, `NothingToReclaim`, `RequesterGone`, `Invalid`).
    /// The refusal of a version 62 requester whose demand the release plans of the leaving epochs
    /// it waited on can no longer serve ([`Response::Refused`]): the exact bytes still missing, and
    /// whether a leaving epoch's retirement gives more. `None` for other requesters and for
    /// refusals no plan decided.
    fn plan_refusal(
        &self,
        entry: &PendingPayload,
        location: LocationId,
        reason: ReclaimRefusal,
    ) -> Option<Response> {
        if !matches!(reason, ReclaimRefusal::Exhausted)
            || !matches!(
                entry.waiter,
                Waiter::Allocate { .. } | Waiter::AllocateBatch { .. } | Waiter::Quota { .. }
            )
            || self
                .connections
                .clients
                .get(&entry.client)
                .is_none_or(|client| client.version < ::storage::protocol::RELEASE_PLANS)
        {
            return None;
        }
        let caller = entry.waiter.caller(self, entry.client);
        // Only a plan's decision refuses with its shortfall; a version 59 head's pass that ended
        // exhausted or failed is stated as a quota refusal with its cause.
        if !caller
            .deployment()
            .is_some_and(|deployment| self.reclaim.plans.answers_on(location, deployment))
            || self.reclaim.failures_on(location).is_some()
        {
            return None;
        }
        let shortfall = entry
            .waiter
            .remaining_shortfall(self, entry.client, location);
        let retirement = caller.deployment().is_some_and(|deployment| {
            self.gpu_epoch_holders(location)
                .iter()
                .any(|&(dep, epoch)| {
                    dep == deployment
                        && Some(epoch) != caller.epoch()
                        && self.reclaim.leaving(&self.store, dep, epoch)
                })
        });
        Some(Response::Refused {
            shortfall,
            retirement,
        })
    }

    fn complete_refused_pending(&mut self, req_id: u64, reason: ReclaimRefusal) {
        let Some(entry) = self.reclaim.pending.remove(&req_id) else {
            return;
        };
        let reason_str = match reason {
            ReclaimRefusal::Exhausted => "all reclaimable epochs exhausted",
            ReclaimRefusal::Deadline => "pending reclaim cancelled",
            ReclaimRefusal::NothingToReclaim => "no reclaimable epoch holds memory on GPU",
            ReclaimRefusal::RequesterGone => "requester gone",
            ReclaimRefusal::Invalid => "invalid reclaim request",
        };
        // A target whose pass failed was not found exhausted: the refusal states the failure.
        let failed_passes = match reason {
            ReclaimRefusal::Exhausted => entry
                .waiter
                .location()
                .and_then(|loc| self.reclaim.failures_on(loc))
                .map(|causes| format!("a reclaimable epoch's reclaim failed: {causes}")),
            _ => None,
        };
        let reason_str = failed_passes.as_deref().unwrap_or(reason_str);
        let (owner_entry, failed_location) = match entry.waiter {
            Waiter::Sibling {
                primary, location, ..
            } => {
                let Some(primary_entry) = self.reclaim.pending.remove(&primary) else {
                    return;
                };
                (primary_entry, location)
            }
            _ => {
                let Some(loc) = entry.waiter.location() else {
                    return;
                };
                (entry, loc)
            }
        };
        if let Some(members) = owner_entry.waiter.members() {
            let sibling_ids: Vec<u64> = members
                .values()
                .map(|&(rid, _)| rid)
                .filter(|&rid| rid != req_id)
                .collect();
            for &sib_id in &sibling_ids {
                self.reclaim.pending.remove(&sib_id);
            }
            if !matches!(reason, ReclaimRefusal::RequesterGone) {
                for sib_id in sibling_ids {
                    self.step_reclaim(ReclaimInput::ExpireOne { id: sib_id });
                }
            }
        }
        if matches!(reason, ReclaimRefusal::RequesterGone) {
            return;
        }
        // Stage 2 fallback: once all engine reclaim targets on `failed_location` are exhausted,
        // if an unpinned `StorageTag::TransferContext` can cover the remaining shortfall (or
        // contribute to `Waiter::Reclaim`), arm `RequestTransferReclaim` and re-queue the waiter
        // as a zero-shortfall FIFO entry so it succeeds once `TransferContext` releases instead of
        // refusing prematurely.
        if matches!(reason, ReclaimRefusal::Exhausted)
            && !owner_entry.waiter.is_transfer_server()
            && !self.has_active_engine_demand(failed_location)
            && self.transfer_context_releasable_on(failed_location)
        {
            let owner = WindowOwner::Proc(owner_entry.client);
            let caller = owner_entry.waiter.caller(self, owner_entry.client);
            let remaining = match &owner_entry.waiter {
                Waiter::Reclaim { bytes, .. } => *bytes,
                other => other.remaining_shortfall(self, owner_entry.client, failed_location),
            };
            let ctx_bytes = self.transfer_context_bytes_on(failed_location);
            let can_cover = remaining > 0
                && !self.is_reclaim_target_on(failed_location, caller)
                && (matches!(owner_entry.waiter, Waiter::Reclaim { .. }) || remaining <= ctx_bytes);
            if can_cover && self.request_transfer_context_release(failed_location, remaining) {
                match owner_entry.waiter {
                    Waiter::Operation { operation, members } => {
                        let per_gpu_bytes: BTreeMap<LocationId, u64> = members
                            .iter()
                            .map(|(&loc, &(_, needed))| (loc, needed))
                            .collect();
                        if self
                            .try_enqueue_operation(
                                (owner_entry.client, owner_entry.request_id),
                                owner,
                                caller,
                                &per_gpu_bytes,
                                operation,
                            )
                            .is_some()
                        {
                            return;
                        }
                        let reply = (
                            ErrorKind::Quota,
                            format!(
                                "GPU operation on {} could not wait for TransferContext release \
                                 ({reason_str})",
                                self.store.names.gpu(failed_location).map_or_else(
                                    || format!("location {failed_location}"),
                                    |gpu| platform::DeviceUuid(gpu).to_string()
                                ),
                            ),
                        );
                        self.clear_client_held(owner_entry.client);
                        self.respond(
                            owner_entry.client,
                            owner_entry.request_id,
                            Response::Error {
                                kind: reply.0,
                                message: reply.1,
                            },
                            &[],
                        );
                        self.serve_queue(owner_entry.client);
                        return;
                    }
                    single_waiter => {
                        let fallback_reply = single_waiter.refuse_response(
                            self,
                            owner_entry.client,
                            failed_location,
                            reason_str,
                        );
                        if self
                            .enqueue_pending(
                                (owner_entry.client, owner_entry.request_id),
                                owner,
                                caller,
                                Vec::new(),
                                0,
                                single_waiter,
                            )
                            .is_some()
                        {
                            return;
                        }
                        self.clear_client_held(owner_entry.client);
                        self.respond(
                            owner_entry.client,
                            owner_entry.request_id,
                            fallback_reply,
                            &[],
                        );
                        self.serve_queue(owner_entry.client);
                        return;
                    }
                }
            }
        }
        let reply = match self.plan_refusal(&owner_entry, failed_location, reason) {
            Some(refused) => refused,
            None => owner_entry.waiter.refuse_response(
                self,
                owner_entry.client,
                failed_location,
                reason_str,
            ),
        };
        self.clear_client_held(owner_entry.client);
        self.respond(owner_entry.client, owner_entry.request_id, reply, &[]);
        self.serve_queue(owner_entry.client);
    }

    /// Promotes a zero-shortfall FIFO head entry in place to an active reclaim demand if it now
    /// has a positive shortfall. Returns `true` if `head_id` was removed (refused synchronously)
    /// so the caller should advance to the next queued entry.
    fn promote_head_if_needed(&mut self, location: LocationId, head_id: u64) -> bool {
        let Some((add_bytes, in_quota, caller, owner, proposed_limit)) =
            self.reclaim.pending.get(&head_id).and_then(|p| {
                let (add, iq) = p.waiter.promotion_need(self, p.client)?;
                let caller = p.waiter.caller(self, p.client);
                let owner = if p.waiter.is_transfer_server() {
                    WindowOwner::TransferServer
                } else {
                    WindowOwner::Proc(p.client)
                };
                let proposed_limit = p.waiter.proposed_limit();
                Some((add, iq, caller, owner, proposed_limit))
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
        if targets.is_empty() {
            if owner != WindowOwner::TransferServer && !self.has_active_engine_demand(location) {
                self.request_transfer_context_release(location, shortfall);
            }
            if self.can_wait_for_transfer_context(location, owner, shortfall) {
                return false;
            }
        }
        self.step_reclaim(ReclaimInput::Promote {
            id: head_id,
            bytes: shortfall,
            targets,
        });
        if !self.reclaim.pending.contains_key(&head_id) {
            return true;
        }
        // If `ReclaimQueue::do_promote` merged into an existing standing demand whose byte level
        // was unchanged (no `SendReclaim` emitted) and no reclaim pass is currently in flight for
        // its targets, notify the shortfall explicitly so the newly promoted FIFO head never
        // stalls.
        self.renotify_remaining_shortfall(
            location,
            shortfall,
            owner != WindowOwner::TransferServer,
        );
        false
    }

    /// Whether `head_id` on `location` can meaningfully keep waiting on an in-flight
    /// `StorageTag::TransferContext` release to satisfy (or partially satisfy for `Waiter::Reclaim`)
    /// `remaining` bytes.
    fn can_wait_for_active_transfer_context(
        &self,
        location: LocationId,
        head_id: u64,
        remaining: u64,
    ) -> bool {
        let Some(payload) = self.reclaim.pending.get(&head_id) else {
            return false;
        };
        if payload.waiter.is_transfer_server() || !self.awaiting_transfer_context_release(location)
        {
            return false;
        }
        match payload.waiter {
            Waiter::Reclaim { .. } => true,
            _ => remaining <= self.transfer_context_bytes_on(location),
        }
    }

    /// Re-notifies live, non-exhausted engine heads currently targeted for `location` in
    /// [`ReclaimQueue`] with the exact remaining `shortfall` when the FIFO head pending entry
    /// still cannot fit after head promotion, a strictly larger demand, or a partial
    /// `Request::Reclaimed` report. Suppresses mid-pass shrinking re-notifications while a
    /// covering pass is already in flight (`bytes <= in_flight`) and coalesces multiple same-turn
    /// notifications into one `Event::Reclaim` per `(client, gpu)`.
    fn renotify_remaining_shortfall(
        &mut self,
        location: LocationId,
        shortfall: u64,
        allow_transfer_ctx: bool,
    ) {
        if shortfall == 0 {
            return;
        }
        if self.store.names.gpu(location).is_none() {
            return;
        }
        let targets: Vec<(DeploymentId, u64)> = self
            .reclaim
            .queue
            .demands()
            .iter()
            .filter(|d| d.gpu == location && !d.exhausted)
            .map(|d| (d.deployment, d.epoch))
            .collect();
        let mut eligible_heads: Vec<ClientId> = Vec::new();
        for (dep, epoch) in targets {
            for cid in self.reclaim_heads_for_gpu(dep, epoch, location) {
                if !eligible_heads.contains(&cid) {
                    eligible_heads.push(cid);
                }
            }
        }
        if eligible_heads.is_empty() {
            if allow_transfer_ctx {
                self.request_transfer_context_release(location, shortfall);
            }
            return;
        }
        self.step_coordinator(ReclaimStep::NotifyShortfall {
            gpu: location,
            bytes: shortfall,
            eligible_heads,
        });
    }

    /// The current gap of the FIFO head `head_id` on `location` while an unabsorbed `overrun`
    /// stands there: its remaining ledger shortfall, which counts the overrun, and never less
    /// than the overrun itself.
    fn overrun_gap(&self, location: LocationId, head_id: u64, overrun: u64) -> u64 {
        self.reclaim
            .pending
            .get(&head_id)
            .map_or(overrun, |p| {
                p.waiter.remaining_shortfall(self, p.client, location)
            })
            .max(overrun)
    }

    /// Names the current gap of the FIFO head `head_id` on `location` to the epochs the GPU's
    /// standing demands target, while an unabsorbed `overrun` stands there.
    ///
    /// [`ReclaimQueue`] sizes a demand by the largest single request or overrun backing it, and
    /// notifies a target only when that size changes. A head's gap is its ledger shortfall plus
    /// the overrun, so an overrun that appears beside a request that already waits, such as the
    /// context a successor's own transfer session made the Transfer Server create, or that takes
    /// the bytes a predecessor just released, leaves the demand's size unchanged while the gap
    /// grew: without this notice no command would ask for the difference, and the head would
    /// wait for a release nobody was told to make. The notice is deduplicated against the pass a
    /// target already runs for at least these bytes ([`Coordinator::should_notify_reclaim`]).
    fn renotify_overrun_gap(&mut self, location: LocationId, head_id: u64, overrun: u64) {
        let Some(allow_transfer_ctx) = self
            .reclaim
            .pending
            .get(&head_id)
            .map(|p| !p.waiter.is_transfer_server())
        else {
            return;
        };
        let gap = self.overrun_gap(location, head_id, overrun);
        self.renotify_remaining_shortfall(location, gap, allow_transfer_ctx);
    }

    /// Resolves any queued transient Transfer Server `StorageTag::Staging` waiter on `location`
    /// whose physical shortfall is `0` behind a blocked FIFO head (`window_holder == None` and
    /// `overrun == 0`), advancing [`ReclaimQueue`] strictly through
    /// `ReclaimInput::Resolve { id, granted: true }`.
    ///
    /// Returns `true` if at least one staging waiter was resolved so the caller should re-run
    /// its resolution pass.
    fn try_resolve_ready_transfer_staging(&mut self, location: LocationId, skip_id: u64) -> bool {
        let candidates: Vec<u64> = self
            .reclaim
            .queue
            .pending_on(location)
            .into_iter()
            .filter(|&id| id != skip_id)
            .collect();
        let mut progressed = false;
        for staging_id in candidates {
            let ready = self.reclaim.pending.get(&staging_id).is_some_and(|p| {
                p.waiter
                    .is_ready_transient_transfer_staging(self, p.client, location)
            });
            if !ready {
                continue;
            }
            let Some(payload) = self.reclaim.pending.remove(&staging_id) else {
                continue;
            };
            match payload
                .waiter
                .try_complete(self, payload.client, payload.request_id)
            {
                WaiterOutcome::Replied(cid) => {
                    if self.transfer_staging_bytes_on(location) > 0
                        && self.reclaim.queue.is_transfer_reclaim_in_flight(location)
                    {
                        self.step_coordinator(ReclaimStep::ClearTransferReclaim { gpu: location });
                    }
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: staging_id,
                        granted: true,
                    });
                    self.serve_queue(cid);
                    progressed = true;
                }
                WaiterOutcome::RetryLater { .. } => {
                    self.reclaim.pending.insert(staging_id, payload);
                }
                WaiterOutcome::HandedOff | WaiterOutcome::GroupAborted => {
                    unreachable!("transient transfer staging waiter is always Waiter::Quota")
                }
            }
        }
        progressed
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
            let overrun = self.reclaim.overrun_on(location);
            if overrun > 0 {
                if matches!(
                    self.reclaim.pending.get(&head_id).map(|p| &p.waiter),
                    Some(Waiter::Reclaim { .. })
                ) {
                    let Some(payload) = self.reclaim.pending.remove(&head_id) else {
                        continue;
                    };
                    match payload
                        .waiter
                        .try_complete(self, payload.client, payload.request_id)
                    {
                        WaiterOutcome::Replied(cid) => {
                            self.step_reclaim(ReclaimInput::Resolve {
                                id: head_id,
                                granted: true,
                            });
                            self.serve_queue(cid);
                            continue;
                        }
                        WaiterOutcome::RetryLater { .. } => {
                            self.reclaim.pending.insert(head_id, payload);
                        }
                        WaiterOutcome::HandedOff | WaiterOutcome::GroupAborted => {
                            unreachable!("Waiter::Reclaim only returns Replied or RetryLater")
                        }
                    }
                    if self.reclaim.queue.pending_bytes(head_id) != Some(0) {
                        if !self.can_wait_for_active_transfer_context(location, head_id, overrun) {
                            self.step_reclaim(ReclaimInput::Resolve {
                                id: head_id,
                                granted: false,
                            });
                            if !self.reclaim.pending.contains_key(&head_id) {
                                continue;
                            }
                        }
                        self.renotify_overrun_gap(location, head_id, overrun);
                    }
                    return;
                }
                if self.reclaim.queue.pending_bytes(head_id) == Some(0) {
                    if self.promote_head_if_needed(location, head_id) {
                        continue;
                    }
                } else {
                    let needed = self.overrun_gap(location, head_id, overrun);
                    if !self.can_wait_for_active_transfer_context(location, head_id, needed) {
                        self.step_reclaim(ReclaimInput::Resolve {
                            id: head_id,
                            granted: false,
                        });
                        if !self.reclaim.pending.contains_key(&head_id) {
                            continue;
                        }
                    }
                    self.renotify_overrun_gap(location, head_id, overrun);
                }
                return;
            }
            let operation_primary = match self.reclaim.pending.get(&head_id) {
                None => {
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: head_id,
                        granted: true,
                    });
                    continue;
                }
                Some(payload) => match payload.waiter {
                    Waiter::Operation { .. } => Some(head_id),
                    Waiter::Sibling { primary, .. } => Some(primary),
                    _ => None,
                },
            };
            let outcome = if let Some(primary_id) = operation_primary {
                self.try_complete_operation(primary_id, location, head_id)
            } else {
                let Some(payload) = self.reclaim.pending.remove(&head_id) else {
                    continue;
                };
                let out = payload
                    .waiter
                    .try_complete(self, payload.client, payload.request_id);
                if matches!(out, WaiterOutcome::RetryLater { .. }) {
                    self.reclaim.pending.insert(head_id, payload);
                }
                out
            };
            match outcome {
                WaiterOutcome::Replied(cid) => {
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: head_id,
                        granted: true,
                    });
                    self.serve_queue(cid);
                }
                WaiterOutcome::HandedOff => {
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: head_id,
                        granted: true,
                    });
                }
                WaiterOutcome::GroupAborted => {
                    continue;
                }
                WaiterOutcome::RetryLater { quota_refused } => {
                    let was_zero = self.reclaim.queue.pending_bytes(head_id) == Some(0);
                    if quota_refused && was_zero && self.promote_head_if_needed(location, head_id) {
                        continue;
                    }
                    let remaining = if quota_refused {
                        self.reclaim
                            .pending
                            .get(&head_id)
                            .map(|payload| {
                                payload
                                    .waiter
                                    .remaining_shortfall(self, payload.client, location)
                            })
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if quota_refused
                        && !was_zero
                        && remaining > 0
                        && !self.can_wait_for_active_transfer_context(location, head_id, remaining)
                    {
                        // If all targets of this reclaiming waiter were exhausted or left the GPU
                        // via `TargetReleased`/`EpochRetired`, settle/refuse it immediately
                        // instead of waiting on a wall-clock deadline.
                        self.step_reclaim(ReclaimInput::Resolve {
                            id: head_id,
                            granted: false,
                        });
                        if !self.reclaim.pending.contains_key(&head_id) {
                            continue;
                        }
                    }
                    if remaining > 0 {
                        let allow_transfer_ctx = self
                            .reclaim
                            .pending
                            .get(&head_id)
                            .is_none_or(|p| !p.waiter.is_transfer_server());
                        self.renotify_remaining_shortfall(location, remaining, allow_transfer_ctx);
                    }
                    if self.try_resolve_ready_transfer_staging(location, head_id) {
                        continue;
                    }
                    return;
                }
            }
        }
    }
}

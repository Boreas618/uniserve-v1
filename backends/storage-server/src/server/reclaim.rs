//! Non-blocking per-GPU reclaim coordination, FIFO pending admission queue, and exclusive
//! per-GPU device measurement windows for the Storage Server.
//!
//! All state transitions for windows, pending entries, and standing reclaim demands are driven by
//! the Verus-verified [`ReclaimQueue`] state machine (`hlse_core::device_storage::ReclaimQueue`).
//! The main server loop never blocks: a request that hits `QuotaExceeded` / `DeviceExceeded` when
//! reclaimable engine epochs hold memory on the GPU (or while another process holds the GPU's
//! device window) is held via [`Handling::Held`] and retried in FIFO order as memory frees or the
//! window exits, bounded by a monotonic [`Timer`] and explicit [`Request::ExpirePending`].
//!
//! When a driver operation inside a device measurement window succeeds physically past a
//! deployment's soft quota limit or the startup device room, the server books up to the exact
//! available headroom inside [`DeviceStorage`] (preserving `QuotaBound` and `DeviceBound`
//! unweakened) and records the exact positive residual in [`Coordinator::overruns`], including it
//! in every [`Quota`] listing, blocking guarded raises on that GPU, triggering reclaim, and
//! absorbing the residual into [`DeviceStorage`] as soon as space frees.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd};
use std::time::{Duration, Instant};

use ::storage::protocol::{ErrorKind, Event, Item, Location, Response, Role, Segment, Usage};
use hlse_core::device_storage::{
    DeploymentId, Done, ItemId, LocationId, ReclaimInput, ReclaimOutput, ReclaimQueue,
    ReclaimRefusal, Refusal, WindowOwner,
};
use hlse_core::machine::Machine as _;

use super::ledger::{Answer, GPUS, Input, item_id, refused};
use super::tensors::Reserver;
use super::{ClientId, Handling, Server};
use crate::control::{invalid, resource};
use crate::timer::Timer;

/// Default deadline for a pending admission or reclaim request before it expires and lifts its
/// standing reclaim demands.
const DEFAULT_PENDING_DEADLINE: Duration = Duration::from_secs(30);

/// What a held pending request in [`ReclaimQueue`] is waiting to perform.
pub(super) enum PendingKind {
    Allocate {
        location: LocationId,
        gpu: [u8; 16],
        bytes: u64,
        segment: Option<Segment>,
    },
    Quota {
        reserver: Reserver,
        gpu: [u8; 16],
        location: LocationId,
        total: u64,
        limit: Option<u64>,
        items: Vec<(Item, u64)>,
    },
    RequestReclaim {
        gpu: [u8; 16],
        location: LocationId,
        bytes: u64,
        baseline: u64,
    },
}

/// Payload held beside a [`ReclaimQueue`] pending entry while its client is [`Handling::Held`].
struct PendingEntry {
    client: ClientId,
    request_id: u64,
    deadline: Instant,
    kind: PendingKind,
}

/// Canonical map key for a [`WindowOwner`]: `Some(proc_id)` for a worker, `None` for the
/// Transfer Server.
pub(super) fn owner_key(owner: WindowOwner) -> Option<ClientId> {
    match owner {
        WindowOwner::Proc(id) => Some(id),
        WindowOwner::TransferServer => None,
    }
}

/// Server-side owner of [`ReclaimQueue`], pending payloads, waiting window entries, exact
/// physical overruns, and the monotonic deadline timer.
pub(super) struct Coordinator {
    queue: ReclaimQueue,
    next_req: u64,
    pending: BTreeMap<u64, PendingEntry>,
    /// Exact driver-measured overrun bytes (positive residual above soft `limit` or startup
    /// `device_room`) awaiting reclaim so they can be absorbed into `DeviceStorage`.
    overruns: BTreeMap<(Option<ClientId>, LocationId, ItemId), u64>,
    /// `(deployment, epoch)` pairs that currently have or previously had a connected engine head
    /// or open session (cleared when the epoch is retired). Only these epochs can receive
    /// `Event::Reclaim` and offload/withdraw KV cache segments.
    engine_epochs: BTreeSet<(DeploymentId, u64)>,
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
            overruns: BTreeMap::new(),
            engine_epochs: BTreeSet::new(),
            freed_gpus: BTreeSet::new(),
            timer: Timer::new()?,
            pending_deadline: DEFAULT_PENDING_DEADLINE,
        })
    }

    pub(super) fn note_freed_gpu(&mut self, location: LocationId) {
        self.freed_gpus.insert(location);
    }

    pub(super) fn timer(&self) -> Option<BorrowedFd<'_>> {
        (!self.pending.is_empty()).then(|| self.timer.as_fd())
    }

    pub(super) fn is_quiescent(&self) -> bool {
        self.pending.is_empty()
            && self.queue.pending_len() == 0
            && !(0..GPUS).any(|g| self.queue.window_holder(g).is_some())
    }

    pub(super) fn overruns(&self) -> &BTreeMap<(Option<ClientId>, LocationId, ItemId), u64> {
        &self.overruns
    }

    pub(super) fn clear_overrun(
        &mut self,
        owner: Option<ClientId>,
        location: LocationId,
        item: ItemId,
    ) {
        self.overruns.remove(&(owner, location, item));
    }

    pub(super) fn overrun_on(&self, location: LocationId) -> u64 {
        self.overruns
            .iter()
            .filter(|&(&(_, loc, _), _)| loc == location)
            .map(|(_, &bytes)| bytes)
            .sum()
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
        if is_engine_head {
            self.engine_epochs.insert((deployment, epoch));
        }
        self.queue.take(ReclaimInput::ProcConnected {
            proc_id,
            deployment,
            epoch,
        });
        while self.queue.next().is_some() {}
    }

    /// Overrides the pending deadline (for deterministic integration tests).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(super) fn set_pending_deadline(&mut self, deadline: Duration) {
        self.pending_deadline = deadline;
    }
}

impl Server {
    /// Registers a connected worker or engine head (`epoch > 0`) with [`ReclaimQueue`].
    /// If `is_engine_head` is true, records `(deployment, epoch)` as reclaimable and immediately
    /// delivers any standing [`Event::Reclaim`] demand (covering dead/restarting predecessors).
    pub(super) fn reclaim_proc_connected(
        &mut self,
        proc_id: ClientId,
        deployment: DeploymentId,
        epoch: u64,
        is_engine_head: bool,
    ) {
        if is_engine_head {
            self.reclaim.engine_epochs.insert((deployment, epoch));
        }
        self.step_reclaim(ReclaimInput::ProcConnected {
            proc_id,
            deployment,
            epoch,
        });
    }

    /// Cleans up any device windows, pending entries, or overruns owned by disconnected client
    /// `proc_id`, promoting the next window waiter and lifting orphaned reclaim demands.
    pub(super) fn reclaim_client_gone(&mut self, proc_id: ClientId) {
        let key = Some(proc_id);
        let overrun_gpus: BTreeSet<LocationId> = self
            .reclaim
            .overruns
            .keys()
            .filter(|&&(w_owner, _, _)| w_owner == key)
            .map(|&(_, loc, _)| loc)
            .collect();
        self.reclaim
            .overruns
            .retain(|&(w_owner, _, _), _| w_owner != key);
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
        let key: Option<ClientId> = None;
        let overrun_gpus: BTreeSet<LocationId> = self
            .reclaim
            .overruns
            .keys()
            .filter(|&&(w_owner, _, _)| w_owner == key)
            .map(|&(_, loc, _)| loc)
            .collect();
        self.reclaim
            .overruns
            .retain(|&(w_owner, _, _), _| w_owner != key);
        self.reclaim.pending.retain(|_, entry| {
            !matches!(
                entry.kind,
                PendingKind::Quota {
                    reserver: Reserver::Transfer,
                    ..
                }
            )
        });
        self.reclaim.arm_timer();
        self.step_reclaim(ReclaimInput::TransferServerGone);
        for loc in overrun_gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Forgets retired `(deployment, epoch)` from the reclaimable engine-epoch set.
    pub(super) fn reclaim_epoch_retired(&mut self, deployment: DeploymentId, epoch: u64) {
        self.reclaim.engine_epochs.remove(&(deployment, epoch));
    }

    /// Called whenever storage or reservations are freed on `location`: absorbs any driver
    /// overruns into [`DeviceStorage`] first, then wakes FIFO pending requests on `location`.
    pub(super) fn on_gpu_space_freed(&mut self, location: LocationId) {
        self.absorb_overruns(location);
        if !self.reclaim.queue.pending_on(location).is_empty() {
            // Re-evaluate FIFO pending requests on `location` directly (plus clear any exhausted
            // flag on targets that freed storage via `TargetReleased` when applicable).
            let targets: Vec<(DeploymentId, u64)> = self
                .reclaim
                .queue
                .demands()
                .iter()
                .filter(|d| d.gpu == location)
                .map(|d| (d.deployment, d.epoch))
                .collect();
            for (dep, epoch) in targets {
                self.step_reclaim(ReclaimInput::TargetReleased {
                    gpu: location,
                    deployment: dep,
                    epoch,
                });
            }
            self.try_resolve_pending(location);
        }
    }

    /// Called on every GPU that has pending entries or overruns after an operation that may have
    /// freed device memory across multiple GPUs (e.g. `Claim { retire }`, `KeepWeights`,
    /// `Unclaim`, `Retain`, worker exit).
    pub(super) fn on_any_gpu_space_freed(&mut self) {
        let mut gpus: BTreeSet<LocationId> = std::mem::take(&mut self.reclaim.freed_gpus);
        for &(_, loc, _) in self.reclaim.overruns.keys() {
            gpus.insert(loc);
        }
        for entry in self.reclaim.pending.values() {
            let loc = match &entry.kind {
                PendingKind::Allocate { location, .. }
                | PendingKind::Quota { location, .. }
                | PendingKind::RequestReclaim { location, .. } => *location,
            };
            gpus.insert(loc);
        }
        for loc in gpus {
            self.on_gpu_space_freed(loc);
        }
    }

    /// Drains any GPUs recorded by [`Coordinator::note_freed_gpu`] safely outside `DeviceStorage::take`.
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

    /// Handles [`Request::WindowEnd`]: settles the exact driver-measured `bytes` for `item`
    /// unconditionally (recording any residual past soft quota or startup room in `overruns`),
    /// exits the GPU's device window, promotes the next window waiter, and retries pending entries.
    pub(super) fn window_end(
        &mut self,
        id: ClientId,
        owner: WindowOwner,
        gpu: [u8; 16],
        total: u64,
        item: Item,
        bytes: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let allowed = match owner {
            WindowOwner::Proc(_) => matches!(
                item,
                Item::GraphPool | Item::Process | Item::Staging | Item::Shadow | Item::Private
            ),
            WindowOwner::TransferServer => {
                matches!(item, Item::Staging | Item::TransferContext)
            }
        };
        if !allowed {
            return Err(invalid(&format!(
                "window_end does not accept item {}",
                item.name()
            )));
        }
        let Some(iid) = item_id(item) else {
            return Err(invalid(&format!(
                "item {} is not process-reserved",
                item.name()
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
            self.reclaim
                .overruns
                .insert((owner_key(owner), location, iid), overrun);
            // Notify reclaimable engine epochs on `gpu` immediately so the overrun is absorbed.
            self.trigger_overrun_reclaim(location, gpu, owner, overrun);
        } else {
            self.reclaim
                .overruns
                .remove(&(owner_key(owner), location, iid));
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

    /// Handles [`Request::Reclaimed`]: records an engine head's progress or exhaustion on `gpu`
    /// and immediately retries pending entries (or fails any pending entry whose targets are all
    /// exhausted).
    pub(super) fn reclaimed(
        &mut self,
        proc_id: ClientId,
        gpu: [u8; 16],
        exhausted: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        let location = self.names.location_id(Location::Device { gpu })?;
        self.absorb_overruns(location);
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
        self.enqueue_pending(
            (id, request_id),
            owner,
            caller_dep_epoch,
            location,
            targets,
            bytes,
            PendingKind::RequestReclaim {
                gpu,
                location,
                bytes,
                baseline,
            },
        );
        Ok(Handling::Held)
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

    /// Attempts to enqueue a refused or window-blocked [`PendingKind::Allocate`] or
    /// [`PendingKind::Quota`] into [`ReclaimQueue`]. Returns `Some(Handling::Held)` if enqueued,
    /// or `None` if there is neither an active window to wait for nor any reclaimable engine
    /// epoch holding memory on `location` (so the caller should be refused immediately).
    pub(super) fn try_enqueue_admission(
        &mut self,
        (id, request_id): (ClientId, u64),
        owner: WindowOwner,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        location: LocationId,
        (add_bytes, in_quota): (u64, bool),
        kind: PendingKind,
    ) -> Option<Handling> {
        let window_busy = matches!(
            self.reclaim.queue.window_holder(location),
            Some(holder) if holder != owner
        );
        let targets = self.reclaim_targets(location, caller_dep_epoch, false);
        let pending_ahead = !self.reclaim.queue.pending_on(location).is_empty();
        if targets.is_empty() && !window_busy && !pending_ahead {
            return None;
        }
        let shortfall = self.compute_shortfall(caller_dep_epoch, location, add_bytes, in_quota);
        self.enqueue_pending(
            (id, request_id),
            owner,
            caller_dep_epoch,
            location,
            targets,
            shortfall,
            kind,
        );
        Some(Handling::Held)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_pending(
        &mut self,
        (client, request_id): (ClientId, u64),
        requester: WindowOwner,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        gpu: LocationId,
        targets: Vec<(DeploymentId, u64)>,
        bytes: u64,
        kind: PendingKind,
    ) {
        let id = self.reclaim.next_req;
        self.reclaim.next_req += 1;
        let deadline = Instant::now() + self.reclaim.pending_deadline;
        self.reclaim.pending.insert(
            id,
            PendingEntry {
                client,
                request_id,
                deadline,
                kind,
            },
        );
        self.reclaim.arm_timer();
        self.step_reclaim(ReclaimInput::Enqueue {
            id,
            requester,
            gpu,
            deployment: caller_dep_epoch.map(|(d, _)| d),
            epoch: caller_dep_epoch.map(|(_, e)| e),
            bytes,
            targets,
        });
    }

    /// Returns reclaimable `(deployment, epoch)` holders on `location`:
    /// - excludes `caller_dep_epoch` first;
    /// - if `allow_self_fallback` is true and no other epoch holds reclaimable memory (single-epoch
    ///   OOM recovery), falls back to `caller_dep_epoch` if it is an engine epoch.
    fn reclaim_targets(
        &self,
        location: LocationId,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        allow_self_fallback: bool,
    ) -> Vec<(DeploymentId, u64)> {
        let holders = self.ledger.gpu_epoch_holders(location);
        let mut targets: Vec<(DeploymentId, u64)> = holders
            .iter()
            .copied()
            .filter(|pair| {
                self.reclaim.engine_epochs.contains(pair) && Some(*pair) != caller_dep_epoch
            })
            .collect();
        if targets.is_empty() && allow_self_fallback {
            if let Some(pair) = caller_dep_epoch
                && self.reclaim.engine_epochs.contains(&pair)
            {
                targets.push(pair);
            } else {
                targets = holders
                    .into_iter()
                    .filter(|pair| self.reclaim.engine_epochs.contains(pair))
                    .collect();
            }
        }
        targets
    }

    /// Exact shortfall for a guarded raise on `location` (never estimated: exact deficit against
    /// calibrated device room and deployment quota limit plus any unabsorbed overrun).
    fn compute_shortfall(
        &self,
        caller_dep_epoch: Option<(DeploymentId, u64)>,
        location: LocationId,
        add_bytes: u64,
        in_quota: bool,
    ) -> u64 {
        let overrun = self.reclaim.overrun_on(location);
        let core_deficit = match caller_dep_epoch {
            Some((dep, _)) => self
                .ledger
                .shortfall(Some(dep), location, add_bytes, in_quota),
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
    /// `DeviceStorage` while `overrun` stays tracked in `self.reclaim.overruns`.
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

    /// Absorbs any recorded overruns on `location` back into [`DeviceStorage`] as space frees.
    fn absorb_overruns(&mut self, location: LocationId) {
        let keys: Vec<(Option<ClientId>, LocationId, ItemId)> = self
            .reclaim
            .overruns
            .keys()
            .copied()
            .filter(|&(_, loc, _)| loc == location)
            .collect();
        for (okey, loc, item) in keys {
            let Some(&overrun) = self.reclaim.overruns.get(&(okey, loc, item)) else {
                continue;
            };
            let owner = match okey {
                Some(pid) => WindowOwner::Proc(pid),
                None => WindowOwner::TransferServer,
            };
            let current = self.current_booked(owner, loc, item);
            let target = current.saturating_add(overrun);
            match self.settle_measured_item(owner, loc, item, target) {
                Ok(0) => {
                    self.reclaim.overruns.remove(&(okey, loc, item));
                }
                Ok(remaining) => {
                    self.reclaim.overruns.insert((okey, loc, item), remaining);
                }
                Err(_) => {
                    self.reclaim.overruns.remove(&(okey, loc, item));
                }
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
        let mut avail = self.ledger.device(location).room.map_or(u64::MAX, |room| {
            room.saturating_sub(self.ledger.device(location).usage().unwrap_or(u64::MAX))
        });
        let in_quota = item != 4;
        if in_quota {
            match owner {
                WindowOwner::Proc(proc_id) => {
                    if let Some((_, proc_state)) =
                        self.ledger.list_procs().find(|(id, _)| *id == proc_id)
                    {
                        let q = self.ledger.quota(proc_state.identity.deployment, location);
                        if let Some(limit) = q.limit {
                            avail = avail.min(limit.saturating_sub(q.usage().unwrap_or(u64::MAX)));
                        }
                    }
                }
                WindowOwner::TransferServer => {
                    for ((dep, loc, _), _) in self.ledger.list_limits() {
                        if *loc == location {
                            let q = self.ledger.quota(*dep, location);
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

    /// Sends an immediate [`Event::Reclaim`] to connected engine heads on `gpu` when a driver op
    /// leaves an overrun above soft quota or calibrated device room.
    fn trigger_overrun_reclaim(
        &mut self,
        location: LocationId,
        gpu: [u8; 16],
        owner: WindowOwner,
        overrun: u64,
    ) {
        let caller = match owner {
            WindowOwner::Proc(proc_id) => self.proc_dep_epoch(proc_id),
            WindowOwner::TransferServer => None,
        };
        let targets = self.reclaim_targets(location, caller, true);
        for (dep, epoch) in targets {
            for cid in self.connected_engine_heads(dep, epoch) {
                self.events.push((
                    cid,
                    Event::Reclaim {
                        gpu,
                        bytes: overrun,
                    },
                    Vec::new(),
                ));
            }
        }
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

    /// Whether `proc_id` is a connected engine head (`Role::Head` with `epoch > 0` and version
    /// `>= 51`) that consumes [`Event::Reclaim`] / [`Event::LiftReclaim`].
    fn is_reclaim_listener(&self, proc_id: ClientId) -> bool {
        self.clients.get(&proc_id).is_some_and(|client| {
            client.version >= 51
                && matches!(client.role, Some(Role::Head { epoch, .. }) if epoch > 0)
        })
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
                        && self.is_reclaim_listener(proc_id)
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
                        for cid in self.connected_engine_heads(deployment, epoch) {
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
                        if let Some(client) = self.clients.get_mut(&client_id) {
                            client.held = false;
                        }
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
    /// [`ReclaimQueue`] (`Exhausted`, `Expired`, `NoTarget`, `CallerGone`).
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
        let client = entry.client;
        let request_id = entry.request_id;
        let reply = match &entry.kind {
            PendingKind::Allocate {
                location, bytes, ..
            } => {
                let what = format!("allocating {bytes} bytes of storage ({reason_str})");
                let (kind, message) = self.device_refusal(*location, &what);
                Response::Error { kind, message }
            }
            PendingKind::Quota { location, gpu, .. } => {
                let what = format!(
                    "reserving on GPU {} ({reason_str})",
                    ::storage::protocol::gpu_name(gpu)
                );
                let (kind, message) = self.device_refusal(*location, &what);
                Response::Error { kind, message }
            }
            PendingKind::RequestReclaim {
                location, baseline, ..
            } => {
                let freed = baseline.saturating_sub(self.device_total_usage(*location));
                Response::ReclaimSettled { freed }
            }
        };
        if let Some(c) = self.clients.get_mut(&client) {
            c.held = false;
        }
        self.respond(client, request_id, reply, &[]);
        self.serve_queue(client);
    }

    /// Attempts to resolve pending entries on `location` in strict FIFO order while no device
    /// window is held on `location` and no overrun remains.
    fn try_resolve_pending(&mut self, location: LocationId) {
        loop {
            if self.reclaim.queue.window_holder(location).is_some()
                || self.reclaim.overrun_on(location) > 0
            {
                return;
            }
            let queued = self.reclaim.queue.pending_on(location);
            let Some(&head_id) = queued.first() else {
                return;
            };
            let Some(entry) = self.reclaim.pending.remove(&head_id) else {
                self.step_reclaim(ReclaimInput::Resolve {
                    id: head_id,
                    granted: true,
                });
                continue;
            };
            match self.try_complete_pending_entry(entry) {
                PendingAttempt::Done(resolved_client) => {
                    self.reclaim.arm_timer();
                    self.step_reclaim(ReclaimInput::Resolve {
                        id: head_id,
                        granted: true,
                    });
                    if let Some(cid) = resolved_client {
                        self.serve_queue(cid);
                    }
                }
                PendingAttempt::Keep(entry) => {
                    self.reclaim.pending.insert(head_id, entry);
                    self.reclaim.arm_timer();
                    return;
                }
            }
        }
    }

    /// Tries to complete one pending entry without re-enqueuing it.
    fn try_complete_pending_entry(&mut self, entry: PendingEntry) -> PendingAttempt {
        let PendingEntry {
            client,
            request_id,
            deadline,
            kind,
        } = entry;
        match kind {
            PendingKind::Allocate {
                location,
                gpu,
                bytes,
                segment,
            } => {
                match self.try_allocate_immediate(
                    (client, request_id),
                    Location::Device { gpu },
                    bytes,
                    segment,
                ) {
                    Ok(Handling::Held) => PendingAttempt::Done(None),
                    Ok(Handling::Response(reply, attachments)) => {
                        if let Some(c) = self.clients.get_mut(&client) {
                            c.held = false;
                        }
                        self.respond(client, request_id, reply, &attachments);
                        PendingAttempt::Done(Some(client))
                    }
                    Ok(Handling::Wait) => PendingAttempt::Keep(PendingEntry {
                        client,
                        request_id,
                        deadline,
                        kind: PendingKind::Allocate {
                            location,
                            gpu,
                            bytes,
                            segment,
                        },
                    }),
                    Err((ErrorKind::Quota, _)) => PendingAttempt::Keep(PendingEntry {
                        client,
                        request_id,
                        deadline,
                        kind: PendingKind::Allocate {
                            location,
                            gpu,
                            bytes,
                            segment,
                        },
                    }),
                    Err((kind, message)) => {
                        if let Some(c) = self.clients.get_mut(&client) {
                            c.held = false;
                        }
                        self.respond(client, request_id, Response::Error { kind, message }, &[]);
                        PendingAttempt::Done(Some(client))
                    }
                    Ok(_) => PendingAttempt::Done(Some(client)),
                }
            }
            PendingKind::Quota {
                reserver,
                gpu,
                location,
                total,
                limit,
                items,
            } => match self.try_reserve_immediate(
                client,
                reserver.clone(),
                gpu,
                (total, limit),
                &items,
            ) {
                Ok(Handling::Response(reply, attachments)) => {
                    if let Some(c) = self.clients.get_mut(&client) {
                        c.held = false;
                    }
                    self.respond(client, request_id, reply, &attachments);
                    PendingAttempt::Done(Some(client))
                }
                Err((ErrorKind::Quota, _)) => PendingAttempt::Keep(PendingEntry {
                    client,
                    request_id,
                    deadline,
                    kind: PendingKind::Quota {
                        reserver,
                        gpu,
                        location,
                        total,
                        limit,
                        items,
                    },
                }),
                Err((kind, message)) => {
                    if let Some(c) = self.clients.get_mut(&client) {
                        c.held = false;
                    }
                    self.respond(client, request_id, Response::Error { kind, message }, &[]);
                    PendingAttempt::Done(Some(client))
                }
                Ok(_) => PendingAttempt::Done(Some(client)),
            },
            PendingKind::RequestReclaim {
                gpu,
                location,
                bytes,
                baseline,
            } => {
                let current = self.device_total_usage(location);
                let freed = baseline.saturating_sub(current);
                if freed >= bytes {
                    if let Some(c) = self.clients.get_mut(&client) {
                        c.held = false;
                    }
                    self.respond(client, request_id, Response::ReclaimSettled { freed }, &[]);
                    PendingAttempt::Done(Some(client))
                } else {
                    PendingAttempt::Keep(PendingEntry {
                        client,
                        request_id,
                        deadline,
                        kind: PendingKind::RequestReclaim {
                            gpu,
                            location,
                            bytes,
                            baseline,
                        },
                    })
                }
            }
        }
    }
}

/// Outcome of re-evaluating the FIFO head pending entry.
enum PendingAttempt {
    Done(Option<ClientId>),
    Keep(PendingEntry),
}

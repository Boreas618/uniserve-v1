//! Sanitizer replay execution, async page-locked DMA readback, teacher-forcing, output projection
//! for matched-sample self-calibration and cross-epoch row-prefix comparisons, and the
//! self-calibration tally over every calibrated batch and bisection.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail};
use half::{bf16, f16};
use platform::driver_gate::GroupMode;
use platform::{Background, DeviceId, PinnedBuffer, Stream};
use serde::{Deserialize, Serialize};
use tensor::{DType, Tensor};

use crate::process::control::collective_lease::{CollectiveLeaseHolder, StepLeaseGuard};
use crate::process::control::host::{
    CancelSignal, current_collective_lease, current_host_name, current_sanitizer_slots,
    overlapping_serving_routes,
};
use crate::process::control::sanitizer_slot::{
    SanitizerSlotAction, SanitizerSlotRegistry, SlotWaitOutcome, StepHold,
};
use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::step;
use crate::storage::allocation::Storage;
use crate::storage::pool::{KvStorage, PageTable};
use storage::runtime::GroupId;

use super::super::group::Peers;
use super::super::numeric_gate::{
    CalibrationBaseline, GateMetrics, GateTally, Verdict, evaluate_gate,
};
use super::super::poison::{POISON_WORD, PoisonLayout, PoisonTampering, verify_poison_slice};
use super::super::progress::Watch;
use super::super::replay::{
    CalibratedPlan, ReplayBatch, ReplayPlan, ReplayShape, ReplayStep, RowPlace, StepOutputs,
    SuiteOutputs,
};
use super::candidate::Candidate;
use super::rank::{GoldenRank, PinnedReadback, reset_region, spawn_rank};

pub(super) type RankSuiteResult = (Option<SuiteOutputs>, Option<PoisonTampering>);

/// Immutable parameters describing one replay suite pass across all sanitizer ranks.
#[derive(Clone, Copy)]
pub(super) struct ReplayRun {
    pub(super) phase: &'static str,
    pub(super) verify_poison: bool,
    /// Configured maximum GPU duty-cycle fraction while overlapping live serving.
    pub(super) gpu_budget_fraction: f64,
}

/// Maximum Phase-1 retry attempts when live serving topology changes between snapshot and commit.
const MAX_SLOT_RETRIES: usize = 64;

#[derive(Serialize, Deserialize)]
struct HostOverlapReport {
    has_slots: bool,
    overlapping_gpus: usize,
    peer_driven_groups: Vec<(String, u64, u64, u8)>,
    /// The serving epochs whose scheduler node this host is.
    scheduler_epochs: Vec<(String, u64, u64)>,
    /// This host's name among the session's hosts (`SanitizerSlotRegistry::identity`).
    host: u64,
    /// Canonical `(host_name, device_id)` pairs of every local sanitizer rank on this host.
    local_gpus: Vec<(String, u32)>,
}

/// One overlapping serving epoch whose scheduler node takes no part in the sanitizer session:
/// the session's host that asks that scheduler node for the slot over the epoch's peer link, and
/// the groups to ask it across, which are those of every host of the session.
#[derive(Serialize, Deserialize)]
struct PeerAsk {
    epoch: (String, u64, u64),
    host: u64,
    groups: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
struct ClusterOverlapPlan {
    total_overlap_gpus: usize,
    all_peer_groups: Vec<(String, u64, u64, u8)>,
    /// A serving epoch whose scheduler node is a host of this sanitizer session has that host
    /// enqueue the slot across the epoch's peer-driven groups. Every other overlapping
    /// peer-driven epoch is listed here, with the one host that asks its scheduler node.
    asks: Vec<PeerAsk>,
    token: u64,
    /// Sorted, deduplicated `(host_name, device_id)` union of all sanitizer ranks cluster-wide.
    all_gpus: Vec<(String, u32)>,
}

/// The asks of a step ([`PeerAsk`]): for each peer-driven epoch none of `parts` is the scheduler
/// node of, the lowest-named host that overlaps it asks, across the groups every host overlaps.
fn peer_asks(parts: &[HostOverlapReport]) -> Vec<PeerAsk> {
    let mut asks: BTreeMap<(String, u64, u64), (u64, BTreeSet<u8>)> = BTreeMap::new();
    for part in parts {
        for (deployment, epoch, engine, group) in &part.peer_driven_groups {
            let key = (deployment.clone(), *epoch, *engine);
            if parts
                .iter()
                .any(|part| part.scheduler_epochs.contains(&key))
            {
                continue;
            }
            let (host, groups) = asks.entry(key).or_insert((part.host, BTreeSet::new()));
            *host = (*host).min(part.host);
            groups.insert(*group);
        }
    }
    asks.into_iter()
        .map(|(epoch, (host, groups))| PeerAsk {
            epoch,
            host,
            groups: groups.into_iter().collect(),
        })
        .collect()
}

/// Collective lease held across all local and remote ranks of a `HostDispatchOutcome::Direct`
/// multi-GPU sanitizer step (e.g., cross-binary separate-process upgrades where `plan.token == 0`).
struct DirectStepLease {
    remaining: Mutex<usize>,
    guard: Mutex<Option<StepLeaseGuard>>,
}

impl DirectStepLease {
    fn new(local_ranks: usize, guard: Option<StepLeaseGuard>) -> Arc<Self> {
        Arc::new(Self {
            remaining: Mutex::new(local_ranks),
            guard: Mutex::new(guard),
        })
    }

    fn finish_rank(&self, peers: &Peers) {
        let last = {
            let mut rem = service::lock(&self.remaining);
            *rem = rem.saturating_sub(1);
            *rem == 0
        };
        if last {
            if peers.spans_hosts() {
                let _ = peers.agree(true, |_| true);
            }
            let _ = service::lock(&self.guard).take();
        }
    }
}

/// How one sanitizer GPU step is launched, decided once for all ranks of every host.
enum HostDispatchOutcome {
    /// No live serving route shares a GPU with the sanitizer on any host (e.g., an epoch target
    /// placed on non-overlapping GPUs or post-commit mid-switch handoff): no serving step exists
    /// to order the step against, so each rank launches on its own thread under the step's
    /// host-shared hold (and cluster-wide collective lease when `all_gpus.len() >= 2`).
    Direct {
        actions: Vec<Option<SanitizerSlotAction>>,
        hold: Option<Arc<StepHold>>,
        lease: Option<Arc<DirectStepLease>>,
    },
    /// A live serving route shares at least one GPU with the sanitizer: the step is committed
    /// under `token` and every overlapping serving worker launches it in its place between two
    /// serving batches, fenced on the device by `Job::SanitizerSlot`.
    Slot {
        slots: Arc<SanitizerSlotRegistry>,
        token: u64,
    },
}

struct StepSyncState {
    round: u64,
    arrived: usize,
    in_host_dispatch: bool,
    remaining_waiters: usize,
    staged: Vec<(DeviceId, SanitizerSlotAction)>,
    dispatched: Option<HostDispatchOutcome>,
    aborted: Option<String>,
    /// The committed slot of the step in progress, when every rank of the step is on this host:
    /// a cancellation withdraws it while no serving worker has claimed a launch of it
    /// ([`SanitizerSlotRegistry::withdraw_unclaimed`]), so the ranks waiting for the serving
    /// workers stop waiting. A step that spans hosts is not withdrawn: ranks of it on another
    /// host may have launched, and their collective completes only once every rank launched.
    withdrawable: Option<(Arc<SanitizerSlotRegistry>, u64)>,
}

/// Every meeting the eager steps of a replay over `runners` wait in (`Graphs::meetings`): the
/// meeting of each rank's collective groups and of its expert exchange, each once.
///
/// A replay's eager step launches collectives and exchanges that wait on their device for the
/// same launch of every rank, and the ranks of this process meet on the host before each one
/// (`ops::collective`). A rank whose replay fails does not come to the next meeting, so its
/// failure ends them, and the ranks waiting there fail instead of waiting for it.
fn replay_meetings(
    runners: &[Arc<Mutex<step::ModelRunner>>],
) -> Vec<Arc<ops::collective::Meeting>> {
    let mut meetings: Vec<Arc<ops::collective::Meeting>> = Vec::new();
    for runner in runners {
        let runner = service::lock(runner);
        for meeting in Forward::graphs(&*runner).meetings() {
            if !meetings.iter().any(|held| Arc::ptr_eq(held, &meeting)) {
                meetings.push(meeting);
            }
        }
    }
    meetings
}

/// Local multi-rank rendezvous ensuring all local sanitizer TP/EP ranks dispatch each GPU step
/// atomically — hardware-fenced through the overlapping serving workers via `Job::SanitizerSlot`
/// whenever a live serving route shares a GPU with the sanitizer, whatever the topology (a
/// one-GPU replica included), or directly under one host-shared [`StepHold`] when none does — and
/// aborting in microseconds when [`CancelSignal`] triggers or any sibling rank fails.
///
/// The fence orders the step on the device against the serving steps of the same GPU: the step
/// starts once the serving work issued before it has completed, and serving work issued after it
/// starts once the step has completed, so a sanitizer step and a serving step are never resident
/// on one GPU together.
/// Cached `(gpus, holder)` pair for a sanitizer session's cross-process collective lease.
type CachedSanitizerLease = (Vec<(String, u32)>, Arc<CollectiveLeaseHolder>);

pub(super) struct StepSync {
    ranks: usize,
    cancel: Arc<CancelSignal>,
    gpu_budget_fraction: f64,
    duty_slots: Option<Arc<SanitizerSlotRegistry>>,
    state: Mutex<StepSyncState>,
    cv: Condvar,
    /// Lazily activated cluster-wide collective lease holder for multi-GPU `Direct` sanitizer
    /// steps (e.g. cross-binary separate-process upgrades). Deactivated on `Drop`.
    lease_holder: Mutex<Option<CachedSanitizerLease>>,
}

impl Drop for StepSync {
    fn drop(&mut self) {
        if let Some(slots) = self.duty_slots.take() {
            slots.leave_duty_tracking();
        }
        if let Ok(slot) = self.lease_holder.get_mut()
            && let Some((_, holder)) = slot.take()
        {
            holder.deactivate();
        }
    }
}

/// Aborts a [`StepSync`] if a rank thread exits early without calling [`Self::finish`].
pub(super) struct StepSyncGuard<'a> {
    sync: &'a StepSync,
    reason: &'static str,
    finished: bool,
}

impl<'a> StepSyncGuard<'a> {
    pub(super) fn new(sync: &'a StepSync, reason: &'static str) -> Self {
        Self {
            sync,
            reason,
            finished: false,
        }
    }

    pub(super) fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for StepSyncGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.sync.abort(self.reason);
        }
    }
}

impl StepSync {
    pub(super) fn new(ranks: usize, cancel: Arc<CancelSignal>) -> Arc<Self> {
        Self::with_gpu_budget(
            ranks,
            cancel,
            proto::config::DEFAULT_SANITIZER_GPU_BUDGET_FRACTION,
        )
    }

    pub(super) fn with_gpu_budget(
        ranks: usize,
        cancel: Arc<CancelSignal>,
        gpu_budget_fraction: f64,
    ) -> Arc<Self> {
        let duty_slots = current_sanitizer_slots();
        if let Some(slots) = duty_slots.as_ref() {
            slots.enter_duty_tracking();
        }
        let sync = Arc::new(Self {
            ranks,
            cancel: Arc::clone(&cancel),
            gpu_budget_fraction,
            duty_slots,
            state: Mutex::new(StepSyncState {
                round: 0,
                arrived: 0,
                in_host_dispatch: false,
                remaining_waiters: 0,
                staged: Vec::new(),
                dispatched: None,
                aborted: None,
                withdrawable: None,
            }),
            cv: Condvar::new(),
            lease_holder: Mutex::new(None),
        });
        let weak = Arc::downgrade(&sync);
        cancel.on_cancel(move || {
            if let Some(sync) = weak.upgrade() {
                sync.abort_from_cancel("sanitizer replay cancelled");
            }
        });
        sync
    }

    /// Records completion of one sanitizer GPU step on `device` into the duty-cycle ledger so the
    /// next overlapping `Job::SanitizerSlot` respects `gpu_budget_fraction`.
    pub(super) fn record_step_completed(&self, device: DeviceId) {
        if let Some(slots) = self.duty_slots.as_ref() {
            slots.record_completed_step_duty(device, self.gpu_budget_fraction);
        }
    }

    pub(super) fn abort(&self, reason: impl Into<String>) {
        let mut state = service::lock(&self.state);
        if state.aborted.is_none() {
            state.aborted = Some(reason.into());
        }
        state.staged.clear();
        self.cv.notify_all();
    }

    /// Withdraws the committed slot of the step in progress, if it may be
    /// ([`StepSyncState::withdrawable`]).
    fn withdraw_committed(&self, reason: &str) {
        let committed = service::lock(&self.state).withdrawable.take();
        if let Some((slots, token)) = committed {
            let _ = slots.withdraw_unclaimed(token, reason);
        }
    }

    fn abort_from_cancel(&self, reason: impl Into<String>) {
        let reason = reason.into();
        self.withdraw_committed(&reason);
        if let Some(slots) = self.duty_slots.as_ref() {
            slots.notify_duty_waiters();
        }
        let mut state = service::lock(&self.state);
        if state.in_host_dispatch {
            // The host dispatch coordinator monitors `cancel` directly before commit and must let
            // any already-committed collective finish cleanly across all local ranks.
            return;
        }
        if state.aborted.is_none() {
            state.aborted = Some(reason);
        }
        state.staged.clear();
        self.cv.notify_all();
    }

    /// Lazily activates a cluster-wide [`CollectiveLeaseHolder`] for `gpus` and acquires one
    /// per-step [`StepLeaseGuard`] for a cross-process multi-GPU `Direct` sanitizer step.
    fn acquire_direct_lease(&self, gpus: &[(String, u32)]) -> Result<Option<StepLeaseGuard>> {
        if gpus.len() < 2 {
            return Ok(None);
        }
        let Some(client) = current_collective_lease() else {
            return Ok(None);
        };
        let holder = {
            let mut slot = service::lock(&self.lease_holder);
            match slot.as_ref() {
                Some((existing_gpus, holder)) if existing_gpus.as_slice() == gpus => {
                    Arc::clone(holder)
                }
                _ => {
                    if let Some((_, old)) = slot.take() {
                        old.deactivate();
                    }
                    let holder = client.holder(gpus.to_vec());
                    *slot = Some((gpus.to_vec(), Arc::clone(&holder)));
                    holder
                }
            }
        };
        holder.activate(Some(&self.cancel))?;
        Ok(Some(holder.acquire_step(Some(&self.cancel))?))
    }

    /// Rendezvous all local sanitizer ranks and dispatches each rank's pre-staged GPU step
    /// `launch` hardware-fenced through overlapping serving workers via `Job::SanitizerSlot`
    /// (when a live serving route shares any GPU with the sanitizer cluster-wide), or directly
    /// under one host-shared [`StepHold`] (when none does).
    pub(super) fn dispatch_step(
        &self,
        device: DeviceId,
        stream: Option<Stream>,
        mode: GroupMode,
        peers: &Peers,
        launch: impl FnOnce() -> crate::error::Result<()> + Send + 'static,
    ) -> Result<()> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        let sync_stream = stream.clone();
        let action = SanitizerSlotAction::new(stream, mode, launch)
            .guarded_by(Arc::clone(self.cancel.remap_gate()));
        let (my_round, my_index, staged) = {
            let mut state = service::lock(&self.state);
            if let Some(reason) = &state.aborted {
                bail!("{reason}");
            }
            let my_round = state.round;
            let my_index = state.staged.len();
            state.staged.push((device, action));
            state.arrived += 1;
            if state.arrived == self.ranks {
                let staged = std::mem::take(&mut state.staged);
                state.in_host_dispatch = true;
                state.withdrawable = None;
                (my_round, my_index, Some(staged))
            } else {
                (my_round, my_index, None)
            }
        };

        if let Some(staged) = staged {
            struct HostDispatchGuard<'a> {
                sync: &'a StepSync,
                done: bool,
            }
            impl Drop for HostDispatchGuard<'_> {
                fn drop(&mut self) {
                    if !self.done {
                        let mut state = service::lock(&self.sync.state);
                        state.in_host_dispatch = false;
                        if state.aborted.is_none() {
                            state.aborted =
                                Some("sanitizer host step dispatch panicked".to_owned());
                        }
                        state.dispatched = None;
                        self.sync.cv.notify_all();
                    }
                }
            }

            let mut guard = HostDispatchGuard {
                sync: self,
                done: false,
            };
            let outcome = dispatch_host_step(self, staged, peers, &self.cancel);
            match outcome {
                Err(error) => {
                    guard.done = true;
                    let mut state = service::lock(&self.state);
                    state.in_host_dispatch = false;
                    if state.aborted.is_none() {
                        state.aborted = Some(format!("{error:#}"));
                    }
                    state.dispatched = None;
                    self.cv.notify_all();
                    return Err(error);
                }
                Ok(HostDispatchOutcome::Direct {
                    mut actions,
                    hold,
                    lease,
                }) => {
                    guard.done = true;
                    let my_action = {
                        let mut state = service::lock(&self.state);
                        state.in_host_dispatch = false;
                        if let Some(reason) = state.aborted.clone() {
                            state.dispatched = None;
                            self.cv.notify_all();
                            drop(state);
                            drop(hold);
                            drop(lease);
                            bail!("{reason}");
                        }
                        if self.cancel.is_cancelled() {
                            state.aborted = Some("sanitizer replay cancelled".to_owned());
                            state.dispatched = None;
                            self.cv.notify_all();
                            drop(state);
                            drop(hold);
                            drop(lease);
                            bail!("sanitizer replay cancelled");
                        }
                        let my_action = actions[my_index]
                            .take()
                            .ok_or_else(|| anyhow!("missing staged sanitizer action"))?;
                        if self.ranks > 1 {
                            state.dispatched = Some(HostDispatchOutcome::Direct {
                                actions,
                                hold: hold.clone(),
                                lease: lease.clone(),
                            });
                            state.remaining_waiters = self.ranks - 1;
                        }
                        state.round += 1;
                        state.arrived = 0;
                        self.cv.notify_all();
                        my_action
                    };
                    let result = my_action.execute_direct_under(hold).map_err(Into::into);
                    if let Some(lease) = lease {
                        if let Some(s) = sync_stream.as_ref() {
                            let _ = s.synchronize();
                        }
                        lease.finish_rank(peers);
                    }
                    return result;
                }
                Ok(HostDispatchOutcome::Slot { slots, token }) => {
                    guard.done = true;
                    // Cluster-wide commit already succeeded: deliver `Slot { slots, token }` to
                    // all local ranks even if cancellation arrived concurrently so every local
                    // rank completes its side of the committed collective cleanly.
                    {
                        let mut state = service::lock(&self.state);
                        state.in_host_dispatch = false;
                        if self.ranks > 1 {
                            state.dispatched = Some(HostDispatchOutcome::Slot {
                                slots: Arc::clone(&slots),
                                token,
                            });
                            state.remaining_waiters = self.ranks - 1;
                        }
                        state.round += 1;
                        state.arrived = 0;
                        if !peers.spans_hosts() {
                            state.withdrawable = Some((Arc::clone(&slots), token));
                        }
                        self.cv.notify_all();
                    }
                    // A cancellation that fired while the step was being committed found
                    // nothing to withdraw yet.
                    if self.cancel.is_cancelled() {
                        self.withdraw_committed("sanitizer replay cancelled");
                    }
                    return wait_slot_outcome(&slots, device, token);
                }
            }
        }

        let waiter_task = {
            let mut state = service::lock(&self.state);
            while state.round == my_round && (state.aborted.is_none() || state.in_host_dispatch) {
                state = self
                    .cv
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if state.round > my_round {
                let task = match state.dispatched.as_mut() {
                    Some(HostDispatchOutcome::Direct {
                        actions,
                        hold,
                        lease,
                    }) => {
                        let action = actions[my_index]
                            .take()
                            .ok_or_else(|| anyhow!("missing staged sanitizer action"))?;
                        Ok((Some((action, hold.clone(), lease.clone())), None))
                    }
                    Some(HostDispatchOutcome::Slot { slots, token }) => {
                        Ok((None, Some((Arc::clone(slots), *token))))
                    }
                    None => Err(anyhow!("sanitizer step barrier lost its dispatch outcome")),
                };
                state.remaining_waiters = state.remaining_waiters.saturating_sub(1);
                if state.remaining_waiters == 0 {
                    state.dispatched = None;
                }
                task?
            } else {
                let reason = state
                    .aborted
                    .clone()
                    .unwrap_or_else(|| "sanitizer replay aborted".to_owned());
                bail!("{reason}");
            }
        };

        match waiter_task {
            (Some((action, hold, lease)), None) => {
                let result = action.execute_direct_under(hold).map_err(Into::into);
                if let Some(lease) = lease {
                    if let Some(s) = sync_stream.as_ref() {
                        let _ = s.synchronize();
                    }
                    lease.finish_rank(peers);
                }
                result
            }
            (None, Some((slots, token))) => wait_slot_outcome(&slots, device, token),
            _ => bail!("invalid sanitizer step dispatch state"),
        }
    }
}

fn combined_mode(staged: &[(DeviceId, SanitizerSlotAction)]) -> GroupMode {
    if staged
        .iter()
        .any(|(_, action)| action.mode() == GroupMode::Eager)
    {
        GroupMode::Eager
    } else {
        GroupMode::GraphSubmit
    }
}

fn wait_slot_outcome(slots: &SanitizerSlotRegistry, device: DeviceId, token: u64) -> Result<()> {
    match slots.wait_or_take(device, token) {
        SlotWaitOutcome::Completed(result) => result.map_err(Into::into),
        SlotWaitOutcome::RunDirect(action, hold) => {
            action.execute_direct_under(hold).map_err(Into::into)
        }
        SlotWaitOutcome::Aborted(_, reason) => {
            bail!("the committed sanitizer slot was withdrawn: {reason}")
        }
    }
}

/// Host-level coordinator executed once per sanitizer GPU step after all `R` local sanitizer ranks
/// finish staging their inputs and reach [`StepSync::dispatch_step`].
fn dispatch_host_step(
    sync: &StepSync,
    mut staged: Vec<(DeviceId, SanitizerSlotAction)>,
    peers: &Peers,
    cancel: &CancelSignal,
) -> Result<HostDispatchOutcome> {
    let slots = current_sanitizer_slots();
    let host_name = current_host_name().unwrap_or_default();
    for attempt in 0..MAX_SLOT_RETRIES {
        if cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        let local_devices: Vec<DeviceId> = staged.iter().map(|(device, _)| *device).collect();
        let local_gpus: Vec<(String, u32)> = local_devices
            .iter()
            .filter_map(|device| Some((host_name.clone(), u32::try_from(device.0).ok()?)))
            .collect();
        let (overlapping_gpus, peer_driven_groups, scheduler_epochs) = match slots.as_ref() {
            Some(_) => {
                let snap = overlapping_serving_routes(&local_devices, &[]);
                let count = snap.expected_routes.len();
                let peer_groups: Vec<(String, u64, u64, u8)> = snap
                    .peer_driven_groups
                    .into_iter()
                    .map(|((dep, epoch, eng), group)| (dep, epoch, eng, group.0))
                    .collect();
                (count, peer_groups, snap.scheduler_epochs)
            }
            None => (0, Vec::new(), Vec::new()),
        };

        let leader_slots = slots.as_ref();
        let plan = peers
            .agree(
                HostOverlapReport {
                    has_slots: slots.is_some(),
                    overlapping_gpus,
                    peer_driven_groups,
                    scheduler_epochs,
                    host: leader_slots.map_or(0, |registry| registry.identity()),
                    local_gpus,
                },
                |parts| {
                    let all_have_slots = parts.iter().all(|part| part.has_slots);
                    let total_overlap_gpus: usize =
                        parts.iter().map(|part| part.overlapping_gpus).sum();
                    let asks = peer_asks(&parts);
                    let mut all_gpus: Vec<(String, u32)> = parts
                        .iter()
                        .flat_map(|part| part.local_gpus.iter().cloned())
                        .collect();
                    all_gpus.sort();
                    all_gpus.dedup();
                    let mut all_peer_groups: Vec<(String, u64, u64, u8)> = parts
                        .into_iter()
                        .flat_map(|part| part.peer_driven_groups)
                        .collect();
                    all_peer_groups.sort();
                    all_peer_groups.dedup();
                    // Any shared GPU orders the step through its serving workers: one GPU of
                    // a single-rank replica as much as the GPUs of a multi-rank collective.
                    let token = if all_have_slots && total_overlap_gpus > 0 {
                        leader_slots.map_or(0, |registry| registry.next_token())
                    } else {
                        0
                    };
                    ClusterOverlapPlan {
                        total_overlap_gpus,
                        all_peer_groups,
                        asks,
                        token,
                        all_gpus,
                    }
                },
            )
            .map_err(|failure| anyhow!(failure.reason))?;

        if plan.token == 0 {
            // No in-process serving route shares a GPU with the step. When this sanitizer spans
            // >= 2 GPUs (e.g. a cross-binary separate-process upgrade overlapping another process's
            // serving epoch), acquire the cluster-wide CollectiveLease before entering DriverGate.
            let lease = if plan.all_gpus.len() >= 2 {
                let is_leader = peers.as_member().is_none();
                let mut leader_guard: Option<StepLeaseGuard> = None;
                let leader_status: std::result::Result<bool, String> = if is_leader {
                    match sync.acquire_direct_lease(&plan.all_gpus) {
                        Ok(Some(guard)) => {
                            leader_guard = Some(guard);
                            Ok(true)
                        }
                        Ok(None) => Ok(false),
                        Err(error) => Err(format!("{error:#}")),
                    }
                } else {
                    Ok(false)
                };
                let agreed = if peers.spans_hosts() {
                    peers
                        .agree(leader_status, |parts| {
                            let mut active = false;
                            for part in parts {
                                match part {
                                    Ok(flag) => active |= flag,
                                    Err(reason) => return Err(reason),
                                }
                            }
                            Ok(active)
                        })
                        .map_err(|failure| anyhow!(failure.reason))?
                } else {
                    leader_status
                };
                match agreed {
                    Ok(true) => Some(DirectStepLease::new(sync.ranks, leader_guard)),
                    Ok(false) => None,
                    Err(reason) => bail!("sanitizer collective lease failed: {reason}"),
                }
            } else {
                None
            };
            // One launch permit for the whole step, then its shared driver-gate hold
            // ([`StepHold`]): never a permit per rank under an already held gate.
            let hold = (staged.len() > 1).then(|| {
                let gate = staged.iter().find_map(|(_, action)| action.remap_gate());
                Arc::new(StepHold::acquire(gate, combined_mode(&staged)))
            });
            let actions = staged.into_iter().map(|(_, action)| Some(action)).collect();
            return Ok(HostDispatchOutcome::Direct {
                actions,
                hold,
                lease,
            });
        }

        let registry = slots
            .as_ref()
            .ok_or_else(|| anyhow!("sanitizer slot registry absent for a serving overlap"))?;
        // Pace consecutive overlapping sanitizer steps to the configured GPU duty-cycle budget
        // before registering or fencing any serving route so live decode streams keep >= (1 - f)
        // of device time and never experience multi-second sustained TPS cliffs.
        registry
            .wait_duty_budget(&local_devices, cancel)
            .map_err(anyhow::Error::from)?;
        let token = plan.token;
        let extra_peer_groups: Vec<((String, u64, u64), GroupId)> = plan
            .all_peer_groups
            .into_iter()
            .map(|(dep, epoch, eng, group)| ((dep, epoch, eng), GroupId(group)))
            .collect();

        // Snapshot expected local serving routes and immediately drop all route leases BEFORE
        // registering and entering the cross-host agreement barrier.
        let expected_map = {
            let snap = overlapping_serving_routes(&local_devices, &[]);
            snap.expected_routes
        };
        for (device, action) in staged.drain(..) {
            let expected = expected_map.get(&device).cloned().unwrap_or_default();
            registry.register(device, token, expected, action);
        }

        if let Err(failure) = peers.agree(true, |parts| parts.into_iter().all(|ok| ok)) {
            for &device in &local_devices {
                registry.remove_if_unclaimed(device, token);
            }
            return Err(anyhow!(failure.reason));
        }

        // Every overlapping serving route must have a party that enqueues the slot among its
        // batches, or the registered step would wait for a worker that never comes:
        // - a route whose scheduler node is this host is dispatched to synchronously here,
        //   dropping every `RouteDispatchLease` before the Phase-1 wait;
        // - a peer-driven route whose scheduler node is another host of this session is
        //   dispatched to by that host, which was told its groups (`extra_peer_groups`);
        // - a peer-driven route whose scheduler node takes no part in this session is asked for
        //   the slot over the epoch's own peer link (`SlotAsks`), by the one host of the session
        //   the agreement named for it.
        // Comparing `snap.expected_routes != expected_map` closes the microsecond window where a
        // route starts or closes between `register` and dispatch.
        let mut prepared_slots = Vec::new();
        let mut asked_slots = Vec::new();
        let mut dispatch_err: Option<String> = None;
        {
            let snap = overlapping_serving_routes(&local_devices, &extra_peer_groups);
            if snap.expected_routes != expected_map {
                dispatch_err = Some(
                    "overlapping serving topology changed during sanitizer slot setup".to_owned(),
                );
            } else {
                for (lease, groups) in snap.scheduler_routes {
                    match lease.route().prepare_sanitizer_slot(&groups, token) {
                        Ok(prepared) => prepared_slots.push(prepared),
                        Err(error) => {
                            dispatch_err = Some(format!("prepare_sanitizer_slot failed: {error}"));
                            break;
                        }
                    }
                }
                for ask in &plan.asks {
                    if dispatch_err.is_some() || ask.host != registry.identity() {
                        continue;
                    }
                    let epoch = &ask.epoch;
                    let groups = ask.groups.iter().map(|&group| GroupId(group)).collect();
                    let slot_asks = snap
                        .peer_asks
                        .iter()
                        .find(|(asked, _)| asked == epoch)
                        .and_then(|(_, slot_asks)| slot_asks.as_ref());
                    let asked = match slot_asks {
                        Some(slot_asks) => slot_asks.want(groups, token),
                        None => Err("its peer link does not serve here".to_owned()),
                    };
                    match asked {
                        Ok(asked) => {
                            // The scheduler node logs the ask it enqueues and its decision
                            // (`Route::peer_slot_ask`) under the same token.
                            tracing::info!(
                                epoch = epoch.1,
                                engine = epoch.2,
                                groups = ?ask.groups,
                                token,
                                "the sanitizer asked a serving epoch's scheduler node for a \
                                 sanitizer slot"
                            );
                            asked_slots.push(asked);
                        }
                        Err(reason) => {
                            dispatch_err = Some(format!(
                                "asking the scheduler node of epoch {} of {} for the sanitizer \
                                 slot failed: {reason}",
                                epoch.1, epoch.0
                            ));
                        }
                    }
                }
            }
        }

        let cancel_rx = cancel.channel();
        let mut local_ok = dispatch_err.is_none();
        if local_ok {
            for prepared in &mut prepared_slots {
                if let Err(reason) = prepared.wait_phase1(&cancel_rx) {
                    dispatch_err = Some(reason);
                    local_ok = false;
                    break;
                }
            }
        }
        if local_ok {
            for asked in &mut asked_slots {
                if let Err(reason) = asked.wait_phase1(&cancel_rx) {
                    dispatch_err = Some(reason);
                    local_ok = false;
                    break;
                }
            }
        }
        if !local_ok {
            let reason = dispatch_err
                .clone()
                .unwrap_or_else(|| "sanitizer slot Phase-1 aborted".to_owned());
            for prepared in prepared_slots.drain(..) {
                prepared.abort(reason.clone());
            }
            for asked in asked_slots.drain(..) {
                asked.abort(reason.clone());
            }
        }

        let commit = match peers.agree(local_ok, |parts| parts.into_iter().all(|ok| ok)) {
            Ok(commit) => commit,
            Err(failure) => {
                for prepared in prepared_slots.drain(..) {
                    prepared.abort(failure.reason.clone());
                }
                for asked in asked_slots.drain(..) {
                    asked.abort(failure.reason.clone());
                }
                for &device in &local_devices {
                    registry.remove_if_unclaimed(device, token);
                }
                return Err(anyhow!(failure.reason));
            }
        };

        if commit {
            registry.ensure_hold_attached(token);
            registry.mark_committed(&local_devices, token);
            for prepared in prepared_slots {
                prepared.proceed();
            }
            for asked in asked_slots {
                asked.proceed();
            }
            return Ok(HostDispatchOutcome::Slot {
                slots: Arc::clone(registry),
                token,
            });
        }

        let abort_reason =
            dispatch_err.unwrap_or_else(|| "peer host aborted sanitizer slot Phase-1".to_owned());
        for prepared in prepared_slots.drain(..) {
            prepared.abort(abort_reason.clone());
        }
        for asked in asked_slots.drain(..) {
            asked.abort(abort_reason.clone());
        }
        for &device in &local_devices {
            registry.abort_before_commit(device, token, abort_reason.clone());
        }
        for &device in &local_devices {
            match registry.wait_or_take(device, token) {
                SlotWaitOutcome::Aborted(action, _) => staged.push((device, action)),
                SlotWaitOutcome::Completed(_) | SlotWaitOutcome::RunDirect(_, _) => {
                    bail!(
                        "uncommitted sanitizer slot ({device}, {token}) did not return unlaunched action"
                    );
                }
            }
        }
        tracing::debug!(
            attempt = attempt + 1,
            token,
            total_overlap_gpus = plan.total_overlap_gpus,
            reason = %abort_reason,
            "sanitizer slot Phase-1 aborted; retrying with refreshed serving topology"
        );
    }

    bail!("sanitizer slot exceeded {MAX_SLOT_RETRIES} Phase-1 retries without consensus")
}

/// RAII guard releasing all parked serving workers in a committed quiescent `SanitizerSlot`
/// window even on early error return or unwind.
struct QuiescentGuard {
    registry: Arc<SanitizerSlotRegistry>,
    devices: Vec<DeviceId>,
    token: u64,
}

impl Drop for QuiescentGuard {
    fn drop(&mut self) {
        self.registry.release_quiescent(&self.devices, self.token);
    }
}

/// Acquires a transient cluster-wide `CollectiveLease` step guard for `gpus` when running
/// outside an in-process `SanitizerSlot` (e.g. separate-process multi-GPU upgrade).
fn acquire_quiescent_direct_lease(
    gpus: &[(String, u32)],
    cancel: &CancelSignal,
) -> Result<Option<(Arc<CollectiveLeaseHolder>, StepLeaseGuard)>> {
    if gpus.len() < 2 {
        return Ok(None);
    }
    let Some(client) = current_collective_lease() else {
        return Ok(None);
    };
    let holder = client.holder(gpus.to_vec());
    holder.activate(Some(cancel))?;
    let guard = holder.acquire_step(Some(cancel))?;
    Ok(Some((holder, guard)))
}

/// Executes `work` across all sanitizer hosts inside a cluster-wide quiescent serving window on
/// `local_devices` so zero live serving batches or cross-host collectives are in flight on any
/// overlapping GPU (local or peer) while host-driven CUDA driver work (`cuLibraryLoadData`,
/// `hlse_plan` kernel loads and calibration runs) executes.
///
/// Callers must never invoke `MeasuredWindow::enter` or any blocking Storage Server VMM
/// allocation/RPC inside `work` while overlapping serving workers are parked; take
/// `platform::private::snapshot_driver` before calling this helper and settle via
/// `MeasuredWindow::settle_observed_since` immediately after it returns.
pub(super) fn with_quiescent_serving_devices<T>(
    local_devices: &[DeviceId],
    peers: &Peers,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let cancel = peers.cancel_signal();
    let mut unique_devices = Vec::with_capacity(local_devices.len());
    for &device in local_devices {
        if !unique_devices.contains(&device) {
            unique_devices.push(device);
        }
    }

    let slots = current_sanitizer_slots();
    let host_name = current_host_name().unwrap_or_default();
    let local_gpus: Vec<(String, u32)> = unique_devices
        .iter()
        .filter_map(|device| Some((host_name.clone(), u32::try_from(device.0).ok()?)))
        .collect();

    for attempt in 0..MAX_SLOT_RETRIES {
        if cancel.is_cancelled() {
            bail!("sanitizer quiescent window cancelled");
        }
        let (overlapping_gpus, peer_driven_groups, scheduler_epochs) = match slots.as_ref() {
            Some(_) => {
                let snap = overlapping_serving_routes(&unique_devices, &[]);
                let count = snap.expected_routes.len();
                let peer_groups: Vec<(String, u64, u64, u8)> = snap
                    .peer_driven_groups
                    .into_iter()
                    .map(|((dep, epoch, eng), group)| (dep, epoch, eng, group.0))
                    .collect();
                (count, peer_groups, snap.scheduler_epochs)
            }
            None => (0, Vec::new(), Vec::new()),
        };

        let leader_slots = slots.as_ref();
        let plan = peers
            .agree(
                HostOverlapReport {
                    has_slots: slots.is_some(),
                    overlapping_gpus,
                    peer_driven_groups,
                    scheduler_epochs,
                    host: leader_slots.map_or(0, |registry| registry.identity()),
                    local_gpus: local_gpus.clone(),
                },
                |parts| {
                    let all_have_slots = parts.iter().all(|part| part.has_slots);
                    let total_overlap_gpus: usize =
                        parts.iter().map(|part| part.overlapping_gpus).sum();
                    let asks = peer_asks(&parts);
                    let mut all_gpus: Vec<(String, u32)> = parts
                        .iter()
                        .flat_map(|part| part.local_gpus.iter().cloned())
                        .collect();
                    all_gpus.sort();
                    all_gpus.dedup();
                    let mut all_peer_groups: Vec<(String, u64, u64, u8)> = parts
                        .into_iter()
                        .flat_map(|part| part.peer_driven_groups)
                        .collect();
                    all_peer_groups.sort();
                    all_peer_groups.dedup();
                    let token = if all_have_slots && total_overlap_gpus > 0 {
                        leader_slots.map_or(0, |registry| registry.next_token())
                    } else {
                        0
                    };
                    ClusterOverlapPlan {
                        total_overlap_gpus,
                        all_peer_groups,
                        asks,
                        token,
                        all_gpus,
                    }
                },
            )
            .map_err(|failure| anyhow!(failure.reason))?;

        if plan.token == 0 {
            let is_leader = peers.as_member().is_none();
            let mut lease_guard = None;
            let leader_status: std::result::Result<(), String> =
                if is_leader && plan.all_gpus.len() >= 2 {
                    match acquire_quiescent_direct_lease(&plan.all_gpus, cancel) {
                        Ok(acquired) => {
                            lease_guard = acquired;
                            Ok(())
                        }
                        Err(error) => Err(format!("{error:#}")),
                    }
                } else {
                    Ok(())
                };
            if peers.spans_hosts() {
                let agreed: std::result::Result<(), String> = peers
                    .agree(leader_status, |parts| {
                        for part in parts {
                            part?;
                        }
                        Ok(())
                    })
                    .map_err(|failure| anyhow!(failure.reason))?;
                if let Err(reason) = agreed {
                    if let Some((holder, guard)) = lease_guard {
                        drop(guard);
                        holder.deactivate();
                    }
                    bail!("sanitizer quiescent collective lease failed: {reason}");
                }
            } else if let Err(reason) = leader_status {
                bail!("sanitizer quiescent collective lease failed: {reason}");
            }
            let outcome = {
                let _defer_selection_io = ops::selection::defer_disk_io();
                work()
            };
            if peers.spans_hosts() {
                let _ = peers.agree(true, |parts| parts.into_iter().all(|ok| ok));
            }
            if let Some((holder, guard)) = lease_guard {
                drop(guard);
                holder.deactivate();
            }
            return outcome;
        }

        let registry = slots
            .as_ref()
            .ok_or_else(|| anyhow!("sanitizer slot registry absent for a serving overlap"))?;
        // Pace consecutive overlapping sanitizer steps to the configured GPU duty-cycle budget
        // before registering or fencing any serving route so live decode streams keep >= (1 - f)
        // of device time and never experience multi-second sustained TPS cliffs.
        registry
            .wait_duty_budget(&unique_devices, cancel)
            .map_err(anyhow::Error::from)?;
        let token = plan.token;
        let extra_peer_groups: Vec<((String, u64, u64), GroupId)> = plan
            .all_peer_groups
            .into_iter()
            .map(|(dep, epoch, eng, group)| ((dep, epoch, eng), GroupId(group)))
            .collect();

        let expected_map = {
            let snap = overlapping_serving_routes(&unique_devices, &[]);
            snap.expected_routes
        };
        for &device in &unique_devices {
            let expected = expected_map.get(&device).cloned().unwrap_or_default();
            registry.register_quiesce(device, token, expected);
        }

        if let Err(failure) = peers.agree(true, |parts| parts.into_iter().all(|ok| ok)) {
            registry.clear_aborted_quiesce(&unique_devices, token);
            return Err(anyhow!(failure.reason));
        }

        let mut prepared_slots = Vec::new();
        let mut asked_slots = Vec::new();
        let mut dispatch_err: Option<String> = None;
        {
            let snap = overlapping_serving_routes(&unique_devices, &extra_peer_groups);
            if snap.expected_routes != expected_map {
                dispatch_err = Some(
                    "overlapping serving topology changed during sanitizer quiesce setup"
                        .to_owned(),
                );
            } else {
                for (lease, groups) in snap.scheduler_routes {
                    match lease.route().prepare_sanitizer_slot(&groups, token) {
                        Ok(prepared) => prepared_slots.push(prepared),
                        Err(error) => {
                            dispatch_err = Some(format!("prepare_sanitizer_slot failed: {error}"));
                            break;
                        }
                    }
                }
                for ask in &plan.asks {
                    if dispatch_err.is_some() || ask.host != registry.identity() {
                        continue;
                    }
                    let epoch = &ask.epoch;
                    let groups = ask.groups.iter().map(|&group| GroupId(group)).collect();
                    let slot_asks = snap
                        .peer_asks
                        .iter()
                        .find(|(asked, _)| asked == epoch)
                        .and_then(|(_, slot_asks)| slot_asks.as_ref());
                    let asked = match slot_asks {
                        Some(slot_asks) => slot_asks.want(groups, token),
                        None => Err("its peer link does not serve here".to_owned()),
                    };
                    match asked {
                        Ok(asked) => asked_slots.push(asked),
                        Err(reason) => {
                            dispatch_err = Some(format!(
                                "asking the scheduler node of epoch {} of {} for the quiescent \
                                 sanitizer slot failed: {reason}",
                                epoch.1, epoch.0
                            ));
                        }
                    }
                }
            }
        }

        let cancel_rx = cancel.channel();
        let mut local_ok = dispatch_err.is_none();
        if local_ok {
            for prepared in &mut prepared_slots {
                if let Err(reason) = prepared.wait_phase1(&cancel_rx) {
                    dispatch_err = Some(reason);
                    local_ok = false;
                    break;
                }
            }
        }
        if local_ok {
            for asked in &mut asked_slots {
                if let Err(reason) = asked.wait_phase1(&cancel_rx) {
                    dispatch_err = Some(reason);
                    local_ok = false;
                    break;
                }
            }
        }
        if !local_ok {
            let reason = dispatch_err
                .clone()
                .unwrap_or_else(|| "sanitizer quiescent slot Phase-1 aborted".to_owned());
            for prepared in prepared_slots.drain(..) {
                prepared.abort(reason.clone());
            }
            for asked in asked_slots.drain(..) {
                asked.abort(reason.clone());
            }
        }

        let commit = match peers.agree(local_ok, |parts| parts.into_iter().all(|ok| ok)) {
            Ok(commit) => commit,
            Err(failure) => {
                for prepared in prepared_slots.drain(..) {
                    prepared.abort(failure.reason.clone());
                }
                for asked in asked_slots.drain(..) {
                    asked.abort(failure.reason.clone());
                }
                registry.clear_aborted_quiesce(&unique_devices, token);
                return Err(anyhow!(failure.reason));
            }
        };

        if commit {
            let guard = QuiescentGuard {
                registry: Arc::clone(registry),
                devices: unique_devices.clone(),
                token,
            };
            registry.mark_committed(&unique_devices, token);
            for prepared in prepared_slots {
                prepared.proceed();
            }
            for asked in asked_slots {
                asked.proceed();
            }

            let mut local_quiesced: std::result::Result<(), String> = Ok(());
            for &device in &unique_devices {
                if let Err(error) = registry.wait_quiesced(device, token) {
                    local_quiesced = Err(format!("{error:#}"));
                    break;
                }
            }
            let agreed: std::result::Result<(), String> = peers
                .agree(local_quiesced, |parts| {
                    for part in parts {
                        part?;
                    }
                    Ok(())
                })
                .map_err(|failure| anyhow!(failure.reason))?;
            if let Err(reason) = agreed {
                drop(guard);
                bail!("quiescing serving streams before sanitizer host op failed: {reason}");
            }

            let outcome = {
                let _defer_selection_io = ops::selection::defer_disk_io();
                work()
            };
            // Keep all hosts' serving workers parked until every host finishes its host/driver
            // work so no peer resumes and launches a cross-host collective behind another host's
            // active `cuLibraryLoadData` or `hlse_plan`.
            let _ = peers.agree(true, |parts| parts.into_iter().all(|ok| ok));
            drop(guard);
            return outcome;
        }

        let abort_reason = dispatch_err
            .unwrap_or_else(|| "peer host aborted sanitizer quiescent slot Phase-1".to_owned());
        for prepared in prepared_slots.drain(..) {
            prepared.abort(abort_reason.clone());
        }
        for asked in asked_slots.drain(..) {
            asked.abort(abort_reason.clone());
        }
        for &device in &unique_devices {
            registry.abort_before_commit(device, token, abort_reason.clone());
        }
        registry.clear_aborted_quiesce(&unique_devices, token);
        tracing::debug!(
            attempt = attempt + 1,
            token,
            total_overlap_gpus = plan.total_overlap_gpus,
            reason = %abort_reason,
            "sanitizer quiescent slot Phase-1 aborted; retrying with refreshed serving topology"
        );
    }

    bail!("sanitizer quiescent slot exceeded {MAX_SLOT_RETRIES} Phase-1 retries without consensus")
}

/// Per-host selection-preload report exchanged before shadow bucket planning.
#[derive(Serialize, Deserialize)]
struct HostSelectionPreload {
    needs_plan: bool,
    roots: Option<(Vec<String>, String)>,
    modules: Vec<String>,
}

/// Cluster-wide selection-preload plan agreed before shadow bucket planning.
#[derive(Serialize, Deserialize)]
struct ClusterSelectionPreload {
    any_needs_plan: bool,
    shared_roots: bool,
    union_modules: Vec<String>,
}

/// Preloads published kernel selections for shadow graph planning with zero duplicate shared-FS
/// traversal across sibling hosts:
/// - When all hosts share the same selection roots (`read_only` + `writable`, e.g. shared Lustre),
///   ONLY the leader reads the union of bound modules from disk and broadcasts the in-memory
///   selection map over `peers.agree`, so peer members perform zero filesystem I/O and never hit
///   cross-host metadata lock stalls.
/// - On single-host sessions or multi-host sessions with disjoint local selection roots, each
///   host with uncached buckets preloads its own local roots directly.
///
/// Returns `Ok(true)` when at least one host has uncached buckets to plan.
pub(super) fn preload_selections_with(
    peers: &Peers,
    local_needs_plan: bool,
    local_roots: Option<(Vec<String>, String)>,
    local_modules: Vec<String>,
    preload_disk: impl FnOnce(&[String]) -> Result<usize>,
    snapshot_mem: impl FnOnce(&[String]) -> Vec<(String, String, Vec<u8>)>,
    import_mem: impl FnOnce(Vec<(String, String, Vec<u8>)>) -> usize,
) -> Result<bool> {
    let plan = peers
        .agree(
            HostSelectionPreload {
                needs_plan: local_needs_plan,
                roots: local_roots,
                modules: local_modules.clone(),
            },
            |parts| {
                let any_needs_plan = parts.iter().any(|part| part.needs_plan);
                let shared_roots = parts
                    .first()
                    .and_then(|first| first.roots.as_ref())
                    .is_some_and(|first| {
                        parts.iter().all(|part| part.roots.as_ref() == Some(first))
                    });
                let mut union_modules: Vec<String> =
                    parts.into_iter().flat_map(|part| part.modules).collect();
                union_modules.sort();
                union_modules.dedup();
                ClusterSelectionPreload {
                    any_needs_plan,
                    shared_roots,
                    union_modules,
                }
            },
        )
        .map_err(|failure| anyhow!(failure.reason))?;

    if !plan.any_needs_plan {
        return Ok(false);
    }

    if peers.spans_hosts() && plan.shared_roots {
        let is_leader = peers.as_member().is_none();
        let broadcast = if is_leader {
            let began = Instant::now();
            match preload_disk(&plan.union_modules) {
                Ok(loaded) => {
                    tracing::info!(
                        modules = plan.union_modules.len(),
                        loaded,
                        elapsed_ms = began.elapsed().as_millis() as u64,
                        "sanitizer leader preloaded shared kernel selections for cluster broadcast"
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "preloading shared kernel selections on sanitizer leader failed; \
                         continuing with in-memory choices"
                    );
                }
            }
            snapshot_mem(&plan.union_modules)
        } else {
            Vec::new()
        };
        let entries = peers
            .agree(broadcast, |mut parts| {
                // `Peers::agree` places the leader's local contribution first (`parts[0]`).
                if parts.is_empty() {
                    Vec::new()
                } else {
                    parts.swap_remove(0)
                }
            })
            .map_err(|failure| anyhow!(failure.reason))?;
        if !is_leader {
            let imported = import_mem(entries);
            tracing::debug!(
                imported,
                modules = plan.union_modules.len(),
                "sanitizer member imported leader kernel selections without disk I/O"
            );
        }
    } else if local_needs_plan {
        let began = Instant::now();
        match preload_disk(&local_modules) {
            Ok(loaded) => {
                tracing::debug!(
                    modules = local_modules.len(),
                    loaded,
                    elapsed_ms = began.elapsed().as_millis() as u64,
                    "sanitizer preloaded local kernel selections"
                );
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "preloading kernel selections before sanitizer planning failed; continuing in memory"
                );
            }
        }
    }

    Ok(true)
}

/// Captures CUDA graphs on each sanitizer rank's least-priority primary-context stream for every
/// decode or repeated bucket in `plan`, returning the set of bucket indices captured cleanly by
/// every participating rank across all hosts.
fn capture_shadow_buckets(
    background: &Background,
    ranks: &mut [GoldenRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    peers: &Peers,
) -> Result<BTreeSet<usize>> {
    peers
        .check_cancelled()
        .map_err(|failure| anyhow!(failure.reason))?;
    let mut bucket_counts = vec![0_usize; plan.buckets.len()];
    for step in &plan.steps {
        if let Some(slot) = bucket_counts.get_mut(step.bucket) {
            *slot += 1;
        }
    }
    let wanted: Vec<usize> = plan
        .buckets
        .iter()
        .enumerate()
        .filter(|&(idx, _)| bucket_counts[idx] > 0)
        .map(|(idx, _)| idx)
        .collect();
    if wanted.is_empty() {
        return Ok(BTreeSet::new());
    }

    let cancel = peers.cancel_signal();
    let mut candidate_iter = candidates.map(|slice| slice.iter_mut());
    let targets: Vec<_> = ranks
        .iter_mut()
        .map(
            |rank| match candidate_iter.as_mut().and_then(Iterator::next) {
                Some(candidate) => {
                    let kernels = Arc::clone(&candidate.kernels);
                    match candidate.replacement.as_ref() {
                        Some((_, runner, _, _)) => (Arc::clone(runner), kernels),
                        None => (Arc::clone(&rank.runner), kernels),
                    }
                }
                None => (Arc::clone(&rank.runner), Arc::clone(&rank.kernels)),
            },
        )
        .collect();

    // Phase 1: plan every uncached bucket across all local ranks before any rank opens a stream
    // capture. Kernel `hlse_plan` entries can trigger lazy driver module loads (e.g. cuBLASLt /
    // trtllm-gen) and calibration GPU runs on `cuda.stream`, so each uncached bucket plans inside
    // its own per-bucket quiescent serving micro-window (`with_quiescent_serving_devices`, which
    // defers all kernel-selection filesystem I/O). Initial `PlanningRegion` allocation, preloading
    // existing on-disk selections, any `kNeedScratch` growth, and flushing newly recorded
    // selections all happen strictly off-window so parked serving workers never stall behind
    // shared-filesystem metadata locks or Storage Server reclaim.
    let local_devices: Vec<DeviceId> = ranks.iter().map(|rank| rank.device).collect();
    let mut cached_per_rank: Vec<BTreeSet<usize>> = Vec::with_capacity(targets.len());
    let mut pending_per_rank: Vec<std::collections::VecDeque<usize>> =
        Vec::with_capacity(targets.len());
    let mut regions_per_rank = Vec::with_capacity(targets.len());
    for (runner_arc, kernels) in &targets {
        let runner = service::lock(runner_arc);
        let graphs = Forward::graphs(&*runner);
        let mut cached = BTreeSet::new();
        let mut pending = std::collections::VecDeque::new();
        for &bucket_idx in &wanted {
            let bucket = &plan.buckets[bucket_idx];
            if graphs.has_shadow_graph(bucket, kernels.number()) {
                cached.insert(bucket_idx);
            } else {
                pending.push_back(bucket_idx);
            }
        }
        let region = if pending.is_empty() {
            None
        } else {
            graphs
                .ensure_shadow_planning_region(background)
                .context("allocating sanitizer shadow planning region")?
        };
        cached_per_rank.push(cached);
        pending_per_rank.push(pending);
        regions_per_rank.push(region);
    }

    let mut planned_buckets_per_rank: Vec<Vec<usize>> = vec![Vec::new(); targets.len()];
    let local_initial_needs_plan = pending_per_rank.iter().any(|pending| !pending.is_empty());
    for rank in ranks.iter() {
        rank.watch.phase("capture_shadow_buckets");
        rank.watch.step("preload_selections".to_owned());
    }
    let local_roots = ops::selection::roots().map(|(read_only, writable)| {
        (
            read_only
                .iter()
                .map(|path| path.display().to_string())
                .collect(),
            writable.display().to_string(),
        )
    });
    let any_initial_needs_plan = preload_selections_with(
        peers,
        local_initial_needs_plan,
        local_roots,
        ops::selection::bound_modules(),
        |modules| Ok(ops::selection::preload_modules(modules)?),
        ops::selection::snapshot_modules,
        ops::selection::import_cached,
    )?;

    if any_initial_needs_plan {
        let mut plan_round = 0_usize;
        loop {
            plan_round += 1;
            let local_needs_plan = pending_per_rank.iter().any(|pending| !pending.is_empty());
            let any_needs_plan = peers
                .agree(local_needs_plan, |parts| parts.into_iter().any(|need| need))
                .map_err(|failure| anyhow!(failure.reason))?;
            if !any_needs_plan {
                break;
            }
            peers
                .check_cancelled()
                .map_err(|failure| anyhow!(failure.reason))?;
            for rank in ranks.iter() {
                rank.watch
                    .step(format!("plan_shadow_bucket_round_{plan_round}"));
            }

            // Pop at most one uncached bucket per rank per quiescent micro-window so live serving
            // resumes between buckets instead of waiting for an entire phase's bucket list.
            let next_per_rank: Vec<Option<usize>> = pending_per_rank
                .iter_mut()
                .map(std::collections::VecDeque::pop_front)
                .collect();

            let round = with_quiescent_serving_devices(&local_devices, peers, || {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = targets
                        .iter()
                        .zip(&next_per_rank)
                        .zip(&regions_per_rank)
                        .enumerate()
                        .map(|(index, (((runner_arc, kernels), next_bucket), region))| {
                            let runner_arc = Arc::clone(runner_arc);
                            let kernels = Arc::clone(kernels);
                            let next_bucket = *next_bucket;
                            let region = region.clone();
                            let cancel = Arc::clone(cancel);
                            spawn_rank(background, scope, index, move |background| {
                                let Some(bucket_idx) = next_bucket else {
                                    return (None, None, 0_u64);
                                };
                                if cancel.is_cancelled() {
                                    return (None, None, 0_u64);
                                }
                                let runner = service::lock(&runner_arc);
                                let graphs = Forward::graphs(&*runner);
                                let bucket = &plan.buckets[bucket_idx];
                                let Some(region) = region.as_ref() else {
                                    return (Some(bucket_idx), None, 0_u64);
                                };
                                match graphs.plan_shadow_bucket_once(
                                    background,
                                    &*runner,
                                    bucket,
                                    &kernels,
                                    region,
                                    || runner.shadow_forward(bucket).map(drop),
                                ) {
                                    Ok(Ok(_)) => (Some(bucket_idx), None, 0_u64),
                                    Ok(Err(wanted_bytes)) => (None, Some(bucket_idx), wanted_bytes),
                                    Err(error) => {
                                        tracing::info!(
                                            rank = index,
                                            %bucket,
                                            generation = kernels.number(),
                                            %error,
                                            "sanitizer bucket graph planning skipped; using eager \
                                             replay"
                                        );
                                        (None, None, 0_u64)
                                    }
                                }
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .enumerate()
                        .map(|(index, spawned)| {
                            let handle = spawned.with_context(|| {
                                format!("starting sanitizer rank {index}'s plan thread")
                            })?;
                            handle
                                .join()
                                .map_err(|_| anyhow!("a sanitizer rank's graph planning panicked"))
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })?;

            for (index, (planned, retry, grow_to)) in round.into_iter().enumerate() {
                if let Some(bucket_idx) = planned {
                    planned_buckets_per_rank[index].push(bucket_idx);
                }
                if let Some(bucket_idx) = retry
                    && grow_to > 0
                    && let Some(region) = regions_per_rank[index].as_ref()
                {
                    if let Err(error) = region.grow_to(background, grow_to) {
                        tracing::info!(
                            rank = index,
                            wanted = grow_to,
                            %error,
                            "growing sanitizer planning region failed; using eager replay for \
                             remaining buckets"
                        );
                        pending_per_rank[index].clear();
                    } else {
                        pending_per_rank[index].push_front(bucket_idx);
                    }
                }
            }
        }

        // Persist newly selected algorithms strictly off-window after serving has resumed. When
        // all hosts share one writable selection root, only the leader writes so sibling hosts do
        // not fight over shared-filesystem directory locks (`flock` / `sync_dir`).
        let local_writable =
            ops::selection::roots().map(|(_, writable)| writable.display().to_string());
        let shared_writable = peers
            .agree(local_writable, |roots| {
                roots
                    .first()
                    .and_then(|first| first.as_ref())
                    .is_some_and(|first| {
                        roots
                            .iter()
                            .all(|root| root.as_deref() == Some(first.as_str()))
                    })
            })
            .map_err(|failure| anyhow!(failure.reason))?;
        let persist_selections = !shared_writable || peers.as_member().is_none();
        if let Err(error) = ops::selection::flush_deferred_publishes(persist_selections) {
            tracing::warn!(
                %error,
                "flushing deferred sanitizer kernel selections failed; continuing with in-memory \
                 choices"
            );
        }
    }

    let planned_per_rank: Vec<(BTreeSet<usize>, Vec<usize>)> = cached_per_rank
        .into_iter()
        .zip(planned_buckets_per_rank)
        .collect();
    peers
        .check_cancelled()
        .map_err(|failure| anyhow!(failure.reason))?;

    // Only capture buckets that every local rank either already cached or planned cleanly.
    let mut local_ready: BTreeSet<usize> = wanted.iter().copied().collect();
    for (cached, planned) in &planned_per_rank {
        local_ready.retain(|idx| cached.contains(idx) || planned.contains(idx));
    }

    // Phase 2: now that all local ranks have completed `hlse_plan`, capture and instantiate the
    // planned buckets in parallel.
    let per_rank: Vec<BTreeSet<usize>> = std::thread::scope(|scope| {
        let handles: Vec<_> = targets
            .iter()
            .zip(planned_per_rank)
            .enumerate()
            .map(
                |(index, ((runner_arc, kernels), (mut captured, planned)))| {
                    let runner_arc = Arc::clone(runner_arc);
                    let kernels = Arc::clone(kernels);
                    let local_ready = &local_ready;
                    let cancel = Arc::clone(cancel);
                    spawn_rank(background, scope, index, move |background| {
                        let runner = service::lock(&runner_arc);
                        let graphs = Forward::graphs(&*runner);
                        for bucket_idx in planned {
                            if cancel.is_cancelled() {
                                break;
                            }
                            if !local_ready.contains(&bucket_idx) {
                                continue;
                            }
                            let bucket = &plan.buckets[bucket_idx];
                            match graphs.capture_shadow_bucket(
                                background,
                                &*runner,
                                bucket,
                                Arc::clone(&kernels),
                                |block| runner.idle_inputs(bucket, block),
                                || runner.shadow_forward(bucket),
                            ) {
                                Ok(()) => {
                                    captured.insert(bucket_idx);
                                }
                                Err(error) => {
                                    tracing::info!(
                                        rank = index,
                                        %bucket,
                                        generation = kernels.number(),
                                        %error,
                                        "sanitizer bucket graph capture skipped; using eager replay"
                                    );
                                }
                            }
                        }
                        captured
                    })
                },
            )
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| {
                let handle = spawned
                    .with_context(|| format!("starting sanitizer rank {index}'s capture thread"))?;
                handle
                    .join()
                    .map_err(|_| anyhow!("a sanitizer rank's graph capture panicked"))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    peers
        .check_cancelled()
        .map_err(|failure| anyhow!(failure.reason))?;

    let mut local_all: BTreeSet<usize> = wanted.into_iter().collect();
    for set in &per_rank {
        local_all.retain(|idx| set.contains(idx));
    }
    let agreed = peers
        .agree(local_all, |parts| {
            let mut iter = parts.into_iter();
            let mut common = iter.next().unwrap_or_default();
            for next in iter {
                common.retain(|idx| next.contains(idx));
            }
            common
        })
        .map_err(|failure| anyhow!(failure.reason))?;
    Ok(agreed)
}

/// Runs `plan` across all local ranks, defaulting teacher-forcing to each rank's pinned
/// `golden_outputs` when verifying candidates or to `forced` on ranks that compute logits.
pub(super) fn run_replay_suites(
    background: &Background,
    ranks: &mut [GoldenRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    forced: Option<&SuiteOutputs>,
    run: ReplayRun,
    peers: &Peers,
) -> Result<Vec<RankSuiteResult>> {
    let forced_per_rank: Vec<Option<SuiteOutputs>> = ranks
        .iter()
        .map(|rank| {
            if candidates.is_some() {
                rank.golden_outputs.clone()
            } else {
                forced.filter(|_| rank.golden_outputs.is_some()).cloned()
            }
        })
        .collect();
    run_replay_suites_with_forced(
        background,
        ranks,
        candidates,
        plan,
        &forced_per_rank,
        run,
        peers,
    )
}

/// Runs `plan` in parallel across all local ranks with per-rank teacher-forcing references.
pub(super) fn run_replay_suites_with_forced(
    background: &Background,
    ranks: &mut [GoldenRank],
    mut candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    forced_per_rank: &[Option<SuiteOutputs>],
    run: ReplayRun,
    peers: &Peers,
) -> Result<Vec<RankSuiteResult>> {
    let graphed_buckets =
        capture_shadow_buckets(background, ranks, candidates.as_deref_mut(), plan, peers)?;
    let cancel = peers.cancel_signal();
    let sync = StepSync::with_gpu_budget(ranks.len(), Arc::clone(cancel), run.gpu_budget_fraction);

    // The runner each rank's steps run on: its candidate's replacement, or its own.
    let step_runners: Vec<Arc<Mutex<step::ModelRunner>>> = ranks
        .iter()
        .enumerate()
        .map(|(index, rank)| {
            let replacement = candidates
                .as_deref()
                .and_then(|candidates| candidates.get(index))
                .and_then(|candidate| candidate.replacement.as_ref())
                .map(|(_, runner, _, _)| Arc::clone(runner));
            replacement.unwrap_or_else(|| Arc::clone(&rank.runner))
        })
        .collect();
    let meetings = replay_meetings(&step_runners);
    let meetings = &meetings;
    let mut candidate_iter = candidates.map(|slice| slice.iter_mut());

    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .zip(forced_per_rank.iter())
            .enumerate()
            .map(|(index, (rank, forced))| {
                let candidate = candidate_iter.as_mut().and_then(Iterator::next);
                let sync = Arc::clone(&sync);
                let cancel = Arc::clone(cancel);
                let graphed_buckets = &graphed_buckets;
                spawn_rank(background, scope, index, move |background| {
                    let sync_guard =
                        StepSyncGuard::new(&sync, "sanitizer rank exited replay early");
                    let outcome = reported(
                        index,
                        run_replay_suite(
                            background,
                            index,
                            rank,
                            candidate,
                            (plan, forced.as_ref()),
                            run,
                            (&sync, &cancel, graphed_buckets, peers),
                        ),
                    );
                    match &outcome {
                        Ok(_) => sync_guard.finish(),
                        // The other ranks may wait in a meeting for this one.
                        Err(_) => {
                            for meeting in meetings {
                                meeting.end("a sanitizer rank's replay failed");
                            }
                        }
                    }
                    outcome
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| {
                let handle = spawned
                    .with_context(|| format!("starting sanitizer rank {index}'s replay thread"))?;
                handle
                    .join()
                    .map_err(|_| anyhow!("a sanitizer rank's replay panicked"))?
            })
            .collect()
    })
}

fn reported<T>(rank: usize, result: Result<T>) -> Result<T> {
    if let Err(error) = &result {
        tracing::error!(rank, error = %format!("{error:#}"), "a sanitizer rank's replay failed");
    }
    result
}

fn run_replay_suite(
    background: &Background,
    rank_index: usize,
    rank: &mut GoldenRank,
    candidate: Option<&mut Candidate>,
    (plan, forced): (&ReplayPlan, Option<&SuiteOutputs>),
    run: ReplayRun,
    (sync, cancel, graphed_buckets, peers): (&StepSync, &CancelSignal, &BTreeSet<usize>, &Peers),
) -> Result<RankSuiteResult> {
    let (runner, union_owner, region, kernels, cache, tables, poison_layout, staging) =
        match candidate {
            Some(candidate) => {
                let kernels = Arc::clone(&candidate.kernels);
                let (cache, tables, poison_layout) = match candidate.pool.as_ref() {
                    Some(pool) => (
                        pool.cache.as_deref().unwrap_or(&rank.cache),
                        &pool.tables,
                        &pool.poison_layout,
                    ),
                    None => (&*rank.cache, &rank.tables, &rank.poison_layout),
                };
                match candidate.replacement.as_ref() {
                    Some((_, runner, region, _)) => (
                        Arc::clone(runner),
                        Some(Arc::clone(&rank.runner)),
                        region.as_ref().map_or(&rank.region, |(region, _)| region),
                        kernels,
                        cache,
                        tables,
                        poison_layout,
                        candidate.staging.clone().or_else(|| rank.staging.clone()),
                    ),
                    None => (
                        Arc::clone(&rank.runner),
                        None,
                        &rank.region,
                        kernels,
                        cache,
                        tables,
                        poison_layout,
                        rank.staging.clone(),
                    ),
                }
            }
            None => (
                Arc::clone(&rank.runner),
                None,
                &rank.region,
                Arc::clone(&rank.kernels),
                &*rank.cache,
                &rank.tables,
                &rank.poison_layout,
                rank.staging.clone(),
            ),
        };
    let mut side = RankSide {
        background,
        runner,
        union_owner,
        device: rank.device,
        cache,
        poison_layout,
        region,
        tables,
        stream: &rank.stream,
        readback: &mut rank.readback,
        staging,
        kernels,
        watch: &rank.watch,
        rank_index,
        phase: run.phase,
        sync,
        cancel,
        graphed_buckets,
        peers,
    };
    let outputs = run_replay_steps(&mut side, plan, forced)?;
    let tampering = if run.verify_poison {
        side.verify_poison()?
    } else {
        None
    };
    Ok((outputs, tampering))
}

/// Device-or-host replay execution side used by [`run_replay_steps`] and unit/behavioral tests.
pub(crate) trait ReplaySide {
    /// Poisons `PoisonPool` with `0x7FC0_0000`, resets active slots, and prepares `plan`.
    fn start(&mut self, plan: &ReplayPlan) -> Result<()>;

    /// Executes step `index` of `plan` and returns its host outputs (`None` on non-logit ranks).
    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>>;

    /// Forces `slot`'s next inputs (`[token, draft_1, ...]`) on the device before the next step.
    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()>;

    /// Batched counterpart of [`Self::force`]: defaults to sequential `force` calls and is
    /// overridden by GPU ranks to sync once across all forced slots of a step.
    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        for &(slot, futures) in updates {
            self.force(slot, futures)?;
        }
        Ok(())
    }

    /// Verifies byte-for-byte that every bystander/guard range of `PoisonPool` still holds
    /// `0x7FC0_0000`. Returns `Ok(None)` iff zero bystander bytes were modified.
    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>>;
}

impl<T: ReplaySide + ?Sized> ReplaySide for &mut T {
    fn start(&mut self, plan: &ReplayPlan) -> Result<()> {
        (**self).start(plan)
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        (**self).step(plan, index)
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        (**self).force(slot, futures)
    }

    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        (**self).force_batch(updates)
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        (**self).verify_poison()
    }
}

struct RankSide<'a> {
    /// The rank thread's capability: a step whose readback outgrows the rank's page-locked
    /// buffer allocates a larger one.
    background: &'a Background,
    runner: Arc<Mutex<step::ModelRunner>>,
    /// When `runner` is a remodeled candidate instance (which shares `regions` but owns no
    /// expert-union `Member`), points at the golden rank's union owner so each shadow step writes
    /// `bucket.capacity` to the transport before launching.
    union_owner: Option<Arc<Mutex<step::ModelRunner>>>,
    device: DeviceId,
    cache: &'a Mutex<KvStorage>,
    poison_layout: &'a PoisonLayout,
    region: &'a Arc<Storage>,
    tables: &'a PageTable,
    stream: &'a Stream,
    readback: &'a mut PinnedReadback,
    staging: Option<Arc<platform::PinnedReservation>>,
    kernels: Arc<ops::Generation>,
    watch: &'a Arc<Watch>,
    rank_index: usize,
    phase: &'static str,
    sync: &'a StepSync,
    cancel: &'a CancelSignal,
    graphed_buckets: &'a BTreeSet<usize>,
    peers: &'a Peers,
}

/// Metadata for a single replay step's async DMA copies queued into a rank's reusable
/// [`PinnedBuffer`] before the step's single stream synchronization.
struct StagedReadback {
    pinned: Arc<PinnedBuffer>,
    issued: platform::Event<platform::Recording>,
    chosen_len: usize,
    logits: Option<(usize, usize, DType)>,
    state: Option<(usize, usize, usize, usize, usize)>,
}

impl ReplaySide for RankSide<'_> {
    fn start(&mut self, plan: &ReplayPlan) -> Result<()> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        self.watch.phase(self.phase);
        let active_runs: Vec<(u64, u64)> = self
            .poison_layout
            .active_ranges
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect();
        service::lock(self.cache).poison_arena(self.stream, POISON_WORD, &active_runs)?;
        reset_region(self.region, self.stream)?;
        let _staging = self
            .staging
            .as_deref()
            .map(platform::PinnedReservation::enter);
        service::lock(&self.runner)
            .start_probe_slots(&plan.steps[0].columns, &plan.active_slots)?;
        Ok(())
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        let step = &plan.steps[index];
        let total = plan.steps.len();
        self.watch
            .step(format!("step {}/{total} ({})", index + 1, step.label));
        let began = Instant::now();
        let bucket = &plan.buckets[step.bucket];
        let active_rows = step.active_logits_rows(bucket);
        let bucket_logits = bucket.logits() as usize;
        let scored = step.scored;
        let speculates = plan.speculates();
        let tables = self.tables;
        let kernels = Arc::clone(&self.kernels);
        let watch = Arc::clone(self.watch);
        let sync = self.sync;
        let device = self.device;
        let peers = self.peers;
        let graphed = self.graphed_buckets.contains(&step.bucket);

        let launched = Instant::now();
        let _staging = self
            .staging
            .as_deref()
            .map(platform::PinnedReservation::enter);
        let step_staging = self.staging.clone();
        match &self.union_owner {
            Some(owner) => service::lock(owner).prepare_shadow_exchange(bucket)?,
            None => service::lock(&self.runner).prepare_shadow_exchange(bucket)?,
        }
        let background = self.background;
        let readback = &mut *self.readback;
        let staged = if graphed {
            let runner = service::lock(&self.runner);
            Forward::graphs(&*runner).run_shadow_graphed(
                background,
                &*runner,
                (bucket, kernels),
                (
                    |block: &mut [u8]| runner.probe_inputs(bucket, &step.columns, tables, block),
                    || runner.shadow_forward(bucket).map(drop),
                ),
                |stream, mode, launch| {
                    let launch_staging = step_staging.clone();
                    sync.dispatch_step(device, Some(stream), mode, peers, move || {
                        let _staging = launch_staging
                            .as_deref()
                            .map(platform::PinnedReservation::enter);
                        launch()
                    })
                    .map_err(|error| crate::error::Error::Invariant(format!("{error:#}")))
                },
                |outputs, stream| {
                    let Some((chosen, logits)) = outputs else {
                        return Ok(None);
                    };
                    let staged = queue_probe_readback(
                        background,
                        &runner,
                        stream,
                        readback,
                        (chosen, logits),
                        (active_rows, bucket_logits),
                        (scored, speculates),
                    )?;
                    Ok(Some(staged))
                },
            )?
        } else {
            let prep = {
                let runner = service::lock(&self.runner);
                Forward::graphs(&*runner).begin_shadow_step(&*runner, bucket, kernels, |block| {
                    runner.probe_inputs(bucket, &step.columns, tables, block)
                })?
            };
            let launch_stream = prep.stream().clone();
            let runner_arc = Arc::clone(&self.runner);
            let bucket_owned = bucket.clone();
            let out_slot: Arc<Mutex<Option<(Tensor, Tensor)>>> = Arc::new(Mutex::new(None));
            let out_writer = Arc::clone(&out_slot);
            let launch_staging = step_staging.clone();
            let launch_result = sync
                .dispatch_step(
                    device,
                    Some(launch_stream),
                    GroupMode::Eager,
                    peers,
                    move || {
                        let _staging = launch_staging
                            .as_deref()
                            .map(platform::PinnedReservation::enter);
                        let runner = service::lock(&runner_arc);
                        let outputs = Forward::graphs(&*runner).execute_shadow_eager_body(
                            &*runner,
                            watch as _,
                            |_| runner.shadow_forward(&bucket_owned),
                        )?;
                        *service::lock(&out_writer) = outputs;
                        Ok(())
                    },
                )
                .map_err(|error| crate::error::Error::Invariant(format!("{error:#}")));
            let runner = service::lock(&self.runner);
            Forward::graphs(&*runner).finish_shadow_step(
                &*runner,
                prep,
                launch_result,
                |stream| {
                    let outputs = service::lock(&out_slot).take();
                    let Some((chosen, logits)) = outputs else {
                        return Ok(None);
                    };
                    let staged = queue_probe_readback(
                        background,
                        &runner,
                        stream,
                        readback,
                        (&chosen, &logits),
                        (active_rows, bucket_logits),
                        (scored, speculates),
                    )?;
                    Ok(Some(staged))
                },
            )?
        };
        let gpu_elapsed = launched.elapsed();
        sync.record_step_completed(device);
        let Some(staged) = staged else {
            return Ok(None);
        };
        let outputs = {
            let runner = service::lock(&self.runner);
            decode_probe_readback(&runner, staged, active_rows, scored, &step.columns.slots)?
        };
        if self.rank_index == 0 {
            tracing::info!(
                phase = self.phase,
                step = index + 1,
                total_steps = total,
                label = step.label,
                scored = step.scored,
                graphed,
                gpu_step_ms = gpu_elapsed.as_millis() as u64,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "sanitizer replay step completed"
            );
        }
        Ok(Some(outputs))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        let _staging = self
            .staging
            .as_deref()
            .map(platform::PinnedReservation::enter);
        Ok(service::lock(&self.runner).set_probe_futures(slot, futures)?)
    }

    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        let _staging = self
            .staging
            .as_deref()
            .map(platform::PinnedReservation::enter);
        Ok(service::lock(&self.runner).set_probe_futures_batch(updates)?)
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer replay cancelled");
        }
        self.watch.phase("verifying PoisonPool bystander integrity");
        let cache = service::lock(self.cache);
        let held = cache.arena_held_bytes();
        let verified = self.poison_layout.verified_ranges(held);
        let raw_ranges: Vec<(u64, u64)> = verified
            .iter()
            .map(|(_, range)| (range.offset, range.bytes))
            .collect();
        let buffers = cache.read_arena_ranges(self.background, &raw_ranges, self.stream)?;
        drop(cache);

        let mut total_tampered = 0_usize;
        let mut first: Option<PoisonTampering> = None;
        for ((label, range), host_bytes) in verified.iter().zip(&buffers) {
            if let Some(found) = verify_poison_slice(range.offset, host_bytes, label) {
                total_tampered += found.tampered_bytes;
                if first.is_none() {
                    first = Some(found);
                }
            }
        }
        if let Some(mut first) = first {
            first.tampered_bytes = total_tampered;
            return Ok(Some(first));
        }
        Ok(None)
    }
}

/// Digest of an empty context.
const EMPTY_CONTEXT: u64 = 0;

/// Bit above every token id (token ids are `u32`) that marks a value mixed into a context digest
/// as a commit length, so a rejection mark never digests like a token.
const COMMIT_MARK: u64 = 1 << 32;

/// Extends the context digest `parent` by `value` with the SplitMix64 finalizer (Steele, Lea and
/// Flood, 2014), a fixed bijective 64-bit mix: the same inputs digest alike on every build and
/// host, so the places of a reference published by one epoch pair with the rows another epoch
/// replays.
fn extend_context(parent: u64, value: u64) -> u64 {
    let mut z = (parent ^ value).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Host mirror of what one replay run fed each slot, from which [`RowPlace`]s of the run's logits
/// rows are derived.
///
/// A replay step's positions are fixed by its plan, so a verification step writes every position
/// it verifies, rejected drafts included, and the next step continues after them. A row's context
/// is therefore the tokens fed at every earlier position of its slot. Recurrent state is in
/// addition rolled back to the commit length of a step that rejected a draft, so the mirror mixes
/// that commit length into the slot's digest: every later row of the slot pairs only with a replay
/// that rejected at the same position, and never with a replay that committed every position.
#[derive(Default)]
struct Feed {
    slots: BTreeMap<u32, SlotFeed>,
}

#[derive(Default)]
struct SlotFeed {
    /// `contexts[p]`: digest of the inputs of the slot's row at position `p`, through its token.
    contexts: Vec<u64>,
    /// `tokens[p]`: the token fed at position `p`.
    tokens: Vec<u32>,
    /// The slot's next inputs `[token, draft_1, ...]` as the device's `Slots::future` row holds
    /// them, which a decode or verification step reads as its tokens.
    next: Vec<u32>,
}

impl Feed {
    /// Mirrors `updates` written into the slots' future rows: each overwrites the leading inputs.
    fn force(&mut self, updates: &[(u32, &[u32])]) {
        for &(slot, tokens) in updates {
            let next = &mut self.slots.entry(slot).or_default().next;
            if next.len() < tokens.len() {
                next.resize(tokens.len(), 0);
            }
            next[..tokens.len()].copy_from_slice(tokens);
        }
    }

    /// The next inputs that make `step` (a decode or verification step) feed `tokens`' token at
    /// each `(slot, position)` it covers, for every slot whose mirrored next inputs differ: each
    /// slot's leading positions that `tokens` covers, up to the first it does not.
    fn follow(
        &self,
        step: &ReplayStep,
        tokens: &BTreeMap<(u32, u32), u32>,
    ) -> Vec<(u32, Vec<u32>)> {
        let rows = &step.columns.rows;
        rows.calls
            .iter()
            .filter_map(|call| {
                let first = rows.query_offsets[call.rows.start as usize] as usize;
                let end = rows.query_offsets[call.rows.end as usize] as usize;
                let followed: Vec<u32> = rows.positions[first..end]
                    .iter()
                    .map_while(|&at| {
                        let at = u32::try_from(at).ok()?;
                        tokens.get(&(call.slot, at)).copied()
                    })
                    .collect();
                let next = self
                    .slots
                    .get(&call.slot)
                    .map_or(&[][..], |fed| &fed.next[..]);
                (!followed.is_empty() && !next.starts_with(&followed))
                    .then_some((call.slot, followed))
            })
            .collect()
    }

    /// Records the tokens `step` (of `bucket`) fed, returns the place and the input token of each
    /// of its logits rows, and mirrors the next inputs and commit lengths of its `outputs`.
    ///
    /// # Errors
    ///
    /// A decode token beyond the slot's known next inputs, or a token at a position that does not
    /// continue its slot's fed positions: either means the run fed inputs the mirror cannot know.
    fn step(
        &mut self,
        step: &ReplayStep,
        bucket: &Bucket,
        outputs: &StepOutputs,
    ) -> Result<(Vec<RowPlace>, Vec<u32>)> {
        let columns = &step.columns;
        let rows = &columns.rows;
        let position = |token: usize| -> Result<usize> {
            let at = rows.positions.get(token).copied();
            at.and_then(|at| usize::try_from(at).ok())
                .with_context(|| format!("replay token {token} has no position"))
        };

        // Tokens: a prefill row's are its column ids; a decode or verification row reads its
        // slot's next inputs, `-1` in the columns.
        for call in &rows.calls {
            let first = rows.query_offsets[call.rows.start as usize] as usize;
            let end = rows.query_offsets[call.rows.end as usize] as usize;
            let slot = self.slots.entry(call.slot).or_default();
            for token in first..end {
                let id = columns.input_ids.get(token).copied().unwrap_or(-1);
                let id = match u32::try_from(id) {
                    Ok(id) => id,
                    Err(_) => *slot.next.get(token - first).with_context(|| {
                        format!(
                            "slot {} feeds {} tokens from {} known next inputs",
                            call.slot,
                            end - first,
                            slot.next.len()
                        )
                    })?,
                };
                let at = position(token)?;
                slot.contexts.truncate(at);
                slot.tokens.truncate(at);
                if slot.contexts.len() != at {
                    bail!(
                        "slot {} is fed position {at} after {} positions",
                        call.slot,
                        slot.contexts.len()
                    );
                }
                let parent = slot.contexts.last().copied().unwrap_or(EMPTY_CONTEXT);
                slot.contexts.push(extend_context(parent, u64::from(id)));
                slot.tokens.push(id);
            }
        }

        let inputs = step.logits_inputs(bucket);
        let (places, row_ids): (Vec<RowPlace>, Vec<u32>) = inputs
            .iter()
            .map(|&(slot, token)| {
                let at = position(token)?;
                let fed = self.slots.get(&slot);
                let (Some(&context), Some(&input)) = (
                    fed.and_then(|fed| fed.contexts.get(at)),
                    fed.and_then(|fed| fed.tokens.get(at)),
                ) else {
                    bail!("slot {slot} has no input at position {at}");
                };
                let position = u32::try_from(at + 1).context("a replay position past u32")?;
                let place = RowPlace {
                    slot,
                    position,
                    context,
                };
                Ok((place, input))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();

        // Next inputs: a speculative step reads back each slot's future row; otherwise the device
        // feeds the token chosen on the slot's last logits row.
        for (index, &slot) in columns.slots.iter().enumerate() {
            let slot = u32::try_from(slot).context("a replay slot past u32")?;
            let fed = self.slots.entry(slot).or_default();
            fed.next = match outputs.futures.get(index) {
                Some(future) => future.clone(),
                None => inputs
                    .iter()
                    .rposition(|&(owner, _)| owner == slot)
                    .and_then(|row| outputs.chosen.get(row))
                    .map(|&token| vec![token])
                    .unwrap_or_default(),
            };
            // A commit short of the fed positions rejected a draft (see the type's description).
            if let Some(&committed) = outputs.lengths.get(index)
                && (committed as usize) < fed.contexts.len()
                && let Some(last) = fed.contexts.last_mut()
            {
                *last = extend_context(*last, COMMIT_MARK | u64::from(committed));
            }
        }
        Ok((places, row_ids))
    }
}

/// Runs every step of `plan` on `side`, injecting explicit `force_before` inputs (captured real
/// tokens / observed follow-ups) and teacher-forcing onto `reference` outputs when provided.
///
/// A rank that holds no logits (an experts-only rank of a dedicated expert group) returns no
/// outputs from its steps, and the suite's outputs are then `None`. It still executes every step:
/// each step is one launch of every rank of the replay, which the other ranks meet it at
/// ([`StepSync`]) and whose collectives complete only once it launched too.
///
/// # Errors
///
/// When a step fails, or when the side returns outputs for some steps of the plan and none for
/// others: the suite's outputs would then no longer align with the plan's steps.
pub(crate) fn run_replay_steps(
    side: &mut impl ReplaySide,
    plan: &ReplayPlan,
    reference: Option<&SuiteOutputs>,
) -> Result<Option<SuiteOutputs>> {
    side.start(plan)?;

    let mut steps = Vec::with_capacity(plan.steps.len());
    // The steps the side executed without host outputs, which a rank without logits does on all.
    let mut silent_steps = 0_usize;
    // Align teacher-forcing by scored step ordinal so a predecessor reference captured under a
    // different `chunked_prefill_size` (different leading unscored prefill chunk count) still
    // feeds every scored decode/prefill step in exact semantic order.
    let ref_scored = reference.map(SuiteOutputs::scored_steps);
    let mut scored_ordinal = 0_usize;
    // What this run fed each slot, from which each logits row's place is derived.
    let mut feed = Feed::default();
    // The token `reference` fed at each `(slot, position)`. Each decode or verification step is
    // fed the reference's token at every position it covers, so every row shares its context with
    // the reference row of the same place whatever speculative stride either replay ran, and the
    // reference's choices are followed exactly where the reference ran the same steps. A
    // reference that records no places is followed by scored step order instead, which pairs
    // the right positions only when both replays ran the same steps.
    let reference_tokens = reference.and_then(SuiteOutputs::fed_tokens);
    for index in 0..plan.steps.len() {
        let step = &plan.steps[index];
        let bucket = &plan.buckets[step.bucket];
        if !step.force_before.is_empty() {
            let updates: Vec<(u32, &[u32])> = step
                .force_before
                .iter()
                .map(|(slot, futures)| (*slot, futures.as_slice()))
                .collect();
            side.force_batch(&updates)?;
            feed.force(&updates);
        }
        if let Some(tokens) = &reference_tokens
            && bucket.is_decode()
        {
            let followed = feed.follow(step, tokens);
            if !followed.is_empty() {
                let updates: Vec<(u32, &[u32])> = followed
                    .iter()
                    .map(|(slot, tokens)| (*slot, tokens.as_slice()))
                    .collect();
                side.force_batch(&updates)?;
                feed.force(&updates);
            }
        }
        let Some(mut outputs) = side
            .step(plan, index)
            .with_context(|| format!("replay step {index} ({})", step.label))?
        else {
            // Nothing to keep or to teacher-force from; the following steps still run.
            silent_steps += 1;
            continue;
        };
        (outputs.places, outputs.inputs) = feed
            .step(step, bucket, &outputs)
            .with_context(|| format!("placing the rows of replay step {index} ({})", step.label))?;

        // Without the reference's tokens by position, teacher-force the next step onto the
        // reference's next inputs of the same scored step ordinal.
        if step.scored && reference_tokens.is_none() {
            let kept = ref_scored
                .as_ref()
                .and_then(|scored| scored.get(scored_ordinal).copied());
            scored_ordinal += 1;
            if let Some(kept) = kept {
                if plan.speculates() && !kept.futures.is_empty() {
                    let mut updates = Vec::new();
                    let futures = step.columns.slots.iter().zip(&outputs.futures);
                    for ((&slot, next), kept) in futures.zip(&kept.futures) {
                        let width = next.len().min(kept.len());
                        if width > 0 && next[..width] != kept[..width] {
                            let slot = u32::try_from(slot).context("a replay slot past u32")?;
                            updates.push((slot, &kept[..width]));
                        }
                    }
                    if !updates.is_empty() {
                        side.force_batch(&updates)?;
                        feed.force(&updates);
                    }
                } else {
                    let forced_tokens: Vec<(u32, [u32; 1])> =
                        last_choices((step, bucket), &outputs, kept)
                            .into_iter()
                            .filter(|&(_, chose, kept_tok)| chose != kept_tok)
                            .map(|(slot, _, kept_tok)| (slot, [kept_tok]))
                            .collect();
                    if !forced_tokens.is_empty() {
                        let updates: Vec<(u32, &[u32])> = forced_tokens
                            .iter()
                            .map(|(slot, tok)| (*slot, tok.as_slice()))
                            .collect();
                        side.force_batch(&updates)?;
                        feed.force(&updates);
                    }
                }
            }
        }
        steps.push(outputs);
    }

    if silent_steps > 0 && !steps.is_empty() {
        bail!(
            "a sanitizer rank returned outputs for {} of the replay's {} steps and none for the \
             other {silent_steps}",
            steps.len(),
            plan.steps.len()
        );
    }
    Ok((!steps.is_empty()).then_some(SuiteOutputs { steps }))
}

/// Whether `own`, a rank's already-computed free-running `golden_full` suite, differed from
/// `predecessor` at any feeding scored step in a way that [`run_replay_steps`] would teacher-force
/// into a subsequent step. Returns `false` when every next input read by later steps already
/// matches `predecessor`, so [`super::session::Session::succeed`] can compare `own` directly
/// without a redundant second GPU pass.
pub(in crate::process::sanitizer) fn needs_forced_rerun(
    plan: &ReplayPlan,
    predecessor: &SuiteOutputs,
    own: &SuiteOutputs,
) -> bool {
    if own.steps.len() != plan.steps.len()
        || !own
            .steps
            .iter()
            .zip(&plan.steps)
            .all(|(out, step)| out.scored == step.scored)
    {
        return true;
    }
    // A predecessor that records the token it fed at each position is followed by position
    // ([`run_replay_steps`]), so a forced re-run feeds otherwise only where `own` fed another
    // token at a position the predecessor fed too.
    if let Some(theirs) = predecessor.fed_tokens() {
        let Some(ours) = own.fed_tokens() else {
            return true;
        };
        return theirs
            .iter()
            .any(|(at, token)| ours.get(at).is_some_and(|own| own != token));
    }
    let plan_scored: Vec<usize> = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, step)| step.scored)
        .map(|(index, _)| index)
        .collect();
    let pred_scored = predecessor.scored_steps();
    if pred_scored.len() != plan_scored.len() {
        return true;
    }
    if plan_scored.len() <= 1 {
        return false;
    }
    for (&index, &kept) in plan_scored[..plan_scored.len() - 1]
        .iter()
        .zip(&pred_scored)
    {
        let step = &plan.steps[index];
        let next = &own.steps[index];
        let bucket = &plan.buckets[step.bucket];
        if plan.speculates() && !kept.futures.is_empty() {
            if next.futures.len() != kept.futures.len() || next.lengths != kept.lengths {
                return true;
            }
            for (next_row, kept_row) in next.futures.iter().zip(&kept.futures) {
                let width = next_row.len().min(kept_row.len());
                if width > 0 && next_row[..width] != kept_row[..width] {
                    return true;
                }
            }
        } else {
            for (_, chose, kept_tok) in last_choices((step, bucket), next, kept) {
                if chose != kept_tok {
                    return true;
                }
            }
        }
    }
    false
}

/// Maps a 1-based replay slot index in `plan` to its logical row in the full batch.
fn slot_full_row(plan: &ReplayPlan, slot: i32) -> Option<usize> {
    usize::try_from(slot)
        .ok()?
        .checked_sub(1)
        .and_then(|idx| plan.slot_to_full_row.get(idx).copied())
}

/// Projects `full`'s teacher-forcing outputs onto `half_plan`'s steps so every half of a
/// bisection follows the exact same token prefixes as `full` during `GoldenRef` self-calibration.
///
/// # Errors
///
/// Returns an error if any scored half-plan row or slot has no matching token/row mapping in
/// `full_outputs` (preventing silent substitution of token 0 or row 0).
pub(in crate::process::sanitizer) fn project_forced_for_half(
    full_plan: &ReplayPlan,
    half_plan: &ReplayPlan,
    full_outputs: &SuiteOutputs,
) -> Result<SuiteOutputs> {
    // Map each `(scored_ordinal, full_row)` in `full` to its chosen token & futures.
    type ForcedRowInputs = (Vec<u32>, Vec<u32>);
    let mut prefill_chosen: BTreeMap<usize, u32> = BTreeMap::new();
    let mut prefill_futures: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut decode_steps: Vec<BTreeMap<usize, ForcedRowInputs>> = Vec::new();

    for (step, out) in full_plan
        .steps
        .iter()
        .filter(|step| step.scored)
        .zip(full_outputs.scored_steps())
    {
        let is_decode = full_plan.buckets[step.bucket].is_decode();
        if is_decode {
            let mut per_row: BTreeMap<usize, (Vec<u32>, Vec<u32>)> = BTreeMap::new();
            for (idx, &full_row) in step.logical_rows.iter().enumerate() {
                if let Some(&tok) = out.chosen.get(idx) {
                    per_row.entry(full_row).or_default().0.push(tok);
                }
            }
            for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
                if let Some(full_row) = slot_full_row(full_plan, slot)
                    && let Some(fut) = out.futures.get(slot_pos)
                {
                    per_row.entry(full_row).or_default().1 = fut.clone();
                }
            }
            decode_steps.push(per_row);
        } else {
            for (idx, &full_row) in step.logical_rows.iter().enumerate() {
                if let Some(&tok) = out.chosen.get(idx) {
                    prefill_chosen.insert(full_row, tok);
                }
            }
            for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
                if let Some(full_row) = slot_full_row(full_plan, slot)
                    && let Some(fut) = out.futures.get(slot_pos)
                {
                    prefill_futures.insert(full_row, fut.clone());
                }
            }
        }
    }

    let mut steps = Vec::with_capacity(half_plan.steps.len());
    let mut decode_ordinal = 0_usize;
    for step in &half_plan.steps {
        if !step.scored {
            steps.push(StepOutputs::default());
            continue;
        }
        let is_decode = half_plan.buckets[step.bucket].is_decode();
        if is_decode {
            let mut chosen = Vec::with_capacity(step.logical_rows.len());
            let mut futures = Vec::with_capacity(step.columns.slots.len());
            let map = decode_steps.get(decode_ordinal).ok_or_else(|| {
                anyhow!("missing full-plan decode step {decode_ordinal} while projecting half")
            })?;
            let mut cursors: BTreeMap<usize, usize> = BTreeMap::new();
            for &full_row in &step.logical_rows {
                let cursor = cursors.entry(full_row).or_default();
                let tok = map
                    .get(&full_row)
                    .and_then(|(toks, _)| toks.get(*cursor).copied())
                    .ok_or_else(|| {
                        anyhow!(
                            "missing teacher-forced decode token for row {full_row} \
                             (cursor {}, decode step {decode_ordinal})",
                            *cursor
                        )
                    })?;
                *cursor += 1;
                chosen.push(tok);
            }
            for &slot in &step.columns.slots {
                let full_row = slot_full_row(half_plan, slot).ok_or_else(|| {
                    anyhow!(
                        "unmapped decode slot {slot} in half plan (decode step {decode_ordinal})"
                    )
                })?;
                let fut = map
                    .get(&full_row)
                    .map(|(_, f)| f.clone())
                    .unwrap_or_default();
                futures.push(fut);
            }
            decode_ordinal += 1;
            // A teacher-forcing reference holds no logits rows, so no places either.
            steps.push(StepOutputs {
                rows: chosen.len(),
                chosen,
                logits: Vec::new(),
                futures,
                lengths: Vec::new(),
                scored: true,
                places: Vec::new(),
                inputs: Vec::new(),
            });
        } else {
            let mut chosen = Vec::with_capacity(step.logical_rows.len());
            for &row in &step.logical_rows {
                let tok = prefill_chosen
                    .get(&row)
                    .copied()
                    .ok_or_else(|| anyhow!("missing teacher-forced prefill token for row {row}"))?;
                chosen.push(tok);
            }
            let mut futures = Vec::with_capacity(step.columns.slots.len());
            for &slot in &step.columns.slots {
                let full_row = slot_full_row(half_plan, slot)
                    .ok_or_else(|| anyhow!("unmapped prefill slot {slot} in half plan"))?;
                futures.push(prefill_futures.get(&full_row).cloned().unwrap_or_default());
            }
            steps.push(StepOutputs {
                rows: chosen.len(),
                chosen,
                logits: Vec::new(),
                futures,
                lengths: Vec::new(),
                scored: true,
                places: Vec::new(),
                inputs: Vec::new(),
            });
        }
    }
    Ok(SuiteOutputs { steps })
}

/// Per-row predecessor output slice extracted from one scored step for
/// [`project_published_row_prefix`]:
/// `(per_position_(chosen, logits, place), futures, optional_accepted_length)`, where `place` is
/// the row's place and input token, `None` in a reference that records no places.
type RowStepProjection<'a> = (
    Vec<(u32, &'a [f32], Option<(RowPlace, u32)>)>,
    Vec<u32>,
    Option<u32>,
);

/// Projects a predecessor epoch's published `GoldenRef` [`SuiteOutputs`] onto `target_plan` when
/// `target_plan` was built from a strict verbatim row-prefix subset `0..k` of `pred_batch`
/// (preserving every token, seed, and [`FOLLOWUP_DECODE_STEPS`] follow-up of those `k` rows verbatim).
///
/// Returns `None` if `pred_batch`'s rebuilt plan does not structurally match `pred_outputs` step
/// for step or if any scored row/step required by `target_plan` is missing from `pred_outputs`, so
/// callers cleanly fall back to `Uncompared` rather than comparing misaligned rows.
pub(in crate::process::sanitizer) fn project_published_row_prefix(
    pred_batch: &ReplayBatch,
    pred_outputs: &SuiteOutputs,
    target_plan: &ReplayPlan,
    shape: &ReplayShape,
    page: u32,
) -> Option<SuiteOutputs> {
    let indices: Vec<usize> = (0..pred_batch.rows.len()).collect();
    let pred_plan =
        ReplayPlan::build_subset(&pred_batch.rows, &indices, shape, page, false).ok()?;
    let pred_plan_scored: Vec<&ReplayStep> =
        pred_plan.steps.iter().filter(|step| step.scored).collect();
    let pred_out_scored = pred_outputs.scored_steps();
    if pred_plan_scored.is_empty() || pred_plan_scored.len() != pred_out_scored.len() {
        return None;
    }

    let mut vocab: Option<usize> = None;
    let mut prefill_rows: BTreeMap<usize, RowStepProjection<'_>> = BTreeMap::new();
    let mut decode_steps: Vec<BTreeMap<usize, RowStepProjection<'_>>> = Vec::new();

    for (step, out) in pred_plan_scored.into_iter().zip(pred_out_scored) {
        if out.rows == 0
            || out.rows != step.logical_rows.len()
            || out.chosen.len() != out.rows
            || !out.logits.len().is_multiple_of(out.rows)
        {
            return None;
        }
        let step_vocab = out.logits.len() / out.rows;
        if let Some(expected) = vocab {
            if step_vocab != expected {
                return None;
            }
        } else {
            vocab = Some(step_vocab);
        }

        let is_decode = pred_plan.buckets[step.bucket].is_decode();
        let mut per_row: BTreeMap<usize, RowStepProjection<'_>> = BTreeMap::new();
        for (idx, &full_row) in step.logical_rows.iter().enumerate() {
            let tok = out.chosen[idx];
            let slice = &out.logits[idx * step_vocab..(idx + 1) * step_vocab];
            // The narrowed plan keeps every kept row's slot (`full_row + 1`), so a row's place
            // carries over unchanged.
            let place = out
                .places
                .get(idx)
                .copied()
                .zip(out.inputs.get(idx).copied());
            per_row
                .entry(full_row)
                .or_default()
                .0
                .push((tok, slice, place));
        }
        for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
            let full_row = slot_full_row(&pred_plan, slot)?;
            let entry = per_row.entry(full_row).or_default();
            if let Some(fut) = out.futures.get(slot_pos) {
                entry.1 = fut.clone();
            }
            if let Some(&len) = out.lengths.get(slot_pos) {
                entry.2 = Some(len);
            }
        }

        if is_decode {
            decode_steps.push(per_row);
        } else {
            for (full_row, proj) in per_row {
                prefill_rows.insert(full_row, proj);
            }
        }
    }

    let vocab = vocab?;
    let mut steps = Vec::with_capacity(target_plan.steps.len());
    let mut decode_ordinal = 0_usize;
    let mut scored_count = 0_usize;

    for step in &target_plan.steps {
        if !step.scored {
            steps.push(StepOutputs::default());
            continue;
        }
        scored_count += 1;
        let is_decode = target_plan.buckets[step.bucket].is_decode();
        let source = if is_decode {
            let map = decode_steps.get(decode_ordinal)?;
            decode_ordinal += 1;
            map
        } else {
            &prefill_rows
        };

        let mut chosen = Vec::with_capacity(step.logical_rows.len());
        let mut logits = Vec::with_capacity(step.logical_rows.len().checked_mul(vocab)?);
        let mut places = Some(Vec::with_capacity(step.logical_rows.len()));
        let mut cursors: BTreeMap<usize, usize> = BTreeMap::new();
        for &full_row in &step.logical_rows {
            let (positions, _, _) = source.get(&full_row)?;
            let cursor = cursors.entry(full_row).or_default();
            let &(tok, slice, place) = positions.get(*cursor)?;
            *cursor += 1;
            chosen.push(tok);
            logits.extend_from_slice(slice);
            places = places.zip(place).map(|(mut places, place)| {
                places.push(place);
                places
            });
        }

        let mut futures = Vec::with_capacity(step.columns.slots.len());
        let mut lengths = Vec::with_capacity(step.columns.slots.len());
        let mut any_futures = false;
        let mut any_lengths = false;
        for &slot in &step.columns.slots {
            let full_row = slot_full_row(target_plan, slot)?;
            let (_, fut, len) = source.get(&full_row)?;
            if !fut.is_empty() {
                any_futures = true;
            }
            futures.push(fut.clone());
            if let Some(len) = len {
                any_lengths = true;
                lengths.push(*len);
            }
        }
        if !any_futures {
            futures.clear();
        }
        if !any_lengths {
            lengths.clear();
        } else if lengths.len() != step.columns.slots.len() {
            return None;
        }

        steps.push(StepOutputs {
            rows: chosen.len(),
            chosen,
            logits,
            futures,
            lengths,
            scored: true,
            places: places.as_ref().map_or_else(Vec::new, |rows| {
                rows.iter().map(|&(place, _)| place).collect()
            }),
            inputs: places.map_or_else(Vec::new, |rows| {
                rows.into_iter().map(|(_, token)| token).collect()
            }),
        });
    }

    if scored_count == 0 || decode_ordinal != decode_steps.len() {
        return None;
    }
    Some(SuiteOutputs { steps })
}

/// Propagates `NaN` rather than silently discarding it (unlike IEEE-754 `f64::max`), so a corrupt
/// or incomplete calibration baseline can never be masked by a sibling host or default `0.0`.
fn max_propagating_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Merges [`CalibrationBaseline`] observations across independent full-suite evaluations (the
/// hosts of one multi-host session, or a predecessor layout and its successor layout during
/// cross-layout succession).
///
/// Because each input is a complete suite measurement rather than a disjoint shard, `eps_nat_max`
/// and `eps_nat_mean` take the conservative worst-case envelope across hosts/layouts (propagating
/// any `NaN`), suite coverage counts (`rows`, `batches`, `bisections`, `requests`, `placements`)
/// take the element-wise maximum, and `non_finite_rows` sums across all inputs so any non-finite
/// observation on any host or layout is preserved and fails the gate.
pub(crate) fn merge_calibration_baselines(
    parts: impl IntoIterator<Item = CalibrationBaseline>,
) -> CalibrationBaseline {
    let mut cal = CalibrationBaseline::default();
    for part in parts {
        cal.eps_nat_max = max_propagating_nan(cal.eps_nat_max, part.eps_nat_max);
        cal.eps_nat_mean = max_propagating_nan(cal.eps_nat_mean, part.eps_nat_mean);
        cal.rows = cal.rows.max(part.rows);
        cal.batches = cal.batches.max(part.batches);
        cal.bisections = cal.bisections.max(part.bisections);
        cal.requests = cal.requests.max(part.requests);
        cal.placements = cal.placements.max(part.placements);
        cal.non_finite_rows += part.non_finite_rows;
    }
    cal
}

/// Production candidate-vs-`GoldenRef` lazy self-calibration and gate evaluation step shared by
/// [`super::session::Session::compare_staged`] and behavioral tests (zero `#[cfg(test)]` pipeline
/// duplication).
///
/// When every hard gate passed with full coverage and exact zero divergence, skips `calibrate`
/// (`calibration_ran == false`). Otherwise invokes `calibrate` to obtain the matched-sample
/// [`CalibrationBaseline`] and evaluates [`evaluate_gate`] under `tolerance`.
pub(in crate::process::sanitizer) fn evaluate_candidate_tally<E>(
    agreed_tally: GateTally,
    tolerance: f64,
    calibrate: impl FnOnce() -> std::result::Result<CalibrationBaseline, E>,
) -> std::result::Result<(GateMetrics, Verdict, bool), E> {
    let exact_zero = agreed_tally.is_exact_zero_match(false);
    let (calibration, calibration_ran) = if exact_zero {
        (CalibrationBaseline::default(), false)
    } else {
        (calibrate()?, true)
    };
    let metrics = agreed_tally.into_metrics(calibration, tolerance);
    let verdict = evaluate_gate(&metrics, tolerance);
    Ok((metrics, verdict, calibration_ran))
}

/// Production `GoldenRef` publish-calibration selector shared by
/// [`super::session::Session::ensure_calibrated_for_publish`] and behavioral tests: reuses any
/// valid (`rows > 0`, finite) in-session or published baseline without replaying any bisection
/// again, and otherwise invokes `calibrate`.
pub(in crate::process::sanitizer) fn resolve_publish_baseline<E>(
    in_session: CalibrationBaseline,
    published_existing: Option<CalibrationBaseline>,
    calibrate: impl FnOnce() -> std::result::Result<CalibrationBaseline, E>,
) -> std::result::Result<(CalibrationBaseline, bool), E> {
    let valid = |cal: CalibrationBaseline| {
        cal.rows > 0
            && cal.non_finite_rows == 0
            && cal.eps_nat_max.is_finite()
            && cal.eps_nat_mean.is_finite()
    };
    let existing = merge_calibration_baselines(
        std::iter::once(in_session)
            .chain(published_existing)
            .filter(|&cal| valid(cal)),
    );
    if valid(existing) {
        return Ok((existing, false));
    }
    Ok((calibrate()?, true))
}

/// Production cross-epoch tally of one host's ranks against the predecessor epoch's reference,
/// shared by [`super::session::Session::succeed`] and behavioral tests.
///
/// The predecessor's reference is the logits of the replayed batch, one copy on each host the
/// predecessor published it on; it is not a set of per-rank outputs. Every local rank that
/// computes logits computes the logits of that same batch, whatever the target's layout and
/// rank count, and is compared with the host's copy. `candidates` states, for each local rank,
/// whether it computes logits and what it produced.
///
/// A host the predecessor did not span (one the target's layout newly joins) holds no copy
/// (`reference == None`). Its ranks replay with every other rank, teacher-forced by the
/// reference's skeleton, and the logits they compute are scored on no host; they are held to
/// the hard gates alone ([`GateTally::unreferenced`]). The epoch is still compared, by the ranks
/// of the hosts that hold the reference.
pub(in crate::process::sanitizer) fn tally_against_predecessor(
    plan: &ReplayPlan,
    reference: Option<&SuiteOutputs>,
    candidates: &[(bool, Option<&SuiteOutputs>)],
) -> GateTally {
    let Some(reference) = reference else {
        return GateTally::unreferenced(plan, candidates);
    };
    let references: Vec<Option<&SuiteOutputs>> = candidates
        .iter()
        .map(|&(computes_logits, _)| computes_logits.then_some(reference))
        .collect();
    let produced: Vec<Option<&SuiteOutputs>> =
        candidates.iter().map(|&(_, produced)| produced).collect();
    GateTally::of_refs(plan, &references, &produced)
}

/// Phase of the free-running full pass that produces the reference outputs of a batch calibrated
/// beside the pinned one.
const CALIBRATION_FULL_PHASE: &str = "golden_calibration_full";

/// Local sample and tally of one `GoldenRef` self-calibration: how many real batches and
/// bisections were replayed, the real requests of the widest batch and the rows it placed
/// them in, and every scored row's divergence between a full batch and its halves on this host's ranks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(in crate::process::sanitizer) struct CalibrationTally {
    pub(in crate::process::sanitizer) batches: usize,
    pub(in crate::process::sanitizer) bisections: usize,
    /// Real requests (distinct real rows) of the widest batch replayed.
    pub(in crate::process::sanitizer) requests: usize,
    /// Rows the widest batch replayed its real requests in: as many as `requests`, or the
    /// design width when a request was placed more than once ([`CalibratedPlan::build`]).
    pub(in crate::process::sanitizer) placements: usize,
    pub(in crate::process::sanitizer) rows: GateTally,
}

impl CalibrationTally {
    /// Merges another host's tally of the same batches and bisections in rank order.
    pub(in crate::process::sanitizer) fn merge(&mut self, later: Self) {
        self.batches = self.batches.max(later.batches);
        self.bisections = self.bisections.max(later.bisections);
        self.requests = self.requests.max(later.requests);
        self.placements = self.placements.max(later.placements);
        self.rows.merge(later.rows);
    }

    /// Reduces the tally into the [`CalibrationBaseline`] of its sample.
    pub(in crate::process::sanitizer) fn into_calibration(self) -> CalibrationBaseline {
        self.rows.into_calibration(
            self.batches,
            self.bisections,
            self.requests,
            self.placements,
        )
    }
}

/// Error type accepted by [`calibrate`] so both production [`super::Failure`] callers and
/// `anyhow::Error` test callers receive projection failures without polluting `From<anyhow::Error>`.
pub(in crate::process::sanitizer) trait CalibrationError {
    fn from_projection_error(error: anyhow::Error) -> Self;
}

impl CalibrationError for anyhow::Error {
    fn from_projection_error(error: anyhow::Error) -> Self {
        error
    }
}

impl CalibrationError for super::Failure {
    fn from_projection_error(error: anyhow::Error) -> Self {
        Self::clean(format!("{error:#}"))
    }
}

/// Production `GoldenRef` self-calibration shared by
/// [`super::session::Session::ensure_calibrated`] and behavioral tests.
///
/// Replays every bisection of the `pinned` batch, teacher-forced onto `pinned_full` (each rank's
/// already-computed full-batch outputs), then for each plan of `further` a free-running full pass
/// followed by every bisection teacher-forced onto that pass. Each bisection's halves are
/// reassembled in full-batch row order and compared row by row against the full batch, so the
/// returned tally holds one divergence per scored row of every batch and bisection.
///
/// `run` executes one plan on every local rank with the given per-rank teacher-forcing outputs
/// (`None` entries run free) under a progress phase, and returns each rank's outputs.
pub(in crate::process::sanitizer) fn calibrate<E: CalibrationError>(
    pinned: &CalibratedPlan,
    pinned_full: &[Option<SuiteOutputs>],
    further: &[CalibratedPlan],
    mut run: impl FnMut(
        &ReplayPlan,
        &[Option<SuiteOutputs>],
        &'static str,
    ) -> std::result::Result<Vec<Option<SuiteOutputs>>, E>,
) -> std::result::Result<CalibrationTally, E> {
    let mut tally = CalibrationTally::default();
    calibrate_batch(&mut tally, pinned, pinned_full, &mut run)?;

    let free_running: Vec<Option<SuiteOutputs>> = vec![None; pinned_full.len()];
    for plan in further {
        let full = run(&plan.full, &free_running, CALIBRATION_FULL_PHASE)?;
        calibrate_batch(&mut tally, plan, &full, &mut run)?;
    }
    Ok(tally)
}

/// Replays every bisection of `pinned`, teacher-forced onto `teacher` (the predecessor epoch's
/// trajectory), and compares each reassembled half-pair against `forced_full` (this epoch's
/// full-batch outputs produced under `teacher`).
///
/// Used when a cross-epoch comparison had to re-run teacher-forced onto the predecessor's
/// trajectory (`T_target != T_prev`): calibrating `target` on `forced_full` under `teacher`
/// measures `target`'s true `B/2` natural variance on the exact scored trajectory `T_prev`,
/// preserving matched-sample self-calibration even when free-running `golden_full` diverged at
/// an earlier greedy near-tie.
pub(in crate::process::sanitizer) fn calibrate_forced_pinned<E: CalibrationError>(
    pinned: &CalibratedPlan,
    forced_full: &[Option<SuiteOutputs>],
    teacher: &SuiteOutputs,
    mut run: impl FnMut(
        &ReplayPlan,
        &[Option<SuiteOutputs>],
        &'static str,
    ) -> std::result::Result<Vec<Option<SuiteOutputs>>, E>,
) -> std::result::Result<CalibrationTally, E> {
    let mut tally = CalibrationTally::default();
    let teachers: Vec<Option<&SuiteOutputs>> = forced_full
        .iter()
        .map(|outputs| outputs.as_ref().map(|_| teacher))
        .collect();
    calibrate_batch_with_teacher(&mut tally, pinned, forced_full, &teachers, &mut run)?;
    Ok(tally)
}

/// Replays every bisection of `plan` against `full`, its per-rank full-batch outputs, and adds
/// the batch to `tally`.
fn calibrate_batch<E: CalibrationError>(
    tally: &mut CalibrationTally,
    plan: &CalibratedPlan,
    full: &[Option<SuiteOutputs>],
    run: &mut impl FnMut(
        &ReplayPlan,
        &[Option<SuiteOutputs>],
        &'static str,
    ) -> std::result::Result<Vec<Option<SuiteOutputs>>, E>,
) -> std::result::Result<(), E> {
    let teachers: Vec<Option<&SuiteOutputs>> = full.iter().map(Option::as_ref).collect();
    calibrate_batch_with_teacher(tally, plan, full, &teachers, run)
}

/// Replays every bisection of `plan`, teacher-forcing each rank onto `teachers[rank]` and
/// comparing the reassembled halves against `full[rank]`'s full-batch logits.
///
/// For free-running `golden_full` calibration, `teachers` and `full` are the same outputs; for
/// forced cross-epoch calibration (`T_target != T_prev`), `teachers` carries the predecessor's
/// token trajectory (`forced_skeleton`) while `full` carries this epoch's forced full-batch
/// logits (`forced_results`), so every half feeds the exact tokens `full` was conditioned on.
fn calibrate_batch_with_teacher<E: CalibrationError>(
    tally: &mut CalibrationTally,
    plan: &CalibratedPlan,
    full: &[Option<SuiteOutputs>],
    teachers: &[Option<&SuiteOutputs>],
    run: &mut impl FnMut(
        &ReplayPlan,
        &[Option<SuiteOutputs>],
        &'static str,
    ) -> std::result::Result<Vec<Option<SuiteOutputs>>, E>,
) -> std::result::Result<(), E> {
    let references: Vec<Option<&SuiteOutputs>> = full.iter().map(Option::as_ref).collect();
    let mut batch_rows = GateTally::default();

    for bisection in &plan.bisections {
        let mut per_rank_halves: Vec<Vec<Option<SuiteOutputs>>> =
            vec![Vec::with_capacity(bisection.halves.len()); full.len()];
        for (index, half) in bisection.halves.iter().enumerate() {
            let forced: Vec<Option<SuiteOutputs>> = teachers
                .iter()
                .map(|teacher| {
                    teacher
                        .map(|teacher| project_forced_for_half(&plan.full, half, teacher))
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()
                .map_err(E::from_projection_error)?;
            let outputs = run(half, &forced, bisection.kind.phase(index))?;
            for (rank_halves, outputs) in per_rank_halves.iter_mut().zip(outputs) {
                rank_halves.push(outputs);
            }
        }

        let assembled: Vec<Option<SuiteOutputs>> = per_rank_halves
            .iter()
            .map(|halves| plan.reassemble(bisection, halves))
            .collect();
        batch_rows.merge(GateTally::of(&plan.full, &references, &assembled));
    }

    tracing::info!(
        batch_seq = plan.batch.seq,
        batch_rows = plan.batch.rows.len(),
        real_rows = plan.real_rows(),
        batch_tokens = plan.batch.total_tokens(),
        bisections = plan.bisections.len(),
        scored_rows = batch_rows.js.len(),
        diverged_rows = batch_rows.diverged_rows,
        rejected_draft_rows = batch_rows.rejected_draft_rows,
        local_eps_nat_max = batch_rows.js.iter().copied().fold(0.0, f64::max),
        "sanitizer self-calibrated pinned Gen 0 GoldenRef on one real batch"
    );
    tally.batches += 1;
    tally.bisections += plan.bisections.len();
    tally.requests = tally.requests.max(plan.real_rows());
    tally.placements = tally.placements.max(plan.batch.rows.len());
    tally.rows.merge(batch_rows);
    Ok(())
}

fn last_choices(
    (step, bucket): (&ReplayStep, &Bucket),
    outputs: &StepOutputs,
    kept: &StepOutputs,
) -> Vec<(u32, u32, u32)> {
    let rows = &step.columns.rows;
    rows.calls
        .iter()
        .filter_map(|call| {
            let last_row = call.rows.end.checked_sub(1)? as usize;
            let logits_row = match bucket.is_decode() {
                true => usize::try_from(*rows.query_offsets.get(last_row + 1)? - 1).ok()?,
                false => last_row,
            };
            Some((
                call.slot,
                *outputs.chosen.get(logits_row)?,
                *kept.chosen.get(logits_row)?,
            ))
        })
        .collect()
}

/// Queues async DtoH copies of `chosen`, `logits` (sliced to the leading `active_rows` out of
/// `bucket_logits` when `scored`, excluding padding rows on serving-aligned buckets), and (when
/// `speculates`) the whole `future` and `lengths` tables into `readback`'s reusable page-locked
/// host buffer on `stream`, behind the step's forward and ahead of the step's single stream sync.
fn queue_probe_readback(
    background: &Background,
    runner: &step::ModelRunner,
    stream: &Stream,
    readback: &mut PinnedReadback,
    (chosen, logits): (&Tensor, &Tensor),
    (active_rows, bucket_logits): (usize, usize),
    (scored, speculates): (bool, bool),
) -> crate::error::Result<StagedReadback> {
    let tensor_lease = |tensor: &Tensor| -> crate::error::Result<(platform::Lease, usize)> {
        if !tensor.is_contiguous() {
            return Err(crate::error::Error::Invariant(
                "a sanitizer step's outputs are not contiguous".into(),
            ));
        }
        let bytes = tensor
            .dtype()
            .storage_bytes(tensor.elem_count())
            .ok_or_else(|| {
                crate::error::Error::Invariant("a sanitizer output's size overflows".into())
            })?;
        let lease = crate::runner::span(tensor, bytes as u64)?;
        Ok((lease, bytes))
    };

    let (chosen_src, chosen_len) = tensor_lease(chosen)?;
    let mut total = chosen_len;

    let logits_lease = if scored {
        let (src, len) = tensor_lease(logits)?;
        if bucket_logits == 0 || active_rows > bucket_logits || !len.is_multiple_of(bucket_logits) {
            return Err(crate::error::Error::Invariant(format!(
                "sanitizer logits shape mismatch: bytes={len}, active_rows={active_rows}, bucket_logits={bucket_logits}"
            )));
        }
        let active_len = (len / bucket_logits) * active_rows;
        let src = if active_len < len {
            src.slice(0, active_len as u64)?
        } else {
            src
        };
        let offset = total.next_multiple_of(16);
        total = offset + active_len;
        Some((src, (offset, active_len, logits.dtype())))
    } else {
        None
    };

    let state_leases = if speculates {
        let (future_src, future_stride, future_width, lengths_src) = runner.probe_state_leases()?;
        let future_offset = total.next_multiple_of(16);
        let future_len = future_src.bytes() as usize;
        let lengths_offset = (future_offset + future_len).next_multiple_of(16);
        let lengths_len = lengths_src.bytes() as usize;
        total = lengths_offset + lengths_len;
        Some((
            future_src,
            lengths_src,
            (
                future_offset,
                future_stride,
                future_width,
                lengths_offset,
                lengths_len,
            ),
        ))
    } else {
        None
    };

    let pinned = readback.ensure(background, total)?;
    let dst = pinned.lease();
    if platform::trace::wants("issue") {
        let mut written: Vec<&platform::Lease> = Vec::with_capacity(4);
        written.push(&chosen_src);
        if let Some((logits_src, _)) = &logits_lease {
            written.push(logits_src);
        }
        if let Some((future_src, lengths_src, _)) = &state_leases {
            written.push(future_src);
            written.push(lengths_src);
        }
        platform::trace::try_step_outputs(stream, &written)?;
    }
    let mut batch = platform::CopyBatch::new();
    batch.push(dst.slice(0, chosen_len as u64)?, chosen_src)?;
    let logits_meta = if let Some((logits_src, meta)) = logits_lease {
        let (offset, len, _) = meta;
        batch.push(dst.slice(offset as u64, len as u64)?, logits_src)?;
        Some(meta)
    } else {
        None
    };
    let state = if let Some((future_src, lengths_src, meta)) = state_leases {
        let (future_offset, _, _, lengths_offset, lengths_len) = meta;
        batch.push(
            dst.slice(future_offset as u64, future_src.bytes())?,
            future_src,
        )?;
        batch.push(
            dst.slice(lengths_offset as u64, lengths_len as u64)?,
            lengths_src,
        )?;
        Some(meta)
    } else {
        None
    };
    let issued = batch.submit(stream)?;
    Ok(StagedReadback {
        pinned,
        issued,
        chosen_len,
        logits: logits_meta,
        state,
    })
}

/// Decodes a synchronized [`StagedReadback`] from its page-locked host buffer into
/// [`StepOutputs`], converting large BF16/F16 logits buffers in parallel across bounded threads.
fn decode_probe_readback(
    runner: &step::ModelRunner,
    staged: StagedReadback,
    rows: usize,
    scored: bool,
    step_slots: &[i32],
) -> Result<StepOutputs> {
    // `run_shadow_eager` already synchronized the stream, so releasing `issued` completes at once
    // and returns every copy lease before reading the pinned buffer.
    staged.issued.wait()?;
    // SAFETY: the stream synchronized before `staged.issued.wait()` returned, so no device DMA
    // writes `staged.pinned` while we read it.
    let raw = unsafe { staged.pinned.as_slice() };
    let chosen_bytes = &raw[..staged.chosen_len];

    let chosen: Vec<u32> = chosen_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(rows)
        .map(|word| u32::from_ne_bytes(*word))
        .collect();
    let logits = match staged.logits {
        None => Vec::new(),
        Some((offset, len, dtype)) => {
            let logits_bytes = &raw[offset..offset + len];
            match dtype {
                DType::F32 => {
                    let count = logits_bytes.len() / 4;
                    let mut out = vec![0.0_f32; count];
                    bytemuck::cast_slice_mut::<f32, u8>(&mut out)
                        .copy_from_slice(&logits_bytes[..count * 4]);
                    out
                }
                DType::BF16 => {
                    decode_half_logits(logits_bytes, |bits| bf16::from_bits(bits).to_f32())
                }
                DType::F16 => {
                    decode_half_logits(logits_bytes, |bits| f16::from_bits(bits).to_f32())
                }
                other => {
                    return Err(crate::error::Error::Invariant(format!(
                        "a sanitizer step's logits have unsupported dtype {other:?}"
                    ))
                    .into());
                }
            }
        }
    };

    let mut futures = Vec::new();
    let mut lengths = Vec::new();
    if let Some((future_offset, future_stride, future_width, lengths_offset, lengths_len)) =
        staged.state
    {
        let future_bytes = &raw[future_offset..lengths_offset];
        let lengths_bytes = &raw[lengths_offset..lengths_offset + lengths_len];
        let future_words: &[u32] = bytemuck::cast_slice(future_bytes);
        let length_words: &[i32] = bytemuck::cast_slice(lengths_bytes);
        futures.reserve(step_slots.len());
        lengths.reserve(step_slots.len());
        for &slot in step_slots {
            let slot = u32::try_from(slot).context("a replay slot past u32")?;
            let row = runner.probe_slot_row(slot)?;
            let start = row * future_stride;
            let row_slice = future_words
                .get(start..start + future_width)
                .with_context(|| format!("replay future row {row} out of bounds"))?;
            futures.push(row_slice.to_vec());
            let len_i32 = *length_words
                .get(row)
                .with_context(|| format!("replay length row {row} out of bounds"))?;
            let len = u32::try_from(len_i32).map_err(|_| {
                crate::error::Error::Invariant(format!("slot {slot} holds a length of {len_i32}"))
            })?;
            lengths.push(len);
        }
    }

    Ok(StepOutputs {
        rows,
        chosen,
        logits,
        futures,
        lengths,
        scored,
        // Placed by `run_replay_steps`, which mirrors what the run fed each slot.
        places: Vec::new(),
        inputs: Vec::new(),
    })
}

/// Converts a contiguous slice of 16-bit floating-point logits into `Vec<f32>`, fanning out across
/// bounded host threads for multi-row replay steps (e.g. 4 × 248K elements).
fn decode_half_logits(bytes: &[u8], convert: impl Fn(u16) -> f32 + Sync) -> Vec<f32> {
    let pairs = bytes.as_chunks::<2>().0;
    let count = pairs.len();
    let mut out = vec![0.0_f32; count];
    if count < 524_288 {
        for (dst, half) in out.iter_mut().zip(pairs) {
            *dst = convert(u16::from_ne_bytes(*half));
        }
        return out;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 8);
    let chunk = count.div_ceil(threads);
    let work = std::sync::Mutex::new(out.chunks_mut(chunk).zip(pairs.chunks(chunk)));
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        for _ in 1..threads {
            let work = &work;
            let convert = &convert;
            if let Ok(handle) = std::thread::Builder::new()
                .name("sanitizer-logits".to_owned())
                .spawn_scoped(scope, move || {
                    while let Some((dst_chunk, src_chunk)) = service::lock(work).next() {
                        for (dst, half) in dst_chunk.iter_mut().zip(src_chunk) {
                            *dst = convert(u16::from_ne_bytes(*half));
                        }
                    }
                })
            {
                handles.push(handle);
            }
        }
        // The calling thread also participates so even if all helper spawns fail under tight OS
        // thread limits every chunk still decodes cleanly without panicking.
        while let Some((dst_chunk, src_chunk)) = service::lock(&work).next() {
            for (dst, half) in dst_chunk.iter_mut().zip(src_chunk) {
                *dst = convert(u16::from_ne_bytes(*half));
            }
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
    out
}

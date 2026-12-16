//! `Route`: a node's workers and peer links by worker group, as the engine hands them a
//! group's jobs.
//!
//! A scheduler addresses a batch, a completion of the buffer pool and a request to stamp by
//! worker group ([`GroupId`]), never by device. A node's devices are each a rank of one worker
//! group, and a group may have ranks on other hosts, which the engine processes there serve
//! through a peer link ([`Remote`]). This is the one place a group's jobs are passed to its
//! ranks, so a scheduler never needs to know how many devices or processes it drives:
//!
//! - **Every job goes to every rank.** A batch, a completion to map and requests to stamp are
//!   passed to each of the group's workers on this node and to each peer link that
//!   holds its other ranks, and their submissions are joined into one that completes when every
//!   rank's did ([`Submission::joined`]): a stamp is the largest over the ranks, a copy's
//!   `Finish` failed when it failed on any rank, and a call failed when any rank that ran it
//!   responded to it as failed. A rank, or a peer's process, none of whose runners serves a batch's
//!   phase passes its number.
//! - **Numbers.** A batch reads and writes the group's device block tables, so the group
//!   numbers them, from 1, in the order it hands them to its ranks. The number is the
//!   group's for every rank; a peer's ranks take the number the scheduler node sent. Each rank
//!   states the numbers it has ended to the group's [`Watermark`], whose smallest over the ranks
//!   is the group's `completed`.
//! - **One order.** A group's jobs are passed under one lock, so every rank's queue holds them in
//!   the same order: the order their collectives need.
//! - **Table positions.** The completions to map and the requests to stamp are the group's
//!   table jobs, which the group numbers from 1 in the order it hands them
//!   ([`TableOrder`]). A batch is handed with the position of the last table job it reads the
//!   tables behind: the last that gave or took entries of a slot its rows run on, the last
//!   requests stamped, and the last copy or move queued, which a batch starts and carries. A
//!   rank runs the batch once it applied that job, and the batch starts the copies and carries
//!   the moves queued up to it, so every rank runs a batch over the same entries of its rows and
//!   with the same copies and moves, while table jobs the batch does not read (a `Freed`,
//!   another slot's pages) are applied before or after it as each rank finds time. Requests to
//!   stamp are handed with the number of the last batch handed before them, and a rank applies
//!   them once it launched that batch, so every batch that may read the entries they take away
//!   launched first and their stamp covers it (`crate::worker::queue`, "Two lanes").
//! - **Generations.** A generation's switch, the switch of some of its buckets ahead of the
//!   others, its commit and its rollback reach every rank of every group, this node's workers
//!   and once each peer link, under every group's lock: each rank takes them between the same
//!   two jobs of each of its groups, and a peer's far end hands them to its ranks in the order
//!   they arrived. They take no number: they address no device block table. Whether buckets are
//!   ready to switch is asked of every rank too ([`Route::ready`]), outside every group's order.
//! - **A rank alone.** A batch whose rows name a rank ([`crate::batch::MediaRow::rank`], among this
//!   node's workers of the group), such as an audio decode, needs no other rank: the named rank
//!   runs it, and every other rank, here or on a peer, passes its number. A video decode round
//!   names none: every rank of the group that serves its phase runs it and decodes its share of
//!   the round's units (`runners::decoder`). A rank whose runners do not serve the batch's phase
//!   passes it too.
//! - **Host work where its blocks lie.** A batch of a host phase (an image's encoding for a
//!   token request, [`crate::batch::StepMode::is_host`]) is work of the host, not of a rank's
//!   device. A batch whose rows name no rank runs on one rank of each process that runs it, the
//!   first of the process's workers of the group that serves its phase, as if its rows named
//!   that rank, and every other rank passes its number. A video encode round runs in every
//!   process that holds ranks of the group ([`crate::batch::StepMode::is_dealt`]): each encodes the
//!   units its own ranks decoded, which no other process reaches, into their encoded blocks
//!   there; a process none of whose workers serves the phase passes it. Every other host batch
//!   runs once: here when a worker of this node serves its phase, otherwise on the group's
//!   first peer link, the other links passing it. Its rows then start no copy, as no batch one
//!   rank runs alone does; a host batch with no rows is every rank's and runs the copies. A
//!   call of a media request ([`crate::batch::MediaRow::record`]) is no host work: every rank of
//!   the group takes it, and the ranks of the block that computes its function compute it.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use crossbeam_channel::Receiver;
use hlse_core::executor::Sequencer;

use super::messages::MainProcessRequest;
use crate::batch::ScheduleOutput;
use crate::scheduler::Mapping;
use storage::runtime::{Completion, GroupId, Request};

use super::peers::{PeerSlotAsk, PrepareCallback, Remote};
use crate::worker::capture::{ColdNotify, Key};
use crate::worker::completion::{ColdAck, ColdInstallAck, ColdInstallAction, Status, Submission};
use crate::worker::{Error, Result};
use crate::worker::{
    PassGate, PrepareGate, PrepareOutcome, PrepareTicket, Watermark, Worker, alone,
};
use service::lock;

type ColdItem = (GroupId, u64, Key);

enum ColdRoundPhase {
    /// Waiting for all ranks' `ColdReady`, Phase-1 `StageCold`, or Phase-2 `Activate` / permanent
    /// discard. Duplicate `ColdAdmitted` notifications from sibling ranks during these phases
    /// belong to the same round and are coalesced without scheduling a phantom follow-up round.
    Active,
    /// Broadcasting non-permanent `InstallCold(Discard { permanent: false })`. Tracks participant
    /// indices whose `Discard` has already completed: any late round-N `ColdAdmitted` from a peer
    /// that has not yet finished `Discard` is coalesced (FIFO before its `Discard` reply), while a
    /// genuine round-(N+1) `ColdAdmitted` emitted by a rank AFTER its `Discard` completed sets
    /// `requeue = true` so the fresh recapture starts as soon as all ranks finish discarding.
    Discarding {
        discard_done: BTreeSet<usize>,
        requeue: bool,
    },
}

#[derive(Default)]
struct ColdPending {
    in_flight: BTreeMap<ColdItem, ColdRoundPhase>,
}

/// Shared state for the threadless, event-driven [`LazyCaptureCoordinator`].
///
/// Holds ONLY [`Weak`] references to groups so dropping [`Route`] releases every strong
/// `Arc<Group>`, `Arc<Worker>`, and `Arc<Remote>` immediately with zero detached waiter threads.
/// Each admitted `(group, generation, key)` runs its own independent three-stage atomic completion
/// chain (`ColdReady -> StageCold -> Activate/Discard`) with zero head-of-line blocking across
/// shapes or groups.
struct ColdCoordinatorState {
    groups: BTreeMap<GroupId, Weak<Group>>,
    pending: Mutex<ColdPending>,
    idle: Condvar,
    stopped: AtomicBool,
}

impl ColdCoordinatorState {
    fn admit(self: &Arc<Self>, participant: usize, entry: ColdItem) {
        if self.stopped.load(Ordering::Acquire) {
            return;
        }
        {
            let mut pending = lock(&self.pending);
            match pending.in_flight.get_mut(&entry) {
                None => {
                    pending
                        .in_flight
                        .insert(entry.clone(), ColdRoundPhase::Active);
                }
                Some(ColdRoundPhase::Active) => return,
                Some(ColdRoundPhase::Discarding {
                    discard_done,
                    requeue,
                }) => {
                    if discard_done.contains(&participant) {
                        *requeue = true;
                    }
                    return;
                }
            }
        }
        self.start_ready(entry);
    }

    fn start_ready(self: &Arc<Self>, entry: ColdItem) {
        if self.stopped.load(Ordering::Acquire) {
            self.finish_entry(&entry);
            return;
        }
        let Some(group) = self.groups.get(&entry.0).and_then(Weak::upgrade) else {
            self.finish_entry(&entry);
            return;
        };
        let ready = group.cold_ready(entry.1, entry.2.clone());
        // Release the strong `Arc<Group>` immediately before attaching any completion callback.
        drop(group);

        match ready {
            Ok(submission) => {
                let state = Arc::clone(self);
                submission.on_complete(move |status| state.on_cold_ready(entry, status));
            }
            Err(error) => {
                tracing::warn!(
                    group = entry.0.0,
                    generation = entry.1,
                    runner = entry.2.0,
                    bucket = %entry.2.1,
                    %error,
                    "failed to query multi-rank cold capture readiness; discarding stashed graphs"
                );
                self.dispatch_install(entry, ColdInstallAction::Discard { permanent: false });
            }
        }
    }

    fn on_cold_ready(
        self: Arc<Self>,
        entry: ColdItem,
        status: Status<(crate::batch::BatchOutput, Vec<Request>), crate::worker::completion::Fault>,
    ) {
        if self.stopped.load(Ordering::Acquire) {
            self.finish_entry(&entry);
            return;
        }
        match status {
            Status::Success(_) => {
                let Some(group) = self.groups.get(&entry.0).and_then(Weak::upgrade) else {
                    self.finish_entry(&entry);
                    return;
                };
                let staged = group.stage_cold(entry.1, entry.2.clone());
                drop(group);
                match staged {
                    Ok(ack) => {
                        let state = Arc::clone(&self);
                        ack.on_complete(move |outcome| state.on_stage_done(entry, outcome));
                    }
                    Err(error) => {
                        tracing::warn!(
                            group = entry.0.0,
                            generation = entry.1,
                            runner = entry.2.0,
                            bucket = %entry.2.1,
                            %error,
                            "failed to broadcast Phase-1 cold graph staging; discarding stashes"
                        );
                        self.dispatch_install(
                            entry,
                            ColdInstallAction::Discard { permanent: false },
                        );
                    }
                }
            }
            Status::Failed(fault) => {
                tracing::warn!(
                    group = entry.0.0,
                    generation = entry.1,
                    runner = entry.2.0,
                    bucket = %entry.2.1,
                    %fault,
                    "multi-rank cold capture failed permanently on at least one rank; discarding \
                     stashed cold graphs so all ranks continue eagerly"
                );
                self.dispatch_install(entry, ColdInstallAction::Discard { permanent: true });
            }
            Status::Cancelled => {
                // Transient memory pressure retry exhaustion or in-flight generation cancellation:
                // discard any sibling rank stashes without writing a permanent failure tombstone.
                self.dispatch_install(entry, ColdInstallAction::Discard { permanent: false });
            }
        }
    }

    fn on_stage_done(self: Arc<Self>, entry: ColdItem, ack: ColdInstallAck) {
        if self.stopped.load(Ordering::Acquire) {
            self.finish_entry(&entry);
            return;
        }
        match ack {
            ColdInstallAck::Installed => {
                self.dispatch_install(entry, ColdInstallAction::Activate);
            }
            ColdInstallAck::Dropped => {
                tracing::warn!(
                    group = entry.0.0,
                    generation = entry.1,
                    runner = entry.2.0,
                    bucket = %entry.2.1,
                    "at least one rank reported Dropped during Phase-1 cold graph staging; \
                     aborting activation across all ranks"
                );
                self.dispatch_install(entry, ColdInstallAction::Discard { permanent: false });
            }
        }
    }

    fn dispatch_install(self: &Arc<Self>, entry: ColdItem, action: ColdInstallAction) {
        if self.stopped.load(Ordering::Acquire) {
            self.finish_entry(&entry);
            return;
        }
        if matches!(action, ColdInstallAction::Discard { permanent: false }) {
            let mut pending = lock(&self.pending);
            if let Some(phase) = pending.in_flight.get_mut(&entry) {
                *phase = ColdRoundPhase::Discarding {
                    discard_done: BTreeSet::new(),
                    requeue: false,
                };
            }
        }
        let Some(group) = self.groups.get(&entry.0).and_then(Weak::upgrade) else {
            self.finish_entry(&entry);
            return;
        };
        // Hold a caller reference (`+1`) in `remaining` while `install_cold_with` holds
        // `group.next` so every local worker's `on_complete` callback is subscribed strictly
        // BEFORE `group.next` unlocks (blocking any subsequent batch from enqueueing before
        // `on_complete` is bound) while ensuring `finish_entry` / `start_ready` never runs
        // reentrantly under `group.next`.
        let remaining = Arc::new(AtomicUsize::new(1));
        let installed = group.install_cold_with(
            entry.1,
            entry.2.clone(),
            action,
            |participant, submission| {
                remaining.fetch_add(1, Ordering::AcqRel);
                let state = Arc::clone(self);
                let entry = entry.clone();
                let remaining = Arc::clone(&remaining);
                submission.on_complete(move |_| {
                    state.on_install_part_done(&entry, participant, &remaining);
                });
            },
        );
        drop(group);

        if let Err(error) = installed {
            tracing::warn!(
                group = entry.0.0,
                generation = entry.1,
                runner = entry.2.0,
                bucket = %entry.2.1,
                ?action,
                %error,
                "failed to broadcast ordered cold graph install/discard action"
            );
        }
        if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.finish_entry(&entry);
        }
    }

    fn on_install_part_done(
        self: &Arc<Self>,
        entry: &ColdItem,
        participant: usize,
        remaining: &AtomicUsize,
    ) {
        {
            let mut pending = lock(&self.pending);
            if let Some(ColdRoundPhase::Discarding { discard_done, .. }) =
                pending.in_flight.get_mut(entry)
            {
                discard_done.insert(participant);
            }
        }
        if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.finish_entry(entry);
        }
    }

    fn finish_entry(self: &Arc<Self>, entry: &ColdItem) {
        let restart = {
            let mut pending = lock(&self.pending);
            let removed = pending.in_flight.remove(entry);
            let should_requeue = !self.stopped.load(Ordering::Acquire)
                && matches!(
                    removed,
                    Some(ColdRoundPhase::Discarding { requeue: true, .. })
                );
            if should_requeue {
                pending
                    .in_flight
                    .insert(entry.clone(), ColdRoundPhase::Active);
                true
            } else {
                // Always wake condvar waiters when an entry finishes so per-group waiters
                // (`wait_settled_for`) unblock immediately even while sibling groups remain active.
                self.idle.notify_all();
                false
            }
        };
        if restart {
            self.start_ready(entry.clone());
        }
    }
}

/// Threadless, event-driven cold-bucket activation coordinator for all multi-rank [`Route`] groups
/// (single-node multi-rank TP, local+remote multi-node TP, and remote-only multi-node TP).
struct LazyCaptureCoordinator {
    state: Arc<ColdCoordinatorState>,
}

impl LazyCaptureCoordinator {
    fn new(groups: BTreeMap<GroupId, Weak<Group>>) -> Self {
        Self {
            state: Arc::new(ColdCoordinatorState {
                groups,
                pending: Mutex::new(ColdPending::default()),
                idle: Condvar::new(),
                stopped: AtomicBool::new(false),
            }),
        }
    }

    fn notifier(&self, group: GroupId, participant: usize) -> ColdNotify {
        let state = Arc::clone(&self.state);
        Arc::new(move |generation: u64, key: Key| {
            state.admit(participant, (group, generation, key));
        })
    }

    #[cfg(test)]
    fn wait_settled(&self) {
        let mut pending = lock(&self.state.pending);
        while !pending.in_flight.is_empty() && !self.state.stopped.load(Ordering::Acquire) {
            pending = service::wait(&self.state.idle, pending);
        }
    }

    #[cfg(test)]
    fn wait_settled_for(&self, group: GroupId) {
        let mut pending = lock(&self.state.pending);
        while pending.in_flight.keys().any(|(g, _, _)| *g == group)
            && !self.state.stopped.load(Ordering::Acquire)
        {
            pending = service::wait(&self.state.idle, pending);
        }
    }
}

impl Drop for LazyCaptureCoordinator {
    fn drop(&mut self) {
        self.state.stopped.store(true, Ordering::Release);
        {
            let mut pending = lock(&self.state.pending);
            for phase in pending.in_flight.values_mut() {
                if let ColdRoundPhase::Discarding { requeue, .. } = phase {
                    *requeue = false;
                }
            }
        }
        self.state.idle.notify_all();
    }
}

/// Monotonic process-unique identifier generator for [`Route`] instances (used by
/// `SanitizerSlotRegistry` for idempotent per-route fencing and mid-switch close handoff).
static NEXT_ROUTE_ID: AtomicU64 = AtomicU64::new(1);

/// A node's workers and peer links, by worker group, as the engine hands them its jobs.
pub struct Route {
    id: u64,
    groups: Vec<Arc<Group>>,
    /// Coupled group sets (such as independent DP groups sharing one expert union) whose members
    /// must enter coordinated `Job::SanitizerSlot` barriers together even when a sanitizer overlaps
    /// only a subset of their GPUs.
    coupled_groups: Vec<BTreeSet<GroupId>>,
    /// Active peer-side prepare gates for incoming `MainProcessRequest::SanitizerSlot` requests,
    /// keyed by sanitizer slot `token`.
    sanitizer_prepared: Arc<Mutex<BTreeMap<u64, Arc<PrepareGate>>>>,
    /// The sanitizer slots this scheduler node enqueued for sanitizers on its peers' hosts
    /// ([`Self::serve_peer_slot_asks`]), by token, each until the asking sanitizer decides it.
    /// A slot still held when the route drops aborts.
    asked_slots: Mutex<BTreeMap<u64, PreparedSanitizerSlot>>,
    /// Whether the route still serves its peers' sanitizer slot asks. A peer link's thread
    /// handles each ask under this lock, so once [`Self::stop_peer_slot_asks`] took it, no link
    /// thread holds the route or its workers: the engine's close finds them unshared.
    peer_asks_served: Arc<Mutex<bool>>,
    /// Extra cluster-wide GPU collective lease holders bound to this epoch (such as an
    /// `ExpertUnion` coupled holder owned by union rank 0) activated/deactivated with the route.
    extra_leases: Vec<Arc<crate::process::control::collective_lease::CollectiveLeaseHolder>>,
    /// Epoch cancel signal used to interrupt blocking collective lease acquisitions on shutdown.
    cancel: Option<Arc<crate::process::control::host::CancelSignal>>,
    _cold: Option<LazyCaptureCoordinator>,
}

impl Drop for Route {
    fn drop(&mut self) {
        self.deactivate_collective_leases();
        for group in &self.groups {
            for link in &group.remotes {
                link.clear_slot_ask();
            }
        }
        // Detach all cold-admission callbacks from workers and remote links before `self._cold`
        // drops so surviving `Worker` or `Remote` handles retain no stale coordinator callbacks.
        for group in &self.groups {
            let group_id = group.watermark.group();
            for worker in &group.workers {
                worker.set_cold_notifier(None);
            }
            for link in &group.remotes {
                link.clear_cold_admitted(group_id);
            }
        }
    }
}

/// The positions of one worker group's table jobs (module documentation, "Table positions"),
/// kept under the lock that orders the group's jobs. A process whose ranks take the jobs
/// another process handed numbers them in the order they arrive, which is the order they were
/// handed in, so every process of a group states the same positions.
#[derive(Default)]
struct TableOrder {
    /// The position of the last table job handed.
    last: u64,
    /// By slot, the position of the last table job that gave entries under the slot.
    slots: HashMap<u32, u64>,
    /// The position of the last table job every later batch reads the tables behind: requests
    /// stamped, which take entries away from the slots of their owners, or a copy or a move
    /// queued, which a later batch starts or carries.
    every: u64,
}

impl TableOrder {
    /// Numbers the map of `completion` under `slot` and returns its position.
    fn map(&mut self, slot: u32, completion: &Completion) -> u64 {
        self.last += 1;

        match completion {
            // No batch reads what a `Freed` or `Undone` changes: the translations of places pages left.
            Completion::Freed { .. } | Completion::Undone { .. } => {}
            Completion::Copy { .. } | Completion::Move { .. } | Completion::Repoint { .. } => {
                self.every = self.last
            }
            _ => {
                self.slots.insert(slot, self.last);
            }
        }
        self.last
    }

    /// Numbers requests to stamp and returns their position.
    fn stamp(&mut self) -> u64 {
        self.last += 1;
        self.every = self.last;
        self.last
    }

    /// The position of the last table job handed that `batch` reads the tables behind.
    fn behind(&self, batch: &ScheduleOutput) -> u64 {
        let rows = batch.columns.rows.calls.iter().map(|call| call.slot);
        let restores = batch.columns.state_copies.iter().map(|copy| copy.slot);
        let media = batch.media.iter().map(|row| row.slot);
        let started = batch.new_slots.iter().map(|slot| slot.slot);

        rows.chain(restores)
            .chain(media)
            .chain(started)
            .filter_map(|slot| self.slots.get(&slot).copied())
            .fold(self.every, u64::max)
    }
}

/// Serialized sequencing state of one worker group.
struct GroupOrder {
    sequencer: Sequencer,
    tables: TableOrder,
    /// Set once a fan-out fails after already dispatching to at least one rank; subsequent
    /// operations fail fast instead of deadlocking collectives on diverged rank sequence numbers.
    faulted: Option<String>,
}

impl GroupOrder {
    fn new() -> Self {
        Self {
            sequencer: Sequencer::new(),
            tables: TableOrder::default(),
            faulted: None,
        }
    }

    fn ensure_healthy(&self, group: GroupId) -> Result<()> {
        if let Some(reason) = &self.faulted {
            return Err(Error::transport(format!(
                "worker group {} is faulted after partial dispatch: {reason}",
                group.0
            )));
        }
        Ok(())
    }

    fn mark_faulted(&mut self, reason: &Error) {
        self.faulted.get_or_insert_with(|| reason.to_string());
    }
}

/// Cross-host Phase-1/Phase-2 batch release coordinator held by the scheduler node for one
/// coordinated multi-host batch (`participating_hosts > 1`).
///
/// Tracks readiness across all participating local workers and remote peer links. Only once every
/// party reports Phase-1 preparation success does it broadcast [`PrepareOutcome::Proceed`] to all
/// local workers and send `ReleaseBatch { proceed: true }` to all participating remote peers. The
/// first failure (prepare error, dispatch failure, disconnect, or worker close) atomically decides
/// [`PrepareOutcome::Abort`] and notifies all waiting local workers and already-dispatched peers.
struct BatchBarrier {
    group: GroupId,
    sequence: u64,
    gate: Arc<PrepareGate>,
    state: Mutex<BatchBarrierState>,
}

struct BatchBarrierState {
    remaining: usize,
    dispatched: Vec<Arc<Remote>>,
    decision: Option<PrepareOutcome>,
}

impl BatchBarrier {
    fn new(group: GroupId, sequence: u64, parties: usize) -> Arc<Self> {
        Arc::new_cyclic(|weak: &Weak<Self>| {
            let weak_barrier = Weak::clone(weak);
            let gate = PrepareGate::with_on_abort(move |reason| {
                if let Some(barrier) = weak_barrier.upgrade() {
                    barrier.abort(reason);
                }
            });
            Self {
                group,
                sequence,
                gate,
                state: Mutex::new(BatchBarrierState {
                    remaining: parties,
                    dispatched: Vec::new(),
                    decision: None,
                }),
            }
        })
    }

    fn register_remote(&self, link: Arc<Remote>) {
        let immediate = {
            let mut state = lock(&self.state);
            if let Some(decision) = state.decision.clone() {
                Some((link, decision))
            } else {
                state.dispatched.push(link);
                None
            }
        };
        if let Some((link, decision)) = immediate {
            self.send_release(&link, &decision);
        }
    }

    /// Linearizes the terminal decision on `self.gate` (the single source of truth shared with
    /// local workers and `Queue::{wait_prepare, begin_close}`), commits that winning decision to
    /// `self.state`, and broadcasts `ReleaseBatch` to every dispatched remote peer without ever
    /// nesting `gate.state` and `self.state`.
    fn settle(&self, proposed: PrepareOutcome) {
        let (winning, _) = self.gate.settle(proposed);
        let release = {
            let mut state = lock(&self.state);
            if state.decision.is_some() {
                return;
            }
            state.decision = Some(winning.clone());
            std::mem::take(&mut state.dispatched)
        };
        for link in release {
            self.send_release(&link, &winning);
        }
    }

    fn report_ok(&self) {
        let ready = {
            let mut state = lock(&self.state);
            if state.decision.is_some() {
                return;
            }
            state.remaining = state.remaining.saturating_sub(1);
            state.remaining == 0
        };
        if ready {
            self.settle(PrepareOutcome::Proceed);
        }
    }

    fn abort(&self, reason: String) {
        self.settle(PrepareOutcome::Abort(reason));
    }

    fn send_release(&self, link: &Remote, outcome: &PrepareOutcome) {
        match outcome {
            PrepareOutcome::Proceed => link.release_batch(self.group, self.sequence, true, None),
            PrepareOutcome::Abort(reason) => {
                link.release_batch(self.group, self.sequence, false, Some(reason.clone()));
            }
        }
    }
}

/// Peer-host Phase-1 aggregator for one coordinated batch received from the scheduler node: waits
/// for every participating local worker on this host to finish preparation before reporting
/// `BatchPrepared { ok: true }`, or immediately aborts sibling local workers and reports
/// `BatchPrepared { ok: false }` on the first local preparation failure.
struct HostPrepare {
    prepared: Arc<Mutex<BTreeMap<u64, Arc<PrepareGate>>>>,
    sequence: u64,
    gate: Arc<PrepareGate>,
    state: Mutex<HostPrepareState>,
}

struct HostPrepareState {
    remaining: usize,
    on_prepared: Option<PrepareCallback>,
}

impl HostPrepare {
    fn new(
        prepared: Arc<Mutex<BTreeMap<u64, Arc<PrepareGate>>>>,
        sequence: u64,
        parties: usize,
        on_prepared: PrepareCallback,
    ) -> Arc<Self> {
        Arc::new_cyclic(|weak: &Weak<Self>| {
            let weak_peer = Weak::clone(weak);
            let gate = PrepareGate::with_on_abort(move |reason| {
                if let Some(peer) = weak_peer.upgrade() {
                    peer.abort(reason);
                }
            });
            Self {
                prepared,
                sequence,
                gate,
                state: Mutex::new(HostPrepareState {
                    remaining: parties,
                    on_prepared: Some(on_prepared),
                }),
            }
        })
    }

    fn report_ok(&self) {
        let callback = {
            let mut state = lock(&self.state);
            if state.on_prepared.is_none() {
                return;
            }
            state.remaining = state.remaining.saturating_sub(1);
            if state.remaining > 0 {
                return;
            }
            state.on_prepared.take()
        };
        let Some(callback) = callback else {
            return;
        };
        // Re-check `self.gate` after claiming `on_prepared`: if a sibling local worker's
        // `Queue::{wait_prepare, begin_close}` already aborted the gate before `on_abort`
        // reached `HostPrepare::abort`, report `ok: false` so the scheduler node never releases
        // remote hosts into a collective while a local peer worker already exited.
        if let Some(reason) = self.gate.abort_reason() {
            lock(&self.prepared).remove(&self.sequence);
            callback(false, Some(reason));
        } else {
            callback(true, None);
        }
    }

    fn abort(&self, reason: String) {
        let callback = lock(&self.state).on_prepared.take();
        self.gate.abort(reason.clone());
        lock(&self.prepared).remove(&self.sequence);
        if let Some(callback) = callback {
            callback(false, Some(reason));
        }
    }
}

/// External-release Phase-1/Phase-2 barrier for one coordinated [`Route::prepare_sanitizer_slot`]
/// spanning one or more overlapping worker groups and remote peer hosts.
///
/// Unlike [`BatchBarrier`] (which settles `Proceed` automatically when `remaining == 0`),
/// `SanitizerBarrier` tells `on_phase1` once every local worker and remote peer reports Phase-1
/// readiness, or that Phase 1 aborted, so the sanitizer coordinator can synchronize cluster-wide
/// commit across multiple routes/hosts before calling [`PreparedSanitizerSlot::proceed`] or
/// [`PreparedSanitizerSlot::abort`].
struct SanitizerBarrier {
    token: u64,
    gate: Arc<PrepareGate>,
    state: Mutex<SanitizerBarrierState>,
}

/// What a [`SanitizerBarrier`] tells of its Phase 1, once: that every party parked at the slot,
/// or why it aborted first. It is called outside the barrier's lock.
type Phase1Told = Box<dyn FnOnce(std::result::Result<(), String>) + Send>;

struct SanitizerBarrierState {
    remaining: usize,
    dispatched: Vec<Arc<Remote>>,
    decision: Option<PrepareOutcome>,
    on_phase1: Option<Phase1Told>,
}

impl SanitizerBarrier {
    fn new(token: u64, parties: usize, on_phase1: Phase1Told) -> Arc<Self> {
        Arc::new_cyclic(|weak: &Weak<Self>| {
            let weak_barrier = Weak::clone(weak);
            let gate = PrepareGate::with_on_abort(move |reason| {
                if let Some(barrier) = weak_barrier.upgrade() {
                    barrier.abort(reason);
                }
            });
            Self {
                token,
                gate,
                state: Mutex::new(SanitizerBarrierState {
                    remaining: parties,
                    dispatched: Vec::new(),
                    decision: None,
                    on_phase1: Some(on_phase1),
                }),
            }
        })
    }

    fn register_remote(&self, link: Arc<Remote>) {
        let immediate = {
            let mut state = lock(&self.state);
            if let Some(decision) = state.decision.clone() {
                Some((link, decision))
            } else {
                state.dispatched.push(link);
                None
            }
        };
        if let Some((link, decision)) = immediate {
            self.send_release(&link, &decision);
        }
    }

    fn settle(&self, proposed: PrepareOutcome) {
        let (winning, _) = self.gate.settle(proposed);
        let (release, notify_err) = {
            let mut state = lock(&self.state);
            if state.decision.is_some() {
                return;
            }
            state.decision = Some(winning.clone());
            let notify_err = match &winning {
                PrepareOutcome::Abort(reason) => {
                    state.on_phase1.take().map(|told| (told, reason.clone()))
                }
                PrepareOutcome::Proceed => {
                    drop(state.on_phase1.take());
                    None
                }
            };
            (std::mem::take(&mut state.dispatched), notify_err)
        };
        if let Some((told, reason)) = notify_err {
            told(Err(reason));
        }
        for link in release {
            self.send_release(&link, &winning);
        }
    }

    fn report_ok(&self) {
        let told = {
            let mut state = lock(&self.state);
            if state.decision.is_some() {
                return;
            }
            state.remaining = state.remaining.saturating_sub(1);
            if state.remaining == 0 {
                state.on_phase1.take()
            } else {
                None
            }
        };
        if let Some(told) = told {
            told(Ok(()));
        }
    }

    fn abort(&self, reason: String) {
        self.settle(PrepareOutcome::Abort(reason));
    }

    fn send_release(&self, link: &Remote, outcome: &PrepareOutcome) {
        match outcome {
            PrepareOutcome::Proceed => link.release_sanitizer_slot(self.token, true, None),
            PrepareOutcome::Abort(reason) => {
                link.release_sanitizer_slot(self.token, false, Some(reason.clone()));
            }
        }
    }
}

/// Peer-host Phase-1 aggregator for an incoming `MainProcessRequest::SanitizerSlot`.
struct HostSanitizerPrepare {
    prepared: Arc<Mutex<BTreeMap<u64, Arc<PrepareGate>>>>,
    token: u64,
    gate: Arc<PrepareGate>,
    state: Mutex<HostPrepareState>,
}

impl HostSanitizerPrepare {
    fn new(
        prepared: Arc<Mutex<BTreeMap<u64, Arc<PrepareGate>>>>,
        token: u64,
        parties: usize,
        on_prepared: PrepareCallback,
    ) -> Arc<Self> {
        Arc::new_cyclic(|weak: &Weak<Self>| {
            let weak_peer = Weak::clone(weak);
            let gate = PrepareGate::with_on_abort(move |reason| {
                if let Some(peer) = weak_peer.upgrade() {
                    peer.abort(reason);
                }
            });
            Self {
                prepared,
                token,
                gate,
                state: Mutex::new(HostPrepareState {
                    remaining: parties,
                    on_prepared: Some(on_prepared),
                }),
            }
        })
    }

    fn report_ok(&self) {
        let callback = {
            let mut state = lock(&self.state);
            if state.on_prepared.is_none() {
                return;
            }
            state.remaining = state.remaining.saturating_sub(1);
            if state.remaining > 0 {
                return;
            }
            state.on_prepared.take()
        };
        let Some(callback) = callback else {
            return;
        };
        if let Some(reason) = self.gate.abort_reason() {
            lock(&self.prepared).remove(&self.token);
            callback(false, Some(reason));
        } else {
            callback(true, None);
        }
    }

    fn abort(&self, reason: String) {
        let callback = lock(&self.state).on_prepared.take();
        self.gate.abort(reason.clone());
        lock(&self.prepared).remove(&self.token);
        if let Some(callback) = callback {
            callback(false, Some(reason));
        }
    }
}

/// Handle returned by [`Route::prepare_sanitizer_slot`] holding ZERO `Arc<Route>` or
/// `Arc<Worker>` references (so `Engine::close` always sees unique worker ownership).
///
/// Automatically aborts its [`SanitizerBarrier`] on drop if neither [`Self::proceed`] nor
/// [`Self::abort`] was called, so no serving worker can ever remain parked at `PrepareGate`.
pub(crate) struct PreparedSanitizerSlot {
    barrier: Option<Arc<SanitizerBarrier>>,
    phase1_rx: Receiver<std::result::Result<(), String>>,
    token: u64,
    resolved: bool,
}

impl PreparedSanitizerSlot {
    /// Waits until every overlapping local worker and remote peer reports Phase-1 readiness, any
    /// party aborts, or `cancel_rx` fires (in which case this slot aborts immediately).
    pub(crate) fn wait_phase1(
        &mut self,
        cancel_rx: &Receiver<()>,
    ) -> std::result::Result<(), String> {
        if self.barrier.is_none() {
            return Ok(());
        }
        crossbeam_channel::select! {
            recv(self.phase1_rx) -> msg => match msg {
                Ok(Ok(())) => Ok(()),
                Ok(Err(reason)) => {
                    self.resolved = true;
                    Err(reason)
                }
                Err(_) => {
                    self.resolved = true;
                    Err("sanitizer slot barrier closed before Phase-1 completion".to_owned())
                }
            },
            recv(cancel_rx) -> _ => {
                let reason = "sanitizer slot cancelled before Phase-1 completion".to_owned();
                if let Some(barrier) = self.barrier.take() {
                    barrier.abort(reason.clone());
                }
                self.resolved = true;
                Err(reason)
            }
        }
    }

    /// Releases every participating local worker and remote peer into Phase-2 hardware-fenced
    /// execution, ensuring one host-shared `GroupHold` is attached when `> 1` local ranks share
    /// `self.token`.
    pub(crate) fn proceed(mut self) {
        self.resolved = true;
        let Some(barrier) = self.barrier.take() else {
            return;
        };
        if let Some(slots) = crate::process::control::host::current_sanitizer_slots() {
            slots.ensure_hold_attached(self.token);
        }
        barrier.settle(PrepareOutcome::Proceed);
    }

    /// Aborts Phase-2 execution on all participating local workers and remote peers.
    pub(crate) fn abort(mut self, reason: String) {
        self.resolved = true;
        if let Some(barrier) = self.barrier.take() {
            barrier.abort(reason);
        }
    }
}

impl Drop for PreparedSanitizerSlot {
    fn drop(&mut self) {
        if !self.resolved
            && let Some(barrier) = self.barrier.take()
        {
            barrier.abort("sanitizer slot handle dropped before release".to_owned());
        }
    }
}

/// One worker group's ranks, as [`Route`] hands them the group's jobs.
struct Group {
    watermark: Arc<Watermark>,
    /// This node's workers of the group: worker `i` reports to `watermark` as rank `i`.
    workers: Vec<Arc<Worker>>,
    /// The links of the processes that hold the group's other ranks: link `j` reports as rank
    /// `workers.len() + j`.
    remotes: Vec<Arc<Remote>>,
    /// The group's numbers (the executor's verified [`Sequencer`]) and partial-dispatch fault
    /// fence, held while any job is passed to the ranks so every rank sees jobs in one order.
    next: Mutex<GroupOrder>,
    /// Active peer-side prepare gates keyed by batch sequence, resolved by incoming
    /// `MainProcessRequest::ReleaseBatch` frames or aborted when the upstream peer link closes.
    prepared: Arc<Mutex<BTreeMap<u64, Arc<PrepareGate>>>>,
    /// Cluster-wide GPU collective lease holder for this group when it executes multi-GPU
    /// collectives (`>= 2` GPUs) independently of an `ExpertUnion`.
    collective_lease:
        Mutex<Option<Arc<crate::process::control::collective_lease::CollectiveLeaseHolder>>>,
}

impl Route {
    /// The route over `workers`, this node's, and `remotes`, the links of the processes that
    /// hold other ranks, each with the groups it holds ranks of, for the groups of `watermarks`.
    ///
    /// A group's ranks report to its watermark in this order: this node's workers of the group
    /// in the order given, each spawned as its rank there, then the links that hold ranks of it,
    /// in the order given. The workers are shared with the control thread, which reads their
    /// jobs in flight and their counters through the same handles.
    ///
    /// # Errors
    ///
    /// Watermarks of one group given twice, or of a group without ranks; watermarks that count
    /// other ranks than the group has; a worker of a group without a watermark, or spawned as
    /// another rank than its place.
    pub fn new(
        watermarks: Vec<Arc<Watermark>>,
        workers: Vec<Arc<Worker>>,
        remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
    ) -> Result<Self> {
        let mut groups: Vec<Arc<Group>> = Vec::with_capacity(watermarks.len());

        for watermark in watermarks {
            let group = watermark.group();
            let ranks: Vec<Arc<Worker>> = workers
                .iter()
                .filter(|worker| worker.group() == group)
                .map(Arc::clone)
                .collect();
            let links: Vec<Arc<Remote>> = remotes
                .iter()
                .filter(|(held, _)| held.contains(&group))
                .map(|(_, remote)| Arc::clone(remote))
                .collect();

            let count = ranks.len() + links.len();
            let twice = groups.iter().any(|route| route.watermark.group() == group);
            if twice || count == 0 || watermark.ranks() != count {
                return Err(Error::Invalid(format!(
                    "group {} is routed to {} workers and {} peer links, with watermark of {} \
                     ranks, or more than once",
                    group.0,
                    ranks.len(),
                    links.len(),
                    watermark.ranks()
                )));
            }

            let misplaced = ranks
                .iter()
                .enumerate()
                .find(|(place, worker)| worker.rank() != *place);
            if let Some((place, worker)) = misplaced {
                return Err(Error::Invalid(format!(
                    "the worker in place {place} of group {} was spawned as rank {}",
                    group.0,
                    worker.rank()
                )));
            }

            groups.push(Arc::new(Group {
                watermark,
                workers: ranks,
                remotes: links,
                next: Mutex::new(GroupOrder::new()),
                prepared: Arc::new(Mutex::new(BTreeMap::new())),
                collective_lease: Mutex::new(None),
            }));
        }

        if let Some(stray) = workers.iter().find(|worker| {
            !groups
                .iter()
                .any(|route| route.watermark.group() == worker.group())
        }) {
            return Err(Error::Invalid(format!(
                "a worker of group {} is routed without the group's watermark",
                stray.group().0
            )));
        }

        // Enable staged, ordered cold-graph installation for EVERY multi-rank group
        // (`workers.len() + remotes.len() > 1`): single-node multi-rank TP, local+remote
        // multi-node TP, and remote-only multi-node TP (`workers.is_empty() && remotes.len() >= 2`).
        // This guarantees every rank of a collective group installs (or discards on partial
        // failure) at the exact same batch boundary, preventing both cross-node Graph/Eager splits
        // and `Prepare(gen+1)` `held()` divergence / VRAM leaks on single-node TP. Only single-rank
        // groups (`total == 1`) keep direct zero-overhead local installation.
        let mut multi_rank: BTreeMap<GroupId, Weak<Group>> = BTreeMap::new();
        for group in &groups {
            if group.workers.len() + group.remotes.len() > 1 {
                multi_rank.insert(group.watermark.group(), Arc::downgrade(group));
            }
        }
        let cold = if multi_rank.is_empty() {
            None
        } else {
            Some(LazyCaptureCoordinator::new(multi_rank))
        };
        // Construct `Route` before attaching callbacks and sending `StageColdInstall` so any error
        // during handshake deterministically detaches worker/remote callbacks via `Drop for Route`.
        let route = Self {
            id: NEXT_ROUTE_ID.fetch_add(1, Ordering::Relaxed),
            groups,
            coupled_groups: Vec::new(),
            sanitizer_prepared: Arc::new(Mutex::new(BTreeMap::new())),
            asked_slots: Mutex::new(BTreeMap::new()),
            peer_asks_served: Arc::new(Mutex::new(true)),
            extra_leases: Vec::new(),
            cancel: crate::process::control::host::current_cancel(),
            _cold: cold,
        };
        if let Some(coordinator) = &route._cold {
            let mut stage_acks: Vec<(GroupId, Submission)> = Vec::new();
            for group in &route.groups {
                if group.workers.len() + group.remotes.len() <= 1 {
                    continue;
                }
                let group_id = group.watermark.group();
                for (index, worker) in group.workers.iter().enumerate() {
                    let notify = coordinator.notifier(group_id, index);
                    worker.enable_staged_cold_install();
                    worker.set_cold_notifier(Some(notify));
                }
                // Register peer-side unsolicited `ColdAdmitted` handlers BEFORE sending
                // `StageColdInstall` so any cold admission on any remote peer (including
                // remote-only multi-node groups and asymmetric warmup) feeds `LazyCaptureCoordinator`
                // with exact `(runner, bucket)` keys and participant identity.
                let remote_base = group.workers.len();
                for (index, link) in group.remotes.iter().enumerate() {
                    let notify = coordinator.notifier(group_id, remote_base + index);
                    link.on_cold_admitted(group_id, notify);
                }
                for link in &group.remotes {
                    let sub = link.send(
                        MainProcessRequest::StageColdInstall { group: group_id },
                        None,
                    )?;
                    stage_acks.push((group_id, sub));
                }
            }
            for (group_id, sub) in stage_acks {
                match sub.wait() {
                    Status::Success(_) => {}
                    Status::Failed(fault) => {
                        return Err(Error::transport(format!(
                            "peer refused StageColdInstall for group {}: {fault}",
                            group_id.0
                        )));
                    }
                    Status::Cancelled => {
                        return Err(Error::transport(format!(
                            "peer link cancelled StageColdInstall for group {}",
                            group_id.0
                        )));
                    }
                }
            }
        }

        Ok(route)
    }

    /// Process-unique identifier for this [`Route`], used for idempotent per-route fencing in
    /// `SanitizerSlotRegistry`.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Registers a coupled group set (such as all worker groups participating in one expert union)
    /// so coordinated `Job::SanitizerSlot` dispatch closes over the full set rather than stranding
    /// non-overlapping sibling union members.
    pub(crate) fn add_coupled_groups(&mut self, groups: BTreeSet<GroupId>) {
        if groups.len() > 1 {
            self.coupled_groups.push(groups);
        }
    }

    /// Attaches a cluster-wide GPU collective lease holder to `group_id` for non-union multi-GPU
    /// batch execution.
    pub(crate) fn set_collective_lease(
        &self,
        group_id: GroupId,
        holder: Arc<crate::process::control::collective_lease::CollectiveLeaseHolder>,
    ) {
        if let Some(group) = self
            .groups
            .iter()
            .find(|group| group.watermark.group() == group_id)
        {
            *lock(&group.collective_lease) = Some(holder);
        }
    }

    /// Registers an additional collective lease holder (such as an `ExpertUnion` coupled holder)
    /// whose activation/deactivation tracks this route's serving lifecycle.
    pub(crate) fn add_extra_collective_lease(
        &mut self,
        holder: Arc<crate::process::control::collective_lease::CollectiveLeaseHolder>,
    ) {
        self.extra_leases.push(holder);
    }

    /// Binds this epoch's cancellation signal so any blocking `Contended` collective lease wait
    /// wakes immediately on epoch shutdown or fault.
    pub(crate) fn set_cancel(&mut self, cancel: Arc<crate::process::control::host::CancelSignal>) {
        self.cancel = Some(cancel);
    }

    /// Activates all GPU collective lease holders owned by this route (called on `Promote` before
    /// schedulers open admission so overlapping predecessors begin yielding immediately).
    pub(crate) fn activate_collective_leases(
        &self,
        cancel: Option<&crate::process::control::host::CancelSignal>,
    ) -> Result<()> {
        for group in &self.groups {
            let holder = lock(&group.collective_lease).clone();
            if let Some(holder) = holder {
                holder.activate(cancel)?;
            }
        }
        for holder in &self.extra_leases {
            holder.activate(cancel)?;
        }
        Ok(())
    }

    /// Deactivates all GPU collective lease holders owned by this route (called once `Drain`
    /// reaches zero in-flight batches and on `Route::drop`) so surviving overlapping epochs return
    /// to exclusive fast-path execution immediately.
    pub(crate) fn deactivate_collective_leases(&self) {
        for group in &self.groups {
            let holder = lock(&group.collective_lease).clone();
            if let Some(holder) = holder {
                holder.deactivate();
            }
        }
        for holder in &self.extra_leases {
            holder.deactivate();
        }
    }

    /// Expands `groups` to include every sibling group coupled via [`Self::coupled_groups`].
    fn expand_coupled_groups(&self, groups: &[GroupId]) -> BTreeSet<GroupId> {
        let mut wanted: BTreeSet<GroupId> = groups.iter().copied().collect();
        if self.coupled_groups.is_empty() || wanted.is_empty() {
            return wanted;
        }
        loop {
            let before = wanted.len();
            for coupled in &self.coupled_groups {
                if coupled.iter().any(|group| wanted.contains(group)) {
                    wanted.extend(coupled.iter().copied());
                }
            }
            if wanted.len() == before {
                break;
            }
        }
        wanted
    }

    /// Waits deterministically until all in-flight cross-node cold capture coordinations and their
    /// ordered `InstallCold` deliveries have completed across local and remote ranks.
    #[cfg(test)]
    pub(crate) fn wait_cold_settled(&self) {
        if let Some(cold) = &self._cold {
            cold.wait_settled();
        }
    }

    /// Waits deterministically until all in-flight cold capture coordinations for `group` alone
    /// have completed, without waiting on unrelated sibling groups.
    #[cfg(test)]
    pub(crate) fn wait_cold_settled_for(&self, group: GroupId) {
        if let Some(cold) = &self._cold {
            cold.wait_settled_for(group);
        }
    }

    /// The route of `group`.
    fn group(&self, group: GroupId) -> Result<&Group> {
        self.groups
            .iter()
            .map(Arc::as_ref)
            .find(|route| route.watermark.group() == group)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "no worker of this node and no peer link serves worker group {}",
                    group.0
                ))
            })
    }

    /// Updates the scheduler-activity state on every local worker of `group` so expert-union
    /// fallback joins are deferred while the group's scheduler has in-flight real batches and
    /// flushed immediately once it transitions to `in_flight == 0`.
    pub(crate) fn set_group_active(&self, group: GroupId, active: bool) {
        if let Ok(route) = self.group(group) {
            for worker in &route.workers {
                worker.set_scheduler_active(active);
            }
        }
    }

    /// Hands `batch` (owned or shared `Arc<ScheduleOutput>`) to every rank of its group under the
    /// group's next number: the ranks that run it run it, the others pass its number. The
    /// submission completes with the batch's output and the start of each copy that started with it
    /// (`crate::worker`, "Copies"). A batch that a rank of this node fails after copies started
    /// with it fails with their starts ([`Error::finished`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when nothing here serves the batch's group and phase, or a rank it
    /// names; what a queue or a peer link refuses.
    pub fn submit(&self, batch: impl Into<Arc<ScheduleOutput>>) -> Result<Submission> {
        self.numbered(batch.into())
    }

    /// Numbers `batch` for its group and hands it to the group's ranks.
    fn numbered(&self, batch: Arc<ScheduleOutput>) -> Result<Submission> {
        let group = self.group(batch.group)?;
        let named = alone(&batch)?;

        // Acquire the cluster-wide GPU collective step lease STRICTLY BEFORE locking `group.next`
        // (Lock Rank -1 < Route::next / LaunchBarrier (0) < driver_gate) for any multi-GPU
        // non-empty, non-host collective batch owned by a non-union group.
        let lease_guard = if named.is_none()
            && !crate::worker::empty(&batch)
            && !batch.shape.is_expert_join()
            && group.host_work(&batch, named, false)?.is_none()
        {
            let holder = lock(&group.collective_lease).clone();
            match holder {
                Some(holder) => Some(holder.acquire_step(self.cancel.as_deref())?),
                None => None,
            }
        } else {
            None
        };

        let mut order = lock(&group.next);
        order.ensure_healthy(group.watermark.group())?;

        // A batch refused before any rank took it takes no number.
        group.check(&batch, named, false)?;
        let Some(sequence) = order.sequencer.hand() else {
            return Err(Error::Invalid(format!(
                "group {} has numbered every batch it can",
                group.watermark.group().0
            )));
        };
        group.hand(
            (sequence, batch),
            named,
            false,
            None,
            lease_guard,
            &mut order,
        )
    }

    /// Hands `batch`, which the scheduler node numbered `sequence`, to this process's ranks of
    /// its group, as a peer link's far end does: each runs it, or only takes its number when
    /// `pass` is set or its runners do not serve the batch's phase.
    ///
    /// A process none of whose workers serves the batch's phase passes it: the group's ranks of
    /// other processes serve it, as the scheduler placed the phase on the group by what all of
    /// its ranks serve (a text encoding on a group whose text encoder lies on another host, a
    /// video encode round whose units no rank here decoded). Host work the scheduler node
    /// passed this process to run once is refused when nothing here serves it.
    pub(super) fn run(
        &self,
        sequence: u64,
        batch: ScheduleOutput,
        pass: bool,
    ) -> Result<Submission> {
        self.run_inner(sequence, batch, pass, None)
    }

    /// Like [`Self::run`], participating in the cross-host two-phase batch prepare/release
    /// barrier: invokes `on_prepared` once all local running ranks complete Phase-1 preparation
    /// (or immediately on the first preparation failure) and holds them at the prepare gate until
    /// [`Self::release_batch`] or [`Self::abort_all_prepared`] resolves `sequence`.
    pub(super) fn run_coordinated(
        &self,
        sequence: u64,
        batch: ScheduleOutput,
        pass: bool,
        on_prepared: PrepareCallback,
    ) -> Result<Submission> {
        self.run_inner(sequence, batch, pass, Some(on_prepared))
    }

    fn run_inner(
        &self,
        sequence: u64,
        batch: ScheduleOutput,
        pass: bool,
        peer_prepare: Option<PrepareCallback>,
    ) -> Result<Submission> {
        let group = self.group(batch.group)?;
        let named = if pass { None } else { alone(&batch)? };
        let once = group
            .host_work(&batch, named, pass)?
            .is_some_and(|(dealt, _)| !dealt);
        let serving = group
            .workers
            .iter()
            .any(|worker| worker.serves(&batch.function));
        let pass = pass || (!serving && !once);
        let named = if pass { None } else { named };
        let mut order = lock(&group.next);
        order.ensure_healthy(group.watermark.group())?;

        group.check(&batch, named, pass)?;
        order.sequencer.follow(sequence);
        group.hand(
            (sequence, Arc::new(batch)),
            named,
            pass,
            peer_prepare,
            None,
            &mut order,
        )
    }

    /// Resolves the peer-side cross-host prepare gate for `(group, sequence)` upon receiving
    /// `MainProcessRequest::ReleaseBatch` from the scheduler node.
    pub(super) fn release_batch(
        &self,
        group: GroupId,
        sequence: u64,
        proceed: bool,
        reason: Option<String>,
    ) {
        let Ok(group) = self.group(group) else {
            return;
        };
        let gate = lock(&group.prepared).remove(&sequence);
        if let Some(gate) = gate {
            if proceed {
                gate.proceed();
            } else {
                gate.abort(reason.unwrap_or_else(|| "batch aborted by scheduler node".to_owned()));
            }
        }
    }

    /// Aborts every pending peer-side prepare gate across all groups when the peer link to the
    /// scheduler node closes or drops so no worker thread can stay parked waiting for a release.
    pub(super) fn abort_all_prepared(&self, reason: &str) {
        let mut gates = Vec::new();
        for group in &self.groups {
            let mut prepared = lock(&group.prepared);
            gates.extend(prepared.values().cloned());
            prepared.clear();
        }
        {
            let mut san = lock(&self.sanitizer_prepared);
            gates.extend(san.values().cloned());
            san.clear();
        }
        for gate in gates {
            gate.abort(reason);
        }
    }

    /// Enqueues a coordinated hardware-ordered sanitizer slot (`token`) across every group in
    /// `groups` owned by this [`Route`], acquiring group locks strictly in `self.groups` order
    /// (matching [`Self::everywhere`]) and returning a [`PreparedSanitizerSlot`] that retains ZERO
    /// strong references to `Route` or `Worker`.
    ///
    /// Never faults serving's `GroupOrder` on dispatch failure because sanitizer slots take no
    /// batch sequence number and touch no serving `PageTable`.
    pub(crate) fn prepare_sanitizer_slot(
        &self,
        groups: &[GroupId],
        token: u64,
    ) -> Result<PreparedSanitizerSlot> {
        let (phase1_tx, phase1_rx) = crossbeam_channel::bounded(1);
        let barrier = self.enqueue_sanitizer_slot(
            groups,
            token,
            Box::new(move |outcome| {
                let _ = phase1_tx.send(outcome);
            }),
        )?;
        Ok(PreparedSanitizerSlot {
            resolved: barrier.is_none(),
            barrier,
            phase1_rx,
            token,
        })
    }

    /// Serves the sanitizer slot asks of this scheduler node's peers ([`PeerSlotAsk`]).
    ///
    /// A sanitizer colocated with a peer's ranks of this route, whose session this node takes no
    /// part in, cannot order its steps among the route's batches itself: only this node orders a
    /// job among every rank of a group. It asks over its peer link, and this node enqueues the
    /// slot across the asked groups (with every group coupled to them, on every host), tells the
    /// peer how Phase 1 ended, and releases or aborts the slot as the asking sanitizer decides.
    pub(crate) fn serve_peer_slot_asks(self: &Arc<Self>) {
        let mut links: Vec<&Arc<Remote>> = Vec::new();
        for link in self.groups.iter().flat_map(|group| &group.remotes) {
            if !links.iter().any(|held| Arc::ptr_eq(held, link)) {
                links.push(link);
            }
        }

        // A slot job carries the sanitizer slot registry of the thread that enqueues it, so the
        // link threads that enqueue for a peer enter this epoch's context.
        let context = crate::process::control::host::EpochContext::current();

        for link in links {
            let route = Arc::downgrade(self);
            let asking = Arc::downgrade(link);
            let served = Arc::clone(&self.peer_asks_served);
            let context = context.clone();
            link.on_slot_ask(move |ask| {
                let Some(asking) = asking.upgrade() else {
                    return;
                };
                // Declared before the route, so the route is released before the lock is.
                let served = lock(&served);
                let route = if *served { route.upgrade() } else { None };
                match (route, ask) {
                    (Some(route), ask) => {
                        let _entered = context.enter();
                        route.peer_slot_ask(&asking, ask);
                    }
                    (None, PeerSlotAsk::Wanted { token, .. }) => {
                        asking.notify(MainProcessRequest::sanitizer_slot_prepared(
                            token,
                            false,
                            Some("the serving route closed".to_owned()),
                        ));
                    }
                    (None, PeerSlotAsk::Decided { .. }) => {}
                }
            });
        }
    }

    /// Ends the service of peers' sanitizer slot asks as the route stops serving: aborts every
    /// slot a peer asked for and did not decide yet, and returns once no peer link's thread
    /// handles an ask, so none shares the route or its workers past this call.
    pub(crate) fn stop_peer_slot_asks(&self) {
        *lock(&self.peer_asks_served) = false;
        let undecided = std::mem::take(&mut *lock(&self.asked_slots));
        for prepared in undecided.into_values() {
            prepared.abort("the serving route closed".to_owned());
        }
    }

    /// One ask of the peer behind `asking`, on its link's thread: a peer's `Wanted` is always
    /// handled before its `Decided` of the same token.
    fn peer_slot_ask(&self, asking: &Arc<Remote>, ask: PeerSlotAsk) {
        match ask {
            PeerSlotAsk::Wanted { groups, token } => {
                tracing::info!(
                    rank = asking.rank(),
                    ?groups,
                    token,
                    "a peer host's sanitizer asked this scheduler node for a sanitizer slot"
                );
                let answering = Arc::clone(asking);
                let told: Phase1Told = Box::new(move |outcome| {
                    let (ok, reason) = match outcome {
                        Ok(()) => (true, None),
                        Err(reason) => (false, Some(reason)),
                    };
                    answering.notify(MainProcessRequest::sanitizer_slot_prepared(
                        token, ok, reason,
                    ));
                });
                match self.enqueue_sanitizer_slot(&groups, token, told) {
                    Ok(barrier) => {
                        let (_, phase1_rx) = crossbeam_channel::bounded(1);
                        let prepared = PreparedSanitizerSlot {
                            resolved: barrier.is_none(),
                            barrier,
                            phase1_rx,
                            token,
                        };
                        lock(&self.asked_slots).insert(token, prepared);
                    }
                    // A barrier that formed told the peer as it aborted; one that did not form
                    // told nothing yet.
                    Err(error) => asking.notify(MainProcessRequest::sanitizer_slot_prepared(
                        token,
                        false,
                        Some(error.to_string()),
                    )),
                }
            }
            PeerSlotAsk::Decided {
                token,
                proceed,
                reason,
            } => {
                let Some(prepared) = lock(&self.asked_slots).remove(&token) else {
                    return;
                };
                // The asking sanitizer proceeds only once this node answered that the slot's
                // first phase ended on every rank; an abort states why.
                tracing::info!(
                    rank = asking.rank(),
                    token,
                    proceed,
                    reason = reason.as_deref().unwrap_or_default(),
                    "a peer host's sanitizer decided the sanitizer slot it asked for"
                );
                match proceed {
                    true => prepared.proceed(),
                    false => prepared.abort(reason.unwrap_or_else(|| {
                        "the asking sanitizer aborted its sanitizer slot".to_owned()
                    })),
                }
            }
        }
    }

    /// Enqueues sanitizer slot `token` on every local worker and peer of `groups` and of the
    /// groups coupled to them, under the groups' order locks, and returns the barrier they park
    /// at, which tells `on_phase1` how Phase 1 ended; `None`, with Phase 1 told complete, when
    /// nothing of this route takes part.
    fn enqueue_sanitizer_slot(
        &self,
        groups: &[GroupId],
        token: u64,
        on_phase1: Phase1Told,
    ) -> Result<Option<Arc<SanitizerBarrier>>> {
        let wanted = self.expand_coupled_groups(groups);
        let target_groups: Vec<&Arc<Group>> = self
            .groups
            .iter()
            .filter(|group| wanted.contains(&group.watermark.group()))
            .collect();
        if target_groups.is_empty() {
            on_phase1(Ok(()));
            return Ok(None);
        }

        // Lock only overlapping groups in `self.groups` order (strict subsequence of
        // `Route::everywhere`, preventing any lock-ordering cycle with `switch`/`commit`).
        let orders: Vec<_> = target_groups
            .iter()
            .map(|group| lock(&group.next))
            .collect();
        for (group, order) in target_groups.iter().zip(&orders) {
            order.ensure_healthy(group.watermark.group())?;
        }

        let mut peer_groups: Vec<(Arc<Remote>, Vec<GroupId>)> = Vec::new();
        let mut local_workers: Vec<&Arc<Worker>> = Vec::new();
        for group in &target_groups {
            let group_id = group.watermark.group();
            for remote in &group.remotes {
                if let Some((_, list)) = peer_groups
                    .iter_mut()
                    .find(|(existing, _)| Arc::ptr_eq(existing, remote))
                {
                    list.push(group_id);
                } else {
                    peer_groups.push((Arc::clone(remote), vec![group_id]));
                }
            }
            for worker in &group.workers {
                local_workers.push(worker);
            }
        }

        let parties = local_workers.len() + peer_groups.len();
        if parties == 0 {
            on_phase1(Ok(()));
            return Ok(None);
        }

        let barrier = SanitizerBarrier::new(token, parties, on_phase1);

        for (link, remote_groups) in peer_groups {
            let barrier_cb = Arc::clone(&barrier);
            let rank = link.rank();
            let on_prepared: PrepareCallback = Box::new(move |ok, reason| {
                if ok {
                    barrier_cb.report_ok();
                } else {
                    barrier_cb.abort(reason.unwrap_or_else(|| {
                        format!("peer rank {rank} aborted sanitizer slot {token}")
                    }));
                }
            });
            let frame = MainProcessRequest::sanitizer_slot(remote_groups, token);
            if let Err(error) = link.send_coordinated(frame, None, Some(on_prepared)) {
                barrier.abort(error.to_string());
                return Err(error);
            }
            barrier.register_remote(link);
        }

        for worker in local_workers {
            let barrier_cb = Arc::clone(&barrier);
            let ticket =
                PrepareTicket::new(Arc::clone(&barrier.gate), move |outcome| match outcome {
                    Ok(()) => barrier_cb.report_ok(),
                    Err(reason) => barrier_cb.abort(reason),
                });
            if let Err(error) = worker.sanitizer_slot(self.id, token, ticket) {
                barrier.abort(error.to_string());
                return Err(error);
            }
        }

        drop(orders);
        Ok(Some(barrier))
    }

    /// Peer-host entry point for `MainProcessRequest::SanitizerSlot`: enqueues
    /// `Job::SanitizerSlot` on every local worker of `groups` in `self.groups` order, aggregates
    /// local Phase-1 readiness via `on_prepared`, and parks workers until
    /// [`Self::release_sanitizer_slot`] or [`Self::abort_all_prepared`].
    pub(super) fn run_sanitizer_slot(
        &self,
        groups: &[GroupId],
        token: u64,
        on_prepared: PrepareCallback,
    ) -> Result<Submission> {
        let wanted = self.expand_coupled_groups(groups);
        let target_groups: Vec<&Arc<Group>> = self
            .groups
            .iter()
            .filter(|group| wanted.contains(&group.watermark.group()))
            .collect();
        let orders: Vec<_> = target_groups
            .iter()
            .map(|group| lock(&group.next))
            .collect();
        for (group, order) in target_groups.iter().zip(&orders) {
            order.ensure_healthy(group.watermark.group())?;
        }

        let local_workers: Vec<&Arc<Worker>> = target_groups
            .iter()
            .flat_map(|group| group.workers.iter())
            .collect();
        if local_workers.is_empty() {
            on_prepared(true, None);
            let (submission, state) =
                Submission::pending(crate::worker::completion::SubmissionId(token));
            state.finish(Status::Success((
                crate::batch::BatchOutput::default(),
                Vec::new(),
            )));
            return Ok(submission);
        }

        let peer = HostSanitizerPrepare::new(
            Arc::clone(&self.sanitizer_prepared),
            token,
            local_workers.len(),
            on_prepared,
        );
        lock(&self.sanitizer_prepared).insert(token, Arc::clone(&peer.gate));

        let mut parts = Vec::with_capacity(local_workers.len());
        for worker in local_workers {
            let peer_cb = Arc::clone(&peer);
            let ticket = PrepareTicket::new(Arc::clone(&peer.gate), move |outcome| match outcome {
                Ok(()) => peer_cb.report_ok(),
                Err(reason) => peer_cb.abort(reason),
            });
            match worker.sanitizer_slot(self.id, token, ticket) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    peer.abort(error.to_string());
                    return Err(error);
                }
            }
        }
        drop(orders);
        joined(parts)
    }

    /// Releases or aborts a peer-host sanitizer slot upon receiving
    /// `MainProcessRequest::ReleaseSanitizerSlot` from the scheduler node.
    pub(super) fn release_sanitizer_slot(&self, token: u64, proceed: bool, reason: Option<String>) {
        let entry = lock(&self.sanitizer_prepared).remove(&token);
        let Some(gate) = entry else {
            return;
        };
        if proceed {
            if let Some(slots) = crate::process::control::host::current_sanitizer_slots() {
                slots.ensure_hold_attached(token);
            }
            gate.proceed();
        } else {
            gate.abort(
                reason.unwrap_or_else(|| "sanitizer slot aborted by scheduler node".to_owned()),
            );
        }
    }

    /// Maps `mappings`, in order, into the device block tables of every rank of `group`: each a
    /// completion of the buffer pool with the request it responds and its slot, the slot row of
    /// the request's owner on the group, or for a group that reads a class it does not write,
    /// the slot of the request's own owner there. Each mapping is the group's next table job, so
    /// the call takes consecutive positions; every table job passed to the group after it, and
    /// every batch passed after it whose rows run on a mapping's slot, sees that mapping's
    /// entries (module documentation, "Table positions"). A worker of this node takes all of them
    /// as one job and a peer is sent all of them in one frame, which its own route numbers in the
    /// same order, so a step's many moves cost one hand-off per rank and one frame per peer. The
    /// submission fails when a rank's tables refuse a pair.
    ///
    /// # Errors
    ///
    /// A group nothing here serves, or what a queue or a peer link refuses.
    pub fn map(&self, group: GroupId, mappings: Vec<Mapping>) -> Result<Submission> {
        let route = self.group(group)?;
        let mut order = lock(&route.next);
        order.ensure_healthy(group)?;
        // The positions of consecutive table jobs: the order lock is held across the call.
        let positions: Vec<u64> = mappings
            .iter()
            .map(|mapping| order.tables.map(mapping.slot, &mapping.completion))
            .collect();
        let Some(&first) = positions.first() else {
            return Err(Error::Invalid("a map of no completion".to_owned()));
        };

        let mut parts = Vec::with_capacity(route.workers.len() + route.remotes.len());
        let mut dispatch = |res: Result<Submission>| match res {
            Ok(part) => {
                parts.push(part);
                Ok(())
            }
            Err(error) => {
                if !parts.is_empty() {
                    order.mark_faulted(&error);
                }
                Err(error)
            }
        };
        for (index, remote) in route.remotes.iter().enumerate() {
            let frame = MainProcessRequest::map(group, &mappings);
            let reporting = (&route.watermark, route.workers.len() + index);
            dispatch(remote.send(frame, Some(reporting)))?;
        }
        let shared_mappings: Arc<[Mapping]> = Arc::from(mappings);
        for worker in &route.workers {
            dispatch(worker.map(first, Arc::clone(&shared_mappings)))?;
        }

        joined(parts)
    }

    /// Applies `requests` to the device block tables of every rank of `group` and stamps them:
    /// the submission completes with the requests, each with the group's stamp, the largest over
    /// its ranks of the number of the last job each had launched when it applied them. The
    /// requests are those the workers stamp: `Release`, `Detach`, `Commit`, `Transfer`,
    /// `Replicate`, and the `Finish` that ends a copy a batch started, which each rank applies
    /// once the copy ended on its device, or that gives a copy up.
    ///
    /// # Errors
    ///
    /// A request the workers do not stamp, a group nothing here serves, or what a queue or a
    /// peer link refuses. Nothing is passed to any rank when a request is refused.
    pub fn stamp(&self, group: GroupId, requests: Vec<Request>) -> Result<Submission> {
        if let Some(request) = requests.iter().find(|request| !stamped(request)) {
            return Err(Error::Invalid(format!(
                "{request:?} is not a request the workers stamp"
            )));
        }

        let route = self.group(group)?;
        let mut order = lock(&route.next);
        order.ensure_healthy(group)?;
        // Every batch handed so far may read the entries the requests take away.
        let behind = (order.tables.stamp(), order.sequencer.last());

        let mut parts = Vec::with_capacity(route.workers.len() + route.remotes.len());
        let mut dispatch = |res: Result<Submission>| match res {
            Ok(part) => {
                parts.push(part);
                Ok(())
            }
            Err(error) => {
                if !parts.is_empty() {
                    order.mark_faulted(&error);
                }
                Err(error)
            }
        };
        for (index, remote) in route.remotes.iter().enumerate() {
            let frame = MainProcessRequest::stamp(group, &requests);
            let reporting = (&route.watermark, route.workers.len() + index);
            dispatch(remote.send(frame, Some(reporting)))?;
        }
        for worker in &route.workers {
            dispatch(worker.stamp(behind, requests.clone()))?;
        }

        joined(parts)
    }

    /// Switches every rank of every group, this node's workers and the peers', to the prepared
    /// generation `generation`, between the jobs of each group passed before and after it: the
    /// switch is passed under every group's lock, in the route's order of groups, to each of this
    /// node's workers and once to each peer link, whose far end hands it to its ranks in the
    /// order it arrived. It takes no number: it addresses no device block table. The submission
    /// completes once every part did.
    ///
    /// # Errors
    ///
    /// A route of no rank, or what a queue or a peer link refuses.
    pub(crate) fn switch(&self, generation: u64) -> Result<Submission> {
        self.everywhere(
            |worker| worker.switch(generation),
            || MainProcessRequest::Switch { generation },
        )
    }

    /// Switches `buckets` to the prepared generation `generation` ahead of the others on every
    /// rank, as [`Route::switch`] hands a switch: every rank replays them from graphs of that
    /// generation from the same job of each group on.
    ///
    /// # Errors
    ///
    /// As [`Route::switch`].
    pub(crate) fn switch_buckets(&self, generation: u64, buckets: Vec<Key>) -> Result<Submission> {
        self.everywhere(
            |worker| worker.switch_buckets(generation, buckets.clone()),
            || MainProcessRequest::SwitchBuckets {
                generation,
                buckets: buckets.clone(),
            },
        )
    }

    /// Returns each distinct remote peer link across all groups in deterministic order.
    fn unique_remotes(&self) -> Vec<&Arc<Remote>> {
        let mut links: Vec<&Arc<Remote>> = Vec::new();
        for group in &self.groups {
            for remote in &group.remotes {
                if !links.iter().any(|link| Arc::ptr_eq(link, remote)) {
                    links.push(remote);
                }
            }
        }
        links
    }

    /// A submission that completes once every rank of every group, this node's workers and the
    /// peers', installed the result of every bucket of `buckets` (every bucket the generation
    /// examines, when `None`) for the prepared generation `generation` (`Worker::ready`), and
    /// fails once one of them will not. It takes no place in any group's order.
    ///
    /// # Errors
    ///
    /// What a peer link refuses.
    pub(crate) fn ready(&self, generation: u64, buckets: Option<Vec<Key>>) -> Result<Submission> {
        let mut parts = Vec::new();
        for link in self.unique_remotes() {
            let ready = MainProcessRequest::Ready {
                generation,
                buckets: buckets.clone(),
            };
            parts.push(link.send(ready, None)?);
        }
        for group in &self.groups {
            for worker in &group.workers {
                parts.push(worker.ready(generation, buckets.clone()));
            }
        }
        joined(parts)
    }

    /// Commits the trial of generation `generation` on every rank, behind the jobs passed before
    /// it, as [`Route::switch`] hands a switch.
    ///
    /// # Errors
    ///
    /// As [`Route::switch`].
    pub(crate) fn commit(&self, generation: u64) -> Result<Submission> {
        self.everywhere(
            |worker| worker.commit(generation),
            || MainProcessRequest::Commit { generation },
        )
    }

    /// Rolls generation `generation` back on every rank, between the jobs passed before and
    /// after it, as [`Route::switch`] hands a switch.
    ///
    /// # Errors
    ///
    /// As [`Route::switch`].
    pub(crate) fn rollback(&self, generation: u64) -> Result<Submission> {
        self.everywhere(
            |worker| worker.rollback(generation),
            || MainProcessRequest::Rollback { generation },
        )
    }

    /// Hands a job of every rank to this node's workers (`local`) and once to each peer link
    /// (`frame`), under every group's lock, and joins their submissions.
    fn everywhere(
        &self,
        local: impl Fn(&Worker) -> Result<Submission>,
        frame: impl Fn() -> MainProcessRequest,
    ) -> Result<Submission> {
        // Every group's order holds the job at one place: no job of any group is passed while
        // it is passed.
        let mut orders: Vec<_> = self.groups.iter().map(|group| lock(&group.next)).collect();
        for (group, order) in self.groups.iter().zip(&orders) {
            order.ensure_healthy(group.watermark.group())?;
        }

        let mut parts = Vec::new();
        let mut dispatch = |res: Result<Submission>| match res {
            Ok(part) => {
                parts.push(part);
                Ok(())
            }
            Err(error) => {
                if !parts.is_empty() {
                    for order in &mut orders {
                        order.mark_faulted(&error);
                    }
                }
                Err(error)
            }
        };
        for link in self.unique_remotes() {
            dispatch(link.send(frame(), None))?;
        }
        for group in &self.groups {
            for worker in &group.workers {
                dispatch(local(worker))?;
            }
        }
        joined(parts)
    }

    /// Enables staged cold-capture installation on `group`'s local workers so completed cold
    /// captures are held in `Readiness` for leader-ordered [`Route::install_cold`]
    /// synchronization, assigning each local worker its own indexed notifier from
    /// `relay(worker_index)`.
    pub(crate) fn enable_staged_cold_install_indexed(
        &self,
        group: GroupId,
        mut relay: impl FnMut(usize) -> Option<ColdNotify>,
    ) -> Result<()> {
        let route = self.group(group)?;
        for (index, worker) in route.workers.iter().enumerate() {
            worker.enable_staged_cold_install();
            worker.set_cold_notifier(relay(index));
        }
        Ok(())
    }

    /// Returns a submission settling once every serving local and remote rank of `group` has
    /// captured, instantiated, and stashed cold bucket `key` for `generation`, without ordering
    /// behind queued batches.
    pub(crate) fn cold_ready(
        &self,
        group: GroupId,
        generation: u64,
        key: Key,
    ) -> Result<Submission> {
        self.group(group)?.cold_ready(generation, key)
    }

    /// Phase-1 cross-rank cold-graph staging: validates and stages cold bucket `(generation, key)`
    /// on every serving local and remote rank of `group` under `group`'s sequence lock without
    /// activating replay yet, returning an event-driven [`ColdAck`] consensus handle.
    pub(crate) fn stage_cold(&self, group: GroupId, generation: u64, key: Key) -> Result<ColdAck> {
        self.group(group)?.stage_cold(generation, key)
    }

    /// Atomically executes `action` (`DirectInstall`, `Activate`, or `Discard`) for cold bucket
    /// `key` of `generation` on every serving local and remote rank of `group`, ordered between
    /// adjacent batches under `group`'s sequence lock.
    pub(crate) fn install_cold(
        &self,
        group: GroupId,
        generation: u64,
        key: Key,
        action: ColdInstallAction,
    ) -> Result<Submission> {
        let mut parts = Vec::new();
        self.group(group)?
            .install_cold_with(generation, key, action, |_, sub| parts.push(sub))?;
        if parts.is_empty() {
            let (submission, state) =
                Submission::pending(crate::worker::completion::SubmissionId(generation));
            state.finish(Status::Success((
                crate::batch::BatchOutput::default(),
                Vec::new(),
            )));
            return Ok(submission);
        }
        joined(parts)
    }

    /// Like [`Self::install_cold`], but invokes `on_part(participant_index, submission)` for each
    /// serving rank **while still holding `group`'s sequence lock** so callers can bind completion
    /// hooks before any subsequent batch can enter any rank's queue.
    pub(crate) fn install_cold_with(
        &self,
        group: GroupId,
        generation: u64,
        key: Key,
        action: ColdInstallAction,
        on_part: impl FnMut(usize, Submission),
    ) -> Result<()> {
        self.group(group)?
            .install_cold_with(generation, key, action, on_part)
    }

    /// The `completed` of `group` as this node knows it: the smallest ended sequence over the
    /// group's ranks here and on peers.
    ///
    /// # Errors
    ///
    /// A group nothing here serves.
    pub fn completed(&self, group: GroupId) -> Result<u64> {
        Ok(self.group(group)?.watermark.completed())
    }
}

impl Group {
    /// Returns a joined submission completing once every serving local worker and remote peer of
    /// this group has captured, instantiated, and stashed cold bucket `key` for `generation`.
    fn cold_ready(&self, generation: u64, key: Key) -> Result<Submission> {
        let group = self.watermark.group();
        let mut parts = Vec::with_capacity(self.workers.len() + self.remotes.len());
        for link in &self.remotes {
            parts.push(link.send(
                MainProcessRequest::ColdReady {
                    group,
                    generation,
                    key: key.clone(),
                },
                None,
            )?);
        }
        for worker in &self.workers {
            if !worker.serves(&key.1.function) {
                continue;
            }
            parts.push(worker.wait_cold_ready(generation, key.clone()));
        }
        if parts.is_empty() {
            let (submission, state) =
                Submission::pending(crate::worker::completion::SubmissionId(generation));
            state.finish(Status::Success((
                crate::batch::BatchOutput::default(),
                Vec::new(),
            )));
            return Ok(submission);
        }
        joined(parts)
    }

    /// Phase-1 cross-rank staging broadcast under `self.next`: asks every serving local worker and
    /// remote peer to stage `(generation, key)` into dormant `Graphs::staged_cold` and report
    /// explicit [`ColdInstallAck::Installed`] or [`ColdInstallAck::Dropped`].
    fn stage_cold(&self, generation: u64, key: Key) -> Result<ColdAck> {
        let group = self.watermark.group();
        let order = lock(&self.next);
        order.ensure_healthy(group)?;

        let mut parts = Vec::with_capacity(self.workers.len() + self.remotes.len());
        for link in &self.remotes {
            match link.stage_cold(group, generation, key.clone()) {
                Ok(part) => parts.push(part),
                Err(_) => parts.push(ColdAck::resolved(ColdInstallAck::Dropped)),
            }
        }
        for worker in &self.workers {
            if !worker.serves(&key.1.function) {
                continue;
            }
            match worker.stage_cold(generation, key.clone()) {
                Ok(part) => parts.push(part),
                Err(_) => parts.push(ColdAck::resolved(ColdInstallAck::Dropped)),
            }
        }
        Ok(ColdAck::joined(parts))
    }

    /// Broadcasts `InstallCold` to every serving local worker and remote peer of this group under
    /// `self.next` so every rank activates or discards `(generation, key)` between the exact same
    /// two batches, invoking `on_part(participant_index, submission)` **while still holding
    /// `self.next`** so completion hooks are bound strictly before any subsequent batch can enter
    /// any rank's queue.
    fn install_cold_with(
        &self,
        generation: u64,
        key: Key,
        action: ColdInstallAction,
        mut on_part: impl FnMut(usize, Submission),
    ) -> Result<()> {
        let group = self.watermark.group();
        let mut order = lock(&self.next);
        order.ensure_healthy(group)?;

        let mut enqueued = false;
        let remote_base = self.workers.len();
        for (index, link) in self.remotes.iter().enumerate() {
            match link.send(
                MainProcessRequest::InstallCold {
                    group,
                    generation,
                    key: key.clone(),
                    action,
                },
                None,
            ) {
                Ok(part) => {
                    enqueued = true;
                    on_part(remote_base + index, part);
                }
                Err(error) => {
                    if enqueued {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
        }
        for (index, worker) in self.workers.iter().enumerate() {
            if !worker.serves(&key.1.function) {
                continue;
            }
            match worker.install_cold(generation, key.clone(), action) {
                Ok(part) => {
                    enqueued = true;
                    on_part(index, part);
                }
                Err(error) => {
                    if enqueued {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Whether `batch`, passed with `pass`, is host work its rows leave to no rank
    /// (module documentation): `None` for any other job; otherwise whether every process runs
    /// it ([`crate::batch::StepMode::is_dealt`]) and the rank of this node that runs it, the first
    /// of this node's workers of the group that serves its phase, `None` when none here does.
    fn host_work(
        &self,
        batch: &ScheduleOutput,
        named: Option<u32>,
        pass: bool,
    ) -> Result<Option<(bool, Option<u32>)>> {
        let mode = batch.shape.mode;
        if pass || !mode.is_host() || batch.media.is_empty() || named.is_some() {
            return Ok(None);
        }
        // A call of a media request is device work of the block that computes its function:
        // every rank of the group takes it, and each computes its part or passes it
        // (`crate::runner::media`), the ranks of a model-parallel block meeting in its
        // collectives.
        if batch.media.iter().any(|row| row.record.is_some()) {
            return Ok(None);
        }

        let place = self
            .workers
            .iter()
            .position(|worker| worker.serves(&batch.function));
        let rank = place
            .map(|place| {
                u32::try_from(place)
                    .map_err(|_| Error::Invalid(format!("rank {place} of a group overflows a u32")))
            })
            .transpose()?;
        Ok(Some((mode.is_dealt(), rank)))
    }

    /// Whether the group's ranks can take `batch`: a rank it names is one of this node's
    /// workers and serves its function, and a batch that is not passed has a rank to run it.
    fn check(&self, batch: &ScheduleOutput, named: Option<u32>, pass: bool) -> Result<()> {
        if pass {
            return Ok(());
        }
        let serving = || {
            self.workers
                .iter()
                .any(|worker| worker.serves(&batch.function))
        };

        match named {
            Some(rank) => {
                let named = self.workers.get(rank as usize);
                if named.is_some_and(|worker| worker.serves(&batch.function)) {
                    return Ok(());
                }
                Err(Error::Invalid(format!(
                    "batch {} names rank {rank} of group {}, which no worker of this node that \
                     serves function {:?} is",
                    batch.id.0,
                    self.watermark.group().0,
                    batch.function
                )))
            }
            None if serving() || !self.remotes.is_empty() => Ok(()),
            None => Err(route_refusal(self, &batch.function)),
        }
    }

    /// Hands `batch`, numbered `sequence`, to every rank of the group, which `check` accepted:
    /// the ranks that run it run it, and the others pass its number. The peers take it first: it
    /// travels while this node's workers prepare their inputs, and the ranks' collectives meet
    /// in the batch's forward.
    fn hand(
        &self,
        (sequence, batch): (u64, Arc<ScheduleOutput>),
        named: Option<u32>,
        pass: bool,
        peer_prepare: Option<PrepareCallback>,
        lease_guard: Option<crate::process::control::collective_lease::StepLeaseGuard>,
        order: &mut GroupOrder,
    ) -> Result<Submission> {
        let host = self.host_work(&batch, named, pass)?;
        let tables = order.tables.behind(&batch);

        // Which peer links run the batch: none for a batch one rank here runs alone; for host
        // work, every link when each process runs its own part, otherwise the first link and
        // only when no worker here runs it; every link for any other batch.
        let link_runs = |index: usize| match host {
            _ if pass || named.is_some() => false,
            Some((true, _)) => true,
            Some((false, here)) => here.is_none() && index == 0,
            None => true,
        };

        // Host work this node runs is named in its rows as the rank that runs it; the links take
        // the batch as the scheduler formed it and name their own. Share one `Arc<ScheduleOutput>` across
        // all local workers so TP dispatch performs zero per-rank deep clones on the hot path.
        let here = host.and_then(|(_, rank)| rank);
        let named = named.or(here);

        let own = match here {
            Some(rank) => {
                let mut renamed = (*batch).clone();
                for row in &mut renamed.media {
                    row.rank = Some(rank);
                }
                Arc::new(renamed)
            }
            None => Arc::clone(&batch),
        };

        let worker_runs: Vec<bool> = self
            .workers
            .iter()
            .enumerate()
            .map(|(index, worker)| {
                !pass
                    && named.is_none_or(|rank| rank as usize == index)
                    && worker.serves(&own.function)
            })
            .collect();
        let running_count = worker_runs.iter().filter(|&&runs| runs).count();
        let passing_count = worker_runs.len() - running_count;
        let remote_running = (0..self.remotes.len()).filter(|&i| link_runs(i)).count();
        let participating_hosts = usize::from(running_count > 0) + remote_running;
        let group_id = self.watermark.group();

        // Scheduler-node cross-host barrier: engage when 2+ hosts execute a non-host, non-empty
        // collective batch together so every host finishes Phase-1 preparation before any host
        // enters NCCL collectives.
        let coordinator = (peer_prepare.is_none()
            && participating_hosts > 1
            && host.is_none()
            && !crate::worker::empty(&batch))
        .then(|| BatchBarrier::new(group_id, sequence, running_count + remote_running));

        // Peer-node Phase-1 aggregator when executing a coordinated batch from the scheduler node.
        let peer_aggregator = match peer_prepare {
            Some(on_prepared) if running_count > 0 && !crate::worker::empty(&batch) => {
                let peer = HostPrepare::new(
                    Arc::clone(&self.prepared),
                    sequence,
                    running_count,
                    on_prepared,
                );
                lock(&self.prepared).insert(sequence, Arc::clone(&peer.gate));
                Some(peer)
            }
            Some(on_prepared) => {
                // No local worker executes a collective for this batch (all pass or empty);
                // immediately confirm readiness so the scheduler node does not wait on this host.
                on_prepared(true, None);
                None
            }
            None => None,
        };

        // The parts whose output counts come first, this node's before the peers': the joined
        // submission's output is its first part's.
        let mut running = Vec::new();
        let mut remote = Vec::new();
        let mut passing = Vec::new();
        let mut dispatched = 0usize;

        for (index, link) in self.remotes.iter().enumerate() {
            let link_pass = !link_runs(index);
            let link_coordinated = !link_pass && coordinator.is_some();
            let frame = MainProcessRequest::submit_coordinated(
                sequence,
                link_pass,
                link_coordinated,
                (*batch).clone(),
            );
            let reporting = (&self.watermark, self.workers.len() + index);
            let on_prepared = coordinator.as_ref().filter(|_| !link_pass).map(|barrier| {
                let barrier = Arc::clone(barrier);
                let rank = link.rank();
                let cb: PrepareCallback = Box::new(move |ok, reason| {
                    if ok {
                        barrier.report_ok();
                    } else {
                        barrier.abort(reason.unwrap_or_else(|| {
                            format!("peer rank {rank} failed batch preparation")
                        }));
                    }
                });
                cb
            });
            let part = match link.send_coordinated(frame, Some(reporting), on_prepared) {
                Ok(part) => part,
                Err(error) => {
                    if let Some(barrier) = &coordinator {
                        barrier.abort(error.to_string());
                    }
                    if dispatched > 0 {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            };
            if link_coordinated && let Some(barrier) = &coordinator {
                barrier.register_remote(Arc::clone(link));
            }
            dispatched += 1;

            let part = part.for_rank(link.rank());
            if link_pass {
                passing.push(part.passing());
            } else {
                remote.push(part);
            }
        }

        // When a batch runs on only a subset of this node's local ranks (e.g., `encode_image` on
        // rank 0 of a TP group), attach a `PassGate` so passing local ranks wait for the running
        // rank(s) before launching the next collective step.
        let (pass_gate, mut pass_guards) = if running_count > 0 && passing_count > 0 {
            let (gate, guards) = PassGate::new(running_count);
            (Some(gate), guards)
        } else {
            (None, Vec::new())
        };

        for (worker, runs) in self.workers.iter().zip(worker_runs) {
            let sent = if runs {
                let guard = pass_guards.pop();
                let ticket = if let Some(barrier) = &coordinator {
                    let barrier_cb = Arc::clone(barrier);
                    Some(PrepareTicket::new(
                        Arc::clone(&barrier.gate),
                        move |outcome| match outcome {
                            Ok(()) => barrier_cb.report_ok(),
                            Err(reason) => barrier_cb.abort(reason),
                        },
                    ))
                } else if let Some(peer) = &peer_aggregator {
                    let peer_cb = Arc::clone(peer);
                    Some(PrepareTicket::new(
                        Arc::clone(&peer.gate),
                        move |outcome| match outcome {
                            Ok(()) => peer_cb.report_ok(),
                            Err(reason) => peer_cb.abort(reason),
                        },
                    ))
                } else {
                    None
                };
                worker.submit_prepared((sequence, tables), Arc::clone(&own), guard, ticket)
            } else {
                worker.pass_guarded(sequence, pass_gate.clone())
            };
            let part = match sent {
                Ok(part) => part,
                Err(error) => {
                    if let Some(barrier) = &coordinator {
                        barrier.abort(error.to_string());
                    }
                    if let Some(peer) = &peer_aggregator {
                        peer.abort(error.to_string());
                    }
                    if dispatched > 0 {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            };
            dispatched += 1;
            let part = part.for_rank(worker.global_rank());
            if runs {
                running.push(part);
            } else {
                passing.push(part.passing());
            }
        }

        running.extend(remote);
        if let Some(guard) = lease_guard {
            let tracker = crate::process::control::collective_lease::StepLeaseTracker::new(
                running.len(),
                guard,
            );
            for part in &running {
                let tracker = Arc::clone(&tracker);
                part.on_all_settled(move || tracker.part_finished());
            }
        }
        running.extend(passing);
        joined(running)
    }
}

/// `parts`, the same job's submissions on the ranks of a group, as one submission: the first
/// part's result, unless another failed, with the requests of every part joined.
fn joined(mut parts: Vec<Submission>) -> Result<Submission> {
    if parts.is_empty() {
        return Err(Error::Invalid(
            "a job was passed to no worker and no peer link".to_owned(),
        ));
    }

    let first = parts.remove(0);
    Ok(first.joined(parts))
}

/// Whether the workers stamp `request`: it takes entries away from a device block table or
/// marks one read-only, or it ends a copy: the end of a copy a batch started, which each rank
/// applies once the copy ended on its device, or a copy given up (`crate::worker`, "Copies").
fn stamped(request: &Request) -> bool {
    match request {
        Request::Release { .. }
        | Request::Detach { .. }
        | Request::Commit { .. }
        | Request::Seal { .. }
        | Request::Lend { .. }
        | Request::Replicate { .. }
        | Request::Finish { .. } => true,
        Request::Attach { .. }
        | Request::Pin { .. }
        | Request::Take { .. }
        | Request::Clone { .. }
        | Request::Evict { .. }
        | Request::EvictHost { .. }
        | Request::Load { .. }
        | Request::Store { .. }
        | Request::Save { .. }
        | Request::Restore { .. }
        | Request::Prefetch { .. }
        | Request::List
        | Request::SetTarget { .. }
        | Request::Import { .. }
        | Request::Grow { .. }
        | Request::Reply { .. }
        | Request::Moved { .. }
        | Request::Instance
        | Request::Lease { .. }
        | Request::Owners
        | Request::SwapOut { .. }
        | Request::Admission { .. } => false,
    }
}

/// The refusal of a batch whose phase no rank of `group` serves.
///
/// The scheduler places a request's phases on groups by the phases their ranks state; when the
/// two disagree the batch arrives here and nothing can serve it. Both are named, the phase asked
/// for and the phases this node's workers of the group serve, because one figure alone cannot
/// show the disagreement. The refusal is `Invalid`: the batch is not servable here, which is not
/// a broken device.
fn route_refusal(group: &Group, function: &str) -> Error {
    let served: Vec<String> = group
        .workers
        .iter()
        .flat_map(|worker| worker.functions())
        .collect();

    Error::Invalid(format!(
        "no worker of this node in worker group {} serves function {function:?}; its workers of \
         the group serve {served:?}",
        group.watermark.group().0
    ))
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use storage::runtime::{Location, Page};

    use super::*;
    use crate::batch::{BatchId, Columns, Row, Shape};

    /// A decode batch whose calls run on `slots`, one row each.
    fn batch(slots: &[u32]) -> ScheduleOutput {
        let mut columns = Columns::default();
        for (row, slot) in (0u32..).zip(slots) {
            columns.rows.calls.push(Row {
                slot: *slot,
                function: Cow::Borrowed("decode"),
                cache_group: 0,
                rows: row..row + 1,
            });
        }

        ScheduleOutput {
            id: BatchId(1),
            group: GroupId(0),
            function: Cow::Borrowed("decode"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::decode(u32::try_from(slots.len()).unwrap(), true),
            requests: Vec::new(),
            columns,
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    fn page(offset: u64) -> Page {
        Page {
            arena: 0,
            offset,
            bytes: 4096,
        }
    }

    #[test]
    fn a_batch_reads_the_tables_behind_the_jobs_of_its_slots_and_no_freed_page() {
        let mut order = TableOrder::default();
        let placed = Completion::Attached { slot: 3 };

        assert_eq!(order.map(3, &placed), 1);
        assert_eq!(order.map(4, &Completion::Attached { slot: 4 }), 2);
        for expected in 3..=6 {
            let freed = Completion::Freed {
                pages: vec![page(expected * 4096)],
            };
            assert_eq!(order.map(u32::MAX, &freed), expected);
        }

        // Each batch waits for the last job of its own slots, whatever was handed since.
        assert_eq!(order.behind(&batch(&[3])), 1);
        assert_eq!(order.behind(&batch(&[4])), 2);
        assert_eq!(order.behind(&batch(&[3, 4])), 2);
        assert_eq!(order.behind(&batch(&[9])), 0);
    }

    #[test]
    fn every_batch_reads_the_tables_behind_the_last_stamp_copy_and_move() {
        let mut order = TableOrder::default();
        assert_eq!(order.map(3, &Completion::Attached { slot: 3 }), 1);

        // Requests stamped take entries away: every later batch runs behind them.
        assert_eq!(order.stamp(), 2);
        assert_eq!(order.behind(&batch(&[9])), 2);

        // A move is carried by a later batch, whichever slots its rows run on.
        let moved = Completion::Move {
            id: 1,
            page: page(0),
            to: Location::Page(page(4096)),
            after: Vec::new(),
        };
        assert_eq!(order.map(u32::MAX, &moved), 3);
        assert_eq!(order.behind(&batch(&[])), 3);

        let freed = Completion::Freed {
            pages: vec![page(0)],
        };
        assert_eq!(order.map(u32::MAX, &freed), 4);
        assert_eq!(order.behind(&batch(&[3])), 3);
    }
}

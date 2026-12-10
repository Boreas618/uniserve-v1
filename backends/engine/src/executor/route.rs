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
//!   the same order: the order their collectives need, and the order in which a completion
//!   mapped before a batch is seen by that batch on every rank.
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

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, RwLockReadGuard, Weak};
use std::thread::JoinHandle;

use crossbeam_channel::Sender;
use hlse_core::executor::Sequencer;

use super::messages::MainProcessRequest;
use crate::batch::ScheduleOutput;
use storage::runtime::{Completion, GroupId, Request, RequestId};

use super::peers::Remote;
use crate::process::control::host::{current_epoch_worker_scope, current_turnstile_hub};
use crate::process::sanitizer::turnstile::{GroupKey, TurnstileHub};
use crate::worker::capture::{ColdNotify, Key};
use crate::worker::completion::{Fault, Status, Submission};
use crate::worker::{Error, Result};
use crate::worker::{PassGate, Watermark, Worker, alone};
use service::lock;

type ColdItem = (GroupId, u64, Key);

/// Background cold-bucket activation coordinator for all multi-rank [`Route`] groups (single-node
/// multi-rank TP, local+remote multi-node TP, and remote-only multi-node TP).
///
/// Holds only [`Weak`] references to groups so dropping [`Route`] breaks all strong ownership
/// immediately without reference cycles; closing workers/remotes cancels any in-flight readiness
/// wait so the thread exits promptly.
struct ColdCoordinator {
    tx: Option<Sender<ColdItem>>,
    in_flight: Arc<Mutex<BTreeSet<ColdItem>>>,
    idle: Arc<Condvar>,
    stopped: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ColdCoordinator {
    fn spawn(groups: BTreeMap<GroupId, Weak<Group>>) -> Result<Self> {
        let (tx, rx) = crossbeam_channel::unbounded::<ColdItem>();
        let in_flight = Arc::new(Mutex::new(BTreeSet::new()));
        let idle = Arc::new(Condvar::new());
        let stopped = Arc::new(AtomicBool::new(false));
        let bg_in_flight = Arc::clone(&in_flight);
        let bg_idle = Arc::clone(&idle);
        let bg_stopped = Arc::clone(&stopped);
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let finish_entry =
            |in_flight: &Mutex<BTreeSet<ColdItem>>, idle: &Condvar, entry: &ColdItem| {
                let mut active = lock(in_flight);
                active.remove(entry);
                if active.is_empty() {
                    idle.notify_all();
                }
            };
        let thread = std::thread::Builder::new()
            .name("route-cold-install".to_owned())
            .spawn(move || {
                let _slot_guard = slot_ctx.enter();
                while let Ok((group_id, generation, key)) = rx.recv() {
                    let entry = (group_id, generation, key.clone());
                    if bg_stopped.load(Ordering::Acquire) {
                        finish_entry(&bg_in_flight, &bg_idle, &entry);
                        break;
                    }
                    let Some(group) = groups.get(&group_id).and_then(Weak::upgrade) else {
                        finish_entry(&bg_in_flight, &bg_idle, &entry);
                        continue;
                    };
                    let status = match group.cold_ready(generation, key.clone()) {
                        Ok(submission) => submission.wait(),
                        Err(error) => {
                            let fault: Arc<Fault> = Arc::new(error);
                            Status::Failed(fault)
                        }
                    };
                    if bg_stopped.load(Ordering::Acquire) {
                        finish_entry(&bg_in_flight, &bg_idle, &entry);
                        break;
                    }
                    match status {
                        Status::Success(_) => {
                            match group.install_cold(generation, key.clone(), true) {
                                Ok(submission) => {
                                    let _ = submission.wait();
                                }
                                Err(error) => {
                                    tracing::warn!(
                                        group = group_id.0,
                                        generation,
                                        runner = key.0,
                                        bucket = %key.1,
                                        %error,
                                        "failed to broadcast ordered cold graph installation"
                                    );
                                }
                            }
                        }
                        Status::Failed(fault) => {
                            tracing::warn!(
                                group = group_id.0,
                                generation,
                                runner = key.0,
                                bucket = %key.1,
                                %fault,
                                "multi-rank cold capture failed on at least one rank; discarding \
                                 stashed cold graphs so all ranks continue eagerly"
                            );
                            if let Ok(submission) =
                                group.install_cold(generation, key.clone(), false)
                            {
                                let _ = submission.wait();
                            }
                        }
                        Status::Cancelled => {}
                    }
                    finish_entry(&bg_in_flight, &bg_idle, &entry);
                }
            })
            .map_err(|error| Error::transport_source("starting route cold coordinator", error))?;
        Ok(Self {
            tx: Some(tx),
            in_flight,
            idle,
            stopped,
            thread: Some(thread),
        })
    }

    fn notifier(&self, group: GroupId) -> Option<ColdNotify> {
        let tx = self.tx.clone()?;
        let in_flight = Arc::clone(&self.in_flight);
        let idle = Arc::clone(&self.idle);
        Some(Arc::new(move |generation: u64, key: Key| {
            let entry = (group, generation, key);
            if lock(&in_flight).insert(entry.clone()) && tx.send(entry.clone()).is_err() {
                let mut active = lock(&in_flight);
                active.remove(&entry);
                if active.is_empty() {
                    idle.notify_all();
                }
            }
        }))
    }

    #[cfg(test)]
    fn wait_settled(&self) {
        let mut active = lock(&self.in_flight);
        while !active.is_empty() && !self.stopped.load(Ordering::Acquire) {
            active = service::wait(&self.idle, active);
        }
    }
}

impl Drop for ColdCoordinator {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        drop(self.tx.take());
        self.idle.notify_all();
        // Detach the handle rather than blocking `Route::drop`: closing the workers and peer links
        // immediately settles any in-flight `cold_ready` wait and ends the thread.
        drop(self.thread.take());
    }
}

/// Cross-host GPU turnstile step-boundary coordinator owned by a multi-host [`Route`].
///
/// Only constructed when `Route` runs inside a resident `Process` (`current_turnstile_hub()` is
/// `Some`) AND at least one group spans remote hosts (`!remotes.is_empty()`). Steady-state
/// overhead with zero active sanitizers is a single `Ordering::Relaxed` atomic load plus an O(1)
/// non-blocking `Submission::status()` check.
struct TurnstileCoord {
    hub: Arc<TurnstileHub>,
    engine: u64,
    expert_union: bool,
    /// Reader/writer drain fence for multi-host Expert Union (`TEP8`): normal union submissions
    /// take a shared read lock (lock-order: strictly `union_fence -> group.next`), while a
    /// sanitizer turn takes the exclusive write lock, drains all already-dispatched union batches
    /// across all hosts via `QuiesceTurnstile`, and awaits turn completion before releasing.
    union_fence: RwLock<()>,
    state: Mutex<TurnstileCoordState>,
}

struct TurnstileCoordState {
    /// `(remote, active_watch, peer_epoch)` for each unique peer link in this `Route`.
    /// `peer_epoch` increments monotonically every time `WatchTurnstile` completes on `remote`.
    remote_watches: Vec<(Arc<Remote>, Option<Submission>, u64)>,
    last_union_local_token: Option<(u64, u32)>,
    last_union_peer_epoch: u64,
}

impl TurnstileCoord {
    fn new(
        hub: Arc<TurnstileHub>,
        engine: u64,
        expert_union: bool,
        remotes: Vec<Arc<Remote>>,
    ) -> Self {
        let remote_watches = remotes.into_iter().map(|r| (r, None, 0)).collect();
        Self {
            hub,
            engine,
            expert_union,
            union_fence: RwLock::new(()),
            state: Mutex::new(TurnstileCoordState {
                remote_watches,
                last_union_local_token: None,
                last_union_peer_epoch: 0,
            }),
        }
    }

    /// Polls and lazily arms `WatchTurnstile` long-polls on remotes matching `filter` (all remotes
    /// when `None`), returning the cumulative `peer_epoch` sum across the matched remotes.
    fn poll_remote_watches(&self, filter: Option<&[Arc<Remote>]>) -> u64 {
        let mut state = lock(&self.state);
        let mut epoch_sum = 0_u64;
        for (remote, watch, peer_epoch) in &mut state.remote_watches {
            if let Some(allowed) = filter
                && !allowed.iter().any(|r| Arc::ptr_eq(r, remote))
            {
                continue;
            }
            let need_arm = match watch.as_ref().and_then(Submission::status) {
                Some(Status::Success(_)) => {
                    *peer_epoch = peer_epoch.wrapping_add(1);
                    true
                }
                Some(Status::Failed(_) | Status::Cancelled) => false,
                None => watch.is_none(),
            };
            if need_arm {
                *watch = remote.send(MainProcessRequest::WatchTurnstile, None).ok();
            }
            epoch_sum = epoch_sum.wrapping_add(*peer_epoch);
        }
        epoch_sum
    }

    /// For a non-union multi-host group (`TP8` or any group inside `DP2×TP4`), decides whether to
    /// mark host-independent `yield_step = true` right before `sequence`, enforcing per-group 1:1
    /// fairness (`sequence > order.last_yield_seq`) and per-group token deduplication under
    /// `queue_depth >= 2`.
    ///
    /// Always evaluates BOTH the leader's local `TurnstileHub` (covering local and multi-host
    /// leader sanitizers) AND `group_remotes`'s `WatchTurnstile` watches (covering peer-only solo
    /// sanitizers) without short-circuiting so neither host can starve the other.
    fn decide_group_yield(
        &self,
        sequence: u64,
        group_remotes: &[Arc<Remote>],
        order: &mut GroupOrder,
    ) -> bool {
        if sequence <= order.last_yield_seq {
            return false;
        }
        let mut should_yield = false;
        if let Some(token) = self.hub.pending_request_token()
            && order.last_local_token != Some(token)
        {
            order.last_local_token = Some(token);
            should_yield = true;
        }
        if !group_remotes.is_empty() {
            let peer_epoch = self.poll_remote_watches(Some(group_remotes));
            if peer_epoch != order.last_peer_epoch {
                order.last_peer_epoch = peer_epoch;
                should_yield = true;
            }
        }
        if should_yield {
            order.last_yield_seq = sequence;
        }
        should_yield
    }

    /// For a multi-host Expert Union (`TEP8`), gates entry into a union forward batch behind the
    /// cluster-wide `union_fence`.
    ///
    /// When a new local/leader or peer-only sanitizer request is observed, takes the exclusive
    /// write lock (blocking new union dispatches across ALL groups), drains all already-dispatched
    /// union batches naturally to completion via [`Route::quiesce_for_turnstile`] (passing
    /// `wait_peer_turn = peer_yield` so peers with pending standalone/leader sanitizers await turn
    /// completion while `union_fence.write()` is held), and for local/leader sanitizers waits
    /// event-driven on [`TurnstileHub::wait_turn_complete`].
    fn enter_union_step(&self, route: &Route) -> RwLockReadGuard<'_, ()> {
        let local = self.hub.pending_request_token();
        let peer_epoch = self.poll_remote_watches(None);
        let needs_drain = {
            let state = lock(&self.state);
            local.is_some_and(|token| state.last_union_local_token != Some(token))
                || peer_epoch != state.last_union_peer_epoch
        };
        if !needs_drain {
            return self
                .union_fence
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }

        let write_guard = self
            .union_fence
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (wait_local, peer_yield) = {
            let local_now = self.hub.pending_request_token();
            let peer_now = self.poll_remote_watches(None);
            let mut state = lock(&self.state);
            let wait_local = if let Some(token) = local_now
                && state.last_union_local_token != Some(token)
            {
                state.last_union_local_token = Some(token);
                Some(token)
            } else {
                None
            };
            let peer_yield = if peer_now != state.last_union_peer_epoch {
                state.last_union_peer_epoch = peer_now;
                true
            } else {
                false
            };
            (wait_local, peer_yield)
        };

        if wait_local.is_some() || peer_yield {
            route.quiesce_for_turnstile(peer_yield);
            if let Some((session_id, turn_gen)) = wait_local {
                self.hub.wait_turn_complete(session_id, turn_gen);
            }
        }
        drop(write_guard);

        self.union_fence
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Whether `batch` is a non-media token forward participating in an Expert Union round.
fn is_union_route_forward(batch: &ScheduleOutput, named: Option<u32>) -> bool {
    named.is_none()
        && !batch.requests.is_empty()
        && !batch.shape.is_media()
        && batch.media.is_empty()
        && matches!(batch.shape.extent, crate::batch::BatchExtent::None)
        && !matches!(batch.shape.mode, crate::batch::StepMode::Default)
}

/// A node's workers and peer links, by worker group, as the engine hands them its jobs.
pub struct Route {
    groups: Vec<Arc<Group>>,
    turnstile: Option<Arc<TurnstileCoord>>,
    _cold: Option<ColdCoordinator>,
}

impl Drop for Route {
    fn drop(&mut self) {
        // Detach all cold-admission callbacks from workers and remote links before `self._cold`
        // drops so every external `Sender<ColdItem>` closes and `ColdCoordinator`'s thread exits
        // promptly without retaining stale handlers on surviving `Worker` or `Remote` handles.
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

/// Serialized sequencing state of one worker group.
struct GroupOrder {
    sequencer: Sequencer,
    /// Last `sequence` stamped with a cross-host coordinated GPU turnstile yield (enforces 1:1
    /// step-boundary fairness).
    last_yield_seq: u64,
    /// Last local `(session_id, turn_gen)` scheduled for this group (deduplicates under
    /// `queue_depth >= 2` while allowing each group in `DP2×TP4` to schedule independently).
    last_local_token: Option<(u64, u32)>,
    /// Last cumulative `WatchTurnstile` epoch across this group's remotes already scheduled.
    last_peer_epoch: u64,
    /// Set once a fan-out fails after already dispatching to at least one rank; subsequent
    /// operations fail fast instead of deadlocking collectives on diverged rank sequence numbers.
    faulted: Option<String>,
}

impl GroupOrder {
    fn new() -> Self {
        Self {
            sequencer: Sequencer::new(),
            last_yield_seq: 0,
            last_local_token: None,
            last_peer_epoch: 0,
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

        let mut unique_remotes: Vec<Arc<Remote>> = Vec::new();
        for group in &groups {
            for remote in &group.remotes {
                if !unique_remotes.iter().any(|r| Arc::ptr_eq(r, remote)) {
                    unique_remotes.push(Arc::clone(remote));
                }
            }
        }
        let turnstile = if !unique_remotes.is_empty()
            && let Some(hub) = current_turnstile_hub()
            && let Some(scope) = current_epoch_worker_scope()
        {
            Some(Arc::new(TurnstileCoord::new(
                hub,
                scope.engine,
                scope.expert_union,
                unique_remotes,
            )))
        } else {
            None
        };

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
            Some(ColdCoordinator::spawn(multi_rank)?)
        };
        // Construct `Route` before attaching callbacks and sending `StageColdInstall` so any error
        // during handshake deterministically detaches worker/remote callbacks via `Drop for Route`.
        let route = Self {
            groups,
            turnstile,
            _cold: cold,
        };
        if let Some(coordinator) = &route._cold {
            let mut stage_acks: Vec<(GroupId, Submission)> = Vec::new();
            for group in &route.groups {
                if group.workers.len() + group.remotes.len() <= 1 {
                    continue;
                }
                let group_id = group.watermark.group();
                if let Some(notify) = coordinator.notifier(group_id) {
                    for worker in &group.workers {
                        worker.set_staged_cold_install(true);
                        worker.set_cold_notifier(Some(Arc::clone(&notify)));
                    }
                    // Register peer-side unsolicited `ColdAdmitted` handlers BEFORE sending
                    // `StageColdInstall` so any cold admission on any remote peer (including
                    // remote-only multi-node groups and asymmetric warmup) feeds `ColdCoordinator`
                    // with exact `(runner, bucket)` keys.
                    for link in &group.remotes {
                        link.on_cold_admitted(group_id, Arc::clone(&notify));
                    }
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

    /// Waits deterministically until all in-flight cross-node cold capture coordinations and their
    /// ordered `InstallCold` deliveries have completed across local and remote ranks.
    #[cfg(test)]
    pub(crate) fn wait_cold_settled(&self) {
        if let Some(cold) = &self._cold {
            cold.wait_settled();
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

    /// Hands `batch` to every rank of its group under the group's next number: the ranks that
    /// run it run it, the others pass its number. The submission completes with the batch's
    /// output and the `Finish` of each copy that ran with it, stamped by the group. A batch that
    /// a rank of this node fails after copies started with it fails with their
    /// `Finish { ok: false }` ([`Error::finished`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when nothing here serves the batch's group and phase, or a rank it
    /// names; what a queue or a peer link refuses.
    pub fn submit(&self, batch: ScheduleOutput) -> Result<Submission> {
        self.numbered(Arc::new(batch))
    }

    /// Hands a shared `Arc<ScheduleOutput>` to every rank of its group without cloning the batch on the
    /// scheduler hot path (`WorkerExecutor::submit`).
    pub(crate) fn submit_shared(&self, batch: Arc<ScheduleOutput>) -> Result<Submission> {
        self.numbered(batch)
    }

    /// Numbers `batch` for its group and hands it to the group's ranks.
    fn numbered(&self, batch: Arc<ScheduleOutput>) -> Result<Submission> {
        let group = self.group(batch.group)?;
        let named = alone(&batch)?;

        // For multi-host Expert Union (`TEP8`), acquire `union_fence` strictly BEFORE `group.next`
        // so `quiesce_for_turnstile()` can safely lock every group in canonical order without any
        // lock-order cycle. `TEP8` converges 100% on `union_fence` + `QuiesceTurnstile`, never
        // stamping per-group `yield_step`.
        let (_union_guard, hand_turnstile) = match self.turnstile.as_deref() {
            Some(coord) if coord.expert_union => {
                let guard =
                    is_union_route_forward(&batch, named).then(|| coord.enter_union_step(self));
                (guard, HandTurnstile::None)
            }
            Some(coord) => (None, HandTurnstile::Group(coord)),
            None => (None, HandTurnstile::None),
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
        group.hand(sequence, batch, named, false, &mut order, hand_turnstile)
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
            sequence,
            Arc::new(batch),
            named,
            pass,
            &mut order,
            HandTurnstile::None,
        )
    }

    /// Enqueues an ordered device-quiescing barrier behind all previously dispatched jobs across
    /// every local worker and peer link (used by `TEP8` `TurnstileCoord` and `Upstream`).
    pub(super) fn quiesce_turnstile(&self, wait_peer_turn: bool) -> Result<Option<Submission>> {
        if self.groups.is_empty() {
            return Ok(None);
        }
        self.everywhere(
            |worker| worker.control("turnstile union drain", Box::new(|_| Ok(()))),
            || MainProcessRequest::QuiesceTurnstile { wait_peer_turn },
        )
        .map(Some)
    }

    fn quiesce_for_turnstile(&self, wait_peer_turn: bool) {
        if let Ok(Some(submission)) = self.quiesce_turnstile(wait_peer_turn) {
            let _ = submission.wait();
        }
    }

    /// Maps `completion`, the buffer pool's response to `request` numbered `id`, into the device
    /// block tables of every rank of `group`, under `slot`: the slot row of the request's owner on
    /// the group, or for a group that reads a class it does not write, the slot of the request's
    /// own owner there. Every job passed to the group after it sees its entries. The submission
    /// fails when a rank's tables refuse the pair.
    ///
    /// # Errors
    ///
    /// A group nothing here serves, or what a queue or a peer link refuses.
    pub fn map(
        &self,
        group: GroupId,
        slot: u32,
        id: RequestId,
        request: Option<Request>,
        completion: Completion,
    ) -> Result<Submission> {
        let route = self.group(group)?;
        let mut order = lock(&route.next);
        order.ensure_healthy(group)?;

        let mut parts = Vec::with_capacity(route.workers.len() + route.remotes.len());
        for (index, remote) in route.remotes.iter().enumerate() {
            let frame = MainProcessRequest::map(group, slot, id, request.as_ref(), &completion);
            let reporting = (&route.watermark, route.workers.len() + index);
            match remote.send(frame, Some(reporting)) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
        }
        for worker in &route.workers {
            match worker.map(slot, id, request.clone(), completion.clone()) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
        }

        joined(parts)
    }

    /// Applies `requests` to the device block tables of every rank of `group` and stamps them:
    /// the submission completes with the requests, each with the group's stamp, the largest over
    /// its ranks of the number of the last job each had launched when it applied them. The
    /// requests are those the workers stamp: `Release`, `Detach`, `Commit`, `Transfer`,
    /// `Replicate`, and the `Finish { ok: false }` that gives a copy up.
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

        let mut parts = Vec::with_capacity(route.workers.len() + route.remotes.len());
        for (index, remote) in route.remotes.iter().enumerate() {
            let frame = MainProcessRequest::stamp(group, &requests);
            let reporting = (&route.watermark, route.workers.len() + index);
            match remote.send(frame, Some(reporting)) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
        }
        for worker in &route.workers {
            match worker.stamp(requests.clone()) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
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

    /// A submission that completes once every rank of every group, this node's workers and the
    /// peers', installed the result of every bucket of `buckets` (every bucket the generation
    /// examines, when `None`) for the prepared generation `generation` (`Worker::ready`), and
    /// fails once one of them will not. It takes no place in any group's order.
    ///
    /// # Errors
    ///
    /// What a peer link refuses.
    pub(crate) fn ready(&self, generation: u64, buckets: Option<Vec<Key>>) -> Result<Submission> {
        let mut links: Vec<&Arc<Remote>> = Vec::new();
        for group in &self.groups {
            for remote in &group.remotes {
                if !links.iter().any(|link| Arc::ptr_eq(link, remote)) {
                    links.push(remote);
                }
            }
        }

        let mut parts = Vec::new();
        for link in links {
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

        let mut links: Vec<&Arc<Remote>> = Vec::new();
        for group in &self.groups {
            for remote in &group.remotes {
                if !links.iter().any(|link| Arc::ptr_eq(link, remote)) {
                    links.push(remote);
                }
            }
        }

        let mut parts = Vec::new();
        for link in links {
            match link.send(frame(), None) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        for order in &mut orders {
                            order.mark_faulted(&error);
                        }
                    }
                    return Err(error);
                }
            }
        }
        for group in &self.groups {
            for worker in &group.workers {
                match local(worker) {
                    Ok(part) => parts.push(part),
                    Err(error) => {
                        if !parts.is_empty() {
                            for order in &mut orders {
                                order.mark_faulted(&error);
                            }
                        }
                        return Err(error);
                    }
                }
            }
        }
        joined(parts)
    }

    /// Configures whether `group`'s local workers hold completed cold captures in `Readiness` for
    /// leader-ordered [`Route::install_cold`] synchronization (`true`) or install directly (`false`).
    /// When enabled externally by a scheduler node over `StageColdInstall`, replaces any local
    /// peer-side cold notifier with `relay` so only the scheduler node's [`ColdCoordinator`]
    /// broadcasts `InstallCold` across all hosts.
    pub(crate) fn set_staged_cold_install(
        &self,
        group: GroupId,
        staged: bool,
        relay: Option<ColdNotify>,
    ) -> Result<()> {
        let route = self.group(group)?;
        for worker in &route.workers {
            worker.set_staged_cold_install(staged);
            if staged {
                worker.set_cold_notifier(relay.clone());
            }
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

    /// Atomically installs (when `install == true`) or discards (when `install == false`) stashed
    /// cold bucket `key` for `generation` on every serving local and remote rank of `group`,
    /// ordered between adjacent batches under `group`'s sequence lock.
    pub(crate) fn install_cold(
        &self,
        group: GroupId,
        generation: u64,
        key: Key,
        install: bool,
    ) -> Result<Submission> {
        self.group(group)?.install_cold(generation, key, install)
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

/// Turnstile coordination mode handed to [`Group::hand`].
enum HandTurnstile<'a> {
    None,
    Group(&'a TurnstileCoord),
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

    /// Broadcasts `InstallCold` to every serving local worker and remote peer of this group under
    /// `self.next` so every rank activates or discards `(generation, key)` between the exact same
    /// two batches.
    fn install_cold(&self, generation: u64, key: Key, install: bool) -> Result<Submission> {
        let group = self.watermark.group();
        let mut order = lock(&self.next);
        order.ensure_healthy(group)?;

        let mut parts = Vec::with_capacity(self.workers.len() + self.remotes.len());
        for link in &self.remotes {
            match link.send(
                MainProcessRequest::InstallCold {
                    group,
                    generation,
                    key: key.clone(),
                    install,
                },
                None,
            ) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
        }
        for worker in &self.workers {
            if !worker.serves(&key.1.function) {
                continue;
            }
            match worker.install_cold(generation, key.clone(), install) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    if !parts.is_empty() {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            }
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
        sequence: u64,
        batch: Arc<ScheduleOutput>,
        named: Option<u32>,
        pass: bool,
        order: &mut GroupOrder,
        turnstile: HandTurnstile<'_>,
    ) -> Result<Submission> {
        let host = self.host_work(&batch, named, pass)?;

        // Cross-host GPU turnstile step-boundary coordination:
        // - For multi-host Expert Union (`TEP8`), `Route::numbered` already drained all in-flight
        //   union batches and awaited any local/peer sanitizer turn under `union_fence.write()`.
        // - For multi-host TP/PP (`TP8` / `DP2×TP4`), stamp host-independent `yield_step: bool`
        //   onto this collective `sequence` locally and on every peer's `Submit` frame.
        let yield_step = match turnstile {
            HandTurnstile::Group(coord) if !pass && named.is_none() && host.is_none() => {
                let decision = coord.decide_group_yield(sequence, &self.remotes, order);
                if decision && !self.workers.is_empty() {
                    coord.hub.schedule_coordinated_yield(
                        GroupKey {
                            engine: coord.engine,
                            group: u32::from(self.watermark.group().0),
                        },
                        sequence,
                    );
                }
                decision
            }
            _ => false,
        };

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

        // The parts whose output counts come first, this node's before the peers': the joined
        // submission's output is its first part's.
        let mut running = Vec::new();
        let mut remote = Vec::new();
        let mut passing = Vec::new();
        let mut dispatched = 0usize;

        for (index, link) in self.remotes.iter().enumerate() {
            let link_pass = !link_runs(index);
            let frame = MainProcessRequest::submit_with_yield(
                sequence,
                link_pass,
                (*batch).clone(),
                !link_pass && yield_step,
            );
            let reporting = (&self.watermark, self.workers.len() + index);
            let part = match link.send(frame, Some(reporting)) {
                Ok(part) => part,
                Err(error) => {
                    if dispatched > 0 {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            };
            dispatched += 1;

            if link_pass {
                passing.push(part);
            } else {
                remote.push(part);
            }
        }

        let own = match here {
            Some(rank) => {
                let mut renamed = (*batch).clone();
                for row in &mut renamed.media {
                    row.rank = Some(rank);
                }
                Arc::new(renamed)
            }
            None => batch,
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
                worker.submit_guarded(sequence, Arc::clone(&own), guard)
            } else {
                worker.pass_guarded(sequence, pass_gate.clone())
            };
            let part = match sent {
                Ok(part) => part,
                Err(error) => {
                    if dispatched > 0 {
                        order.mark_faulted(&error);
                    }
                    return Err(error);
                }
            };
            dispatched += 1;
            if runs {
                running.push(part);
            } else {
                passing.push(part);
            }
        }

        running.extend(remote);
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
/// marks one read-only, or it gives a copy up.
fn stamped(request: &Request) -> bool {
    matches!(
        request,
        Request::Release { .. }
            | Request::Detach { .. }
            | Request::Commit { .. }
            | Request::Lend { .. }
            | Request::Replicate { .. }
            | Request::Finish { ok: false, .. }
    )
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

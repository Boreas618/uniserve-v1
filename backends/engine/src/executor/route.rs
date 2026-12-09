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

use std::sync::{Arc, Mutex};

use hlse_core::scheduler::Sequencer;

use super::messages::MainProcessRequest;
use crate::batch::ScheduleOutput;
use storage::runtime::{Completion, GroupId, Request, RequestId};

use super::peers::Remote;
use crate::worker::capture::Key;
use crate::worker::completion::Submission;
use crate::worker::{Error, Result};
use crate::worker::{PassGate, Watermark, Worker, alone};
use service::lock;

/// A node's workers and peer links, by worker group, as the engine hands them its jobs.
pub struct Route {
    groups: Vec<Group>,
}

/// Serialized sequencing state of one worker group.
struct GroupOrder {
    sequencer: Sequencer,
    /// Set once a fan-out fails after already dispatching to at least one rank; subsequent
    /// operations fail fast instead of deadlocking collectives on diverged rank sequence numbers.
    faulted: Option<String>,
}

impl GroupOrder {
    fn new() -> Self {
        Self {
            sequencer: Sequencer::new(),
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
        let mut groups: Vec<Group> = Vec::with_capacity(watermarks.len());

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

            groups.push(Group {
                watermark,
                workers: ranks,
                remotes: links,
                next: Mutex::new(GroupOrder::new()),
            });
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

        Ok(Self { groups })
    }

    /// The route of `group`.
    fn group(&self, group: GroupId) -> Result<&Group> {
        self.groups
            .iter()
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
        group.hand(sequence, batch, named, false, &mut order)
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
        group.hand(sequence, Arc::new(batch), named, pass, &mut order)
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
    ) -> Result<Submission> {
        let host = self.host_work(&batch, named, pass)?;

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
            let frame = MainProcessRequest::submit(sequence, link_pass, (*batch).clone());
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

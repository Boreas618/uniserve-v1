//! Production driver embedding the Verus-verified `evoserve-core` state machines
//! (`evoserve_core::scheduler::Scheduler` and `evoserve_core::requests::Requests`) directly on
//! the serving scheduler's hot path alongside the Storage Server's verified
//! `evoserve_core::buffer_pool::BufferPool`.
//!
//! Every request arrival, prefix-hit admission, batch validation/launch, batch completion,
//! multi-token commit, requeue, and request retirement transitions the verified core machines,
//! exposing verified `computed()` and `in_flight()` progress directly to Wasm `Schedule::pick`
//! and `Model::next` while keeping hot-path latency O(1) and memory bounded across long uptimes.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::num::NonZeroU32;
use std::time::Instant;

use evoserve_core::Machine as _;
use evoserve_core::decision::{Candidates, Pick};
use evoserve_core::requests::{Input as ReqInput, RecordState, Requests, Stop};
use evoserve_core::scheduler::{
    Batch as CoreBatch, Budget as CoreBudget, Input as SchedInput, Launch as CoreLaunch,
    Output as SchedOutput, Proposal, Refusal, Scheduler as CoreScheduler, Work as CoreWork,
};
use proto::request::RequestId;

use crate::batch::{Batch, BatchId};

use super::WorkerGroup;
use super::cost::{Ledger, Operation};
use super::package;

/// Verified `evoserve-core` state-machine driver held by the production [`super::Scheduler`].
pub(super) struct CoreDriver {
    scheduler: CoreScheduler,
    requests: Requests,
    queue_depth: usize,
    max_in_flight: usize,
    /// Deferred `(num_groups, max_tokens, max_calls, max_queue_depth)` ceiling update waiting for
    /// in-flight batches to drain before rebuilding `CoreScheduler`.
    pending_ceilings: Option<(u32, u32, usize, u32)>,
    /// The core's faults since the last step was launched.
    faults: Vec<evoserve_core::Fault>,
    /// Per core group, the native batches of each step the core launched there, oldest first,
    /// with the core's launch of that batch. The core holds one batch per group and step; the
    /// step's native batches of that group (one per function) are its parts, and the core's batch
    /// ends, by consuming its launch, when the last of them ends.
    launches: HashMap<u32, VecDeque<(HashSet<BatchId>, CoreLaunch)>>,
    /// Steps begun, the driver's clock the core's time is stated in.
    steps: u64,
    /// The core group of every native batch in `launches`.
    launched_batches: HashMap<BatchId, u32>,
    /// Tracks requests currently admitted in `CoreScheduler` (`request -> active`).
    active_sched: HashMap<RequestId, ()>,
    /// Tracks active request ids currently mounted in `CoreRequests` (`id -> prompt_len`).
    active_reqs: HashMap<RequestId, usize>,
    /// Per active request, FIFO queue of in-flight bounds launched in `CoreRequests`, paired with
    /// whether the step is a prefill chunk (`false`) or decode/verify progress (`true`).
    in_flight_steps: HashMap<RequestId, std::collections::VecDeque<usize>>,
    /// The inputs both machines have taken since the driver was made: the account charges each
    /// operation the inputs it fed them.
    inputs: u64,
    /// The calls, machine inputs and host time of each ledger operation since the scheduler's
    /// last report ([`Self::account`]).
    account: Ledger,
}

impl CoreDriver {
    /// Creates a core driver sized to the scheduler's worker groups and batch ceilings.
    pub(super) fn new(groups: &[WorkerGroup], max_tokens: u32, max_calls: usize) -> Self {
        let num_groups = u32::try_from(groups.len()).unwrap_or(1).max(1);
        let max_queue_depth = groups
            .iter()
            .map(|g| u32::try_from(g.config.queue_depth).unwrap_or(1))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_in_flight = (max_queue_depth as usize).max(2);
        // A request has at most as many steps in flight as its group has batches.
        let budget = CoreBudget {
            tokens: max_tokens.max(1),
            requests: u32::try_from(max_calls).unwrap_or(u32::MAX).max(1),
            queue_depth: max_queue_depth,
            call_window: max_queue_depth,
        };
        // Production starvation is enforced by wall-clock `starvation_timeout`; `CoreScheduler`
        // lends only groups with room and ready requests, and checks that a request in flight
        // stays on its group and that the step stays within stated tokens and budget.
        let scheduler = CoreScheduler::new(num_groups, budget, u32::MAX);
        let requests = Requests::new([0], max_in_flight);
        Self {
            scheduler,
            requests,
            queue_depth: max_queue_depth as usize,
            max_in_flight,
            pending_ceilings: None,
            faults: Vec::new(),
            launches: HashMap::new(),
            steps: 0,
            launched_batches: HashMap::new(),
            active_sched: HashMap::new(),
            active_reqs: HashMap::new(),
            in_flight_steps: HashMap::new(),
            inputs: 0,
            account: Ledger::default(),
        }
    }

    /// The account of the ledger operations since the scheduler's last report, which the report
    /// takes ([`Ledger::samples`]).
    pub(super) fn account(&self) -> &Ledger {
        &self.account
    }

    /// Runs `body`, the operation `operation` of the ledger, and adds its call, the machine inputs
    /// it took and its host time to the account. Observation only: the result is `body`'s.
    fn timed<R>(&mut self, operation: Operation, body: impl FnOnce(&mut Self) -> R) -> R {
        let (started, inputs) = (Instant::now(), self.inputs);
        let result = body(self);
        self.account.add(operation, self.inputs - inputs, started);
        result
    }

    /// Feeds `input` to the core's scheduler, counting it.
    fn feed_scheduler(&mut self, input: SchedInput) {
        self.inputs += 1;
        self.scheduler.take(input);
    }

    /// Feeds `input` to the core's request records, counting it.
    fn feed_requests(&mut self, input: ReqInput) {
        self.inputs += 1;
        self.requests.take(input);
    }

    /// Registers a newly arrived generation request in `CoreRequests` ([`Self::arrive`]).
    pub(super) fn on_arrive(&mut self, id: RequestId, prompt: &[u32], seed: u64) {
        self.timed(Operation::Arrive, |driver| driver.arrive(id, prompt, seed));
    }

    /// Commits in `CoreRequests` the prompt prefix reused from cache upon admission
    /// ([`Self::admitted`]).
    pub(super) fn on_admitted(&mut self, id: RequestId, cached_tokens: u32) {
        self.timed(Operation::Admitted, |driver| {
            driver.admitted(id, cached_tokens);
        });
    }

    /// The work of a step the core has accepted so far ([`Self::step`]).
    pub(super) fn begin_step(&mut self) -> StepPick {
        self.timed(Operation::Step, Self::step)
    }

    /// Whether the core admits request `id` computing `tokens` tokens on core group `group` in
    /// the step `pick` holds ([`Self::check`]).
    pub(super) fn admits(
        &mut self,
        pick: &StepPick,
        group: u32,
        id: RequestId,
        pending: u32,
        tokens: u32,
    ) -> Result<(), package::Fault> {
        self.timed(Operation::Check, |driver| {
            driver.check(pick, group, id, pending, tokens)
        })
    }

    /// Launches the step `pick` holds as the native batches `sealed` ([`Self::launch_step`]).
    pub(super) fn launch(
        &mut self,
        pick: StepPick,
        sealed: &[Batch],
        groups: &[WorkerGroup],
    ) -> Result<(), String> {
        self.timed(Operation::Launch, |driver| {
            driver.launch_step(pick, sealed, groups)
        })
    }

    /// Ends native batch `batch_id` in `CoreScheduler` ([`Self::finish`]).
    pub(super) fn on_batch_finished(&mut self, batch_id: BatchId) {
        self.timed(Operation::Finish, |driver| driver.finish(batch_id));
    }

    /// Commits a finished token step in `CoreRequests` ([`Self::commit`]).
    pub(super) fn on_token_commit(&mut self, id: RequestId, committed: u32, new_tokens: &[u32]) {
        self.timed(Operation::Commit, |driver| {
            driver.commit(id, committed, new_tokens);
        });
    }

    /// Retires a request from `CoreScheduler` and `CoreRequests` ([`Self::discard`]).
    pub(super) fn on_discard(&mut self, id: RequestId) {
        self.timed(Operation::Discard, |driver| driver.discard(id));
    }

    /// Current `CoreScheduler` queue-depth ceiling.
    pub(super) fn queue_depth(&self) -> usize {
        self.queue_depth
    }

    /// Applies `(num_groups, max_tokens, max_calls, max_queue_depth)` when no batches are in flight.
    fn apply_ceilings(&mut self, (num_groups, max_tokens, max_calls, max_queue_depth): (u32, u32, usize, u32)) {
        let budget = CoreBudget {
            tokens: max_tokens.max(1),
            requests: u32::try_from(max_calls).unwrap_or(u32::MAX).max(1),
            queue_depth: max_queue_depth.max(1),
            call_window: max_queue_depth.max(1),
        };
        // The rebuilt scheduler holds no batch the old one launched.
        self.scheduler = CoreScheduler::new(num_groups.max(1), budget, u32::MAX);
        self.launches.clear();
        self.queue_depth = max_queue_depth.max(1) as usize;
        self.max_in_flight = self.queue_depth.max(2);
        if self.active_reqs.is_empty() {
            self.requests = Requests::new([0], self.max_in_flight);
        }
        self.active_sched.clear();
    }

    /// Updates `CoreScheduler`'s budget ceilings (including `queue_depth`) when a generation
    /// reshape or step-level `Tune` changes limits; if batches are currently in flight, applies
    /// the new ceilings as soon as they finish.
    pub(super) fn reset_ceilings(&mut self, groups: &[WorkerGroup], max_tokens: u32, max_calls: usize) {
        let num_groups = u32::try_from(groups.len()).unwrap_or(1).max(1);
        let max_queue_depth = groups
            .iter()
            .map(|g| u32::try_from(g.config.queue_depth).unwrap_or(1))
            .max()
            .unwrap_or(1)
            .max(1);
        let target = (num_groups, max_tokens, max_calls, max_queue_depth);
        if self.launched_batches.is_empty() {
            self.pending_ceilings = None;
            self.apply_ceilings(target);
        } else {
            self.pending_ceilings = Some(target);
        }
    }

    /// Registers a newly arrived generation request in `CoreRequests`. `CoreScheduler` holds it
    /// from the statement of its first call on ([`Self::admits`]): its liveness bound is over
    /// requests that run, and a request that waits for its admission computes nothing a step
    /// could name, so its wait is the base's to judge (`Scheduler::update_stats_wait`).
    fn arrive(&mut self, id: RequestId, prompt: &[u32], seed: u64) {
        if prompt.is_empty() {
            return;
        }
        // A record of this id that ended leaves before the id is admitted again; a running one is
        // a duplicate arrival.
        match self.requests.get(id.0).map(|record| record.state) {
            Some(RecordState::Running) => return,
            Some(RecordState::Done) => {
                self.feed_requests(ReqInput::Forget { request: id.0 });
                self.drain_requests();
            }
            None => {}
        }
        // The native request table still applies this request's stop rules until the scheduler
        // runs on `Serving`; the shadow record states no stop fact of its own.
        self.feed_requests(ReqInput::Admit {
            request: id.0,
            prompt: prompt.to_vec(),
            seed,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        self.drain_requests();
        self.feed_requests(ReqInput::Mount { request: id.0 });
        self.drain_requests();
        self.active_reqs.insert(id, prompt.len());
        self.in_flight_steps.entry(id).or_default().clear();
    }

    /// Commits in `CoreRequests` the prompt prefix blocks reused from cache upon admission: the
    /// record reaches them with no step (`Mapped`).
    fn admitted(&mut self, id: RequestId, cached_tokens: u32) {
        let cached = cached_tokens as usize;
        if cached == 0 {
            return;
        }
        let Some(rec) = self.requests.get(id.0) else {
            return;
        };
        if rec.computed() >= cached || cached >= rec.total_len() || rec.in_flight() > 0 {
            return;
        }
        self.feed_requests(ReqInput::Mapped {
            request: id.0,
            prefix: cached,
        });
        self.drain_requests();
    }

    /// The work of a step the core has accepted so far, one core batch per worker group. The step
    /// clock gives the core the step's time.
    fn step(&mut self) -> StepPick {
        self.tick();
        StepPick::default()
    }

    /// Gives the core the driver's step clock.
    fn tick(&mut self) {
        self.steps += 1;
        self.feed_scheduler(SchedInput::Tick { now: self.steps });
        self.drain_scheduler();
    }

    /// Asks the core whether request `id` may compute `tokens` tokens on core group `group` in
    /// the step `pick` holds, beside the work it already holds. `pending` is what the request has
    /// waiting by its own state, the fact `Model::next` stated: the prompt left for an ingest call,
    /// one token for a decode, one and its drafts for a verification.
    ///
    /// The answer is the core's pure `Scheduler::accepts` of this work added to the step's
    /// proposal: the step's decision (`Scheduler::judge` of the step with the work added, as an
    /// answer of its decision, [`answer`]) relative to the work already accepted, judged in time
    /// independent of the step's size and logarithmic in the requests the core holds. The caller
    /// asks before it changes anything of its own: a refused call leaves nothing behind (neither
    /// the request's progress nor its batch row), and an accepted one is added to `pick` with
    /// [`StepPick::add`] once the caller placed its row. Between two calls the core's state
    /// changes only by the statement of the asking request's waiting tokens, which no other work
    /// of the step depends on; the launch judges the whole step again
    /// ([`Self::launch_step`]).
    fn check(
        &mut self,
        pick: &StepPick,
        group: u32,
        id: RequestId,
        pending: u32,
        tokens: u32,
    ) -> Result<(), package::Fault> {
        // The request's waiting tokens are a fact of its state, given to the core before it
        // judges the answer that names it; the first statement registers the request.
        if self.scheduler.pending(id.0) != Some(pending) {
            self.feed_scheduler(SchedInput::Demand {
                request: id.0,
                pending,
            });
            self.drain_scheduler();
            self.active_sched.insert(id, ());
        }

        let work = CoreWork {
            request: id.0,
            tokens,
        };
        self.scheduler
            .accepts(&pick.proposal, group, &work)
            .map_err(|refusal| {
                package::Fault::Illegal(format!(
                    "evoserve-core scheduler refused request {} on group {group}: {}",
                    id.0,
                    refused(&refusal)
                ))
            })
    }

    /// Whether the core accepts `batches` as the answer of its step decision: every group and
    /// request one it lends ([`answer`]), and the answer within what no type states (`Pinned`,
    /// `BeyondPending`, `BeyondBudget`).
    fn judged(&self, batches: &[CoreBatch]) -> Result<(), String> {
        let mut unlent = None;
        let judged = self
            .scheduler
            .judge(|requests, groups| answer(requests, groups, batches, &mut unlent));
        match unlent {
            Some(unlent) => Err(unlent),
            None => judged.map_err(|fault| fault.to_string()),
        }
    }

    /// Launches the step `pick` holds, the answer of the core's step decision
    /// (`Scheduler::decide`), as the native batches `sealed`, and records each accepted call's
    /// in-flight bound in `CoreRequests` (`Input::Launch`).
    ///
    /// Every call of `pick` was accepted by [`Self::admits`] against the state the decision sees, so a
    /// refusal here is a defect of the scheduler's own bookkeeping, returned as an error the
    /// caller fails the scheduler with: native progress already advanced for these calls.
    fn launch_step(
        &mut self,
        pick: StepPick,
        sealed: &[Batch],
        groups: &[WorkerGroup],
    ) -> Result<(), String> {
        if let Some(defect) = pick.defect {
            return Err(defect);
        }
        let batches = pick.proposal.batches();
        if batches.is_empty() {
            return Ok(());
        }
        // The calls were accepted against the state the decision sees.
        if let Err(refusal) = self.judged(batches) {
            return Err(format!(
                "evoserve-core refused a step whose every call it accepted: {refusal}"
            ));
        }
        self.faults.clear();
        // The step's decision is one input of the core's scheduler.
        self.inputs += 1;
        self.scheduler.decide(|requests, groups| {
            let mut unlent = None;
            answer(requests, groups, batches, &mut unlent)
        });
        let launched = self.drain_scheduler();
        if let Some(fault) = self.faults.first() {
            return Err(format!(
                "evoserve-core refused a step whose every call it accepted: {fault:?}"
            ));
        }

        // The core's batch of each group is the step's native token batches of that group.
        for launch in launched {
            let group = launch.group();
            let parts: HashSet<BatchId> = sealed
                .iter()
                .filter(|batch| core_group(batch, groups) == Some(group))
                .map(|batch| batch.id)
                .collect();
            for &id in &parts {
                self.launched_batches.insert(id, group);
            }
            self.launches
                .entry(group)
                .or_default()
                .push_back((parts, launch));
        }

        for (id, bound) in pick.launches {
            if self.active_reqs.contains_key(&id) {
                self.feed_requests(ReqInput::Launch {
                    request: id.0,
                    bound,
                });
                self.drain_requests();
                self.in_flight_steps.entry(id).or_default().push_back(bound);
            }
        }
        Ok(())
    }

    /// Notifies `CoreScheduler` that native batch `batch_id` ended on its worker group: the
    /// core's batch of that group and step ends once each of its native batches ended, in the
    /// order the core launched them.
    fn finish(&mut self, batch_id: BatchId) {
        if let Some(group) = self.launched_batches.remove(&batch_id) {
            let queue = self.launches.entry(group).or_default();
            if let Some((parts, _)) = queue
                .iter_mut()
                .find(|(parts, _)| parts.contains(&batch_id))
            {
                parts.remove(&batch_id);
            }
            let mut ended = Vec::new();
            while queue.front().is_some_and(|(parts, _)| parts.is_empty()) {
                if let Some((_, launch)) = queue.pop_front() {
                    ended.push(launch);
                }
            }
            for launch in ended {
                self.feed_scheduler(launch.finished());
                self.drain_scheduler();
            }
        }
        if self.launched_batches.is_empty()
            && let Some(target) = self.pending_ceilings.take()
        {
            self.apply_ceilings(target);
        }
    }

    /// Commits a finished token step in `CoreRequests`, advancing `computed()` by `committed`
    /// (`1..=bound`) and appending `new_tokens` to the durable generated token record.
    fn commit(&mut self, id: RequestId, committed: u32, new_tokens: &[u32]) {
        let Some(bound) = self
            .in_flight_steps
            .get_mut(&id)
            .and_then(std::collections::VecDeque::pop_front)
        else {
            return;
        };
        let Some(rec) = self.requests.get(id.0) else {
            return;
        };
        let committed = (committed as usize).clamp(1, bound);
        let new_pos = rec.computed() + committed;
        let total_len = rec.total_len();

        self.feed_requests(ReqInput::RankFinish {
            request: id.0,
            rank: 0,
        });
        self.drain_requests();
        self.feed_requests(ReqInput::ContextCommit {
            request: id.0,
            committed,
        });
        self.drain_requests();

        if new_pos < total_len {
            self.feed_requests(ReqInput::RecordCommitTokens {
                request: id.0,
                tokens: Vec::new(),
                named_outputs: BTreeMap::new(),
            });
        } else {
            let expected = new_pos - total_len + 1;
            if new_tokens.len() == expected {
                self.feed_requests(ReqInput::RecordCommitTokens {
                    request: id.0,
                    tokens: new_tokens.to_vec(),
                    named_outputs: BTreeMap::new(),
                });
            } else {
                // Terminal/transfer step emitting no additional continuation token: finish record.
                self.feed_requests(ReqInput::RecordFinish {
                    request: id.0,
                    named_outputs: BTreeMap::new(),
                });
                self.active_reqs.remove(&id);
                self.in_flight_steps.remove(&id);
            }
        }
        self.drain_requests();
    }

    /// Retires a request from `CoreScheduler` and `CoreRequests` upon completion, cancellation,
    /// preemption, or requeue; its ended record is forgotten, so memory stays O(active) over
    /// unbounded uptime.
    fn discard(&mut self, id: RequestId) {
        if self.active_sched.remove(&id).is_some() {
            self.feed_scheduler(SchedInput::Dropped { request: id.0 });
            self.drain_scheduler();
        }
        if self.active_reqs.remove(&id).is_some() {
            self.feed_requests(ReqInput::Discard { request: id.0 });
            self.drain_requests();
        }
        self.in_flight_steps.remove(&id);
        if self.requests.get(id.0).is_some() {
            self.feed_requests(ReqInput::Forget { request: id.0 });
            self.drain_requests();
        }
    }

    /// Returns verified `(computed, in_flight)` token progress for `id` from `CoreRequests`.
    pub(super) fn progress(&self, id: RequestId) -> Option<(u32, u32)> {
        // The read is timed with the views it serves (`cost::Decision::Views`): counted here.
        self.account.count(Operation::Progress);
        if !self.active_reqs.contains_key(&id) {
            return None;
        }
        let rec = self.requests.get(id.0)?;
        Some((
            u32::try_from(rec.computed()).unwrap_or(u32::MAX),
            u32::try_from(rec.in_flight()).unwrap_or(u32::MAX),
        ))
    }

    /// Takes the core scheduler's outputs: its faults are recorded, and the launches are returned
    /// in the order the core gave them.
    fn drain_scheduler(&mut self) -> Vec<CoreLaunch> {
        let mut launched = Vec::new();
        while let Some(output) = self.scheduler.next() {
            match output {
                SchedOutput::Launch(launch) => launched.push(launch),
                SchedOutput::Fault(fault) => self.faults.push(fault),
            }
        }
        launched
    }

    fn drain_requests(&mut self) {
        while self.requests.next().is_some() {}
    }
}

/// An answer of the core's step decision ([`CoreScheduler::decide`]).
type Answer<'s> = Vec<(Pick<'s, u32>, Vec<(Pick<'s, u64>, NonZeroU32)>)>;

/// `batches`, the step's work as the engine formed it, as the answer of the core's step
/// decision: each group and request the pick of it among the candidates the core lends.
///
/// The engine forms a step from the schedule's answer over its own request table, so the core's
/// decision is re-expressed here by naming its candidates; a group or request the core does not
/// lend (a group whose queue is full, a request with no tokens waiting or at the queue's depth,
/// one named twice, a work of no token) is set in `unlent`, and the answer is then empty.
#[expect(
    clippy::disallowed_methods,
    reason = "the engine's own request table still forms the step, so this is the one host code \
              that names the core's candidates by their views, until the core lends the schedule \
              its candidates directly"
)]
fn answer<'s>(
    requests: Candidates<'s, u64>,
    groups: Candidates<'s, u32>,
    batches: &[CoreBatch],
    unlent: &mut Option<String>,
) -> Answer<'s> {
    let mut requests: HashMap<u64, Pick<'s, u64>> = requests
        .split()
        .into_iter()
        .map(|(pick, id)| (id, pick))
        .collect();
    let mut groups: HashMap<u32, Pick<'s, u32>> = groups
        .split()
        .into_iter()
        .map(|(pick, id)| (id, pick))
        .collect();

    let mut answer = Vec::with_capacity(batches.len());
    for batch in batches {
        let Some(group) = groups.remove(&batch.group) else {
            *unlent = Some(refused(&Refusal::Group(batch.group)));
            return Vec::new();
        };

        let mut work = Vec::with_capacity(batch.work.len());
        for entry in &batch.work {
            let Some(request) = requests.remove(&entry.request) else {
                *unlent = Some(refused(&Refusal::Request(entry.request)));
                return Vec::new();
            };
            let Some(tokens) = NonZeroU32::new(entry.tokens) else {
                *unlent = Some(refused(&Refusal::Empty(entry.request)));
                return Vec::new();
            };
            work.push((request, tokens));
        }
        answer.push((group, work));
    }
    answer
}

/// Why the core does not accept a piece of work of a step, as the scheduler reports it.
fn refused(refusal: &Refusal) -> String {
    match refusal {
        Refusal::Group(group) => {
            format!("the core lends no batch of group {group} in this step: its queue is full")
        }
        Refusal::Request(request) => format!(
            "the core lends no step of request {request}: it has no tokens waiting, its steps in \
             flight fill the queue's depth, or the step names it twice"
        ),
        Refusal::Empty(request) => format!("request {request} computes no token"),
        Refusal::Fault(fault) => fault.to_string(),
    }
}

/// The core's group index of native batch `batch`: its worker group's position among `groups`.
fn core_group(batch: &Batch, groups: &[WorkerGroup]) -> Option<u32> {
    let index = groups.iter().position(|group| group.id() == batch.group)?;
    u32::try_from(index).ok()
}

/// The work of one step the core has accepted call by call ([`CoreDriver::admits`]): one core
/// batch per worker group, whatever functions the group's native batches of the step run.
#[derive(Debug, Default)]
pub(super) struct StepPick {
    /// The step's core batches, with the totals and requests the core judges the next call by.
    proposal: Proposal,
    /// Each accepted call's request and token count, in the order they were accepted.
    launches: Vec<(RequestId, usize)>,
    /// A call added that the proposal could not hold (its request already named): a defect of
    /// the caller's own, which fails the step's launch.
    defect: Option<String>,
}

impl StepPick {
    /// Adds the call the core accepted and the caller placed in its batch.
    pub(super) fn add(&mut self, group: u32, id: RequestId, tokens: u32) {
        let work = CoreWork {
            request: id.0,
            tokens,
        };
        if self.proposal.push(group, work) {
            self.launches.push((id, tokens as usize));
        } else {
            self.defect.get_or_insert_with(|| {
                format!(
                    "the step added request {} on group {group} beside a call of it, or beyond \
                     the step's totals",
                    id.0
                )
            });
        }
    }
}

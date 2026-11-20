//! The scheduler of one data-parallel rank (`specs/scheduler-design.md`, SD).
//!
//! One [`Scheduler`] runs on its own thread: vLLM's scheduler, with one [`Request`] row per
//! request, one `schedule` that visits the running requests and then the waiting queue, and one
//! `update` that applies a batch's output. Everything that reaches its thread arrives as a
//! [`Message`] on one channel, everything it reports leaves as an [`Output`], and the batches it
//! forms go to the [`Executor`] of its worker groups. Every memory a request holds is a block of
//! the buffer pool (`specs/buffer-pool.md`, BP), which the scheduler programs through its queue
//! pair (`queue.rs`): it writes requests into the submission queue and reads their completions,
//! both in shared memory, and never waits for one (SD §3.1, §4.1; BP §9, §11).
//!
//! This file holds the scheduler's state (SD §2.1, §2.5), the messages in and out (§2.4, §2.5),
//! the constructor with startup checks (§7.1), and the step loop (§3.1).
//!
//! The submodules form a strict acyclic layer hierarchy:
//! - Layer 0: `group` — worker group capacity, layout, and occupancy.
//! - Layer 1: `request` — per-request state, progress, stops, and video plan rules.
//! - Layer 2: `kv` — KV cache tracking, region capacity, admission/running/completion decisions.
//! - Layer 3: `stats` (stats + probes), `rows` (batch row building), `video` (placement & crossings).
//! - Layer 4: `queue` — buffer-pool queue pair, stamping, completion routing, and KV bridges.
//! - Layer 5: `lifecycle` — request arrival, admission settlement, cancellation, and release.
//! - Layer 6: `package` (schedule registry), `drain` (drain & region bounds), `handoff` (KV handoff).
//! - Layer 7: `schedule` — step scheduling, placement, lookahead allocation, crossings, preemption.
//! - Layer 8: `update` — batch output application and completion dispatch.

mod drain;
mod group;
mod handoff;
mod kv;
mod lifecycle;
mod package;
mod queue;
mod request;
mod rows;
mod schedule;
mod stats;
pub(crate) use stats::STATS_PERIOD;
#[cfg(test)]
pub(crate) mod tests;
mod update;
mod video;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::batch::{Batch, BatchId, BatchOutput, Capacity, Generations, Phase};
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use proto::config::{SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::report::SchedulerStats;
use proto::request::{Event, FinishReason, GenerationLimits, MigrationCause, RequestId};
use storage::runtime::{self, Completion, GroupId, OwnerId, Tier};
use storage::{Interest, QueuePair, Signals};

/// The executor of a scheduler's worker groups, as the scheduler drives it (BP §9 and §17, A1
/// to A4).
///
/// - `submit`: the batch's output arrives exactly once as [`Message::Output`].
/// - `map`: a completion that gives entries (`Attached`, `Allocated`, `Pinned`, `Transferred`,
///   `Copy`, and the responses to a copy's `Finish`: `Loaded`, `Cloned`, `Duplicate`), with the
///   request it responds and that request's number, is written into `group`'s device block tables
///   at the positions the request names, under `slot` (the slot row of the request's owner on
///   that group; for a group that reads a class it does not write, the slot of the request's own
///   owner there), or its copies are queued, before the group's next batch launches. The entries
///   of a `Load` or a `Clone` appear with the response to its `Finish`, read-only for a `Load` and
///   writable for a `Clone`. The executor writes no entry from any other source. A queued copy
///   runs with the group's next batch, and its `Finish { copy, ok, after }`, with the group's
///   stamp, returns in [`Message::Submit`].
/// - `stamp`: `Release`, `Detach`, `Commit` and `Transfer`, and the `Finish { ok: false }` that
///   gives a copy up, are applied to `group`'s device block tables (the entries a `Release`, a
///   `Detach` or a `Transfer` names are removed, the entry a `Commit` names is marked read-only; a
///   given-up copy joins no further batch and is dropped if it has not started), stamped with
///   the sequence of the last batch the group launched in their `after`, and every one of them
///   returns in [`Message::Submit`]. A given-up copy that has started is covered by that stamp
///   and gets no `Finish` of its own.
/// - A batch writes only entries that came from `Allocated` or `Cloned` and that no `Commit` has
///   marked, and a copy's destination is written only by that copy.
pub trait Executor: Send {
    /// Runs a batch on its group.
    fn submit(&self, batch: Batch);

    /// Writes the entries a completion gives into `group`'s device block tables, or queues its
    /// copies.
    fn map(
        &self,
        group: GroupId,
        slot: u32,
        id: storage::runtime::RequestId,
        request: storage::runtime::Request,
        completion: storage::runtime::Completion,
    );

    /// Applies requests to `group`'s device block tables and returns them stamped.
    fn stamp(&self, group: GroupId, requests: Vec<storage::runtime::Request>);
}

pub(crate) use group::WorkerGroup;
pub use group::{Ceilings, ceilings};
use kv::Kv;
use lifecycle::{Deferred, migratable};
pub use package::Fault;
use package::Schedule;
use queue::Relay;
pub(crate) use request::{Blocks, Request, RequestStatus};

/// The tracing target of the scheduler's step trace, at debug level.
pub(super) const STEPS: &str = "engine::scheduler::steps";

/// The phases whose calls hold a sequence of tokens in a group's KV cache, which the group's
/// longest sequence bounds.
const SEQUENCE_PHASES: [Phase; 4] = [Phase::Prefill, Phase::Decode, Phase::Verify, Phase::Refill];

/// What a refusal of the identities of the weights that compute the encoder outputs names.
pub(super) const ENCODER_IDENTITIES: &str =
    "identities of the weights that compute their encoder outputs";

/// The engine's error: what ends a scheduler, fails a batch or refuses an operation.
#[derive(Debug)]
pub enum Error {
    /// The schedule faulted (`specs/design.md` §4.4).
    Schedule(Fault),
    /// The executor failed a batch or its group.
    Executor(String),
    /// The buffer pool or the queue pair broke the interface, or responded to a request the
    /// scheduler chose from its own counts with a refusal.
    Storage(String),
    /// A request or an operation the scheduler refuses as stated.
    InvalidRequest(String),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schedule(fault) => write!(formatter, "the schedule faulted: {fault}"),
            Self::Executor(message) => write!(formatter, "an executor failed: {message}"),
            Self::Storage(message) => write!(formatter, "the buffer pool failed: {message}"),
            Self::InvalidRequest(message) => write!(formatter, "invalid request: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// What reaches the scheduler's thread, on its one channel (vLLM's engine-core input queue).
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a batch and its output travel once per batch, by value, as the message itself"
)]
pub enum Message {
    /// A request from the daemon, with the event window its consumer stated.
    AddRequest(proto::request::Request, std::num::NonZeroU32),
    /// A warm-up request of the engine (SD §3.2), with the event window it is scheduled under.
    WarmUp(Box<proto::request::GenerationRequest>, std::num::NonZeroU32),
    /// End a request: `Cancelled`, `Aborted`, or `Stop` when the daemon's decoder matched a stop
    /// string.
    Cancel(RequestId, FinishReason),
    /// The output tokens of a request that the daemon's decoder has passed.
    Acknowledge(RequestId, u32),
    /// The events of a request its consumer took: credit returned.
    Consumed(RequestId, u32),
    /// A submitted batch's output, from the executor, exactly once per batch.
    Output(Batch, Result<BatchOutput, Error>),
    /// From the executor: the requests a group's workers applied to its device block tables,
    /// each with the group's stamp, and the stamped `Finish` of each copy they ran.
    Submit(Vec<runtime::Request>),
    /// From the executor: a job of a worker group outside a batch, a `map` or a `stamp`, failed.
    Failed(Error),
    /// How the full pages of a request that imports a lend arrive, chosen by the KV program.
    Path(RequestId, scheduling::kv::Path),
    /// Form no batch; the reply is sent once nothing is in flight.
    Pause(Sender<()>),
    Resume,
    /// Admit nothing new; running requests end or migrate for the cause by the deadline, and with
    /// no deadline every request held runs to its end; with `true`, give device memory back.
    Drain(MigrationCause, Option<Instant>, bool, Sender<()>),
    /// The schedule of a generation's module serves from the next step.
    SetSchedule(Option<registry::Module>, Sender<Result<(), Error>>),
    /// Serve the schedule the last `SetSchedule` replaced.
    RollbackSchedule(Sender<Result<(), Error>>),
    /// Drop the schedule kept for rollback.
    CommitSchedule,
    /// Form every batch from the next step on within a kernel generation's captured graphs.
    SetGraphs(Arc<GraphLimits>, Sender<()>),
    /// Evict every cached block the scheduler knows of; held requests keep theirs.
    Flush(Sender<()>),
    /// `Resize { region, units }` at the buffer pool; replies with the units the region reached.
    Resize(u8, u32, Sender<u32>),
    /// `Resize { region, units }` bounding the region to `units`; replies once it holds at most
    /// `units`.
    Bound(u8, u32, Sender<u32>),
    /// Store cached blocks in region `region`'s tail past `units` to the host tier before shrink.
    Demote(u8, u32, Sender<u32>),
    /// End every request the scheduler holds, aborted, and stop.
    Shutdown,
}

/// What leaves the scheduler's thread, on its one channel (vLLM's `EngineCoreOutputs`).
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a request's event and the statistics travel by value as the message itself"
)]
pub enum Output {
    /// Requests' events, to the daemon, each request's in the order they happened.
    Events(Vec<(RequestId, Event)>),
    /// The statistics of the last second.
    Stats(SchedulerStats),
    /// The serving schedule faulted and was rolled back or restarted.
    ScheduleRolledBack(String),
    /// A batch computed non-finite logits for these requests.
    NumericalFault(BatchId, Vec<RequestId>),
    /// A region, by its number, and its units after a shrink of a drain.
    Shrunk(u8, u32),
    /// A request imports what a prefill replica lent; the engine responds with [`Message::Path`].
    Handoff(RequestId, scheduling::kv::Handoff),
    /// The scheduler stopped.
    Failed(Error),
}

/// What a kernel generation's graphs bound a scheduler's steps to (`Message::SetGraphs`).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphLimits {
    /// The scheduler configuration before it is lowered to the groups ([`resolved`]).
    pub config: SchedulerConfig,
    /// The shapes each group's workers captured, which replace its capacity's.
    pub buckets: Vec<(GroupId, Vec<crate::batch::Shape>)>,
    /// The phases each group's workers serve under the generation.
    pub phases: Vec<(GroupId, u32)>,
    /// The most likely tokens a request may ask for at a position (`max_logprobs`).
    pub max_logprobs: u32,
}

/// What one step may assemble (`specs/configuration.md` §7, step values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Budget {
    /// The configuration revision the values are of, which the step's batches name.
    pub(crate) revision: u64,
    /// Tokens of the step.
    pub(crate) tokens: u32,
    /// Calls of the step.
    pub(crate) calls: usize,
    /// Prompt tokens one request prefills in the step, at most `tokens`.
    pub(crate) chunk: u32,
    /// Waiting requests before a submission is refused; unbounded when `None`.
    pub(crate) queued: Option<usize>,
    /// Whether the step reads and writes cached prefixes, where the group's cache does.
    pub(crate) prefix_caching: bool,
    /// Whether the step offloads pages to the host tier, where the group's cache does.
    pub(crate) host_tier: bool,
    /// The bytes the copies started with each of the step's batches move together.
    pub(crate) copy_budget: u64,
    /// The state blocks a running request of a model that keeps a recurrent state holds.
    pub(crate) state_blocks: u32,
}

impl Budget {
    /// The budget of a step under `tuning` within `ceilings`, for a scheduler resolved to
    /// `config`.
    pub(crate) fn of(tuning: &Tuning, ceilings: &Ceilings, config: &SchedulerConfig) -> Self {
        let count = |value: NonZeroUsize| u32::try_from(value.get()).unwrap_or(u32::MAX);
        let resolved = u32::try_from(config.max_num_batched_tokens).unwrap_or(u32::MAX);
        let tokens = tuning
            .max_num_batched_tokens
            .map_or(resolved, count)
            .clamp(1, ceilings.tokens.max(1));
        let chunk = tuning
            .chunked_prefill_size
            .map_or(tokens, count)
            .clamp(1, tokens);
        let calls = tuning
            .max_batch
            .get()
            .min(ceilings.rows)
            .min(config.max_running_requests)
            .max(1);
        Self {
            revision: tuning.revision,
            tokens,
            calls,
            chunk,
            queued: tuning.max_queued_requests.map(NonZeroUsize::get),
            prefix_caching: tuning.prefix_caching,
            host_tier: tuning.host_tier,
            copy_budget: tuning.copy_budget,
            state_blocks: crate::batch::cache::state_blocks(
                u32::try_from(config.draft_tokens).unwrap_or(u32::MAX),
            ),
        }
    }
}

/// The scheduler of one data-parallel rank and its state (SD §2.1, §2.5).
pub struct Scheduler {
    config: SchedulerConfig,
    stated: SchedulerConfig,
    tuning: Arc<ArcSwap<Tuning>>,
    budget: Budget,
    ceilings: Ceilings,
    limits: GenerationLimits,
    epoch: u64,
    session: u32,
    requests: HashMap<RequestId, Request>,
    waiting: VecDeque<RequestId>,
    prefetches: Vec<(RequestId, runtime::Request)>,
    running: Vec<RequestId>,
    groups: Vec<WorkerGroup>,

    queue: QueuePair,
    seen: Signals,
    held: Vec<runtime::Request>,
    stamping: HashMap<u64, (runtime::Request, u8, Vec<runtime::Request>)>,
    outstanding: HashMap<u64, (Option<OwnerId>, runtime::Request, usize)>,
    next_submission: u64,

    registers: runtime::Registers,
    kv: Kv,
    owners: HashMap<OwnerId, RequestId>,
    next_owner: u64,
    short: HashMap<RequestId, (usize, u32, Vec<runtime::Request>)>,
    copies: HashMap<u64, (GroupId, Instant)>,
    unmapped: HashMap<OwnerId, Vec<(GroupId, runtime::RequestId, runtime::Request, Completion)>>,
    released: Vec<bool>,

    schedule: Schedule,
    step_times: HashMap<(String, u32, u32), u64>,
    next: HashMap<RequestId, (request::Progress, Option<uniserve::model::Call>)>,
    executor: Box<dyn Executor>,
    output: Sender<Output>,
    outbox: Option<Vec<(RequestId, Event)>>,
    stats: SchedulerStats,
    published: Instant,
    generations: Arc<Generations>,
    paused: bool,
    stopped: bool,
    closing: bool,
    boundary: Vec<Sender<()>>,
    draining: Option<(Sender<()>, MigrationCause, Option<Instant>, bool)>,
    warm_ups: HashMap<RequestId, Option<Deferred>>,
    resizing: Vec<(u8, Option<Sender<u32>>)>,
    bounded: Vec<(u8, Sender<u32>)>,
    tails: Vec<(u8, Sender<u32>)>,
    demoting: Vec<(HashSet<storage::Key>, u32, Sender<u32>)>,
    next_batch: u64,
    step: u64,
    index: u32,
}

impl Scheduler {
    /// A scheduler of the session the engine opened with `layout` and that `opened` responded.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when the layout and its response do not state this scheduler.
    /// [`Error::InvalidRequest`] for a deployment the startup checks refuse ([`resolved`]).
    /// [`Error::Schedule`] when the schedule module fails to instantiate.
    #[expect(
        clippy::too_many_arguments,
        reason = "the scheduler's parts come from five owners: the configuration, the session \
                  with the buffer pool, the deployment's module, the executor and the engine's \
                  channels"
    )]
    pub fn new(
        config: SchedulerConfig,
        limits: GenerationLimits,
        layout: &runtime::Open,
        opened: &runtime::Opened,
        scheduler: usize,
        queue: QueuePair,
        groups: Vec<(WorkerGroupConfig, Capacity)>,
        module: Option<registry::Module>,
        executor: Box<dyn Executor>,
        output: Sender<Output>,
        generations: Arc<Generations>,
        tuning: Arc<ArcSwap<Tuning>>,
    ) -> Result<Self, Error> {
        let stated = layout.schedulers.get(scheduler).ok_or_else(|| {
            Error::Storage(format!("the session states no scheduler {scheduler}"))
        })?;
        let registers = opened.registers.get(scheduler).cloned().ok_or_else(|| {
            Error::Storage(format!(
                "the session states no registers of scheduler {scheduler}"
            ))
        })?;
        if stated.len() != groups.len() {
            return Err(Error::Storage(format!(
                "scheduler {scheduler} has {} groups and the session states {}",
                groups.len(),
                stated.len()
            )));
        }
        if opened.regions.len() != layout.regions.len() {
            return Err(Error::Storage(format!(
                "the session states {} regions and its response {}",
                layout.regions.len(),
                opened.regions.len()
            )));
        }

        let mut workers = Vec::with_capacity(groups.len());
        for ((config, capacity), id) in groups.into_iter().zip(stated) {
            let group = layout
                .groups
                .iter()
                .find(|group| group.id == *id)
                .ok_or_else(|| Error::Storage(format!("the session states no group {}", id.0)))?;
            workers.push(WorkerGroup::new(config, capacity, group.clone())?);
        }
        let given = config.clone();
        let config = resolved(config, &workers)?;

        let bounds = WorkerGroup::ceilings_of(&workers);
        let schedule =
            Schedule::new(module, config.schedule_fuel.get()).map_err(Error::Schedule)?;
        let budget = Budget::of(&tuning.load(), &bounds, &config);

        WorkerGroup::agreed_pipeline(&workers).ok_or_else(|| differ("media pipelines"))?;

        // Owner numbers carry the data-parallel rank in their top 16 bits.
        let rank = u64::try_from(scheduler).unwrap_or(u64::MAX) & 0xffff;
        let index = u32::try_from(rank).unwrap_or(u32::MAX);
        let kv = Kv::new(
            layout,
            opened,
            &registers,
            queue.max_record(),
            &workers,
            index,
        )?;
        let limits = GenerationLimits {
            features: group::served_features(&workers),
            ..limits
        };
        let mut scheduler = Self {
            config,
            stated: given,
            tuning,
            budget,
            ceilings: bounds,
            limits,
            epoch: layout.epoch,
            session: opened.session,
            requests: HashMap::new(),
            waiting: VecDeque::new(),
            prefetches: Vec::new(),
            running: Vec::new(),
            groups: workers,
            queue,
            seen: Signals::default(),
            held: Vec::new(),
            stamping: HashMap::new(),
            outstanding: HashMap::new(),
            next_submission: 1,
            registers,
            kv,
            owners: HashMap::new(),
            next_owner: (rank << 48) + 1,
            short: HashMap::new(),
            copies: HashMap::new(),
            unmapped: HashMap::new(),
            released: vec![false; layout.regions.len()],
            schedule,
            step_times: HashMap::new(),
            next: HashMap::new(),
            executor,
            output,
            outbox: None,
            stats: stats::empty(),
            published: Instant::now(),
            generations,
            paused: false,
            stopped: false,
            closing: false,
            boundary: Vec::new(),
            draining: None,
            warm_ups: HashMap::new(),
            resizing: Vec::new(),
            bounded: Vec::new(),
            tails: Vec::new(),
            demoting: Vec::new(),
            // Batch numbers carry the data-parallel rank from bit 40.
            next_batch: rank << 40,
            step: 0,
            index,
        };

        scheduler.submit(runtime::Request::List);
        Ok(scheduler)
    }

    /// The generation limits requests are checked against at their arrival.
    pub(crate) fn limits(&self) -> &GenerationLimits {
        &self.limits
    }

    /// The requests this scheduler runs at once.
    pub(crate) fn max_running_requests(&self) -> usize {
        self.config.max_running_requests
    }

    /// Numbers the scheduler `ordinal` across the deployment.
    pub(crate) fn number(&mut self, ordinal: u32) {
        self.kv.set_event_ordinal(ordinal);
    }

    /// Lifetime count of calls that reached the schedule.
    pub(super) fn schedule_calls(&self) -> u64 {
        self.schedule.calls()
    }

    /// Sends an output other than a request's event, after buffered events.
    pub(super) fn emit(&mut self, output: Output) {
        if let Some(events) = self.outbox.as_mut().filter(|events| !events.is_empty()) {
            let events = std::mem::take(events);
            let _ = self.output.send(Output::Events(events));
        }
        // An engine that no longer listens has stopped this scheduler's epoch.
        let _ = self.output.send(output);
    }

    /// The index of worker group `id` in `self.groups`.
    pub(super) fn group_index(&self, id: GroupId) -> Option<usize> {
        self.groups.iter().position(|group| group.id() == id)
    }

    /// Worker group `id`, if managed by this scheduler.
    pub(super) fn group(&self, id: GroupId) -> Option<&WorkerGroup> {
        self.groups.iter().find(|group| group.id() == id)
    }

    /// The live request owning `owner`, if any.
    pub(super) fn request_of(&self, owner: OwnerId) -> Option<&Request> {
        let id = self.owners.get(&owner)?;
        self.requests.get(id)
    }
}

/// `config` with its limits lowered to what `groups`' workers hold, once the deployment passes
/// the startup checks (SD §7.1).
///
/// # Errors
///
/// [`Error::InvalidRequest`] naming the first check the deployment fails.
fn resolved(mut config: SchedulerConfig, groups: &[WorkerGroup]) -> Result<SchedulerConfig, Error> {
    if groups.is_empty() {
        return Err(Error::InvalidRequest(
            "the workers state no worker group to schedule on".into(),
        ));
    }

    let sequences = |group: &&WorkerGroup| SEQUENCE_PHASES.iter().any(|&phase| group.serves(phase));
    if let Some(group) = groups
        .iter()
        .filter(sequences)
        .find(|group| group.max_model_len() == 0)
    {
        return Err(Error::InvalidRequest(format!(
            "worker group {} runs token sequences and states no longest sequence",
            group.name()
        )));
    }

    // A decoded video unit is a host product its encoder reads in place, so a decoder whose units
    // no encoder can read on their hosts could never finish a request.
    let encoders: Vec<&WorkerGroup> = groups
        .iter()
        .filter(|group| group.serves(Phase::VideoEncode))
        .collect();
    let stranded = groups
        .iter()
        .filter(|group| group.serves(Phase::VideoDecode))
        .find(|decoder| {
            !encoders.is_empty()
                && !encoders
                    .iter()
                    .any(|encoder| encoder.encodes_on_host_of(decoder, groups))
        });
    if let Some(decoder) = stranded {
        return Err(Error::InvalidRequest(format!(
            "worker group {} decodes video units that no video encoding group encodes on the \
             hosts that decoded them",
            decoder.name()
        )));
    }

    if let Some(slots) = slots(groups) {
        let slots = usize::try_from(slots).unwrap_or(usize::MAX);
        config.max_running_requests = config.max_running_requests.min(slots).max(1);
    }

    let bounds = WorkerGroup::ceilings_of(groups);
    let tokens = usize::try_from(bounds.tokens).unwrap_or(usize::MAX);
    config.max_num_batched_tokens = config.max_num_batched_tokens.clamp(1, tokens.max(1));
    if let Some(rows) = NonZeroUsize::new(bounds.rows) {
        config.max_batch = config.max_batch.min(rows);
    }
    Ok(config)
}

/// The refusal of what the scheduler's groups state differently, `what` naming it.
pub(super) fn differ(what: &str) -> Error {
    Error::InvalidRequest(format!("the scheduler's groups state different {what}"))
}

/// The requests `groups` hold slots for at once: per phase some group serves, the slots of the
/// groups that serve it together, and the least of those over the phases.
fn slots(groups: &[WorkerGroup]) -> Option<u32> {
    Phase::ALL
        .into_iter()
        .filter_map(|phase| {
            groups
                .iter()
                .filter(|group| group.serves(phase))
                .map(WorkerGroup::slots)
                .reduce(u32::saturating_add)
        })
        .min()
}

/// The step loop and the messages it applies (SD §3.1, §2.4).
impl Scheduler {
    /// Runs the scheduler on the calling thread until it stops.
    pub(crate) fn run(mut self, inbox: Receiver<Message>) {
        service::span::label(service::span::Label::Scheduler(self.index));
        let relay = match Relay::start(&self.queue) {
            Ok(relay) => relay,
            Err(error) => {
                self.fail(Error::Storage(format!(
                    "the scheduler's doorbell relay cannot start: {error}"
                )));
                return;
            }
        };

        let mut ready = false;
        while !self.stopped {
            let first = if ready {
                match inbox.try_recv() {
                    Ok(message) => Some(message),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => return self.abandon(),
                }
            } else {
                let deadline = self.next_deadline();
                let received = crossbeam_channel::select! {
                    recv(inbox) -> message => message.map(Some),
                    recv(relay.rings) -> _ => Ok(None),
                    default(deadline.saturating_duration_since(Instant::now())) => Ok(None),
                };
                self.queue.disarm();
                match received {
                    Ok(message) => message,
                    Err(_) => return self.abandon(),
                }
            };

            for message in first.into_iter().chain(inbox.try_iter()) {
                self.apply(message);
                if self.stopped {
                    return;
                }
            }
            let formed = self.step();
            ready = formed || (!self.stopped && !self.queue.arm(self.interest(), self.seen));
        }
    }

    /// Applies one message of the inbox, as [`Scheduler::run`] does with each.
    pub fn apply(&mut self, message: Message) {
        if self.stopped {
            return;
        }

        match message {
            Message::AddRequest(input, window) => self.add_request(input, window),
            Message::WarmUp(input, window) => self.warm_up(*input, window),
            Message::Cancel(id, reason) => match self.warm_ups.get_mut(&id) {
                Some(Some(deferred)) => deferred.ended = Some(reason),
                Some(None) => {}
                None => self.cancel(id, reason),
            },
            Message::Acknowledge(id, tokens) if !self.warm_ups.contains_key(&id) => {
                self.acknowledge(id, tokens);
            }
            Message::Consumed(id, events) if !self.warm_ups.contains_key(&id) => {
                self.consumed(id, events);
            }
            Message::Acknowledge(..) | Message::Consumed(..) => {}
            Message::Output(batch, output) => self.update(batch, output),
            Message::Submit(requests) => self.stamped(requests),
            Message::Failed(error) => self.fail(error),
            Message::Path(id, path) => self.routed(id, path),
            Message::Pause(reply) => {
                self.paused = true;
                self.boundary.push(reply);
            }
            Message::Resume => {
                self.paused = false;
                self.draining = None;
            }
            Message::Drain(cause, deadline, shrink, reply) => {
                self.drain(cause, deadline, shrink, reply);
            }
            Message::SetSchedule(module, reply) => {
                let switched = self.schedule.switch(module).map_err(Error::Schedule);
                let _ = reply.send(switched);
            }
            Message::RollbackSchedule(reply) => {
                let _ = reply.send(self.schedule.rollback());
            }
            Message::CommitSchedule => self.schedule.commit(),
            Message::SetGraphs(limits, reply) => {
                self.set_graphs(&limits);
                let _ = reply.send(());
            }
            Message::Flush(reply) => {
                self.flush();
                let _ = reply.send(());
            }
            Message::Resize(region, units, reply) => self.resize(region, units, reply),
            Message::Bound(region, units, reply) => self.bound(region, units, reply),
            Message::Demote(region, units, reply) => self.demote(region, units, reply),
            Message::Shutdown => self.shutdown(),
        }
    }

    /// Forms every batch from the next step on within `limits`, a kernel generation's graphs.
    fn set_graphs(&mut self, limits: &GraphLimits) {
        let speculated = self.config.draft_tokens > 0;
        for group in &mut self.groups {
            let id = group.id();
            let phases = limits
                .phases
                .iter()
                .find(|(stated, _)| *stated == id)
                .map(|&(_, phases)| phases);
            let buckets = limits
                .buckets
                .iter()
                .find(|(stated, _)| *stated == id)
                .map(|(_, buckets)| buckets.as_slice());
            group.update_graphs(phases, buckets);
        }

        let mut stated = limits.config.clone();
        stated.report_period = self.config.report_period;
        match resolved(stated.clone(), &self.groups) {
            Ok(config) => {
                self.stated = stated;
                self.config = config;
            }
            Err(error) => {
                tracing::error!(%error, "a generation's graphs give no configuration");
            }
        }
        self.ceilings = WorkerGroup::ceilings_of(&self.groups);
        self.limits.max_logprobs = limits.max_logprobs;

        // A verification carries at most the generation's drafts, which its graphs hold.
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        for request in self.requests.values_mut() {
            request.clamp_draft_limit(drafts);
            request.replace_decode_verify_steps(&self.groups);
        }

        // The boundary holds no call in flight, so a draft table no step reads any more is
        // released whole.
        if speculated && drafts == 0 {
            let drafting: Vec<RequestId> = self
                .requests
                .values()
                .filter(|request| {
                    kv::draft_class(request, &self.groups)
                        .and_then(|(class, _)| request.block_table(class))
                        .is_some_and(|table| table.first < table.end)
                })
                .map(Request::id)
                .collect();
            for id in drafting {
                self.give_up_draft(id);
            }
        }
    }

    /// Takes the step values of `tuning` the scheduler keeps beside the step's budget.
    fn retune(&mut self, tuning: &Tuning) {
        self.config.report_period = tuning.report_period;
        self.kv.configure_events(&tuning.kv_events);
        for group in &mut self.groups {
            if let Some(depth) = tuning.queue_depths.get(group.name()) {
                group.retune_queue_depth(depth.get());
            }
        }
    }

    /// One step after the messages, which waits for nothing. True when it formed a batch.
    pub fn step(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        let _range = crate::profiling::ranges::range(c"uniserve.scheduler.step", None);

        let tuning = self.tuning.load_full();
        self.budget = Budget::of(&tuning, &self.ceilings, &self.config);
        self.retune(&tuning);
        self.respond_to_demotions();

        self.seen = self.queue.signals();

        let running = self.running.len();
        loop {
            let (id, owner, request, completion) = match self.next_completion() {
                Ok(Some(entry)) => entry,
                Ok(None) => break,
                Err(error) => {
                    self.fail(error);
                    return false;
                }
            };
            self.responded(id, owner, request, completion);
            if self.stopped {
                return false;
            }
        }
        self.read_capacity();
        let now = Instant::now();
        self.give_up_late_copies(now);
        self.start_handoffs();

        let admitted = self.running.len().saturating_sub(running);
        let batches = if self.paused && !self.closing {
            Vec::new()
        } else {
            self.step += 1;
            self.judge_calls();
            let ready = self.ready_with_room();
            let view = self.kv.observed();
            let picked = Self::picks_observed().then(crate::probes::now);
            let batches = self.schedule();
            if let Some(start) = picked {
                self.close_pick(start);
            }
            let responded = !self.stopped && self.schedule.recoverable();
            trace_view((self.index, self.step), (ready, responded), &view, &batches);
            batches
        };
        if self.stopped {
            return false;
        }
        self.trace_step(now, admitted, &batches);
        self.install_victims();
        let formed = !batches.is_empty();
        for batch in batches {
            if let Some(group) = self.group_index(batch.group) {
                self.groups[group].submit_batch();
            }
            self.count_submitted(&batch, now);
            self.executor.submit(batch);
        }

        if let Err(error) = self.post() {
            self.fail(error);
            return false;
        }
        self.drain_due(now);
        self.shrink_to_bounds();
        self.reply_at_boundary();
        self.publish_stats(now);
        self.kv.flush_events();
        self.settle_shutdown();
        formed
    }

    /// Judges, before the step asks the schedule, whether each running token request's next call
    /// can be formed (`Request::is_callable`).
    fn judge_calls(&mut self) {
        let step = self.kv_step();
        let mut updates = Vec::new();
        let mut without_blocks = 0;
        for id in &self.running {
            let Some(request) = self.requests.get(id) else {
                continue;
            };
            if request.status() != RequestStatus::Running {
                continue;
            }
            let call = request
                .generation()
                .and_then(|_| kv::next_call(request, &step));
            let (holds, room) = call.map_or((true, true), |(phase, start, end)| {
                let tokens = match phase {
                    Phase::Verify => {
                        let group = request.placement_of(phase).and_then(|id| self.group(id));
                        let eos = group.map_or(&[][..], WorkerGroup::eos_token_ids);
                        1 + request.drafts(eos)
                    }
                    _ => end.saturating_sub(start),
                };
                let call = (phase, tokens);
                let holds = kv::holds_blocks_for(request, call, &self.groups, &self.config);
                (holds, request.has_event_room(phase))
            });
            let ready = request.ready_phases(&self.groups).next();
            if !holds && ready.is_some_and(request::writes_tokens) {
                without_blocks += 1;
            }
            if (holds && room) != request.is_callable() {
                updates.push((*id, holds, room));
            }
        }
        for _ in 0..without_blocks {
            self.count_without_blocks();
        }
        for (id, holds, room) in updates {
            if let Some(request) = self.requests.get_mut(&id) {
                request.update_callable(holds, room);
            }
        }
    }

    /// The running requests that are ready and have room in this step.
    fn ready_with_room(&self) -> usize {
        let ready = |request: &&Request| {
            let Some(phase) = request.ready_phases(&self.groups).next() else {
                return false;
            };
            let group = request
                .placement_of(phase)
                .and_then(|group| self.group(group));
            let room = group.is_some_and(|group| {
                group.has_queue_room() && group.has_room(phase, request.holds_stage(phase, group))
            });
            room && request.has_event_room(phase)
                && (!request::writes_tokens(phase) || request.is_callable())
        };
        self.running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(ready)
            .count()
    }

    /// Until when the loop may block after a step that formed no batch.
    fn next_deadline(&self) -> Instant {
        let now = Instant::now();
        let mut deadline = self.stats_due();

        let judges = !self.paused && self.groups.iter().any(WorkerGroup::has_queue_room);
        let timeout = self.config.starvation_timeout;
        let starves = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status() == RequestStatus::Running)
            .filter_map(|request| request.last_progress().checked_add(timeout))
            .min();
        if let Some(starves) = starves.filter(|_| judges) {
            deadline = deadline.min(starves);
        }

        if let Some((_, _, Some(due), _)) = &self.draining
            && *due > now
        {
            deadline = deadline.min(*due);
        }

        if let Some(bound) = self.copies.values().map(|&(_, bound)| bound).min() {
            deadline = deadline.min(bound);
        }
        deadline
    }

    /// What the loop waits for on the queue pair while it sleeps (BP §9, doorbells).
    fn interest(&self) -> Interest {
        let mut interest = Interest::empty();
        if !self.outstanding.is_empty() {
            interest |= Interest::RECORDS;
        }
        if !self.held.is_empty() {
            interest |= Interest::ROOM;
        }
        let units = !self.paused
            && (!self.waiting.is_empty()
                || self
                    .running
                    .iter()
                    .filter_map(|id| self.requests.get(id))
                    .any(Request::idle));
        if units {
            interest |= Interest::REGISTERS;
        }
        interest
    }

    /// Responds with `Pause` once paused and idle, and with `Drain` once drained.
    pub(super) fn reply_at_boundary(&mut self) {
        let idle = self.groups.iter().all(|group| group.in_flight() == 0);
        if self.paused && idle {
            for reply in self.boundary.drain(..) {
                let _ = reply.send(());
            }
        }

        let Some((_, _, _, shrink)) = &self.draining else {
            return;
        };
        let given_back = !*shrink || (!self.giving_back() && !self.released.contains(&true));
        if self.requests.is_empty()
            && given_back
            && let Some((reply, ..)) = self.draining.take()
        {
            self.paused = true;
            let _ = reply.send(());
        }
    }

    /// `Flush` (SD §2.4): evicts every cached block the scheduler knows of.
    fn flush(&mut self) {
        for evict in self.kv.flush() {
            self.submit(evict);
        }
    }

    /// Stops the scheduler on a fault it cannot recover from (SD §3.7).
    pub(super) fn fail(&mut self, error: Error) {
        if self.stopped {
            return;
        }
        self.stopped = true;

        let ids: Vec<RequestId> = self.requests.keys().copied().collect();
        let mut lost = Vec::new();
        for id in ids {
            let Some((held, sent)) = self.requests.get_mut(&id).map(Request::fail_take_terminal)
            else {
                continue;
            };

            match held {
                Some(finished @ Event::Finished { .. }) => self.send(id, finished),
                _ if !sent => lost.push(id),
                _ => {}
            }
            self.free(id);
        }

        self.emit(Output::Failed(error));
        for id in lost {
            self.send(id, migratable(MigrationCause::Loss));
        }
    }

    /// `Shutdown`: aborts all requests and waits for in-flight host copies to finish (BP §20).
    fn shutdown(&mut self) {
        self.abort_all();
        self.closing = true;
        self.settle_shutdown();
    }

    /// No sender of the inbox is left: aborts all requests and stops immediately.
    fn abandon(&mut self) {
        self.abort_all();
        self.stopped = true;
    }

    /// Ends every request the scheduler holds, aborted.
    fn abort_all(&mut self) {
        let ids: Vec<RequestId> = self.requests.keys().copied().collect();
        for id in ids {
            self.cancel(id, FinishReason::Aborted);
            if let Some(terminal) = self.requests.get_mut(&id).and_then(Request::take_terminal) {
                self.send(id, terminal);
            }
        }
    }

    /// Stops a closing scheduler once nothing it waits for at shutdown is left.
    fn settle_shutdown(&mut self) {
        let waits = |request: &runtime::Request| {
            matches!(
                request,
                runtime::Request::Store {
                    tier: Tier::Host,
                    ..
                } | runtime::Request::Finish { .. }
            )
        };
        let storing = !self.copies.is_empty()
            || self.held.iter().any(waits)
            || self
                .stamping
                .values()
                .any(|(request, _, following)| waits(request) || following.iter().any(waits))
            || self
                .outstanding
                .values()
                .any(|(_, request, _)| waits(request));
        if self.closing && !storing {
            self.stopped = true;
        }
    }
}

/// The scheduler's one reading of the host's clocks, taken once per process.
fn clocks() -> (Instant, u64, f64) {
    static ORIGIN: OnceLock<(Instant, u64, f64)> = OnceLock::new();
    *ORIGIN.get_or_init(|| {
        let monotonic = storage::runtime::monotonic_nanos();
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        (Instant::now(), monotonic, wall)
    })
}

/// Nanoseconds of the host's monotonic clock at `at`.
pub(super) fn monotonic_nanos(at: Instant) -> u64 {
    let (origin, monotonic, _) = clocks();
    let nanos = |span: Duration| u64::try_from(span.as_nanos()).unwrap_or(u64::MAX);
    if at >= origin {
        monotonic.saturating_add(nanos(at - origin))
    } else {
        monotonic.saturating_sub(nanos(origin - at))
    }
}

/// The wall-clock time, in seconds since the Unix epoch, of the instant `at`.
pub(super) fn unix_secs(at: Instant) -> f64 {
    let (origin, _, wall) = clocks();
    if at >= origin {
        wall + (at - origin).as_secs_f64()
    } else {
        wall - (origin - at).as_secs_f64()
    }
}

/// States a step of the scheduler on the step trace (`STEPS`).
fn trace_view(
    (scheduler, step): (u32, u64),
    (ready, responded): (usize, bool),
    view: &str,
    batches: &[Batch],
) {
    tracing::debug!(
        target: STEPS,
        scheduler,
        step,
        ready,
        responded,
        formed = batches.len(),
        regions = view,
        "a step's readiness and view of capacity"
    );
}

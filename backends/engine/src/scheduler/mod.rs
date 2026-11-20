//! The scheduler of one data-parallel rank.
//!
//! One [`Scheduler`] runs on its own thread: vLLM's scheduler, with one [`Request`] row per
//! request, one `schedule` that visits the running requests and then the waiting queue, and one
//! `update` that applies a batch's output. Everything that reaches its thread arrives as a
//! [`Message`] on one channel, everything it reports leaves as an [`Output`], and the batches it
//! forms go to the [`Executor`] of its worker groups. Every memory a request holds is a block of
//! the buffer pool, which the scheduler programs through its queue
//! pair: it writes requests into the submission queue and reads their completions, both in
//! shared memory, and never waits for one (SD §3.1, §4.1; BP §9, §11).
//!
//! This file holds the scheduler's state (SD §2.1, §2.5), the messages in and out (§2.4, §2.5),
//! the executor interface (§2.1), the constructor with the startup checks (§7.1), the step loop
//! (§3.1) and the scheduler's end of the queue pair (§3.1, §3.5).
//!
//! The loop, [`Scheduler::run`], is vLLM's `EngineCore.run_busy_loop`: each pass applies every
//! message that arrived ([`Scheduler::apply`]) and takes one [`Scheduler::step`], which reads the
//! completion queue and the capacity words once, schedules, hands the batches to the executor and
//! writes the step's requests into the submission queue. The loop's one blocking call is the
//! wait taken only after a step that formed no batch, until the next message, the next
//! starvation or drain deadline, the next statistics second, or, while the buffer pool owes
//! responds, requests wait for room or a request waits for units, the buffer pool's ring of the
//! queue pair's doorbell (`storage::queue`), which it rings only while the scheduler sleeps.
//!
//! - `submit` takes a request for the buffer pool. A request the workers first apply to their
//!   device block tables (`Release`, `Detach`, `Commit`, `Lend`, `Replicate`, and the
//!   `Finish` that gives a copy up) waits in `stamping` until every group whose tables may hold
//!   its entries stamped it (BP §9, obligation 2); a request that names positions such a
//!   `Release` frees waits behind it; every other request is held in order. A further `Allocate`
//!   of an owner and class whose `Allocate` is still held raises that one's count (BP §10, F5).
//! - `post` writes the held requests in order while the submission queue has room and the
//!   completion queue has room for a completion of every request outstanding. A request's number
//!   is drawn as it is written, so the numbers rise in the order the buffer pool takes the
//!   requests, which it requires (BP §7, R1).
//! - `next_completion` reads the completion queue, matches each completion to its request by
//!   number, has the KV decisions learn what it states of the cache ([`Kv::learn`]), drops what
//!   belongs to a forgotten owner (but a `Committed`, which outlives its owner's `Detach`) or to
//!   entries a later stamped request names (BP §9, obligation 1), and hands every completion that
//!   gives entries to the executor (`Executor::map`) before the scheduler applies it. A `Copy` it
//!   hands over is recorded in `copies` until the executor returns its `Finish`, or the step
//!   gives it up at its bound (SD §4.4).
//! - `read_capacity` reads the capacity words of every region into the KV decisions.
//!
//! The KV decisions are a type of their own, [`Kv`] (`kv/`), which
//! owns what the scheduler knows of the buffer pool's cache and regions and decides what each
//! request asks of them; the scheduler states its requests, groups and step to it and submits
//! what it returns. The scheduling, admission, update, drain, policy and statistics rules are
//! `impl Scheduler` blocks of the sibling files (SD §6).

mod control;
mod group;
mod kv;
mod package;
mod probes;
mod queue;
mod request;
mod rows;
mod schedule;
mod stats;
pub mod step_loop;
pub(crate) use stats::STATS_PERIOD;
#[cfg(test)]
pub(crate) mod tests;
mod types;
mod update;
mod video;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crate::batch::{Capacity, Generations};

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use proto::config::{SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::report::SchedulerStats;
use proto::request::{
    Event, FinishReason, GenerationLimits, MigrationCause, RequestId, StopReason,
};
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId};
use storage::{Interest, Key, QueuePair, Signals};

pub(crate) use group::WorkerGroup;
use group::resolved;
use kv::Kv;
pub use package::Fault;
use package::Schedule;
pub(crate) use request::{Blocks, Request, RequestStatus};
use schedule::Deferred;
pub(crate) use types::Budget;
pub use types::{Ceilings, Error, Executor, GraphLimits, Message, Output, ceilings};
use types::{ENCODER_IDENTITIES, Relay, agreed, differ, monotonic_nanos, trace_view, unix_secs};

/// The bytes of a record's length word in a ring of a queue pair (`storage::queue`): a ring of
/// `max_record()` bytes of record holds that many more.
const LENGTH_WORD: usize = 8;

/// The scheduler state for one data-parallel rank.
pub struct Scheduler {
    config: SchedulerConfig,
    /// The configuration `config` was resolved from against the groups ([`resolved`]), which a
    /// kernel generation's graphs replace ([`Scheduler::set_graphs`]).
    stated: SchedulerConfig,
    /// The engine's current step values, which every scheduler of the engine shares and the
    /// control thread replaces when a change of them arrives (`Tune`).
    tuning: Arc<ArcSwap<Tuning>>,
    /// What the step that runs may assemble: the snapshot of `tuning` it began with, lowered to
    /// the ceilings ([`Budget::of`]).
    budget: Budget,
    /// What the groups' workers captured bounds a step to, and the bounds of the policy's limits.
    ceilings: Ceilings,
    /// The generation limits requests are checked against at their arrival: the model's sizing
    /// facts lowered to what the groups' workers hold (SD §7.1), with the features the groups'
    /// phases serve.
    limits: GenerationLimits,
    /// The engine epoch of the session, which names the private continuation of a token request
    /// that arrives without one (`cache.resume`, SD §3.2).
    epoch: u64,
    /// The engine's session in its host's buffer pool, which a lend names.
    session: u32,
    requests: HashMap<RequestId, Request>,
    waiting: VecDeque<RequestId>,
    /// Each `Prefetch` an admission asked whose response has not been read, with the request
    /// whose admission asked it, in the order asked. A prefetch acts for no owner, and the
    /// admissions waiting at once may read the same keys, so its response is applied to the
    /// admission that asked it and to no other (`Scheduler::prefetched`).
    prefetches: Vec<(RequestId, runtime::Request)>,
    running: Vec<RequestId>,
    groups: Vec<WorkerGroup>,

    /// This scheduler's end of its queue pair with the buffer pool: it writes the submission
    /// queue and reads the completion queue.
    queue: QueuePair,
    /// What the buffer pool had published to this end when the last step began to read the
    /// pair: the loop sleeps on the pair's doorbell only while nothing arrived since
    /// ([`Scheduler::run`]).
    seen: Signals,
    /// Requests the submission queue had no room for, in the order they are to be written.
    held: Vec<runtime::Request>,
    /// Requests passed to the executor for the groups' stamps, by the number they were passed
    /// under: each with the stamps it has gathered (in its `after`), the count of groups still to
    /// stamp it, and the requests that must follow it into the submission queue.
    stamping: HashMap<u64, (runtime::Request, u8, Vec<runtime::Request>)>,
    /// Requests queued to be handed to `Executor::stamp` in a single coalesced batch per group,
    /// flushed before any `Executor::map`, `Executor::submit`, `Scheduler::post`, or end of `update`.
    pending_stamps: Vec<(GroupId, Vec<runtime::Request>)>,
    /// Whether `hand()` coalesces stamps into `pending_stamps` (enabled inside `update()` and
    /// `step()` so direct unit-test calls observe immediate stamps while production steps batch).
    batch_stamps: bool,
    /// Every request written into the submission queue whose completion has not been read, by its
    /// number, with the owner it acts for and the bytes of the completion queue its response may
    /// take, bounded when it was written (`response_bytes`): what bounds a response (its owner's
    /// attachment, the keys `cache` holds) may be gone before the response is read. A request
    /// responded to with `Copy` stays, owing what it owed, until the response to its `Finish`.
    outstanding: HashMap<u64, (Option<OwnerId>, runtime::Request, usize)>,
    /// The counter every number of this queue pair is drawn from: the number `post` writes a
    /// request under, and the number a request waits for its stamps under. Starts at 1, since
    /// the buffer pool takes only numbers above every one it took.
    next_submission: u64,

    /// Where this queue pair's registers lie: per region it uses, by number, the first of its
    /// three capacity words.
    registers: runtime::Registers,
    /// The KV decisions: what the scheduler knows of the buffer pool's cache and regions, and
    /// what each request asks of them (`kv`).
    kv: Kv,
    /// The request each live owner is for.
    owners: HashMap<OwnerId, RequestId>,
    /// The counter owners are drawn from: the scheduler's data-parallel rank in the top 16 bits.
    next_owner: u64,
    /// Running requests whose next call waits for units of a region since their last shortage:
    /// per request, the region (by index), the units its `available` must show before the
    /// request asks again, and what was on its way back to the region when the request was short
    /// ([`Scheduler::given_back`]), which the request waits for instead of taking further victims
    /// (SD §3.6). What is given back to the region later, or to another region, is no reason to
    /// wait: under a steady load something always is.
    short: HashMap<RequestId, (usize, u32, Vec<runtime::Request>)>,
    /// The copies the groups' workers hold, by the number of the request responded to with `Copy` (a
    /// `Load`, a `Clone`, a `Store` to the host, a `Save` or a `Restore`): the group whose
    /// workers run it, and the moment the scheduler gives it up (SD §4.4 "The bound of a
    /// copy"). A copy enters when its `Copy` is passed to the executor and leaves when the
    /// executor returns its `Finish` or the scheduler gives it up: a group with an entry is sent
    /// an empty batch when the step forms none for it (SD §2.1).
    copies: HashMap<u64, (GroupId, Instant)>,
    /// Completions that give entries, read before the `Attached` that states the slot row they
    /// are written under: by the owner of the attachment whose slot they wait for, each with the
    /// group it is passed to and the number, request and completion `Executor::map` takes. The
    /// buffer pool may respond to an admission's requests in any order, and a worker writes a
    /// completion's entries under the slot it is passed (SD §2.1 `Executor`, §3.1). They are
    /// passed on when that `Attached` is read, and dropped with the owners they concern.
    unmapped: HashMap<OwnerId, Vec<(GroupId, runtime::RequestId, runtime::Request, Completion)>>,
    /// Per region, whether a request whose end gives units back was responded to since the region's
    /// last `Resize` was submitted ([`Scheduler::gives_back`]). The buffer pool writes a
    /// completion before the capacity words its request changed, so the words read with such an
    /// response may not show its units yet; a drain that gives memory back owes such a region one
    /// more `Resize`, whose response is read with words that do (SD §3.8).
    released: Vec<bool>,

    /// The schedule every step calls (`package`).
    schedule: Schedule,
    /// The step time measured at each shape the groups' runners serve, in microseconds: the
    /// device time of the batches of that shape, smoothed over the last few
    /// ([`Scheduler::measure_step`]); a schedule reads it in its budget's buckets.
    step_times: HashMap<(String, u32, u32), u64>,
    /// What the model said each request computes next (`Model::next`), with how far the request
    /// had come when it was asked ([`Request::computed`]); a request is asked again once it came
    /// further. Empty for a scheduler that asks no model ([`Scheduler::serve_model`]).
    next: HashMap<RequestId, (request::Progress, Option<uniserve::model::Call>)>,
    executor: Box<dyn Executor>,
    output: Sender<Output>,
    /// While `update` applies a batch's output, the events it has produced, which leave together
    /// as one `Output::Events` once it ends; `None` outside `update`, where each event leaves as
    /// it happens. Every other output leaves after the events produced before it.
    outbox: Option<Vec<(RequestId, Event)>>,
    stats: SchedulerStats,
    /// When `stats` started counting: the scheduler's start, then its last `Output::Stats`.
    published: Instant,
    /// The kernel and schedule generations batches are stamped with.
    generations: Arc<Generations>,
    paused: bool,
    /// Whether the scheduler stopped, on a fault (`fail`), once a `Shutdown` settled
    /// ([`Scheduler::settle_shutdown`]), or when the inbox lost its last sender: it takes no
    /// message and no step from then on, and its loop ends.
    stopped: bool,
    /// Whether `Shutdown` arrived: every request has ended, and the scheduler takes steps only
    /// until the copies its workers hold and the stores to the host it offered have ended (BP
    /// §20: host copies in flight get a grace time at shutdown). It offers no other store, and
    /// a pause does not hold the batches that run the copies.
    closing: bool,
    /// The replies owed to `Pause` once nothing is in flight.
    boundary: Vec<Sender<()>>,
    /// The reply, cause, deadline (none for a complete drain) and whether memory is given back,
    /// of a drain under way.
    draining: Option<(Sender<()>, MigrationCause, Option<Instant>, bool)>,
    /// The warm-up requests the scheduler holds, by the id it gave each, with the daemon's request
    /// of the same id that arrived meanwhile, which waits until the warm-up request is forgotten
    /// ([`Scheduler::warm_up`]).
    warm_ups: HashMap<RequestId, Option<Deferred>>,
    /// The region, by number, of each `Resize` outstanding that is not a drain's, in the order
    /// submitted, with the reply owed at its `Resized` with the units the region reached: the
    /// engine's, or none for the scheduler's own shrink toward the region's bound. The buffer
    /// pool responds to the `Resize`s of one queue pair in the order it takes them.
    resizing: Vec<(u8, Option<Sender<u32>>)>,
    /// The replies owed to `Message::Bound`, each with its region by number: responded once a
    /// `Resized` states that the region holds no more than its bound, or when a drain ends the
    /// bound.
    bounded: Vec<(u8, Sender<u32>)>,
    /// The replies owed to `Message::Demote` whose `Tail` is outstanding, each with its region
    /// by number, in the order submitted: the buffer pool responds to the requests of one queue pair
    /// in the order it takes them.
    tails: Vec<(u8, Sender<u32>)>,
    /// The replies owed to `Message::Demote`: the keys of the host stores each demotion issued
    /// and the blocks it demoted, responded once no store of those keys is held or outstanding.
    demoting: Vec<(std::collections::HashSet<storage::Key>, u32, Sender<u32>)>,
    next_batch: u64,
    step: u64,
    /// The scheduler's data-parallel rank, its index in the session, which its spans name and
    /// whose role the step values state.
    index: u32,
}

impl Scheduler {
    /// A scheduler of the session the engine opened with `layout` and that `opened` responded:
    /// the `scheduler`-th of `layout.schedulers`, which is its data-parallel rank, on its end of
    /// its queue pair. `groups` are its worker groups' configurations and the capacities their
    /// workers stated, in the order `layout.schedulers` lists its groups. `limits` are the
    /// generation limits the engine resolved for the deployment; their features are the ones the
    /// groups' phases serve.
    ///
    /// The scheduler's limits are `config`'s, lowered to what the workers hold (SD §7.1): the
    /// running requests to the slots the groups hold for them, a step's tokens to the widest
    /// prefill bucket the workers captured and its calls to their largest bucket's rows. Its
    /// policy is `module`, constructed from the package's `parameters` and instantiated on the
    /// scheduler's own snapshot, as every later generation's is (SD §3.9, §5.2): the groups and
    /// the phases they serve, with no request and no cached block; its limits are checked against
    /// what the workers captured. Its first request to the buffer pool is `List`, which teaches
    /// it the cached blocks its session can reach (SD §4.5).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when the layout and its response do not state this scheduler: no such
    /// scheduler, other groups than `groups`, or regions and registers that do not match.
    /// [`Error::InvalidRequest`] for a deployment the startup checks refuse ([`resolved`]).
    /// [`Error::Policy`] when the policy does not instantiate, or declares limits outside the
    /// ceilings of the workers' captures.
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

        // Each worker group with the layout the session states for it.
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

        let bounds = ceilings(workers.iter().map(|worker| &worker.capacity));
        let schedule =
            Schedule::new(module, config.schedule_fuel.get()).map_err(Error::Schedule)?;
        let budget = Budget::of(&tuning.load(), &bounds, &config);

        // The groups of a media deployment serve parts of one pipeline, whose products the
        // session classes in one order: the groups that state a pipeline state the same.
        let stated = || workers.iter().map(|worker| &worker.capacity);
        agreed(stated().map(|capacity| &capacity.pipeline))
            .ok_or_else(|| differ("media pipelines"))?;

        // Owner numbers carry the data-parallel rank in their top 16 bits, so the schedulers of
        // one session never draw the same owner; the buffer pool takes an owner number only
        // above every one it took, so neither counter starts at 0.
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
            features: request::served_features(&workers),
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
            pending_stamps: Vec::new(),
            batch_stamps: false,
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
            // Batch numbers carry the data-parallel rank from bit 40, so the batches of one
            // process's schedulers, and the spans that name them, never share a number.
            next_batch: rank << 40,
            step: 0,
            index,
        };

        // Written at the first step; nothing is scheduled before its `Listing` but what the
        // scheduler commits itself, which `cache` holds exactly.
        scheduler.submit(runtime::Request::List);
        Ok(scheduler)
    }

    /// The generation limits requests are checked against at their arrival: the engine's, with
    /// the features this scheduler's groups serve.
    pub(crate) fn limits(&self) -> &GenerationLimits {
        &self.limits
    }

    /// The requests this scheduler runs at once: the deployment's `max_running_requests`, within
    /// the slots its groups hold.
    pub(crate) fn max_running_requests(&self) -> usize {
        self.config.max_running_requests
    }

    /// Numbers the scheduler `ordinal` across the deployment (`EngineArgs::replica` plus its
    /// index in its engine): the offset of the ports its own endpoints bind
    /// (`kv_events_config.endpoint`) and the rank its KV event batches state. Its index in its
    /// engine until numbered.
    pub(crate) fn number(&mut self, ordinal: u32) {
        self.kv.set_ordinal(ordinal);
    }
}

/// The step loop and the messages it applies (SD §3.1, §2.4): vLLM's `EngineCore.run_busy_loop`,
/// `_handle_client_request` and `step_with_batch_queue`.
impl Scheduler {
    /// Runs the scheduler on the calling thread until it stops: at `Shutdown`, at a fault, which
    /// it reports as `Output::Failed`, or once no sender of `inbox` is left, which is a shutdown.
    ///
    /// Each pass applies every message that arrived ([`Scheduler::apply`]) and takes one
    /// [`Scheduler::step`]. It blocks only after a step that formed no batch: a formed batch may
    /// have left room for another (a pipelined decode), which the next pass finds without
    /// waiting. It then declares on the queue pair what it waits for there
    /// ([`Scheduler::interest`], [`QueuePair::arm`]) and waits until the next message, the
    /// buffer pool's ring of its doorbell, or the next deadline of [`Scheduler::next_deadline`];
    /// when the buffer pool published something it waits for since the step looked, it takes the
    /// next pass at once instead.
    ///
    /// The doorbell reaches the loop as a message of its own channel: a relay thread blocks on
    /// the doorbell's descriptor, which the inbox cannot be waited on with, and forwards each
    /// ring ([`Relay`]). A relay that cannot start is a fault of the scheduler.
    pub(crate) fn run(mut self, inbox: Receiver<Message>) {
        // The spans this thread records name the scheduler.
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
                // Whatever ended the wait, the buffer pool rings for nothing more until the
                // next declaration.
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
            // A step that formed no batch is followed by a wait, unless the buffer pool published
            // something the scheduler waits for since the step looked at the pair.
            ready = formed || (!self.stopped && !self.queue.arm(self.interest(), self.seen));
        }
    }

    /// Applies one message of the inbox, as [`Scheduler::run`] does with each. A stopped scheduler
    /// takes none.
    ///
    /// A reply whose receiver has gone is dropped: its sender stopped waiting for it.
    pub fn apply(&mut self, message: Message) {
        if self.stopped {
            return;
        }

        match message {
            Message::AddRequest(input, window) => self.add_request(input, window),
            Message::WarmUp(input, window) => self.warm_up(*input, window),
            // The daemon's messages name its own requests: never a warm-up request, whose id a
            // request of the daemon may take only once it waits for the warm-up's end.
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
            // The requests of each completed batch advance.
            Message::Output(batch, output) => self.update(batch, output),
            // The executor's stamped requests join the step's requests, behind those held.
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
            Message::Retune => {
                let tuning = self.tuning.load();
                self.budget = Budget::of(&tuning, &self.ceilings, &self.config);
                self.retune(&tuning);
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

    /// Forms every batch from the next step on within `limits`, a kernel generation's graphs:
    /// each group the limits name captured their shapes, which bound its batches' rows and its
    /// call window; the scheduler's configuration is `limits`' lowered to the groups again, so
    /// the step's tokens and calls and the graph tiers are the generation's, and so are the
    /// drafts of a verification, which no request held here exceeds from now on; the ceilings
    /// follow the shapes; and a request may ask for the generation's candidates at a position.
    /// Each group serves the phases the limits state for it, so its decode steps are
    /// verifications under drafts and decodes under none; a generation of no drafts gives up
    /// every request's draft cache, which no step reads from then on. A configuration the
    /// groups refuse leaves the one that served, which the generation's preparation checked.
    fn set_graphs(&mut self, limits: &GraphLimits) {
        let speculated = self.config.draft_tokens > 0;
        for group in &mut self.groups {
            if let Some((_, functions)) = limits
                .functions
                .iter()
                .find(|(id, _)| *id == group.layout.id)
            {
                group.capacity.functions.clone_from(functions);
            }
            let Some((_, buckets)) = limits.buckets.iter().find(|(id, _)| *id == group.layout.id)
            else {
                continue;
            };
            if group.capacity.buckets != *buckets {
                group.capacity.buckets.clone_from(buckets);
                let calls = buckets.iter().map(|shape| shape.rows).max();
                let window = crate::memory::division::call_window(
                    group.config.queue_depth,
                    calls.unwrap_or(1).max(1) as usize,
                );
                if let Ok(window) = window {
                    group.capacity.call_window = u32::try_from(window).unwrap_or(u32::MAX);
                }
            }
        }

        let mut stated = limits.config.clone();
        stated.report_period = self.config.report_period;
        // `storage` is resolved from the engine's launch rather than the wire config (`#[serde(skip)]`);
        // preserve it across generation switches so cross-host handoff lends keep naming this host's
        // Storage Server endpoint.
        stated.storage = self.config.storage.clone();
        match resolved(stated.clone(), &self.groups) {
            Ok(config) => {
                self.stated = stated;
                self.config = config;
            }
            Err(error) => {
                tracing::error!(%error, "a generation's graphs give no configuration");
            }
        }
        self.ceilings = ceilings(self.groups.iter().map(|group| &group.capacity));
        self.limits.max_logprobs = limits.max_logprobs;

        // A verification carries at most the generation's drafts, which its graphs hold.
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        for request in self.requests.values_mut() {
            request.draft_limit = request.draft_limit.min(drafts);
        }
        self.replace_steps();

        // The boundary holds no call in flight, so a draft table no step reads any more is
        // released whole; a later generation of drafts refills the cache from its first block.
        if speculated && drafts == 0 {
            let drafting: Vec<RequestId> = self
                .requests
                .values()
                .filter(|request| {
                    kv::draft_class(request, &self.groups)
                        .and_then(|(class, _)| request.blocks.get(class))
                        .is_some_and(|table| table.first < table.end)
                })
                .map(|request| request.id)
                .collect();
            for id in drafting {
                self.give_up_draft(id);
            }
        }
    }

    /// Places every request whose decode steps ran on a group that now serves them as the other
    /// phase on that phase of the same group, which holds its slot and its cache: a group whose
    /// decodes became verifications runs its requests' next steps as verifications and the
    /// refills of their draft caches, and one whose verifications became decodes runs decodes.
    fn replace_steps(&mut self) {
        let groups = &self.groups;
        let serves = |id: GroupId, function: &str| {
            groups
                .iter()
                .any(|group| group.id() == id && group.serves(function))
        };

        for request in self.requests.values_mut() {
            let placement = &mut request.placement;
            for (from, to) in [("decode", "verify"), ("verify", "decode")] {
                let Some(&group) = placement.get(from) else {
                    continue;
                };
                if serves(group, from) || !serves(group, to) {
                    continue;
                }
                placement.remove(from);
                placement.insert(to.to_owned(), group);
                if to == "verify" && !placement.contains_key("refill") && serves(group, "refill") {
                    placement.insert("refill".to_owned(), group);
                }
            }
        }
    }

    /// Takes every step-level policy value of `tuning` the scheduler keeps beside the step's
    /// budget: report period, starvation timeout, prefetch threshold and timeouts, handoff lease,
    /// schedule fuel, KV checkpoint/boundary intervals, KV events publishing, and each group's
    /// queue depth with its call window (`crate::memory::division::call_window`). A group that has
    /// more batches in flight than its new depth submits none until they end.
    fn retune(&mut self, tuning: &Tuning) {
        self.config.report_period = tuning.report_period;
        self.config.starvation_timeout = tuning.starvation_timeout;
        self.config.prefetch_min_tokens = tuning.prefetch_min_tokens;
        self.config.schedule_fuel = tuning.schedule_fuel;
        self.schedule.set_fuel(tuning.schedule_fuel.get());
        self.config.prefetch_timeout_base = tuning.prefetch_timeout_base;
        self.config.prefetch_timeout_per_ki_token = tuning.prefetch_timeout_per_ki_token;
        self.config.lease = tuning.lease;
        self.kv.configure_events(&tuning.kv_events);
        for group in &mut self.groups {
            if let Some(kv) = group.capacity.kv_cache.as_mut() {
                kv.boundary_interval = tuning.boundary_interval;
                kv.state_interval = tuning.state_interval;
            }
            let Some(depth) = tuning.queue_depths.get(group.config.id.0.as_str()) else {
                continue;
            };
            if group.config.queue_depth == depth.get() {
                continue;
            }
            group.config.queue_depth = depth.get();
            let calls = group.capacity.buckets.iter().map(|shape| shape.rows).max();
            let window = crate::memory::division::call_window(
                depth.get(),
                calls.unwrap_or(1).max(1) as usize,
            );
            if let Ok(window) = window {
                group.capacity.call_window = u32::try_from(window).unwrap_or(u32::MAX);
            }
        }
    }

    /// One step after the messages, which waits for nothing:
    ///
    /// 1. every completion the buffer pool wrote is applied as it is read, the capacity words of
    ///    every region are read (SD §4.1), and every copy past its bound is given up (§4.4);
    /// 2. unless the scheduler is paused, `schedule` assembles the batches that fit now, and each
    ///    is passed to the executor; the eviction order of each region whose installed head no
    ///    longer covers what the step's requests take is installed, ahead of them;
    /// 3. the step's requests are written into the submission queue as far as it and the
    ///    completion queue have room;
    /// 4. a drain's deadline ends what it ends, a region past its bound is asked to shrink again
    ///    once something there may leave ([`Scheduler::shrink_to_bounds`]), `Pause` and `Drain`
    ///    are responded to once due ([`Scheduler::reply_at_boundary`]), and the statistics leave once
    ///    a second has passed.
    ///
    /// True when it formed a batch. A stopped scheduler takes no step.
    pub fn step(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        let _range = crate::profiling::ranges::range(c"uniserve.scheduler.step", None);

        // The step values this step reads, whatever arrives while it runs: the snapshot the
        // control thread replaces is taken once here.
        let tuning = self.tuning.load_full();
        self.budget = Budget::of(&tuning, &self.ceilings, &self.config);
        self.retune(&tuning);
        self.respond_to_demotions();

        // What the buffer pool published before this look at the pair: anything it publishes
        // later keeps the loop from sleeping after the step (`run`).
        self.seen = self.queue.signals();

        // The running requests before the completions, of which the step's trace states the
        // admissions they end (`schedule::STEPS`).
        self.batch_stamps = true;
        let running = self.running.len();
        loop {
            let (id, owner, request, completion) = match self.next_completion() {
                Ok(Some(entry)) => entry,
                Ok(None) => break,
                Err(error) => {
                    self.batch_stamps = false;
                    self.flush_stamps();
                    self.fail(error);
                    return false;
                }
            };
            self.responded(id, owner, request, completion);
            if self.stopped {
                self.batch_stamps = false;
                self.flush_stamps();
                return false;
            }
        }
        self.read_capacity();
        let now = Instant::now();
        self.give_up_late_copies(now);
        // A request whose prompt a prefill replica computed for another replica hands its KV off
        // once nothing of it is in flight.
        self.start_handoffs();

        let admitted = self.running.len().saturating_sub(running);
        // A closing scheduler forms the batches that run its copies whether or not it is paused:
        // it holds no request, and a parked epoch's stores end only so.
        let batches = if self.paused && !self.closing {
            Vec::new()
        } else {
            self.step += 1;
            // What the step can form of each request, judged before the policy is asked, and
            // what it then formed.
            self.judge_calls();
            let ready = self.ready_with_room();
            let view = self.kv.observed();
            let picked = Self::picks_observed().then(crate::probes::now);
            let batches = self.schedule();
            if let Some(start) = picked {
                self.close_pick(start);
            }
            // A schedule that faulted decided nothing: its step is rolled back or fails.
            let responded = !self.stopped && self.schedule.recoverable();
            trace_view((self.index, self.step), (ready, responded), &view, &batches);
            batches
        };
        self.batch_stamps = false;
        self.flush_stamps();
        if self.stopped {
            return false;
        }
        self.trace_step(now, admitted, &batches);
        // The eviction order goes ahead of the step's requests: `available` counts the units of
        // the order beyond the installed head, which the step's requests may take only once the
        // buffer pool has taken a `Victims` that names them (SD §4.5).
        self.install_victims();
        let formed = !batches.is_empty();
        for batch in batches {
            if let Some(group) = self.group_index(batch.group) {
                self.groups[group].occupancy.submit_batch();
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
        // What the step changed of the cache leaves as one batch of KV events.
        self.kv.flush_events();
        self.settle_shutdown();
        formed
    }

    /// Judges, before the step asks the policy, whether the step can form each running token
    /// request's next call as far as the request itself goes ([`Request::callable`]): the blocks
    /// the call writes are held and writable, and its consumer's window holds the call's events.
    /// A request whose judgement changed is marked, so that the view the policy is told states
    /// its call only while the step can form it. A request with no token call ahead is callable.
    /// A running request ready for its next token call, which the step leaves out because a block
    /// the call writes has not arrived, is counted (`calls_without_blocks`, SD §7.5); one that
    /// waits for a response of its admission or its transfer is not running.
    fn judge_calls(&mut self) {
        let step = self.kv_step();
        let mut changed = Vec::new();
        let mut without_blocks = 0;
        for id in &self.running {
            let Some(request) = self.requests.get(id) else {
                continue;
            };
            if request.status != RequestStatus::Running {
                continue;
            }
            let call = request
                .generation()
                .and_then(|_| kv::next_call(request, &step));
            let (holds, room) = call.map_or((true, true), |(function, start, end)| {
                // The tokens the step charges the call (`charge`): a verification's are its token
                // and its drafts, beyond which its proposals write (`holds_blocks_for`).
                let tokens = match function {
                    "verify" => {
                        let group = request
                            .placement
                            .get(function)
                            .and_then(|id| self.group(*id));
                        let eos = group.map_or(&[][..], |group| &group.capacity.eos_token_ids[..]);
                        1 + request.drafts(eos)
                    }
                    _ => end.saturating_sub(start),
                };
                let call = (function, tokens);
                let holds = kv::holds_blocks_for(request, call, &self.groups, &self.config);
                (holds, request.has_event_room(function))
            });
            // A token call the request is ready for, left out for want of its blocks: the policy
            // is not told it (`view::view`).
            let ready = request.ready_functions(&self.groups).next();
            if !holds && ready.is_some_and(request::writes_tokens) {
                without_blocks += 1;
            }
            let callable = holds && room;
            if callable != request.callable {
                changed.push((*id, callable));
            }
        }
        for _ in 0..without_blocks {
            self.count_without_blocks();
        }
        for (id, callable) in changed {
            if let Some(request) = self.requests.get_mut(&id) {
                request.callable = callable;
            }
        }
    }

    /// The running requests that are ready and have room in this step: a call ready by their
    /// own state (`Request::ready_phases`), the room its consumer's window and its group's queue
    /// and stage have for it, and for a token call the blocks it writes held and writable. A
    /// step that finds one forms a batch (`tools/verification/scheduler`, S2).
    fn ready_with_room(&self) -> usize {
        let ready = |request: &&Request| {
            let Some(function) = request.ready_functions(&self.groups).next() else {
                return false;
            };
            let group = request
                .placement
                .get(function)
                .and_then(|group| self.group(*group));
            let room = group.is_some_and(|group| {
                schedule::queue_open(group) && request.group_has_room(function, group)
            });
            room && request.has_event_room(function)
                && (!request::writes_tokens(function) || request.callable)
        };
        self.running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(ready)
            .count()
    }

    /// Until when the loop may block after a step that formed no batch: the next statistics
    /// second; while a step can judge starvation, the moment the first running request passes its
    /// starvation bound (the policy's `timeout` from its last progress); a drain's deadline still
    /// ahead; and the earliest bound of a copy in flight. What changes on the queue pair rings the
    /// doorbell instead ([`Scheduler::interest`]).
    ///
    /// A step judges starvation only while it schedules: unpaused, with room in some group's
    /// queue (`schedule`). Otherwise the bound waits for the message that makes the next step
    /// judge it: the output of a batch, which frees its group's queue, or `Resume`.
    fn next_deadline(&self) -> Instant {
        let now = Instant::now();
        let mut deadline = self.stats_due();

        let judges = !self.paused && self.groups.iter().any(schedule::queue_open);
        // A request waiting for the buffer pool's import or lend is exempt from the bound.
        let timeout = self.config.starvation_timeout;
        let starves = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status == RequestStatus::Running)
            .filter_map(|request| request.last_progress.checked_add(timeout))
            .min();
        if let Some(starves) = starves.filter(|_| judges) {
            deadline = deadline.min(starves);
        }

        // A deadline already passed was met by the step that just ran.
        if let Some((_, _, Some(due), _)) = &self.draining
            && *due > now
        {
            deadline = deadline.min(*due);
        }

        // A copy passed to the executor is given up at its bound if it has not finished by then
        // (`give_up_late_copies`).
        if let Some(bound) = self.copies.values().map(|&(_, bound)| bound).min() {
            deadline = deadline.min(bound);
        }
        deadline
    }

    /// What the loop waits for on the queue pair while it sleeps (BP §9, doorbells): what
    /// changes there without a message to wake the loop. Completions while the buffer pool owes
    /// responses to requests written; room in the submission queue while requests are held for it
    /// (a request held for room in the completion queue waits for the responses outstanding); and,
    /// unless the scheduler is paused, the capacity words while a request may wait for units of
    /// a region: one in the waiting queue, whose admission waits for `available`, or a running
    /// request with no call in flight, which may wait for the units its next call needs. Nothing
    /// otherwise, and the buffer pool then rings for nothing.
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

    /// Responds with `Pause` once the scheduler is paused and no group has a batch in flight, and a
    /// drain once no request remains (SD §3.8): with `shrink`, also once no request of the
    /// scheduler that gives units back ([`Scheduler::gives_back`]) is held, being stamped or
    /// outstanding, and every device region responded to a `Resize` submitted after the last such
    /// request was responded to, so that the capacity words read with that response show what it gave
    /// back (the shrink submits one whenever a region has none outstanding and something to give,
    /// `drain.rs`). A migratable request's last blocks, committed as it leaves and stored to the
    /// host by the write policy, are therefore taken by the drain's shrink once their stores end,
    /// and a drain to sleep leaves its regions with no unit of theirs.
    ///
    /// A drained scheduler then forms no batch until `Resume`, as if paused: it admits nothing,
    /// as the drain stated, and has nothing else to run.
    fn reply_at_boundary(&mut self) {
        let idle = self
            .groups
            .iter()
            .all(|group| group.occupancy.in_flight() == 0);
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

    /// Whether the end of `request` may give units of the scheduler's regions back: what its
    /// response, or the end of its copies, releases or leaves unpinned and evictable. A `Detach`,
    /// a `Release` and an `Evict`; a `Commit`, whose block is shared and unpinned once its owner
    /// has left (a migratable request's last blocks); a `Lend`, whose owner's blocks return once
    /// its lend ends; an `Import`, whose blocks return when its task fails; and every copy the
    /// engine runs, whose blocks the buffer pool holds until
    /// its `Finish` (a `Store` to the host reads its block's device copy). A `Store` to the
    /// remote store and a `Prefetch` read and fill the host tier alone.
    fn gives_back(request: &runtime::Request) -> bool {
        match request {
            runtime::Request::Detach { .. }
            | runtime::Request::Release { .. }
            | runtime::Request::Evict { .. }
            | runtime::Request::Commit { .. }
            | runtime::Request::Lend { .. }
            | runtime::Request::Import { .. }
            | runtime::Request::Load { .. }
            | runtime::Request::Clone { .. }
            | runtime::Request::Save { .. }
            | runtime::Request::Restore { .. }
            | runtime::Request::Finish { .. }
            | runtime::Request::Replicate { .. } => true,
            runtime::Request::Store { tier, .. } => *tier == Medium::Host,
            runtime::Request::Attach { .. }
            | runtime::Request::Allocate { .. }
            | runtime::Request::Pin { .. }
            | runtime::Request::Victims { .. }
            | runtime::Request::Prefetch { .. }
            | runtime::Request::List
            | runtime::Request::Tail { .. }
            | runtime::Request::Resize { .. } => false,
        }
    }

    /// Whether a request of this scheduler that gives units back ([`Self::gives_back`]) or a
    /// `Resize` is still to be taken or responded: held, being stamped, waiting behind a request
    /// being stamped, or outstanding.
    fn giving_back(&self) -> bool {
        let pending = |request: &runtime::Request| {
            Self::gives_back(request) || matches!(request, runtime::Request::Resize { .. })
        };
        let stamping = self
            .stamping
            .values()
            .any(|(request, _, following)| pending(request) || following.iter().any(pending));
        stamping
            || self.held.iter().any(pending)
            || self
                .outstanding
                .values()
                .any(|(_, request, _)| pending(request))
    }

    /// `Flush` (SD §2.4): every cached block the scheduler knows of is evicted; the requests it
    /// holds continue with what they hold ([`Kv::flush`]).
    fn flush(&mut self) {
        for evict in self.kv.flush() {
            self.submit(evict);
        }
    }

    /// Stops the scheduler on a fault it cannot recover from (SD §3.7). A `Finished` held for the
    /// daemon's decoder is sent as it is, since that generation ended; then `Output::Failed`
    /// tells the engine; then every request whose terminal has not been sent leaves as
    /// `Migratable { Loss }`, which the daemon resubmits to the engine that serves next: the
    /// engine tells its daemons that it failed before any request leaves it, so that none is
    /// submitted to it again. Each request gives up what it holds as far as the workers still
    /// take it, and the loop ends. A failed executor cannot stamp its group's `Detach`: the
    /// buffer pool detaches the epoch's owners when its session closes (BP §12.4). Called once;
    /// later faults are dropped.
    pub(super) fn fail(&mut self, error: Error) {
        if self.stopped {
            return;
        }
        self.stopped = true;

        let ids: Vec<RequestId> = self.requests.keys().copied().collect();
        let mut lost = Vec::new();
        for id in ids {
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };
            let held = request.terminal.take();
            let sent = request.status == RequestStatus::Finished && held.is_none();
            request.status = RequestStatus::Finished;

            match held {
                Some(finished @ Event::Finished { .. }) => self.send(id, finished),
                _ if !sent => lost.push(id),
                _ => {}
            }
            self.free(id);
        }

        // An engine that no longer listens has stopped this scheduler's epoch already.
        self.emit(Output::Failed(error));
        for id in lost {
            self.send(id, types::migratable(MigrationCause::Loss));
        }
    }

    /// `Shutdown`: every request the scheduler holds ends, aborted, at once
    /// (`S/control.rs:73-102`), and the scheduler stops once the copies its workers hold and the
    /// stores to the host it offered have ended ([`Scheduler::settle_shutdown`]): the host copies
    /// in flight get their grace time (BP §20). The steps go on meanwhile, paused or not, to read
    /// the responses and hand the copies to the workers, but offer nothing more to the host; each
    /// copy's own bound ends the wait for it (SD §4.4).
    fn shutdown(&mut self) {
        self.abort_all();
        self.closing = true;
        self.settle_shutdown();
    }

    /// No sender of the inbox is left: the engine that owns the scheduler has gone, and no step
    /// of its workers runs a copy any more. Every request ends, aborted, and the scheduler stops
    /// at once.
    fn abandon(&mut self) {
        self.abort_all();
        self.stopped = true;
    }

    /// Ends every request the scheduler holds, aborted. A terminal still held, behind calls in
    /// flight or the daemon's decoder, is sent now: the request computes nothing more.
    fn abort_all(&mut self) {
        let ids: Vec<RequestId> = self.requests.keys().copied().collect();
        for id in ids {
            self.cancel(id, FinishReason::Aborted);
            if let Some(terminal) = self
                .requests
                .get_mut(&id)
                .and_then(|request| request.terminal.take())
            {
                self.send(id, terminal);
            }
        }
    }

    /// Stops a closing scheduler once nothing it waits for at shutdown is left: no copy its
    /// workers hold, and no `Store` to the host and no copy's `Finish` held, being stamped or
    /// outstanding. A `Store` is responded to with `Copy`, its copy runs, and the copy's `Finish` is
    /// responded with what was stored.
    fn settle_shutdown(&mut self) {
        let waits = |request: &runtime::Request| {
            matches!(
                request,
                runtime::Request::Store {
                    tier: Medium::Host,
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

/// The ends of a request (SD §3.7, §3.8).
impl Scheduler {
    /// The worker group `id`.
    pub(super) fn group(&self, id: GroupId) -> Option<&WorkerGroup> {
        self.groups.iter().find(|group| group.id() == id)
    }

    /// The request `owner` is for.
    pub(super) fn request_of(&self, owner: OwnerId) -> Option<&Request> {
        self.owners.get(&owner).and_then(|id| self.requests.get(id))
    }

    /// Ends a request with `terminal`, once: it leaves the queues, and its
    /// terminal and its blocks are given up as soon as each may be (`release`). A request still
    /// waiting, or admitting, has nothing in flight and is gone at once.
    pub(super) fn finish(&mut self, id: RequestId, terminal: Event) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if request.status == RequestStatus::Finished {
            return;
        }
        request.status = RequestStatus::Finished;
        request.queued = false;
        request.terminal = Some(terminal);

        self.waiting.retain(|waiting| *waiting != id);
        self.running.retain(|running| *running != id);
        self.release(id);
    }

    /// Sends a finished request's terminal event and frees what it holds, each as soon as it may:
    /// called by `finish`, by `update` when a finished request's call returns, by `acknowledge`
    /// and by `cancel`.
    ///
    /// A preempted video request with a committed step first saves its trajectory, once, and its
    /// terminal waits for the response (`saved`). A `Migratable` waits for the calls in flight,
    /// since the request may come back under the same id; a `Finished` under stop strings waits
    /// for the daemon's decoder to pass every output token, which may turn it into a `Stop`. Once
    /// no call of the request is in flight and its terminal is sent, its blocks are given up and
    /// the request is forgotten.
    pub(super) fn release(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let idle = request.idle();

        // A trajectory the scheduler cannot size leaves with no stored step.
        if idle
            && request.stores_trajectory()
            && let Some(save) = self.save_of(request)
        {
            if !self.saving(&save) {
                self.submit(save);
            }
            return;
        }

        let held = match &request.terminal {
            Some(Event::Migratable { .. }) => !idle,
            Some(Event::Finished { .. }) => self.awaits_acknowledgement(request),
            _ => false,
        };
        if held {
            return;
        }

        // `free` reads the terminal, which commits a migratable request's tails, so the blocks
        // are given up before it is sent.
        if idle {
            self.free(id);
        }
        if let Some(event) = self
            .requests
            .get_mut(&id)
            .and_then(|request| request.terminal.take())
        {
            self.send(id, event);
        }
        if idle {
            self.forget(id);
        }
    }

    /// Gives up everything a request holds, once no call of it is in flight (SD §3.7): for a
    /// request whose terminal, not yet sent, is a `Migratable`, the `Commit` of each partial last
    /// block under its tail key first (§4.3); then the pins `cache` counts for it, and each
    /// owner's `Detach`, which every worker whose device block tables hold the owner's entries
    /// stamps (§3.1). A `Detach` the buffer pool takes while a `Commit` waits for its stamps does
    /// not cancel the commit.
    pub(super) fn free(&mut self, id: RequestId) {
        let migrates = self
            .requests
            .get(&id)
            .is_some_and(|request| matches!(request.terminal, Some(Event::Migratable { .. })));
        if migrates {
            self.commit_tails(id);
        }
        self.detach(id);
    }

    /// Gives up the pins `cache` counts for request `id` and submits each of its owners'
    /// `Detach`, which every worker whose device block tables hold the owner's entries stamps
    /// (§3.1). `submit` finds those groups from the request's attachments, which the caller
    /// clears only after this.
    fn detach(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let keys = held_keys(request);
        let owners: Vec<OwnerId> = request
            .attachments
            .iter()
            .map(|&(_, owner, _, _)| owner)
            .collect();

        self.unpin(id, &keys);
        for owner in owners {
            self.submit(runtime::Request::Detach {
                owner,
                after: Vec::new(),
            });
        }
    }

    /// Ends a preempted video request that saved its trajectory: `stored` when its `Save` was
    /// responded to with `Saved`, and the request leaves with that step (`denoised_steps`, with
    /// no layout: the key finds the trajectory under any layout); with any other response it
    /// leaves with no stored step. Either way its terminal is sent, its blocks are given up and
    /// it is forgotten.
    pub(super) fn saved(&mut self, id: RequestId, stored: bool) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let steps = if stored {
            request.completed.get("denoise").copied().unwrap_or(0)
        } else {
            0
        };
        if let Some(Event::Migratable {
            denoised_steps,
            stored_layout,
            ..
        }) = &mut request.terminal
        {
            *denoised_steps = steps;
            stored_layout.clear();
        }

        self.free(id);
        if let Some(event) = self
            .requests
            .get_mut(&id)
            .and_then(|request| request.terminal.take())
        {
            self.send(id, event);
        }
        self.forget(id);
    }

    /// Ends a request on the daemon's word (SD §3.8): a waiting one is gone at once, a running one
    /// ends now and its calls in flight run on with their outputs dropped. A stop string the
    /// daemon's decoder matched after the request finished by itself turns the `Finished` it holds
    /// into a `Stop`, which is then sent.
    pub(super) fn cancel(&mut self, id: RequestId, reason: FinishReason) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if request.status != RequestStatus::Finished {
            return self.finish(id, self.finished(id, reason, None));
        }

        if reason == FinishReason::Stop
            && let Some(Event::Finished {
                reason: held,
                stop_reason,
                ..
            }) = &mut request.terminal
        {
            *held = FinishReason::Stop;
            *stop_reason = None;
            self.release(id);
        }
    }

    /// The output tokens of a request the daemon's decoder has passed: a finished request whose
    /// terminal waited for them may end, and a running one may pipeline again.
    pub(super) fn acknowledge(&mut self, id: RequestId, tokens: u32) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        request.num_acknowledged_tokens = request.num_acknowledged_tokens.max(tokens);
        if request.status == RequestStatus::Finished {
            self.release(id);
        }
    }

    /// Events of a request its consumer took: their credit returns, up to the consumer's window.
    pub(super) fn consumed(&mut self, id: RequestId, events: u32) {
        if let Some(request) = self.requests.get_mut(&id) {
            request.event_credit = request
                .event_credit
                .saturating_add(events)
                .min(request.event_window);
        }
    }

    /// Sends a request's event to the daemon, one event of its consumer's credit: with the rest of
    /// the batch output's events while `update` applies one, and at once otherwise. The events of
    /// a warm-up request are dropped (SD §3.2).
    pub(super) fn send(&mut self, id: RequestId, event: Event) {
        if self.warm_ups.contains_key(&id) {
            return;
        }
        if let Some(request) = self.requests.get_mut(&id) {
            request.event_credit = request.event_credit.saturating_sub(1);
        }
        match &mut self.outbox {
            Some(events) => events.push((id, event)),
            // An engine that no longer listens has stopped this scheduler's epoch.
            None => {
                let _ = self.output.send(Output::Events(vec![(id, event)]));
            }
        }
    }

    /// Sends an output other than a request's event, after the events `update` has produced so
    /// far: the engine reads the outputs in the order they happened.
    pub(super) fn emit(&mut self, output: Output) {
        if let Some(events) = self.outbox.as_mut().filter(|events| !events.is_empty()) {
            let events = std::mem::take(events);
            let _ = self.output.send(Output::Events(events));
        }
        // An engine that no longer listens has stopped this scheduler's epoch.
        let _ = self.output.send(output);
    }

    /// The `Finished` event of request `id` for `reason` (SD §2.2 usage): its prompt as it was
    /// submitted, and for a token request admitted here every token it generated, those a resumed
    /// request brought included; a request that never left the waiting queue generated none here.
    pub(super) fn finished(
        &self,
        id: RequestId,
        reason: FinishReason,
        stop_reason: Option<StopReason>,
    ) -> Event {
        let (prompt_tokens, completion_tokens) =
            self.requests
                .get(&id)
                .map_or((0, 0), |request| match &request.input {
                    proto::request::Request::Generation(input) => {
                        let generated = if request.queued {
                            0
                        } else {
                            request.generated() as usize
                        };
                        (input.prompt_token_ids.len(), generated)
                    }
                    proto::request::Request::Diffusion(input) => (input.prompt_token_ids.len(), 0),
                });
        Event::Finished {
            reason,
            stop_reason,
            prompt_tokens,
            completion_tokens,
        }
    }

    /// Returns an admission to the waiting queue at its place (SD §3.5 `Full`, §3.6): placed
    /// nowhere, with nothing held, scheduled or counted. Its pins are given up and every owner of
    /// the admission is detached, so every later completion of the admission is dropped; its next
    /// admission draws new owners.
    pub(super) fn requeue(&mut self, id: RequestId) {
        self.detach(id);
        self.leave_groups(id);

        if let Some(request) = self.requests.get_mut(&id) {
            request.status = RequestStatus::Waiting;
            request.pending = 0;
            request.placement.clear();
            request.attachments.clear();
            request.blocks.clear();
            (request.live, request.live_asked) = (0, 0);
            request.num_cached_tokens = 0;
            request.num_host_tokens = 0;
            request.num_encoded_inputs = 0;
            for encoding in &mut request.encodings {
                encoding.1 = None;
            }
            request.unpinned.clear();
            // A restored trajectory is restored again by the next admission.
            request.scheduled.remove("denoise");
            request.completed.remove("denoise");
        }
    }

    /// Takes a request out of the scheduler: off every group it is placed on, and its owners out
    /// of `owners`.
    fn forget(&mut self, id: RequestId) {
        self.leave_groups(id);
        if let Some(request) = self.requests.remove(&id) {
            for (_, owner, _, _) in &request.attachments {
                self.owners.remove(owner);
            }
        }
        self.waiting.retain(|waiting| *waiting != id);
        self.running.retain(|running| *running != id);
        self.warmed(id);
    }

    /// Takes a request off each group it is placed on, once per group, as its `placement` reads.
    fn leave_groups(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let mut placed: Vec<GroupId> = Vec::new();
        for &group in request.placement.values() {
            if !placed.contains(&group) {
                placed.push(group);
            }
        }
        for group in placed {
            if let Some(index) = self.groups.iter().position(|entry| entry.id() == group) {
                request.leave_group(&mut self.groups[index]);
            }
        }
    }

    /// Whether a finished request's `Finished` waits for the daemon's decoder (SD §7.2 "Stop
    /// strings", `S/control.rs:838-856`): the request has stop strings, ended by itself rather
    /// than by an error, a cancel or the decoder's own stop, and has published output tokens the
    /// decoder has not passed. A final end-of-sequence token, and a stop token without
    /// `include_stop_token`, were never published.
    fn awaits_acknowledgement(&self, request: &Request) -> bool {
        let Some(input) = request.generation() else {
            return false;
        };
        let Some(Event::Finished {
            reason,
            stop_reason,
            ..
        }) = &request.terminal
        else {
            return false;
        };
        let decoded = matches!(
            reason,
            FinishReason::Error | FinishReason::Cancelled | FinishReason::Aborted
        ) || (*reason == FinishReason::Stop && stop_reason.is_none());
        if input.stop_strings.is_empty() || decoded {
            return false;
        }

        let output = u32::try_from(request.token_ids.len())
            .unwrap_or(u32::MAX)
            .saturating_sub(request.num_prompt_tokens);
        let eos = self.eos_of(request);
        let end = (reason.clone(), stop_reason.clone());
        let unpublished = request
            .token_ids
            .last()
            .filter(|_| output > 0)
            .is_some_and(|&last| !request.publishes(last, Some(&end), &eos));
        output.saturating_sub(u32::from(unpublished)) > request.num_acknowledged_tokens
    }

    /// The `Save` of a preempted video request's trajectory at its committed step, for its owner
    /// on the group that denoises it, sized in units of the host latent region.
    fn save_of(&self, request: &Request) -> Option<runtime::Request> {
        Some(runtime::Request::Save {
            owner: request.owner_on("denoise")?,
            key: request.trajectory_key(self.kv.latent_seed())?,
            units: self.kv.trajectory_units(request, &self.groups)?,
        })
    }

    /// Whether a `Save` for the owner `save` names is held or outstanding: one `Save` per request.
    fn saving(&self, save: &runtime::Request) -> bool {
        let runtime::Request::Save { owner, .. } = save else {
            return false;
        };
        let of = |request: &runtime::Request| match request {
            runtime::Request::Save { owner: other, .. } => other == owner,
            _ => false,
        };
        self.held.iter().any(of) || self.outstanding.values().any(|(_, request, _)| of(request))
    }
}

impl Scheduler {
    /// The last response of an admission arrived and its entries hold what its first call needs: it
    /// runs from its hit, and its draft cache from the draft blocks its hit pinned (SD §3.5,
    /// §4.4); its queue wait and hit are counted (§7.5).
    pub(super) fn admitted(&mut self, id: RequestId) {
        let now = Instant::now();
        let drafted = self
            .requests
            .get(&id)
            .map_or(0, |request| kv::draft_tokens(request, &self.groups));
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        request.num_computed_tokens = request.num_cached_tokens;
        request.num_draft_tokens = drafted;
        request.status = RequestStatus::Running;
        request.queued = false;
        request.last_progress = now;
        let trace = request.input.trace();
        if trace != 0 {
            service::span::end(service::span::Stage::Admit, trace);
        }
        tracing::debug!(
            target: types::STEPS,
            step = self.step,
            request = id.0,
            waited_us = now.saturating_duration_since(request.arrival).as_micros(),
            "an admission ended: the request runs"
        );
        let queued_at = unix_secs(request.arrival);
        // The hit is final here: every response of the admission arrived.
        let cached_tokens = request.num_cached_tokens as usize;
        self.waiting.retain(|waiting| *waiting != id);
        self.running.push(id);

        self.count_admitted(id, now);
        self.send(
            id,
            Event::Scheduled {
                queued_at,
                scheduled_at: unix_secs(now),
                cached_tokens,
            },
        );
    }

    /// One more response of an admission arrived. At the last, the request is admitted when its
    /// entries hold its first call and low watermark (`settled`); otherwise the next step's
    /// `admit` asks for the rest in one more round, which makes the hit final (§4.4).
    pub(super) fn response_arrived(&mut self, id: RequestId) {
        let Some(row) = self.requests.get_mut(&id) else {
            return;
        };
        row.pending = row.pending.saturating_sub(1);
        if row.pending > 0 {
            return;
        }

        let settled = self
            .requests
            .get(&id)
            .is_some_and(|row| kv::settled(row, &self.groups, &self.budget));
        if settled {
            self.admitted(id);
        }
    }

    /// for the transfer of its blocks to the group that decodes it.
    pub(super) fn is_running(&self, id: RequestId) -> bool {
        self.requests.get(&id).is_some_and(|request| {
            matches!(
                request.status,
                RequestStatus::Running | RequestStatus::WaitingForRemoteKvs
            ) && !request.queued
        })
    }

    /// Marks a warm-up request complete and delivers any deferred arrival waiting behind it.
    pub(super) fn warmed(&mut self, id: RequestId) {
        let Some(deferred) = self.warm_ups.remove(&id) else {
            return;
        };
        if let Some(Deferred {
            input,
            window,
            ended,
        }) = deferred
        {
            self.arrive(input, window);
            if let Some(reason) = ended {
                self.cancel(id, reason);
            }
        }
    }
}

/// The keys of the shared blocks a request holds, whose pins `cache` counts: per cache group (class
/// `c` is cache group `c`), its key chain's blocks from `first` to `shared`, and every encoder
/// output it holds.
fn held_keys(request: &Request) -> Vec<Key> {
    let mut keys = Vec::new();
    for (blocks, chain) in request.blocks.iter().zip(&request.keys) {
        let end = (blocks.shared as usize).min(chain.len());
        let start = (blocks.first as usize).min(end);
        keys.extend_from_slice(&chain[start..end]);
    }
    keys.extend(
        request
            .encodings
            .iter()
            .filter(|(_, position)| position.is_some())
            .map(|(key, _)| *key),
    );
    keys
}

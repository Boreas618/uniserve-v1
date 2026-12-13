//! The harness every area of the suite builds on: a deployment stated in a few parameters, the
//! scheduler over the fake executors of its groups and the in-process buffer pool, a step that
//! moves all three as the engine's loop would, and readers of what the scheduler reported.
//!
//! - [`Deployment`] states the worker groups (their roles and functions), the cache groups of the
//!   model, speculation, chat images, and the sizes of the session; [`Deployment::build`] opens the
//!   session at the buffer pool and builds the scheduler with the built-in schedule this tree
//!   builds, whose allocator answers the buffer pool's first question.
//! - [`Harness::step`] is one pass: the buffer pool's turn (it takes the requests the last pass
//!   wrote, and writes the completions that are due), every message of the scheduler's inbox
//!   applied (the outputs of the batches the workers ran, the requests they stamped), then the
//!   scheduler's step. The fake responds to a batch as it is submitted, from its own rule and the
//!   tokens a case scripts ([`Harness::sample`]); the response reaches the scheduler at the next
//!   pass, as real workers' would, and the copies queued on a group run with its next batch.
//!   Every pass ends with the fake's record of A1 to A4 empty.
//! - The pace of the buffer pool: [`InProcessPool::delay`] and [`InProcessPool::withhold`] on
//!   [`Harness::pool`], and [`Harness::reorder`] for completions reordered within a window.
//!
//! The session's layout, by region index: per group `g` its KV arena (`kv-g`) and its slot rows
//! (`slots-g`); the host latent pool of stored trajectories. Its classes, in order: one context
//! class per cache group of the model (class `c` is cache group `c`), each block one page of a
//! KV unit placed in its group's arena by the queue pair's allocator; and the stored
//! trajectories. An image's encoder output is no class: a prefill computes it.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use crossbeam_channel::Receiver;
use engine::batch::{ErrorCode, ScheduleOutput};
use engine::scheduler::{Clock, Message, Output, Reservations, Scheduler};
use proto::config::Tuning;
use proto::report::SchedulerStats;
use proto::request::{
    Event, FinishReason, GenerationRequest, MigrationCause, RejectionKind, RequestId,
};
use service::lock;
use storage::Key;
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId, Region};
use testkit::{FakeExecutor, InProcessPool};

/// The event window the harness states as the consumer of every request it submits, as a daemon
/// states its own in its welcome.
const EVENT_WINDOW: std::num::NonZeroU32 = std::num::NonZeroU32::new(64).unwrap();

/// The first two worker groups of a deployment, as the session numbers them.
pub(crate) const A: GroupId = GroupId(0);
pub(crate) const B: GroupId = GroupId(1);

/// The tokens of a block of a cache group the deployment does not size otherwise: small, so that
/// a request crosses blocks, and asks for more of them, within a few calls.
pub(crate) const BLOCK: u32 = 4;

/// The end-of-sequence token of every deployment of the harness.
pub(crate) const EOS: u32 = testkit::EOS;

/// The bytes of one token of a chat image's encoder output.
const FEATURE_BYTES: u32 = 64;

/// The beginning-of-sequence token of every deployment of the harness.
pub(crate) const BOS: u32 = 1;

/// The bytes of a unit of each kind of region. A KV unit is one page of a block and one 2 MiB
/// arena granule: an arena of `n` units holds `n` blocks.
pub(crate) const KV_UNIT: u64 = 2 << 20;
const LATENT_UNIT: u64 = 4096;

mod deployment;
mod fixtures;

pub(crate) use deployment::Deployment;
pub(crate) use fixtures::*;
use fixtures::{Rule, STEP_TIME, responded_to};

/// The scheduler of a [`Deployment`], the fake executors of its groups, the buffer pool, and the
/// record of everything the scheduler reported.
pub(crate) struct Harness {
    pub(crate) scheduler: Scheduler,
    /// The time the scheduler reads its bounds on, advanced [`STEP_TIME`] each step.
    pub(super) clock: Clock,
    /// The step values the scheduler reads at every step, as its engine shares them.
    pub(super) tuning: Arc<ArcSwap<Tuning>>,
    pub(crate) pool: InProcessPool,
    pub(crate) fake: FakeExecutor,
    /// The scheduler's inbox, which the fake's outputs and stamped requests reach.
    pub(super) inbox: Receiver<Message>,
    pub(super) outputs: Receiver<Output>,
    /// Every output of the scheduler, in the order it was sent.
    pub(super) record: Vec<Output>,
    pub(in crate::harness) rule: Arc<Mutex<Rule>>,
    /// Every request submitted, in order.
    pub(super) submitted: Vec<RequestId>,
    /// The steps over which completions are held back and then written in reverse
    /// ([`Harness::reorder`]).
    pub(super) window: Option<u64>,
    /// The steps taken.
    pub(crate) steps: u64,
    /// The engine epoch whose session the scheduler serves.
    pub(super) epoch: u64,
    /// Each group's KV arena by name, with the units the epoch states of it: what its
    /// promotion resizes.
    pub(super) arenas: Vec<(String, u32)>,
    /// The ring bytes of the session's queue pairs, which a parked epoch's stand-in pool takes.
    pub(super) ring_bytes: usize,
    /// The epoch this one runs beside ([`Harness::beside`]), parked with its session open; it
    /// holds a stand-in pool while this one serves.
    pub(super) parked: Option<Box<Harness>>,
    /// The requests whose consumer the case plays itself, returning their credit by
    /// `Message::Consumed` or not at all ([`Harness::consume_by_hand`]). The harness takes every
    /// other request's events as a daemon's consumer does: each as it is sent, returning its
    /// credit at once.
    pub(super) by_hand: HashSet<RequestId>,
}

impl Harness {
    /// The engine epoch that succeeds this one with `deployment`, as a change of the engine
    /// alone makes it: a session of the next epoch opened at the same buffer pool, whose regions
    /// of the same names it shares with this epoch's, with a scheduler of its own. This epoch's
    /// scheduler ends and its session closes once the successor's is open, as the serving
    /// engine's does when it drained, so the blocks it cached stay in the shared regions; the
    /// successor's promotion then resizes each group's KV arena to its units, which leases the
    /// arena's ledger to its queue pair.
    ///
    /// # Panics
    ///
    /// When this epoch has no session, or an arena's resize is not replied to.
    pub(crate) fn succeed(self, deployment: Deployment) -> Harness {
        let ended = self.epoch;
        let mut successor = deployment.open(self.pool, ended + 1);
        assert!(successor.pool.close(ended), "epoch {ended} had no session");
        successor.promote();
        successor
    }

    /// The engine epoch that runs beside this one with `deployment`, as an update's target
    /// does: a session of the next epoch opened at the same buffer pool, sharing the regions of
    /// the same names, promoted as [`Harness::succeed`] promotes it. This epoch is parked with
    /// its session open, its scheduler stepping no more until [`Harness::roll_back`].
    ///
    /// # Panics
    ///
    /// When an arena's resize is not replied to.
    pub(crate) fn beside(mut self, deployment: Deployment) -> Harness {
        let stand_in = InProcessPool::new(self.ring_bytes);
        let pool = std::mem::replace(&mut self.pool, stand_in);
        let mut target = deployment.open(pool, self.epoch + 1);
        target.promote();
        target.parked = Some(Box::new(self));
        target
    }

    /// The epoch this one runs beside steps again, with both sessions open, as an update's
    /// predecessor does while it drains beside the target that serves: the buffer pool is handed
    /// to it, and this epoch is parked in its place, stepping no more until the returned epoch
    /// hands the pool back the same way.
    ///
    /// # Panics
    ///
    /// When this epoch runs beside none.
    pub(crate) fn switch_to_parked(mut self) -> Harness {
        let mut other = *self.parked.take().expect("this epoch runs beside none");
        let stand_in = InProcessPool::new(self.ring_bytes);
        other.pool = std::mem::replace(&mut self.pool, stand_in);
        other.parked = Some(Box::new(self));
        other
    }

    /// The commit of the update for which this epoch runs beside another ([`Harness::beside`]):
    /// the epoch it ran beside closes its session, as the previous epoch's engine does once the
    /// update committed, and this epoch serves on alone.
    ///
    /// # Panics
    ///
    /// When this epoch runs beside none, or that epoch had no session.
    pub(crate) fn commit(&mut self) {
        let parked = self.parked.take().expect("this epoch runs beside none");
        assert!(
            self.pool.close(parked.epoch),
            "epoch {} had no session",
            parked.epoch
        );
    }

    /// The rollback of the epoch [`Harness::beside`] opened: its session closes, and the
    /// epoch it ran beside serves again, promoted once more (its arenas resized to its own
    /// units), with whatever it knew of the shared regions when it was parked.
    ///
    /// # Panics
    ///
    /// When this epoch runs beside none, or an arena's resize is not replied to.
    pub(crate) fn roll_back(mut self) -> Harness {
        let mut serving = *self.parked.take().expect("this epoch runs beside none");
        let stand_in = InProcessPool::new(self.ring_bytes);
        serving.pool = std::mem::replace(&mut self.pool, stand_in);
        assert!(
            serving.pool.close(self.epoch),
            "epoch {} had no session",
            self.epoch
        );
        serving.promote();
        serving
    }

    /// The promotion's resize of each group's KV arena to the units the epoch states, which
    /// leases the arena's ledger to this epoch's queue pair.
    fn promote(&mut self) {
        for (name, units) in self.arenas.clone() {
            self.resize(&name, units);
        }
    }

    /// One pass of the engine's loop over the scheduler: the buffer pool's turn, every message of
    /// the scheduler's inbox applied, then the scheduler's step; returns whether the step formed
    /// a batch. Ends with the scheduler's side of A1 to A4 checked
    /// (`tools/verification/README.md`, Composition).
    ///
    /// # Panics
    ///
    /// When the fake recorded a breach of A1 to A4, naming each.
    pub(crate) fn step(&mut self) -> bool {
        if let Some(window) = self.window
            && self.steps.is_multiple_of(window)
        {
            // The completions held over the window fall due together, in reverse.
            self.pool.release();
            self.pool.withhold(|_, _| true);
        }
        self.pool.turn().unwrap();
        while let Ok(message) = self.inbox.try_recv() {
            self.scheduler.apply(message);
        }
        self.clock.advance(STEP_TIME);
        let formed = self.scheduler.step();
        self.steps += 1;
        self.take_outputs();

        let violations = self.fake.violations();
        assert!(
            violations.is_empty(),
            "the scheduler broke A1 to A4 by step {}: {violations:#?}",
            self.steps
        );
        formed
    }

    /// One step on a device that runs each batch through the step after the one that formed it:
    /// the batches on the device before this step are responded to once it ends, so their outputs
    /// reach the scheduler at the next step, while the batches this step formed stay on the
    /// device until then. The case holds the fake's batches first ([`FakeExecutor::hold`]).
    /// Returns whether the step formed a batch.
    pub(crate) fn step_slow(&mut self) -> bool {
        let on_device = self.fake.held();
        let formed = self.step();
        self.fake.release(on_device);
        formed
    }

    /// Takes `steps` steps.
    pub(crate) fn run(&mut self, steps: u64) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Steps until `done` holds, at most `steps` steps; returns the steps taken.
    ///
    /// # Panics
    ///
    /// When `done` does not hold after `steps` steps.
    /// Advances the time the scheduler reads its bounds on by `by`, beside the steps' own.
    pub(crate) fn advance(&self, by: Duration) {
        self.clock.advance(by);
    }

    pub(crate) fn run_until(&mut self, steps: u64, mut done: impl FnMut(&mut Self) -> bool) -> u64 {
        for taken in 0..steps {
            if done(self) {
                return taken;
            }
            self.step();
        }
        assert!(
            done(self),
            "not reached in {steps} steps: {}",
            self.summary()
        );
        steps
    }

    /// What a failed case reports: per request submitted, its tokens and its last event; the
    /// requests the buffer pool owes responses to and withholds; the scheduler's failure.
    pub(crate) fn summary(&self) -> String {
        let mut lines = Vec::new();
        for id in &self.submitted {
            let events = self.events(*id);
            lines.push(format!(
                "request {}: {} tokens, last event {:?}",
                id.0,
                self.tokens(*id).len(),
                events.last()
            ));
        }
        let owed = self.pool.requests().iter().filter(|(_, id, request)| {
            responded_to(request)
                && !self
                    .pool
                    .completions()
                    .iter()
                    .any(|(_, responded, _)| responded == id)
        });
        let owed: Vec<String> = owed.map(|(_, _, request)| format!("{request:?}")).collect();
        lines.push(format!("owed by the buffer pool: {owed:#?}"));
        lines.push(format!("withheld: {}", self.pool.withheld()));
        lines.push(format!("failure: {:?}", self.failure()));
        lines.join("\n")
    }

    /// Steps until every request submitted has ended and the buffer pool holds nothing of any of
    /// them: no slot row and no private block. At most `steps` steps.
    ///
    /// # Panics
    ///
    /// As [`Harness::run_until`].
    pub(crate) fn settle(&mut self, steps: u64) -> u64 {
        self.run_until(steps, |harness| {
            harness
                .submitted
                .iter()
                .all(|id| harness.terminal(*id).is_some())
                && harness.held() == 0
        })
    }

    /// Submits a token request, as the daemon does (`Message::AddRequest`), under the event window
    /// the harness states as its consumer ([`EVENT_WINDOW`]).
    pub(crate) fn submit(&mut self, request: GenerationRequest) -> RequestId {
        self.add(request.into())
    }

    /// Submits a media request, as the daemon does a video request (`Message::AddRequest`), with
    /// no condition, under the harness's event window.
    pub(crate) fn submit_media(&mut self, request: proto::request::MediaRequest) -> RequestId {
        self.add(proto::request::Request::Media(Box::new(request)))
    }

    /// Hands the scheduler `request` as its warm-up request, as the engine does when admission
    /// opens (`Message::WarmUp`), under the harness's event window. The scheduler gives it its id.
    pub(crate) fn warm_up(&mut self, request: GenerationRequest) {
        self.apply(Message::WarmUp(Box::new(request), EVENT_WINDOW));
    }

    fn add(&mut self, request: proto::request::Request) -> RequestId {
        let id = request.request_id();
        self.submitted.push(id);
        self.clock.advance(Duration::from_nanos(1));
        self.apply(Message::AddRequest(request, EVENT_WINDOW, Vec::new()));
        id
    }

    /// Applies a message from the engine or the daemon between two steps, as the loop applies each
    /// one it takes (`Cancel`, `Acknowledge`, `Consumed`, `Pause`, `Drain`, ...), and records what
    /// the scheduler reported at once.
    /// Replaces the step values by `change` of them, as the engine's `Tune` does: the scheduler
    /// reads them from its next step on.
    pub(crate) fn tune(&mut self, change: impl FnOnce(&mut Tuning)) {
        let mut tuning = Tuning::clone(&self.tuning.load());
        change(&mut tuning);
        self.tuning.store(Arc::new(tuning));
    }

    pub(crate) fn apply(&mut self, message: Message) {
        self.scheduler.apply(message);
        self.take_outputs();
    }

    /// Request `id`'s consumer is the case's: the harness returns none of its credit, so the
    /// request stops at its event window unless the case sends `Message::Consumed` for it.
    pub(crate) fn consume_by_hand(&mut self, id: RequestId) {
        self.by_hand.insert(id);
    }

    /// Records the scheduler's outputs, and takes every event sent to a request whose consumer
    /// the harness plays as a daemon's consumer takes it, returning its credit
    /// (`Message::Consumed`); the outputs that return makes are taken the same way.
    fn take_outputs(&mut self) {
        loop {
            let fresh: Vec<Output> = self.outputs.try_iter().collect();
            if fresh.is_empty() {
                return;
            }
            let mut sent: HashMap<RequestId, u32> = HashMap::new();
            for output in &fresh {
                if let Output::Events(events) = output {
                    for (to, _) in events {
                        if !self.by_hand.contains(to) {
                            *sent.entry(*to).or_default() += 1;
                        }
                    }
                }
            }
            self.record.extend(fresh);
            for (id, events) in sent {
                self.scheduler.apply(Message::Consumed(id, events));
            }
        }
    }

    /// The tokens request `id`'s next sampling calls sample, one each, in order; after them the
    /// fake's draw. A verification samples the token after the drafts it accepts.
    pub(crate) fn sample(&self, id: RequestId, tokens: &[u32]) {
        let mut rule = lock(&self.rule);
        rule.text.entry(id).or_default().extend(tokens);
    }

    /// Every later batch's workers observe `us` microseconds of the copy stream's busy time, as
    /// a rank reports the host tier's copies it ran with the batch (`ForwardStats::stream_us`).
    pub(crate) fn observe_copies(&self, us: u64) {
        lock(&self.rule).copy_us = Some(us);
    }

    /// Fails every later call of request `id` with `code` and, for an input error, the message
    /// the rank states; `None` stops failing it.
    pub(crate) fn fail_calls(&self, id: RequestId, failure: Option<(ErrorCode, Option<String>)>) {
        let mut rule = lock(&self.rule);
        match failure {
            Some(failure) => rule.failing.insert(id, failure),
            None => rule.failing.remove(&id),
        };
    }

    /// Reorders the buffer pool's completions within windows of `steps` steps: every completion
    /// is withheld, and at the start of each window those withheld are written together, in the
    /// reverse of the order they were produced. `None` writes them as they fall due again. Takes
    /// the buffer pool's withholding over while it is set.
    pub(crate) fn reorder(&mut self, steps: Option<u64>) {
        self.window = steps.map(|steps| steps.max(1));
        self.pool.reorder(steps.is_some());
        match steps {
            Some(_) => self.pool.withhold(|_, _| true),
            None => self.pool.release(),
        }
    }

    /// The number the buffer pool gives the session's region `name` (`kv-0`, `slots-0`,
    /// `buffers`, `latents`), which `Message::Resize` names.
    pub(crate) fn region(&mut self, name: &str) -> u8 {
        self.pool.region_number(name).unwrap()
    }

    /// Grants this epoch's segment `ordinal` of `units` units from unit `first` to the session's
    /// region `name`, as the head does once the epoch's ranks created it for a region that grows
    /// past the segments it has.
    ///
    /// # Panics
    ///
    /// When the buffer pool refuses the segment.
    pub(crate) fn grant(&mut self, name: &str, ordinal: u32, first: u32, units: u32) {
        let region = self.region(name);
        let segment = storage::protocol::Segment {
            epoch: self.epoch,
            ordinal,
        };
        self.pool
            .grant_segments(region, first, &[(segment, units)], Some(self.epoch))
            .unwrap_or_else(|refusal| panic!("the buffer pool refuses the segment: {refusal}"));
    }

    /// Resizes the session's region `name` to `units` as the engine does (`Message::Resize`),
    /// stepping until the reply, and returns the units the region reached.
    ///
    /// # Panics
    ///
    /// When no reply arrives within 20 steps.
    pub(crate) fn resize(&mut self, name: &str, units: u32) -> u32 {
        let region = self.region(name);
        let (reply, replied) = crossbeam_channel::bounded(1);
        self.apply(Message::Resize(region, units, reply));
        let mut reached = None;
        self.run_until(20, |_| {
            reached = replied.try_recv().ok();
            reached.is_some()
        });
        reached.unwrap_or_default()
    }

    /// Every output the scheduler sent, in order.
    pub(crate) fn outputs(&self) -> &[Output] {
        &self.record
    }

    /// Every event the scheduler sent, with its request, in the order it sent them.
    pub(crate) fn sent(&self) -> impl Iterator<Item = &(RequestId, Event)> {
        self.record.iter().flat_map(|output| match output {
            Output::Events(events) => events.as_slice(),
            _ => &[],
        })
    }

    /// The events the scheduler sent request `id`, in order.
    pub(crate) fn events(&self, id: RequestId) -> Vec<Event> {
        let of = |(to, event): &(RequestId, Event)| (*to == id).then(|| event.clone());
        self.sent().filter_map(of).collect()
    }

    /// The tokens the scheduler sent request `id` in each of its outputs that sent it any, in
    /// order: the units the engine writes to its daemon as one frame each.
    pub(crate) fn token_units(&self, id: RequestId) -> Vec<Vec<u32>> {
        self.record
            .iter()
            .filter_map(|output| match output {
                Output::Events(events) => Some(
                    events
                        .iter()
                        .filter_map(|(to, event)| match event {
                            Event::TextToken { id: token, .. } if *to == id => Some(*token),
                            _ => None,
                        })
                        .collect::<Vec<u32>>(),
                ),
                _ => None,
            })
            .filter(|tokens| !tokens.is_empty())
            .collect()
    }

    /// The tokens the scheduler sent request `id` (`Event::TextToken`), in order.
    pub(crate) fn tokens(&self, id: RequestId) -> Vec<u32> {
        let token = |event: Event| match event {
            Event::TextToken { id, .. } => Some(id),
            _ => None,
        };
        self.events(id).into_iter().filter_map(token).collect()
    }

    /// The event that ended request `id`'s last life: its last event when that is a `Finished`,
    /// a `Rejected` or a `Migratable`; `None` while it has not ended, a request resubmitted under
    /// its id after a `Migratable` included.
    pub(crate) fn terminal(&self, id: RequestId) -> Option<Event> {
        let last = self.events(id).pop()?;
        match last {
            Event::Finished { .. } | Event::Rejected { .. } | Event::Migratable { .. } => {
                Some(last)
            }
            _ => None,
        }
    }

    /// The error the scheduler stopped with (`Output::Failed`), as it reads.
    pub(crate) fn failure(&self) -> Option<String> {
        self.record.iter().find_map(|output| match output {
            Output::Failed(error) => Some(error.to_string()),
            _ => None,
        })
    }

    /// Every statistics report the scheduler sent (`Output::Stats`), in order.
    pub(crate) fn reports(&self) -> Vec<&SchedulerStats> {
        let reports = self.record.iter().filter_map(|output| match output {
            Output::Stats(stats) => Some(stats),
            _ => None,
        });
        reports.collect()
    }

    /// Current instant on the scheduler's driven clock.
    pub(crate) fn now(&self) -> Instant {
        self.clock.now()
    }

    /// Takes steps advancing the scheduler's driven clock until the next statistics report is
    /// emitted, and returns that report without sleeping on wall time.
    ///
    /// # Panics
    ///
    /// When no report is sent within five simulated seconds.
    pub(crate) fn next_report(&mut self) -> SchedulerStats {
        let sent = self.reports().len();
        for _ in 0..50 {
            if self.reports().len() > sent {
                break;
            }
            self.clock.advance(Duration::from_millis(100));
            self.step();
        }
        assert!(self.reports().len() > sent, "no report was sent");
        let reports = self.reports();
        reports[sent].clone()
    }

    /// The batches the scheduler passed to the executor, in order.
    pub(crate) fn batches(&self) -> Vec<ScheduleOutput> {
        self.fake.submitted()
    }

    /// The batches that carried a call of request `id`, in order.
    pub(crate) fn batches_of(&self, id: RequestId) -> Vec<ScheduleOutput> {
        let carries = |batch: &ScheduleOutput| batch.requests.contains(&id);
        self.batches().into_iter().filter(carries).collect()
    }

    /// The batches of `function` that carried a call of request `id`, in order.
    pub(crate) fn batches_of_function(&self, id: RequestId, function: &str) -> Vec<ScheduleOutput> {
        let batches = self.batches_of(id).into_iter();
        batches.filter(|batch| batch.function == function).collect()
    }

    /// The requests the buffer pool took, in order.
    pub(crate) fn taken(&self) -> Vec<runtime::Request> {
        let taken = self.pool.requests().iter();
        taken.map(|(_, _, request)| request.clone()).collect()
    }

    /// The completions the buffer pool wrote, each with the request it responds, in order.
    pub(crate) fn responses(&self) -> Vec<(runtime::Request, Completion)> {
        let requests: HashMap<u64, &runtime::Request> = self
            .pool
            .requests()
            .iter()
            .map(|(_, id, request)| (id.0, request))
            .collect();
        let responded = self.pool.completions().iter();
        responded
            .filter_map(|(_, id, completion)| {
                let request = requests.get(&id.0)?;
                Some(((*request).clone(), completion.clone()))
            })
            .collect()
    }

    /// The owner request `id` holds on `group`: the owner whose `Attached` named the slot of the
    /// request's last batch on the group. `None` before a batch of it ran there.
    pub(crate) fn owner(&self, id: RequestId, group: GroupId) -> Option<OwnerId> {
        let slot = self.batches_of(id).into_iter().rev().find_map(|batch| {
            let row = batch.requests.iter().position(|of| *of == id)?;
            (batch.group == group).then(|| {
                let token = batch.columns.rows.calls.get(row).map(|call| call.slot);
                token.or_else(|| batch.media.get(row).map(|media| media.slot))
            })?
        })?;
        self.fake
            .mapped()
            .into_iter()
            .rev()
            .find_map(|mapped| match mapped {
                (
                    of,
                    _,
                    _,
                    runtime::Request::Attach { owner, .. },
                    Completion::Attached { slot: at },
                ) if of == group && at == slot => Some(owner),
                _ => None,
            })
    }

    /// Sends `Message::Drain` for `MigrationCause::Drain`, as the engine drains its serving epoch
    /// to one of the same layout, with `deadline`, and returns the receiver of its reply.
    pub(crate) fn drain(&mut self, deadline: Instant) -> Receiver<()> {
        self.drain_to(deadline, false)
    }

    /// Sends `Message::Drain` for `MigrationCause::Drain` with `deadline`, as the engine drains
    /// its serving epoch to one of another layout when `shrink` (it gives its device memory
    /// back as its requests end), and returns the receiver of its reply.
    pub(crate) fn drain_to(&mut self, deadline: Instant, shrink: bool) -> Receiver<()> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        self.apply(Message::Drain(
            MigrationCause::Drain,
            Some(deadline),
            shrink,
            false,
            reply,
        ));
        replied
    }

    /// Sends `Message::Drain` for `MigrationCause::Drain`, as the engine drains its serving epoch
    /// to one that holds its pages in regions of its own: with `deadline`, giving the arenas'
    /// memory back, and lending the requests still running at the deadline for the deployment's
    /// lease ([`Deployment::lease`]). Returns the receiver of its reply.
    pub(crate) fn drain_lending(&mut self, deadline: Instant) -> Receiver<()> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        self.apply(Message::Drain(
            MigrationCause::Drain,
            Some(deadline),
            true,
            true,
            reply,
        ));
        replied
    }

    /// The keys of the `Commit`s of `owner` the buffer pool took, in order.
    pub(crate) fn committed(&self, owner: OwnerId) -> Vec<Key> {
        let commits = self
            .taken()
            .into_iter()
            .filter_map(|request| match request {
                runtime::Request::Commit { owner: of, key, .. } if of == owner => Some(key),
                _ => None,
            });
        commits.collect()
    }

    /// Whether request `id`'s life ended with `Finished` for `reason`.
    pub(crate) fn finished_with(&self, id: RequestId, reason: FinishReason) -> bool {
        matches!(self.terminal(id), Some(Event::Finished { reason: of, .. }) if of == reason)
    }

    /// Whether request `id` was rejected as invalid for a prompt no cache can hold, before any
    /// other event of its: it was never scheduled.
    pub(crate) fn rejected_for_capacity(&self, id: RequestId) -> bool {
        matches!(
            &self.events(id)[..],
            [Event::Rejected { kind: RejectionKind::Invalid, message }]
                if message == "request exceeds total KV capacity"
        )
    }

    /// The blocks the buffer pool holds for requests: slot rows and private blocks, in every
    /// region.
    pub(crate) fn held(&mut self) -> u32 {
        self.pool.held_blocks()
    }

    /// Resolve the scheduler's page addresses through its live pool before
    /// asking it to preserve the cached blocks in the tail.
    pub(crate) fn demote_unheld(
        &mut self,
        region: u8,
        units: u32,
        reply: crossbeam_channel::Sender<engine::scheduler::DemotedUnheld>,
    ) {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.apply(Message::TailPages(region, units, tx));
        let pages = rx.try_recv().expect("tail pages");
        let blocks = self
            .pool
            .cached_blocks(self.epoch, pages)
            .expect("open pool session");
        self.apply(Message::DemoteUnheld(
            region,
            blocks.into(),
            Reservations::default(),
            reply,
        ));
    }

    /// Attaches a temporary switch-time host region named `name` with `units` blocks to both the
    /// in-process buffer pool and the scheduler (`Message::AttachHost`), mirroring live
    /// switch-time host offload when steady-state `host_tier = false`.
    pub(crate) fn attach_switch_host(&mut self, name: &str, units: u32) -> u8 {
        let attach = storage::runtime::HostAttachment {
            region: Region {
                name: name.to_owned(),
                tier: Medium::Host,
                space: name.to_owned(),
                unit_bytes: KV_UNIT,
                part_bytes: KV_UNIT,
                reserved: 0,
                units,
                limit: units,
                segments: Vec::new(),
                memory: String::new(),
            },
            bindings: vec![(0, 1)],
            parts: vec![(GroupId(0), vec![(0, vec![("localhost".to_owned(), 0)])])],
        };
        let (number, _) = self
            .pool
            .attach_host(self.epoch, &attach)
            .expect("attach temporary switch host region");
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.apply(Message::AttachHost(vec![0], None, tx));
        rx.try_recv().expect("scheduler AttachHost replied");
        number
    }

    /// Detaches temporary switch-time host region `name` from the scheduler
    /// (`Message::DetachHost`, stepping the event-driven host-to-device reload state machine to
    /// completion) and from the in-process buffer pool (`detach_host`).
    pub(crate) fn detach_host_region(&mut self, name: &str) -> bool {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.apply(Message::DetachHost(vec![0], tx));
        self.run_until(80, |_| !rx.is_empty());
        rx.try_recv().expect("scheduler DetachHost replied");
        let (retired, _) = self.pool.detach_host(self.epoch, name);
        retired
    }
}

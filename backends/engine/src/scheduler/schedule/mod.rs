//! A scheduler's step: a request's arrival
//! ([`Scheduler::add_request`]), the step that assembles the batches that fit now
//! ([`Scheduler::schedule`]), the admission and group assignment of waiting requests, the blocks running
//! requests ask for ahead of their next call, and preemption and starvation.
//!
//! The step is vLLM's `schedule()`: the policy names the step's work in its order, and the
//! running requests are visited first, then the waiting queue. Everything the policy decides is
//! checked where it is used: `charge` is the one place a decision meets the limits and the step's
//! budgets, and an id in the wrong state is skipped. Nothing here waits for the buffer pool: a
//! request whose blocks have not arrived is left out of the step, an admission is a round of
//! requests whose responses arrive in later passes, and a shortage is relieved by the policy's
//! victims while the short request waits for the region's `available` word.
//!
//! Regions are named here, as in every per-region field of [`Scheduler`], by their index into the
//! session's regions.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

use crate::batch::{Batch, BatchId, Columns, Shape, StepMode};
use proto::request::{Event, FinishReason, ImageEncoder, RejectionKind, RequestId};
use service::span::{self, Stage};
use storage::runtime::{self, GroupId, OwnerId};

use super::core_driver;
use super::kv;
use super::package;
use super::types::owner_of;
use super::{Error, Request, RequestStatus, Scheduler, WorkerGroup};

/// The rejection of a request that arrives while the waiting queue is at its bound (SD §7.2).
const QUEUE_FULL: &str = "scheduler waiting queue is full";

/// The rejection of a waiting request whose least need exceeds the whole cache (SD §7.2).
const OVER_CAPACITY: &str = "request exceeds total KV capacity";

/// The rejection of a waiting request the deployment's schedule named in its `reject`.
const REJECTED: &str = "the deployment's schedule rejected the request while it waited";

/// A step's budgets: the tokens and the calls still to be charged.
type Budget = (u32, usize);

/// What one step forms while it visits the schedule's work: the budgets left, the native batches,
/// the calls already placed (by function and request), the work the core accepted, and the first
/// call the core refused.
pub(super) struct Step<'a> {
    pub(super) budget: &'a mut Budget,
    pub(super) batches: &'a mut Vec<Batch>,
    pub(super) scheduled: &'a mut HashSet<(String, RequestId)>,
    pub(super) pick: &'a mut core_driver::StepPick,
    pub(super) refused: &'a mut Option<package::Fault>,
}

/// The tokens `request` has waiting for a call of `function`, by its own state: the prompt left
/// for an ingest call, one and its drafts for a verification, one for a decode. This is the fact
/// `Model::next` stated, which the core bounds a call's tokens by (`BeyondPending`); a function of
/// none of these kinds waits for exactly the `charged` tokens.
fn waiting_tokens(
    request: &Request,
    capacity: &crate::batch::Capacity,
    function: &str,
    charged: u32,
) -> u32 {
    if capacity.is_ingest(function) {
        request
            .num_prompt_tokens
            .saturating_sub(request.num_computed_tokens)
    } else if capacity.is_verify(function) {
        1 + request.drafts()
    } else if capacity.is_progress(function) {
        1
    } else {
        charged
    }
}

/// The tracing target of the scheduler's step trace, at debug level: one line per step that asked
/// the policy or ended an admission ([`Scheduler::trace_step`]), one per admission round started
/// and per admission ended, and one where the waiting queue stops. Its lines are formed only
/// while the target is enabled, and nothing the scheduler decides reads them.
pub(super) use super::types::STEPS;

/// A request from the daemon that arrived while a warm-up request held its id, which waits until
/// that warm-up request is forgotten ([`Scheduler::warm_up`]).
#[derive(Debug)]
pub(super) struct Deferred {
    pub(super) input: proto::request::Request,
    /// The event window its consumer stated.
    pub(super) window: std::num::NonZeroU32,
    /// The end the daemon asked of it while it waited (`Message::Cancel`).
    pub(super) ended: Option<FinishReason>,
}

/// A request's arrival and the step (SD §3.2, §3.4).
impl Scheduler {
    /// Whether request `id` takes calls this step: admitted and in no queue, running or waiting
    /// resumed requests and ahead of every new one, a new one last. The policy is told of it as
    /// `Arrived`.
    pub(crate) fn add_request(
        &mut self,
        input: proto::request::Request,
        window: std::num::NonZeroU32,
    ) {
        // A request of the id of a warm-up request the scheduler holds waits until the warm-up
        // request is forgotten: the two are distinct requests the id cannot tell apart.
        if let Some(deferred) = self.warm_ups.get_mut(&input.request_id()) {
            *deferred = Some(Deferred {
                input,
                window,
                ended: None,
            });
            return;
        }
        self.arrive(input, window);
    }

    /// Queues `input`, a request under the event window `window`, or refuses it (`add_request`).
    pub(super) fn arrive(&mut self, input: proto::request::Request, window: std::num::NonZeroU32) {
        let id = input.request_id();
        let trace = input.trace();
        if trace != 0 {
            span::end(Stage::Enqueue, trace);
        }

        // Refusals response at once and keep nothing.
        if let Err(message) = self.validate(&input) {
            let kind = RejectionKind::Invalid;
            return self.send(id, Event::Rejected { kind, message });
        }
        if self.queue_full() {
            let kind = RejectionKind::Overloaded;
            let message = QUEUE_FULL.to_owned();
            return self.send(id, Event::Rejected { kind, message });
        }
        // A resumed request's generated tokens continue its prompt; it is named for its
        // continuation by this epoch unless it carries a name.
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        let mut request = Request::new(input, self.epoch, Instant::now(), window, drafts);
        request.listing = self.kv.lists_asked();
        let seed = request
            .generation()
            .and_then(|g| g.sampling.seed)
            .unwrap_or(0);
        self.core.on_arrive(id, &request.token_ids, seed);
        let at = if request.resumes() {
            self.waiting
                .iter()
                .position(|queued| !self.requests.get(queued).is_some_and(Request::resumes))
                .unwrap_or(self.waiting.len())
        } else {
            self.waiting.len()
        };
        self.waiting.insert(at, id);
        self.requests.insert(id, request);
    }

    /// Serves `request`, a warm-up request of the engine (SD §3.2 "warm-up"), like a request from
    /// the daemon under the event window `window`, under an id no request the scheduler holds
    /// takes: its events, a refusal included, are dropped, and nothing of it reaches the daemon.
    /// A request from the daemon that takes the warm-up request's id meanwhile waits until the
    /// warm-up request is forgotten, and an end the daemon asks of it meanwhile is applied once it
    /// is added ([`Scheduler::warmed`]).
    pub(crate) fn warm_up(
        &mut self,
        mut request: proto::request::GenerationRequest,
        window: std::num::NonZeroU32,
    ) {
        #[expect(
            clippy::expect_used,
            reason = "the scheduler holds far fewer requests than there are ids"
        )]
        let id = (0..=u64::MAX)
            .map(RequestId)
            .find(|id| !self.requests.contains_key(id) && !self.warm_ups.contains_key(id))
            .expect("an id no held request takes");

        request.request_id = id;
        self.warm_ups.insert(id, None);
        self.arrive(request.into(), window);
        // A refused warm-up request was never held, and so is forgotten at once.
        if !self.requests.contains_key(&id) {
            self.warmed(id);
        }
    }

    /// Ends what the scheduler holds of the warm-up request `id`, once it is forgotten: the
    /// daemon's request of its id that waited is added, and the end the daemon asked of it
    /// meanwhile applied. Does nothing for an id no warm-up request takes.
    fn queue_full(&self) -> bool {
        self.budget
            .queued
            .is_some_and(|bound| self.waiting.len() >= bound)
    }

    /// Assembles the batches that fit now (SD §3.4, vLLM `Scheduler.schedule`): at most one per
    /// group and phase (per rank for a media phase whose rows name one), no more for a group than
    /// its queue holds beside its batches in flight, each sealed with its number, generation and
    /// shape.
    ///
    /// The policy is told what changed and asked for the step's decision: first the waiting
    /// requests it rejects, which leave at once, then the step's work over the queue without them;
    /// a fault rolls it back and forms nothing, and a refused rejection rejects nothing. The
    /// running requests named in the decision's work are scheduled in its order, but by age where
    /// a group's queue has fewer places free than the functions they call there (`aging`), then
    /// the draft refills it names; then every running request whose blocks no longer cover its
    /// next call and the low watermark asks for more, ahead of the step's admissions; then the
    /// blocks the policy offloads are stored to the host and the waiting requests it names are
    /// prefetched for; then, unless the scheduler drains, the waiting requests it admits start
    /// their admission, resumed requests first and in its order otherwise, until the first that
    /// does not fit. A group with copies its workers have not finished, for which the step formed
    /// no batch, is sent an empty one, which runs the copies (SD §2.1).
    ///
    /// Nothing is formed while every group's queue is full, and nothing once the scheduler has
    /// failed (a starved request alone, or a batch the step could not seal).
    pub(crate) fn schedule(&mut self) -> Vec<Batch> {
        // No group has room in its queue: nothing can be formed, and the policy is not asked.
        if self.groups.iter().all(|group| !queue_open(group)) {
            return Vec::new();
        }
        let started = Instant::now();
        if self.watch_stall(started) {
            return Vec::new();
        }
        if self.stopped {
            return Vec::new();
        }

        // The schedule decides who computes, on which group, and how much; everything below
        // enforces the limits.
        let called = span::now();
        let work = match self.pick() {
            Ok(work) => work,
            Err(fault) => {
                // The step forms nothing: every waiting request was left out of it, and waits on
                // with room as after a step whose work names none of them, so a schedule whose
                // every answer naming a request is refused starves it past the bound.
                self.update_stats_wait(&[], started);
                self.schedule_failed(fault);
                return Vec::new();
            }
        };
        let dispatched = span::now();
        self.update_stats_wait(&work, started);
        let mut budget = (self.budget.tokens, self.budget.calls);
        let mut batches: Vec<Batch> = Vec::new();
        let mut scheduled_in_step: HashSet<(String, RequestId)> =
            HashSet::with_capacity(work.len());

        // 1. Running requests first, in the schedule's order (vLLM: "First, schedule the RUNNING
        //    requests") but where a group's queue is short of places (`aging`); the waiting
        //    requests it names are admitted after them.
        let work = self.aging(work);
        let mut admissions = Vec::new();
        // The core accepts or refuses each call before anything of the call changes here.
        let mut pick = self.core.begin_step();
        let mut refused = None;
        for entry in &work {
            if self.is_running(entry.request) {
                let mut step = Step {
                    budget: &mut budget,
                    batches: &mut batches,
                    scheduled: &mut scheduled_in_step,
                    pick: &mut pick,
                    refused: &mut refused,
                };
                self.compute(entry.request, entry.tokens, &mut step);
            } else {
                admissions.push((entry.request, self.groups[entry.group].id()));
            }
        }

        // Blocks ahead of the running requests, held ahead of the step's admissions (SD §4.4).
        self.allocate_ahead();
        // The device pages no request holds go to the host KV cache, least recently used first. A
        // closing scheduler offers nothing more to the host: the grace of its shutdown is for the
        // stores already offered (`Scheduler::shutdown`).
        if !self.closing {
            let pages = self.kv.unhosted();
            self.offload(&pages);
        }

        // 2. Then the waiting requests the schedule named, unless the scheduler drains with a
        // deadline: a complete drain admits what it holds in its turn. A request's first group is
        // the one the schedule named it in, which must serve its first call.
        if self
            .draining
            .as_ref()
            .is_none_or(|(_, _, deadline, _)| deadline.is_none())
        {
            for &(id, group) in &admissions {
                if let Some(fault) = self.unserved(id, group) {
                    self.schedule_failed(fault);
                    return Vec::new();
                }
            }
            // Resumed requests are tried before every request that starts (SD §3.2, §7.2 "The
            // queue's order"); the schedule's order holds among each.
            admissions.sort_by_key(|(id, _)| !self.requests.get(id).is_some_and(Request::resumes));
            for (id, group) in admissions {
                // The first that does not fit stops the queue.
                if !self.admit(id, Some(group)) {
                    tracing::debug!(
                        target: STEPS,
                        step = self.step,
                        request = id.0,
                        running = self.running.len(),
                        admitting = self.admitting(),
                        "the waiting queue stops at a request it cannot admit now"
                    );
                    break;
                }
            }
        }

        // A batch the step's rows broke is a defect of the scheduler's own.
        let mut sealed = Vec::with_capacity(batches.len());
        for mut batch in batches {
            if let Err(error) = self.seal(&mut batch) {
                let id = batch.id.0;
                self.fail(Error::InvalidRequest(format!(
                    "the step formed batch {id}, which breaks a rule of batches: {error}"
                )));
                return Vec::new();
            }
            sealed.push(batch);
        }
        if let Err(defect) = self.core.launch(pick, &sealed, &self.groups) {
            self.fail(Error::InvalidRequest(defect));
            return Vec::new();
        }
        // The refused calls were left out and counted; the schedule's answer is judged once the
        // step launched what the core accepted of it.
        if let Some(fault) = refused {
            self.schedule_refused(fault);
        }
        let empty = self.copy_batches(&sealed);
        sealed.extend(empty);
        self.record_batches(&sealed, (called, dispatched));
        sealed
    }

    /// `work`, the schedule's decision, in the order its running calls take places in the groups'
    /// queues: the schedule's order, except among the running calls of a group whose queue has
    /// fewer places free than the functions the step names there. Each function's calls form one
    /// batch of their own (`join_batch`), which takes one place, so the calls named after the
    /// last place is taken are left out. There the functions take the places by age (aging, the
    /// remedy for starvation of priority scheduling: Silberschatz, Galvin and Gagne, *Operating
    /// System Concepts*, 10th ed., §5.3.4): the function of the call whose request has waited
    /// longest since its last progress first, each function's calls together and in the
    /// schedule's order.
    /// Otherwise a schedule that names a request's prompt behind the decodes of earlier requests
    /// would see the decodes, whose batches keep one place filled while they pipeline, take the
    /// last place step after step, and the prompt wait until the starvation bound, though the
    /// schedule named it every step. Waiting requests, and the work of every other group, keep
    /// their places in `work`.
    fn aging(&self, mut work: Vec<package::Work>) -> Vec<package::Work> {
        // Each running call: its place in `work`, the index of the group that serves its next
        // function, the function, and when its request last made progress.
        let calls: Vec<(usize, usize, &str, Instant)> = work
            .iter()
            .enumerate()
            .filter(|(_, entry)| self.is_running(entry.request))
            .filter_map(|(place, entry)| {
                let request = self.requests.get(&entry.request)?;
                let function = request.ready_functions(&self.groups).next()?;
                let group = self.group_index(*request.groups.get(function)?)?;
                Some((place, group, function, request.last_progress))
            })
            .collect();

        let mut groups: Vec<usize> = calls.iter().map(|call| call.1).collect();
        groups.sort_unstable();
        groups.dedup();

        for group in groups {
            // The group's calls, by their places in `work`, which ascend.
            let mine: Vec<(usize, &str, Instant)> = calls
                .iter()
                .filter(|call| call.1 == group)
                .map(|&(place, _, function, at)| (place, function, at))
                .collect();
            let mut functions: Vec<&str> = mine.iter().map(|call| call.1).collect();
            functions.sort_unstable();
            functions.dedup();

            // The places `join_batch` finds free: a full queue forms nothing whatever the order.
            let entry = &self.groups[group];
            let depth = entry.config.queue_depth.min(self.core.queue_depth());
            let room = depth.saturating_sub(entry.occupancy.in_flight() as usize);
            if room == 0 || functions.len() <= room {
                continue;
            }

            // A function's age is the earliest last progress among its calls, its first place in
            // `work` breaking ties; its calls follow one another in the schedule's order.
            let age = |function: &str| {
                let of = mine.iter().filter(|call| call.1 == function);
                let oldest = of.clone().map(|call| call.2).min();
                let first = of.map(|call| call.0).min();
                (oldest, first)
            };
            let mut ordered = mine.clone();
            ordered.sort_by_key(|&(place, function, _)| (age(function), place));

            let entries: Vec<package::Work> = ordered.iter().map(|call| work[call.0]).collect();
            for (call, entry) in mine.iter().zip(entries) {
                work[call.0] = entry;
            }
        }
        work
    }

    /// Request `id`, which runs, computes in this step what the schedule gave it, `asked` tokens:
    /// its next call, or the refill of its draft cache in place of it while the cache is behind
    /// and can be written (which call runs next is the base's).
    fn compute(&mut self, id: RequestId, asked: u32, step: &mut Step<'_>) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let Some(function) = request
            .ready_functions(&self.groups)
            .next()
            .map(str::to_owned)
        else {
            return;
        };
        self.schedule_call(id, &function, asked, step);
    }

    /// Why the schedule may not name waiting request `id` first in `group` (by its id): the
    /// group serves none of the request's first call. `None` when it does, or when the request no
    /// longer waits.
    fn unserved(&self, id: RequestId, group: GroupId) -> Option<package::Fault> {
        let request = self.requests.get(&id)?;
        let first = self.route(request).into_iter().next()?;
        let serves = self.group(group).is_some_and(|entry| entry.serves(&first));
        (!serves).then(|| {
            package::Fault::Illegal(format!(
                "request {} first in group {}, which serves no {first} call",
                id.0, group.0
            ))
        })
    }

    /// Records the spans of the step's batches `formed`: each batch's scheduling program call,
    /// from `called` to `dispatched`, and its formation from then to now, with a membership
    /// record of every traced request it holds, which joins the request to the batch.
    fn record_batches(&self, formed: &[Batch], (called, dispatched): (u64, u64)) {
        let sealed = span::now();
        for batch in formed {
            let id = batch.id.0;
            span::interval(Stage::Schedule, id, called, dispatched);
            for request in &batch.requests {
                let trace = self
                    .requests
                    .get(request)
                    .map_or(0, |request| request.input.trace());
                if trace != 0 {
                    span::member(trace, id);
                }
            }
            span::interval(Stage::Batch, id, dispatched, sealed);
        }
    }

    /// One call of `phase` of request `id` joins the batch of its group and phase in `batches`,
    /// formed when the step has none yet (SD §3.4). True when it joined.
    ///
    /// The request must be ready for the call, its consumer's window must hold the call's events,
    /// its group must have room in its queue and in the stage that serves the phase, and `charge`
    /// must find room in the step's budgets. A call that writes the cache must lie within the blocks the request holds
    /// and can write; otherwise the budget is returned, the call is counted as left out for want
    /// of blocks, and the request runs once they arrive. A row the request's state cannot state
    /// is left out the same way. The call advances the request when it is scheduled (vLLM
    /// `_update_after_schedule`): its `scheduled` count, and the tokens a prefill, decode or
    /// verification computes.
    fn schedule_call(
        &mut self,
        id: RequestId,
        function: &str,
        asked: u32,
        step: &mut Step<'_>,
    ) -> bool {
        let Step {
            budget,
            batches,
            scheduled: scheduled_in_step,
            pick,
            refused,
        } = step;
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let Some(&group) = request.groups.get(function) else {
            return false;
        };

        // The request's own state says whether it has such a call, and the consumer's window
        // whether its output fits.
        if !request.ready(function, &self.groups) || !request.has_event_room(function, &self.groups)
        {
            return false;
        }

        // The group has room in its queue and in the stage that serves the function; one call per
        // request and function in a step.
        let Some(entry) = self.group(group) else {
            return false;
        };
        let is_token = entry.capacity.is_token_function(function);
        let is_progress = entry.capacity.is_progress(function);
        if !queue_open(entry)
            || !request.group_has_room(function, entry)
            || scheduled_in_step
                .iter()
                .any(|(f, req)| *req == id && f == function)
        {
            return false;
        }

        // The one place a policy's decision meets the limits and the step's budgets.
        let Some(tokens) = self.charge(request, function, asked, budget) else {
            return false;
        };

        // What the call writes lies within the blocks the request holds and can write; beyond
        // them, its `Allocate` is outstanding and nothing waits for it.
        if is_token
            && !kv::holds_blocks_for(request, (function, tokens), &self.groups, &self.config)
        {
            refund(budget, tokens);
            self.count_without_blocks();
            return false;
        }

        // The core judges the call before anything of it changes here: a refused call leaves its
        // request and the step's batches as they were, and is counted (plugin-interface §1.2).
        let core_group = self
            .group_index(group)
            .and_then(|index| u32::try_from(index).ok());
        if is_token && let Some(core_group) = core_group {
            let pending = waiting_tokens(request, &entry.capacity, function, tokens);
            if let Err(fault) = self.core.admits(pick, core_group, id, pending, tokens) {
                refund(budget, tokens);
                self.stats.schedule_refusals = self.stats.schedule_refusals.saturating_add(1);
                tracing::debug!(target: STEPS, step = self.step, %fault, "the core refused a call");
                refused.get_or_insert(fault);
                return false;
            }
        }

        // The request's row, in the step's batch of its group and function.
        if !self.join_batch(batches, id, group, function, tokens) {
            refund(budget, tokens);
            return false;
        }
        scheduled_in_step.insert((function.to_owned(), id));
        if is_token && let Some(core_group) = core_group {
            pick.add(core_group, id, tokens);
        }

        // Advance when scheduled; `update` corrects only what a verification rejected. The tokens
        // of a decode or a verification stay in flight until its output lands, and the calls
        // scheduled behind it are stated as if every one of them stood.
        if let Some(request) = self.requests.get_mut(&id) {
            *request.scheduled.entry(function.to_owned()).or_insert(0) += 1;
            if is_token {
                request.num_computed_tokens += tokens;
            }
            if is_progress {
                request.num_tokens_in_flight += tokens;
            } else if is_token {
                request.num_ingest_in_flight += tokens;
            }
        }
        if let (Some(index), Some(request)) = (self.group_index(group), self.requests.get(&id)) {
            request.occupy_group(function, &mut self.groups[index]);
        }
        true
    }

    /// Appends request `id`'s row of `function`, of `tokens` tokens, to the step's batch of `group`
    /// and `function` while it fits a captured bucket with one more call, or to a batch formed for
    /// it. A media row runs on the one rank its batch names (`Batch::check`), so the rows of
    /// several ranks join batches of their own. A batch is formed only while the group's queue
    /// holds it beside its batches in flight and those the step formed for it, and a token function
    /// has one batch per group in a step. False, with every batch as it was, when the row does not
    /// fit or the request's state does not state it.
    fn join_batch(
        &mut self,
        batches: &mut Vec<Batch>,
        id: RequestId,
        group: GroupId,
        function: &str,
        tokens: u32,
    ) -> bool {
        let Some(entry) = self.group(group) else {
            return false;
        };
        let is_token = entry.capacity.is_token_function(function);
        let mut full = false;
        for batch in batches.iter_mut() {
            if batch.group != group || batch.function.as_ref() != function {
                continue;
            }
            if !entry.capacity.holds(batch, function) {
                full = true;
                continue;
            }
            if is_token {
                return self.push_token_rows(batch, id, function, tokens);
            }

            // A media row of another rank than the batch's leaves it as it was.
            let (requests, rows) = (batch.requests.len(), batch.media.len());
            if !self.push_media_row(batch, id, function) {
                return false;
            }
            let rank = |row: Option<&crate::batch::MediaRow>| row.map(|row| row.rank);
            if rank(batch.media.last()) == rank(batch.media.first()) {
                return true;
            }
            batch.requests.truncate(requests);
            batch.media.truncate(rows);
        }

        // A new batch, which both the group's queue and `CoreScheduler`'s active depth must hold.
        let formed = batches.iter().filter(|batch| batch.group == group).count();
        let depth = entry.config.queue_depth.min(self.core.queue_depth());
        let room = (entry.occupancy.in_flight() as usize).saturating_add(formed) < depth;
        if (full && is_token) || !room {
            return false;
        }
        let Some(mut batch) = self.empty_batch(group, function) else {
            return false;
        };
        let pushed = if is_token {
            self.push_token_rows(&mut batch, id, function, tokens)
        } else {
            self.push_media_row(&mut batch, id, function)
        };
        if pushed {
            batches.push(batch);
            self.next_batch += 1;
        }
        pushed
    }

    /// The tokens a call of `function` takes from the step, charged to `budget`; `None` when it does
    /// not fit (SD §3.4, §7.1). A call costs one of the step's calls and:
    ///
    /// - an ingest chunk, what the schedule asked (the chunk limit when it asked nothing), cut to
    ///   the chunk limit and ending on a page boundary short of the prompt's end, then to the
    ///   prompt left and the tokens left, then to the recurrent-state
    ///   checkpoints the request holds, with an image block taken whole or the chunk ending
    ///   before it, at least one token;
    /// - a decode one token, a verification one and the drafts the schedule asked for, at most
    ///   those proposed;
    /// - a media call no token: it runs at a budget of 0.
    fn charge(
        &self,
        request: &Request,
        function: &str,
        asked: u32,
        budget: &mut Budget,
    ) -> Option<u32> {
        if budget.1 == 0 {
            return None;
        }
        let capacity = request
            .groups
            .get(function)
            .and_then(|group| self.group(*group))
            .or_else(|| self.groups.iter().find(|group| group.serves(function)))
            .map(|group| &group.capacity);
        let tokens = if capacity.is_some_and(|c| c.is_ingest(function)) {
            let left = request
                .num_prompt_tokens
                .saturating_sub(request.num_computed_tokens);
            // What the schedule asked, cut to the chunk limit; a chunk that stops short of the
            // prompt's end ends on a page boundary, so a later prefix hit reuses whole pages.
            let chunk = match asked {
                0 => self.budget.chunk,
                asked => asked.min(self.budget.chunk),
            };
            let chunk = aligned(
                request.num_computed_tokens,
                chunk,
                left,
                self.config.block_tokens,
            );
            // A model with a recurrent state ends the chunk where it keeps a checkpoint it
            // holds writable.
            let tokens = kv::fit_chunk(
                request,
                function,
                chunk.min(left).min(budget.0),
                &self.groups,
            );
            request.clip_to_images(tokens).max(1)
        } else if capacity.is_some_and(|c| c.is_verify(function)) {
            let drafts = request.drafts();
            1 + match asked {
                0 => drafts,
                asked => drafts.min(asked - 1),
            }
        } else if capacity.is_some_and(|c| c.is_progress(function)) {
            1
        } else {
            0
        };
        if tokens > budget.0 {
            return None;
        }
        budget.0 -= tokens;
        budget.1 -= 1;
        Some(tokens)
    }

    /// A batch of `function` on `group` with no row yet, under the step's next batch number; `None`
    /// for a function no batch is launched as.
    fn empty_batch(&self, group: GroupId, function: &str) -> Option<Batch> {
        let capacity = &self.group(group)?.capacity;
        if !capacity.serves(function) {
            return None;
        }
        let name: Cow<'static, str> = Cow::Owned(function.to_owned());
        let shape = if capacity.is_ingest(function) {
            Shape::step(name.clone(), StepMode::PREFILL_WRITE, 0, 0)
        } else if capacity.is_progress(function) {
            Shape::step(name.clone(), StepMode::DECODE_GREEDY, 0, 0)
        } else if capacity.is_encoder(function) {
            let bucket_fn = capacity
                .buckets
                .iter()
                .find(|shape| shape.function == function && shape.mode.host)
                .or_else(|| capacity.buckets.iter().find(|shape| shape.mode.host))
                .map_or_else(|| name.clone(), |shape| shape.function.clone());
            Shape::host_tokens(bucket_fn, 0, 0)
        } else {
            return None;
        };
        Some(Batch {
            id: BatchId(self.next_batch),
            group,
            function: name,
            kernels: self.generations.kernels(),
            schedule: self.generations.schedule(),
            revision: self.budget.revision,
            copy_budget: self.budget.copy_budget,
            shape,
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        })
    }

    /// The empty batches of the step (SD §2.1): one for each group with room in its queue,
    /// nothing in flight and no batch among `formed`, whose workers hold copies not yet
    /// finished (`Scheduler::copies`: from its `Copy` until the executor returns its `Finish` or
    /// the scheduler gives it up). Its workers run the copies their copy budget admits with it,
    /// so that a load an admission waits for never waits for other work.
    fn copy_batches(&mut self, formed: &[Batch]) -> Vec<Batch> {
        let copying: HashSet<GroupId> = self.copies.values().map(|&(group, _)| group).collect();
        let mut empty = Vec::new();
        for index in 0..self.groups.len() {
            let group = &self.groups[index];
            let id = group.id();
            let idle = group.occupancy.in_flight() == 0 && queue_open(group);
            if !idle || !copying.contains(&id) || formed.iter().any(|batch| batch.group == id) {
                continue;
            }
            let function = group
                .capacity
                .ingest_function()
                .or_else(|| group.capacity.progress_function())
                .or_else(|| group.capacity.functions.keys().next().map(String::as_str))
                .map(str::to_owned);
            if let Some(batch) = function
                .as_deref()
                .and_then(|function| self.empty_batch(id, function))
            {
                empty.push(batch);
                self.next_batch += 1;
            }
        }
        empty
    }

    /// Asks for the blocks of every running request whose blocks asked for no longer cover its
    /// next call and the low watermark beyond it (SD §3.4, §4.4): one `Allocate` per such class,
    /// for the owner that holds the class, at the class's first position not asked for, with the
    /// blocks that restore the cover. `asked` rises by them, and so does what the region's
    /// `available` has given away this step. An `Allocate` of that owner and class still held is
    /// raised instead (`submit`); a class with one outstanding asks again once it is responded to.
    ///
    /// A class whose regions' `available` does not cover all those blocks asks for the blocks
    /// the next call writes alone, and the low watermark waits for units. One whose regions do
    /// not cover even those is not asked: the request is short there (SD §3.6), and `preempt`
    /// runs for it. A request that waits for a region's units since its last shortage takes no
    /// further victims: it asks again once `available` shows them there, or once nothing given
    /// up is still on its way back to the region. The low watermark and the draft cache take
    /// only the units the regions have free, and the units other requests wait for there are
    /// not: what a shortage made others give up goes to the request that is short, not to
    /// another request's headroom or draft cache, its own draft table's owner's included.
    ///
    /// Every running request is visited, those the step left out for want of blocks included:
    /// one comparison per request and class.
    fn allocate_ahead(&mut self) {
        // The owners and classes with an `Allocate` outstanding, which the buffer pool responds
        // before they ask again.
        let outstanding: HashSet<(OwnerId, u8)> = self
            .outstanding
            .values()
            .filter_map(|(_, request, _)| match *request {
                runtime::Request::Allocate { owner, class, .. } => Some((owner, class)),
                _ => None,
            })
            .collect();

        let running: Vec<RequestId> = self.running.clone();
        self.short.retain(|id, _| running.contains(id));
        for id in running {
            // A request waiting for its transfer names an owner the buffer pool moves.
            let runs = self
                .requests
                .get(&id)
                .is_some_and(|request| request.status == RequestStatus::Running);
            if !runs {
                continue;
            }
            // Waiting for units since its last shortage: it asks again once they show, or once
            // nothing given up is still on its way back, when it is short again.
            if let Some((region, units, awaited)) = self.short.get(&id) {
                if self.kv.available(*region) < *units && self.returning(*region, awaited) {
                    continue;
                }
                self.short.remove(&id);
            }
            let Some(request) = self.requests.get(&id) else {
                continue;
            };
            let Some(owner) = kv::kv_owner(request, &self.groups) else {
                continue;
            };

            for (class, at, count, needed) in kv::ahead(request, &self.kv_step()) {
                if count == 0 || outstanding.contains(&(owner, class)) {
                    continue;
                }
                let Some(regions) = self.class_regions(owner, class) else {
                    continue;
                };
                let each = self.kv.block_units(class, 0).unwrap_or(0);
                // The units of `region` the other short requests wait for.
                let waited = |region: usize| {
                    self.short
                        .iter()
                        .filter(|&(other, &(at, ..))| *other != id && at == region)
                        .map(|(_, &(_, units, _))| units)
                        .fold(0, u32::saturating_add)
                };
                // The region among the class's whose units do not cover `blocks`: of those left
                // free beside what other requests wait for, or, with `waits` false, of all it
                // has available.
                let short = |blocks: u32, waits: bool| {
                    let units = blocks.saturating_mul(each);
                    regions.iter().copied().find(|&region| {
                        let available = self.kv.available(region);
                        let free = if waits {
                            available.saturating_sub(waited(region))
                        } else {
                            available
                        };
                        free < units
                    })
                };
                // Every block asked for, or else those the next call writes. The low watermark
                // and the draft cache take only the units the regions have free and wait for
                // them; a next call whose own blocks are not covered leaves the request short.
                let count = match (short(count, true), short(needed, false)) {
                    (None, _) => count,
                    (Some(_), None) if needed > 0 => needed,
                    (Some(_), Some(region)) => {
                        if let Ok(region) = u8::try_from(region) {
                            self.preempt(id, region);
                        }
                        break;
                    }
                    (Some(_), None) => continue,
                };
                let units = count.saturating_mul(each);

                for &region in &regions {
                    self.kv.take(region, units);
                }
                let allocate = runtime::Request::Allocate {
                    owner,
                    class,
                    at,
                    count,
                    units: 0,
                };
                if let Some(request) = self.requests.get_mut(&id) {
                    kv::count_asked(request, class, at, count);
                }
                self.submit(allocate);
            }
        }
    }

    /// Computes request `id`'s keys and its encoder outputs' keys (SD §4.3) when it has none.
    fn key(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        if request.keys.is_empty() && request.encodings.is_empty() {
            let keys = self.kv.keys_of(request, &self.groups);
            let encodings = self.kv.encodings_of(request);
            if let Some(request) = self.requests.get_mut(&id) {
                request.keys = keys;
                request.encodings = encodings;
            }
        }
    }

    /// Brings the wait of every request of the waiting queue up to `now`, the step whose decision
    /// is `work` (Linux's `update_stats_wait_start` and `update_stats_wait_end`): a request the
    /// work names starts its wait over, as an answer that names a request resets its count of
    /// steps passed over in the core (`evoserve_core::scheduler`); one it leaves out adds the time
    /// since the last step to its wait if it then waited with room ([`Request::wait_start`]), and
    /// waits on with room from now while the scheduler has room to admit it (`admissible`).
    /// A request the scheduler had no room for, by request count or by the positions its groups
    /// hold, adds nothing: its wait is no schedule's fault.
    fn update_stats_wait(&mut self, work: &[package::Work], now: Instant) {
        let named: HashSet<RequestId> = work.iter().map(|entry| entry.request).collect();
        let waiting: Vec<(RequestId, bool)> = self
            .waiting
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status == RequestStatus::Waiting)
            .map(|request| (request.id, self.admissible(request)))
            .collect();

        for (id, admissible) in waiting {
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };
            if named.contains(&id) {
                request.wait_sum = Duration::ZERO;
                request.wait_start = None;
                continue;
            }
            if let Some(start) = request.wait_start {
                let waited = now.saturating_duration_since(start);
                request.wait_sum = request.wait_sum.saturating_add(waited);
            }
            request.wait_start = admissible.then_some(now);
        }
    }

    /// Stall watchdog: when any group has room and a running request ready for a call has gone
    /// past `starvation_timeout` without progress, or a waiting request has waited that long while
    /// the scheduler had room to admit it and the schedule named it in no step
    /// ([`Request::wait_sum`]), fires `Fault::Stalled` so the schedule rolls back (on trial) or is
    /// unregistered to let `evoserve-builtins` `arrival` take over without failing any request.
    fn watch_stall(&mut self, now: Instant) -> bool {
        let timeout = self.config.starvation_timeout;
        let starved_running = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status == RequestStatus::Running)
            .filter(|request| now.saturating_duration_since(request.last_progress) > timeout)
            .map(|request| request.id)
            .min();
        let starved_waiting = if starved_running.is_none() {
            self.waiting
                .iter()
                .filter_map(|id| self.requests.get(id))
                .filter(|request| request.status == RequestStatus::Waiting)
                .filter(|request| {
                    // Its wait up to the last step, and since then while it waits with room.
                    let since = request
                        .wait_start
                        .map_or(Duration::ZERO, |start| now.saturating_duration_since(start));
                    request.wait_sum.saturating_add(since) > timeout
                })
                .map(|request| request.id)
                .min()
        } else {
            None
        };
        let Some(id) = starved_running.or(starved_waiting) else {
            return false;
        };

        self.trace_starved(id, now);
        // A running request that has already reached its generation limit with no calls in flight
        // (e.g. orphaned past its output boundary across an engine migration) can neither receive
        // another completion nor be scheduled by any policy; terminate it with `FinishReason::Error`
        // to release its KV blocks and slot rather than rolling back the schedule forever.
        if starved_running == Some(id) {
            let unschedulable = self
                .requests
                .get(&id)
                .is_some_and(|req| req.idle() && req.reaches_limit(&self.groups));
            if unschedulable {
                let finished = self.finished(id, FinishReason::Error, None);
                self.finish(id, finished);
                return true;
            }
        }
        // Reset progress clocks for every active request so the fallback `arrival` schedule gets a
        // full clean window to make progress on all requests inherited from the faulted schedule
        // (including ones that were nearly at `starvation_timeout`).
        for request in self.requests.values_mut() {
            request.last_progress = now;
            request.wait_sum = Duration::ZERO;
            request.wait_start = None;
        }
        self.schedule_failed(super::types::Fault::Stalled(id));
        true
    }

    /// States why the starvation bound ends running request `id` at `now`, or fails the scheduler
    /// with it: how long it made no progress, the call it waits to make, the blocks it asks for
    /// ahead of it and whether the blocks it holds cover that call, the units of a region it
    /// waits to see since a shortage with the region's `available` and `retiring` words, its
    /// tables' counts, and the event credit its consumer left it; and where the buffer pool
    /// requests of its owners stand (held unwritten, waiting for a release's stamps, or written
    /// and not responded to) beside the scheduler's own counts of each and the first request held,
    /// which every request behind it waits for. What the request's end with
    /// `FinishReason::Error`, or the scheduler's failure, states nothing more of. A request of the
    /// waiting queue is stated by how long it waited with room and unnamed, how long since it
    /// arrived, and the positions it states to the schedule.
    fn trace_starved(&self, id: RequestId, now: Instant) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        if request.queued {
            let since = request
                .wait_start
                .map_or(Duration::ZERO, |start| now.saturating_duration_since(start));
            let waited = request.wait_sum.saturating_add(since);
            tracing::warn!(
                request = id.0,
                waited_ms = waited.as_millis() as u64,
                arrived_ms = now.saturating_duration_since(request.arrival).as_millis() as u64,
                prompt = request.num_prompt_tokens,
                running = self.running.len(),
                admitting = self.admitting(),
                "the starvation bound faults the schedule: it left out a waiting request it had \
                 room to admit"
            );
            return;
        }
        let owners: Vec<OwnerId> = request
            .attachments
            .iter()
            .map(|attached| attached.1)
            .collect();
        let mine =
            |asked: &runtime::Request| owner_of(asked).is_some_and(|owner| owners.contains(&owner));
        let following = self
            .stamping
            .values()
            .flat_map(|(_, _, following)| following);
        let requests = (
            self.held.iter().filter(|asked| mine(asked)).count(),
            following.filter(|asked| mine(asked)).count(),
            self.outstanding
                .values()
                .filter(|(_, asked, _)| mine(asked))
                .count(),
        );
        let owed: usize = self.outstanding.values().map(|&(.., bytes)| bytes).sum();
        let scheduler = (
            self.held.len(),
            self.stamping.len(),
            self.outstanding.len(),
            owed,
        );
        // The first held request's variant and owner: its keys and runs would fill the line.
        let first_held: Option<String> = self.held.first().map(|asked| {
            let variant = format!("{asked:?}");
            let variant = variant
                .split([' ', '{', '('])
                .next()
                .unwrap_or_default()
                .to_owned();
            format!("{variant} of {:?}", owner_of(asked))
        });
        let step = self.kv_step();
        let call = kv::next_call(request, &step);
        let holds = call.map(|(phase, start, end)| {
            // Match `judge_calls`: a verification charges its token plus drafts, beyond which
            // proposals write (`holds_blocks_for`).
            let tokens = if self
                .groups
                .iter()
                .any(|group| group.capacity.is_verify(phase))
            {
                1 + request.drafts()
            } else {
                end.saturating_sub(start)
            };
            kv::holds_blocks_for(request, (phase, tokens), &self.groups, &self.config)
        });
        let short = self.short.get(&id).map(|(region, units, awaited)| {
            let available = self.kv.available(*region);
            let retiring = self.kv.retiring(*region);
            let now = self.given_back(*region);
            let returning = awaited.iter().filter(|request| now.contains(request));
            (*region, *units, available, retiring, returning.count())
        });
        tracing::warn!(
            request = id.0,
            idle_ms = now.saturating_duration_since(request.last_progress).as_millis() as u64,
            computed = request.num_computed_tokens,
            ?call,
            ?holds,
            ahead = ?kv::ahead(request, &step),
            ?short,
            blocks = ?request.blocks,
            event_credit = request.event_credit,
            ?requests,
            ?scheduler,
            ?first_held,
            "the starvation bound ends a running request that made no progress"
        );
    }

    /// Traces the step that ran at `now` ([`STEPS`]), when it asked the policy, ended an
    /// admission or formed a batch: the batches in flight before it, the admissions its
    /// completions ended (`admitted`), where each waiting request stands, the running requests
    /// with prompt left that no batch carries, and each batch `batches` formed with the requests
    /// of its prefill and how long they had waited since they arrived.
    ///
    /// A waiting request is `queued` while no round of its admission was submitted (the step
    /// asked no policy, the queue stopped ahead of it, or the policy did not name it),
    /// `responding` while its round's responses are outstanding, and `next_round` when every response
    /// arrived and it waits for one more round. Called before the step's batches are counted in
    /// flight; reads only.
    pub(super) fn trace_step(&self, now: Instant, admitted: usize, batches: &[Batch]) {
        if !tracing::enabled!(target: STEPS, tracing::Level::DEBUG) {
            return;
        }
        let in_flight: u32 = self
            .groups
            .iter()
            .map(|group| group.occupancy.in_flight())
            .sum();
        let asked = !self.paused && self.groups.iter().any(queue_open);
        if !asked && admitted == 0 && batches.is_empty() {
            return;
        }

        let (mut queued, mut responding, mut next_round) = (0usize, 0usize, 0usize);
        let mut oldest = Duration::ZERO;
        for request in self.waiting.iter().filter_map(|id| self.requests.get(id)) {
            match request.status {
                RequestStatus::Waiting => queued += 1,
                RequestStatus::WaitingForRemoteKvs if request.pending > 0 => responding += 1,
                RequestStatus::WaitingForRemoteKvs => next_round += 1,
                _ => {}
            }
            oldest = oldest.max(now.saturating_duration_since(request.arrival));
        }
        // Running requests whose prompt is not computed and of which no prefill is in flight:
        // left out of every batch of this step.
        let left_out = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status == RequestStatus::Running)
            .filter(|request| request.num_computed_tokens < request.num_prompt_tokens)
            .filter(|request| !request.decodes_resumed_token())
            .filter(|request| {
                !request
                    .ingest_function(&self.groups)
                    .is_some_and(|function| request.in_flight(function) > 0)
            })
            .count();

        // Each batch as `function rows/tokens`; a prefill's requests with their waits in ms.
        let mut formed = Vec::with_capacity(batches.len());
        let mut prefills = Vec::new();
        for batch in batches {
            formed.push(format!(
                "{} {}/{}",
                batch.function, batch.shape.rows, batch.shape.tokens
            ));
            if !batch.shape.is_prefill() {
                continue;
            }
            for id in &batch.requests {
                if let Some(request) = self.requests.get(id) {
                    let waited = now.saturating_duration_since(request.arrival);
                    prefills.push(format!("{}@{:.1}", id.0, waited.as_secs_f64() * 1e3));
                }
            }
        }

        tracing::debug!(
            target: STEPS,
            step = self.step,
            at_us = super::monotonic_nanos(now) / 1_000,
            asked,
            in_flight,
            admitted,
            queued,
            responding,
            next_round,
            oldest_ms = oldest.as_secs_f64() * 1e3,
            running = self.running.len(),
            left_out,
            outstanding = self.outstanding.len(),
            held = self.held.len(),
            batches = formed.join(","),
            prefill = prefills.join(" "),
            "a scheduler step"
        );
    }
}

/// Admission and group assignment (SD §3.5).
impl Scheduler {
    /// Starts or continues the admission of waiting request `id` (SD §3.5). False when it does
    /// not fit: the queue stops here. True when it started a round, when its admission waits for
    /// responds (later requests pass it), when it was rejected, and for an id that names no
    /// request of the waiting queue, which is skipped.
    ///
    /// A request is admitted only while the running requests and the admissions under way are
    /// fewer than `max_running_requests`. It is placed on a group for each phase it runs; one
    /// that would hold more than a region's capacity alone is rejected; a resumed one of which
    /// `cache` expects less than its previous life computed waits for a `List` asked after it
    /// arrived (`awaits_listing`), and one whose need, with the hit `cache` expects, does not fit
    /// what the regions have available beyond what the running requests still need: either is
    /// placed nowhere again and stops the queue. Otherwise one round
    /// starts, which the buffer pool takes in this order: an `Attach` with a new owner for every
    /// group it is placed on, then the pins, loads, clones, restores, prefetches and allocations
    /// of its expected hit (SD §4.4). It waits in `WaitingForRemoteKvs` while other requests are
    /// scheduled.
    fn admit(&mut self, id: RequestId, named: Option<GroupId>) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        // Only a request of the waiting queue is admitted: a transfer also waits in
        // `WaitingForRemoteKvs`, but its request runs, and it ends only by its response.
        if !request.queued {
            return true;
        }
        match request.status {
            RequestStatus::Waiting => {}
            // Responses of its admission are outstanding: later requests pass it.
            RequestStatus::WaitingForRemoteKvs if request.pending > 0 => return true,
            // Every response arrived and positions are still missing: one more round asks for
            // them, or stops the queue.
            RequestStatus::WaitingForRemoteKvs => return self.allocate_admission(id),
            _ => return true,
        }
        if self.running.len().saturating_add(self.admitting()) >= self.config.max_running_requests {
            return false;
        }

        // A group for each phase it runs: the regions its classes take units from follow it.
        if !self.place(id, named) {
            return false;
        }
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        if self.never_fits(request) {
            let kind = RejectionKind::Invalid;
            self.reject_waiting(id, kind, OVER_CAPACITY);
            return true;
        }

        // The keys of its blocks, and the hit `cache` expects of them; the responses decide again,
        // and the buffer pool's `Full` is final.
        self.key(id);
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        let expected = self.kv.expected(request, &self.groups, &self.budget);
        // A resumed request's previous life committed its blocks, through another queue pair
        // when it ran on another epoch, whose commits `cache` learns only from a `Listing`; one
        // that imports a lend reads its prompt from the lend.
        let imports = request
            .generation()
            .is_some_and(|input| input.lend.is_some());
        if !imports && self.awaits_listing(id, expected) {
            self.requeue(id);
            return false;
        }
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        if !self.fits(request, expected) {
            self.requeue(id);
            return false;
        }

        // The admission's span lasts until its last response settles it ([`Scheduler::admitted`]).
        let trace = request.input.trace();
        if trace != 0 {
            span::begin(Stage::Admit, trace);
        }

        // One admission is one submission: the buffer pool takes its requests in this order, so
        // each finds the owner and the positions the ones before it set up. Each owner is the
        // request's attachment to one group, drawn anew at every admission.
        let groups = placed_groups(request);
        for group in groups {
            // The slot the `Attach` takes is not free to the step's later admissions.
            if let Some(slots) = self
                .group(group)
                .map(|group| usize::from(group.layout.slots))
            {
                self.kv.take(slots, 1);
            }
            let owner = self.draw_owner();
            self.owners.insert(owner, id);
            if let Some(request) = self.requests.get_mut(&id) {
                request.attachments.push((group, owner, 0, false));
            }
            self.ask(id, runtime::Request::Attach { owner, group });
        }
        // The round sizes the request's tables and sets the hit it expects, which its responses
        // lower to what they show. A request that imports a lend asks how its pages arrive
        // first, and its round follows the response (`super::handoff`).
        if imports {
            let known = self
                .requests
                .get_mut(&id)
                .and_then(|request| {
                    request.status = RequestStatus::WaitingForRemoteKvs;
                    if request.path.is_none() {
                        request.pending += 1;
                    }
                    request.path
                })
                .is_some();
            if known {
                for ask in self.handoff_requests(id) {
                    self.ask(id, ask);
                }
            } else {
                self.ask_path(id);
            }
        } else {
            for ask in self.admission_requests(id) {
                self.ask(id, ask);
            }
        }

        // Other requests are scheduled meanwhile.
        if let Some(request) = self.requests.get_mut(&id) {
            request.status = RequestStatus::WaitingForRemoteKvs;
            tracing::debug!(
                target: STEPS,
                step = self.step,
                request = id.0,
                pending = request.pending,
                waited_us = request.arrival.elapsed().as_micros(),
                "an admission's first round is submitted"
            );
        }
        true
    }

    /// Every response of the last round of request `id`'s admission arrived and it lacks positions
    /// its first call and the low watermark need: one more round asks for them, against the hit
    /// the responses reported (SD §3.5, §4.4). False when the need does not fit, which stops the
    /// queue. A request that lacks nothing is admitted.
    fn allocate_admission(&mut self, id: RequestId) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        if !self.fits(request, request.num_cached_tokens) {
            return false;
        }

        if kv::settled(request, &self.groups, &self.budget) {
            self.admitted(id);
            return true;
        }
        for ask in self.missing_requests(id) {
            self.ask(id, ask);
        }
        true
    }

    /// Submits `request`, one of request `id`'s admission: its response is one more the admission
    /// call and low watermark.
    fn fits(&self, request: &Request, hit: u32) -> bool {
        let reserve = self.admission_reserve();
        let need = self.units_needed(request, hit);
        need.iter().enumerate().all(|(region, &units)| {
            let available = self.kv.available(region);
            let kept = reserve.get(region).copied().unwrap_or(0);
            units == 0 || available.saturating_sub(kept) >= units
        })
    }

    /// Whether `request` can never fit (SD §3.5, §7.2): in some region, the units its admission
    /// holds when no other request holds any exceed the units the region is declared to hold
    /// (`Kv::declared`). Below that, `fits` holds once the requests ahead of it have
    /// ended, the units they held came back and a resize in progress completed, since its hit is
    /// one its admission holds alone (SD §4.4 "The hit"), so a request this does not refuse is
    /// admitted.
    fn never_fits(&self, request: &Request) -> bool {
        let alone = self.units_alone(request);
        alone
            .iter()
            .enumerate()
            .any(|(region, &units)| units > self.kv.declared(region))
    }

    /// The admissions under way: waiting requests whose first round was submitted.
    pub(super) fn admitting(&self) -> usize {
        self.waiting
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status == RequestStatus::WaitingForRemoteKvs)
            .count()
    }

    /// Places request `id` on a group for every phase it runs (SD §3.5 `place`, §7.3 "Routes"),
    /// in the order of its route: a group it is placed on already; else, for a request placed
    /// nowhere yet, `named`, the group the schedule named it in, when it is a candidate; else the
    /// least loaded candidate. False, with the request's group assignment as it was, when a phase has no
    /// candidate. Each group the request is newly placed on counts it once.
    fn place(&mut self, id: RequestId, named: Option<GroupId>) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let before = request.groups.clone();
        let route = self.route(request);

        for function in route {
            let Some(request) = self.requests.get(&id) else {
                return false;
            };
            let candidates = self.candidates(request, &function);
            let nowhere = request.groups.is_empty();

            // The group the schedule named the request in takes its first call.
            let named = named
                .filter(|_| nowhere)
                .and_then(|named| candidates.iter().position(|group| *group == named));

            let Some(request) = self.requests.get(&id) else {
                return false;
            };
            let Some(group) = self.choose(request, &candidates, named) else {
                self.restore_groups(id, before);
                return false;
            };
            if let Some(request) = self.requests.get_mut(&id) {
                request.groups.insert(function, group);
            }
        }

        // Each group the request is newly placed on counts it once.
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let joined: Vec<usize> = placed_groups(request)
            .into_iter()
            .filter(|group| !before.values().any(|&prior| prior == *group))
            .filter_map(|group| self.group_index(group))
            .collect();
        for index in joined {
            self.groups[index].join();
        }
        true
    }

    /// The functions `request` runs, in the order they are placed (SD §3.5, §7.3 "Routes"): its
    /// ingest step, then its progress step (verification when speculating, else decode), then
    /// the encodings of its images.
    fn route(&self, request: &Request) -> Vec<String> {
        let mut functions = Vec::new();
        if let Some(ingest) = self
            .groups
            .iter()
            .find_map(|group| group.capacity.ingest_function())
        {
            functions.push(ingest.to_owned());
        }
        if let Some(progress) = self
            .groups
            .iter()
            .find_map(|group| group.capacity.verify_function())
            .or_else(|| {
                self.groups
                    .iter()
                    .find_map(|group| group.capacity.progress_function())
            })
        {
            functions.push(progress.to_owned());
        }
        for kind in [ImageEncoder::Vision, ImageEncoder::Latent] {
            if let Some(function) = self
                .groups
                .iter()
                .find_map(|group| group.capacity.encoder_function(kind))
                && request.needed(function, &self.groups) > 0
            {
                functions.push(function.to_owned());
            }
        }
        functions
    }

    /// Restores request `id`'s group assignment to `before`; no group counted it yet.
    fn restore_groups(&mut self, id: RequestId, before: BTreeMap<String, GroupId>) {
        if let Some(request) = self.requests.get_mut(&id) {
            request.groups = before;
        }
    }

    /// A new owner: the scheduler's data-parallel rank in its top 16 bits, the counter below, so
    /// that the schedulers of one session never draw the same owner (SD §4.1).
    fn draw_owner(&mut self) -> OwnerId {
        let owner = OwnerId(self.next_owner);
        self.next_owner += 1;
        owner
    }

    /// Ends each of `rejected`, the waiting requests the schedule's `reject` named and the
    /// interface allowed (`package::rejects_checked`), with `RejectionKind::Rejected`: exactly
    /// these, each of which holds nothing and leaves at once.
    pub(super) fn reject_named(&mut self, rejected: &[RequestId]) {
        for &id in rejected {
            self.reject_waiting(id, RejectionKind::Rejected, REJECTED);
        }
    }

    /// Rejects waiting request `id` with `kind` and `message`, when it waits and has not started
    /// its admission; any other id is skipped. It holds nothing and leaves at once.
    fn reject_waiting(&mut self, id: RequestId, kind: RejectionKind, message: &str) {
        let waits = self
            .requests
            .get(&id)
            .is_some_and(|request| request.queued && request.status == RequestStatus::Waiting);
        if waits {
            let message = message.to_owned();
            self.finish(id, Event::Rejected { kind, message });
        }
    }
}

/// The groups `request` is placed on, each once.
fn placed_groups(request: &Request) -> Vec<GroupId> {
    let mut groups = Vec::new();
    for &group in request.groups.values() {
        if !groups.contains(&group) {
            groups.push(group);
        }
    }
    groups
}

/// The tokens of a prompt chunk that starts at `start` and asks `chunk` of the `left` tokens of
/// the prompt: all of them when it reaches the prompt's end, and otherwise ending at the last page
/// boundary (pages of `page` tokens) at or before `start + chunk`; the whole chunk when no
/// boundary lies within it.
fn aligned(start: u32, chunk: u32, left: u32, page: u32) -> u32 {
    if chunk >= left || page <= 1 {
        return chunk;
    }
    let end = start.saturating_add(chunk);
    let boundary = end / page * page;
    match boundary > start {
        true => boundary - start,
        false => chunk,
    }
}

/// Whether `group` takes another batch: fewer of its batches are in flight than its depth.
pub(super) fn queue_open(group: &WorkerGroup) -> bool {
    (group.occupancy.in_flight() as usize) < group.config.queue_depth
}

/// Returns a call's tokens and the call to the step's budgets.
fn refund(budget: &mut Budget, tokens: u32) {
    budget.0 = budget.0.saturating_add(tokens);
    budget.1 = budget.1.saturating_add(1);
}

/// Group assignment (SD §3.5 `place`, §7.3 "Routes"). The caller places a request's phases in the order
/// of its route (a video request's denoiser first, then its feeders, decoders, encoders and
/// muxer), so that the stages that follow the denoiser land beside it and the video encoder
/// beside the decoder; it records each choice in `groups` and calls
/// [`WorkerGroup::join`] once per group the request is newly placed on.
impl Scheduler {
    /// The groups that can run `function` of `request`, in the order they are configured: those
    /// that serve it ([`WorkerGroup::serves`]), and that the request is placed on already or whose
    /// slot region has a free slot.
    pub(super) fn candidates(&self, request: &Request, function: &str) -> Vec<GroupId> {
        self.groups
            .iter()
            .filter(|group| group.serves(function))
            .filter(|group| {
                request.groups.values().any(|&placed| placed == group.id())
                    || self.free_slots(group) > 0
            })
            .map(|group| group.id())
            .collect()
    }

    /// The group, among `candidates` (as [`Scheduler::candidates`] lists them), that a function of
    /// `request` is placed on: a candidate the request is placed on already, the first configured
    /// when it is placed on several; else, for a request placed nowhere yet, the policy's choice
    /// `named`, an index into `candidates` (one that is not is passed over); else the candidate
    /// with the fewest placed requests, then the most free slots, then the first configured.
    /// `None` when there is no candidate.
    pub(super) fn choose(
        &self,
        request: &Request,
        candidates: &[GroupId],
        named: Option<usize>,
    ) -> Option<GroupId> {
        let held = request
            .groups
            .values()
            .filter_map(|id| candidates.iter().position(|candidate| candidate == id))
            .min();
        if let Some(&held) = held.and_then(|index| candidates.get(index)) {
            return Some(held);
        }

        let nowhere = request.groups.is_empty();
        if nowhere && let Some(&named) = named.and_then(|index| candidates.get(index)) {
            return Some(named);
        }

        // `min_by_key` keeps the first of equal keys: the first configured.
        candidates.iter().copied().min_by_key(|id| {
            self.group(*id).map_or((u32::MAX, Reverse(0)), |group| {
                (group.occupancy.requests(), Reverse(self.free_slots(group)))
            })
        })
    }

    /// The free slots of `group`: the units its slot region has available, one per slot row.
    fn free_slots(&self, group: &WorkerGroup) -> u32 {
        self.kv.available(usize::from(group.layout.slots))
    }
}

/// A request's checks at its arrival (SD §3.2, §7.2).
impl Scheduler {
    /// Checks a request against the deployment before it is queued (SD §3.2); the message
    /// rejects it as `Invalid`. A video request is `validate_video`'s. A token request is refused,
    /// with the message of the first rule it breaks (`S/admission.rs:200-291`), when:
    ///
    /// - no group holds a KV cache;
    /// - it fails its own validation (`GenerationRequest::validate`);
    /// - an encoder input of its images states no exact KV length: the prefill that writes the
    ///   block states its rows;
    /// - its prompt and its vision blocks, which one prefill writes whole, exceed the step's
    ///   token budget;
    /// - its largest vision block's features exceed what one encoding holds;
    /// - the groups do not serve a feature it needs;
    /// - it needs more than the deployment's generation limits allow
    ///   (`GenerationRequest::validate_resources`).
    pub(super) fn validate(&self, input: &proto::request::Request) -> Result<(), String> {
        let proto::request::Request::Generation(request) = input;

        if !self
            .groups
            .iter()
            .any(|group| group.capacity.kv_cache.is_some())
        {
            return Err("generation request requires worker KV resources".to_owned());
        }
        if let Err(error) = request.validate() {
            return Err(format!("invalid generation request: {error:?}"));
        }
        let encoders = || {
            request
                .multimodal_inputs
                .images
                .iter()
                .flat_map(|image| &image.encoders)
        };
        if encoders().any(|input| input.num_cache_tokens.is_none()) {
            return Err(
                "an input image's encoder states no exact KV length, which the prefill that \
                 writes its block states"
                    .to_owned(),
            );
        }

        // A prefill writes every vision block it reaches whole together with the prompt around
        // it, so the whole context must fit one step's token budget.
        let vision = || {
            encoders()
                .filter(|input| input.encoder == ImageEncoder::Vision)
                .filter_map(|input| input.num_cache_tokens)
        };
        let blocks: usize = vision().map(|tokens| tokens as usize).sum();
        let context = request.prompt_token_ids.len().saturating_add(blocks);
        let budget = self.config.max_num_batched_tokens;
        if blocks > 0 && context > budget {
            return Err(format!(
                "a {context}-token context, whose {blocks} tokens of input image vision block \
                 are written whole by one context prefill, exceeds the {budget}-token step budget"
            ));
        }

        // A vision block's features are one encoder output, which one encoding holds whole.
        let feature_bytes = self
            .groups
            .iter()
            .filter(|group| {
                group
                    .capacity
                    .encoder_function(ImageEncoder::Vision)
                    .is_some()
            })
            .map(|group| u64::from(group.capacity.feature_bytes))
            .max()
            .filter(|&bytes| bytes > 0);
        if let Some(feature_bytes) = feature_bytes {
            let largest = vision().max().unwrap_or(0);
            let bytes = u64::from(largest).saturating_mul(feature_bytes);
            let held = self.limits.max_vision_feature_bytes;
            if bytes > held {
                return Err(format!(
                    "an input image's vision block of {largest} tokens takes {bytes} bytes of \
                     features, beyond the {held} bytes one encoding holds"
                ));
            }
        }

        if let Err(feature) = self.limits.covers(request.required_features()) {
            return Err(format!(
                "generation request requires worker feature `{feature}`, but the worker does \
                 not support it"
            ));
        }
        request
            .validate_resources(&self.limits)
            .map_err(|error| format!("invalid generation resource requirements: {error}"))
    }
}

#[cfg(test)]
mod tests;

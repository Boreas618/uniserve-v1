//! A scheduler's step (`specs/scheduler-design.md` §3.4 to §3.6): assembling the batches that
//! fit now ([`Scheduler::schedule`]), cross-process video product replication ([`Scheduler::cross`]),
//! admission and placement of waiting requests, lookahead block allocation, preemption, and
//! starvation.
//!
//! The step is vLLM's `schedule()`: the schedule names the step's work in its order, and the
//! running requests are visited first, then the waiting queue. Everything the schedule decides is
//! checked where it is used: `charge` is the one place a decision meets the limits and the step's
//! budgets, and an id in the wrong state is skipped. Nothing here waits for the buffer pool.
//!
//! Regions are named here, as in every per-region field of [`Scheduler`], by their index into the
//! session's regions.

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::batch::{Batch, BatchId, Columns, Extent, Phase, Shape};
use proto::request::{Event, FinishReason, MigrationCause, RejectionKind, RequestId};
use service::span::{self, Stage};
use storage::runtime::{self, GroupId, OwnerId};
use uniserve::schedule::{BlockId, Victim};

use super::group::variants;
use super::kv;
use super::lifecycle::migratable;
use super::package;
use super::queue::owner_of;
use super::{Error, Request, RequestStatus, STEPS, Scheduler, WorkerGroup};

/// The rejection of a waiting request whose least need exceeds the whole cache (SD §7.2).
const OVER_CAPACITY: &str = "request exceeds total KV capacity";

/// The phases an empty batch is formed for, in the order they are preferred: the runner of the
/// phase issues the group's queued copies, and the token and denoising runners hold the memory
/// that the copies of `Load`, `Clone`, `Store`, `Save` and `Restore` read and write.
const COPY_PHASES: [Phase; 4] = [Phase::Prefill, Phase::Decode, Phase::Verify, Phase::Denoise];

/// A step's budgets: the tokens and the calls still to be charged.
type Budget = (u32, usize);

/// The step, batch formation, lookahead allocations, and video crossings (SD §3.4, §4.1).
impl Scheduler {
    /// Assembles the batches that fit now (SD §3.4, vLLM `Scheduler.schedule`): at most one per
    /// group and phase (per rank for a media phase whose rows name one), no more for a group than
    /// its queue holds beside its batches in flight, each sealed with its number, generation and
    /// shape.
    pub(crate) fn schedule(&mut self) -> Vec<Batch> {
        // The crossings whose products their writers' calls wrote are asked whatever the step
        // forms: no batch waits for them, and the calls that read them wait for their responses.
        self.cross();

        // No group has room in its queue: nothing can be formed, and the schedule is not asked.
        if self.groups.iter().all(|group| !group.has_queue_room()) {
            return Vec::new();
        }
        let started = Instant::now();
        self.fail_starved(started);
        if self.stopped {
            return Vec::new();
        }

        // The schedule decides who computes, on which group, and how much; everything below
        // enforces the limits.
        let called = span::now();
        let work = match self.pick() {
            Ok(work) => work,
            Err(fault) => {
                self.schedule_failed(fault);
                return Vec::new();
            }
        };
        let dispatched = span::now();
        let mut budget = (self.budget.tokens, self.budget.calls);
        let mut batches: Vec<Batch> = Vec::new();

        // 1. Running requests first, in the schedule's order; waiting requests follow.
        let mut admissions = Vec::new();
        for entry in &work {
            if self.is_running(entry.request) {
                self.compute(entry.request, entry.tokens, &mut budget, &mut batches);
            } else {
                admissions.push((entry.request, self.groups[entry.group].id()));
            }
        }

        // Blocks ahead of the running requests, held ahead of the step's admissions (SD §4.4).
        self.allocate_ahead();
        // Device pages no request holds go to the host KV cache, least recently used first.
        if !self.closing {
            let pages = self.kv.unhosted();
            self.offload(&pages);
        }

        // 2. Waiting requests named by the schedule, unless draining with a deadline.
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
            // Resumed requests are tried before every request that starts (SD §3.2, §7.2).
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
        let empty = self.copy_batches(&sealed);
        sealed.extend(empty);
        self.record_batches(&sealed, (called, dispatched));
        sealed
    }

    /// Asks for each crossing of a running video request whose product its writer's call wrote
    /// and which is not asked yet ([`Request::written`]), once per pass of the loop (SD §4.1).
    pub(super) fn cross(&mut self) {
        let mut asks = Vec::new();
        for id in &self.running {
            let Some(request) = self.requests.get(id) else {
                continue;
            };
            if request.status() != RequestStatus::Running || self.short.contains_key(id) {
                continue;
            }
            for (index, at, group, from) in request.due_crossings(&self.groups) {
                let Some(&(phase, kind)) = request.declared(&self.groups).get(at as usize) else {
                    continue;
                };
                let (Some(owner), Some(class)) = (
                    request.owner_on(phase),
                    self.kv.product_class(kind, &self.groups),
                ) else {
                    continue;
                };
                let replicate = runtime::Request::Replicate {
                    owner,
                    class,
                    at,
                    from,
                    group,
                    after: Vec::new(),
                };
                asks.push((*id, index, replicate));
            }
        }

        for (id, index, replicate) in asks {
            // The runs it takes are not available to the step's later requests.
            for (region, units) in self.taken(&replicate) {
                self.kv.take(region, units);
            }
            if let Some(row) = self.requests.get_mut(&id) {
                row.mark_crossing_asked(index);
            }
            self.submit(replicate);
        }
    }

    /// Request `id`, which runs, computes in this step what the schedule gave it, `asked` tokens.
    fn compute(
        &mut self,
        id: RequestId,
        asked: u32,
        budget: &mut Budget,
        batches: &mut Vec<Batch>,
    ) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        if request.is_video() {
            let phases: Vec<Phase> = request.ready_phases(&self.groups).collect();
            for phase in phases {
                self.schedule_call(id, phase, 0, budget, batches);
            }
            return;
        }
        let Some(phase) = request.ready_phases(&self.groups).next() else {
            return;
        };
        let refills = request.ready(Phase::Refill, &self.groups)
            && refill_writable(request, &self.groups, budget.0);
        if refills {
            self.schedule_call(id, Phase::Refill, 0, budget, batches);
        } else {
            self.schedule_call(id, phase, asked, budget, batches);
        }
    }

    /// Why the schedule may not name waiting request `id` first in `group` (by its id): the
    /// group serves none of the request's first call.
    fn unserved(&self, id: RequestId, group: GroupId) -> Option<package::Fault> {
        let request = self.requests.get(&id)?;
        let first = self.route(request).into_iter().next()?;
        let serves = self.group(group).is_some_and(|entry| entry.serves(first));
        (!serves).then(|| {
            package::Fault::Illegal(format!(
                "request {} first in group {}, which serves no {first} call",
                id.0, group.0
            ))
        })
    }

    /// Records the spans of the step's batches `formed`.
    fn record_batches(&self, formed: &[Batch], (called, dispatched): (u64, u64)) {
        let sealed = span::now();
        for batch in formed {
            let id = batch.id.0;
            span::interval(Stage::Schedule, id, called, dispatched);
            for request in &batch.requests {
                let trace = self.requests.get(request).map_or(0, Request::trace);
                if trace != 0 {
                    span::member(trace, id);
                }
            }
            span::interval(Stage::Batch, id, dispatched, sealed);
        }
    }

    /// One call of `phase` of request `id` joins the batch of its group and phase in `batches`,
    /// formed when the step has none yet (SD §3.4). True when it joined.
    fn schedule_call(
        &mut self,
        id: RequestId,
        phase: Phase,
        asked: u32,
        budget: &mut Budget,
        batches: &mut Vec<Batch>,
    ) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let Some(group) = request.placement_of(phase) else {
            return false;
        };

        // The request's own state says whether it has such a call, and the consumer's window
        // whether its output fits.
        if !request.ready(phase, &self.groups) || !request.has_event_room(phase) {
            return false;
        }

        // The group has room in its queue and in the stage that serves the phase; one call per
        // request and phase in a step.
        let Some(entry) = self.group(group) else {
            return false;
        };
        let taken = batches
            .iter()
            .any(|batch| batch.phase == phase && batch.requests.contains(&id));
        if !entry.has_queue_room()
            || !entry.has_room(phase, request.holds_stage(phase, entry))
            || taken
        {
            return false;
        }

        // The one place a schedule's decision meets the limits and the step's budgets.
        let Some(tokens) = self.charge(request, phase, asked, budget) else {
            return false;
        };

        // What the call writes lies within the blocks the request holds and can write; beyond
        // them, its `Allocate` is outstanding and nothing waits for it.
        if is_token(phase)
            && !kv::holds_blocks_for(request, (phase, tokens), &self.groups, &self.config)
        {
            refund(budget, tokens);
            self.count_without_blocks();
            return false;
        }

        // The request's row, in the step's batch of its group and phase.
        if !self.join_batch(batches, id, group, phase, tokens) {
            refund(budget, tokens);
            return false;
        }

        // Advance when scheduled; `update` corrects only what a verification rejected.
        if let Some(request) = self.requests.get_mut(&id) {
            request.record_scheduled_call(phase, tokens);
        }
        if let (Some(index), Some(request)) = (self.group_index(group), self.requests.get(&id)) {
            self.groups[index].occupy(phase, request.in_flight(phase));
        }
        true
    }

    /// Appends request `id`'s row of `phase`, of `tokens` tokens, to the step's batch of `group`
    /// and `phase` while it fits a captured bucket with one more call, or to a batch formed for
    /// it.
    fn join_batch(
        &mut self,
        batches: &mut Vec<Batch>,
        id: RequestId,
        group: GroupId,
        phase: Phase,
        tokens: u32,
    ) -> bool {
        let Some(entry) = self.group(group) else {
            return false;
        };
        let mut full = false;
        for batch in batches.iter_mut() {
            if batch.group != group || batch.phase != phase {
                continue;
            }
            if !entry.holds_batch(batch, phase) {
                full = true;
                continue;
            }
            if is_token(phase) {
                return self.push_token_rows(batch, id, phase, tokens);
            }

            // A media row of another rank than the batch's leaves it as it was.
            let (requests, rows) = (batch.requests.len(), batch.media.len());
            if !self.push_media_row(batch, id, phase) {
                return false;
            }
            let rank = |row: Option<&crate::batch::MediaRow>| row.map(|row| row.rank);
            if rank(batch.media.last()) == rank(batch.media.first()) {
                return true;
            }
            batch.requests.truncate(requests);
            batch.media.truncate(rows);
        }

        // A new batch, which the group's queue must hold.
        let formed = batches.iter().filter(|batch| batch.group == group).count();
        if (full && is_token(phase)) || !entry.can_queue(formed) {
            return false;
        }
        let Some(mut batch) = self.empty_batch(group, phase) else {
            return false;
        };
        let pushed = if is_token(phase) {
            self.push_token_rows(&mut batch, id, phase, tokens)
        } else {
            self.push_media_row(&mut batch, id, phase)
        };
        if pushed {
            batches.push(batch);
            self.next_batch += 1;
        }
        pushed
    }

    /// The tokens a call of `phase` takes from the step, charged to `budget`; `None` when it does
    /// not fit (SD §3.4, §7.1).
    fn charge(
        &self,
        request: &Request,
        phase: Phase,
        asked: u32,
        budget: &mut Budget,
    ) -> Option<u32> {
        if budget.1 == 0 {
            return None;
        }
        let group = request
            .placement_of(phase)
            .and_then(|group| self.group(group));

        let tokens = match phase {
            Phase::Prefill => {
                let left = request
                    .num_prompt_tokens()
                    .saturating_sub(request.num_computed_tokens());
                // What the schedule asked, cut to the chunk limit; a chunk that stops short of the
                // prompt's end ends on a page boundary, so a later prefix hit reuses whole pages.
                let chunk = match asked {
                    0 => self.budget.chunk,
                    asked => asked.min(self.budget.chunk),
                };
                let chunk = aligned(
                    request.num_computed_tokens(),
                    chunk,
                    left,
                    self.config.block_tokens,
                );
                // A model with a recurrent state ends the chunk where it keeps a checkpoint it
                // holds writable.
                let tokens =
                    kv::fit_chunk(request, phase, chunk.min(left).min(budget.0), &self.groups);
                request.clip_to_images(tokens).max(1)
            }
            Phase::Refill => {
                let state =
                    kv::state_shape(request, &self.groups).map(|(class, block, _)| (class, block));
                // The rows of a refill start where the draft cache ends; a gap that restarts the
                // draft cache from a checkpoint it no longer holds is not one chunk.
                if request.refill_start(state) != request.num_draft_tokens() {
                    return None;
                }
                let chunk = request.refill_chunk(budget.0, state);
                match kv::fit_chunk(request, phase, chunk, &self.groups) {
                    0 => return None,
                    tokens => tokens,
                }
            }
            Phase::Decode => 1,
            // The token and the drafts the schedule asked to verify, at most those proposed.
            Phase::Verify => {
                let eos = group.map_or(&[][..], WorkerGroup::eos_token_ids);
                let drafts = request.drafts(eos);
                1 + match asked {
                    0 => drafts,
                    asked => drafts.min(asked - 1),
                }
            }
            _ => 0,
        };
        if tokens > budget.0 {
            return None;
        }
        budget.0 -= tokens;
        budget.1 -= 1;
        Some(tokens)
    }

    /// A batch of `phase` on `group` with no row yet, under the step's next batch number; `None`
    /// for a phase no batch is launched as.
    fn empty_batch(&self, group: GroupId, phase: Phase) -> Option<Batch> {
        let variant = variants(phase).first().copied()?;
        Some(Batch {
            id: BatchId(self.next_batch),
            group,
            phase,
            kernels: self.generations.kernels(),
            schedule: self.generations.schedule(),
            revision: self.budget.revision,
            copy_budget: self.budget.copy_budget,
            shape: Shape {
                rows: 0,
                tokens: 0,
                variant,
                extent: Extent::None,
            },
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        })
    }

    /// The empty batches of the step (SD §2.1): one for each idle group with room in its queue,
    /// no batch among `formed`, and unfinished copies held by its workers.
    fn copy_batches(&mut self, formed: &[Batch]) -> Vec<Batch> {
        let copying: HashSet<GroupId> = self.copies.values().map(|&(group, _)| group).collect();
        let mut empty = Vec::new();
        for index in 0..self.groups.len() {
            let group = &self.groups[index];
            let id = group.id();
            let idle = group.in_flight() == 0 && group.has_queue_room();
            if !idle || !copying.contains(&id) || formed.iter().any(|batch| batch.group == id) {
                continue;
            }
            let preferred = COPY_PHASES.into_iter().find(|phase| group.serves(*phase));
            let phase = preferred.or_else(|| Phase::ALL.into_iter().find(|p| group.serves(*p)));
            if let Some(batch) = phase.and_then(|phase| self.empty_batch(id, phase)) {
                empty.push(batch);
                self.next_batch += 1;
            }
        }
        empty
    }

    /// Asks for the blocks of every running request whose blocks asked for no longer cover its
    /// next call and the low watermark beyond it (SD §3.4, §4.4).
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
                .is_some_and(|request| request.status() == RequestStatus::Running);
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
            let Some(owner) = kv::kv_owner(request) else {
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
        if !request.has_keys_or_encodings() {
            let keys = self.kv.keys_of(request, &self.groups);
            let encodings = self.kv.encodings_of(request);
            if let Some(request) = self.requests.get_mut(&id) {
                request.install_keys(keys, encodings);
            }
        }
    }

    /// Ends the first running request, by id, that made no progress within the starvation bound
    /// (SD §3.6, §7.2).
    fn fail_starved(&mut self, now: Instant) {
        let timeout = self.config.starvation_timeout;
        let starved = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status() == RequestStatus::Running)
            .filter(|request| now.saturating_duration_since(request.last_progress()) > timeout)
            .map(Request::id)
            .min();
        let Some(id) = starved else {
            return;
        };

        self.trace_starved(id, now);
        if self.running.len() > 1 || !self.waiting.is_empty() {
            let terminal = self.finished(id, FinishReason::Error, None);
            self.finish(id, terminal);
        } else {
            self.fail(Error::Executor(format!(
                "no batch formed for {} running request(s) at step {}",
                self.running.len(),
                self.step
            )));
        }
    }

    /// States why the starvation bound ends running request `id` at `now`, or fails the scheduler.
    fn trace_starved(&self, id: RequestId, now: Instant) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let owners = request.attached_owners();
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
            let call = (phase, end.saturating_sub(start));
            kv::holds_blocks_for(request, call, &self.groups, &self.config)
        });
        let short = self.short.get(&id).map(|(region, units, awaited)| {
            let available = self.kv.available(*region);
            let retiring = self.kv.retiring(*region);
            let now = self.given_back(*region);
            let returning = awaited.iter().filter(|request| now.contains(request));
            (*region, *units, available, retiring, returning.count())
        });
        let blocks = request.snapshot_blocks();
        tracing::warn!(
            request = id.0,
            idle_ms = now.saturating_duration_since(request.last_progress()).as_millis() as u64,
            computed = request.num_computed_tokens(),
            drafts = request.num_draft_tokens(),
            ?call,
            ?holds,
            ahead = ?kv::ahead(request, &step),
            ?short,
            ?blocks,
            event_credit = request.event_credit(),
            ?requests,
            ?scheduler,
            ?first_held,
            "the starvation bound ends a running request that made no progress"
        );
    }

    /// Traces the step that ran at `now` ([`STEPS`]).
    pub(super) fn trace_step(&self, now: Instant, admitted: usize, batches: &[Batch]) {
        if !tracing::enabled!(target: STEPS, tracing::Level::DEBUG) {
            return;
        }
        let in_flight: u32 = self.groups.iter().map(WorkerGroup::in_flight).sum();
        let asked = !self.paused && self.groups.iter().any(WorkerGroup::has_queue_room);
        if !asked && admitted == 0 && batches.is_empty() {
            return;
        }

        let (mut queued, mut responding, mut next_round) = (0usize, 0usize, 0usize);
        let mut oldest = Duration::ZERO;
        for request in self.waiting.iter().filter_map(|id| self.requests.get(id)) {
            match request.status() {
                RequestStatus::Waiting => queued += 1,
                RequestStatus::WaitingForRemoteKvs if request.pending() > 0 => responding += 1,
                RequestStatus::WaitingForRemoteKvs => next_round += 1,
                _ => {}
            }
            oldest = oldest.max(now.saturating_duration_since(request.arrival()));
        }
        let left_out = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status() == RequestStatus::Running)
            .filter(|request| request.num_computed_tokens() < request.num_prompt_tokens())
            .filter(|request| request.in_flight(Phase::Prefill) == 0)
            .count();

        let mut formed = Vec::with_capacity(batches.len());
        let mut prefills = Vec::new();
        for batch in batches {
            formed.push(format!(
                "{:?} {}/{}",
                batch.phase, batch.shape.rows, batch.shape.tokens
            ));
            if batch.phase != Phase::Prefill {
                continue;
            }
            for id in &batch.requests {
                if let Some(request) = self.requests.get(id) {
                    let waited = now.saturating_duration_since(request.arrival());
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

/// Admission and placement (SD §3.5).
impl Scheduler {
    /// Starts or continues the admission of waiting request `id` (SD §3.5).
    fn admit(&mut self, id: RequestId, named: Option<GroupId>) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        // Only a request of the waiting queue is admitted: a transfer also waits in
        // `WaitingForRemoteKvs`, but its request runs.
        if !request.is_queued() {
            return true;
        }
        match request.status() {
            RequestStatus::Waiting => {}
            // Responses of its admission are outstanding: later requests pass it.
            RequestStatus::WaitingForRemoteKvs if request.pending() > 0 => return true,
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

        // The keys of its blocks, and the hit `cache` expects of them.
        self.key(id);
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        let expected = self.kv.expected(request, &self.groups, &self.budget);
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

        let trace = request.trace();
        if trace != 0 {
            span::begin(Stage::Admit, trace);
        }

        let groups = request.placed_groups();
        for group in groups {
            // The slot the `Attach` takes is not free to the step's later admissions.
            if let Some(slots) = self.group(group).map(WorkerGroup::slot_region) {
                self.kv.take(slots, 1);
            }
            let owner = self.draw_owner();
            self.owners.insert(owner, id);
            if let Some(request) = self.requests.get_mut(&id) {
                request.attach_group(group, owner);
            }
            self.ask(id, runtime::Request::Attach { owner, group });
        }
        if imports {
            let known = self
                .requests
                .get_mut(&id)
                .and_then(Request::begin_handoff_admission)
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
            request.begin_admission();
            tracing::debug!(
                target: STEPS,
                step = self.step,
                request = id.0,
                pending = request.pending(),
                waited_us = request.arrival().elapsed().as_micros(),
                "an admission's first round is submitted"
            );
        }
        true
    }

    /// Every response of the last round of request `id`'s admission arrived and it lacks positions
    /// its first call and the low watermark need: one more round asks for them.
    fn allocate_admission(&mut self, id: RequestId) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return true;
        };
        if !self.fits(request, request.num_cached_tokens()) {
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

    /// Whether `request`'s need fits what the regions have available now (SD §3.5, §7.2).
    fn fits(&self, request: &Request, hit: u32) -> bool {
        let reserve = self.admission_reserve();
        let need = self.units_needed(request, hit);
        need.iter().enumerate().all(|(region, &units)| {
            let available = self.kv.available(region);
            let kept = reserve.get(region).copied().unwrap_or(0);
            units == 0 || available.saturating_sub(kept) >= units
        })
    }

    /// Whether `request` can never fit (SD §3.5, §7.2).
    fn never_fits(&self, request: &Request) -> bool {
        let alone = self.units_alone(request);
        alone
            .iter()
            .enumerate()
            .any(|(region, &units)| units > self.kv.declared(region))
    }

    /// The admissions under way: waiting requests whose first round was submitted.
    fn admitting(&self) -> usize {
        self.waiting
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| request.status() == RequestStatus::WaitingForRemoteKvs)
            .count()
    }

    /// Places request `id` on a group for every phase it runs (SD §3.5 `place`, §7.3 "Routes").
    fn place(&mut self, id: RequestId, named: Option<GroupId>) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let before = request.snapshot_placement();
        let route = self.route(request);

        for phase in route {
            let Some(request) = self.requests.get(&id) else {
                return false;
            };
            let candidates = self.candidates(request, phase);
            let nowhere = request.is_unplaced();

            // The group the schedule named the request in takes its first call.
            let named = named
                .filter(|_| nowhere)
                .and_then(|named| candidates.iter().position(|group| *group == named));

            let Some(request) = self.requests.get(&id) else {
                return false;
            };
            let Some(group) = self.choose(request, &candidates, named) else {
                self.restore_placement(id, &before);
                return false;
            };
            if let Some(request) = self.requests.get_mut(&id) {
                request.assign_phase(phase, group);
            }
        }

        // Each group the request is newly placed on counts it once.
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let joined: Vec<usize> = request
            .placed_groups()
            .into_iter()
            .filter(|group| !before.contains(&Some(*group)))
            .filter_map(|group| self.group_index(group))
            .collect();
        for index in joined {
            self.groups[index].join();
        }
        true
    }

    /// The phases `request` runs, in the order they are placed (SD §3.5, §7.3 "Routes").
    fn route(&self, request: &Request) -> Vec<Phase> {
        if request.is_video() {
            let rank = |phase: Phase| match phase {
                Phase::Denoise => 0,
                Phase::VideoDecode | Phase::AudioDecode => 2,
                Phase::VideoEncode | Phase::AudioEncode | Phase::Mux => 3,
                _ => 1,
            };
            let mut phases: Vec<Phase> = Phase::ALL
                .into_iter()
                .filter(|phase| request.needed(*phase, &self.groups) > 0)
                .collect();
            phases.sort_by_key(|phase| rank(*phase));
            return phases;
        }

        let serves = |phase: Phase| self.groups.iter().any(|group| group.serves(phase));
        let speculates = serves(Phase::Verify);
        let mut phases = vec![Phase::Prefill];
        phases.push(if speculates {
            Phase::Verify
        } else {
            Phase::Decode
        });
        if speculates && serves(Phase::Refill) {
            phases.push(Phase::Refill);
        }
        for phase in [Phase::VisionEncode, Phase::LatentEncode] {
            if request.needed(phase, &self.groups) > 0 {
                phases.push(phase);
            }
        }
        phases
    }

    /// Restores request `id`'s placement to `before`; no group counted it yet.
    fn restore_placement(&mut self, id: RequestId, before: &[Option<GroupId>; Phase::COUNT]) {
        if let Some(request) = self.requests.get_mut(&id) {
            request.restore_placement(before);
        }
    }

    /// A new owner: the scheduler's data-parallel rank in its top 16 bits, the counter below.
    fn draw_owner(&mut self) -> OwnerId {
        let owner = OwnerId(self.next_owner);
        self.next_owner += 1;
        owner
    }

    /// Rejects waiting request `id` with `kind` and `message`, when it waits and has not started
    /// its admission; any other id is skipped.
    fn reject_waiting(&mut self, id: RequestId, kind: RejectionKind, message: &str) {
        let waits = self.requests.get(&id).is_some_and(|request| {
            request.is_queued() && request.status() == RequestStatus::Waiting
        });
        if waits {
            let message = message.to_owned();
            self.finish(id, Event::Rejected { kind, message });
        }
    }
}

/// Preemption (SD §3.6).
impl Scheduler {
    /// Makes room in region `region` (its number) for the admission of request `id` after `Full`.
    pub(super) fn make_room(&mut self, id: RequestId, region: u8) {
        let Some(index) = self.kv.region_index(region) else {
            return;
        };
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let need = self
            .units_needed(request, 0)
            .get(index)
            .copied()
            .unwrap_or(0);
        if need == 0 {
            return;
        }
        let blocks = self.kv.blocks(index, need);
        if blocks.is_empty() {
            return;
        }

        let group = request
            .first_placed_group()
            .and_then(|group| self.group_index(group))
            .unwrap_or(0);
        let units = self.kv.block_units(0, 0).unwrap_or(1).max(1);
        let positions = need
            .div_ceil(units)
            .saturating_mul(self.config.block_tokens.max(1));
        let victims = match self.victims(group, positions, blocks) {
            Ok(victims) => victims,
            Err(fault) => return self.schedule_failed(fault),
        };

        let (mut evict, mut freed) = (Vec::new(), 0u32);
        for victim in victims {
            if let Victim::Block(BlockId(block)) = victim
                && freed < need
                && let Some((key, class)) = self.kv.victim(block, index, &self.groups)
            {
                evict.push(key);
                freed += self.kv.class_units(class, index).max(1);
            }
        }
        if !evict.is_empty() {
            self.submit(runtime::Request::Evict { keys: evict });
        }
    }

    /// Running request `id` is short in `region` (an index into the session's regions, SD §3.6).
    pub(super) fn preempt(&mut self, id: RequestId, region: u8) {
        let region = usize::from(region);

        if self.finish_outgrown(id, region) {
            return;
        }

        let available = self.kv.available(region);
        let retiring = self.kv.retiring(region);
        let need = self
            .units_short(id, region)
            .saturating_sub(available)
            .saturating_sub(retiring);
        if need == 0 {
            return self.wait_for_available(id, region);
        }
        let need = self.give_up_drafts(region, need);
        if need == 0 {
            return self.wait_for_available(id, region);
        }
        let need = self.return_admissions(region, need);
        if need == 0 {
            return self.wait_for_available(id, region);
        }

        let group = self
            .requests
            .get(&id)
            .and_then(Request::first_placed_group)
            .and_then(|group| self.group_index(group))
            .unwrap_or(0);
        let units = self.kv.block_units(0, 0).unwrap_or(1).max(1);
        let positions = need
            .div_ceil(units)
            .saturating_mul(self.config.block_tokens.max(1));
        let blocks = self.kv.blocks(region, need);
        let victims = match self.victims(group, positions, blocks) {
            Ok(victims) => victims,
            Err(fault) => return self.schedule_failed(fault),
        };
        let mut evict = Vec::new();
        let mut freed = 0;
        let mut named = false;
        let alone = self.running.iter().all(|running| *running == id);
        for victim in victims {
            if freed >= need {
                break;
            }
            match victim {
                Victim::Request(victim) => {
                    let victim = RequestId(victim.0);
                    let held = self.requests.get(&victim).filter(|request| {
                        !(alone && victim == id)
                            && request.status() == RequestStatus::Running
                            && !request.runs_to_end(&self.groups)
                    });
                    if let Some(request) = held {
                        freed += self.units_held(request, region);
                        named = true;
                        self.count_preempted();
                        self.finish(victim, migratable(MigrationCause::Drain));
                    }
                }
                Victim::Block(BlockId(block)) => {
                    if let Some((key, class)) = self.kv.victim(block, region, &self.groups) {
                        evict.push(key);
                        freed += self.kv.class_units(class, region).max(1);
                    }
                }
            }
        }
        if !evict.is_empty() {
            self.submit(runtime::Request::Evict { keys: evict });
        }

        if !named {
            self.preempt_last_if_all_short();
        }
        if self.is_running(id) {
            self.wait_for_available(id, region);
        }
    }

    /// Ends running request `id` with `CacheCapacity` when it can never fit in `region`.
    fn finish_outgrown(&mut self, id: RequestId, region: usize) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let held = self.units_held(request, region);
        let need = self.units_short(id, region);
        if held.saturating_add(need) <= self.kv.declared(region) {
            return false;
        }

        if request.idle() {
            let terminal = self.finished(id, FinishReason::CacheCapacity, None);
            self.finish(id, terminal);
        } else {
            self.wait_for_available(id, region);
        }
        true
    }

    /// The units of `region` (an index) request `id`'s next call needs beyond the blocks it asked
    /// for.
    fn units_short(&self, id: RequestId, region: usize) -> u32 {
        let Some(request) = self.requests.get(&id) else {
            return 0;
        };
        let crossings = request
            .unasked_crossings()
            .into_iter()
            .flat_map(|(at, group, from)| self.receiving(request, (at, group, from)))
            .filter(|&(taken, _)| taken == region)
            .fold(0u32, |units, (_, taken)| units.saturating_add(taken));
        let Some(owner) = kv::kv_owner(request) else {
            return crossings;
        };
        let mut short = crossings;
        for (class, _, _, needed) in kv::ahead(request, &self.kv_step()) {
            let there = self
                .class_regions(owner, class)
                .is_some_and(|regions| regions.contains(&region));
            if there {
                let each = self.kv.block_units(class, 0).unwrap_or(0);
                short = short.saturating_add(needed.saturating_mul(each));
            }
        }
        short
    }

    /// Request `id` waits for `region`'s `available` word to show the units its shortage needs.
    fn wait_for_available(&mut self, id: RequestId, region: usize) {
        let units = self.units_short(id, region);
        let awaited = self.given_back(region);
        self.short.insert(id, (region, units, awaited));
    }

    /// Gives up draft tables until their units in `region` cover `need`, returning what is left.
    fn give_up_drafts(&mut self, region: usize, need: u32) -> u32 {
        let mut need = need;
        let running = self.running.iter().filter_map(|id| self.requests.get(id));
        for id in kv::draft_order(running, region, &self.groups) {
            if need == 0 {
                break;
            }
            let freed = self.give_up_draft(id);
            need = need.saturating_sub(freed.get(region).copied().unwrap_or(0));
        }
        need
    }

    /// Returns admissions under way to the waiting queue until their tables in `region` cover
    /// `need`.
    fn return_admissions(&mut self, region: usize, need: u32) -> u32 {
        let admitting: Vec<RequestId> = self
            .waiting
            .iter()
            .rev()
            .copied()
            .filter(|id| self.requests.get(id).is_some_and(Request::is_admitting))
            .collect();

        let mut need = need;
        for id in admitting {
            if need == 0 {
                break;
            }
            let Some(request) = self.requests.get(&id) else {
                continue;
            };
            let units = self.units_held(request, region);
            if units == 0 {
                continue;
            }
            self.requeue(id);
            need = need.saturating_sub(units);
        }
        need
    }

    /// When at least two running token requests live, every one is short, nothing is in flight and
    /// none is leaving, preempts the one of lowest priority admitted last.
    fn preempt_last_if_all_short(&mut self) {
        if self.groups.iter().any(|group| group.in_flight() > 0) {
            return;
        }
        let tokens: Vec<&Request> = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| !request.is_video())
            .collect();
        let leaving = self
            .requests
            .values()
            .any(|request| request.status() == RequestStatus::Finished);
        let step = self.kv_step();
        let short = |request: &&Request| {
            let ahead = kv::ahead(request, &step);
            ahead.iter().any(|&(.., needed)| needed > 0)
        };
        if tokens.len() < 2 || leaving || !tokens.iter().all(short) {
            return;
        }

        let victim = tokens
            .iter()
            .max_by_key(|request| (request.priority(), request.arrival()))
            .map(|request| request.id());
        if let Some(victim) = victim {
            self.count_preempted();
            self.finish(victim, migratable(MigrationCause::Drain));
        }
    }
}

/// Whether the scheduler can form `request`'s refill now (SD §3.4, §3.6, §7.1).
fn refill_writable(request: &Request, groups: &[WorkerGroup], tokens: u32) -> bool {
    let placed = request.placement_of(Phase::Refill);
    let Some(group) = groups.iter().find(|group| Some(group.id()) == placed) else {
        return false;
    };
    let shapes = group.cache_groups();
    let state = shapes
        .iter()
        .position(|(kind, _)| kind.is_state())
        .map(|class| (class, shapes[class].1));

    // `charge` forms a chunk that continues the draft cache, of at least one token.
    let start = request.num_draft_tokens();
    let end = start.saturating_add(request.refill_chunk(tokens, state));
    if request.refill_start(state) != start || end == start {
        return false;
    }
    let Some(draft) = shapes.iter().position(|(kind, _)| kind.is_draft()) else {
        return true;
    };
    let block = shapes[draft].1;
    request
        .block_table(draft)
        .is_some_and(|table| table.end.saturating_mul(block) >= end)
}

/// Whether `phase` is a token phase, whose calls write the request's cache.
fn is_token(phase: Phase) -> bool {
    matches!(
        phase,
        Phase::Prefill | Phase::Decode | Phase::Verify | Phase::Refill
    )
}

/// The tokens of a prompt chunk starting at `start`, ending on a page boundary when stopping short.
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

/// Returns a call's tokens and the call to the step's budgets.
fn refund(budget: &mut Budget, tokens: u32) {
    budget.0 = budget.0.saturating_add(tokens);
    budget.1 = budget.1.saturating_add(1);
}

//! Production driver embedding the Verus-verified `uniserve-core` state machines
//! (`uniserve_core::scheduler::Scheduler` and `uniserve_core::requests::Requests`) directly on
//! the serving scheduler's hot path alongside the Storage Server's verified
//! `uniserve_core::buffer_pool::BufferPool`.
//!
//! Every request arrival, prefix-hit admission, batch validation/launch, batch completion,
//! multi-token commit, requeue, and request retirement transitions the verified core machines,
//! exposing verified `computed()` and `in_flight()` progress directly to Wasm `Schedule::pick`
//! and `Model::next` while keeping hot-path latency O(1) and memory bounded across long uptimes.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use proto::request::RequestId;
use uniserve_core::Machine as _;
use uniserve_core::requests::{Input as ReqInput, Requests};
use uniserve_core::scheduler::{
    Batch as CoreBatch, Budget as CoreBudget, Input as SchedInput, Output as SchedOutput,
    Scheduler as CoreScheduler, Work as CoreWork,
};

use crate::batch::{Batch, BatchId};

use super::WorkerGroup;
use super::package;

/// Verified `uniserve-core` state-machine driver held by the production [`super::Scheduler`].
pub(super) struct CoreDriver {
    scheduler: CoreScheduler,
    requests: Requests,
    queue_depth: usize,
    max_in_flight: usize,
    /// Deferred `(num_groups, max_tokens, max_calls, max_queue_depth)` ceiling update waiting for
    /// in-flight batches to drain before rebuilding `CoreScheduler`.
    pending_ceilings: Option<(u32, u32, usize, u32)>,
    /// Per core group, the native batches of each step the core launched there, oldest first.
    /// The core holds one batch per group and step; the step's native batches of that group (one
    /// per function) are its parts, and the core's batch ends when the last of them ends.
    launches: HashMap<u32, VecDeque<HashSet<BatchId>>>,
    /// The core group of every native batch in `launches`.
    launched_batches: HashMap<BatchId, u32>,
    /// Tracks requests currently admitted in `CoreScheduler` (`request -> active`).
    active_sched: HashMap<RequestId, ()>,
    /// Tracks active request ids currently mounted in `CoreRequests` (`id -> prompt_len`).
    active_reqs: HashMap<RequestId, usize>,
    /// Per active request, FIFO queue of in-flight bounds launched in `CoreRequests`, paired with
    /// whether the step is a prefill chunk (`false`) or decode/verify progress (`true`).
    in_flight_steps: HashMap<RequestId, std::collections::VecDeque<usize>>,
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
        let budget = CoreBudget {
            tokens: max_tokens.max(1),
            requests: u32::try_from(max_calls).unwrap_or(u32::MAX).max(1),
            queue_depth: max_queue_depth,
        };
        // Production starvation is enforced by wall-clock `starvation_timeout`; `CoreScheduler`
        // validates group ownership, budget ceilings, duplicate-writer isolation, and queue depth.
        let scheduler = CoreScheduler::new(num_groups, budget, u32::MAX);
        let requests = Requests::new([0], max_in_flight);
        Self {
            scheduler,
            requests,
            queue_depth: max_queue_depth as usize,
            max_in_flight,
            pending_ceilings: None,
            launches: HashMap::new(),
            launched_batches: HashMap::new(),
            active_sched: HashMap::new(),
            active_reqs: HashMap::new(),
            in_flight_steps: HashMap::new(),
        }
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
        };
        self.scheduler = CoreScheduler::new(num_groups.max(1), budget, u32::MAX);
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

    /// Registers a newly arrived generation request in `CoreRequests` and `CoreScheduler`.
    pub(super) fn on_arrive(&mut self, id: RequestId, prompt: &[u32], seed: u64, pending: u32) {
        if prompt.is_empty() {
            return;
        }
        // If this request id was retired earlier in the same `Requests` instance, recycle cleanly
        // when no other request is active; otherwise skip re-admitting a duplicate id.
        if self.requests.get(id.0).is_some() {
            if self.active_reqs.is_empty() {
                self.requests = Requests::new([0], self.max_in_flight);
            } else {
                return;
            }
        }
        self.requests.take(ReqInput::Admit {
            request: id.0,
            prompt: prompt.to_vec(),
            seed,
        });
        self.drain_requests();
        self.requests.take(ReqInput::Mount { request: id.0 });
        self.drain_requests();
        self.active_reqs.insert(id, prompt.len());
        self.in_flight_steps.entry(id).or_default().clear();

        if !self.active_sched.contains_key(&id) {
            self.scheduler.take(SchedInput::Arrived {
                request: id.0,
                pending: pending.max(1),
            });
            self.drain_scheduler();
            self.active_sched.insert(id, ());
        }
    }

    /// Advances `CoreRequests` across prompt prefix blocks reused from cache upon admission.
    pub(super) fn on_admitted(&mut self, id: RequestId, cached_tokens: u32) {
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
        let advance = cached - rec.computed();
        self.requests.take(ReqInput::Launch {
            request: id.0,
            bound: advance,
        });
        self.drain_requests();
        self.requests.take(ReqInput::RankFinish {
            request: id.0,
            rank: 0,
        });
        self.drain_requests();
        self.requests.take(ReqInput::ContextCommit {
            request: id.0,
            committed: advance,
        });
        self.drain_requests();
        self.requests.take(ReqInput::RecordCommitTokens {
            request: id.0,
            tokens: Vec::new(),
            named_outputs: BTreeMap::new(),
        });
        self.drain_requests();
    }

    /// The work of a step the core has accepted so far, one core batch per worker group.
    pub(super) fn begin_step(&self) -> StepPick {
        StepPick::default()
    }

    /// Asks the core whether request `id` may compute `tokens` tokens on core group `group` in
    /// the step `pick` holds, beside the work it already holds. `pending` is what the request has
    /// waiting by its own state, the fact `Model::next` stated: the prompt left for an ingest call,
    /// one token for a decode, one and its drafts for a verification.
    ///
    /// The answer is the core's pure `Scheduler::check` of the step with this work added, so the
    /// caller asks before it changes anything of its own: a refused call leaves nothing behind
    /// (neither the request's progress nor its batch row), and an accepted one is added to `pick`
    /// with [`StepPick::add`] once the caller placed its row. The final `Picked` of the step is the
    /// same check of the same state, so it accepts what each call was accepted under.
    pub(super) fn admits(
        &mut self,
        pick: &StepPick,
        group: u32,
        id: RequestId,
        pending: u32,
        tokens: u32,
    ) -> Result<(), package::Fault> {
        // The request's waiting tokens are a fact of its state, given to the core before it
        // judges the answer that names it.
        if self.active_sched.contains_key(&id) {
            if self.scheduler.pending(id.0) != Some(pending) {
                self.scheduler.take(SchedInput::Demand {
                    request: id.0,
                    pending,
                });
                self.drain_scheduler();
            }
        } else {
            self.scheduler.take(SchedInput::Arrived {
                request: id.0,
                pending,
            });
            self.drain_scheduler();
            self.active_sched.insert(id, ());
        }
        if self.scheduler.pending(id.0).is_none() {
            // The core ended the request at its last finished batch; it arrives again.
            self.active_sched.remove(&id);
            self.scheduler.take(SchedInput::Arrived {
                request: id.0,
                pending,
            });
            self.drain_scheduler();
            self.active_sched.insert(id, ());
        }

        let trial = pick.with(group, id, tokens);
        self.scheduler.check(&trial).map_err(|fault| {
            package::Fault::Illegal(format!(
                "uniserve-core scheduler refused request {} on group {group}: {fault:?}",
                id.0
            ))
        })
    }

    /// Launches the step `pick` holds (`Input::Picked`) as the native batches `sealed`, and records
    /// each accepted call's in-flight bound in `CoreRequests` (`Input::Launch`).
    ///
    /// Every call of `pick` was accepted by [`Self::admits`] against the state `Picked` sees, so a
    /// refusal here is a defect of the scheduler's own bookkeeping, returned as an error the
    /// caller fails the scheduler with: native progress already advanced for these calls.
    pub(super) fn launch(
        &mut self,
        pick: StepPick,
        sealed: &[Batch],
        groups: &[WorkerGroup],
    ) -> Result<(), String> {
        if pick.batches.is_empty() {
            return Ok(());
        }
        let launched: Vec<u32> = pick.batches.iter().map(|batch| batch.group).collect();
        self.scheduler.take(SchedInput::Picked(pick.batches));
        let mut refusal = None;
        while let Some(out) = self.scheduler.next() {
            if let SchedOutput::Fault(fault) = out {
                refusal = Some(fault);
            }
        }
        if let Some(fault) = refusal {
            return Err(format!(
                "uniserve-core refused a step whose every call it accepted: {fault:?}"
            ));
        }

        // The core's batch of each group is the step's native token batches of that group.
        for group in launched {
            let parts: HashSet<BatchId> = sealed
                .iter()
                .filter(|batch| core_group(batch, groups) == Some(group))
                .map(|batch| batch.id)
                .collect();
            for &id in &parts {
                self.launched_batches.insert(id, group);
            }
            self.launches.entry(group).or_default().push_back(parts);
        }

        for (id, bound) in pick.launches {
            if self.active_reqs.contains_key(&id) {
                self.requests.take(ReqInput::Launch {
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
    pub(super) fn on_batch_finished(&mut self, batch_id: BatchId) {
        if let Some(group) = self.launched_batches.remove(&batch_id) {
            let queue = self.launches.entry(group).or_default();
            if let Some(parts) = queue.iter_mut().find(|parts| parts.contains(&batch_id)) {
                parts.remove(&batch_id);
            }
            while queue.front().is_some_and(HashSet::is_empty) {
                queue.pop_front();
                self.scheduler.take(SchedInput::Finished { group });
                while let Some(out) = self.scheduler.next() {
                    if let SchedOutput::Ended(req) = out {
                        self.active_sched.remove(&RequestId(req));
                    }
                }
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
    pub(super) fn on_token_commit(
        &mut self,
        id: RequestId,
        committed: u32,
        new_tokens: &[u32],
    ) {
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

        self.requests.take(ReqInput::RankFinish {
            request: id.0,
            rank: 0,
        });
        self.drain_requests();
        self.requests.take(ReqInput::ContextCommit {
            request: id.0,
            committed,
        });
        self.drain_requests();

        if new_pos < total_len {
            self.requests.take(ReqInput::RecordCommitTokens {
                request: id.0,
                tokens: Vec::new(),
                named_outputs: BTreeMap::new(),
            });
        } else {
            let expected = new_pos - total_len + 1;
            if new_tokens.len() == expected {
                self.requests.take(ReqInput::RecordCommitTokens {
                    request: id.0,
                    tokens: new_tokens.to_vec(),
                    named_outputs: BTreeMap::new(),
                });
            } else {
                // Terminal/transfer step emitting no additional continuation token: finish record.
                self.requests.take(ReqInput::RecordFinish {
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
    /// preemption, or requeue, recycling retired `RecordMap` entries once idle so memory stays
    /// O(active) over unbounded uptime.
    pub(super) fn on_discard(&mut self, id: RequestId) {
        if self.active_sched.remove(&id).is_some() {
            self.scheduler.take(SchedInput::Dropped { request: id.0 });
            self.drain_scheduler();
        }
        if self.active_reqs.remove(&id).is_some() {
            self.requests.take(ReqInput::Discard { request: id.0 });
            self.drain_requests();
        }
        self.in_flight_steps.remove(&id);
        if self.active_reqs.is_empty() && self.requests.records().len() >= 256 {
            self.requests = Requests::new([0], self.max_in_flight);
        }
    }

    /// Returns verified `(computed, in_flight)` token progress for `id` from `CoreRequests`.
    pub(super) fn progress(&self, id: RequestId) -> Option<(u32, u32)> {
        if !self.active_reqs.contains_key(&id) {
            return None;
        }
        let rec = self.requests.get(id.0)?;
        Some((
            u32::try_from(rec.computed()).unwrap_or(u32::MAX),
            u32::try_from(rec.in_flight()).unwrap_or(u32::MAX),
        ))
    }

    fn drain_scheduler(&mut self) {
        while self.scheduler.next().is_some() {}
    }

    fn drain_requests(&mut self) {
        while self.requests.next().is_some() {}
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
    batches: Vec<CoreBatch>,
    /// Each accepted call's request and token count, in the order they were accepted.
    launches: Vec<(RequestId, usize)>,
}

impl StepPick {
    /// The step's work with request `id` computing `tokens` tokens on group `group` added.
    fn with(&self, group: u32, id: RequestId, tokens: u32) -> Vec<CoreBatch> {
        let mut batches = self.batches.clone();
        let work = CoreWork {
            request: id.0,
            tokens,
        };
        match batches.iter_mut().find(|batch| batch.group == group) {
            Some(batch) => batch.work.push(work),
            None => batches.push(CoreBatch {
                group,
                work: vec![work],
            }),
        }
        batches
    }

    /// Adds the call the core accepted and the caller placed in its batch.
    pub(super) fn add(&mut self, group: u32, id: RequestId, tokens: u32) {
        self.batches = self.with(group, id, tokens);
        self.launches.push((id, tokens as usize));
    }
}

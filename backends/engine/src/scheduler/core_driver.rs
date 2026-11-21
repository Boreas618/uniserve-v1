//! Production driver embedding the Verus-verified `uniserve-core` state machines
//! (`uniserve_core::scheduler::Scheduler` and `uniserve_core::requests::Requests`) directly on
//! the serving scheduler's hot path alongside the Storage Server's verified
//! `uniserve_core::buffer_pool::BufferPool`.
//!
//! Every request arrival, prefix-hit admission, batch validation/launch, batch completion,
//! multi-token commit, requeue, and request retirement transitions the verified core machines,
//! exposing verified `computed()` and `in_flight()` progress directly to Wasm `Schedule::pick`
//! and `Model::next` while keeping hot-path latency O(1) and memory bounded across long uptimes.

use std::collections::{BTreeMap, HashMap};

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
    /// Maps each active `BatchId` submitted to `CoreScheduler` to its core group index so
    /// `SchedInput::Finished` matches launched token batches 1-to-1.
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

    /// Validates formed token batches through `CoreScheduler` (`Input::Picked`) and records each
    /// request's launched in-flight step bound in `CoreRequests` (`Input::Launch`).
    ///
    /// Returns `Err(package::Fault)` if `CoreScheduler` rejects the picked batches.
    pub(super) fn on_validate_and_launch(
        &mut self,
        batches: &[Batch],
        groups: &[WorkerGroup],
    ) -> Result<(), package::Fault> {
        let mut core_batches: Vec<(BatchId, u32, CoreBatch)> = Vec::new();
        let mut step_launches: Vec<(RequestId, usize)> = Vec::new();

        for batch in batches {
            if batch.requests.is_empty() || batch.shape.is_media() {
                continue;
            }
            let Some(group_idx) = groups.iter().position(|g| g.id() == batch.group) else {
                continue;
            };
            let group_id = u32::try_from(group_idx).unwrap_or(0);
            let mut work = Vec::with_capacity(batch.requests.len());
            for (row, &req_id) in batch.requests.iter().enumerate() {
                let tokens = row_token_count(batch, row);
                if tokens == 0 {
                    continue;
                }
                // Keep CoreScheduler's per-request demand synchronized with what Model::next and
                // draft proposals made ready for this step before validating `Picked`.
                if !self.active_sched.contains_key(&req_id) {
                    self.scheduler.take(SchedInput::Arrived {
                        request: req_id.0,
                        pending: tokens,
                    });
                    self.drain_scheduler();
                    self.active_sched.insert(req_id, ());
                } else {
                    let current = self.scheduler.pending(req_id.0).unwrap_or(0);
                    if current < tokens {
                        self.scheduler.take(SchedInput::Demand {
                            request: req_id.0,
                            pending: tokens,
                        });
                        self.drain_scheduler();
                    }
                }
                work.push(CoreWork {
                    request: req_id.0,
                    tokens,
                });
                step_launches.push((req_id, tokens as usize));
            }
            if !work.is_empty() {
                core_batches.push((
                    batch.id,
                    group_id,
                    CoreBatch {
                        group: group_id,
                        work,
                    },
                ));
            }
        }

        if core_batches.is_empty() {
            return Ok(());
        }

        let picked: Vec<CoreBatch> = core_batches.iter().map(|(_, _, b)| b.clone()).collect();
        self.scheduler.take(SchedInput::Picked(picked));
        let mut fault: Option<package::Fault> = None;
        while let Some(out) = self.scheduler.next() {
            if let SchedOutput::Fault(core_fault) = out {
                fault = Some(package::Fault::Illegal(format!(
                    "uniserve-core scheduler refused batch: {core_fault:?}"
                )));
            }
        }
        if let Some(fault) = fault {
            return Err(fault);
        }

        for (batch_id, group_id, _) in core_batches {
            self.launched_batches.insert(batch_id, group_id);
        }

        for (req_id, bound) in step_launches {
            if self.active_reqs.contains_key(&req_id) {
                self.requests.take(ReqInput::Launch {
                    request: req_id.0,
                    bound,
                });
                self.drain_requests();
                self.in_flight_steps
                    .entry(req_id)
                    .or_default()
                    .push_back(bound);
            }
        }
        Ok(())
    }

    /// Notifies `CoreScheduler` that `batch_id` completed on its worker group.
    pub(super) fn on_batch_finished(&mut self, batch_id: BatchId) {
        if let Some(group) = self.launched_batches.remove(&batch_id) {
            self.scheduler.take(SchedInput::Finished { group });
            while let Some(out) = self.scheduler.next() {
                if let SchedOutput::Ended(req) = out {
                    self.active_sched.remove(&RequestId(req));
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

/// Number of tokens scheduled for call `row` of `batch`.
fn row_token_count(batch: &Batch, row: usize) -> u32 {
    let rows = &batch.columns.rows;
    let Some(call) = rows.calls.get(row) else {
        return 0;
    };
    let start = rows
        .query_offsets
        .get(call.rows.start as usize)
        .copied()
        .unwrap_or(0);
    let end = rows
        .query_offsets
        .get(call.rows.end as usize)
        .copied()
        .unwrap_or(start);
    u32::try_from(end.saturating_sub(start)).unwrap_or(0)
}

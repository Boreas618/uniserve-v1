//! In-flight batch launches, reservations, slot retirement, and device execution tracking.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use hlse_core::serving::{Grow, Launch, LaunchRow, RowOutcome};
use proto::request::RequestId;
use storage::runtime::{self, OwnerId};

use crate::batch::BatchId;

use super::serving;

/// Mask of the low 48 sequence bits carried inside every scheduler-allocated [`OwnerId`].
const OWNER_SEQ_MASK: u64 = (1u64 << 48) - 1;
/// Mask of the low 40 sequence bits carried inside every scheduler-allocated [`BatchId`].
const BATCH_SEQ_MASK: u64 = (1u64 << 40) - 1;

/// A group's launched step: the machine's token, the outcome of each row as its part's output
/// returns, and the parts still running.
pub(super) struct Launched {
    launch: Launch,
    outcomes: Vec<Option<RowOutcome>>,
    parts: usize,
}

impl Launched {
    /// Constructs a launched-step tracker for `launch`, its initial per-row outcomes, and the
    /// number of batch parts still in flight.
    pub(super) fn new(launch: Launch, outcomes: Vec<Option<RowOutcome>>, parts: usize) -> Self {
        Self {
            launch,
            outcomes,
            parts,
        }
    }

    /// The serving machine step number at which this launch was formed.
    pub(super) fn step(&self) -> u64 {
        self.launch.step()
    }

    /// The worker group index this launch runs on.
    pub(super) fn group(&self) -> usize {
        self.launch.group() as usize
    }

    /// Every request row scheduled in this launched batch.
    pub(super) fn rows(&self) -> &[LaunchRow] {
        self.launch.rows()
    }

    /// Copies the launched rows at `positions` in order, skipping any out-of-range index.
    pub(super) fn rows_at(&self, positions: &[usize]) -> Vec<LaunchRow> {
        let rows = self.launch.rows();
        positions
            .iter()
            .filter_map(|&position| rows.get(position).cloned())
            .collect()
    }

    /// The summed position bounds of `request` in this launch when it preceded `before_step`
    /// (or unconditionally when `before_step` is `None`).
    pub(super) fn pending_bound(&self, request: RequestId, before_step: Option<u64>) -> usize {
        if before_step.is_some_and(|step| self.launch.step() >= step) {
            return 0;
        }
        self.launch
            .rows()
            .iter()
            .filter(|row| row.request == request)
            .map(|row| row.bound)
            .sum()
    }

    /// Records the outcomes of one finished batch part and decrements the remaining part count,
    /// returning `true` once all parts have completed.
    pub(super) fn record_part(
        &mut self,
        positions: impl IntoIterator<Item = usize>,
        outcomes: impl IntoIterator<Item = RowOutcome>,
    ) -> bool {
        for (position, outcome) in positions.into_iter().zip(outcomes) {
            if let Some(slot) = self.outcomes.get_mut(position) {
                *slot = Some(outcome);
            }
        }
        self.parts = self.parts.saturating_sub(1);
        self.parts == 0
    }

    /// Consumes the completed launch into its machine token and finalized row outcomes (defaulting
    /// any missing slot to [`RowOutcome::Failed`]).
    pub(super) fn into_finish(self) -> (Launch, Vec<RowOutcome>) {
        let outcomes = self
            .outcomes
            .into_iter()
            .map(|outcome| outcome.unwrap_or(RowOutcome::Failed))
            .collect();
        (self.launch, outcomes)
    }
}

/// Active step-execution, reservation, slot-retirement, and rank-namespaced ID state for one
/// scheduler thread.
pub(super) struct ExecutionState {
    /// The machine's reservations the pool has not answered, by the owner whose pages they grow.
    pub(super) growing: HashMap<OwnerId, Grow>,
    /// When each owner's reservation in `growing` was asked of the pool, in nanoseconds of
    /// `service::span::now`: the start of its request's `grow` timeline stage.
    pub(super) grow_asked: HashMap<OwnerId, u64>,
    /// When the open answer's reservations were asked of the pool, while an answer is open: a
    /// row the pool has not placed one step later is set aside (`Scheduler::defer_withheld`).
    pub(super) answer_asked: Option<Instant>,
    /// The same instant in nanoseconds of `service::span::now`: the start of the `place` stage of
    /// each batch the answer launches.
    pub(super) answer_asked_ns: u64,
    /// When each batch in a group's queue was formed (nanoseconds of `service::span::now`), until
    /// it is submitted: its `queued` stage.
    pub(super) queued_at: HashMap<u64, u64>,
    /// Reservations the pool placed while the scheduler was paused, given to the machine at
    /// `Resume`: their answer launches no batch before then.
    pub(super) deferred_places: Vec<Grow>,
    /// The launched steps whose batches have not all returned, keyed by `(step, group_index)`.
    pub(super) launched: HashMap<(u64, usize), Launched>,
    /// Secondary O(1) index from request ID to `(step, bound)` entries across `launched`,
    /// avoiding O(launched × rows) scans in `continued_start` and `scheduled_grow_blocks`.
    launched_by_request: HashMap<RequestId, Vec<(u64, usize)>>,
    /// Each batch in flight: its launched step's key and the positions of its rows there.
    pub(super) batches: HashMap<BatchId, ((u64, usize), Vec<usize>)>,
    /// The owners whose slot row is on its way back to the pool, each with the index of its home
    /// group.
    pub(super) detaching: HashMap<OwnerId, usize>,
    /// The slot rows of detached owners the pool still holds, each with the index of its home
    /// group and the stamps, by group index, of the batches it waits for.
    pub(super) retiring: Vec<(usize, Vec<(usize, u64)>)>,
    /// The running requests a shortage named to give way while a step of theirs was in flight.
    pub(super) yielding: HashSet<RequestId>,
    /// Places per page size requests of a group gave back by giving way to a shortage while
    /// outstanding reservations waited for the pool's answer, by the owner they grow.
    pub(super) credited: HashMap<OwnerId, serving::Places>,
    /// The groups a reservation found short since the last decision.
    pub(super) shortages: HashSet<usize>,
    /// The pages per size of the step each request last found short (`Scheduler::relieve`'s
    /// step pages for the `Grow` the pool answered `Shortage`), until the request's next
    /// reservation is placed or it ends: what its group still owes it before any preempted
    /// request resumes there, and, for a request that gave way while short, what its own first
    /// step after resuming asks for again (`Scheduler::readmit`).
    pub(super) lacked: HashMap<RequestId, serving::Places>,
    /// Groups with mapped moves or copies needing a batch submission to carry them out: maps each
    /// group to `urgent_copy` (`true` for request-blocking `Clone`/`Load`, `false` for background
    /// `Store`/move slices).
    pub(super) pending_carriers: HashMap<runtime::GroupId, bool>,
    /// The function table: a step's function by the number the machine records it under.
    pub(super) functions: Vec<String>,
    /// The step time measured at each shape the groups' runners serve, in microseconds.
    pub(super) step_times: HashMap<(String, u32, u32), u64>,
    /// The counter owners are drawn from: the scheduler's data-parallel rank in the top 16 bits.
    next_owner: u64,
    /// The counter batch IDs are drawn from: the scheduler's data-parallel rank in the top bits.
    next_batch: u64,
    /// Monotonic step counter incremented on each unpaused scheduler step.
    pub(super) step: u64,
}

impl ExecutionState {
    /// Initializes rank-namespaced owner and batch counters (`rank < 2^16`).
    pub(super) fn new(rank: u64) -> Self {
        assert!(
            rank < (1 << 16),
            "scheduler rank {rank} exceeds 16-bit ID namespace"
        );
        Self {
            growing: HashMap::new(),
            grow_asked: HashMap::new(),
            answer_asked: None,
            answer_asked_ns: 0,
            queued_at: HashMap::new(),
            deferred_places: Vec::new(),
            launched: HashMap::new(),
            launched_by_request: HashMap::new(),
            batches: HashMap::new(),
            detaching: HashMap::new(),
            retiring: Vec::new(),
            yielding: HashSet::new(),
            credited: HashMap::new(),
            shortages: HashSet::new(),
            lacked: HashMap::new(),
            pending_carriers: HashMap::new(),
            functions: Vec::new(),
            step_times: HashMap::new(),
            next_owner: (rank << 48) + 1,
            next_batch: rank << 40,
            step: 0,
        }
    }

    /// Allocates the next unique [`OwnerId`] within this scheduler's rank namespace, guarding
    /// against low-bit sequence overflow into the upper rank tag.
    pub(super) fn alloc_owner(&mut self) -> OwnerId {
        let owner = OwnerId(self.next_owner);
        assert!(
            (self.next_owner & OWNER_SEQ_MASK) < OWNER_SEQ_MASK,
            "scheduler owner ID sequence exhausted"
        );
        self.next_owner += 1;
        owner
    }

    /// Next batch ID sequence value (without consuming it), for span range and provisional IDs.
    pub(super) fn next_batch_raw(&self) -> u64 {
        self.next_batch
    }

    /// Allocates the next unique [`BatchId`] within this scheduler's rank namespace, guarding
    /// against low-bit sequence overflow into the upper rank tag.
    pub(super) fn alloc_batch(&mut self) -> BatchId {
        let batch = BatchId(self.next_batch);
        assert!(
            (self.next_batch & BATCH_SEQ_MASK) < BATCH_SEQ_MASK,
            "scheduler batch ID sequence exhausted"
        );
        self.next_batch += 1;
        batch
    }

    /// Interns `function` in the scheduler's function table, returning its compact numeric index.
    pub(super) fn function_number(&mut self, function: &str) -> u32 {
        let index = match self.functions.iter().position(|known| known == function) {
            Some(index) => index,
            None => {
                self.functions.push(function.to_owned());
                self.functions.len() - 1
            }
        };
        u32::try_from(index).unwrap_or(u32::MAX)
    }

    /// Marks `group` as needing a carrier batch; `urgent` merges monotonically so a background
    /// move/store never downgrades a request-blocking `Clone`/`Load` carrier.
    pub(super) fn mark_carrier(&mut self, group: runtime::GroupId, urgent: bool) {
        self.pending_carriers
            .entry(group)
            .and_modify(|existing| *existing |= urgent)
            .or_insert(urgent);
    }

    /// Inserts `launched` under `key` and indexes every row's `(step, bound)` by request ID.
    pub(super) fn insert_launched(&mut self, key: (u64, usize), launched: Launched) {
        let step = launched.step();
        for row in launched.rows() {
            self.launched_by_request
                .entry(row.request)
                .or_default()
                .push((step, row.bound));
        }
        self.launched.insert(key, launched);
    }

    /// Removes the launched step at `key` and drops its entries from `launched_by_request`.
    pub(super) fn remove_launched(&mut self, key: &(u64, usize)) -> Option<Launched> {
        let launched = self.launched.remove(key)?;
        let step = launched.step();
        for row in launched.rows() {
            if let Some(entries) = self.launched_by_request.get_mut(&row.request) {
                entries.retain(|&(s, _)| s != step);
                if entries.is_empty() {
                    self.launched_by_request.remove(&row.request);
                }
            }
        }
        Some(launched)
    }

    /// Summed position bounds of `request` across all in-flight launches preceding `before_step`
    /// (or across all in-flight launches when `before_step` is `None`), in O(steps of `request`).
    pub(super) fn pending_bound_for(&self, request: RequestId, before_step: Option<u64>) -> usize {
        self.launched_by_request.get(&request).map_or(0, |entries| {
            entries
                .iter()
                .filter(|&&(step, _)| before_step.is_none_or(|before| step < before))
                .map(|&(_, bound)| bound)
                .sum()
        })
    }

    /// Whether `request` has at least one non-empty row in an in-flight launch (O(1) lookup).
    pub(super) fn has_launched_request(&self, request: RequestId) -> bool {
        self.launched_by_request
            .get(&request)
            .is_some_and(|entries| entries.iter().any(|&(_, bound)| bound > 0))
    }

    /// Clears per-owner in-flight reservation and shortage-credit state when an owner leaves.
    pub(super) fn clear_owner_inflight(&mut self, owner: OwnerId) {
        self.growing.remove(&owner);
        self.grow_asked.remove(&owner);
        self.credited.remove(&owner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_namespaced_ids_and_carrier_urgency_preserve_invariants() {
        let mut exec = ExecutionState::new(3);
        let o1 = exec.alloc_owner();
        let o2 = exec.alloc_owner();
        assert_eq!(o1.0 >> 48, 3);
        assert_eq!(o2.0, o1.0 + 1);

        let b1 = exec.alloc_batch();
        let b2 = exec.alloc_batch();
        assert_eq!(b1.0 >> 40, 3);
        assert_eq!(b2.0, b1.0 + 1);

        assert_eq!(exec.function_number("decode"), 0);
        assert_eq!(exec.function_number("prefill"), 1);
        assert_eq!(exec.function_number("decode"), 0);

        let group = runtime::GroupId(1);
        exec.mark_carrier(group, false);
        assert_eq!(exec.pending_carriers.get(&group), Some(&false));
        exec.mark_carrier(group, true);
        assert_eq!(exec.pending_carriers.get(&group), Some(&true));
        exec.mark_carrier(group, false);
        assert_eq!(exec.pending_carriers.get(&group), Some(&true));
    }
}

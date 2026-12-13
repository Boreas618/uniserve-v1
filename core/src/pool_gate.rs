//! Verified dual-lane request admission, ID translation, deferral, and cross-lease allocator
//! question tracking for a deployment's [`BufferPool`](crate::BufferPool).
//!
//! Owns all protocol-advancing gating state between the storage server's shared-memory queue pairs
//! and `BufferPool`:
//! - per-queue, per-lane wire `RequestId` monotonicity (R1);
//! - monotonic internal `pool_id` assignment and in-flight completion/copy-ID translation;
//! - strict wire FIFO deferral (`deferred_hot`) behind an open allocator upcall on a
//!   `Request::SetTarget` arena, a converging shrinking `Request::SetTarget`, or a
//!   `Request::Import`;
//! - live open allocator upcalls and lease-displaced question tracking (enforcing strict
//!   disjointness between live and displaced questions and single-shot absorption of late replies).
//!
//! Every state mutation passes exclusively through [`Machine::take`]; all read queries are pure.

use vstd::prelude::*;

use crate::buffer_pool::{ClientId, QueueId};
use crate::collections::FifoQueue;
use crate::machine::Machine;
use crate::storage::{Request, RequestId};

verus! {

/// Submission/completion priority lane of a queue pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueLane {
    Hot,
    Cold,
}

/// Classification of an incoming scheduler `Request::Reply` question ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionOutcome {
    /// Question matched a live open allocator upcall and was consumed.
    Live,
    /// Question matched a lease-displaced upcall and was absorbed once without protocol refusal.
    Displaced,
    /// Question matched neither a live nor a displaced upcall (forged, duplicate, or wrong queue).
    Unknown,
}

/// Active request translation entry tracked between admission into [`BufferPool`] and terminal
/// completion delivery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightRecord {
    pub pool_id: u64,
    pub lane: QueueLane,
    pub engine_id: RequestId,
    pub remaining: usize,
    pub finish_copy: Option<u64>,
    pub set_target: bool,
}

/// Lossless handover snapshot of one queue pair's gate state (excluding `deferred_hot`, which is
/// read by reference via [`PoolGate::deferred_len`] / [`PoolGate::deferred_at`] without cloning).
#[derive(Debug, PartialEq, Eq)]
pub struct QueueSnapshot {
    pub queue: QueueId,
    pub last_engine_id: [u64; 2],
    pub next_pool_id: u64,
    pub in_flight: Vec<InFlightRecord>,
    pub active_copies: Vec<(u64, u64)>,
}

/// Handover state for restoring one queue pair into [`PoolGate`].
#[derive(Debug, PartialEq, Eq)]
pub struct QueueRestore {
    pub queue: QueueId,
    pub last_engine_id: [u64; 2],
    pub next_pool_id: u64,
    pub in_flight: Vec<InFlightRecord>,
    pub active_copies: Vec<(u64, u64)>,
    pub deferred_hot: Vec<(RequestId, Request)>,
}

/// Inputs accepted by [`PoolGate`] through [`Machine::take`].
#[derive(Debug, PartialEq, Eq)]
pub enum PoolGateInput {
    /// Register a newly opened queue pair.
    OpenQueue { queue: QueueId },
    /// Remove all queues, open questions, and displaced questions belonging to `client`.
    CloseSession { client: ClientId },
    /// Submit one decoded non-reply wire request `(engine_id, request)` on `(queue, lane)`.
    /// Emits either [`PoolGateOutput::Refuse`] (R1 violation), [`PoolGateOutput::Admit`] (ready),
    /// or nothing (buffered in `deferred_hot` in strict wire FIFO order).
    Submit {
        queue: QueueId,
        lane: QueueLane,
        engine_id: RequestId,
        request: Request,
    },
    /// Admit the front deferred hot request of `queue` when unblocked and matching `import`
    /// (`false` for online requests, `true` for `Request::Import`).
    ReleaseDeferred { queue: QueueId, import: bool },
    /// Resolve delivery routing and lifecycle accounting for one completion emitted by
    /// `BufferPool`. Always emits one [`PoolGateOutput::Deliver`].
    Complete {
        queue: QueueId,
        pool_id: RequestId,
        is_refused: bool,
        is_intermediate_follow: bool,
        is_copy: bool,
        default_lane: QueueLane,
    },
    /// Remove a remaining `in_flight` entry for a zero-item `Request::Grow` that succeeded
    /// synchronously with zero completions.
    ClearEmptyGrow { queue: QueueId, pool_id: RequestId },
    /// Record an open allocator upcall targeting `arena` (`None` when untagged/multi-arena).
    OpenQuestion {
        queue: QueueId,
        question: u64,
        arena: Option<u32>,
    },
    /// Transfer lease ownership of `arena` to `new_lessee`: move all matching open questions of
    /// other queues into `displaced_questions` and emit [`PoolGateOutput::DropQuestionToken`] for
    /// each displaced token.
    DisplaceQuestions { new_lessee: QueueId, arena: u32 },
    /// Classify and consume a scheduler `Request::Reply` for `(queue, question)`. Always emits
    /// one [`PoolGateOutput::QuestionResolved`].
    ResolveQuestion { queue: QueueId, question: u64 },
    /// Clear all open and displaced questions (when replaying a fresh snapshot `Input::Image`).
    ResetQuestions,
    /// Restore queue-pair gate states and absorb displaced questions from a handover boundary.
    RestoreQueues {
        queues: Vec<QueueRestore>,
        displaced: Vec<(QueueId, u64)>,
    },
}

/// Outputs emitted by [`PoolGate`] through [`Machine::next`].
#[derive(Debug, PartialEq, Eq)]
pub enum PoolGateOutput {
    /// Refuse a request on `(queue, lane)` with `Cause::Request` due to an R1 ID violation.
    Refuse {
        queue: QueueId,
        lane: QueueLane,
        engine_id: RequestId,
    },
    /// Admit `(pool_id, request)` into `BufferPool` (with any `Finish::copy` translated).
    Admit {
        queue: QueueId,
        lane: QueueLane,
        engine_id: RequestId,
        pool_id: RequestId,
        request: Request,
    },
    /// Route a completion to `(queue, lane)` under wire request ID `wire_id`.
    Deliver {
        queue: QueueId,
        lane: QueueLane,
        wire_id: RequestId,
        finished: bool,
    },
    /// Drop a displaced allocator question token from the backend's data-plane token map.
    DropQuestionToken { queue: QueueId, question: u64 },
    /// Result of resolving an incoming scheduler `Request::Reply`.
    QuestionResolved { outcome: QuestionOutcome },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenQuestion {
    queue: QueueId,
    question: u64,
    arena: Option<u32>,
}

#[derive(Debug)]
struct QueueGate {
    queue: QueueId,
    last_hot: u64,
    last_cold: u64,
    next_pool_id: u64,
    in_flight: Vec<InFlightRecord>,
    active_copies: Vec<(u64, u64)>,
    deferred_hot: FifoQueue<(RequestId, Request)>,
}

fn queue_id_eq(a: QueueId, b: QueueId) -> (res: bool)
    ensures
        res <==> (a == b),
{
    a.0 == b.0 && a.1 == b.1
}

fn lane_is_hot(lane: QueueLane) -> (res: bool)
    ensures
        res <==> (lane == QueueLane::Hot),
{
    match lane {
        QueueLane::Hot => true,
        QueueLane::Cold => false,
    }
}

/// Specification predicate: no duplicate `pool_id` and every entry has `remaining >= 1`.
pub open spec fn in_flight_wf(v: Seq<InFlightRecord>) -> bool {
    &&& forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]).remaining >= 1
    &&& forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j ==> v[i].pool_id != v[j].pool_id
}

/// Specification predicate: unique wire copy IDs in `active_copies`.
pub open spec fn active_copies_wf(v: Seq<(u64, u64)>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j ==> v[i].0 != v[j].0
}

impl QueueGate {
    spec fn wf(&self) -> bool {
        &&& self.next_pool_id >= 1
        &&& in_flight_wf(self.in_flight@)
        &&& active_copies_wf(self.active_copies@)
        &&& self.deferred_hot.wf()
    }

    fn new(queue: QueueId) -> (res: Self)
        ensures
            res.wf(),
            res.queue == queue,
    {
        Self {
            queue,
            last_hot: 0,
            last_cold: 0,
            next_pool_id: 1,
            in_flight: Vec::new(),
            active_copies: Vec::new(),
            deferred_hot: FifoQueue::new(),
        }
    }

    spec fn has_pending_set_target_spec(&self) -> bool {
        exists|i: int| 0 <= i < self.in_flight@.len() && (#[trigger] self.in_flight@[i]).set_target
    }

    fn has_pending_set_target(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.has_pending_set_target_spec(),
    {
        let mut i: usize = 0;
        while i < self.in_flight.len()
            invariant
                self.wf(),
                0 <= i <= self.in_flight@.len(),
                forall|k: int| 0 <= k < i ==> !(#[trigger] self.in_flight@[k]).set_target,
            decreases self.in_flight@.len() - i,
        {
            if self.in_flight[i].set_target {
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn find_active_copy(&self, engine_copy_id: u64) -> (res: Option<u64>)
        requires
            self.wf(),
    {
        let mut i: usize = 0;
        while i < self.active_copies.len()
            invariant
                self.wf(),
                0 <= i <= self.active_copies@.len(),
            decreases self.active_copies@.len() - i,
        {
            if self.active_copies[i].0 == engine_copy_id {
                return Some(self.active_copies[i].1);
            }
            i = i + 1;
        }
        None
    }

    fn upsert_active_copy(&mut self, engine_copy_id: u64, pool_copy_id: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).queue == old(self).queue,
            final(self).last_hot == old(self).last_hot,
            final(self).last_cold == old(self).last_cold,
            final(self).next_pool_id == old(self).next_pool_id,
            final(self).in_flight@ == old(self).in_flight@,
            final(self).deferred_hot.view() == old(self).deferred_hot.view(),
    {
        let mut i: usize = 0;
        while i < self.active_copies.len()
            invariant
                self.wf(),
                0 <= i <= self.active_copies@.len(),
                forall|k: int| 0 <= k < i ==> self.active_copies@[k].0 != engine_copy_id,
            decreases self.active_copies@.len() - i,
        {
            if self.active_copies[i].0 == engine_copy_id {
                self.active_copies.set(i, (engine_copy_id, pool_copy_id));
                return;
            }
            i = i + 1;
        }
        self.active_copies.push((engine_copy_id, pool_copy_id));
    }

    fn remove_active_copy(&mut self, engine_copy_id: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).queue == old(self).queue,
            final(self).last_hot == old(self).last_hot,
            final(self).last_cold == old(self).last_cold,
            final(self).next_pool_id == old(self).next_pool_id,
            final(self).in_flight@ == old(self).in_flight@,
            final(self).deferred_hot.view() == old(self).deferred_hot.view(),
    {
        let mut i: usize = 0;
        while i < self.active_copies.len()
            invariant
                self.wf(),
                0 <= i <= self.active_copies@.len(),
            decreases self.active_copies@.len() - i,
        {
            if self.active_copies[i].0 == engine_copy_id {
                self.active_copies.remove(i);
                return;
            }
            i = i + 1;
        }
    }

    fn upsert_in_flight(&mut self, record: InFlightRecord)
        requires
            old(self).wf(),
            record.remaining >= 1,
        ensures
            final(self).wf(),
            final(self).queue == old(self).queue,
            final(self).last_hot == old(self).last_hot,
            final(self).last_cold == old(self).last_cold,
            final(self).next_pool_id == old(self).next_pool_id,
            final(self).active_copies@ == old(self).active_copies@,
            final(self).deferred_hot.view() == old(self).deferred_hot.view(),
    {
        let mut i: usize = 0;
        while i < self.in_flight.len()
            invariant
                self.wf(),
                record.remaining >= 1,
                0 <= i <= self.in_flight@.len(),
                forall|k: int| 0 <= k < i ==> self.in_flight@[k].pool_id != record.pool_id,
            decreases self.in_flight@.len() - i,
        {
            if self.in_flight[i].pool_id == record.pool_id {
                self.in_flight.set(i, record);
                return;
            }
            i = i + 1;
        }
        self.in_flight.push(record);
    }

    fn remove_in_flight(&mut self, pool_id: u64) -> (res: Option<InFlightRecord>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).queue == old(self).queue,
            final(self).last_hot == old(self).last_hot,
            final(self).last_cold == old(self).last_cold,
            final(self).next_pool_id == old(self).next_pool_id,
            final(self).active_copies@ == old(self).active_copies@,
            final(self).deferred_hot.view() == old(self).deferred_hot.view(),
    {
        let mut i: usize = 0;
        while i < self.in_flight.len()
            invariant
                self.wf(),
                0 <= i <= self.in_flight@.len(),
            decreases self.in_flight@.len() - i,
        {
            if self.in_flight[i].pool_id == pool_id {
                let removed = self.in_flight.remove(i);
                return Some(removed);
            }
            i = i + 1;
        }
        None
    }

    fn snapshot(&self) -> (res: QueueSnapshot)
        requires
            self.wf(),
    {
        let mut in_flight: Vec<InFlightRecord> = Vec::new();
        let mut i: usize = 0;
        while i < self.in_flight.len()
            invariant
                0 <= i <= self.in_flight@.len(),
            decreases self.in_flight@.len() - i,
        {
            in_flight.push(self.in_flight[i]);
            i = i + 1;
        }

        let mut active_copies: Vec<(u64, u64)> = Vec::new();
        let mut j: usize = 0;
        while j < self.active_copies.len()
            invariant
                0 <= j <= self.active_copies@.len(),
            decreases self.active_copies@.len() - j,
        {
            active_copies.push(self.active_copies[j]);
            j = j + 1;
        }

        QueueSnapshot {
            queue: self.queue,
            last_engine_id: [self.last_hot, self.last_cold],
            next_pool_id: self.next_pool_id,
            in_flight,
            active_copies,
        }
    }
}

/// Specification predicate: unique `QueueId`s and every queue gate is well-formed.
spec fn queues_wf(v: Seq<QueueGate>) -> bool {
    &&& forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]).wf()
    &&& forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j ==> v[i].queue != v[j].queue
}

/// Specification predicate: unique `(queue, question)` keys in `open_questions`.
spec fn open_questions_wf(v: Seq<OpenQuestion>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j
            ==> !(v[i].queue == v[j].queue && v[i].question == v[j].question)
}

/// Specification predicate: unique `(queue, question)` keys in `displaced_questions`.
spec fn displaced_wf(v: Seq<(QueueId, u64)>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j
            ==> !(v[i].0 == v[j].0 && v[i].1 == v[j].1)
}

/// Specification predicate: no `(queue, question)` is simultaneously live and displaced.
spec fn questions_disjoint(
    open: Seq<OpenQuestion>,
    displaced: Seq<(QueueId, u64)>,
) -> bool {
    forall|i: int, j: int|
        0 <= i < open.len() && 0 <= j < displaced.len()
            ==> !(open[i].queue == displaced[j].0 && open[i].question == displaced[j].1)
}

/// Verified state machine owning per-queue dual-lane admission/reordering/translation and
/// cross-lease allocator question tracking.
#[derive(Debug)]
pub struct PoolGate {
    queues: Vec<QueueGate>,
    open_questions: Vec<OpenQuestion>,
    displaced_questions: Vec<(QueueId, u64)>,
    out: FifoQueue<PoolGateOutput>,
}

impl Default for PoolGate {
    fn default() -> Self {
        Self::new()
    }
}

impl PoolGate {
    /// Creates an empty [`PoolGate`].
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
    {
        Self {
            queues: Vec::new(),
            open_questions: Vec::new(),
            displaced_questions: Vec::new(),
            out: FifoQueue::new(),
        }
    }

    /// Inductive invariant: unique well-formed queues, unique live and displaced questions,
    /// strict disjointness between live and displaced questions, and a well-formed output queue.
    pub closed spec fn inv_spec(&self) -> bool {
        &&& queues_wf(self.queues@)
        &&& open_questions_wf(self.open_questions@)
        &&& displaced_wf(self.displaced_questions@)
        &&& questions_disjoint(self.open_questions@, self.displaced_questions@)
        &&& self.out.wf()
    }

    /// Whether `queue` currently has an unanswered allocator upcall targeting `arena` (or an
    /// untagged upcall conservatively covering every arena on `queue`).
    pub closed spec fn has_open_question_for_spec(&self, queue: QueueId, arena: u32) -> bool {
        exists|i: int|
            0 <= i < self.open_questions@.len()
                && (#[trigger] self.open_questions@[i]).queue == queue
                && (self.open_questions@[i].arena.is_none()
                    || self.open_questions@[i].arena == Some(arena))
    }

    /// Whether `queue` currently has an unanswered allocator upcall covering `arena`.
    pub fn has_open_question_for(&self, queue: QueueId, arena: u32) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.has_open_question_for_spec(queue, arena),
    {
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                0 <= i <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.open_questions@[k]).queue == queue
                        && (self.open_questions@[k].arena.is_none()
                            || self.open_questions@[k].arena == Some(arena))),
            decreases self.open_questions@.len() - i,
        {
            let q = self.open_questions[i];
            if queue_id_eq(q.queue, queue) {
                match q.arena {
                    None => return true,
                    Some(a) if a == arena => return true,
                    Some(_) => {}
                }
            }
            i = i + 1;
        }
        false
    }

    fn find_queue(&self, queue: QueueId) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.queues@.len() && self.queues@[idx as int].queue == queue,
                None => forall|k: int| 0 <= k < self.queues@.len() ==> self.queues@[k].queue != queue,
            },
    {
        let mut i: usize = 0;
        while i < self.queues.len()
            invariant
                self.inv(),
                0 <= i <= self.queues@.len(),
                forall|k: int| 0 <= k < i ==> self.queues@[k].queue != queue,
            decreases self.queues@.len() - i,
        {
            if queue_id_eq(self.queues[i].queue, queue) {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Whether `queue` has an admitted shrinking `Request::SetTarget` still converging.
    pub fn has_pending_set_target(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => self.queues[idx].has_pending_set_target(),
            None => false,
        }
    }

    /// Whether `queue` has any request buffered in `deferred_hot` (used by `is_quiet`).
    pub fn has_deferred(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => !self.queues[idx].deferred_hot.is_empty(),
            None => false,
        }
    }

    /// Returns `Some(true)` if `queue`'s front deferred request is an unblocked `Request::Import`,
    /// `Some(false)` if it is an unblocked online request, and `None` if empty or blocked.
    fn ready_deferred_kind(&self, queue: QueueId) -> Option<bool>
        requires
            self.inv(),
    {
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => return None,
        };
        if self.queues[idx].has_pending_set_target() {
            return None;
        }
        match self.queues[idx].deferred_hot.peek_front() {
            None => None,
            Some((_, Request::SetTarget { arena, .. })) => {
                if self.has_open_question_for(queue, *arena) {
                    None
                } else {
                    Some(false)
                }
            }
            Some((_, Request::Import { .. })) => Some(true),
            Some(_) => Some(false),
        }
    }

    /// Whether `queue` has an unblocked request waiting at the front of `deferred_hot`.
    pub fn has_ready_deferred(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        self.ready_deferred_kind(queue).is_some()
    }

    /// Whether `queue` has an unblocked online request at the front of `deferred_hot`.
    pub fn has_ready_online(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        match self.ready_deferred_kind(queue) {
            Some(false) => true,
            _ => false,
        }
    }

    /// Whether `queue` has an unblocked `Request::Import` at the front of `deferred_hot`.
    pub fn has_ready_import(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        match self.ready_deferred_kind(queue) {
            Some(true) => true,
            _ => false,
        }
    }

    /// Snapshot of currently displaced question IDs for handover boundary serialization.
    pub fn displaced_questions(&self) -> Vec<(QueueId, u64)>
        requires
            self.inv(),
    {
        let mut out: Vec<(QueueId, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < self.displaced_questions.len()
            invariant
                0 <= i <= self.displaced_questions@.len(),
            decreases self.displaced_questions@.len() - i,
        {
            out.push(self.displaced_questions[i]);
            i = i + 1;
        }
        out
    }

    /// Snapshot of one queue's gate state for handover boundary serialization.
    pub fn queue_snapshot(&self, queue: QueueId) -> Option<QueueSnapshot>
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => Some(self.queues[idx].snapshot()),
            None => None,
        }
    }

    /// Number of deferred hot requests currently buffered for `queue`.
    pub fn deferred_len(&self, queue: QueueId) -> usize
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => self.queues[idx].deferred_hot.len(),
            None => 0,
        }
    }

    /// Borrows the `index`-th deferred hot request buffered for `queue`, in FIFO order.
    pub fn deferred_at(&self, queue: QueueId, index: usize) -> Option<&(RequestId, Request)>
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => self.queues[idx].deferred_hot.get(index),
            None => None,
        }
    }

    fn remove_displaced(&mut self, queue: QueueId, question: u64) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            final(self).open_questions@ == old(self).open_questions@,
            final(self).out.view() == old(self).out.view(),
            forall|k: int|
                0 <= k < final(self).displaced_questions@.len()
                    ==> !(final(self).displaced_questions@[k].0 == queue
                        && final(self).displaced_questions@[k].1 == question),
    {
        let mut i: usize = 0;
        while i < self.displaced_questions.len()
            invariant
                self.inv(),
                0 <= i <= self.displaced_questions@.len(),
                forall|k: int|
                    0 <= k < i ==> !(self.displaced_questions@[k].0 == queue
                        && self.displaced_questions@[k].1 == question),
            decreases self.displaced_questions@.len() - i,
        {
            if queue_id_eq(self.displaced_questions[i].0, queue)
                && self.displaced_questions[i].1 == question
            {
                self.displaced_questions.remove(i);
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn insert_displaced_if_not_open(&mut self, queue: QueueId, question: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            final(self).open_questions@ == old(self).open_questions@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut oi: usize = 0;
        while oi < self.open_questions.len()
            invariant
                self.inv(),
                0 <= oi <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < oi ==> !(self.open_questions@[k].queue == queue
                        && self.open_questions@[k].question == question),
            decreases self.open_questions@.len() - oi,
        {
            if queue_id_eq(self.open_questions[oi].queue, queue)
                && self.open_questions[oi].question == question
            {
                return;
            }
            oi = oi + 1;
        }

        let mut di: usize = 0;
        while di < self.displaced_questions.len()
            invariant
                self.inv(),
                0 <= di <= self.displaced_questions@.len(),
                forall|k: int|
                    0 <= k < self.open_questions@.len() ==> !(self.open_questions@[k].queue
                        == queue && self.open_questions@[k].question == question),
                forall|k: int|
                    0 <= k < di ==> !(self.displaced_questions@[k].0 == queue
                        && self.displaced_questions@[k].1 == question),
            decreases self.displaced_questions@.len() - di,
        {
            if queue_id_eq(self.displaced_questions[di].0, queue)
                && self.displaced_questions[di].1 == question
            {
                return;
            }
            di = di + 1;
        }
        self.displaced_questions.push((queue, question));
    }

    fn upsert_open_question(&mut self, queue: QueueId, question: u64, arena: Option<u32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            final(self).out.view() == old(self).out.view(),
    {
        let _ = self.remove_displaced(queue, question);
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                self.queues@ == old(self).queues@,
                self.out.view() == old(self).out.view(),
                0 <= i <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < self.displaced_questions@.len()
                        ==> !(self.displaced_questions@[k].0 == queue
                            && self.displaced_questions@[k].1 == question),
                forall|k: int|
                    0 <= k < i ==> !(self.open_questions@[k].queue == queue
                        && self.open_questions@[k].question == question),
            decreases self.open_questions@.len() - i,
        {
            if queue_id_eq(self.open_questions[i].queue, queue)
                && self.open_questions[i].question == question
            {
                let entry = OpenQuestion {
                    queue,
                    question,
                    arena,
                };
                self.open_questions.set(i, entry);
                return;
            }
            i = i + 1;
        }
        self.open_questions.push(OpenQuestion {
            queue,
            question,
            arena,
        });
    }

    fn remove_open_question(&mut self, queue: QueueId, question: u64) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                0 <= i <= self.open_questions@.len(),
            decreases self.open_questions@.len() - i,
        {
            if queue_id_eq(self.open_questions[i].queue, queue)
                && self.open_questions[i].question == question
            {
                self.open_questions.remove(i);
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn admit_on(
        &mut self,
        idx: usize,
        queue: QueueId,
        lane: QueueLane,
        engine_id: RequestId,
        request: Request,
    )
        requires
            old(self).inv(),
            (idx as int) < old(self).queues@.len(),
            old(self).queues@[idx as int].queue == queue,
        ensures
            final(self).inv(),
            final(self).open_questions@ == old(self).open_questions@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
    {
        let mut q = self.queues.remove(idx);
        proof {
            assert(q.wf());
        }
        let pool_id_raw = if engine_id.0 >= q.next_pool_id {
            engine_id.0
        } else {
            q.next_pool_id
        };
        let pool_id = RequestId(pool_id_raw);
        q.next_pool_id = if pool_id_raw == u64::MAX {
            u64::MAX
        } else {
            pool_id_raw + 1
        };

        let remaining: usize = match &request {
            Request::Grow { items, .. } => {
                if items.len() > 1 {
                    items.len()
                } else {
                    1
                }
            }
            _ => 1,
        };
        let set_target = match &request {
            Request::SetTarget { .. } => true,
            _ => false,
        };

        let mut finish_copy: Option<u64> = None;
        let translated = match request {
            Request::Finish { copy, ok, after } => match q.find_active_copy(copy.0) {
                Some(pool_copy) => {
                    finish_copy = Some(copy.0);
                    Request::Finish {
                        copy: RequestId(pool_copy),
                        ok,
                        after,
                    }
                }
                None => Request::Finish { copy, ok, after },
            },
            other => other,
        };

        q.upsert_in_flight(InFlightRecord {
            pool_id: pool_id_raw,
            lane,
            engine_id,
            remaining,
            finish_copy,
            set_target,
        });

        self.queues.insert(idx, q);
        self.out.push_back(PoolGateOutput::Admit {
            queue,
            lane,
            engine_id,
            pool_id,
            request: translated,
        });
    }

    fn build_restored_queue(snap: QueueRestore) -> (res: QueueGate)
        ensures
            res.wf(),
            res.queue == snap.queue,
    {
        let mut q = QueueGate::new(snap.queue);
        q.last_hot = snap.last_engine_id[0];
        q.last_cold = snap.last_engine_id[1];
        q.next_pool_id = if snap.next_pool_id >= 1 {
            snap.next_pool_id
        } else {
            1
        };

        let mut i: usize = 0;
        while i < snap.in_flight.len()
            invariant
                q.wf(),
                q.queue == snap.queue,
                0 <= i <= snap.in_flight@.len(),
            decreases snap.in_flight@.len() - i,
        {
            let mut rec = snap.in_flight[i];
            if rec.remaining == 0 {
                rec.remaining = 1;
            }
            q.upsert_in_flight(rec);
            i = i + 1;
        }

        let mut j: usize = 0;
        while j < snap.active_copies.len()
            invariant
                q.wf(),
                q.queue == snap.queue,
                0 <= j <= snap.active_copies@.len(),
            decreases snap.active_copies@.len() - j,
        {
            let (engine_id, pool_id) = snap.active_copies[j];
            q.upsert_active_copy(engine_id, pool_id);
            j = j + 1;
        }

        // Reverse via O(n) pops then pop into FIFO so wire order is preserved without cloning
        // `Request` payloads inside Verus.
        let mut src = snap.deferred_hot;
        let mut rev: Vec<(RequestId, Request)> = Vec::new();
        while src.len() > 0
            decreases src@.len(),
        {
            if let Some(item) = src.pop() {
                rev.push(item);
            }
        }
        while rev.len() > 0
            invariant
                q.wf(),
                q.queue == snap.queue,
            decreases rev@.len(),
        {
            if let Some(item) = rev.pop() {
                q.deferred_hot.push_back(item);
            }
        }

        q
    }

    fn upsert_queue(&mut self, gate: QueueGate)
        requires
            old(self).inv(),
            gate.wf(),
        ensures
            final(self).inv(),
            final(self).open_questions@ == old(self).open_questions@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.queues.len()
            invariant
                self.inv(),
                gate.wf(),
                0 <= i <= self.queues@.len(),
                forall|k: int| 0 <= k < i ==> self.queues@[k].queue != gate.queue,
            decreases self.queues@.len() - i,
        {
            if queue_id_eq(self.queues[i].queue, gate.queue) {
                self.queues.set(i, gate);
                return;
            }
            i = i + 1;
        }
        self.queues.push(gate);
    }

    fn close_session(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        let mut qi: usize = 0;
        while qi < self.queues.len()
            invariant
                self.inv(),
                0 <= qi <= self.queues@.len(),
            decreases self.queues@.len() - qi,
        {
            if self.queues[qi].queue.0 == client {
                self.queues.remove(qi);
            } else {
                qi = qi + 1;
            }
        }

        let mut oi: usize = 0;
        while oi < self.open_questions.len()
            invariant
                self.inv(),
                0 <= oi <= self.open_questions@.len(),
            decreases self.open_questions@.len() - oi,
        {
            if self.open_questions[oi].queue.0 == client {
                self.open_questions.remove(oi);
            } else {
                oi = oi + 1;
            }
        }

        let mut di: usize = 0;
        while di < self.displaced_questions.len()
            invariant
                self.inv(),
                0 <= di <= self.displaced_questions@.len(),
            decreases self.displaced_questions@.len() - di,
        {
            if self.displaced_questions[di].0.0 == client {
                self.displaced_questions.remove(di);
            } else {
                di = di + 1;
            }
        }
    }

    fn submit_request(
        &mut self,
        queue: QueueId,
        lane: QueueLane,
        engine_id: RequestId,
        request: Request,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => return,
        };
        let last = if lane_is_hot(lane) {
            self.queues[idx].last_hot
        } else {
            self.queues[idx].last_cold
        };
        if engine_id.0 == 0 || engine_id.0 <= last {
            self.out.push_back(PoolGateOutput::Refuse {
                queue,
                lane,
                engine_id,
            });
            return;
        }

        let open_upcall = match &request {
            Request::SetTarget { arena, .. } => self.has_open_question_for(queue, *arena),
            _ => false,
        };
        let is_import = match &request {
            Request::Import { .. } => true,
            _ => false,
        };

        let mut q = self.queues.remove(idx);
        if lane_is_hot(lane) {
            q.last_hot = engine_id.0;
        } else {
            q.last_cold = engine_id.0;
        }
        let defer_hot = lane_is_hot(lane)
            && (!q.deferred_hot.is_empty()
                || q.has_pending_set_target()
                || is_import
                || open_upcall);
        if defer_hot {
            q.deferred_hot.push_back((engine_id, request));
            self.queues.insert(idx, q);
            return;
        }
        self.queues.insert(idx, q);
        self.admit_on(idx, queue, lane, engine_id, request);
    }

    fn release_deferred(&mut self, queue: QueueId, import: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        let kind = self.ready_deferred_kind(queue);
        let matches_kind = match kind {
            Some(is_import) => is_import == import,
            None => false,
        };
        if !matches_kind {
            return;
        }
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => return,
        };
        let mut q = self.queues.remove(idx);
        let popped = q.deferred_hot.pop_front();
        self.queues.insert(idx, q);
        if let Some((engine_id, request)) = popped {
            self.admit_on(idx, queue, QueueLane::Hot, engine_id, request);
        }
    }

    fn complete_request(
        &mut self,
        queue: QueueId,
        pool_id: RequestId,
        is_refused: bool,
        is_intermediate_follow: bool,
        is_copy: bool,
        default_lane: QueueLane,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        if pool_id.0 == 0 {
            self.out.push_back(PoolGateOutput::Deliver {
                queue,
                lane: QueueLane::Hot,
                wire_id: pool_id,
                finished: false,
            });
            return;
        }
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => {
                self.out.push_back(PoolGateOutput::Deliver {
                    queue,
                    lane: default_lane,
                    wire_id: pool_id,
                    finished: true,
                });
                return;
            }
        };

        let mut q = self.queues.remove(idx);
        let mut found: Option<usize> = None;
        let mut k: usize = 0;
        while k < q.in_flight.len()
            invariant
                q.wf(),
                0 <= k <= q.in_flight@.len(),
                match found {
                    Some(pos) => (pos as int) < q.in_flight@.len()
                        && q.in_flight@[pos as int].pool_id == pool_id.0,
                    None => true,
                },
            decreases q.in_flight@.len() - k,
        {
            if q.in_flight[k].pool_id == pool_id.0 {
                found = Some(k);
                break;
            }
            k = k + 1;
        }

        match found {
            Some(pos) => {
                let entry = q.in_flight[pos];
                let terminal = is_refused || (!is_intermediate_follow && entry.remaining <= 1);
                let finished = if terminal {
                    let done = q.in_flight.remove(pos);
                    if is_copy {
                        q.upsert_active_copy(done.engine_id.0, pool_id.0);
                    } else if !is_refused {
                        if let Some(engine_copy_id) = done.finish_copy {
                            q.remove_active_copy(engine_copy_id);
                        }
                    }
                    true
                } else {
                    if !is_intermediate_follow {
                        let updated = InFlightRecord {
                            pool_id: entry.pool_id,
                            lane: entry.lane,
                            engine_id: entry.engine_id,
                            remaining: entry.remaining - 1,
                            finish_copy: entry.finish_copy,
                            set_target: entry.set_target,
                        };
                        q.in_flight.set(pos, updated);
                    }
                    false
                };
                self.queues.insert(idx, q);
                self.out.push_back(PoolGateOutput::Deliver {
                    queue,
                    lane: entry.lane,
                    wire_id: entry.engine_id,
                    finished,
                });
            }
            None => {
                self.queues.insert(idx, q);
                self.out.push_back(PoolGateOutput::Deliver {
                    queue,
                    lane: default_lane,
                    wire_id: pool_id,
                    finished: true,
                });
            }
        }
    }

    fn displace_questions(&mut self, new_lessee: QueueId, arena: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                0 <= i <= self.open_questions@.len(),
            decreases self.open_questions@.len() - i,
        {
            let q = self.open_questions[i];
            let matches_arena = match q.arena {
                None => true,
                Some(a) => a == arena,
            };
            if !queue_id_eq(q.queue, new_lessee) && matches_arena {
                let removed = self.open_questions.remove(i);
                self.insert_displaced_if_not_open(removed.queue, removed.question);
                self.out.push_back(PoolGateOutput::DropQuestionToken {
                    queue: removed.queue,
                    question: removed.question,
                });
            } else {
                i = i + 1;
            }
        }
    }

    fn restore_queues(&mut self, queues: Vec<QueueRestore>, displaced: Vec<(QueueId, u64)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        self.queues = Vec::new();
        let mut src = queues;
        let mut rev: Vec<QueueRestore> = Vec::new();
        while src.len() > 0
            decreases src@.len(),
        {
            if let Some(item) = src.pop() {
                rev.push(item);
            }
        }
        while rev.len() > 0
            invariant
                self.inv(),
            decreases rev@.len(),
        {
            if let Some(item) = rev.pop() {
                let q = Self::build_restored_queue(item);
                self.upsert_queue(q);
            }
        }

        let mut j: usize = 0;
        while j < displaced.len()
            invariant
                self.inv(),
                0 <= j <= displaced@.len(),
            decreases displaced@.len() - j,
        {
            let (q, qid) = displaced[j];
            self.insert_displaced_if_not_open(q, qid);
            j = j + 1;
        }
    }
}

impl Machine for PoolGate {
    type Input = PoolGateInput;
    type Output = PoolGateOutput;

    open spec fn inv(&self) -> bool {
        self.inv_spec()
    }

    open spec fn spec_step(pre: Self, post: Self, _input: Self::Input) -> bool {
        pre.inv() && post.inv()
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            PoolGateInput::OpenQueue { queue } => {
                if self.find_queue(queue).is_none() {
                    self.queues.push(QueueGate::new(queue));
                }
            }
            PoolGateInput::CloseSession { client } => {
                self.close_session(client);
            }
            PoolGateInput::Submit {
                queue,
                lane,
                engine_id,
                request,
            } => {
                self.submit_request(queue, lane, engine_id, request);
            }
            PoolGateInput::ReleaseDeferred { queue, import } => {
                self.release_deferred(queue, import);
            }
            PoolGateInput::Complete {
                queue,
                pool_id,
                is_refused,
                is_intermediate_follow,
                is_copy,
                default_lane,
            } => {
                self.complete_request(
                    queue,
                    pool_id,
                    is_refused,
                    is_intermediate_follow,
                    is_copy,
                    default_lane,
                );
            }
            PoolGateInput::ClearEmptyGrow { queue, pool_id } => {
                if let Some(idx) = self.find_queue(queue) {
                    let mut q = self.queues.remove(idx);
                    let _ = q.remove_in_flight(pool_id.0);
                    self.queues.insert(idx, q);
                }
            }
            PoolGateInput::OpenQuestion {
                queue,
                question,
                arena,
            } => {
                self.upsert_open_question(queue, question, arena);
            }
            PoolGateInput::DisplaceQuestions { new_lessee, arena } => {
                self.displace_questions(new_lessee, arena);
            }
            PoolGateInput::ResolveQuestion { queue, question } => {
                let outcome = if self.remove_open_question(queue, question) {
                    QuestionOutcome::Live
                } else if self.remove_displaced(queue, question) {
                    QuestionOutcome::Displaced
                } else {
                    QuestionOutcome::Unknown
                };
                self.out
                    .push_back(PoolGateOutput::QuestionResolved { outcome });
            }
            PoolGateInput::ResetQuestions => {
                self.open_questions = Vec::new();
                self.displaced_questions = Vec::new();
            }
            PoolGateInput::RestoreQueues { queues, displaced } => {
                self.restore_queues(queues, displaced);
            }
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.out.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;
    use crate::storage::{GroupId, OwnerId};

    #[test]
    fn r1_monotonicity_deferral_and_lease_displacement() {
        let mut gate = PoolGate::new();
        let q1: QueueId = (1, 0);
        let q2: QueueId = (2, 0);
        gate.take(PoolGateInput::OpenQueue { queue: q1 });
        gate.take(PoolGateInput::OpenQueue { queue: q2 });

        // Open an upcall for q1 on arena 0; SetTarget on arena 0 must defer.
        gate.take(PoolGateInput::OpenQuestion {
            queue: q1,
            question: 10,
            arena: Some(0),
        });
        assert!(gate.has_open_question_for(q1, 0));
        gate.take(PoolGateInput::Submit {
            queue: q1,
            lane: QueueLane::Hot,
            engine_id: RequestId(1),
            request: Request::SetTarget {
                arena: 0,
                bytes: 4096,
            },
        });
        assert!(drain(&mut gate).is_empty());
        assert!(gate.has_deferred(q1));
        assert!(!gate.has_ready_deferred(q1));

        // Duplicate wire ID on hot lane is refused immediately without entering deferred_hot.
        gate.take(PoolGateInput::Submit {
            queue: q1,
            lane: QueueLane::Hot,
            engine_id: RequestId(1),
            request: Request::List,
        });
        assert_eq!(
            drain(&mut gate),
            vec![PoolGateOutput::Refuse {
                queue: q1,
                lane: QueueLane::Hot,
                engine_id: RequestId(1),
            }]
        );

        // Lease takeover by q2 displaces q1's open question and unblocks q1's deferred SetTarget.
        gate.take(PoolGateInput::DisplaceQuestions {
            new_lessee: q2,
            arena: 0,
        });
        assert_eq!(
            drain(&mut gate),
            vec![PoolGateOutput::DropQuestionToken {
                queue: q1,
                question: 10,
            }]
        );
        assert!(!gate.has_open_question_for(q1, 0));
        assert!(gate.has_ready_online(q1));

        // Late reply from q1 is absorbed once as Displaced; a second reply is Unknown.
        gate.take(PoolGateInput::ResolveQuestion {
            queue: q1,
            question: 10,
        });
        assert_eq!(
            drain(&mut gate),
            vec![PoolGateOutput::QuestionResolved {
                outcome: QuestionOutcome::Displaced,
            }]
        );
        gate.take(PoolGateInput::ResolveQuestion {
            queue: q1,
            question: 10,
        });
        assert_eq!(
            drain(&mut gate),
            vec![PoolGateOutput::QuestionResolved {
                outcome: QuestionOutcome::Unknown,
            }]
        );

        // Releasing the unblocked deferred SetTarget admits it with monotonic pool_id.
        gate.take(PoolGateInput::ReleaseDeferred {
            queue: q1,
            import: false,
        });
        let admitted = drain(&mut gate);
        assert_eq!(admitted.len(), 1);
        assert!(matches!(
            admitted[0],
            PoolGateOutput::Admit {
                queue: (1, 0),
                lane: QueueLane::Hot,
                engine_id: RequestId(1),
                pool_id: RequestId(1),
                ..
            }
        ));
        assert!(gate.has_pending_set_target(q1));

        // Completing SetTarget clears has_pending_set_target.
        gate.take(PoolGateInput::Complete {
            queue: q1,
            pool_id: RequestId(1),
            is_refused: false,
            is_intermediate_follow: false,
            is_copy: false,
            default_lane: QueueLane::Hot,
        });
        assert_eq!(
            drain(&mut gate),
            vec![PoolGateOutput::Deliver {
                queue: q1,
                lane: QueueLane::Hot,
                wire_id: RequestId(1),
                finished: true,
            }]
        );
        assert!(!gate.has_pending_set_target(q1));

        // Copy-ID translation survives a refused Finish and clears on settled Finish.
        gate.take(PoolGateInput::Submit {
            queue: q1,
            lane: QueueLane::Cold,
            engine_id: RequestId(1),
            request: Request::List,
        });
        let _ = drain(&mut gate); // pool_id = 2
        gate.take(PoolGateInput::Submit {
            queue: q1,
            lane: QueueLane::Hot,
            engine_id: RequestId(2),
            request: Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        });
        let _ = drain(&mut gate); // pool_id = 3
        gate.take(PoolGateInput::Complete {
            queue: q1,
            pool_id: RequestId(3),
            is_refused: false,
            is_intermediate_follow: false,
            is_copy: true,
            default_lane: QueueLane::Hot,
        });
        let _ = drain(&mut gate); // active_copies[2] = 3

        gate.take(PoolGateInput::Submit {
            queue: q1,
            lane: QueueLane::Hot,
            engine_id: RequestId(3),
            request: Request::Finish {
                copy: RequestId(2),
                ok: true,
                after: Vec::new(),
            },
        });
        assert!(matches!(
            drain(&mut gate)[0],
            PoolGateOutput::Admit {
                pool_id: RequestId(4),
                request: Request::Finish {
                    copy: RequestId(3),
                    ..
                },
                ..
            }
        ));
        // Refused Finish retains active_copies[2] = 3.
        gate.take(PoolGateInput::Complete {
            queue: q1,
            pool_id: RequestId(4),
            is_refused: true,
            is_intermediate_follow: false,
            is_copy: false,
            default_lane: QueueLane::Hot,
        });
        let _ = drain(&mut gate);
        gate.take(PoolGateInput::Submit {
            queue: q1,
            lane: QueueLane::Hot,
            engine_id: RequestId(4),
            request: Request::Finish {
                copy: RequestId(2),
                ok: true,
                after: Vec::new(),
            },
        });
        assert!(matches!(
            drain(&mut gate)[0],
            PoolGateOutput::Admit {
                pool_id: RequestId(5),
                request: Request::Finish {
                    copy: RequestId(3),
                    ..
                },
                ..
            }
        ));
        // Settled Finish clears active_copies[2].
        gate.take(PoolGateInput::Complete {
            queue: q1,
            pool_id: RequestId(5),
            is_refused: false,
            is_intermediate_follow: false,
            is_copy: false,
            default_lane: QueueLane::Hot,
        });
        let _ = drain(&mut gate);
        assert!(gate.queue_snapshot(q1).unwrap().active_copies.is_empty());
    }
}

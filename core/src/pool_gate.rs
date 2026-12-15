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
use crate::storage::{OwnerId, Request, RequestId};

verus! {

/// Arena conflict scope of a `Lane::Hot` request relative to in-flight shrinking
/// `Request::SetTarget` operations and earlier deferred hot-lane entries on the same queue pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestArenas {
    /// Request touches only the explicitly listed arena IDs and may proceed concurrently with
    /// pending `SetTarget` or deferred entries on disjoint arenas (subject to per-owner ordering).
    Only(Vec<u32>),
    /// Request may touch arbitrary or not-yet-resolved arenas and serializes behind every pending
    /// `SetTarget` and every earlier deferred entry on the queue.
    All,
}

/// Restored deferred hot-lane entry for [`QueueRestore`].
#[derive(Debug, PartialEq, Eq)]
pub struct DeferredRestore {
    pub engine_id: RequestId,
    pub request: Request,
    pub arenas: RequestArenas,
}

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
    pub set_target_arena: Option<u32>,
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
    pub deferred_hot: Vec<DeferredRestore>,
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
        arenas: RequestArenas,
        shrinking_set_target: bool,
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
struct DeferredHot {
    engine_id: RequestId,
    request: Request,
    arenas: RequestArenas,
}

#[derive(Debug)]
struct QueueGate {
    queue: QueueId,
    last_hot: u64,
    last_cold: u64,
    next_pool_id: u64,
    in_flight: Vec<InFlightRecord>,
    active_copies: Vec<(u64, u64)>,
    deferred_hot: Vec<DeferredHot>,
}

fn arenas_contains(v: &Vec<u32>, arena: u32) -> (res: bool)
    ensures
        res <==> exists|k: int| 0 <= k < v@.len() && v@[k] == arena,
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k] != arena,
        decreases v@.len() - i,
    {
        if v[i] == arena {
            return true;
        }
        i = i + 1;
    }
    false
}

fn arenas_conflict(a: &RequestArenas, b: &RequestArenas) -> bool {
    match (a, b) {
        (RequestArenas::Only(xs), RequestArenas::Only(ys)) => {
            let mut i: usize = 0;
            while i < xs.len()
                invariant
                    0 <= i <= xs@.len(),
                decreases xs@.len() - i,
            {
                if arenas_contains(ys, xs[i]) {
                    return true;
                }
                i = i + 1;
            }
            false
        }
        _ => true,
    }
}

fn request_mentions_owner(req: &Request, target: OwnerId) -> bool {
    match req {
        Request::Attach { owner, .. }
        | Request::Detach { owner, .. }
        | Request::Pin { owner, .. }
        | Request::Release { owner, .. }
        | Request::Commit { owner, .. }
        | Request::Clone { owner, .. }
        | Request::Lend { owner, .. }
        | Request::Load { owner, .. }
        | Request::Save { owner, .. }
        | Request::Restore { owner, .. }
        | Request::Replicate { owner, .. }
        | Request::Import { owner, .. }
        | Request::Take { owner, .. }
        | Request::SwapOut { owner, .. }
        | Request::Seal { owner, .. } => owner.0 == target.0,
        Request::Grow { items, .. } => {
            let mut i: usize = 0;
            while i < items.len()
                invariant
                    0 <= i <= items@.len(),
                decreases items@.len() - i,
            {
                if items[i].0.0 == target.0 {
                    return true;
                }
                i = i + 1;
            }
            false
        }
        _ => false,
    }
}

fn grow_mentions_owner_class(
    items: &Vec<(OwnerId, Vec<(u8, u32)>)>,
    target: OwnerId,
    class: u8,
) -> bool {
    let mut i: usize = 0;
    while i < items.len()
        invariant
            0 <= i <= items@.len(),
        decreases items@.len() - i,
    {
        if items[i].0.0 == target.0 {
            let reaches = &items[i].1;
            let mut j: usize = 0;
            while j < reaches.len()
                invariant
                    0 <= i < items@.len(),
                    reaches == &items@[i as int].1,
                    0 <= j <= reaches@.len(),
                decreases reaches@.len() - j,
            {
                if reaches[j].0 == class {
                    return true;
                }
                j = j + 1;
            }
        }
        i = i + 1;
    }
    false
}

fn owners_conflict(earlier: &Request, later: &Request) -> bool {
    match earlier {
        Request::Commit {
            owner,
            class,
            at: c_at,
            ..
        } => match later {
            // An earlier `Commit` publishes an already-placed block `< reach` (in `kv_ro` when
            // dual-arena), whereas a later `Grow` only allocates new positions `>= reach` (in
            // `kv_rw`). When their arenas are disjoint (`arenas_conflict == false`), they operate
            // on disjoint blocks and arenas so one owner's deferred `kv_ro` commit never stalls an
            // entire batched `kv_rw` decode step.
            Request::Grow { .. } => false,
            // `BufferPool::committed` touches only the single position `c_at` of `(owner, class)`,
            // whereas `BufferPool::release` / `withdraws_followed` operate only on `[r_at,
            // r_at + r_count)` of `(r_owner, r_class)`. When either their classes or position
            // intervals are disjoint (e.g. overwritten GDN `land_snapshot` publishing `idx + 1`
            // and releasing `prev + 1` with `prev != idx`, or sliding-window attention releasing
            // an older block), they commute on disjoint table entries so a deferred `kv_ro` commit
            // never traps `Release(kv_rw)` and transitively stalls a batched `kv_rw` decode `Grow`.
            Request::Release {
                owner: r_owner,
                class: r_class,
                at: r_at,
                count: r_count,
                ..
            } => {
                owner.0 == r_owner.0
                    && *class == *r_class
                    && *r_at <= *c_at
                    && (*c_at - *r_at) < *r_count
            }
            _ => request_mentions_owner(later, *owner),
        },
        Request::Release { owner, class, .. } => match later {
            // `BufferPool::grow_item` neither reads nor writes `owner.tables[class]` when `owner`'s
            // reaches omit `class`, so a deferred `Release` on `class` never stalls a batched
            // `Grow` that does not touch `class` for `owner`.
            Request::Grow { items, .. } => grow_mentions_owner_class(items, *owner, *class),
            _ => request_mentions_owner(later, *owner),
        },
        Request::Attach { owner, .. }
        | Request::Detach { owner, .. }
        | Request::Pin { owner, .. }
        | Request::Clone { owner, .. }
        | Request::Lend { owner, .. }
        | Request::Load { owner, .. }
        | Request::Save { owner, .. }
        | Request::Restore { owner, .. }
        | Request::Replicate { owner, .. }
        | Request::Import { owner, .. }
        | Request::Take { owner, .. }
        | Request::SwapOut { owner, .. }
        | Request::Seal { owner, .. } => request_mentions_owner(later, *owner),
        Request::Grow { items, .. } => {
            let mut i: usize = 0;
            while i < items.len()
                invariant
                    0 <= i <= items@.len(),
                decreases items@.len() - i,
            {
                if request_mentions_owner(later, items[i].0) {
                    return true;
                }
                i = i + 1;
            }
            false
        }
        _ => false,
    }
}

fn conflicts_with_deferred(earlier: &DeferredHot, later_req: &Request, later_arenas: &RequestArenas) -> bool {
    if owners_conflict(&earlier.request, later_req) {
        return true;
    }
    // A deferred `Release` / `Detach` / `Lend` (for example one parked strictly behind its own
    // owner's deferred `Commit(kv_ro)`) never allocates pages or raises an arena extent: unrelated
    // owners' `Grow` / `Import` / `Attach` / `Release` / `Detach` / `Lend` requests commute safely
    // without waiting behind it, while later `SetTarget` / `Evict` still observe strict arena order.
    let earlier_non_allocating_owner_op = matches!(
        &earlier.request,
        Request::Release { .. } | Request::Detach { .. } | Request::Lend { .. }
    );
    if earlier_non_allocating_owner_op
        && matches!(
            later_req,
            Request::Grow { .. }
                | Request::Import { .. }
                | Request::Attach { .. }
                | Request::Release { .. }
                | Request::Detach { .. }
                | Request::Lend { .. }
        )
    {
        return false;
    }
    arenas_conflict(&earlier.arenas, later_arenas)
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

/// Specification predicate: `v` contains a restored queue entry for `q`.
pub open spec fn restore_has_queue(v: Seq<QueueRestore>, q: QueueId) -> bool {
    exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).queue == q
}

/// Specification predicate: `v` contains `(q, qid)`.
pub open spec fn displaced_list_has(v: Seq<(QueueId, u64)>, q: QueueId, qid: u64) -> bool {
    exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]) == (q, qid)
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
    }

    spec fn has_in_flight_spec(&self, pool_id: u64) -> bool {
        exists|i: int| 0 <= i < self.in_flight@.len() && (#[trigger] self.in_flight@[i]).pool_id == pool_id
    }

    fn new(queue: QueueId) -> (res: Self)
        ensures
            res.wf(),
            res.queue == queue,
            res.last_hot == 0,
            res.last_cold == 0,
            res.next_pool_id == 1,
            res.in_flight@.len() == 0,
            res.deferred_hot@.len() == 0,
    {
        Self {
            queue,
            last_hot: 0,
            last_cold: 0,
            next_pool_id: 1,
            in_flight: Vec::new(),
            active_copies: Vec::new(),
            deferred_hot: Vec::new(),
        }
    }

    spec fn has_pending_set_target_spec(&self) -> bool {
        exists|i: int|
            0 <= i < self.in_flight@.len() && (#[trigger] self.in_flight@[i]).set_target_arena.is_some()
    }

    spec fn has_pending_set_target_for_spec(&self, arena: u32) -> bool {
        exists|i: int|
            0 <= i < self.in_flight@.len()
                && (#[trigger] self.in_flight@[i]).set_target_arena == Some(arena)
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
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.in_flight@[k]).set_target_arena.is_none(),
            decreases self.in_flight@.len() - i,
        {
            if self.in_flight[i].set_target_arena.is_some() {
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn has_pending_set_target_for(&self, arena: u32) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.has_pending_set_target_for_spec(arena),
    {
        let mut i: usize = 0;
        while i < self.in_flight.len()
            invariant
                self.wf(),
                0 <= i <= self.in_flight@.len(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.in_flight@[k]).set_target_arena != Some(arena),
            decreases self.in_flight@.len() - i,
        {
            if let Some(a) = self.in_flight[i].set_target_arena {
                if a == arena {
                    return true;
                }
            }
            i = i + 1;
        }
        false
    }

    fn has_pending_set_target_matching(&self, arenas: &RequestArenas) -> bool
        requires
            self.wf(),
    {
        match arenas {
            RequestArenas::All => self.has_pending_set_target(),
            RequestArenas::Only(v) => {
                let mut i: usize = 0;
                while i < self.in_flight.len()
                    invariant
                        self.wf(),
                        0 <= i <= self.in_flight@.len(),
                    decreases self.in_flight@.len() - i,
                {
                    if let Some(a) = self.in_flight[i].set_target_arena {
                        if arenas_contains(v, a) {
                            return true;
                        }
                    }
                    i = i + 1;
                }
                false
            }
        }
    }

    fn conflicts_with_deferred_prefix(
        &self,
        end: usize,
        req: &Request,
        arenas: &RequestArenas,
    ) -> bool
        requires
            self.wf(),
            end <= self.deferred_hot@.len(),
    {
        let mut j: usize = 0;
        while j < end
            invariant
                self.wf(),
                end <= self.deferred_hot@.len(),
                0 <= j <= end,
            decreases end - j,
        {
            if conflicts_with_deferred(&self.deferred_hot[j], req, arenas) {
                return true;
            }
            j = j + 1;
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
            final(self).deferred_hot@ == old(self).deferred_hot@,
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
            final(self).deferred_hot@ == old(self).deferred_hot@,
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
            final(self).deferred_hot@ == old(self).deferred_hot@,
            final(self).has_in_flight_spec(record.pool_id),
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
                proof {
                    assert(self.in_flight@[i as int].pool_id == record.pool_id);
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev_len = self.in_flight@.len();
        self.in_flight.push(record);
        proof {
            assert(self.in_flight@[prev_len as int].pool_id == record.pool_id);
        }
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
            final(self).deferred_hot@ == old(self).deferred_hot@,
            !final(self).has_in_flight_spec(pool_id),
    {
        let mut i: usize = 0;
        while i < self.in_flight.len()
            invariant
                self.wf(),
                0 <= i <= self.in_flight@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.in_flight@[k]).pool_id != pool_id,
            decreases self.in_flight@.len() - i,
        {
            if self.in_flight[i].pool_id == pool_id {
                let ghost prev = self.in_flight@;
                let removed = self.in_flight.remove(i);
                proof {
                    assert(!self.has_in_flight_spec(pool_id)) by {
                        if self.has_in_flight_spec(pool_id) {
                            let j = choose|j: int|
                                0 <= j < self.in_flight@.len()
                                    && (#[trigger] self.in_flight@[j]).pool_id == pool_id;
                            if j < i as int {
                                assert(prev[j].pool_id == pool_id);
                            } else {
                                assert(prev[j + 1].pool_id == pool_id);
                            }
                        }
                    };
                }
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

    /// Pending output queue view.
    pub closed spec fn out_view_spec(&self) -> Seq<PoolGateOutput> {
        self.out.view()
    }

    /// Whether `queue` is currently registered in `PoolGate`.
    pub closed spec fn has_queue_spec(&self, queue: QueueId) -> bool {
        exists|i: int| 0 <= i < self.queues@.len() && (#[trigger] self.queues@[i]).queue == queue
    }

    spec fn queue_idx_spec(&self, queue: QueueId) -> int {
        choose|i: int| 0 <= i < self.queues@.len() && (#[trigger] self.queues@[i]).queue == queue
    }

    /// Last accepted hot-lane wire request ID on `queue` (`0` if `queue` is absent).
    pub closed spec fn queue_last_hot_spec(&self, queue: QueueId) -> u64 {
        if self.has_queue_spec(queue) {
            self.queues@[self.queue_idx_spec(queue)].last_hot
        } else {
            0
        }
    }

    /// Last accepted cold-lane wire request ID on `queue` (`0` if `queue` is absent).
    pub closed spec fn queue_last_cold_spec(&self, queue: QueueId) -> u64 {
        if self.has_queue_spec(queue) {
            self.queues@[self.queue_idx_spec(queue)].last_cold
        } else {
            0
        }
    }

    /// Next internal `pool_id` counter on `queue` (`0` if `queue` is absent).
    pub closed spec fn queue_next_pool_id_spec(&self, queue: QueueId) -> u64 {
        if self.has_queue_spec(queue) {
            self.queues@[self.queue_idx_spec(queue)].next_pool_id
        } else {
            0
        }
    }

    /// Number of deferred hot-lane requests buffered on `queue` (`0` if `queue` is absent).
    pub closed spec fn queue_deferred_len_spec(&self, queue: QueueId) -> nat {
        if self.has_queue_spec(queue) {
            self.queues@[self.queue_idx_spec(queue)].deferred_hot@.len()
        } else {
            0
        }
    }

    /// Whether `pool_id` is currently tracked as in-flight on `queue`.
    pub closed spec fn queue_in_flight_contains_spec(&self, queue: QueueId, pool_id: u64) -> bool {
        self.has_queue_spec(queue)
            && self.queues@[self.queue_idx_spec(queue)].has_in_flight_spec(pool_id)
    }

    /// Whether `(queue, question)` is currently tracked as a live open allocator upcall.
    pub closed spec fn has_open_question_spec(&self, queue: QueueId, question: u64) -> bool {
        exists|i: int|
            0 <= i < self.open_questions@.len()
                && (#[trigger] self.open_questions@[i]).queue == queue
                && self.open_questions@[i].question == question
    }

    /// Whether `(queue, question)` is currently tracked as a lease-displaced allocator upcall.
    pub closed spec fn has_displaced_question_spec(&self, queue: QueueId, question: u64) -> bool {
        exists|i: int|
            0 <= i < self.displaced_questions@.len()
                && (#[trigger] self.displaced_questions@[i]).0 == queue
                && self.displaced_questions@[i].1 == question
    }

    proof fn lemma_same_views(a: Self, b: Self)
        ensures
            a.queues@ == b.queues@ ==> (
                forall|q: QueueId| a.has_queue_spec(q) <==> b.has_queue_spec(q)
            ) && (
                forall|q: QueueId| a.queue_last_hot_spec(q) == b.queue_last_hot_spec(q)
            ) && (
                forall|q: QueueId| a.queue_last_cold_spec(q) == b.queue_last_cold_spec(q)
            ) && (
                forall|q: QueueId| a.queue_next_pool_id_spec(q) == b.queue_next_pool_id_spec(q)
            ) && (
                forall|q: QueueId| a.queue_deferred_len_spec(q) == b.queue_deferred_len_spec(q)
            ) && (
                forall|q: QueueId, p: u64|
                    a.queue_in_flight_contains_spec(q, p) <==> b.queue_in_flight_contains_spec(q, p)
            ),
            a.open_questions@ == b.open_questions@ ==> (
                forall|q: QueueId, qid: u64|
                    a.has_open_question_spec(q, qid) <==> b.has_open_question_spec(q, qid)
            ),
            a.displaced_questions@ == b.displaced_questions@ ==> (
                forall|q: QueueId, qid: u64|
                    a.has_displaced_question_spec(q, qid) <==> b.has_displaced_question_spec(q, qid)
            ),
    {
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

    /// Whether `queue` has any admitted `Request::SetTarget` still in flight.
    pub fn has_pending_set_target(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => self.queues[idx].has_pending_set_target(),
            None => false,
        }
    }

    /// Whether `queue` has an admitted `Request::SetTarget` targeting `arena` still in flight.
    pub fn has_pending_set_target_for(&self, queue: QueueId, arena: u32) -> bool
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => self.queues[idx].has_pending_set_target_for(arena),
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

    fn blocked_by_live(
        &self,
        q: &QueueGate,
        request: &Request,
        arenas: &RequestArenas,
    ) -> bool
        requires
            self.inv(),
            q.wf(),
    {
        if q.has_pending_set_target_matching(arenas) {
            return true;
        }
        // Any `SetTarget` already queued in `deferred_hot` waited behind an earlier conflicting
        // operation on the same arena (which may have raised that arena's extent since submission),
        // so it waits for open upcalls on its arena to settle before releasing.
        if let Request::SetTarget { arena, .. } = request {
            if self.has_open_question_for(q.queue, *arena) {
                return true;
            }
        }
        false
    }

    /// Returns the index of the earliest deferred hot-lane request on `queue` that matches
    /// `import_filter` (`Some(true)` = `Request::Import`, `Some(false)` = online, `None` = any),
    /// is unblocked by live `SetTarget` / open upcalls on its arena(s), and conflicts with no
    /// earlier entry in `deferred_hot`.
    fn find_ready_deferred(&self, queue: QueueId, import_filter: Option<bool>) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(pos) => self.has_queue_spec(queue)
                    && (pos as int) < self.queues@[self.queue_idx_spec(queue)].deferred_hot@.len(),
                None => true,
            },
    {
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => return None,
        };
        proof {
            assert(self.has_queue_spec(queue));
            assert(self.queue_idx_spec(queue) == idx as int);
        }
        let q = &self.queues[idx];
        let mut i: usize = 0;
        while i < q.deferred_hot.len()
            invariant
                self.inv(),
                self.has_queue_spec(queue),
                self.queue_idx_spec(queue) == idx as int,
                q == &self.queues@[idx as int],
                0 <= i <= q.deferred_hot@.len(),
            decreases q.deferred_hot@.len() - i,
        {
            let entry = &q.deferred_hot[i];
            let is_imp = match &entry.request {
                Request::Import { .. } => true,
                _ => false,
            };
            let matches_kind = match import_filter {
                Some(want) => is_imp == want,
                None => true,
            };
            if matches_kind
                && !self.blocked_by_live(q, &entry.request, &entry.arenas)
                && !q.conflicts_with_deferred_prefix(i, &entry.request, &entry.arenas)
            {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Whether `queue` has any unblocked request waiting in `deferred_hot`.
    pub fn has_ready_deferred(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        self.find_ready_deferred(queue, None).is_some()
    }

    /// Whether `queue` has an unblocked online request waiting in `deferred_hot`.
    pub fn has_ready_online(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        self.find_ready_deferred(queue, Some(false)).is_some()
    }

    /// Whether `queue` has an unblocked `Request::Import` waiting in `deferred_hot`.
    pub fn has_ready_import(&self, queue: QueueId) -> bool
        requires
            self.inv(),
    {
        self.find_ready_deferred(queue, Some(true)).is_some()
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
    pub fn deferred_at(&self, queue: QueueId, index: usize) -> Option<(RequestId, &Request)>
        requires
            self.inv(),
    {
        match self.find_queue(queue) {
            Some(idx) => {
                if index < self.queues[idx].deferred_hot.len() {
                    let entry = &self.queues[idx].deferred_hot[index];
                    Some((entry.engine_id, &entry.request))
                } else {
                    None
                }
            }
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
            removed <==> old(self).has_displaced_question_spec(queue, question),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid) <==> (
                    old(self).has_displaced_question_spec(q, qid)
                        && !(q == queue && qid == question)
                ),
            forall|k: int|
                0 <= k < final(self).displaced_questions@.len()
                    ==> !(final(self).displaced_questions@[k].0 == queue
                        && final(self).displaced_questions@[k].1 == question),
    {
        let mut i: usize = 0;
        while i < self.displaced_questions.len()
            invariant
                self.inv(),
                self.displaced_questions@ == old(self).displaced_questions@,
                0 <= i <= self.displaced_questions@.len(),
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.displaced_questions@[k]).0 == queue
                        && self.displaced_questions@[k].1 == question),
            decreases self.displaced_questions@.len() - i,
        {
            if queue_id_eq(self.displaced_questions[i].0, queue)
                && self.displaced_questions[i].1 == question
            {
                let ghost prev = self.displaced_questions@;
                self.displaced_questions.remove(i);
                proof {
                    assert(prev[i as int].0 == queue && prev[i as int].1 == question);
                    assert forall|q: QueueId, qid: u64|
                        #[trigger] self.has_displaced_question_spec(q, qid) <==> (
                            old(self).has_displaced_question_spec(q, qid)
                                && !(q == queue && qid == question)
                        ) by {
                        if self.has_displaced_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < self.displaced_questions@.len()
                                    && (#[trigger] self.displaced_questions@[j]).0 == q
                                    && self.displaced_questions@[j].1 == qid;
                            let orig = if j < i as int { j } else { j + 1 };
                            assert(prev[orig].0 == q && prev[orig].1 == qid);
                            assert(orig != i as int);
                        }
                        if old(self).has_displaced_question_spec(q, qid)
                            && !(q == queue && qid == question)
                        {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0 == q
                                    && prev[j].1 == qid;
                            assert(j != i as int);
                            let idx = if j < i as int { j } else { j - 1 };
                            assert(self.displaced_questions@[idx].0 == q
                                && self.displaced_questions@[idx].1 == qid);
                        }
                    };
                }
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
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid) <==> (
                    old(self).has_displaced_question_spec(q, qid)
                        || (q == queue && qid == question
                            && !old(self).has_open_question_spec(queue, question))
                ),
    {
        let mut oi: usize = 0;
        while oi < self.open_questions.len()
            invariant
                self.inv(),
                self.open_questions@ == old(self).open_questions@,
                self.displaced_questions@ == old(self).displaced_questions@,
                0 <= oi <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < oi ==> !((#[trigger] self.open_questions@[k]).queue == queue
                        && self.open_questions@[k].question == question),
            decreases self.open_questions@.len() - oi,
        {
            if queue_id_eq(self.open_questions[oi].queue, queue)
                && self.open_questions[oi].question == question
            {
                proof {
                    assert(old(self).open_questions@[oi as int].queue == queue
                        && old(self).open_questions@[oi as int].question == question);
                }
                return;
            }
            oi = oi + 1;
        }

        let mut di: usize = 0;
        while di < self.displaced_questions.len()
            invariant
                self.inv(),
                self.open_questions@ == old(self).open_questions@,
                self.displaced_questions@ == old(self).displaced_questions@,
                0 <= di <= self.displaced_questions@.len(),
                !old(self).has_open_question_spec(queue, question),
                forall|k: int|
                    0 <= k < self.open_questions@.len() ==> !((#[trigger] self.open_questions@[k]).queue
                        == queue && self.open_questions@[k].question == question),
                forall|k: int|
                    0 <= k < di ==> !((#[trigger] self.displaced_questions@[k]).0 == queue
                        && self.displaced_questions@[k].1 == question),
            decreases self.displaced_questions@.len() - di,
        {
            if queue_id_eq(self.displaced_questions[di].0, queue)
                && self.displaced_questions[di].1 == question
            {
                proof {
                    assert(old(self).displaced_questions@[di as int].0 == queue
                        && old(self).displaced_questions@[di as int].1 == question);
                }
                return;
            }
            di = di + 1;
        }
        let ghost prev = self.displaced_questions@;
        self.displaced_questions.push((queue, question));
        proof {
            assert forall|q: QueueId, qid: u64|
                #[trigger] self.has_displaced_question_spec(q, qid) <==> (
                    old(self).has_displaced_question_spec(q, qid)
                        || (q == queue && qid == question
                            && !old(self).has_open_question_spec(queue, question))
                ) by {
                if self.has_displaced_question_spec(q, qid) {
                    let j = choose|j: int|
                        0 <= j < self.displaced_questions@.len()
                            && (#[trigger] self.displaced_questions@[j]).0 == q
                            && self.displaced_questions@[j].1 == qid;
                    if j < prev.len() {
                        assert(prev[j].0 == q && prev[j].1 == qid);
                    }
                }
                if old(self).has_displaced_question_spec(q, qid) {
                    let j = choose|j: int|
                        0 <= j < prev.len() && (#[trigger] prev[j]).0 == q && prev[j].1 == qid;
                    assert(self.displaced_questions@[j].0 == q
                        && self.displaced_questions@[j].1 == qid);
                } else if q == queue && qid == question {
                    assert(self.displaced_questions@[prev.len() as int].0 == q
                        && self.displaced_questions@[prev.len() as int].1 == qid);
                }
            };
        }
    }

    fn upsert_open_question(&mut self, queue: QueueId, question: u64, arena: Option<u32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            final(self).out.view() == old(self).out.view(),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_open_question_spec(q, qid) <==> (
                    old(self).has_open_question_spec(q, qid) || (q == queue && qid == question)
                ),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid) <==> (
                    old(self).has_displaced_question_spec(q, qid)
                        && !(q == queue && qid == question)
                ),
    {
        let _ = self.remove_displaced(queue, question);
        let ghost after_rm_disp = *self;
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                self.queues@ == old(self).queues@,
                self.open_questions@ == old(self).open_questions@,
                self.displaced_questions@ == after_rm_disp.displaced_questions@,
                forall|q: QueueId, qid: u64|
                    #[trigger] after_rm_disp.has_displaced_question_spec(q, qid) <==> (
                        old(self).has_displaced_question_spec(q, qid)
                            && !(q == queue && qid == question)
                    ),
                self.out.view() == old(self).out.view(),
                0 <= i <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < self.displaced_questions@.len()
                        ==> !(self.displaced_questions@[k].0 == queue
                            && self.displaced_questions@[k].1 == question),
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.open_questions@[k]).queue == queue
                        && self.open_questions@[k].question == question),
            decreases self.open_questions@.len() - i,
        {
            if queue_id_eq(self.open_questions[i].queue, queue)
                && self.open_questions[i].question == question
            {
                let ghost prev = self.open_questions@;
                let entry = OpenQuestion {
                    queue,
                    question,
                    arena,
                };
                self.open_questions.set(i, entry);
                proof {
                    Self::lemma_same_views(after_rm_disp, *self);
                    assert forall|q: QueueId, qid: u64|
                        #[trigger] self.has_open_question_spec(q, qid) <==> (
                            old(self).has_open_question_spec(q, qid)
                                || (q == queue && qid == question)
                        ) by {
                        if self.has_open_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < self.open_questions@.len()
                                    && (#[trigger] self.open_questions@[j]).queue == q
                                    && self.open_questions@[j].question == qid;
                            if j != i as int {
                                assert(prev[j].queue == q && prev[j].question == qid);
                            }
                        }
                        if old(self).has_open_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).queue == q
                                    && prev[j].question == qid;
                            assert(self.open_questions@[j].queue == q
                                && self.open_questions@[j].question == qid);
                        } else if q == queue && qid == question {
                            assert(self.open_questions@[i as int].queue == q
                                && self.open_questions@[i as int].question == qid);
                        }
                    };
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev = self.open_questions@;
        self.open_questions.push(OpenQuestion {
            queue,
            question,
            arena,
        });
        proof {
            Self::lemma_same_views(after_rm_disp, *self);
            assert forall|q: QueueId, qid: u64|
                #[trigger] self.has_open_question_spec(q, qid) <==> (
                    old(self).has_open_question_spec(q, qid) || (q == queue && qid == question)
                ) by {
                if self.has_open_question_spec(q, qid) {
                    let j = choose|j: int|
                        0 <= j < self.open_questions@.len()
                            && (#[trigger] self.open_questions@[j]).queue == q
                            && self.open_questions@[j].question == qid;
                    if j < prev.len() {
                        assert(prev[j].queue == q && prev[j].question == qid);
                    }
                }
                if old(self).has_open_question_spec(q, qid) {
                    let j = choose|j: int|
                        0 <= j < prev.len() && (#[trigger] prev[j]).queue == q
                            && prev[j].question == qid;
                    assert(self.open_questions@[j].queue == q
                        && self.open_questions@[j].question == qid);
                } else if q == queue && qid == question {
                    assert(self.open_questions@[prev.len() as int].queue == q
                        && self.open_questions@[prev.len() as int].question == qid);
                }
            };
        }
    }

    fn remove_open_question(&mut self, queue: QueueId, question: u64) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
            final(self).out.view() == old(self).out.view(),
            removed <==> old(self).has_open_question_spec(queue, question),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_open_question_spec(q, qid) <==> (
                    old(self).has_open_question_spec(q, qid) && !(q == queue && qid == question)
                ),
    {
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                self.open_questions@ == old(self).open_questions@,
                0 <= i <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.open_questions@[k]).queue == queue
                        && self.open_questions@[k].question == question),
            decreases self.open_questions@.len() - i,
        {
            if queue_id_eq(self.open_questions[i].queue, queue)
                && self.open_questions[i].question == question
            {
                let ghost prev = self.open_questions@;
                self.open_questions.remove(i);
                proof {
                    assert(prev[i as int].queue == queue && prev[i as int].question == question);
                    assert forall|q: QueueId, qid: u64|
                        #[trigger] self.has_open_question_spec(q, qid) <==> (
                            old(self).has_open_question_spec(q, qid)
                                && !(q == queue && qid == question)
                        ) by {
                        if self.has_open_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < self.open_questions@.len()
                                    && (#[trigger] self.open_questions@[j]).queue == q
                                    && self.open_questions@[j].question == qid;
                            let orig = if j < i as int { j } else { j + 1 };
                            assert(prev[orig].queue == q && prev[orig].question == qid);
                            assert(orig != i as int);
                        }
                        if old(self).has_open_question_spec(q, qid)
                            && !(q == queue && qid == question)
                        {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).queue == q
                                    && prev[j].question == qid;
                            assert(j != i as int);
                            let idx = if j < i as int { j } else { j - 1 };
                            assert(self.open_questions@[idx].queue == q
                                && self.open_questions@[idx].question == qid);
                        }
                    };
                }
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
            final(self).queues@.len() == old(self).queues@.len(),
            forall|k: int|
                0 <= k < final(self).queues@.len() && k != idx as int
                    ==> final(self).queues@[k] == old(self).queues@[k],
            final(self).queues@[idx as int].queue == queue,
            final(self).queues@[idx as int].last_hot == old(self).queues@[idx as int].last_hot,
            final(self).queues@[idx as int].last_cold == old(self).queues@[idx as int].last_cold,
            final(self).queues@[idx as int].deferred_hot@
                == old(self).queues@[idx as int].deferred_hot@,
            forall|q: QueueId| final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            final(self).out.view().len() == old(self).out.view().len() + 1,
            match final(self).out.view().last() {
                PoolGateOutput::Admit {
                    queue: oq,
                    lane: ol,
                    engine_id: oe,
                    pool_id,
                    ..
                } => oq == queue
                    && ol == lane
                    && oe == engine_id
                    && pool_id.0 >= engine_id.0
                    && pool_id.0 >= old(self).queues@[idx as int].next_pool_id
                    && final(self).queue_in_flight_contains_spec(queue, pool_id.0),
                _ => false,
            },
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
        let set_target_arena = match &request {
            Request::SetTarget { arena, .. } => Some(*arena),
            _ => None,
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
            set_target_arena,
        });

        self.queues.insert(idx, q);
        self.out.push_back(PoolGateOutput::Admit {
            queue,
            lane,
            engine_id,
            pool_id,
            request: translated,
        });
        proof {
            assert(self.queues@[idx as int].queue == queue);
            assert(self.has_queue_spec(queue));
            assert(self.queue_idx_spec(queue) == idx as int);
            assert forall|q0: QueueId| self.has_queue_spec(q0) <==> old(self).has_queue_spec(q0) by {
                if self.has_queue_spec(q0) {
                    let j = choose|j: int|
                        0 <= j < self.queues@.len() && (#[trigger] self.queues@[j]).queue == q0;
                    assert(old(self).queues@[j].queue == q0);
                }
                if old(self).has_queue_spec(q0) {
                    let j = choose|j: int|
                        0 <= j < old(self).queues@.len()
                            && (#[trigger] old(self).queues@[j]).queue == q0;
                    assert(self.queues@[j].queue == q0);
                }
            };
        }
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
        let mut rev: Vec<DeferredRestore> = Vec::new();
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
                q.deferred_hot.push(DeferredHot {
                    engine_id: item.engine_id,
                    request: item.request,
                    arenas: item.arenas,
                });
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
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> (
                    old(self).has_queue_spec(q) || q == gate.queue
                ),
    {
        let ghost gq = gate.queue;
        let mut i: usize = 0;
        while i < self.queues.len()
            invariant
                self.inv(),
                self.queues@ == old(self).queues@,
                gate.wf(),
                gate.queue == gq,
                0 <= i <= self.queues@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.queues@[k]).queue != gate.queue,
            decreases self.queues@.len() - i,
        {
            if queue_id_eq(self.queues[i].queue, gate.queue) {
                let ghost prev = self.queues@;
                self.queues.set(i, gate);
                proof {
                    assert forall|q: QueueId|
                        #[trigger] self.has_queue_spec(q) <==> (
                            old(self).has_queue_spec(q) || q == gq
                        ) by {
                        if self.has_queue_spec(q) {
                            let j = choose|j: int|
                                0 <= j < self.queues@.len()
                                    && (#[trigger] self.queues@[j]).queue == q;
                            if j != i as int {
                                assert(prev[j].queue == q);
                            }
                        }
                        if old(self).has_queue_spec(q) {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).queue == q;
                            assert(self.queues@[j].queue == q);
                        } else if q == gq {
                            assert(self.queues@[i as int].queue == q);
                        }
                    };
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev = self.queues@;
        self.queues.push(gate);
        proof {
            assert forall|q: QueueId|
                #[trigger] self.has_queue_spec(q) <==> (
                    old(self).has_queue_spec(q) || q == gq
                ) by {
                if self.has_queue_spec(q) {
                    let j = choose|j: int|
                        0 <= j < self.queues@.len() && (#[trigger] self.queues@[j]).queue == q;
                    if j < prev.len() {
                        assert(prev[j].queue == q);
                    }
                }
                if old(self).has_queue_spec(q) {
                    let j = choose|j: int|
                        0 <= j < prev.len() && (#[trigger] prev[j]).queue == q;
                    assert(self.queues@[j].queue == q);
                } else if q == gq {
                    assert(self.queues@[prev.len() as int].queue == q);
                }
            };
        }
    }

    fn close_session(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> (
                    old(self).has_queue_spec(q) && q.0 != client
                ),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_open_question_spec(q, qid) <==> (
                    old(self).has_open_question_spec(q, qid) && q.0 != client
                ),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid) <==> (
                    old(self).has_displaced_question_spec(q, qid) && q.0 != client
                ),
            final(self).out.view() == old(self).out.view(),
    {
        let mut qi: usize = 0;
        while qi < self.queues.len()
            invariant
                self.inv(),
                0 <= qi <= self.queues@.len(),
                self.open_questions@ == old(self).open_questions@,
                self.displaced_questions@ == old(self).displaced_questions@,
                self.out.view() == old(self).out.view(),
                forall|k: int| 0 <= k < qi ==> (#[trigger] self.queues@[k]).queue.0 != client,
                forall|q: QueueId|
                    q.0 != client ==> (
                        #[trigger] self.has_queue_spec(q) <==> old(self).has_queue_spec(q)
                    ),
            decreases self.queues@.len() - qi,
        {
            if self.queues[qi].queue.0 == client {
                let ghost prev = self.queues@;
                let ghost before = *self;
                self.queues.remove(qi);
                proof {
                    assert forall|q: QueueId|
                        q.0 != client implies (
                            #[trigger] self.has_queue_spec(q) <==> old(self).has_queue_spec(q)
                        ) by {
                        assert(before.has_queue_spec(q) <==> old(self).has_queue_spec(q));
                        if self.has_queue_spec(q) {
                            let j = choose|j: int|
                                0 <= j < self.queues@.len()
                                    && (#[trigger] self.queues@[j]).queue == q;
                            let orig = if j < qi as int { j } else { j + 1 };
                            assert(prev[orig].queue == q);
                        }
                        if before.has_queue_spec(q) {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).queue == q;
                            assert(j != qi as int);
                            let idx = if j < qi as int { j } else { j - 1 };
                            assert(self.queues@[idx].queue == q);
                        }
                    };
                }
            } else {
                qi = qi + 1;
            }
        }
        let ghost after_q = *self;

        let mut oi: usize = 0;
        while oi < self.open_questions.len()
            invariant
                self.inv(),
                0 <= oi <= self.open_questions@.len(),
                self.queues@ == after_q.queues@,
                self.displaced_questions@ == old(self).displaced_questions@,
                self.out.view() == old(self).out.view(),
                forall|k: int|
                    0 <= k < oi ==> (#[trigger] self.open_questions@[k]).queue.0 != client,
                forall|q: QueueId, qid: u64|
                    q.0 != client ==> (
                        #[trigger] self.has_open_question_spec(q, qid)
                            <==> old(self).has_open_question_spec(q, qid)
                    ),
            decreases self.open_questions@.len() - oi,
        {
            if self.open_questions[oi].queue.0 == client {
                let ghost prev = self.open_questions@;
                let ghost before = *self;
                self.open_questions.remove(oi);
                proof {
                    assert forall|q: QueueId, qid: u64|
                        q.0 != client implies (
                            #[trigger] self.has_open_question_spec(q, qid)
                                <==> old(self).has_open_question_spec(q, qid)
                        ) by {
                        assert(before.has_open_question_spec(q, qid)
                            <==> old(self).has_open_question_spec(q, qid));
                        if self.has_open_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < self.open_questions@.len()
                                    && (#[trigger] self.open_questions@[j]).queue == q
                                    && self.open_questions@[j].question == qid;
                            let orig = if j < oi as int { j } else { j + 1 };
                            assert(prev[orig].queue == q && prev[orig].question == qid);
                        }
                        if before.has_open_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).queue == q
                                    && prev[j].question == qid;
                            assert(j != oi as int);
                            let idx = if j < oi as int { j } else { j - 1 };
                            assert(self.open_questions@[idx].queue == q
                                && self.open_questions@[idx].question == qid);
                        }
                    };
                }
            } else {
                oi = oi + 1;
            }
        }
        let ghost after_o = *self;

        let mut di: usize = 0;
        while di < self.displaced_questions.len()
            invariant
                self.inv(),
                0 <= di <= self.displaced_questions@.len(),
                self.queues@ == after_q.queues@,
                self.open_questions@ == after_o.open_questions@,
                self.out.view() == old(self).out.view(),
                forall|k: int|
                    0 <= k < di ==> (#[trigger] self.displaced_questions@[k]).0.0 != client,
                forall|q: QueueId, qid: u64|
                    q.0 != client ==> (
                        #[trigger] self.has_displaced_question_spec(q, qid)
                            <==> old(self).has_displaced_question_spec(q, qid)
                    ),
            decreases self.displaced_questions@.len() - di,
        {
            if self.displaced_questions[di].0.0 == client {
                let ghost prev = self.displaced_questions@;
                let ghost before = *self;
                self.displaced_questions.remove(di);
                proof {
                    assert forall|q: QueueId, qid: u64|
                        q.0 != client implies (
                            #[trigger] self.has_displaced_question_spec(q, qid)
                                <==> old(self).has_displaced_question_spec(q, qid)
                        ) by {
                        assert(before.has_displaced_question_spec(q, qid)
                            <==> old(self).has_displaced_question_spec(q, qid));
                        if self.has_displaced_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < self.displaced_questions@.len()
                                    && (#[trigger] self.displaced_questions@[j]).0 == q
                                    && self.displaced_questions@[j].1 == qid;
                            let orig = if j < di as int { j } else { j + 1 };
                            assert(prev[orig].0 == q && prev[orig].1 == qid);
                        }
                        if before.has_displaced_question_spec(q, qid) {
                            let j = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0 == q
                                    && prev[j].1 == qid;
                            assert(j != di as int);
                            let idx = if j < di as int { j } else { j - 1 };
                            assert(self.displaced_questions@[idx].0 == q
                                && self.displaced_questions@[idx].1 == qid);
                        }
                    };
                }
            } else {
                di = di + 1;
            }
        }
        proof {
            Self::lemma_same_views(after_q, *self);
            Self::lemma_same_views(after_o, *self);
        }
    }

    fn submit_request(
        &mut self,
        queue: QueueId,
        lane: QueueLane,
        engine_id: RequestId,
        request: Request,
        arenas: RequestArenas,
        shrinking_set_target: bool,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).open_questions@ == old(self).open_questions@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
            forall|q: QueueId| final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            !old(self).has_queue_spec(queue) ==> final(self).out.view() == old(self).out.view(),
            old(self).has_queue_spec(queue) ==> {
                let last = match lane {
                    QueueLane::Hot => old(self).queue_last_hot_spec(queue),
                    QueueLane::Cold => old(self).queue_last_cold_spec(queue),
                };
                if engine_id.0 == 0 || engine_id.0 <= last {
                    final(self).queue_last_hot_spec(queue) == old(self).queue_last_hot_spec(queue)
                        && final(self).queue_last_cold_spec(queue)
                            == old(self).queue_last_cold_spec(queue)
                        && final(self).out.view() == old(self).out.view().push(
                            PoolGateOutput::Refuse {
                                queue,
                                lane,
                                engine_id,
                            },
                        )
                } else {
                    (match lane {
                        QueueLane::Hot => final(self).queue_last_hot_spec(queue) == engine_id.0
                            && final(self).queue_last_cold_spec(queue)
                                == old(self).queue_last_cold_spec(queue),
                        QueueLane::Cold => final(self).queue_last_cold_spec(queue) == engine_id.0
                            && final(self).queue_last_hot_spec(queue)
                                == old(self).queue_last_hot_spec(queue),
                    })
                        && ((lane == QueueLane::Hot
                            && final(self).queue_deferred_len_spec(queue)
                                == old(self).queue_deferred_len_spec(queue) + 1
                            && final(self).out.view() == old(self).out.view())
                            || (final(self).out.view().len() == old(self).out.view().len() + 1
                                && match final(self).out.view().last() {
                                    PoolGateOutput::Admit {
                                        queue: oq,
                                        lane: ol,
                                        engine_id: oe,
                                        pool_id,
                                        ..
                                    } => oq == queue
                                        && ol == lane
                                        && oe == engine_id
                                        && pool_id.0 >= engine_id.0
                                        && pool_id.0 >= old(self).queue_next_pool_id_spec(queue)
                                        && final(self).queue_in_flight_contains_spec(
                                            queue,
                                            pool_id.0,
                                        ),
                                    _ => false,
                                }))
                }
            },
    {
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => return,
        };
        proof {
            assert(self.has_queue_spec(queue));
            assert(self.queue_idx_spec(queue) == idx as int);
        }
        let last = if lane_is_hot(lane) {
            self.queues[idx].last_hot
        } else {
            self.queues[idx].last_cold
        };
        if engine_id.0 == 0 || engine_id.0 <= last {
            let ghost before = *self;
            self.out.push_back(PoolGateOutput::Refuse {
                queue,
                lane,
                engine_id,
            });
            proof {
                Self::lemma_same_views(before, *self);
            }
            return;
        }

        let open_upcall = if shrinking_set_target {
            match &request {
                Request::SetTarget { arena, .. } => self.has_open_question_for(queue, *arena),
                _ => false,
            }
        } else {
            false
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
            && (is_import
                || open_upcall
                || q.has_pending_set_target_matching(&arenas)
                || q.conflicts_with_deferred_prefix(q.deferred_hot.len(), &request, &arenas));
        if defer_hot {
            q.deferred_hot.push(DeferredHot {
                engine_id,
                request,
                arenas,
            });
            self.queues.insert(idx, q);
            proof {
                assert(self.queues@[idx as int].queue == queue);
                assert(self.has_queue_spec(queue));
                assert(self.queue_idx_spec(queue) == idx as int);
                assert forall|q0: QueueId| self.has_queue_spec(q0) <==> old(self).has_queue_spec(q0) by {
                    if self.has_queue_spec(q0) {
                        let j = choose|j: int|
                            0 <= j < self.queues@.len()
                                && (#[trigger] self.queues@[j]).queue == q0;
                        assert(old(self).queues@[j].queue == q0);
                    }
                    if old(self).has_queue_spec(q0) {
                        let j = choose|j: int|
                            0 <= j < old(self).queues@.len()
                                && (#[trigger] old(self).queues@[j]).queue == q0;
                        assert(self.queues@[j].queue == q0);
                    }
                };
            }
            return;
        }
        self.queues.insert(idx, q);
        self.admit_on(idx, queue, lane, engine_id, request);
        proof {
            assert(self.queues@[idx as int].queue == queue);
            assert(self.has_queue_spec(queue));
            assert(self.queue_idx_spec(queue) == idx as int);
            assert forall|q0: QueueId| self.has_queue_spec(q0) <==> old(self).has_queue_spec(q0) by {
                if self.has_queue_spec(q0) {
                    let j = choose|j: int|
                        0 <= j < self.queues@.len() && (#[trigger] self.queues@[j]).queue == q0;
                    assert(old(self).queues@[j].queue == q0);
                }
                if old(self).has_queue_spec(q0) {
                    let j = choose|j: int|
                        0 <= j < old(self).queues@.len()
                            && (#[trigger] old(self).queues@[j]).queue == q0;
                    assert(self.queues@[j].queue == q0);
                }
            };
        }
    }

    fn release_deferred(&mut self, queue: QueueId, import: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).open_questions@ == old(self).open_questions@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
            forall|q: QueueId| final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            (final(self).out.view() == old(self).out.view()
                && final(self).queue_deferred_len_spec(queue)
                    == old(self).queue_deferred_len_spec(queue))
                || (old(self).queue_deferred_len_spec(queue) > 0
                    && final(self).queue_deferred_len_spec(queue) + 1
                        == old(self).queue_deferred_len_spec(queue)
                    && final(self).out.view().len() == old(self).out.view().len() + 1
                    && match final(self).out.view().last() {
                        PoolGateOutput::Admit {
                            queue: oq,
                            lane: QueueLane::Hot,
                            pool_id,
                            ..
                        } => oq == queue
                            && final(self).queue_in_flight_contains_spec(queue, pool_id.0),
                        _ => false,
                    }),
    {
        let pos = match self.find_ready_deferred(queue, Some(import)) {
            Some(p) => p,
            None => return,
        };
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => return,
        };
        proof {
            assert(self.has_queue_spec(queue));
            assert(self.queue_idx_spec(queue) == idx as int);
            assert((pos as int) < self.queues@[idx as int].deferred_hot@.len());
        }
        let mut q = self.queues.remove(idx);
        let popped = q.deferred_hot.remove(pos);
        self.queues.insert(idx, q);
        self.admit_on(idx, queue, QueueLane::Hot, popped.engine_id, popped.request);
        proof {
            assert(self.queues@[idx as int].queue == queue);
            assert(self.has_queue_spec(queue));
            assert(self.queue_idx_spec(queue) == idx as int);
            assert forall|q0: QueueId| self.has_queue_spec(q0) <==> old(self).has_queue_spec(q0) by {
                if self.has_queue_spec(q0) {
                    let j = choose|j: int|
                        0 <= j < self.queues@.len()
                            && (#[trigger] self.queues@[j]).queue == q0;
                    assert(old(self).queues@[j].queue == q0);
                }
                if old(self).has_queue_spec(q0) {
                    let j = choose|j: int|
                        0 <= j < old(self).queues@.len()
                            && (#[trigger] old(self).queues@[j]).queue == q0;
                    assert(self.queues@[j].queue == q0);
                }
            };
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
            final(self).open_questions@ == old(self).open_questions@,
            final(self).displaced_questions@ == old(self).displaced_questions@,
            forall|q: QueueId| final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            final(self).out.view().len() == old(self).out.view().len() + 1,
            match final(self).out.view().last() {
                PoolGateOutput::Deliver {
                    queue: oq,
                    lane,
                    wire_id,
                    finished,
                } => oq == queue
                    && (pool_id.0 == 0 ==> (lane == QueueLane::Hot && wire_id == pool_id
                        && !finished))
                    && ((finished && pool_id.0 != 0)
                        ==> !final(self).queue_in_flight_contains_spec(queue, pool_id.0))
                    && ((is_refused && pool_id.0 != 0) ==> finished),
                _ => false,
            },
    {
        if pool_id.0 == 0 {
            let ghost before = *self;
            self.out.push_back(PoolGateOutput::Deliver {
                queue,
                lane: QueueLane::Hot,
                wire_id: pool_id,
                finished: false,
            });
            proof {
                Self::lemma_same_views(before, *self);
            }
            return;
        }
        let idx = match self.find_queue(queue) {
            Some(i) => i,
            None => {
                let ghost before = *self;
                self.out.push_back(PoolGateOutput::Deliver {
                    queue,
                    lane: default_lane,
                    wire_id: pool_id,
                    finished: true,
                });
                proof {
                    Self::lemma_same_views(before, *self);
                }
                return;
            }
        };

        let mut q = self.queues.remove(idx);
        let mut found: Option<usize> = None;
        let mut k: usize = 0;
        while k < q.in_flight.len() && found.is_none()
            invariant
                q.wf(),
                0 <= k <= q.in_flight@.len(),
                match found {
                    Some(pos) => (pos as int) < q.in_flight@.len()
                        && q.in_flight@[pos as int].pool_id == pool_id.0,
                    None => forall|m: int|
                        0 <= m < k ==> (#[trigger] q.in_flight@[m]).pool_id != pool_id.0,
                },
            decreases q.in_flight@.len() - k,
        {
            if q.in_flight[k].pool_id == pool_id.0 {
                found = Some(k);
            }
            k = k + 1;
        }

        match found {
            Some(pos) => {
                let entry = q.in_flight[pos];
                let terminal = is_refused || (!is_intermediate_follow && entry.remaining <= 1);
                let finished = if terminal {
                    let ghost prev_inf = q.in_flight@;
                    let done = q.in_flight.remove(pos);
                    proof {
                        assert(!q.has_in_flight_spec(pool_id.0)) by {
                            if q.has_in_flight_spec(pool_id.0) {
                                let j = choose|j: int|
                                    0 <= j < q.in_flight@.len()
                                        && (#[trigger] q.in_flight@[j]).pool_id == pool_id.0;
                                let orig = if j < pos as int { j } else { j + 1 };
                                assert(prev_inf[orig].pool_id == pool_id.0);
                                assert(orig != pos as int);
                            }
                        };
                    }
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
                            set_target_arena: entry.set_target_arena,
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
                proof {
                    assert(self.queues@[idx as int].queue == queue);
                    assert(self.has_queue_spec(queue));
                    assert(self.queue_idx_spec(queue) == idx as int);
                    assert forall|q0: QueueId| self.has_queue_spec(q0) <==> old(self).has_queue_spec(q0) by {
                        if self.has_queue_spec(q0) {
                            let j = choose|j: int|
                                0 <= j < self.queues@.len()
                                    && (#[trigger] self.queues@[j]).queue == q0;
                            assert(old(self).queues@[j].queue == q0);
                        }
                        if old(self).has_queue_spec(q0) {
                            let j = choose|j: int|
                                0 <= j < old(self).queues@.len()
                                    && (#[trigger] old(self).queues@[j]).queue == q0;
                            assert(self.queues@[j].queue == q0);
                        }
                    };
                }
            }
            None => {
                proof {
                    assert(!q.has_in_flight_spec(pool_id.0));
                }
                self.queues.insert(idx, q);
                self.out.push_back(PoolGateOutput::Deliver {
                    queue,
                    lane: default_lane,
                    wire_id: pool_id,
                    finished: true,
                });
                proof {
                    assert(self.queues@[idx as int].queue == queue);
                    assert(self.has_queue_spec(queue));
                    assert(self.queue_idx_spec(queue) == idx as int);
                    assert forall|q0: QueueId| self.has_queue_spec(q0) <==> old(self).has_queue_spec(q0) by {
                        if self.has_queue_spec(q0) {
                            let j = choose|j: int|
                                0 <= j < self.queues@.len()
                                    && (#[trigger] self.queues@[j]).queue == q0;
                            assert(old(self).queues@[j].queue == q0);
                        }
                        if old(self).has_queue_spec(q0) {
                            let j = choose|j: int|
                                0 <= j < old(self).queues@.len()
                                    && (#[trigger] old(self).queues@[j]).queue == q0;
                            assert(self.queues@[j].queue == q0);
                        }
                    };
                }
            }
        }
    }

    fn displace_questions(&mut self, new_lessee: QueueId, arena: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).queues@ == old(self).queues@,
            forall|q: QueueId| q != new_lessee ==> !final(self).has_open_question_for_spec(q, arena),
            forall|q: QueueId, qid: u64|
                (old(self).has_open_question_spec(q, qid)
                    && !final(self).has_open_question_spec(q, qid))
                    ==> final(self).has_displaced_question_spec(q, qid),
            final(self).out.view().len() >= old(self).out.view().len(),
            final(self).out.view().subrange(0, old(self).out.view().len() as int)
                == old(self).out.view(),
            forall|idx: int|
                old(self).out.view().len() <= idx < final(self).out.view().len() ==> match #[trigger] final(self).out.view()[idx] {
                    PoolGateOutput::DropQuestionToken { queue, .. } => queue != new_lessee,
                    _ => false,
                },
    {
        let ghost out_before = old(self).out.view();
        let mut i: usize = 0;
        while i < self.open_questions.len()
            invariant
                self.inv(),
                self.queues@ == old(self).queues@,
                0 <= i <= self.open_questions@.len(),
                forall|k: int|
                    0 <= k < i ==> {
                        let e = #[trigger] self.open_questions@[k];
                        e.queue == new_lessee
                            || !(e.arena.is_none() || e.arena == Some(arena))
                    },
                forall|q: QueueId, qid: u64|
                    (old(self).has_open_question_spec(q, qid)
                        && !self.has_open_question_spec(q, qid))
                        ==> self.has_displaced_question_spec(q, qid),
                self.out.view().len() >= out_before.len(),
                self.out.view().subrange(0, out_before.len() as int) == out_before,
                forall|idx: int|
                    out_before.len() <= idx < self.out.view().len() ==> match #[trigger] self.out.view()[idx] {
                        PoolGateOutput::DropQuestionToken { queue, .. } => queue != new_lessee,
                        _ => false,
                    },
            decreases self.open_questions@.len() - i,
        {
            let q = self.open_questions[i];
            let matches_arena = match q.arena {
                None => true,
                Some(a) => a == arena,
            };
            if !queue_id_eq(q.queue, new_lessee) && matches_arena {
                let ghost before = *self;
                let ghost prev_open = self.open_questions@;
                let ghost prev_out = self.out.view();
                let removed = self.open_questions.remove(i);
                let ghost after_rm = *self;
                proof {
                    assert(!after_rm.has_open_question_spec(removed.queue, removed.question)) by {
                        if after_rm.has_open_question_spec(removed.queue, removed.question) {
                            let j = choose|j: int|
                                0 <= j < after_rm.open_questions@.len()
                                    && (#[trigger] after_rm.open_questions@[j]).queue
                                        == removed.queue
                                    && after_rm.open_questions@[j].question == removed.question;
                            let orig = if j < i as int { j } else { j + 1 };
                            assert(prev_open[orig].queue == removed.queue
                                && prev_open[orig].question == removed.question);
                            assert(orig != i as int);
                        }
                    };
                }
                self.insert_displaced_if_not_open(removed.queue, removed.question);
                let ghost after_ins = *self;
                self.out.push_back(PoolGateOutput::DropQuestionToken {
                    queue: removed.queue,
                    question: removed.question,
                });
                proof {
                    Self::lemma_same_views(before, after_rm);
                    Self::lemma_same_views(after_ins, *self);
                    assert(self.out.view().subrange(0, out_before.len() as int) =~= out_before);
                    assert forall|idx: int|
                        out_before.len() <= idx < self.out.view().len() implies match #[trigger] self.out.view()[idx] {
                            PoolGateOutput::DropQuestionToken { queue, .. } => queue != new_lessee,
                            _ => false,
                        } by {
                        if idx < prev_out.len() {
                            assert(self.out.view()[idx] == prev_out[idx]);
                        }
                    };
                    assert forall|qq: QueueId, qid: u64|
                        (old(self).has_open_question_spec(qq, qid)
                            && !self.has_open_question_spec(qq, qid))
                            implies self.has_displaced_question_spec(qq, qid) by {
                        if qq == removed.queue && qid == removed.question {
                            assert(after_ins.has_displaced_question_spec(qq, qid));
                        } else if before.has_open_question_spec(qq, qid) {
                            let j = choose|j: int|
                                0 <= j < prev_open.len()
                                    && (#[trigger] prev_open[j]).queue == qq
                                    && prev_open[j].question == qid;
                            assert(j != i as int);
                            let idx = if j < i as int { j } else { j - 1 };
                            assert(self.open_questions@[idx].queue == qq
                                && self.open_questions@[idx].question == qid);
                            assert(self.has_open_question_spec(qq, qid));
                        } else {
                            assert(before.has_displaced_question_spec(qq, qid));
                            assert(after_rm.has_displaced_question_spec(qq, qid));
                            assert(after_ins.has_displaced_question_spec(qq, qid));
                        }
                    };
                }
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
            final(self).open_questions@ == old(self).open_questions@,
            final(self).out.view() == old(self).out.view(),
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> restore_has_queue(queues@, q),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid) <==> (
                    old(self).has_displaced_question_spec(q, qid)
                        || (!old(self).has_open_question_spec(q, qid)
                            && displaced_list_has(displaced@, q, qid))
                ),
    {
        let ghost orig_queues = queues@;
        self.queues = Vec::new();
        let mut src = queues;
        let mut rev: Vec<QueueRestore> = Vec::new();
        while src.len() > 0
            invariant
                forall|q: QueueId|
                    #[trigger] restore_has_queue(orig_queues, q)
                        <==> (restore_has_queue(src@, q) || restore_has_queue(rev@, q)),
            decreases src@.len(),
        {
            let ghost prev_src = src@;
            let ghost prev_rev = rev@;
            if let Some(item) = src.pop() {
                let ghost item_q = item.queue;
                rev.push(item);
                proof {
                    assert forall|q: QueueId|
                        #[trigger] restore_has_queue(orig_queues, q)
                            <==> (restore_has_queue(src@, q) || restore_has_queue(rev@, q)) by {
                        assert((restore_has_queue(src@, q) || restore_has_queue(rev@, q))
                            <==> (restore_has_queue(prev_src, q) || restore_has_queue(prev_rev, q)))
                        by {
                            if restore_has_queue(src@, q) {
                                let i = choose|i: int|
                                    0 <= i < src@.len() && (#[trigger] src@[i]).queue == q;
                                assert(prev_src[i].queue == q);
                            }
                            if restore_has_queue(rev@, q) {
                                let i = choose|i: int|
                                    0 <= i < rev@.len() && (#[trigger] rev@[i]).queue == q;
                                if i < prev_rev.len() {
                                    assert(prev_rev[i].queue == q);
                                } else {
                                    assert(q == item_q);
                                    assert(prev_src[prev_src.len() - 1].queue == q);
                                }
                            }
                            if restore_has_queue(prev_src, q) {
                                let i = choose|i: int|
                                    0 <= i < prev_src.len() && (#[trigger] prev_src[i]).queue == q;
                                if i < src@.len() {
                                    assert(src@[i].queue == q);
                                } else {
                                    assert(rev@[prev_rev.len() as int].queue == q);
                                }
                            }
                            if restore_has_queue(prev_rev, q) {
                                let i = choose|i: int|
                                    0 <= i < prev_rev.len() && (#[trigger] prev_rev[i]).queue == q;
                                assert(rev@[i].queue == q);
                            }
                        };
                    };
                }
            }
        }
        while rev.len() > 0
            invariant
                self.inv(),
                self.open_questions@ == old(self).open_questions@,
                self.displaced_questions@ == old(self).displaced_questions@,
                self.out.view() == old(self).out.view(),
                forall|q: QueueId|
                    #[trigger] restore_has_queue(orig_queues, q)
                        <==> (self.has_queue_spec(q) || restore_has_queue(rev@, q)),
            decreases rev@.len(),
        {
            let ghost prev_rev = rev@;
            let ghost before = *self;
            if let Some(item) = rev.pop() {
                let ghost item_q = item.queue;
                let q = Self::build_restored_queue(item);
                self.upsert_queue(q);
                proof {
                    assert forall|q0: QueueId|
                        #[trigger] restore_has_queue(orig_queues, q0)
                            <==> (self.has_queue_spec(q0) || restore_has_queue(rev@, q0)) by {
                        assert((self.has_queue_spec(q0) || restore_has_queue(rev@, q0))
                            <==> (before.has_queue_spec(q0) || restore_has_queue(prev_rev, q0))) by {
                            if restore_has_queue(rev@, q0) {
                                let i = choose|i: int|
                                    0 <= i < rev@.len() && (#[trigger] rev@[i]).queue == q0;
                                assert(prev_rev[i].queue == q0);
                            }
                            if q0 == item_q {
                                assert(prev_rev[prev_rev.len() - 1].queue == q0);
                            }
                            if restore_has_queue(prev_rev, q0) {
                                let i = choose|i: int|
                                    0 <= i < prev_rev.len()
                                        && (#[trigger] prev_rev[i]).queue == q0;
                                if i < rev@.len() {
                                    assert(rev@[i].queue == q0);
                                } else {
                                    assert(q0 == item_q);
                                }
                            }
                        };
                    };
                }
            }
        }

        let ghost after_q = *self;
        proof {
            Self::lemma_same_views(*old(self), after_q);
        }
        let mut j: usize = 0;
        while j < displaced.len()
            invariant
                self.inv(),
                self.queues@ == after_q.queues@,
                self.open_questions@ == old(self).open_questions@,
                self.out.view() == old(self).out.view(),
                0 <= j <= displaced@.len(),
                forall|q: QueueId, qid: u64|
                    #[trigger] self.has_displaced_question_spec(q, qid) <==> (
                        old(self).has_displaced_question_spec(q, qid)
                            || (!old(self).has_open_question_spec(q, qid)
                                && displaced_list_has(displaced@.subrange(0, j as int), q, qid))
                    ),
            decreases displaced@.len() - j,
        {
            let ghost before = *self;
            let (q, qid) = displaced[j];
            self.insert_displaced_if_not_open(q, qid);
            j = j + 1;
            proof {
                Self::lemma_same_views(*old(self), before);
                assert forall|q0: QueueId, qid0: u64|
                    #[trigger] self.has_displaced_question_spec(q0, qid0) <==> (
                        old(self).has_displaced_question_spec(q0, qid0)
                            || (!old(self).has_open_question_spec(q0, qid0)
                                && displaced_list_has(displaced@.subrange(0, j as int), q0, qid0))
                    ) by {
                    assert(before.has_displaced_question_spec(q0, qid0) <==> (
                        old(self).has_displaced_question_spec(q0, qid0)
                            || (!old(self).has_open_question_spec(q0, qid0)
                                && displaced_list_has(
                                    displaced@.subrange(0, (j - 1) as int),
                                    q0,
                                    qid0,
                                ))
                    ));
                    assert(displaced_list_has(displaced@.subrange(0, j as int), q0, qid0)
                        <==> (displaced_list_has(
                            displaced@.subrange(0, (j - 1) as int),
                            q0,
                            qid0,
                        ) || (q0 == q && qid0 == qid))) by {
                        if displaced_list_has(displaced@.subrange(0, j as int), q0, qid0) {
                            let i = choose|i: int|
                                0 <= i < j && (#[trigger] displaced@.subrange(0, j as int)[i])
                                    == (q0, qid0);
                            if i < j - 1 {
                                assert(displaced@.subrange(0, (j - 1) as int)[i] == (q0, qid0));
                            }
                        }
                        if displaced_list_has(displaced@.subrange(0, (j - 1) as int), q0, qid0) {
                            let i = choose|i: int|
                                0 <= i < j - 1
                                    && (#[trigger] displaced@.subrange(0, (j - 1) as int)[i])
                                        == (q0, qid0);
                            assert(displaced@.subrange(0, j as int)[i] == (q0, qid0));
                        } else if q0 == q && qid0 == qid {
                            assert(displaced@.subrange(0, j as int)[(j - 1) as int] == (q0, qid0));
                        }
                    };
                };
            }
        }
        proof {
            assert(displaced@.subrange(0, displaced@.len() as int) =~= displaced@);
            Self::lemma_same_views(after_q, *self);
        }
    }
    fn open_queue(&mut self, queue: QueueId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> (
                    old(self).has_queue_spec(q) || q == queue
                ),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_open_question_spec(q, qid)
                    <==> old(self).has_open_question_spec(q, qid),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid)
                    <==> old(self).has_displaced_question_spec(q, qid),
            final(self).out_view_spec() == old(self).out_view_spec(),
    {
        let ghost pre = *self;
        if self.find_queue(queue).is_none() {
            let ghost prev = self.queues@;
            self.queues.push(QueueGate::new(queue));
            proof {
                Self::lemma_same_views(pre, *self);
                assert forall|q: QueueId|
                    self.has_queue_spec(q) <==> (pre.has_queue_spec(q) || q == queue) by {
                    if self.has_queue_spec(q) {
                        let j = choose|j: int|
                            0 <= j < self.queues@.len()
                                && (#[trigger] self.queues@[j]).queue == q;
                        if j < prev.len() {
                            assert(prev[j].queue == q);
                        }
                    }
                    if pre.has_queue_spec(q) {
                        let j = choose|j: int|
                            0 <= j < prev.len() && (#[trigger] prev[j]).queue == q;
                        assert(self.queues@[j].queue == q);
                    } else if q == queue {
                        assert(self.queues@[prev.len() as int].queue == q);
                    }
                };
            }
        } else {
            proof {
                assert(pre.has_queue_spec(queue));
                Self::lemma_same_views(pre, *self);
            }
        }
    }

    fn clear_empty_grow(&mut self, queue: QueueId, pool_id: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            !final(self).queue_in_flight_contains_spec(queue, pool_id.0),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_open_question_spec(q, qid)
                    <==> old(self).has_open_question_spec(q, qid),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid)
                    <==> old(self).has_displaced_question_spec(q, qid),
            final(self).out_view_spec() == old(self).out_view_spec(),
    {
        let ghost pre = *self;
        if let Some(idx) = self.find_queue(queue) {
            let mut q = self.queues.remove(idx);
            let _ = q.remove_in_flight(pool_id.0);
            self.queues.insert(idx, q);
            proof {
                Self::lemma_same_views(pre, *self);
                assert(self.queues@[idx as int].queue == queue);
                assert(self.has_queue_spec(queue));
                assert(self.queue_idx_spec(queue) == idx as int);
                assert(!self.queue_in_flight_contains_spec(queue, pool_id.0));
                assert forall|q0: QueueId| self.has_queue_spec(q0) <==> pre.has_queue_spec(q0) by {
                    if self.has_queue_spec(q0) {
                        let j = choose|j: int|
                            0 <= j < self.queues@.len()
                                && (#[trigger] self.queues@[j]).queue == q0;
                        assert(pre.queues@[j].queue == q0);
                    }
                    if pre.has_queue_spec(q0) {
                        let j = choose|j: int|
                            0 <= j < pre.queues@.len()
                                && (#[trigger] pre.queues@[j]).queue == q0;
                        assert(self.queues@[j].queue == q0);
                    }
                };
            }
        } else {
            proof {
                assert(!self.has_queue_spec(queue));
                assert(!self.queue_in_flight_contains_spec(queue, pool_id.0));
                Self::lemma_same_views(pre, *self);
            }
        }
    }

    fn resolve_question(&mut self, queue: QueueId, question: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_open_question_spec(q, qid)
                    <==> (old(self).has_open_question_spec(q, qid)
                        && !(q == queue && qid == question)),
            forall|q: QueueId, qid: u64|
                #[trigger] final(self).has_displaced_question_spec(q, qid)
                    <==> (old(self).has_displaced_question_spec(q, qid)
                        && !(q == queue && qid == question)),
            final(self).out_view_spec() == old(self).out_view_spec().push(
                PoolGateOutput::QuestionResolved {
                    outcome: if old(self).has_open_question_spec(queue, question) {
                        QuestionOutcome::Live
                    } else if old(self).has_displaced_question_spec(queue, question) {
                        QuestionOutcome::Displaced
                    } else {
                        QuestionOutcome::Unknown
                    },
                },
            ),
    {
        let ghost pre = *self;
        let removed_open = self.remove_open_question(queue, question);
        let ghost after_open = *self;
        let outcome = if removed_open {
            proof {
                Self::lemma_same_views(pre, after_open);
                assert(!pre.has_displaced_question_spec(queue, question)) by {
                    if pre.has_displaced_question_spec(queue, question) {
                        let i = choose|i: int|
                            0 <= i < pre.open_questions@.len()
                                && (#[trigger] pre.open_questions@[i]).queue == queue
                                && pre.open_questions@[i].question == question;
                        let j = choose|j: int|
                            0 <= j < pre.displaced_questions@.len()
                                && (#[trigger] pre.displaced_questions@[j]).0 == queue
                                && pre.displaced_questions@[j].1 == question;
                        assert(pre.open_questions@[i].queue
                            == pre.displaced_questions@[j].0);
                        assert(pre.open_questions@[i].question
                            == pre.displaced_questions@[j].1);
                    }
                };
            }
            QuestionOutcome::Live
        } else {
            proof {
                Self::lemma_same_views(pre, after_open);
            }
            if self.remove_displaced(queue, question) {
                proof {
                    Self::lemma_same_views(after_open, *self);
                }
                QuestionOutcome::Displaced
            } else {
                proof {
                    Self::lemma_same_views(after_open, *self);
                }
                QuestionOutcome::Unknown
            }
        };
        let ghost before_out = *self;
        self.out
            .push_back(PoolGateOutput::QuestionResolved { outcome });
        proof {
            Self::lemma_same_views(before_out, *self);
        }
    }

    fn reset_questions(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|q: QueueId|
                #[trigger] final(self).has_queue_spec(q) <==> old(self).has_queue_spec(q),
            forall|q: QueueId, qid: u64| !final(self).has_open_question_spec(q, qid),
            forall|q: QueueId, qid: u64| !final(self).has_displaced_question_spec(q, qid),
            final(self).out_view_spec() == old(self).out_view_spec(),
    {
        let ghost pre = *self;
        self.open_questions = Vec::new();
        self.displaced_questions = Vec::new();
        proof {
            Self::lemma_same_views(pre, *self);
        }
    }
}

impl Machine for PoolGate {
    type Input = PoolGateInput;
    type Output = PoolGateOutput;

    open spec fn inv(&self) -> bool {
        self.inv_spec()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& pre.inv()
        &&& post.inv()
        &&& match input {
            PoolGateInput::OpenQueue { queue } => {
                &&& forall|q: QueueId|
                    post.has_queue_spec(q) <==> (pre.has_queue_spec(q) || q == queue)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> pre.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> pre.has_displaced_question_spec(q, qid)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            PoolGateInput::CloseSession { client } => {
                &&& forall|q: QueueId|
                    post.has_queue_spec(q) <==> (pre.has_queue_spec(q) && q.0 != client)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid)
                        <==> (pre.has_open_question_spec(q, qid) && q.0 != client)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> (pre.has_displaced_question_spec(q, qid) && q.0 != client)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            PoolGateInput::Submit {
                queue,
                lane,
                engine_id,
                ..
            } => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> pre.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> pre.has_displaced_question_spec(q, qid)
                &&& (!pre.has_queue_spec(queue) ==> post.out_view_spec() == pre.out_view_spec())
                &&& (pre.has_queue_spec(queue) ==> {
                    let last = match lane {
                        QueueLane::Hot => pre.queue_last_hot_spec(queue),
                        QueueLane::Cold => pre.queue_last_cold_spec(queue),
                    };
                    if engine_id.0 == 0 || engine_id.0 <= last {
                        post.queue_last_hot_spec(queue) == pre.queue_last_hot_spec(queue)
                            && post.queue_last_cold_spec(queue) == pre.queue_last_cold_spec(queue)
                            && post.out_view_spec() == pre.out_view_spec().push(
                                PoolGateOutput::Refuse {
                                    queue,
                                    lane,
                                    engine_id,
                                },
                            )
                    } else {
                        (match lane {
                            QueueLane::Hot => post.queue_last_hot_spec(queue) == engine_id.0
                                && post.queue_last_cold_spec(queue)
                                    == pre.queue_last_cold_spec(queue),
                            QueueLane::Cold => post.queue_last_cold_spec(queue) == engine_id.0
                                && post.queue_last_hot_spec(queue)
                                    == pre.queue_last_hot_spec(queue),
                        })
                            && ((lane == QueueLane::Hot
                                && post.queue_deferred_len_spec(queue)
                                    == pre.queue_deferred_len_spec(queue) + 1
                                && post.out_view_spec() == pre.out_view_spec())
                                || (post.out_view_spec().len() == pre.out_view_spec().len() + 1
                                    && match post.out_view_spec().last() {
                                        PoolGateOutput::Admit {
                                            queue: oq,
                                            lane: ol,
                                            engine_id: oe,
                                            pool_id,
                                            ..
                                        } => oq == queue
                                            && ol == lane
                                            && oe == engine_id
                                            && pool_id.0 >= engine_id.0
                                            && pool_id.0 >= pre.queue_next_pool_id_spec(queue)
                                            && post.queue_in_flight_contains_spec(queue, pool_id.0),
                                        _ => false,
                                    }))
                    }
                })
            }
            PoolGateInput::ReleaseDeferred { queue, .. } => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> pre.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> pre.has_displaced_question_spec(q, qid)
                &&& ((post.out_view_spec() == pre.out_view_spec()
                    && post.queue_deferred_len_spec(queue) == pre.queue_deferred_len_spec(queue))
                    || (pre.queue_deferred_len_spec(queue) > 0
                        && post.queue_deferred_len_spec(queue) + 1
                            == pre.queue_deferred_len_spec(queue)
                        && post.out_view_spec().len() == pre.out_view_spec().len() + 1
                        && match post.out_view_spec().last() {
                            PoolGateOutput::Admit {
                                queue: oq,
                                lane: QueueLane::Hot,
                                pool_id,
                                ..
                            } => oq == queue
                                && post.queue_in_flight_contains_spec(queue, pool_id.0),
                            _ => false,
                        }))
            }
            PoolGateInput::Complete {
                queue,
                pool_id,
                is_refused,
                ..
            } => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> pre.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> pre.has_displaced_question_spec(q, qid)
                &&& post.out_view_spec().len() == pre.out_view_spec().len() + 1
                &&& match post.out_view_spec().last() {
                    PoolGateOutput::Deliver {
                        queue: oq,
                        lane,
                        wire_id,
                        finished,
                    } => oq == queue
                        && (pool_id.0 == 0 ==> (lane == QueueLane::Hot && wire_id == pool_id
                            && !finished))
                        && ((finished && pool_id.0 != 0)
                            ==> !post.queue_in_flight_contains_spec(queue, pool_id.0))
                        && ((is_refused && pool_id.0 != 0) ==> finished),
                    _ => false,
                }
            }
            PoolGateInput::ClearEmptyGrow { queue, pool_id } => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& !post.queue_in_flight_contains_spec(queue, pool_id.0)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> pre.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> pre.has_displaced_question_spec(q, qid)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            PoolGateInput::OpenQuestion {
                queue,
                question,
                ..
            } => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> (pre.has_open_question_spec(q, qid)
                        || (q == queue && qid == question))
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> (pre.has_displaced_question_spec(q, qid)
                            && !(q == queue && qid == question))
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            PoolGateInput::DisplaceQuestions { new_lessee, arena } => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId|
                    q != new_lessee ==> !post.has_open_question_for_spec(q, arena)
                &&& forall|q: QueueId, qid: u64|
                    (pre.has_open_question_spec(q, qid) && !post.has_open_question_spec(q, qid))
                        ==> post.has_displaced_question_spec(q, qid)
                &&& post.out_view_spec().len() >= pre.out_view_spec().len()
                &&& post.out_view_spec().subrange(0, pre.out_view_spec().len() as int)
                    == pre.out_view_spec()
                &&& forall|idx: int|
                    pre.out_view_spec().len() <= idx < post.out_view_spec().len() ==> match #[trigger] post.out_view_spec()[idx] {
                        PoolGateOutput::DropQuestionToken { queue, .. } => queue != new_lessee,
                        _ => false,
                    }
            }
            PoolGateInput::ResolveQuestion { queue, question } => {
                let expected = if pre.has_open_question_spec(queue, question) {
                    QuestionOutcome::Live
                } else if pre.has_displaced_question_spec(queue, question) {
                    QuestionOutcome::Displaced
                } else {
                    QuestionOutcome::Unknown
                };
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> (pre.has_open_question_spec(q, qid)
                        && !(q == queue && qid == question))
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid)
                        <==> (pre.has_displaced_question_spec(q, qid)
                            && !(q == queue && qid == question))
                &&& post.out_view_spec() == pre.out_view_spec().push(
                    PoolGateOutput::QuestionResolved { outcome: expected },
                )
            }
            PoolGateInput::ResetQuestions => {
                &&& forall|q: QueueId| post.has_queue_spec(q) <==> pre.has_queue_spec(q)
                &&& forall|q: QueueId, qid: u64| !post.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64| !post.has_displaced_question_spec(q, qid)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            PoolGateInput::RestoreQueues { queues, displaced } => {
                &&& forall|q: QueueId|
                    post.has_queue_spec(q) <==> restore_has_queue(queues@, q)
                &&& forall|q: QueueId, qid: u64|
                    post.has_open_question_spec(q, qid) <==> pre.has_open_question_spec(q, qid)
                &&& forall|q: QueueId, qid: u64|
                    post.has_displaced_question_spec(q, qid) <==> (
                        pre.has_displaced_question_spec(q, qid)
                            || (!pre.has_open_question_spec(q, qid)
                                && displaced_list_has(displaced@, q, qid))
                    )
                &&& post.out_view_spec() == pre.out_view_spec()
            }
        }
    }

    fn take(&mut self, input: Self::Input) {
        let ghost pre = *self;
        match input {
            PoolGateInput::OpenQueue { queue } => {
                self.open_queue(queue);
            }
            PoolGateInput::CloseSession { client } => {
                self.close_session(client);
            }
            PoolGateInput::Submit {
                queue,
                lane,
                engine_id,
                request,
                arenas,
                shrinking_set_target,
            } => {
                self.submit_request(
                    queue,
                    lane,
                    engine_id,
                    request,
                    arenas,
                    shrinking_set_target,
                );
                proof {
                    Self::lemma_same_views(pre, *self);
                }
            }
            PoolGateInput::ReleaseDeferred { queue, import } => {
                self.release_deferred(queue, import);
                proof {
                    Self::lemma_same_views(pre, *self);
                }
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
                proof {
                    Self::lemma_same_views(pre, *self);
                }
            }
            PoolGateInput::ClearEmptyGrow { queue, pool_id } => {
                self.clear_empty_grow(queue, pool_id);
            }
            PoolGateInput::OpenQuestion {
                queue,
                question,
                arena,
            } => {
                self.upsert_open_question(queue, question, arena);
                proof {
                    Self::lemma_same_views(pre, *self);
                }
            }
            PoolGateInput::DisplaceQuestions { new_lessee, arena } => {
                self.displace_questions(new_lessee, arena);
                proof {
                    Self::lemma_same_views(pre, *self);
                }
            }
            PoolGateInput::ResolveQuestion { queue, question } => {
                self.resolve_question(queue, question);
            }
            PoolGateInput::ResetQuestions => {
                self.reset_questions();
            }
            PoolGateInput::RestoreQueues { queues, displaced } => {
                self.restore_queues(queues, displaced);
                proof {
                    Self::lemma_same_views(pre, *self);
                }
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
            arenas: RequestArenas::Only(vec![0]),
            shrinking_set_target: true,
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
            arenas: RequestArenas::All,
            shrinking_set_target: false,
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
            arenas: RequestArenas::All,
            shrinking_set_target: false,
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
            arenas: RequestArenas::Only(vec![1]),
            shrinking_set_target: false,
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
            arenas: RequestArenas::All,
            shrinking_set_target: false,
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
            arenas: RequestArenas::All,
            shrinking_set_target: false,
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

    #[test]
    fn per_arena_set_target_isolation_and_owner_causality() {
        let mut gate = PoolGate::new();
        let q: QueueId = (1, 0);
        gate.take(PoolGateInput::OpenQueue { queue: q });

        // Arena 3 = kv_rw, Arena 4 = kv_ro, Arena 5 = slots.
        // 1. Growing SetTarget on kv_ro (arena 4) is NOT blocked by an open upcall on arena 4.
        gate.take(PoolGateInput::OpenQuestion {
            queue: q,
            question: 1,
            arena: Some(4),
        });
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(1),
            request: Request::SetTarget {
                arena: 4,
                bytes: 8192,
            },
            arenas: RequestArenas::Only(vec![4]),
            shrinking_set_target: false,
        });
        let outs = drain(&mut gate);
        assert_eq!(outs.len(), 1);
        assert!(matches!(
            outs[0],
            PoolGateOutput::Admit {
                engine_id: RequestId(1),
                ..
            }
        ));
        assert!(gate.has_pending_set_target_for(q, 4));
        assert!(!gate.has_pending_set_target_for(q, 3));

        // 2. While SetTarget(arena 4) is in flight, disjoint kv_rw Grow (arena 3), slots Attach
        // (arena 5), and kv_rw Import (arena 3) are NOT blocked by arena 4.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(2),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(10), vec![(0, 4)])],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(2),
                ..
            }]
        ));
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(3),
            request: Request::Attach {
                owner: OwnerId(11),
                group: GroupId(0),
            },
            arenas: RequestArenas::Only(vec![5]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(3),
                ..
            }]
        ));

        // 3. Same-arena Pin(owner 11, arena 4) IS deferred behind SetTarget(arena 4), and then:
        //    - Import(owner 11, arena 3) is blocked by same-owner Pin(owner 11),
        //    - Import(owner 12, arena 3) is ready immediately (different owner + disjoint arena),
        //    - Grow(owner 10, arena 3) bypasses deferred Pin(owner 11) immediately.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(4),
            request: Request::Pin {
                owner: OwnerId(11),
                class: 0,
                at: 0,
                keys: Vec::new(),
            },
            arenas: RequestArenas::Only(vec![4]),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(5),
            request: Request::Import {
                owner: OwnerId(11),
                tables: vec![(0, 0, 1)],
                lender: crate::storage::Lender {
                    endpoint: None,
                    session: 2,
                    owner: OwnerId(1),
                },
                follow: false,
                transport: crate::storage::TransportCode(0),
                trace: 0,
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());
        assert!(
            !gate.has_ready_import(q),
            "Import(owner 11) must wait behind deferred Pin(owner 11)"
        );

        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(6),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 2,
                items: vec![(OwnerId(10), vec![(0, 8)])],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        // Grow(owner 10, arena 3) conflicts with Import(owner 11, arena 3) on arena 3, so it waits
        // behind Import(owner 11) while Import(owner 11) waits for Pin(owner 11); a second
        // disjoint-arena Attach(owner 12, arena 5) bypasses all of them immediately.
        assert!(drain(&mut gate).is_empty());
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(7),
            request: Request::Attach {
                owner: OwnerId(12),
                group: GroupId(0),
            },
            arenas: RequestArenas::Only(vec![5]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(7),
                ..
            }]
        ));

        // 4. Completing SetTarget(arena 4) unblocks Pin(owner 11), which then unblocks
        //    Import(owner 11) and Grow(owner 10) in strict causal order.
        gate.take(PoolGateInput::Complete {
            queue: q,
            pool_id: RequestId(1),
            is_refused: false,
            is_intermediate_follow: false,
            is_copy: false,
            default_lane: QueueLane::Hot,
        });
        let _ = drain(&mut gate);
        assert!(gate.has_ready_online(q));
        gate.take(PoolGateInput::ReleaseDeferred {
            queue: q,
            import: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(4),
                ..
            }]
        ));
        assert!(gate.has_ready_import(q));
        gate.take(PoolGateInput::ReleaseDeferred {
            queue: q,
            import: true,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(5),
                ..
            }]
        ));
        assert!(gate.has_ready_online(q));
        gate.take(PoolGateInput::ReleaseDeferred {
            queue: q,
            import: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(6),
                ..
            }]
        ));
        assert!(!gate.has_deferred(q));
    }

    #[test]
    fn commit_on_kv_ro_does_not_block_batched_grow_or_disjoint_class_release_but_serializes_same_class_release_and_detach() {
        let mut gate = PoolGate::new();
        let q = (1u32, 0u16);
        gate.take(PoolGateInput::OpenQueue { queue: q });
        let _ = drain(&mut gate);

        // 1. Shrinking `SetTarget` on `kv_ro` (arena 4) enters `in_flight`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(1),
            request: Request::SetTarget { arena: 4, bytes: 0 },
            arenas: RequestArenas::Only(vec![4]),
            shrinking_set_target: true,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(1),
                ..
            }]
        ));

        // 2. Owner 10 submits `Commit(class 0)` targeting `kv_ro` (arena 4) -> deferred.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(2),
            request: Request::Commit {
                owner: OwnerId(10),
                class: 0,
                at: 0,
                key: crate::key::Key([1u8; 32]),
                tokens: 16,
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(vec![4]),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());

        // 3. Batched `Grow([Owner 10, Owner 11])` targeting `kv_rw` (arena 3) MUST admit
        //    immediately despite Owner 10's deferred `Commit` on `kv_ro`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(3),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![
                    (OwnerId(10), vec![(0, 8)]),
                    (OwnerId(11), vec![(0, 8)]),
                ],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(3),
                ..
            }]
        ));

        // 4. Disjoint-class `Release(Owner 10, class 1)` (e.g. GDN checkpoint) with `Only([])`
        //    MUST admit immediately; same-class `Release(Owner 10, class 0)` MUST defer behind
        //    `Commit(Owner 10, class 0)`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(4),
            request: Request::Release {
                owner: OwnerId(10),
                class: 1,
                at: 0,
                count: 1,
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(Vec::new()),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(4),
                ..
            }]
        ));

        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(5),
            request: Request::Release {
                owner: OwnerId(10),
                class: 0,
                at: 0,
                count: 1,
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(Vec::new()),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());

        // 5. `Detach(Owner 10)` defers behind `Commit`/`Release(Owner 10)`, while unrelated
        //    `Detach(Owner 12)` and `Grow([Owner 11])` on `kv_rw` admit immediately.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(6),
            request: Request::Detach {
                owner: OwnerId(10),
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(Vec::new()),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());

        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(7),
            request: Request::Detach {
                owner: OwnerId(12),
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(Vec::new()),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(7),
                ..
            }]
        ));

        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(8),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 2,
                items: vec![(OwnerId(11), vec![(0, 16)])],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(8),
                ..
            }]
        ));

        // 6. Completing `SetTarget(4)` releases `Commit(2) -> Release(5) -> Detach(6)` in order.
        gate.take(PoolGateInput::Complete {
            queue: q,
            pool_id: RequestId(1),
            is_refused: false,
            is_intermediate_follow: false,
            is_copy: false,
            default_lane: QueueLane::Hot,
        });
        let _ = drain(&mut gate);
        for expected_id in [2u64, 5, 6] {
            assert!(gate.has_ready_online(q));
            gate.take(PoolGateInput::ReleaseDeferred {
                queue: q,
                import: false,
            });
            assert!(matches!(
                drain(&mut gate).as_slice(),
                [PoolGateOutput::Admit {
                    engine_id,
                    ..
                }] if *engine_id == RequestId(expected_id)
            ));
        }
        assert!(!gate.has_deferred(q));
    }

    #[test]
    fn commit_release_position_disjointness_and_release_grow_class_isolation() {
        let mut gate = PoolGate::new();
        let q = (1u32, 0u16);
        gate.take(PoolGateInput::OpenQueue { queue: q });
        let _ = drain(&mut gate);

        // 1. Shrinking `SetTarget` on `kv_ro` (arena 4) enters in-flight.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(1),
            request: Request::SetTarget {
                arena: 4,
                bytes: 64,
            },
            arenas: RequestArenas::Only(vec![4]),
            shrinking_set_target: true,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(1),
                ..
            }]
        ));

        // 2. Owner 10 submits `Commit(class 1, at = 2)` targeting `kv_ro` (arena 4) -> deferred.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(2),
            request: Request::Commit {
                owner: OwnerId(10),
                class: 1,
                at: 2,
                key: crate::key::Key([2u8; 32]),
                tokens: 0,
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(vec![4]),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());

        // 3. Same-class disjoint `Release(Owner 10, class 1, at = 1, count = 1)` (GDN previous
        //    snapshot `prev_snap = 1 != new_snap = 2`) targeting `kv_rw` (arena 3) MUST admit
        //    immediately without trapping subsequent batched `Grow` behind `SetTarget(kv_ro)`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(3),
            request: Request::Release {
                owner: OwnerId(10),
                class: 1,
                at: 1,
                count: 1,
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(3),
                ..
            }]
        ));

        // 4. Batched `Grow([Owner 10 (class 0 & 1), Owner 11 (class 0)])` on `kv_rw` MUST admit
        //    immediately since the disjoint `Release` never entered `deferred_hot`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(4),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![
                    (OwnerId(10), vec![(0, 64), (1, 3)]),
                    (OwnerId(11), vec![(0, 64)]),
                ],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(4),
                ..
            }]
        ));

        // 5. Same-class overlapping `Release(Owner 10, class 1, at = 2, count = 1)` MUST defer
        //    behind `Commit(Owner 10, class 1, at = 2)`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(5),
            request: Request::Release {
                owner: OwnerId(10),
                class: 1,
                at: 2,
                count: 1,
                after: Vec::new(),
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());

        // 6. While `Release(Owner 10, class 1)` is deferred, a `Grow` for Owner 10 naming ONLY
        //    class 0 MUST admit immediately, whereas a `Grow` naming class 1 for Owner 10 MUST
        //    defer behind `Release(Owner 10, class 1)`.
        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(6),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 2,
                items: vec![(OwnerId(10), vec![(0, 128)])],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(matches!(
            drain(&mut gate).as_slice(),
            [PoolGateOutput::Admit {
                engine_id: RequestId(6),
                ..
            }]
        ));

        gate.take(PoolGateInput::Submit {
            queue: q,
            lane: QueueLane::Hot,
            engine_id: RequestId(7),
            request: Request::Grow {
                group: GroupId(0),
                stamp: 3,
                items: vec![(OwnerId(10), vec![(1, 4)])],
            },
            arenas: RequestArenas::Only(vec![3]),
            shrinking_set_target: false,
        });
        assert!(drain(&mut gate).is_empty());

        // 7. Boundary checks on `u32::MAX` and `count == 0` never overflow.
        let commit_max = Request::Commit {
            owner: OwnerId(20),
            class: 0,
            at: u32::MAX,
            key: crate::key::Key([3u8; 32]),
            tokens: 16,
            after: Vec::new(),
        };
        assert!(owners_conflict(
            &commit_max,
            &Request::Release {
                owner: OwnerId(20),
                class: 0,
                at: u32::MAX,
                count: 1,
                after: Vec::new(),
            },
        ));
        assert!(!owners_conflict(
            &commit_max,
            &Request::Release {
                owner: OwnerId(20),
                class: 0,
                at: u32::MAX,
                count: 0,
                after: Vec::new(),
            },
        ));
        assert!(!owners_conflict(
            &commit_max,
            &Request::Release {
                owner: OwnerId(20),
                class: 0,
                at: u32::MAX - 1,
                count: 1,
                after: Vec::new(),
            },
        ));

        // 8. Completing `SetTarget(4)` drains `Commit(2) -> Release(5) -> Grow(7)` in FIFO order.
        gate.take(PoolGateInput::Complete {
            queue: q,
            pool_id: RequestId(1),
            is_refused: false,
            is_intermediate_follow: false,
            is_copy: false,
            default_lane: QueueLane::Hot,
        });
        let _ = drain(&mut gate);
        for expected_id in [2u64, 5, 7] {
            assert!(gate.has_ready_online(q));
            gate.take(PoolGateInput::ReleaseDeferred {
                queue: q,
                import: false,
            });
            assert!(matches!(
                drain(&mut gate).as_slice(),
                [PoolGateOutput::Admit {
                    engine_id,
                    ..
                }] if *engine_id == RequestId(expected_id)
            ));
        }
        assert!(!gate.has_deferred(q));
    }
}

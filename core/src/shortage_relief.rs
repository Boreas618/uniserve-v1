//! Verified concurrent-shortage relief crediting, yielding preemption, and chunked eviction
//! state machine (`tools/verification/scheduler/model/ShortageRelief.tla`).
//!
//! [`ShortageRelief`] enforces every safety property of `ShortageReliefProps.tla`:
//!
//! - **SR1 (`NoFalsePreempt`)**: A shortage never preempts or marks a victim yielding when prior
//!   relief credit, already-yielding units, and reclaimed unheld blocks already cover `lack`,
//!   and never double-counts a yielding victim's held units in both `yielding_units` and
//!   `credited` (`DoubleCountYield`).
//! - **SR2 (`CreditConservative`)**: `total_relieved <= total_freed`, relief credit lives
//!   strictly on unanswered `Growing` requests (`phase != Growing ==> credited == 0`), and every
//!   `Growing` request's credit never exceeds `total_freed - total_relieved`.
//! - **SR3 (`EvictChunked`)**: Every emitted `Output::SubmitEvict` batch satisfies
//!   `1 <= keys.len() <= evict_chunk`.
//! - **SR4 (`NoDupEvict`)**: Buffered `pending_evicts` keys are strictly distinct; duplicate
//!   reclaim keys are ignored so no block is evicted twice.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
#[cfg(verus_keep_ghost)]
use crate::collections::{dense_insert_vals_spec, dense_remove_vals_spec};
use crate::fault::RequestId;
use crate::key::Key;
use crate::machine::Machine;

verus! {

/// Configuration of one group's shortage relief machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortageReliefConfig {
    /// Extra unheld blocks reclaimed beyond the immediate deficit (`step_reserve`).
    pub reserve: u64,
    /// Maximum keys submitted per `Request::Evict` batch (`>= 1`).
    pub evict_chunk: usize,
}

/// Phase of an active request tracked by [`ShortageRelief`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqPhase {
    Running,
    Growing,
    Short,
    Yielding,
    Releasing,
}

/// Per-request relief tracking state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqState {
    pub phase: ReqPhase,
    pub held: u64,
    pub lack: u64,
    pub in_flight: bool,
    pub credited: u64,
}

/// Every input reaching [`ShortageRelief`] through [`Machine::take`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Register an active request holding `held` units (`>= 1`).
    Register { request: RequestId, held: u64 },
    /// Update whether `request` currently has a batch in flight on the device.
    SetInFlight { request: RequestId, in_flight: bool },
    /// Record that `request` submitted a `Grow` needing `lack` (`>= 1`) units.
    SubmitGrow { request: RequestId, lack: u64 },
    /// Record that `request`'s `Grow` succeeded (`Place`), adding its `lack` to `held`.
    GrowPlaced { request: RequestId },
    /// Handle `Shortage` for a `Growing` request `request`:
    /// - `reclaimed_unheld`: distinct unheld cached blocks reclaimed now (capped at `lack + reserve`
    ///   minus existing `credited + yielding_units`; each counts as 1 unit).
    /// - `victim`: optional victim candidate (chosen by the schedule when `credited + yielding +
    ///   reclaimed < lack`). Ignored whenever existing supply + `reclaimed_unheld` already covers
    ///   `lack` (`SR1`) or when `victim == request` is the sole active request.
    Relieve {
        request: RequestId,
        reclaimed_unheld: Vec<Key>,
        victim: Option<RequestId>,
    },
    /// Flush the next `evict_chunk`-bounded batch from `pending_evicts`.
    FlushEvict,
    /// Preempt a `Yielding` request whose batch has ended (`!in_flight`), emitting
    /// `Output::Release` and crediting its `held` units to every other unanswered `Growing`
    /// request.
    PreemptYielding { request: RequestId },
    /// Remove a finished or released request from relief tracking.
    Finish { request: RequestId },
}

/// Every output emitted by [`ShortageRelief`] through [`Machine::next`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Submit a chunked `Request::Evict` (`1 <= keys.len() <= evict_chunk`).
    SubmitEvict { keys: Vec<Key> },
    /// Immediately release a non-in-flight victim (or a drained yielding request).
    Release { request: RequestId },
    /// Mark an in-flight victim yielding so it releases as soon as its batch ends.
    MarkYielding { request: RequestId },
    /// Mark `request` short to retry after relief drains (with `covered_by_credit` noting fast path).
    MarkShort {
        request: RequestId,
        covered_by_credit: bool,
    },
}

/// Yielding unit contribution of one request (`held` iff `Yielding`).
pub open spec fn yielding_of(r: ReqState) -> nat {
    if r.phase == ReqPhase::Yielding { r.held as nat } else { 0nat }
}

/// Active request indicator (`1` iff not `Releasing`).
pub open spec fn active_of(r: ReqState) -> nat {
    if r.phase != ReqPhase::Releasing { 1nat } else { 0nat }
}

/// Recursive sum of yielding units over a request-state sequence.
pub open spec fn sum_yielding(s: Seq<ReqState>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0nat
    } else {
        sum_yielding(s.drop_last()) + yielding_of(s.last())
    }
}

/// Recursive count of active (non-releasing) requests over a request-state sequence.
pub open spec fn sum_active(s: Seq<ReqState>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0nat
    } else {
        sum_active(s.drop_last()) + active_of(s.last())
    }
}

proof fn lemma_sum_at(s: Seq<ReqState>, idx: int)
    requires
        0 <= idx < s.len(),
    ensures
        yielding_of(s[idx]) <= sum_yielding(s),
        active_of(s[idx]) <= sum_active(s),
    decreases s.len(),
{
    if idx < s.len() - 1 {
        lemma_sum_at(s.drop_last(), idx);
    }
}

proof fn lemma_sum_push(s: Seq<ReqState>, v: ReqState)
    ensures
        sum_yielding(s.push(v)) == sum_yielding(s) + yielding_of(v),
        sum_active(s.push(v)) == sum_active(s) + active_of(v),
{
    assert(s.push(v).drop_last() =~= s);
}

proof fn lemma_sum_update(s: Seq<ReqState>, idx: int, v: ReqState)
    requires
        0 <= idx < s.len(),
    ensures
        sum_yielding(s.update(idx, v)) + yielding_of(s[idx]) == sum_yielding(s) + yielding_of(v),
        sum_active(s.update(idx, v)) + active_of(s[idx]) == sum_active(s) + active_of(v),
    decreases s.len(),
{
    let u = s.update(idx, v);
    if idx == s.len() - 1 {
        assert(u.drop_last() =~= s.drop_last());
        assert(u.last() == v);
    } else {
        assert(u.drop_last() =~= s.drop_last().update(idx, v));
        assert(u.last() == s.last());
        lemma_sum_update(s.drop_last(), idx, v);
    }
}

proof fn lemma_sum_swap_remove(s: Seq<ReqState>, idx: int)
    requires
        0 <= idx < s.len(),
    ensures
        sum_yielding(if idx == s.len() - 1 { s.drop_last() } else { s.update(idx, s.last()).drop_last() })
            + yielding_of(s[idx]) == sum_yielding(s),
        sum_active(if idx == s.len() - 1 { s.drop_last() } else { s.update(idx, s.last()).drop_last() })
            + active_of(s[idx]) == sum_active(s),
{
    if idx < s.len() - 1 {
        lemma_sum_update(s.drop_last(), idx, s.last());
        assert(s.update(idx, s.last()).drop_last() =~= s.drop_last().update(idx, s.last()));
    }
}

/// Saturating subtraction in `nat` / `u64`.
pub open spec fn spec_sat_sub(a: nat, b: nat) -> nat {
    if a >= b { (a - b) as nat } else { 0nat }
}

/// Pure, Verus-verified shortage relief state machine (`ShortageRelief.tla`).
#[derive(Clone, Debug)]
pub struct ShortageRelief {
    reserve: u64,
    evict_chunk: usize,
    requests: DenseMap<RequestId, ReqState>,
    yielding_units: u64,
    active_count: usize,
    pending_evicts: FifoQueue<Key>,
    pending_evict_keys: DenseMap<Key, ()>,
    total_freed: u64,
    total_relieved: u64,
    outputs: FifoQueue<Output>,
    refused: u64,
}

impl ShortageRelief {
    pub closed spec fn spec_reserve(&self) -> u64 { self.reserve }
    pub closed spec fn spec_evict_chunk(&self) -> usize { self.evict_chunk }
    pub closed spec fn spec_yielding_units(&self) -> u64 { self.yielding_units }
    pub closed spec fn spec_requests(&self) -> Map<RequestId, ReqState> { self.requests.map_view() }
    pub closed spec fn spec_pending_evicts_len(&self) -> nat { self.pending_evicts.view().len() }
    pub closed spec fn spec_total_freed(&self) -> u64 { self.total_freed }
    pub closed spec fn spec_total_relieved(&self) -> u64 { self.total_relieved }
    pub closed spec fn spec_refused(&self) -> u64 { self.refused }

    /// Structural and safety invariant matching `ShortageReliefProps.tla` (`SR1`–`SR4`).
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.evict_chunk >= 1
        &&& self.requests.wf()
        &&& self.pending_evicts.wf()
        &&& self.pending_evict_keys.wf()
        &&& self.outputs.wf()
        // SR2: credit conservation.
        &&& self.total_relieved <= self.total_freed
        &&& forall|id: RequestId|
            self.requests.dom_spec().contains(id) ==> {
                let r = #[trigger] self.requests.map_view()[id];
                &&& r.held >= 1
                &&& (r.phase == ReqPhase::Growing ==> r.lack >= 1)
                &&& (r.phase != ReqPhase::Growing ==> r.credited == 0)
                &&& (r.phase == ReqPhase::Growing
                    ==> r.credited as nat <= (self.total_freed - self.total_relieved) as nat)
            }
        // Exact yielding_units and active_count tracking.
        &&& self.yielding_units as nat == sum_yielding(self.requests.vals_spec())
        &&& self.active_count as nat == sum_active(self.requests.vals_spec())
        // SR4: pending_evicts has distinct keys matching pending_evict_keys.
        &&& forall|i: int, j: int|
            0 <= i < j < self.pending_evicts.view().len()
                ==> self.pending_evicts.view()[i] != self.pending_evicts.view()[j]
        &&& forall|i: int|
            0 <= i < self.pending_evicts.view().len()
                ==> self.pending_evict_keys.dom_spec().contains(#[trigger] self.pending_evicts.view()[i])
        &&& forall|k: Key|
            self.pending_evict_keys.dom_spec().contains(k) ==> exists|i: int|
                0 <= i < self.pending_evicts.view().len() && #[trigger] self.pending_evicts.view()[i] == k
        // SR3: every queued SubmitEvict batch is non-empty and <= evict_chunk.
        &&& forall|i: int|
            0 <= i < self.outputs.view().len() ==> match #[trigger] self.outputs.view()[i] {
                Output::SubmitEvict { keys } => 1 <= keys@.len() <= self.evict_chunk,
                _ => true,
            }
    }

    /// Creates a new [`ShortageRelief`] machine, clamping `evict_chunk == 0` to `1`.
    pub fn new(config: ShortageReliefConfig) -> (res: Self)
        ensures
            res.spec_inv(),
            res.spec_yielding_units() == 0,
            res.spec_total_freed() == 0,
            res.spec_total_relieved() == 0,
    {
        let evict_chunk = if config.evict_chunk == 0 { 1 } else { config.evict_chunk };
        Self {
            reserve: config.reserve,
            evict_chunk,
            requests: DenseMap::new(),
            yielding_units: 0,
            active_count: 0,
            pending_evicts: FifoQueue::new(),
            pending_evict_keys: DenseMap::new(),
            total_freed: 0,
            total_relieved: 0,
            outputs: FifoQueue::new(),
            refused: 0,
        }
    }

    /// Configured reserve units reclaimed beyond the immediate deficit.
    pub fn reserve(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_reserve(),
    {
        self.reserve
    }

    /// Configured maximum keys per `SubmitEvict` chunk.
    pub fn evict_chunk(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_evict_chunk(),
    {
        self.evict_chunk
    }

    /// Current sum of held units across all `Yielding` requests.
    pub fn yielding_units(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_yielding_units(),
    {
        self.yielding_units
    }

    /// Current state of `request`, if tracked.
    pub fn request(&self, request: RequestId) -> (res: Option<ReqState>)
        requires
            self.spec_inv(),
        ensures
            res.is_some() <==> self.spec_requests().dom().contains(request),
            self.spec_requests().dom().contains(request)
                ==> res == Some(self.spec_requests()[request]),
    {
        match self.requests.get(&request) {
            Some(r) => Some(*r),
            None => None,
        }
    }

    /// Number of reclaimed keys buffered for chunked eviction.
    pub fn pending_evicts_len(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res as nat == self.spec_pending_evicts_len(),
    {
        self.pending_evicts.len()
    }

    /// Cumulative units freed by reclaim + non-yielding preemption.
    pub fn total_freed(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_total_freed(),
    {
        self.total_freed
    }

    /// Cumulative relief units claimed by relieved shortages.
    pub fn total_relieved(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_total_relieved(),
    {
        self.total_relieved
    }

    /// Count of refused inputs.
    pub fn refusals(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_refused(),
    {
        self.refused
    }

    fn refuse(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    /// Updates an existing request at dense index `idx`, keeping `yielding_units` and
    /// `active_count` exact. `Releasing` is terminal until `Finish`.
    fn update_req_at(&mut self, idx: usize, new_state: ReqState)
        requires
            old(self).requests.wf(),
            idx < old(self).requests.keys_spec().len(),
            old(self).yielding_units as nat == sum_yielding(old(self).requests.vals_spec()),
            old(self).active_count as nat == sum_active(old(self).requests.vals_spec()),
            old(self).requests.vals_spec()[idx as int].phase == ReqPhase::Releasing
                ==> new_state.phase == ReqPhase::Releasing,
            yielding_of(new_state) <= yielding_of(old(self).requests.vals_spec()[idx as int])
                || u64::MAX as nat - old(self).yielding_units as nat >= yielding_of(new_state),
        ensures
            final(self).requests.wf(),
            final(self).requests.keys_spec() == old(self).requests.keys_spec(),
            final(self).requests.vals_spec() == old(self).requests.vals_spec().update(idx as int, new_state),
            final(self).requests.map_view()
                =~= old(self).requests.map_view().insert(old(self).requests.keys_spec()[idx as int], new_state),
            final(self).yielding_units as nat == sum_yielding(final(self).requests.vals_spec()),
            final(self).active_count as nat == sum_active(final(self).requests.vals_spec()),
            final(self).yielding_units as nat + yielding_of(old(self).requests.vals_spec()[idx as int])
                == old(self).yielding_units as nat + yielding_of(new_state),
            final(self).active_count as nat + active_of(old(self).requests.vals_spec()[idx as int])
                == old(self).active_count as nat + active_of(new_state),
            final(self).reserve == old(self).reserve,
            final(self).evict_chunk == old(self).evict_chunk,
            final(self).pending_evicts == old(self).pending_evicts,
            final(self).pending_evict_keys == old(self).pending_evict_keys,
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
            final(self).outputs == old(self).outputs,
            final(self).refused == old(self).refused,
    {
        let old_r = *self.requests.val_at(idx);
        let ghost pre_vals = self.requests.vals_spec();
        let old_y: u64 = match old_r.phase {
            ReqPhase::Yielding => old_r.held,
            _ => 0,
        };
        let new_y: u64 = match new_state.phase {
            ReqPhase::Yielding => new_state.held,
            _ => 0,
        };
        let old_a: usize = match old_r.phase {
            ReqPhase::Releasing => 0,
            _ => 1,
        };
        let new_a: usize = match new_state.phase {
            ReqPhase::Releasing => 0,
            _ => 1,
        };
        proof {
            self.requests.lemma_wf_lens();
            lemma_sum_at(pre_vals, idx as int);
        }
        self.yielding_units = (self.yielding_units - old_y) + new_y;
        self.active_count = (self.active_count - old_a) + new_a;
        self.requests.set_val(idx, new_state);
        proof {
            lemma_sum_update(pre_vals, idx as int, new_state);
        }
    }

    fn handle_register(&mut self, request: RequestId, held: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        if held == 0 || self.requests.contains_key(&request) || self.active_count == usize::MAX {
            self.refuse();
            return;
        }
        let state = ReqState {
            phase: ReqPhase::Running,
            held,
            lack: 0,
            in_flight: false,
            credited: 0,
        };
        let ghost pre_vals = self.requests.vals_spec();
        let _prev = self.requests.insert(request, state);
        self.active_count = self.active_count + 1;
        proof {
            reveal(dense_insert_vals_spec);
            assert(_prev.is_none());
            assert(self.requests.vals_spec() =~= pre_vals.push(state));
            lemma_sum_push(pre_vals, state);
        }
    }

    fn handle_set_in_flight(&mut self, request: RequestId, in_flight: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        let Some(idx) = self.requests.find(&request) else {
            self.refuse();
            return;
        };
        proof {
            self.requests.lemma_map_view_at(idx as int);
        }
        let mut r = *self.requests.val_at(idx);
        r.in_flight = in_flight;
        self.update_req_at(idx, r);
    }

    fn handle_submit_grow(&mut self, request: RequestId, lack: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        if lack == 0 {
            self.refuse();
            return;
        }
        let Some(idx) = self.requests.find(&request) else {
            self.refuse();
            return;
        };
        proof {
            self.requests.lemma_map_view_at(idx as int);
        }
        let mut r = *self.requests.val_at(idx);
        match r.phase {
            ReqPhase::Running | ReqPhase::Short => {}
            _ => {
                self.refuse();
                return;
            }
        }
        r.phase = ReqPhase::Growing;
        r.lack = lack;
        r.credited = 0;
        self.update_req_at(idx, r);
    }

    fn handle_grow_placed(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        let Some(idx) = self.requests.find(&request) else {
            self.refuse();
            return;
        };
        proof {
            self.requests.lemma_map_view_at(idx as int);
        }
        let mut r = *self.requests.val_at(idx);
        let is_growing = match r.phase {
            ReqPhase::Growing => true,
            _ => false,
        };
        if !is_growing || u64::MAX - r.held < r.lack {
            self.refuse();
            return;
        }
        r.held = r.held + r.lack;
        r.lack = 0;
        r.phase = ReqPhase::Running;
        r.credited = 0;
        self.update_req_at(idx, r);
    }

    /// Buffers newly reclaimed keys into `pending_evicts` without duplicates, returning how many
    /// fresh keys were added.
    fn buffer_evicts(&mut self, keys: &Vec<Key>) -> (added: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            added as nat <= keys@.len(),
            final(self).requests == old(self).requests,
            final(self).yielding_units == old(self).yielding_units,
            final(self).active_count == old(self).active_count,
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
            final(self).outputs == old(self).outputs,
    {
        let mut added: u64 = 0;
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.spec_inv(),
                i <= keys@.len(),
                added as nat <= i,
                self.requests == old(self).requests,
                self.yielding_units == old(self).yielding_units,
                self.active_count == old(self).active_count,
                self.total_freed == old(self).total_freed,
                self.total_relieved == old(self).total_relieved,
                self.outputs == old(self).outputs,
            decreases keys@.len() - i,
        {
            let k = keys[i];
            if !self.pending_evict_keys.contains_key(&k) {
                let ghost old_q = self.pending_evicts.view();
                let ghost old_m = self.pending_evict_keys.map_view();
                self.pending_evicts.push_back(k);
                let _ = self.pending_evict_keys.insert(k, ());
                added = added + 1;
                proof {
                    let new_q = self.pending_evicts.view();
                    assert(new_q =~= old_q.push(k));
                    assert forall|a: int, b: int|
                        0 <= a < b < new_q.len() implies new_q[a] != new_q[b]
                    by {
                        if b < old_q.len() {
                            assert(old_q[a] != old_q[b]);
                        } else {
                            assert(new_q[b] == k);
                            assert(old_m.dom().contains(old_q[a]));
                            assert(!old_m.dom().contains(k));
                        }
                    };
                    assert forall|x: Key|
                        self.pending_evict_keys.dom_spec().contains(x) implies exists|j: int|
                            0 <= j < new_q.len() && #[trigger] new_q[j] == x
                    by {
                        if x == k {
                            let j = old_q.len() as int;
                            assert(new_q[j] == k);
                        } else {
                            let j = choose|j: int| 0 <= j < old_q.len() && old_q[j] == x;
                            assert(new_q[j] == x);
                        }
                    };
                }
            }
            i += 1;
        }
        added
    }

    /// Updates `total_freed`, `total_relieved`, and every `Growing` request's `credited` balance
    /// in lockstep (`AdjustCredited` in `ShortageRelief.tla`), proving SR2 (`CreditConservative`).
    fn adjust_credited(&mut self, added: u64, consumed: u64)
        requires
            old(self).spec_inv(),
            u64::MAX - old(self).total_freed >= added,
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed + added,
            final(self).total_relieved >= old(self).total_relieved,
            final(self).total_relieved <= final(self).total_freed,
            final(self).yielding_units == old(self).yielding_units,
            final(self).active_count == old(self).active_count,
            final(self).pending_evicts == old(self).pending_evicts,
            final(self).pending_evict_keys == old(self).pending_evict_keys,
            final(self).outputs == old(self).outputs,
    {
        let old_surplus = self.total_freed - self.total_relieved;
        let new_total_freed = self.total_freed + added;
        let avail = old_surplus + added;
        let claimed = if consumed < avail { consumed } else { avail };
        let new_total_relieved = self.total_relieved + claimed;
        let ghost new_surplus = new_total_freed - new_total_relieved;

        let n = self.requests.len();
        proof {
            self.requests.lemma_wf_lens();
            assert forall|idx: int| 0 <= idx < n implies {
                let r = #[trigger] self.requests.vals_spec()[idx];
                &&& r.held >= 1
                &&& (r.phase == ReqPhase::Growing ==> r.lack >= 1)
                &&& (r.phase != ReqPhase::Growing ==> r.credited == 0)
                &&& (r.phase == ReqPhase::Growing ==> r.credited <= old_surplus)
            } by {
                self.requests.lemma_map_view_at(idx);
            };
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.requests.wf(),
                n == self.requests.keys_spec().len(),
                i <= n,
                self.yielding_units == old(self).yielding_units,
                self.active_count == old(self).active_count,
                self.yielding_units as nat == sum_yielding(self.requests.vals_spec()),
                self.active_count as nat == sum_active(self.requests.vals_spec()),
                u64::MAX - self.total_freed >= added,
                new_surplus == new_total_freed - new_total_relieved,
                new_total_relieved <= new_total_freed,
                old_surplus == self.total_freed - self.total_relieved,
                new_surplus as nat == spec_sat_sub((old_surplus + added) as nat, consumed as nat),
                forall|idx: int| 0 <= idx < n ==> {
                    let r = #[trigger] self.requests.vals_spec()[idx];
                    &&& r.held >= 1
                    &&& (r.phase == ReqPhase::Growing ==> r.lack >= 1)
                    &&& (r.phase != ReqPhase::Growing ==> r.credited == 0)
                    &&& (idx < i && r.phase == ReqPhase::Growing ==> r.credited <= new_surplus)
                    &&& (idx >= i && r.phase == ReqPhase::Growing ==> r.credited <= old_surplus)
                },
                self.reserve == old(self).reserve,
                self.evict_chunk == old(self).evict_chunk,
                self.pending_evicts == old(self).pending_evicts,
                self.pending_evict_keys == old(self).pending_evict_keys,
                self.outputs == old(self).outputs,
                self.total_freed == old(self).total_freed,
                self.total_relieved == old(self).total_relieved,
            decreases n - i,
        {
            let mut r = *self.requests.val_at(i);
            let is_growing = match r.phase {
                ReqPhase::Growing => true,
                _ => false,
            };
            if is_growing {
                proof {
                    assert(r.credited <= old_surplus);
                    assert(old_surplus <= self.total_freed);
                    assert(r.credited <= u64::MAX - added);
                }
                let sum = r.credited + added;
                r.credited = if sum > consumed { sum - consumed } else { 0 };
                proof {
                    assert(r.credited <= new_surplus);
                }
                self.update_req_at(i, r);
            }
            i += 1;
        }
        self.total_freed = new_total_freed;
        self.total_relieved = new_total_relieved;
        proof {
            self.requests.lemma_wf_facts();
            assert forall|id: RequestId| self.requests.dom_spec().contains(id) implies {
                let r = #[trigger] self.requests.map_view()[id];
                &&& r.held >= 1
                &&& (r.phase == ReqPhase::Growing ==> r.lack >= 1)
                &&& (r.phase != ReqPhase::Growing ==> r.credited == 0)
                &&& (r.phase == ReqPhase::Growing
                    ==> r.credited as nat <= (self.total_freed - self.total_relieved) as nat)
            } by {
                let idx = choose|k: int| 0 <= k < n && self.requests.keys_spec()[k] == id;
                self.requests.lemma_map_view_at(idx);
            };
        }
    }

    fn handle_relieve(
        &mut self,
        request: RequestId,
        reclaimed_unheld: Vec<Key>,
        victim: Option<RequestId>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed >= old(self).total_freed,
            final(self).total_relieved >= old(self).total_relieved,
    {
        let Some(r_idx) = self.requests.find(&request) else {
            self.refuse();
            return;
        };
        proof {
            self.requests.lemma_map_view_at(r_idx as int);
        }
        let r = *self.requests.val_at(r_idx);
        match r.phase {
            ReqPhase::Growing => {}
            _ => {
                self.refuse();
                return;
            }
        }
        let lack = r.lack;
        let freed0 = if u64::MAX - r.credited < self.yielding_units {
            u64::MAX
        } else {
            r.credited + self.yielding_units
        };

        // Fast path (`RelieveCovered`): prior credit + yielding units already cover `lack`.
        // Never preempts or evicts (`SR1`).
        if freed0 >= lack {
            let mut r_next = r;
            r_next.phase = ReqPhase::Short;
            r_next.credited = 0;
            self.update_req_at(r_idx, r_next);
            self.adjust_credited(0, lack);
            self.outputs.push_back(Output::MarkShort {
                request,
                covered_by_credit: r.credited > 0,
            });
            return;
        }

        // Buffer reclaimed unheld blocks (deduplicated). Guard total_freed overflow.
        if (reclaimed_unheld.len() as u64) > u64::MAX - self.total_freed {
            self.refuse();
            return;
        }
        let ev_n = self.buffer_evicts(&reclaimed_unheld);
        let freed1 = if u64::MAX - freed0 < ev_n { u64::MAX } else { freed0 + ev_n };

        // Unheld blocks enough (`RelieveUnheldEnough`): never preempt (`SR1`).
        if freed1 >= lack {
            let mut r_next = r;
            r_next.phase = ReqPhase::Short;
            r_next.credited = 0;
            self.update_req_at(r_idx, r_next);
            self.adjust_credited(ev_n, lack);
            self.outputs.push_back(Output::MarkShort {
                request,
                covered_by_credit: false,
            });
            return;
        }

        // Deficit remains (`freed1 < lack`): check optional victim candidate.
        if let Some(v_id) = victim {
            // Never self-preempt when running alone (`VictimCands`).
            let allowed_self = v_id != request || self.active_count > 1;
            if allowed_self {
                if let Some(v_idx) = self.requests.find(&v_id) {
                    proof {
                        self.requests.lemma_map_view_at(v_idx as int);
                    }
                    let v = *self.requests.val_at(v_idx);
                    let victim_eligible = match v.phase {
                        ReqPhase::Running | ReqPhase::Growing | ReqPhase::Short => true,
                        _ => false,
                    };
                    if victim_eligible {
                        let immediate = !v.in_flight;
                        let preempt_n: u64 = if immediate { v.held } else { 0 };
                        let add_ok = u64::MAX - self.total_freed >= ev_n
                            && u64::MAX - (self.total_freed + ev_n) >= preempt_n
                            && (immediate || u64::MAX - self.yielding_units >= v.held);
                        if add_ok {
                            let credit_add = ev_n + preempt_n;
                            let self_gave_way = v_id == request && immediate;
                            let consumed = if self_gave_way { 0 } else { lack };
                            if v_id == request {
                                let mut v_next = v;
                                v_next.phase = if immediate {
                                    ReqPhase::Releasing
                                } else {
                                    ReqPhase::Yielding
                                };
                                v_next.credited = 0;
                                self.update_req_at(v_idx, v_next);
                            } else {
                                let mut r_next = r;
                                r_next.phase = ReqPhase::Short;
                                r_next.credited = 0;
                                self.update_req_at(r_idx, r_next);

                                let mut v_next = v;
                                v_next.phase = if immediate {
                                    ReqPhase::Releasing
                                } else {
                                    ReqPhase::Yielding
                                };
                                v_next.credited = 0;
                                self.update_req_at(v_idx, v_next);
                            }
                            self.adjust_credited(credit_add, consumed);
                            if immediate {
                                self.outputs.push_back(Output::Release { request: v_id });
                            } else {
                                self.outputs.push_back(Output::MarkYielding { request: v_id });
                            }
                            if v_id != request {
                                self.outputs.push_back(Output::MarkShort {
                                    request,
                                    covered_by_credit: false,
                                });
                            }
                            return;
                        }
                    }
                }
            }
        }

        // Running alone or no eligible victim (`RelieveAlone`): mark short without self-preempting.
        let mut r_next = r;
        r_next.phase = ReqPhase::Short;
        r_next.credited = 0;
        self.update_req_at(r_idx, r_next);
        self.adjust_credited(ev_n, lack);
        self.outputs.push_back(Output::MarkShort {
            request,
            covered_by_credit: false,
        });
    }

    fn handle_flush_evict(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        let mut chunk: Vec<Key> = Vec::new();
        while chunk.len() < self.evict_chunk
            invariant
                self.spec_inv(),
                chunk@.len() <= self.evict_chunk,
            decreases self.evict_chunk - chunk@.len(),
        {
            let ghost old_q = self.pending_evicts.view();
            let ghost old_m = self.pending_evict_keys.map_view();
            let Some(k) = self.pending_evicts.pop_front() else {
                break;
            };
            let _ = self.pending_evict_keys.remove(&k);
            chunk.push(k);
            proof {
                let new_q = self.pending_evicts.view();
                assert(new_q =~= old_q.subrange(1, old_q.len() as int));
                assert forall|a: int, b: int|
                    0 <= a < b < new_q.len() implies new_q[a] != new_q[b]
                by {
                    assert(new_q[a] == old_q[a + 1]);
                    assert(new_q[b] == old_q[b + 1]);
                };
                assert forall|i: int|
                    0 <= i < new_q.len() implies self.pending_evict_keys.dom_spec().contains(#[trigger] new_q[i])
                by {
                    assert(new_q[i] == old_q[i + 1]);
                    assert(old_q[i + 1] != old_q[0]);
                };
                assert forall|x: Key|
                    self.pending_evict_keys.dom_spec().contains(x) implies exists|j: int|
                        0 <= j < new_q.len() && #[trigger] new_q[j] == x
                by {
                    assert(x != k);
                    assert(old_m.dom().contains(x));
                    let j = choose|j: int| 0 <= j < old_q.len() && old_q[j] == x;
                    assert(j >= 1);
                    assert(new_q[j - 1] == x);
                };
            }
        }
        if chunk.len() > 0 {
            self.outputs.push_back(Output::SubmitEvict { keys: chunk });
        }
    }

    fn handle_preempt_yielding(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed >= old(self).total_freed,
            final(self).total_relieved >= old(self).total_relieved,
    {
        let Some(idx) = self.requests.find(&request) else {
            self.refuse();
            return;
        };
        proof {
            self.requests.lemma_map_view_at(idx as int);
        }
        let v = *self.requests.val_at(idx);
        let is_yielding = match v.phase {
            ReqPhase::Yielding => true,
            _ => false,
        };
        if !is_yielding || v.in_flight || u64::MAX - self.total_freed < v.held {
            self.refuse();
            return;
        }
        let held = v.held;
        let mut v_next = v;
        v_next.phase = ReqPhase::Releasing;
        v_next.credited = 0;
        self.update_req_at(idx, v_next);
        self.adjust_credited(held, 0);
        self.outputs.push_back(Output::Release { request });
    }

    fn handle_finish(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).total_freed == old(self).total_freed,
            final(self).total_relieved == old(self).total_relieved,
    {
        let ghost pre_keys = self.requests.keys_spec();
        let ghost pre_vals = self.requests.vals_spec();
        proof {
            self.requests.lemma_wf_lens();
        }
        match self.requests.remove(&request) {
            Some(r) => {
                proof {
                    reveal(dense_remove_vals_spec);
                    let idx = choose|idx: int|
                        0 <= idx < pre_vals.len()
                        && pre_keys[idx] == request
                        && pre_vals[idx] == r
                        && self.requests.vals_spec() =~= if idx == pre_vals.len() - 1 {
                            pre_vals.drop_last()
                        } else {
                            pre_vals.update(idx, pre_vals.last()).drop_last()
                        };
                    lemma_sum_at(pre_vals, idx);
                    lemma_sum_swap_remove(pre_vals, idx);
                }
                match r.phase {
                    ReqPhase::Yielding => {
                        self.yielding_units = self.yielding_units - r.held;
                    }
                    _ => {}
                }
                match r.phase {
                    ReqPhase::Releasing => {}
                    _ => {
                        self.active_count = self.active_count - 1;
                    }
                }
            }
            None => {
                proof {
                    reveal(dense_remove_vals_spec);
                }
                self.refuse();
            }
        }
    }
}

impl Machine for ShortageRelief {
    type Input = Input;
    type Output = Output;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, _input: Input) -> bool {
        &&& post.spec_inv()
        &&& post.total_freed >= pre.total_freed
        &&& post.total_relieved >= pre.total_relieved
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Register { request, held } => self.handle_register(request, held),
            Input::SetInFlight { request, in_flight } => self.handle_set_in_flight(request, in_flight),
            Input::SubmitGrow { request, lack } => self.handle_submit_grow(request, lack),
            Input::GrowPlaced { request } => self.handle_grow_placed(request),
            Input::Relieve {
                request,
                reclaimed_unheld,
                victim,
            } => self.handle_relieve(request, reclaimed_unheld, victim),
            Input::FlushEvict => self.handle_flush_evict(),
            Input::PreemptYielding { request } => self.handle_preempt_yielding(request),
            Input::Finish { request } => self.handle_finish(request),
        }
    }

    fn next(&mut self) -> (res: Option<Output>) {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u8) -> Key {
        Key([id; 32])
    }

    fn drain(m: &mut ShortageRelief) -> Vec<Output> {
        let mut out = Vec::new();
        while let Some(item) = m.next() {
            out.push(item);
        }
        out
    }

    #[test]
    fn concurrent_shortage_reuses_credit_without_false_preemption() {
        let mut m = ShortageRelief::new(ShortageReliefConfig {
            reserve: 2,
            evict_chunk: 2,
        });
        let r1 = RequestId(1);
        let r2 = RequestId(2);
        m.take(Input::Register {
            request: r1,
            held: 4,
        });
        m.take(Input::Register {
            request: r2,
            held: 4,
        });
        m.take(Input::SubmitGrow {
            request: r1,
            lack: 2,
        });
        m.take(Input::SubmitGrow {
            request: r2,
            lack: 2,
        });

        // r1 reclaims 4 unheld blocks (2 for r1 + 2 reserve) -> surplus 2 credited to r2.
        m.take(Input::Relieve {
            request: r1,
            reclaimed_unheld: vec![key(1), key(2), key(3), key(4)],
            victim: Some(r2),
        });
        assert_eq!(
            drain(&mut m),
            vec![Output::MarkShort {
                request: r1,
                covered_by_credit: false,
            }]
        );
        assert_eq!(m.request(r2).unwrap().credited, 2);
        assert_eq!(m.pending_evicts_len(), 4);

        // r2 now hits Shortage -> covered immediately by credit (no victim preemption!).
        m.take(Input::Relieve {
            request: r2,
            reclaimed_unheld: vec![],
            victim: Some(r1),
        });
        assert_eq!(
            drain(&mut m),
            vec![Output::MarkShort {
                request: r2,
                covered_by_credit: true,
            }]
        );

        // FlushEvict chunks at evict_chunk = 2.
        m.take(Input::FlushEvict);
        assert_eq!(
            drain(&mut m),
            vec![Output::SubmitEvict {
                keys: vec![key(1), key(2)],
            }]
        );
        m.take(Input::FlushEvict);
        assert_eq!(
            drain(&mut m),
            vec![Output::SubmitEvict {
                keys: vec![key(3), key(4)],
            }]
        );
        assert_eq!(m.pending_evicts_len(), 0);
    }

    #[test]
    fn yielding_victim_is_not_double_counted_until_preempt_yielding() {
        let mut m = ShortageRelief::new(ShortageReliefConfig {
            reserve: 0,
            evict_chunk: 4,
        });
        let r1 = RequestId(1);
        let r2 = RequestId(2);
        let r3 = RequestId(3);
        m.take(Input::Register {
            request: r1,
            held: 4,
        });
        m.take(Input::Register {
            request: r2,
            held: 5,
        });
        m.take(Input::Register {
            request: r3,
            held: 4,
        });
        m.take(Input::SetInFlight {
            request: r2,
            in_flight: true,
        });
        m.take(Input::SubmitGrow {
            request: r1,
            lack: 3,
        });
        m.take(Input::SubmitGrow {
            request: r3,
            lack: 3,
        });

        // r1 marks in-flight r2 yielding -> yielding_units becomes 5, r3's credit stays 0
        // (no DoubleCountYield!).
        m.take(Input::Relieve {
            request: r1,
            reclaimed_unheld: vec![],
            victim: Some(r2),
        });
        assert_eq!(m.yielding_units(), 5);
        assert_eq!(m.request(r3).unwrap().credited, 0);
        assert_eq!(
            drain(&mut m),
            vec![
                Output::MarkYielding { request: r2 },
                Output::MarkShort {
                    request: r1,
                    covered_by_credit: false,
                },
            ]
        );

        // Once r2 finishes its batch, PreemptYielding moves 5 units from yielding_units into
        // total_freed and credits r3.
        m.take(Input::SetInFlight {
            request: r2,
            in_flight: false,
        });
        m.take(Input::PreemptYielding { request: r2 });
        assert_eq!(m.yielding_units(), 0);
        assert_eq!(m.request(r3).unwrap().credited, 5);
        assert_eq!(drain(&mut m), vec![Output::Release { request: r2 }]);
    }
}

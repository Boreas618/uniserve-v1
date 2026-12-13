//! Drain: the scheduler admits nothing more, and each request leaves at once or once the
//! deadline passed, by eviction or by a lend of its positions.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// The scheduler admits nothing from now on; every preempted request leaves at once, and
    /// every request, once `deadline` passed; with `lend`, a request still running then leaves
    /// through a lend of its positions ([`Serving::lend_due`]). When `lend` is `true` and
    /// `fallback` is `Some(hard_deadline)`, running requests lend in bounded waves (up to
    /// `wave_limit` when `Some(max)` clamped to `>= 1`, or `1` for Wave 1 and `2` thereafter when
    /// `None`) until `hard_deadline`.
    pub(super) fn drain(
        &mut self,
        deadline: Option<u64>,
        lend: bool,
        fallback: Option<u64>,
        wave_limit: Option<usize>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let next_wave_max: usize = if lend && fallback.is_some() {
            match wave_limit {
                Some(max) => if max == 0 { 1 } else { max },
                None => 0,
            }
        } else {
            0
        };
        let keep_wave = self.cordoned
            && self.lend
            && self.fallback.is_some()
            && lend
            && fallback.is_some()
            && self.wave.max == next_wave_max;
        self.cordoned = true;
        self.deadline = deadline;
        self.lend = lend;
        self.fallback = if lend { fallback } else { None };
        self.wave.max = next_wave_max;
        if !keep_wave {
            self.wave.active = Vec::new();
            self.wave.done = 0;
        }
        proof {
            reveal(spec_wave_state_inv);
            lemma_same_links(pre, *self, Set::empty());
        }
        self.evict_all(true);
        self.evict_due();
    }

    /// The scheduler admits requests again; a drain's deadline no longer applies, and a request
    /// the drain held for its lend that has not lent yet is asked for its next step again.
    pub(super) fn uncordon(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.cordoned = false;
        self.deadline = None;
        self.lend = false;
        self.fallback = None;
        self.wave.active = Vec::new();
        self.wave.done = 0;
        self.wave.max = 0;
        proof {
            reveal(spec_wave_state_inv);
            lemma_same_links(pre, *self, Set::empty());
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                self.entries@.len() == n,
            decreases n - slot,
        {
            let due = match &self.entries[slot] {
                Some(e) => e.lend_due,
                None => false,
            };
            if due {
                let ghost before = *self;
                self.set_lend_due(slot, false);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                self.ask_next(slot);
            }
            slot += 1;
        }
    }

    /// Removes `request` from `self.wave.active` if present (used when a wave-selected request
    /// finishes naturally or is cancelled before lending, without advancing `wave.done`).
    pub(super) fn wave_remove(&mut self, request: RequestId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
            !final(self).wave.active@.contains(request),
    {
        let mut i: usize = 0;
        while i < self.wave.active.len()
            invariant
                self.wf(),
                Self::spec_same_tables(*old(self), *self),
                self.wave.active@ == old(self).wave.active@,
                0 <= i <= self.wave.active@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.wave.active@[k]) != request,
            decreases self.wave.active@.len() - i,
        {
            if self.wave.active[i] == request {
                let ghost before = self.wave.active@;
                let _ = self.wave.active.remove(i);
                proof {
                    reveal(spec_wave_state_inv);
                    assert forall|a: int, b: int| 0 <= a < b < self.wave.active@.len()
                        implies (#[trigger] self.wave.active@[a]) != (#[trigger] self.wave.active@[b])
                    by {
                        let a0 = if a < i as int { a } else { a + 1 };
                        let b0 = if b < i as int { b } else { b + 1 };
                        assert(self.wave.active@[a] == before[a0]);
                        assert(self.wave.active@[b] == before[b0]);
                        assert(0 <= a0 < b0 < before.len());
                    };
                    assert(!self.wave.active@.contains(request)) by {
                        if self.wave.active@.contains(request) {
                            let j = choose|j: int|
                                0 <= j < self.wave.active@.len() && self.wave.active@[j] == request;
                            let j0 = if j < i as int { j } else { j + 1 };
                            assert(before[j0] == request);
                            assert(before[i as int] == request);
                            assert(j0 != i as int);
                        }
                    };
                }
                return;
            }
            i += 1;
        }
    }

    /// The pool notified that a drain-lent request's lend ended (`Completion::Returned`): frees
    /// its rolling-wave slot and increments `wave.done` so subsequent waves widen from `1` to `2`.
    pub(super) fn lend_returned(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if !self.cordoned || !self.lend || self.fallback.is_none() {
            return;
        }
        let mut i: usize = 0;
        while i < self.wave.active.len()
            invariant
                self.spec_inv(),
                self.cordoned && self.lend && self.fallback.is_some(),
                0 <= i <= self.wave.active@.len(),
            decreases self.wave.active@.len() - i,
        {
            if self.wave.active[i] == request {
                let ghost pre = *self;
                let ghost before = self.wave.active@;
                let _ = self.wave.active.remove(i);
                if self.wave.done < usize::MAX {
                    self.wave.done += 1;
                }
                proof {
                    reveal(spec_wave_state_inv);
                    assert forall|a: int, b: int| 0 <= a < b < self.wave.active@.len()
                        implies (#[trigger] self.wave.active@[a]) != (#[trigger] self.wave.active@[b])
                    by {
                        let a0 = if a < i as int { a } else { a + 1 };
                        let b0 = if b < i as int { b } else { b + 1 };
                        assert(self.wave.active@[a] == before[a0]);
                        assert(self.wave.active@[b] == before[b0]);
                        assert(0 <= a0 < b0 < before.len());
                    };
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            }
            i += 1;
        }
    }

    /// Selects up to `spec_wave_limit()` highest-slot running requests into `self.wave.active`
    /// while a rolling-wave lending drain is active before its hard fallback deadline, in one
    /// reverse pass over the slots (`O(E)` instead of repeated scans).
    fn advance_wave(&mut self)
        requires
            old(self).spec_inv(),
            old(self).cordoned && old(self).lend && old(self).fallback.is_some(),
        ensures
            final(self).spec_inv(),
            final(self).cordoned == old(self).cordoned,
            final(self).lend == old(self).lend,
            final(self).fallback == old(self).fallback,
    {
        let limit: usize = if self.wave.max > 0 {
            self.wave.max
        } else if self.wave.done == 0 {
            1
        } else {
            2
        };
        if self.wave.active.len() >= limit || self.unheld_live == 0 {
            return;
        }
        let mut seen: DenseMap<RequestId, ()> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.wave.active.len()
            invariant
                seen.wf(),
                0 <= i <= self.wave.active@.len(),
                forall|r: RequestId| seen.dom_spec().contains(r)
                    <==> exists|j: int| 0 <= j < i && (#[trigger] self.wave.active@[j]) == r,
            decreases self.wave.active@.len() - i,
        {
            let id = self.wave.active[i];
            let ghost pre_seen = seen;
            let _ = seen.insert(id, ());
            proof {
                assert forall|r: RequestId| seen.dom_spec().contains(r)
                    <==> exists|j: int| 0 <= j < i + 1 && (#[trigger] self.wave.active@[j]) == r by {
                    if seen.dom_spec().contains(r) {
                        if r == id {
                            assert(self.wave.active@[i as int] == r);
                        } else {
                            assert(pre_seen.dom_spec().contains(r));
                            let j = choose|j: int| 0 <= j < i && self.wave.active@[j] == r;
                            assert(0 <= j < i + 1 && self.wave.active@[j] == r);
                        }
                    }
                    if exists|j: int| 0 <= j < i + 1 && self.wave.active@[j] == r {
                        let j = choose|j: int| 0 <= j < i + 1 && self.wave.active@[j] == r;
                        if j == i as int {
                            assert(r == id);
                        } else {
                            assert(pre_seen.dom_spec().contains(r));
                        }
                    }
                };
            }
            i += 1;
        }
        proof {
            assert forall|r: RequestId| seen.dom_spec().contains(r) <==> self.wave.active@.contains(r) by {
                if seen.dom_spec().contains(r) {
                    let j = choose|j: int| 0 <= j < self.wave.active@.len() && self.wave.active@[j] == r;
                    assert(self.wave.active@[j] == r);
                }
                if self.wave.active@.contains(r) {
                    let j = choose|j: int| 0 <= j < self.wave.active@.len() && self.wave.active@[j] == r;
                    assert(0 <= j < self.wave.active@.len() && self.wave.active@[j] == r);
                }
            };
        }
        let mut cursor: usize = self.entries.len();
        while cursor > 0 && self.wave.active.len() < limit
            invariant
                self.spec_inv(),
                self.cordoned && self.lend && self.fallback.is_some(),
                limit == self.spec_wave_limit(),
                0 <= cursor <= self.entries@.len(),
                self.wave.active@.len() <= limit,
                seen.wf(),
                forall|r: RequestId| seen.dom_spec().contains(r) <==> self.wave.active@.contains(r),
            decreases cursor,
        {
            let slot = cursor - 1;
            cursor = slot;
            if slot >= self.contexts.reqs.len() {
                continue;
            }
            let candidate = match &self.entries[slot] {
                Some(e) if e.ended.is_none() && e.handoff.is_none() && !e.lend_due => Some(e.id),
                _ => None,
            };
            if let Some(id) = candidate {
                let runs = match self.contexts.reqs[slot].state {
                    RequestState::Running => true,
                    _ => false,
                };
                let held = match self.slot_of(id) {
                    Some(s) => s == slot,
                    None => false,
                };
                if runs && held && !seen.contains_key(&id) {
                    let ghost pre = *self;
                    let ghost before = self.wave.active@;
                    let ghost pre_seen = seen;
                    self.wave.active.push(id);
                    let _ = seen.insert(id, ());
                    proof {
                        reveal(spec_wave_state_inv);
                        assert(!before.contains(id));
                        assert forall|a: int, b: int| 0 <= a < b < self.wave.active@.len()
                            implies (#[trigger] self.wave.active@[a]) != (#[trigger] self.wave.active@[b])
                        by {
                            if b < before.len() {
                                assert(self.wave.active@[a] == before[a]);
                                assert(self.wave.active@[b] == before[b]);
                            } else {
                                assert(self.wave.active@[a] == before[a]);
                                assert(self.wave.active@[b] == id);
                                assert(!before.contains(id));
                            }
                        };
                        assert forall|r: RequestId| seen.dom_spec().contains(r) <==> self.wave.active@.contains(r) by {
                            if r == id {
                                assert(self.wave.active@[before.len() as int] == id);
                            } else {
                                assert(seen.dom_spec().contains(r) == pre_seen.dom_spec().contains(r));
                                if before.contains(r) {
                                    let j = choose|j: int| 0 <= j < before.len() && before[j] == r;
                                    assert(self.wave.active@[j] == r);
                                }
                                if self.wave.active@.contains(r) {
                                    let j = choose|j: int| 0 <= j < self.wave.active@.len() && self.wave.active@[j] == r;
                                    assert(j < before.len());
                                    assert(before[j] == r);
                                }
                            }
                        };
                        lemma_same_links(pre, *self, Set::empty());
                    }
                }
            }
        }
    }

    /// Whether a draining scheduler's deadline passed.
    pub(super) fn deadline_passed(&self) -> (res: bool)
        ensures
            res ==> self.cordoned,
    {
        self.cordoned && match self.deadline {
            Some(deadline) => self.now >= deadline,
            None => false,
        }
    }

    /// Whether a rolling-wave lending drain's hard fallback deadline passed.
    pub(super) fn fallback_passed(&self) -> bool {
        self.cordoned && self.lend && match self.fallback {
            Some(fb) => self.now >= fb,
            None => false,
        }
    }

    /// Evicts every request a draining scheduler still holds once its deadline passed; a drain
    /// that lends evicts only the preempted ones, the running ones leaving through their lends
    /// ([`Serving::lend_due`]).
    pub(super) fn evict_due(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.deadline_passed() {
            self.evict_all(self.lend);
        }
    }

    /// Once a lending drain's deadline passed, holds and lends running requests: in rolling-wave
    /// mode (`fallback.is_some() && !fallback_passed()`), holds and lends only requests selected
    /// in `self.wave.active` (at most `spec_wave_limit()`) while all other running
    /// requests keep decoding; once `fallback_passed()` (or `fallback.is_none()`), holds and lends
    /// every remaining running request at once.
    pub(super) fn lend_due(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if !self.lend || !self.deadline_passed() || self.ids.is_empty() {
            return;
        }
        if self.fallback.is_some() && !self.fallback_passed() {
            self.advance_wave();
            let selected = copy_vec(&self.wave.active);
            let mut i: usize = 0;
            while i < selected.len()
                invariant
                    self.spec_inv(),
                    0 <= i <= selected@.len(),
                decreases selected@.len() - i,
            {
                if let Some(slot) = self.slot_of(selected[i]) {
                    self.lend_slot(slot);
                }
                i += 1;
            }
            return;
        }
        if self.unlent_live == 0 {
            return;
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
            decreases n - slot,
        {
            self.lend_slot(slot);
            slot += 1;
        }
    }

    /// The request in `slot`, if it runs, has not ended and takes part in no copy between
    /// hosts, is held for its lend ([`Serving::hold`]) and lends once it is idle.
    pub(super) fn lend_slot(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (id, live, marked, idle) = match &self.entries[slot] {
            // A withdrawn reservation the pool has not answered keeps the request from a copy
            // between hosts until the answer ([`Serving::lend`]): it lends with that answer.
            Some(e) => (
                e.id,
                e.ended.is_none() && e.handoff.is_none(),
                e.lend_due,
                !e.reserved && e.rows == 0 && e.unanswered.is_none(),
            ),
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let held = match self.slot_of(id) {
            Some(s) => s == slot,
            None => false,
        };
        if !live || !runs || !held {
            return;
        }
        // Holding it changes none of what makes it idle.
        let quiet = idle && self.contexts.reqs[slot].steps.len() == 0;
        if !marked {
            self.hold(slot, id);
        }
        if quiet {
            self.lend(id);
        }
    }

    /// Holds the running request `request` in `slot` for a drain's lend: the model is asked
    /// nothing more about it ([`Serving::ask_next`]), and the scheduler holds no positions for
    /// its next step, so no decision picks it again; its steps in flight and a reservation the
    /// pending answer holds for it run to their ends. A shortage park it had is dropped with
    /// its saved demand ([`Serving::wake_shortage`] gives a held request none).
    pub(super) fn hold(&mut self, slot: usize, request: RequestId)
        requires
            old(self).spec_inv(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().id == request,
            old(self).entries@[slot as int].unwrap().ended is None,
            old(self).contexts.reqs@[slot as int].state == RequestState::Running,
            old(self).ids.map_view().dom().contains(request),
            old(self).ids.map_view()[request] == slot,
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.set_lend_due(slot, true);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        let stated = match self.scheduler.pending(request) {
            Some(pending) => pending > 0,
            None => false,
        };
        if !stated {
            return;
        }

        let ghost before = *self;
        self.scheduler.take(SchedInput::PendingPositions { request, pending: 0 });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::PendingPositions { request, pending: 0 });
            assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
            lemma_sched_frame(before, *self, slot as int, request);
            lemma_except(before, Set::empty(), slot as int);
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            let e = self.entries@[slot as int].unwrap();
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.state == RequestState::Running);
            assert(spec_live(r, c, e, before.spec_scheduled(request), 0));
            assert(spec_runs(r, c, e, before.spec_scheduled(request), 0));
            assert(self.spec_scheduled(request) is Some);
            // `Demand` keeps the steps the scheduler counts in flight.
            assert(spec_count(self.spec_scheduled(request)) == spec_count(before.spec_scheduled(request)));
            lemma_runs_recounted(r, c, e, before.spec_scheduled(request), 0, self.spec_scheduled(request), 0);
            assert(spec_runs(r, c, e, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
    }

    /// Ends, as evicted, every request whose record has not ended (with `waiting`, the
    /// preempted ones only).
    pub(super) fn evict_all(&mut self, waiting: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.ids.is_empty() {
            return;
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
            decreases n - slot,
        {
            self.evict(slot, waiting);
            slot += 1;
        }
    }

    /// The running request in `slot` keeps the partial last block of each context as a tail
    /// ([`CtxInput::KeepTail`]) before it leaves: the request that continues it on the engine that
    /// serves next clones the tail instead of computing those positions again. Its cells, record
    /// and steps are unchanged; the tails leave as a [`Publish`] with their token count.
    pub(super) fn keep_tail(&mut self, slot: usize, id: RequestId, group: GroupId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            spec_same_links(*old(self), *final(self)),
    {
        let ghost before = *self;
        self.contexts.take(CtxInput::KeepTail { request: slot });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(id, slot, group, 0, &mut none);
        proof {
            reveal(spec_keep_tail);
            lemma_same_links(before, *self, Set::empty());
        }
    }

    /// Ends the request in `slot` as evicted when its record has not ended (with `waiting`,
    /// only when it is preempted). A running request keeps its partial last blocks as tails
    /// first.
    pub(super) fn evict(&mut self, slot: usize, waiting: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let id = match &self.entries[slot] {
            Some(e) => match e.ended {
                Some(_) => return,
                None => e.id,
            },
            None => return,
        };
        let preempted = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if waiting && !preempted {
            return;
        }
        match self.slot_of(id) {
            Some(s) => {
                if s != slot {
                    return;
                }
            },
            None => return,
        }
        if !preempted {
            let group = match &self.entries[slot] {
                Some(e) => e.group,
                None => return,
            };
            self.keep_tail(slot, id, group);
        }
        let ghost pre = *self;
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
            assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
        }
        self.end(slot, End::Evicted, Ghost(Set::empty()));
    }
}

} // verus!

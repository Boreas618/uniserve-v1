//! Drain: the scheduler admits nothing more, and each request leaves at once or once the
//! deadline passed, by eviction or by a lend of its positions.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// The scheduler admits nothing from now on; every preempted request leaves at once, and
    /// every request, once `deadline` passed; with `lend`, a request still running then leaves
    /// through a lend of its positions ([`Serving::lend_due`]).
    pub(super) fn drain(&mut self, deadline: Option<u64>, lend: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.cordoned = true;
        self.deadline = deadline;
        self.lend = lend;
        proof {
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
        proof {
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

    /// Whether a draining scheduler's deadline passed.
    pub(super) fn deadline_passed(&self) -> bool {
        self.cordoned && match self.deadline {
            Some(deadline) => self.now >= deadline,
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

    /// Once a lending drain's deadline passed, holds every running request for its lend and
    /// lends each one that is idle: no step in flight, no reservation, no row on the device and
    /// no withdrawn reservation the pool has not answered (the preconditions of
    /// [`Serving::lend`]). It runs after every input, so a request lends with the input that
    /// made it idle (the landing of its last step, the pool's refusal of its reservation, its
    /// answer to a withdrawn one, the end of its import), never a tick later; it never keeps a
    /// tail ([`Serving::evict`] does not reach it).
    pub(super) fn lend_due(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if !self.lend || !self.deadline_passed() {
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
    /// pending answer holds for it run to their ends.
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
        self.scheduler.take(SchedInput::Demand { request, pending: 0 });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Demand { request, pending: 0 });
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

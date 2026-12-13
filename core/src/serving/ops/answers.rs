//! Questions to the model and its answers: what each request computes next, and the demand
//! the model states for it.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// Asks the model what the request in `slot` computes next, when it runs, has no question
    /// open, no reservation waiting, no copy between hosts and no lend a drain holds it for, and
    /// its positions computed or in flight changed since it was last asked.
    pub(super) fn ask_next(&mut self, slot: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            forall|s: int| 0 <= s < old(self).entries@.len() && old(self).entries@[s] is Some ==> {
                &&& (#[trigger] final(self).entries@[s]).unwrap().shortage_wait
                    == old(self).entries@[s].unwrap().shortage_wait
                &&& final(self).entries@[s].unwrap().handoff
                    == old(self).entries@[s].unwrap().handoff
            },
            forall|l: Set<int>| old(self).spec_linked(l) ==> #[trigger] final(self).spec_linked(l),
            forall|h: Seq<Planned>| spec_answered(*old(self), h) ==> #[trigger] spec_answered(*final(self), h),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (id, prompt, eligible, asked_at) = match &self.entries[slot] {
            Some(e) => {
                let open = e.question.is_some();
                let ended = e.ended.is_some();
                // A request whose withdrawn reservation the pool has not answered takes no step
                // until it does: its next reservation would name the same positions. A request a
                // lending drain holds is asked nothing more ([`Serving::hold`]).
                let free = e.handoff.is_none()
                    && e.unanswered.is_none()
                    && !e.lend_due
                    && !e.shortage_wait;
                let eligible = !ended && !e.reserved && !open && free;
                (e.id, e.prompt, eligible, e.asked_at)
            },
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs || !eligible {
            return;
        }
        let computed = self.contexts.reqs[slot].n;
        let upper = self.contexts.upper_of(slot);
        let in_flight = if upper >= computed { upper - computed } else { 0 };
        if asked_at.0 == computed && asked_at.1 == in_flight {
            return;
        }
        self.ask(slot, id, prompt);
    }

    /// Asks the model what request `id`, which holds `slot` and stages `prompt` positions,
    /// computes next over its facts now, opening the slot's question.
    pub(super) fn ask(&mut self, slot: usize, id: RequestId, prompt: usize)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            forall|s: int| 0 <= s < old(self).entries@.len() && old(self).entries@[s] is Some ==> {
                &&& (#[trigger] final(self).entries@[s]).unwrap().shortage_wait
                    == old(self).entries@[s].unwrap().shortage_wait
                &&& final(self).entries@[s].unwrap().handoff
                    == old(self).entries@[s].unwrap().handoff
            },
            forall|l: Set<int>| old(self).spec_linked(l) ==> #[trigger] final(self).spec_linked(l),
            forall|h: Seq<Planned>| spec_answered(*old(self), h) ==> #[trigger] spec_answered(*final(self), h),
    {
        let ghost pre = *self;
        let computed = self.contexts.reqs[slot].n;
        let upper = self.contexts.upper_of(slot);
        let in_flight = if upper >= computed { upper - computed } else { 0 };
        let generated = match self.requests.get(id) {
            Some(record) => record.generated.len(),
            None => 0,
        };
        let inputs = copy_vec(&self.contexts.reqs[slot].inputs);
        let asked = self.question();
        self.emit(Output::Next(Next {
            asked,
            request: id,
            view: RequestView { prompt, computed, in_flight, generated },
            inputs,
        }));
        self.set_question(slot, Some(asked), (computed, in_flight));
        proof {
            assert forall|l: Set<int>| pre.spec_linked(l) implies #[trigger] self.spec_linked(l) by {
                lemma_same_marks(pre, *self, l);
            };
            assert forall|h: Seq<Planned>| spec_answered(pre, h) implies #[trigger] spec_answered(*self, h) by {
                lemma_same_answers(pre, *self, h);
            };
        }
    }

    // -----------------------------------------------------------------------
    // The model's answer
    // -----------------------------------------------------------------------

    pub(super) fn nexted(&mut self, nexted: Nexted)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let asked = nexted.asked;
        let request = nexted.request;
        let forward = nexted.forward;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let (answers, ended, asked_at, awaits, due, parked) = match &self.entries[slot] {
            Some(e) => {
                let answers = match e.question {
                    Some(q) => q == asked,
                    None => false,
                };
                let ended = e.ended.is_some();
                (answers && e.id == request, ended, e.asked_at, e.unanswered.is_some(), e.lend_due, e.shortage_wait)
            },
            None => (false, true, (0, 0), false, false, false),
        };
        if !answers || (!ended && !runs) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.set_question(slot, None, asked_at);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        // A request whose withdrawn reservation the pool has not answered states no positions:
        // it is asked again once the answer arrives, over the functions served then.
        if ended || awaits {
            return;
        }
        proof {
            assert(self.contexts.reqs@[slot as int].state == RequestState::Running);
        }

        // The positions the model stated, within the step bound, the request's length and, for a
        // prompt not yet issued, the prompt: a step stages prompt tokens or continues from the
        // device, never both.
        let pending: u32 = match forward {
            None => 0,
            Some((function, positions)) => {
                let ghost before = *self;
                self.set_function(slot, function);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                let prompt = match &self.entries[slot] {
                    Some(e) => e.prompt,
                    None => 0,
                };
                let upper = self.contexts.upper_of(slot);
                let room = if upper < self.contexts.max_len { self.contexts.max_len - upper } else { 0 };
                let mut bound = positions as usize;
                if bound > self.contexts.max_bound {
                    bound = self.contexts.max_bound;
                }
                if bound > room {
                    bound = room;
                }
                if upper < prompt && bound > prompt - upper {
                    bound = prompt - upper;
                }
                if bound > u32::MAX as usize {
                    bound = u32::MAX as usize;
                }
                bound as u32
            },
        };
        // A request a lending drain holds computes nothing more here: an answer asked before the
        // drain's deadline states no positions. A request parked on a shortage saves its stated
        // demand for restoration on wake while keeping zero scheduler demand.
        let pending: u32 = if due { 0 } else { pending };
        if parked {
            let ghost before = *self;
            self.set_deferred_pending(slot, pending);
            proof {
                lemma_same_marks(before, *self, Set::empty());
            }
            self.demand(request, 0);
        } else {
            self.demand(request, pending);
        }
    }

    /// States `pending` positions for the next step of the running request `request` to the
    /// scheduler (its `Demand`), replacing what it held: a request of no pending position is not
    /// a candidate of the step's decision. Changes nothing for any other request.
    pub(super) fn demand(&mut self, request: RequestId, pending: u32)
        requires
            old(self).wf(),
            old(self).spec_linked(Set::empty()),
        ensures
            final(self).wf(),
            final(self).spec_linked(Set::empty()),
            spec_same_answers(*old(self), *final(self)),
            forall|h: Seq<Planned>| spec_answered(*old(self), h) ==> #[trigger] spec_answered(*final(self), h),
            final(self).entries@ == old(self).entries@,
            final(self).contexts == old(self).contexts,
            final(self).ids == old(self).ids,
            forall|x: RequestId| x != request ==> final(self).spec_scheduled(x) == old(self).spec_scheduled(x),
            (old(self).ids.map_view().dom().contains(request)
                && old(self).entries@[old(self).ids.map_view()[request] as int] is Some
                && old(self).entries@[old(self).ids.map_view()[request] as int].unwrap().ended is None
                && old(self).contexts.reqs@[old(self).ids.map_view()[request] as int].state == RequestState::Running)
                ==> (final(self).spec_scheduled(request) is Some
                    && final(self).spec_scheduled(request).unwrap().0 == pending),
    {
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => return,
        };
        let live = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none(),
            None => false,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !live || !runs {
            return;
        }
        let ghost before = *self;
        self.scheduler.take(SchedInput::PendingPositions { request, pending });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::PendingPositions { request, pending });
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
            assert forall|h: Seq<Planned>| spec_answered(before, h) implies #[trigger] spec_answered(*self, h) by {
                lemma_same_answers(before, *self, h);
            };
        }
    }
}

} // verus!

//! Preemption and resumption: the engine takes back a running request's positions, and the
//! request is admitted again.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// The engine takes back every position of the running request `request`, which has no step
    /// in flight, no reservation of the pending answer and no row on the device: `Contexts`
    /// preempts it (its cells are released, [`Release`]) and it waits there with its record;
    /// `Requests` unmounts its record, which reaches no position; the scheduler drops it, and an
    /// open question about it is answered by nothing. Any other request is refused.
    pub(super) fn preempt(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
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
        let idle = match &self.entries[slot] {
            Some(e) => e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none(),
            None => false,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !idle || !runs || self.contexts.reqs[slot].steps.len() > 0 {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.preempt_slot(slot);
    }

    /// Preempts the running request in `slot`, which has no step in flight, no reservation of
    /// the pending answer and no row on the device: `Contexts` preempts it (its cells are
    /// released, [`Release`]) and it waits there with its record; `Requests` unmounts its record,
    /// which reaches no position; the scheduler drops it, and an open question about it is
    /// answered by nothing. Nothing of any other slot changes.
    pub(super) fn preempt_slot(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            !old(self).entries@[slot as int].unwrap().reserved,
            old(self).entries@[slot as int].unwrap().rows == 0,
            old(self).entries@[slot as int].unwrap().ended is None,
            old(self).contexts.reqs@[slot as int].state == RequestState::Running,
            old(self).contexts.reqs@[slot as int].steps@.len() == 0,
        ensures
            final(self).spec_inv(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts.reqs@.len() == old(self).contexts.reqs@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
            forall|s: int| 0 <= s < old(self).contexts.reqs@.len() && s != slot
                ==> #[trigger] final(self).contexts.reqs@[s] == old(self).contexts.reqs@[s],
            final(self).entries@[slot as int] is Some,
            final(self).entries@[slot as int].unwrap().id == old(self).entries@[slot as int].unwrap().id,
            !final(self).entries@[slot as int].unwrap().reserved,
            final(self).entries@[slot as int].unwrap().rows == 0,
            final(self).entries@[slot as int].unwrap().ended is None,
            final(self).contexts.reqs@[slot as int].state == RequestState::Waiting,
            final(self).contexts.reqs@[slot as int].steps@.len() == 0,
            final(self).pending == old(self).pending,
            final(self).contexts.ver == old(self).contexts.ver,
            final(self).contexts.max_ahead == old(self).contexts.max_ahead,
    {
        let ghost pre = *self;
        let request = match &self.entries[slot] {
            Some(e) => e.id,
            None => return,
        };
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, request);
        }

        // `Contexts`: the request gives up its positions and waits with its record.
        let group = e.group;
        let ghost before = *self;
        self.contexts.preempt(slot);
        let ghost preempted = self.contexts;
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        proof {
            lemma_preempted(before.contexts, preempted, slot);
            lemma_ctx_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
        }

        // `Requests`: the record is unmounted and reaches no position.
        let ghost before = *self;
        self.requests.take(ReqInput::Preempt { request });
        self.drain_requests(End::Failed);
        proof {
            lemma_req_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
        }

        // The scheduler: the request leaves it.
        if self.scheduler.pending(request).is_some() {
            let ghost before = *self;
            self.scheduler.take(SchedInput::Dropped { request });
            let ghost dropped = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                crate::scheduler::lemma_sched_step(before.scheduler, dropped, SchedInput::Dropped { request });
                assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
                lemma_sched_frame(before, *self, slot as int, request);
                lemma_frame_trans(pre, before, *self, slot as int, request);
            }
        }

        // The model is asked again once the request resumes.
        e.question = None;
        e.asked_at = (usize::MAX, usize::MAX);
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.rec@ == pre.contexts.reqs@[slot as int].rec@);
            assert(spec_waits(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request)));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
    }

    /// The preempted request `request` resumes: when blocks of the host tier would let it start
    /// deeper than its group's alone, the pool is asked to load them ([`Load`]) and it is
    /// admitted once they are loaded; otherwise it is admitted now. Any other request is refused.
    pub(super) fn resume(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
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
        let (live, group, awaits) = match &self.entries[slot] {
            Some(e) => (e.id == request && e.ended.is_none(), e.group, e.unanswered.is_some()),
            None => (false, 0, false),
        };
        // A withdrawn reservation whose `Grow` the pool has not answered may still change what
        // the pool holds at the positions an admission maps: it resumes once the answer arrived.
        if awaits {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let waits = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if live && waits {
            let hits = self.contexts.tier_hits(slot);
            if hits.len() > 0 {
                self.emit(Output::Load(Load::new(request, slot, group, hits)));
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            }
        }
        self.admit_waiting(request);
    }

    /// The waiting request `request` (preempted, or waiting for tier blocks) is admitted:
    /// `Contexts` maps the deepest cached prefix of its record ([`Map`]), `Requests` mounts its
    /// record, which reaches that prefix, and the model is asked for its next step. Its steps
    /// stage its record from the host through its last token (the record's length is its
    /// [`RequestView::prompt`] from now on). Any other request is refused.
    pub(super) fn admit_waiting(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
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
        let live = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none(),
            None => false,
        };
        let waits = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if !live || !waits {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, request);
        }

        // `Contexts` admits it again, mapping the deepest prefix every context reaches.
        let group = e.group;
        let ghost waiting = self.contexts;
        self.contexts.admit(slot);
        let ghost admitted = self.contexts;
        proof {
            if !spec_stutter(waiting, admitted) {
                lemma_admitted(waiting, admitted, slot);
            }
        }
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs {
            // `Contexts` changed nothing: the request still waits.
            proof {
                assert(spec_stutter(waiting, admitted)) by {
                    if !spec_stutter(waiting, admitted) {
                        lemma_admitted(waiting, admitted, slot);
                    }
                };
            }
            let ghost before = *self;
            self.put_entry(slot, Some(e));
            self.refuse();
            proof {
                assert(self.contexts.reqs@ == pre.contexts.reqs@);
                assert(self.entries@ =~= pre.entries@);
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(!spec_stutter(waiting, admitted));
            lemma_admitted(waiting, admitted, slot);
            lemma_ctx_frame(taken, *self, slot as int, request);
            lemma_frame_trans(pre, taken, *self, slot as int, request);
        }

        // `Requests` mounts the record, which reaches the mapped prefix with no step.
        let prefix = self.contexts.reqs[slot].n;
        let staged = self.contexts.reqs[slot].rec.len();
        let ghost before = *self;
        self.requests.take(ReqInput::Mount { request });
        self.drain_requests(End::Failed);
        let ghost mounted = *self;
        proof {
            lemma_req_frame(before, mounted, slot as int, request);
            lemma_frame_trans(pre, before, mounted, slot as int, request);
        }
        if prefix > 0 {
            self.requests.take(ReqInput::Mapped { request, prefix });
            self.drain_requests(End::Failed);
            proof {
                lemma_req_frame(mounted, *self, slot as int, request);
                lemma_frame_trans(pre, mounted, *self, slot as int, request);
            }
        }

        // The record is staged from the host through its last token.
        e.prompt = staged;
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.rec@ == pre.contexts.reqs@[slot as int].rec@);
            assert(r.rec_pos == c.n);
            assert(spec_runs(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.ask_next(slot);
    }
}

} // verus!

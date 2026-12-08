//! The end of a request: it is ended in every machine for its cause and forgotten once no
//! launched row of it is on the device; a cancellation ends it.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// Ends the request in `slot` in every machine for `cause`: `Contexts` discards it,
    /// `Requests` discards its record unless a stop fact ended it, the scheduler drops it and the
    /// pending answer forgets its reservation. It is forgotten at once when no launched row of it
    /// is on the device, else once the last ends.
    pub(super) fn end(&mut self, slot: usize, cause: End, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            spec_linked_except(*old(self), l, slot as int),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).contexts.reqs@[slot as int].state != RequestState::Free,
            old(self).requests.records_spec().dom().contains(old(self).entries@[slot as int].unwrap().id),
            old(self).ids.map_view().dom().contains(old(self).entries@[slot as int].unwrap().id),
            old(self).ids.map_view()[old(self).entries@[slot as int].unwrap().id] == slot,
        ensures
            final(self).wf(),
            final(self).spec_linked(l.remove(slot as int)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        let ghost pre = *self;
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let id = e.id;
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, id);
        }

        // `Contexts`: the request ends, whatever steps it has in flight.
        let ends = match self.contexts.reqs[slot].state {
            RequestState::Running | RequestState::Waiting => true,
            _ => false,
        };
        if ends {
            let ghost before = *self;
            self.contexts.discard(slot);
            let group = e.group;
            // A copy between hosts still reads or writes the cells, as a launched row does.
            let busy = if e.handoff.is_some() && e.rows < usize::MAX { e.rows + 1 } else { e.rows };
            let _ = self.drain_contexts(id, slot, group, busy, &mut e.deferred);
            proof {
                reveal(spec_discard);
                lemma_ctx_frame(before, *self, slot as int, id);
                lemma_frame_trans(pre, before, *self, slot as int, id);
            }
        }
        proof {
            assert(self.contexts.reqs@[slot as int].state == RequestState::Done);
        }

        // `Requests`: the record ends unless it already did.
        let runs = match self.requests.get(id) {
            Some(record) => match record.state {
                RecordState::Running => true,
                RecordState::Done => false,
            },
            None => false,
        };
        if runs {
            let ghost before = *self;
            self.requests.take(ReqInput::Discard { request: id });
            self.drain_requests(cause);
            proof {
                lemma_req_frame(before, *self, slot as int, id);
                lemma_frame_trans(pre, before, *self, slot as int, id);
            }
        }
        proof {
            assert(self.requests.records_spec()[id].state == RecordState::Done);
        }

        // The scheduler: the request leaves it.
        if self.scheduler.pending(id).is_some() {
            let ghost before = *self;
            self.scheduler.take(SchedInput::Dropped { request: id });
            let ghost taken = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Dropped { request: id });
                assert forall|x: RequestId| x != id implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
                lemma_sched_frame(before, *self, slot as int, id);
                lemma_frame_trans(pre, before, *self, slot as int, id);
            }
        }
        proof {
            assert(!self.scheduler.spec_requests_map().dom().contains(id));
        }

        // The pending answer forgets the request's reservation below: the ended request holds
        // none, whatever the pool answers it.
        let reserved = e.reserved;
        e.reserved = false;
        e.ended = Some(cause);
        e.restart();
        // The pool's late answer to a withdrawn reservation of the ended request is refused,
        // and the cells it or a commit left to such an answer are forgotten with the request:
        // its owner's detachment ([`Forget`]) frees them once no row of it runs, so nothing is
        // released while a launched row of it still reads its cells.
        e.unanswered = None;
        e.held = Vec::new();
        let idle = e.rows == 0 && e.handoff.is_none();
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, id);
            lemma_frame_trans(pre, before, *self, slot as int, id);
            assert(self.spec_link(slot as int, 0));
            let l2 = l.remove(slot as int);
            assert(spec_linked_except(pre, l2, slot as int)) by {
                assert forall|s: int| 0 <= s < pre.entries@.len() && s != slot implies
                    #[trigger] pre.spec_link(s, spec_lag(l2, s)) by {
                    assert(pre.spec_link(s, spec_lag(l, s)));
                };
            };
            assert(self.spec_link(slot as int, spec_lag(l2, slot as int)));
            lemma_conclude(pre, *self, slot as int, id, l2);
        }
        if reserved {
            let ghost before = *self;
            self.drop_planned(id);
            proof {
                lemma_same_links(before, *self, l.remove(slot as int));
            }
        }
        if idle {
            self.forget(slot, Ghost(l.remove(slot as int)));
        }
        // A wave-selected request that ended without handing off (`End::Handed`) will never
        // receive `Input::LendReturned`; release its wave slot immediately so the drain advances.
        if !matches!(cause, End::Handed) {
            let ghost before_rm = *self;
            self.wave_remove(id);
            proof {
                lemma_same_links(before_rm, *self, l.remove(slot as int));
            }
        }
    }

    /// The request in `slot` ended and nothing of it runs on the device: what it released is
    /// released, and its slot, record and execution-cache entry are forgotten.
    pub(super) fn forget(&mut self, slot: usize, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            old(self).spec_linked(l),
            !l.contains(slot as int),
        ensures
            final(self).wf(),
            final(self).spec_linked(l),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let forgettable = match &self.entries[slot] {
            Some(e) => match e.ended {
                Some(_) => e.rows == 0 && e.handoff.is_none(),
                None => false,
            },
            None => false,
        };
        if !forgettable {
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(l, slot as int)));
        }
        let e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let id = e.id;
        let group = e.group;
        let deferred = e.deferred;
        if deferred.len() > 0 {
            self.emit(Output::Release(Release { request: id, slot, group, cells: deferred }));
        }
        self.contexts.forget(slot);
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(id, slot, group, 0, &mut none);
        self.requests.take(ReqInput::Forget { request: id });
        self.drain_requests(End::Failed);
        let _ = self.ids.remove(&id);
        self.emit(Output::Forget(Forget { request: id }));
        proof {
            reveal(spec_forget);
            assert(self.requests.records_spec() == pre.requests.records_spec().remove(id));
            lemma_forgotten(pre, *self, slot as int, id, l);
        }
    }

    /// The pending answer and the rows set aside forget the reservation of `request`. Returns
    /// the positions the model stated for the request's next step when its row was set aside,
    /// which the scheduler no longer holds.
    pub(super) fn drop_planned(&mut self, request: RequestId) -> (stated: Option<u32>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
    {
        let _ = self.take_planned(request);
        self.drop_aside(request)
    }

    /// Takes the row of `request` out of the pending answer in place (zero extra heap
    /// allocation): its work leaves its batch (a batch left with no work leaves the answer), and
    /// its row leaves the answer's rows; an answer left with no row is no longer open. Returns
    /// the work and the row taken, if the answer held them.
    pub(super) fn take_planned(&mut self, request: RequestId) -> (res: Option<(Work, Planned)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).aside@ == old(self).aside@,
            res matches Some((w, p)) ==> w.request == request && p.row.request == request,
    {
        let (mut batches, mut planned) = match self.pending.take() {
            Some(p) => p,
            None => return None,
        };
        let mut taken_work: Option<Work> = None;
        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                bi <= batches@.len(),
                taken_work matches Some(w) ==> w.request == request,
            decreases batches@.len() - bi,
        {
            let mut hit = false;
            let mut wi: usize = 0;
            while wi < batches[bi].work.len()
                invariant
                    bi < batches@.len(),
                    wi <= batches@[bi as int].work@.len(),
                decreases batches@[bi as int].work@.len() - wi,
            {
                if batches[bi].work[wi].request == request {
                    hit = true;
                    break;
                }
                wi += 1;
            }
            if hit {
                let mut batch = vec_replace(&mut batches, bi, Batch { group: 0, work: Vec::new() });
                let mut j: usize = 0;
                while j < batch.work.len()
                    invariant
                        j <= batch.work@.len(),
                        taken_work matches Some(w) ==> w.request == request,
                    decreases batch.work@.len() - j,
                {
                    if batch.work[j].request == request {
                        let w = batch.work.remove(j);
                        if taken_work.is_none() {
                            taken_work = Some(w);
                        }
                    } else {
                        j += 1;
                    }
                }
                if batch.work.len() == 0 {
                    let _ = batches.remove(bi);
                } else {
                    let _ = vec_replace(&mut batches, bi, batch);
                    bi += 1;
                }
            } else {
                bi += 1;
            }
        }
        let mut taken_row: Option<Planned> = None;
        let mut pi: usize = 0;
        while pi < planned.len()
            invariant
                pi <= planned@.len(),
                taken_row matches Some(p) ==> p.row.request == request,
            decreases planned@.len() - pi,
        {
            if planned[pi].row.request == request {
                let p = planned.remove(pi);
                if taken_row.is_none() {
                    taken_row = Some(p);
                }
            } else {
                pi += 1;
            }
        }
        if planned.len() > 0 {
            self.pending = Some((batches, planned));
        }
        match (taken_work, taken_row) {
            (Some(w), Some(p)) => Some((w, p)),
            _ => None,
        }
    }

    /// The rows set aside forget the row of `request` in place, if they hold it; returns the
    /// positions the model stated for the request's next step when it was set aside.
    pub(super) fn drop_aside(&mut self, request: RequestId) -> (stated: Option<u32>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).pending == old(self).pending,
    {
        let mut stated: Option<u32> = None;
        let mut i: usize = 0;
        while i < self.aside.len()
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.pending == old(self).pending,
                i <= self.aside@.len(),
            decreases self.aside@.len() - i,
        {
            if self.aside[i].1.row.request == request {
                let row = self.aside.remove(i);
                stated = Some(row.2);
            } else {
                i += 1;
            }
        }
        stated
    }

    pub(super) fn cancelled(&mut self, request: RequestId)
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
        let running = match &self.entries[slot] {
            Some(e) => e.ended.is_none(),
            None => false,
        };
        if !running {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
            assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
        }
        self.end(slot, End::Cancelled, Ghost(Set::empty()));
    }
}

} // verus!

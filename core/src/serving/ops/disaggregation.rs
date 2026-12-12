//! P/D disaggregation: a request's committed positions lent to the host that continues it,
//! and imported from the host that lent them.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// The lender's side: the running request `request`, with no step in flight, no reservation
    /// and no row on the device, lends its committed positions to the host that continues it
    /// ([`Lend`]). It leaves the scheduler and an open question about it is answered by nothing;
    /// no step of it runs and none of its cells is released until the copy ends
    /// ([`Input::Lent`]). Any other request is refused. A request a lending drain holds lends
    /// for the drain ([`Lend::drains`]).
    pub(super) fn lend(&mut self, request: RequestId)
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
            Some(e) => e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none()
                && e.unanswered.is_none(),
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

        // The scheduler: the request leaves it; nothing of it is decided here any more.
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

        let group = e.group;
        let through = self.contexts.reqs[slot].n;
        let drain = e.lend_due;
        e.question = None;
        e.asked_at = (usize::MAX, usize::MAX);
        e.handoff = Some(Handoff::Lend);
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c == pre.contexts.reqs@[slot as int]);
            assert(spec_runs(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        let ghost lent = *self;
        self.emit(Output::Lend(Lend { request, slot, group, through, drain }));
        proof {
            lemma_same_links(lent, *self, Set::empty());
        }
    }

    /// The end of a [`Lend`]: the cells it read may be released. When the other host took its
    /// copy the request ends here ([`End::Handed`]); when it took none the request runs on here,
    /// unless a drain lent it: it leaves then as the drain evicts ([`End::Evicted`]), with no
    /// tail, and is computed again where it continues. A request that ended while its positions
    /// were copied is forgotten now.
    pub(super) fn lent(&mut self, lent: Lent)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let request = lent.request;
        let slot = lent.slot;
        let taken = lent.taken;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (ours, ended, due) = match &self.entries[slot] {
            Some(e) => (e.id == request && matches!(e.handoff, Some(Handoff::Lend)), e.ended.is_some(), e.lend_due),
            None => (false, false, false),
        };
        if !ours {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.set_handoff(slot, None);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        if ended {
            self.forget(slot, Ghost(Set::empty()));
            return;
        }
        if taken || due {
            proof {
                assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                lemma_except(*self, Set::empty(), slot as int);
                assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
            }
            let cause = if taken { End::Handed } else { End::Evicted };
            self.end(slot, cause, Ghost(Set::empty()));
        } else {
            self.ask_next(slot);
        }
    }

    /// The borrower's side, at the arrival of the request in `slot`: it imports the positions
    /// past the prefix it maps through `through`, which another host computed, as one step of
    /// its own (`Contexts` `Import`), placed and filled by the pool ([`Import`]); the model is
    /// asked nothing about it until the copy ends ([`Input::Imported`]). With nothing to import
    /// (the lend holds no position, or the request maps them all) the lend is given back
    /// ([`Return`]): the host that lent waits for an answer to every lend it made, and the model
    /// is asked for the request's next step once the pool answered ([`Input::Returned`]).
    pub(super) fn start_import(&mut self, slot: usize, through: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (request, group, rows, free) = match &self.entries[slot] {
            Some(e) => (e.id, e.group, e.rows, !e.reserved && e.ended.is_none() && e.handoff.is_none() && e.unanswered.is_none()),
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let held = match self.slot_of(request) {
            Some(s) => s == slot,
            None => false,
        };
        if !free || !runs || !held || self.contexts.reqs[slot].steps.len() > 0 {
            self.ask_next(slot);
            return;
        }
        if through <= self.contexts.reqs[slot].n || through > self.contexts.reqs[slot].rec.len() {
            // The request takes no position of the lend: the lend still stands at the host that
            // made it until this one answers it.
            let ghost before = *self;
            self.set_handoff(slot, Some(Handoff::Return));
            proof {
                lemma_same_marks(before, *self, Set::empty());
            }
            let ghost held_back = *self;
            self.emit(Output::Return(Return { request, slot, group }));
            proof {
                lemma_same_links(held_back, *self, Set::empty());
            }
            return;
        }
        let ghost before = *self;
        proof {
            assert(spec_import_enabled(self.contexts, slot, through));
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(before, Set::empty(), slot as int);
        }
        let n = self.contexts.reqs[slot].n;
        self.contexts.import(slot, through);
        let mut none: Vec<(usize, usize)> = Vec::new();
        let mut drained = self.drain_contexts(request, slot, group, 0, &mut none);
        let ghost imported = *self;
        self.set_marks(slot, true, rows);
        let ghost marked = *self;
        self.set_handoff(slot, Some(Handoff::Import));
        proof {
            reveal(spec_reserve);
            lemma_ctx_frame(before, imported, slot as int, request);
            lemma_same_frame(imported, marked, slot as int, request);
            lemma_same_frame(marked, *self, slot as int, request);
            lemma_frame_trans(before, imported, marked, slot as int, request);
            lemma_frame_trans(before, marked, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c0 = before.contexts.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            assert(c0.state == RequestState::Running);
            assert(r == before.requests.records_spec()[request]);
            assert(spec_runs(r, c0, before.entries@[slot as int].unwrap(), before.spec_scheduled(request), 0));
            assert(r.steps@.len() == 0);
            assert(c.steps@.len() == 1);
            assert(!c.steps@.last().forwarded);
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
        let ghost reserved = *self;
        match drained.picked.pop() {
            Some((base, top, reserve)) => {
                self.emit(Output::Import(Import { request, slot, group, base, top, reserve }));
            },
            None => {
                self.emit(Output::Import(Import { request, slot, group, base: n, top: through, reserve: Vec::new() }));
            },
        }
        proof {
            lemma_same_links(reserved, *self, Set::empty());
        }
    }

    /// The end of a [`Return`]: the lend the request arrived with waits for it no more, and the
    /// model is asked for the request's next step. A request that ended while the lend was given
    /// back is forgotten now.
    pub(super) fn returned(&mut self, returned: Returned)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let request = returned.request;
        let slot = returned.slot;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (ours, ended) = match &self.entries[slot] {
            Some(e) => (e.id == request && matches!(e.handoff, Some(Handoff::Return)), e.ended.is_some()),
            None => (false, false),
        };
        if !ours {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.set_handoff(slot, None);
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        if ended {
            self.forget(slot, Ghost(Set::empty()));
            return;
        }
        self.ask_next(slot);
    }

    /// The end of an [`Import`]. With the other host's tokens, the import's step lands as a row
    /// of the request does: `Contexts` places it, records what the other host computed and
    /// commits it, publishing the blocks and snapshots it filled under the layer's own keys
    /// ([`Publish`]); `Requests` takes the same step, commits its positions and records the
    /// tokens, which reach the client ([`Emit`]). When the copy failed, the reservation is
    /// dropped and the request computes those positions here; the pool entered none of the
    /// import's blocks in the owner's table, so nothing of the reservation is released. A request that ended
    /// while its positions were copied is forgotten now.
    pub(super) fn imported(&mut self, imported: Imported)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let request = imported.request;
        let slot = imported.slot;
        let top = imported.top;
        let tokens = imported.tokens;
        let adopted = imported.adopted;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            // An end of the request leaves every agreement in force.
            assert(Set::<int>::empty().remove(slot as int) =~= Set::<int>::empty());
        }
        let (ours, ended, group, rows) = match &self.entries[slot] {
            Some(e) => (e.id == request && matches!(e.handoff, Some(Handoff::Import)), e.ended.is_some(), e.group, e.rows),
            None => (false, false, 0, 0),
        };
        if !ours {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        if ended {
            self.set_handoff(slot, None);
            proof {
                assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                assert(!pre.entries@[slot as int].unwrap().reserved);
                assert(spec_same_answers(pre, *self));
                lemma_same_marks(pre, *self, Set::empty());
            }
            self.forget(slot, Ghost(Set::empty()));
            return;
        }

        // The import's step is the request's only one, unplaced, and the scheduler holds none.
        let held = match self.slot_of(request) {
            Some(s) => s == slot,
            None => false,
        };
        let steps = &self.contexts.reqs[slot].steps;
        let shaped = steps.len() == 1 && !steps[0].placed && !steps[0].forwarded && steps[0].asked == top;
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let launches = match self.requests.get(request) {
            Some(record) => record.steps.len() == 0 && record.steps.len() < self.requests.max_in_flight()
                && record.rec_pos <= usize::MAX - top,
            None => false,
        };
        if !held || !shaped || !runs || !launches || rows != 0 || self.scheduler.pending(request).is_some() {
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
        let ghost c0 = pre.contexts.reqs@[slot as int];
        let ghost r0 = pre.requests.records_spec()[request];
        let ghost e0 = pre.entries@[slot as int].unwrap();
        proof {
            assert(spec_runs(r0, c0, e0, pre.spec_scheduled(request), 0));
            assert(pre.spec_scheduled(request) is None);
            assert(r0.steps@.len() == 0);
        }

        let tokens = match tokens {
            Some(tokens) => tokens,
            None => {
                // The copy failed: the reservation is dropped, and the request computes the
                // positions here from those it maps.
                let ghost before = *self;
                self.contexts.short(slot);
                let mut none: Vec<(usize, usize)> = Vec::new();
                let _ = self.drain_contexts(request, slot, group, 0, &mut none);
                let ghost shorted = *self;
                proof {
                    reveal(spec_short);
                    lemma_ctx_frame(before, shorted, slot as int, request);
                    lemma_frame_trans(pre, before, shorted, slot as int, request);
                }
                if self.contexts.reqs[slot].steps.len() > 0 {
                    // `Contexts` kept the reservation: the request cannot go on.
                    self.set_marks(slot, false, 0);
                    self.set_handoff(slot, None);
                    proof {
                        lemma_same_answers(pre, *self, Seq::empty());
                    }
                    self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                    return;
                }
                self.set_marks(slot, false, 0);
                let ghost marked = *self;
                self.set_handoff(slot, None);
                proof {
                    lemma_same_frame(shorted, marked, slot as int, request);
                    lemma_same_frame(marked, *self, slot as int, request);
                    lemma_frame_trans(before, shorted, marked, slot as int, request);
                    lemma_frame_trans(before, marked, *self, slot as int, request);
                    let r = self.requests.records_spec()[request];
                    let c = self.contexts.reqs@[slot as int];
                    assert(r == r0);
                    assert(c.state == RequestState::Running);
                    assert(c.n == c0.n);
                    assert(c.rec@ == c0.rec@);
                    assert(c.steps@.len() == 0);
                    assert(spec_runs(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request), 0));
                    assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    lemma_conclude(pre, *self, slot as int, request, Set::empty());
                }
                self.ask_next(slot);
                return;
            },
        };

        // `Contexts`: the pool placed the import's reservation.
        let ghost before = *self;
        self.contexts.take(CtxInput::Placed { request: slot, through: top });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        let ghost placed = *self;
        proof {
            reveal(spec_placed);
            lemma_ctx_frame(before, placed, slot as int, request);
        }
        let ok = self.contexts.reqs[slot].steps.len() == 1 && self.contexts.reqs[slot].steps[0].placed;
        if !ok {
            proof {
                lemma_frame_trans(pre, before, placed, slot as int, request);
            }
            self.set_marks(slot, false, 0);
            self.set_handoff(slot, None);
            proof {
                lemma_same_answers(pre, *self, Seq::empty());
            }
            self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
            return;
        }
        let ghost c1 = self.contexts.reqs@[slot as int];
        proof {
            reveal(spec_placed);
            assert(c1.state == RequestState::Running);
            assert(c1.n == c0.n);
            assert(c1.rec@ == c0.rec@);
            assert(!c1.steps@[0].forwarded);
            lemma_none_ran(c1.steps@);
        }

        // `Requests`: the import is the request's step, launched as a row's is.
        let bound = self.contexts.reqs[slot].steps[0].bound;
        self.requests.take(ReqInput::Launch { request, bound });
        self.drain_requests(End::Failed);
        let ghost launched = *self;
        proof {
            lemma_req_frame(placed, launched, slot as int, request);
            lemma_frame_trans(pre, before, placed, slot as int, request);
            lemma_frame_trans(pre, placed, launched, slot as int, request);
        }
        let in_flight = match self.requests.get(request) {
            Some(record) => record.steps.len() == 1,
            None => false,
        };
        if !in_flight {
            self.set_marks(slot, false, 0);
            self.set_handoff(slot, None);
            proof {
                lemma_same_answers(pre, *self, Seq::empty());
            }
            self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
            return;
        }
        let ghost r1 = self.requests.records_spec()[request];
        proof {
            assert(r1.state == RecordState::Running);
            assert(r1.mounted);
            assert(r1.rec_pos == r0.rec_pos);
            assert(r1.prompt@ == r0.prompt@);
            assert(r1.generated@ == r0.generated@);
            assert(!r1.steps@[0].context_committed);
            assert(r1.steps@[0].ranks_done.set_view() =~= Set::<u32>::empty());
            assert(r0.rec_pos == c0.n);
        }

        // `Contexts`: what the other host computed lands, publishing what it filled. The import
        // is the request's only step and the pool placed it, so the commit leaves no cell to an
        // answer of the pool (its `dropped` is empty).
        let mut dropped: Vec<(usize, usize)> = Vec::new();
        let landed = self.land_row((slot, request, group), 0, &tokens, adopted, &mut dropped, Ghost(pre));
        let (n, m, length) = match landed {
            Some(landed) => landed,
            None => {
                self.set_marks(slot, false, 0);
                self.set_handoff(slot, None);
                proof {
                    lemma_same_answers(pre, *self, Seq::empty());
                }
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                return;
            },
        };

        // `Requests`: the same positions commit, and the tokens are recorded.
        let ghost toks = tokens@;
        let recorded = self.record_row(Ghost(slot as int), request, (n, m), tokens, BTreeMap::new(), Ghost(pre));
        self.set_marks(slot, false, 0);
        self.set_handoff(slot, None);
        proof {
            lemma_same_answers(pre, *self, Seq::empty());
        }
        match recorded {
            None => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                return;
            },
            Some(true) => {
                self.end_framed(slot, End::Stopped, Ghost(pre), Ghost(Set::empty()), Ghost(request));
                return;
            },
            Some(false) => {},
        }
        if length {
            self.end_framed(slot, End::Length, Ghost(pre), Ghost(Set::empty()), Ghost(request));
            return;
        }
        proof {
            let r3 = self.requests.records_spec()[request];
            let c3 = self.contexts.reqs@[slot as int];
            let e3 = self.entries@[slot as int].unwrap();
            assert(c3.rec@ =~= r3.prompt@ + r3.generated@) by {
                assert(r0.prompt@ + r0.generated@ + toks =~= r0.prompt@ + (r0.generated@ + toks));
            };
            assert(self.spec_scheduled(request) is None);
            assert(spec_runs(r3, c3, e3, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.ask_next(slot);
    }
}

} // verus!

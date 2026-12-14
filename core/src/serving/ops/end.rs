//! The end of a request: it is ended in every machine for its cause and forgotten once no
//! launched row of it is on the device; a cancellation ends it.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

/// Whether any work item in `work` names `request`.
pub(crate) open spec fn spec_work_mentions(work: Seq<Work>, request: RequestId) -> bool {
    exists|k: int| 0 <= k < work.len() && (#[trigger] work[k]).request == request
}

/// Composes two [`spec_removed_req`] relations across sequence concatenation.
proof fn lemma_removed_req_concat(
    o0: Seq<Planned>,
    o1: Seq<Planned>,
    a0: Seq<Planned>,
    a1: Seq<Planned>,
    request: RequestId,
)
    requires
        spec_removed_req(o0, o1, request),
        spec_removed_req(a0, a1, request),
    ensures
        spec_removed_req(o0 + a0, o1 + a1, request),
{
    let r0 = o0 + a0;
    let r1 = o1 + a1;
    assert forall|i: int| 0 <= i < r1.len() implies {
        &&& (#[trigger] r1[i]).row.request != request
        &&& r0.contains(r1[i])
    } by {
        if i < o1.len() {
            assert(r1[i] == o1[i]);
            assert(o0.contains(o1[i]));
            let j = choose|j: int| 0 <= j < o0.len() && o0[j] == o1[i];
            assert(r0[j] == r1[i]);
        } else {
            let ai = i - o1.len();
            assert(r1[i] == a1[ai]);
            assert(a0.contains(a1[ai]));
            let j = choose|j: int| 0 <= j < a0.len() && a0[j] == a1[ai];
            assert(r0[o0.len() + j] == r1[i]);
        }
    };
    assert forall|i: int| 0 <= i < r0.len() && (#[trigger] r0[i]).row.request != request
        implies r1.contains(r0[i]) by {
        if i < o0.len() {
            assert(r0[i] == o0[i]);
            assert(o1.contains(o0[i]));
            let j = choose|j: int| 0 <= j < o1.len() && o1[j] == o0[i];
            assert(r1[j] == r0[i]);
        } else {
            let ai = i - o0.len();
            assert(r0[i] == a0[ai]);
            assert(a1.contains(a0[ai]));
            let j = choose|j: int| 0 <= j < a1.len() && a1[j] == a0[ai];
            assert(r1[o1.len() + j] == r0[i]);
        }
    };
    if forall|i: int, j: int| 0 <= i < j < r0.len()
        ==> (#[trigger] r0[i]).row.request != (#[trigger] r0[j]).row.request
    {
        assert forall|i: int, j: int| 0 <= i < j < o0.len()
            implies (#[trigger] o0[i]).row.request != (#[trigger] o0[j]).row.request by {
            assert(r0[i] == o0[i] && r0[j] == o0[j]);
        };
        assert forall|i: int, j: int| 0 <= i < j < a0.len()
            implies (#[trigger] a0[i]).row.request != (#[trigger] a0[j]).row.request by {
            assert(r0[o0.len() + i] == a0[i] && r0[o0.len() + j] == a0[j]);
        };
        assert forall|i: int, j: int| 0 <= i < j < r1.len()
            implies (#[trigger] r1[i]).row.request != (#[trigger] r1[j]).row.request by {
            if i < o1.len() && j < o1.len() {
                assert(r1[i] == o1[i] && r1[j] == o1[j]);
            } else if i >= o1.len() && j >= o1.len() {
                assert(r1[i] == a1[i - o1.len()] && r1[j] == a1[j - o1.len()]);
            } else {
                assert(r1[i] == o1[i] && r1[j] == a1[j - o1.len()]);
                let k0 = choose|k0: int| 0 <= k0 < o0.len() && o0[k0] == o1[i];
                let k1 = choose|k1: int| 0 <= k1 < a0.len() && a0[k1] == a1[j - o1.len()];
                assert(r0[k0] == o1[i] && r0[o0.len() + k1] == a1[j - o1.len()]);
                assert(k0 < o0.len() + k1);
            }
        };
    }
}

impl Serving {
    /// Ends the request in `slot` in every machine for `cause`: `Contexts` discards it,
    /// `Requests` discards its record unless a stop fact ended it, the scheduler drops it and the
    /// pending answer forgets its reservation. It is forgotten at once when no launched row of it
    /// is on the device, else once the last ends.
    pub(super) fn end(&mut self, slot: usize, cause: End, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            spec_linked_except(*old(self), l, slot as int),
            spec_answered(*old(self), Seq::empty()),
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
            spec_answered(*final(self), Seq::empty()),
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

        // `Contexts`: the request ends, whatever steps it has in flight. Record `Contexts`'s
        // committed position before `discard` zeroes `n` so queued rows still heading to the
        // device restate against the exact position `Contexts` published and released blocks
        // around rather than `Requests`'s stop-truncated `rec_pos`.
        let ends = match self.contexts.reqs[slot].state {
            RequestState::Running | RequestState::Waiting => true,
            _ => false,
        };
        let committed = if ends { self.contexts.reqs[slot].n } else { self.contexts.max_len };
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
        e.committed = committed;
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
                assert(spec_entries_indexed(pre)) by {
                    assert forall|k: int| 0 <= k < pre.entries@.len() && (#[trigger] pre.entries@[k]) is Some implies {
                        let x = pre.entries@[k].unwrap().id;
                        &&& pre.ids.map_view().dom().contains(x)
                        &&& pre.ids.map_view()[x] == k
                    } by {
                        if k != slot as int {
                            assert(pre.spec_link(k, spec_lag(l, k)));
                        }
                    };
                };
                lemma_answered_wf(pre, Seq::empty());
                assert(spec_rows(before, Seq::empty()) =~= spec_rows(pre, Seq::empty()));
                lemma_answered_drop_one(pre, *self, slot as int, id);
            }
        } else {
            proof {
                assert(spec_same_answers(pre, *self));
                lemma_same_answers(pre, *self, Seq::empty());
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
            spec_answered(*old(self), Seq::empty()),
            !l.contains(slot as int),
        ensures
            final(self).wf(),
            final(self).spec_linked(l),
            spec_answered(*final(self), Seq::empty()),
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
            spec_pending_wf(old(self).pending) ==> spec_pending_wf(final(self).pending),
            spec_aside_wf(old(self).aside@) ==> spec_aside_wf(final(self).aside@),
            spec_removed_req(
                spec_rows(*old(self), Seq::empty()),
                spec_rows(*final(self), Seq::empty()),
                request,
            ),
    {
        let ghost pre = *self;
        let _ = self.take_planned(request);
        let ghost mid = *self;
        let stated = self.drop_aside(request);
        proof {
            let o0 = match pre.pending { Some(p) => p.1@, None => Seq::<Planned>::empty() };
            let o1 = match mid.pending { Some(p) => p.1@, None => Seq::<Planned>::empty() };
            let a0 = pre.aside@.map_values(|a: (Work, Planned, u32)| a.1);
            let a1 = self.aside@.map_values(|a: (Work, Planned, u32)| a.1);
            assert(spec_rows(pre, Seq::empty()) =~= o0 + a0);
            assert(spec_rows(*self, Seq::empty()) =~= o1 + a1);
            lemma_removed_req_concat(o0, o1, a0, a1, request);
        }
        stated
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
            spec_pending_wf(old(self).pending) ==> spec_pending_wf(final(self).pending),
            spec_removed_req(
                match old(self).pending {
                    Some(p) => p.1@,
                    None => Seq::<Planned>::empty(),
                },
                match final(self).pending {
                    Some(p) => p.1@,
                    None => Seq::<Planned>::empty(),
                },
                request,
            ),
            res matches Some((w, p)) ==> {
                &&& w.request == request
                &&& p.row.request == request
                &&& old(self).pending is Some
                &&& old(self).pending.unwrap().1@.contains(p)
            },
            (spec_pending_wf(old(self).pending) && res is None) ==> (
                match final(self).pending {
                    Some(p) => p.1@,
                    None => Seq::<Planned>::empty(),
                } =~= match old(self).pending {
                    Some(p) => p.1@,
                    None => Seq::<Planned>::empty(),
                }
            ),
    {
        let (mut batches, mut planned) = match self.pending.take() {
            Some(p) => p,
            None => return None,
        };
        let ghost orig_batches = batches@;
        let ghost orig_planned = planned@;
        let mut taken_work: Option<Work> = None;
        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                bi <= batches@.len(),
                taken_work matches Some(w) ==> w.request == request,
                forall|r: RequestId| r != request ==> (
                    crate::scheduler::spec_batches_mention(batches@, r)
                        <==> crate::scheduler::spec_batches_mention(orig_batches, r)
                ),
                crate::scheduler::spec_batches_mention(orig_batches, request) ==> (
                    taken_work is Some
                    || exists|b: int, w: int|
                        bi <= b < batches@.len()
                        && 0 <= w < batches@[b].work@.len()
                        && (#[trigger] batches@[b].work@[w]).request == request
                ),
            decreases batches@.len() - bi,
        {
            let ghost batches_pre = batches@;
            let mut hit = false;
            let mut wi: usize = 0;
            while wi < batches[bi].work.len() && !hit
                invariant
                    bi < batches@.len(),
                    wi <= batches@[bi as int].work@.len(),
                    !hit ==> forall|k: int| 0 <= k < wi ==> (#[trigger] batches@[bi as int].work@[k]).request != request,
                    hit ==> exists|k: int| 0 <= k < batches@[bi as int].work@.len() && (#[trigger] batches@[bi as int].work@[k]).request == request,
                decreases batches@[bi as int].work@.len() - wi,
            {
                if batches[bi].work[wi].request == request {
                    hit = true;
                }
                wi += 1;
            }
            if hit {
                let mut batch = vec_replace(&mut batches, bi, Batch { group: 0, work: Vec::new() });
                let ghost work_pre = batch.work@;
                let mut j: usize = 0;
                while j < batch.work.len()
                    invariant
                        j <= batch.work@.len(),
                        taken_work matches Some(w) ==> w.request == request,
                        forall|r: RequestId| r != request ==> (
                            #[trigger] spec_work_mentions(batch.work@, r)
                            <==> spec_work_mentions(work_pre, r)
                        ),
                        spec_work_mentions(work_pre, request) ==> (
                            taken_work is Some
                            || exists|k: int| j <= k < batch.work@.len() && (#[trigger] batch.work@[k]).request == request
                        ),
                    decreases batch.work@.len() - j,
                {
                    if batch.work[j].request == request {
                        let ghost cur_w = batch.work@;
                        let w = batch.work.remove(j);
                        if taken_work.is_none() {
                            taken_work = Some(w);
                        }
                        proof {
                            assert forall|r: RequestId| r != request implies (
                                #[trigger] spec_work_mentions(batch.work@, r)
                                <==> spec_work_mentions(cur_w, r)
                            ) by {
                                if spec_work_mentions(batch.work@, r) {
                                    let k = choose|k: int| 0 <= k < batch.work@.len() && batch.work@[k].request == r;
                                    let k0 = if k < j as int { k } else { k + 1 };
                                    assert(cur_w[k0] == batch.work@[k]);
                                }
                                if spec_work_mentions(cur_w, r) {
                                    let k = choose|k: int| 0 <= k < cur_w.len() && cur_w[k].request == r;
                                    assert(k != j as int);
                                    let k1 = if k < j as int { k } else { k - 1 };
                                    assert(batch.work@[k1] == cur_w[k]);
                                }
                            };
                        }
                    } else {
                        j += 1;
                    }
                }
                proof {
                    assert(spec_work_mentions(work_pre, request));
                    assert(taken_work is Some);
                }
                if batch.work.len() == 0 {
                    let _ = batches.remove(bi);
                    proof {
                        assert forall|r: RequestId| r != request implies (
                            crate::scheduler::spec_batches_mention(batches@, r)
                                <==> crate::scheduler::spec_batches_mention(batches_pre, r)
                        ) by {
                            if crate::scheduler::spec_batches_mention(batches@, r) {
                                let (b, w) = choose|b: int, w: int|
                                    0 <= b < batches@.len() && 0 <= w < batches@[b].work@.len()
                                    && batches@[b].work@[w].request == r;
                                let b0 = if b < bi as int { b } else { b + 1 };
                                assert(batches_pre[b0].work@[w] == batches@[b].work@[w]);
                            }
                            if crate::scheduler::spec_batches_mention(batches_pre, r) {
                                let (b, w) = choose|b: int, w: int|
                                    0 <= b < batches_pre.len() && 0 <= w < batches_pre[b].work@.len()
                                    && batches_pre[b].work@[w].request == r;
                                assert(b != bi as int) by {
                                    if b == bi as int {
                                        assert(work_pre[w].request == r);
                                        assert(spec_work_mentions(work_pre, r));
                                        assert(spec_work_mentions(batch.work@, r));
                                    }
                                };
                                let b1 = if b < bi as int { b } else { b - 1 };
                                assert(batches@[b1].work@[w] == batches_pre[b].work@[w]);
                            }
                        };
                    }
                } else {
                    let ghost batch_w = batch.work@;
                    let _ = vec_replace(&mut batches, bi, batch);
                    proof {
                        assert forall|r: RequestId| r != request implies (
                            crate::scheduler::spec_batches_mention(batches@, r)
                                <==> crate::scheduler::spec_batches_mention(batches_pre, r)
                        ) by {
                            if crate::scheduler::spec_batches_mention(batches@, r) {
                                let (b, w) = choose|b: int, w: int|
                                    0 <= b < batches@.len() && 0 <= w < batches@[b].work@.len()
                                    && batches@[b].work@[w].request == r;
                                if b == bi as int {
                                    assert(batch_w[w].request == r);
                                    assert(spec_work_mentions(batch_w, r));
                                    assert(spec_work_mentions(work_pre, r));
                                    let k = choose|k: int| 0 <= k < work_pre.len() && work_pre[k].request == r;
                                    assert(batches_pre[bi as int].work@[k].request == r);
                                } else {
                                    assert(batches_pre[b].work@[w] == batches@[b].work@[w]);
                                }
                            }
                            if crate::scheduler::spec_batches_mention(batches_pre, r) {
                                let (b, w) = choose|b: int, w: int|
                                    0 <= b < batches_pre.len() && 0 <= w < batches_pre[b].work@.len()
                                    && batches_pre[b].work@[w].request == r;
                                if b == bi as int {
                                    assert(work_pre[w].request == r);
                                    assert(spec_work_mentions(work_pre, r));
                                    assert(spec_work_mentions(batch_w, r));
                                    let k = choose|k: int| 0 <= k < batch_w.len() && batch_w[k].request == r;
                                    assert(batches@[bi as int].work@[k].request == r);
                                } else {
                                    assert(batches@[b].work@[w] == batches_pre[b].work@[w]);
                                }
                            }
                        };
                    }
                    bi += 1;
                }
            } else {
                proof {
                    if crate::scheduler::spec_batches_mention(orig_batches, request) && taken_work is None {
                        let (b, w) = choose|b: int, w: int|
                            bi <= b < batches@.len()
                            && 0 <= w < batches@[b].work@.len()
                            && (#[trigger] batches@[b].work@[w]).request == request;
                        assert(b != bi as int);
                        assert(bi + 1 <= b < batches@.len() && 0 <= w < batches@[b].work@.len() && batches@[b].work@[w].request == request);
                    }
                }
                bi += 1;
            }
        }
        let mut taken_row: Option<Planned> = None;
        let mut pi: usize = 0;
        while pi < planned.len()
            invariant
                pi <= planned@.len(),
                taken_row matches Some(p) ==> p.row.request == request && orig_planned.contains(p),
                forall|k: int| 0 <= k < pi ==> (#[trigger] planned@[k]).row.request != request,
                forall|k: int| 0 <= k < planned@.len() ==> orig_planned.contains(#[trigger] planned@[k]),
                forall|k: int| 0 <= k < orig_planned.len() && (#[trigger] orig_planned[k]).row.request != request
                    ==> planned@.contains(orig_planned[k]),
                (forall|i: int, j: int| 0 <= i < j < orig_planned.len()
                    ==> (#[trigger] orig_planned[i]).row.request != (#[trigger] orig_planned[j]).row.request)
                    ==> (forall|i: int, j: int| 0 <= i < j < planned@.len()
                        ==> (#[trigger] planned@[i]).row.request != (#[trigger] planned@[j]).row.request),
                taken_row is None ==> planned@ =~= orig_planned,
                (exists|k: int| 0 <= k < orig_planned.len() && (#[trigger] orig_planned[k]).row.request == request) ==> (
                    taken_row is Some
                    || exists|k: int| pi <= k < planned@.len() && (#[trigger] planned@[k]).row.request == request
                ),
            decreases planned@.len() - pi,
        {
            if planned[pi].row.request == request {
                let ghost cur_p = planned@;
                let p = planned.remove(pi);
                if taken_row.is_none() {
                    taken_row = Some(p);
                }
                proof {
                    assert forall|k: int| 0 <= k < planned@.len() implies orig_planned.contains(#[trigger] planned@[k]) by {
                        let k0 = if k < pi as int { k } else { k + 1 };
                        assert(planned@[k] == cur_p[k0]);
                    };
                    assert forall|k: int| 0 <= k < orig_planned.len() && (#[trigger] orig_planned[k]).row.request != request
                        implies planned@.contains(orig_planned[k]) by {
                        let j = choose|j: int| 0 <= j < cur_p.len() && cur_p[j] == orig_planned[k];
                        assert(j != pi as int);
                        let j1 = if j < pi as int { j } else { j - 1 };
                        assert(planned@[j1] == cur_p[j]);
                    };
                    if forall|i: int, j: int| 0 <= i < j < orig_planned.len()
                        ==> (#[trigger] orig_planned[i]).row.request != (#[trigger] orig_planned[j]).row.request
                    {
                        assert forall|i: int, j: int| 0 <= i < j < planned@.len()
                            implies (#[trigger] planned@[i]).row.request != (#[trigger] planned@[j]).row.request by {
                            let i0 = if i < pi as int { i } else { i + 1 };
                            let j0 = if j < pi as int { j } else { j + 1 };
                            assert(planned@[i] == cur_p[i0] && planned@[j] == cur_p[j0] && i0 < j0);
                        };
                    }
                }
            } else {
                pi += 1;
            }
        }
        if planned.len() > 0 {
            self.pending = Some((batches, planned));
        }
        proof {
            if spec_pending_wf(old(self).pending) {
                if self.pending is Some {
                    let p = self.pending.unwrap();
                    assert forall|i: int| 0 <= i < p.1@.len()
                        implies crate::scheduler::spec_batches_mention(p.0@, (#[trigger] p.1@[i]).row.request) by {
                        assert(p.1@[i].row.request != request);
                        assert(orig_planned.contains(p.1@[i]));
                        let j = choose|j: int| 0 <= j < orig_planned.len() && orig_planned[j] == p.1@[i];
                        assert(crate::scheduler::spec_batches_mention(orig_batches, orig_planned[j].row.request));
                    };
                }
                if taken_row is Some {
                    let p = taken_row.unwrap();
                    let j = choose|j: int| 0 <= j < orig_planned.len() && orig_planned[j] == p;
                    assert(crate::scheduler::spec_batches_mention(orig_batches, orig_planned[j].row.request));
                    assert(taken_work is Some);
                }
            }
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
            spec_aside_wf(old(self).aside@) ==> spec_aside_wf(final(self).aside@),
            spec_removed_req(
                old(self).aside@.map_values(|a: (Work, Planned, u32)| a.1),
                final(self).aside@.map_values(|a: (Work, Planned, u32)| a.1),
                request,
            ),
    {
        let ghost orig_aside = self.aside@;
        let ghost orig_rows = orig_aside.map_values(|a: (Work, Planned, u32)| a.1);
        proof {
            assert forall|k: int| 0 <= k < self.aside@.len() implies orig_rows.contains((#[trigger] self.aside@[k]).1) by {
                assert(orig_rows[k] == self.aside@[k].1);
            };
            if forall|a: int, b: int| 0 <= a < b < orig_rows.len()
                ==> (#[trigger] orig_rows[a]).row.request != (#[trigger] orig_rows[b]).row.request
            {
                assert forall|a: int, b: int| 0 <= a < b < self.aside@.len()
                    implies (#[trigger] self.aside@[a]).1.row.request != (#[trigger] self.aside@[b]).1.row.request by {
                    assert(orig_rows[a] == self.aside@[a].1 && orig_rows[b] == self.aside@[b].1);
                };
            }
        }
        let mut stated: Option<u32> = None;
        let mut i: usize = 0;
        while i < self.aside.len()
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.pending == old(self).pending,
                i <= self.aside@.len(),
                spec_aside_wf(orig_aside) ==> spec_aside_wf(self.aside@),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.aside@[k]).1.row.request != request,
                forall|k: int| 0 <= k < self.aside@.len() ==> orig_rows.contains((#[trigger] self.aside@[k]).1),
                forall|k: int| 0 <= k < orig_rows.len() && (#[trigger] orig_rows[k]).row.request != request
                    ==> self.aside@.map_values(|a: (Work, Planned, u32)| a.1).contains(orig_rows[k]),
                (forall|a: int, b: int| 0 <= a < b < orig_rows.len()
                    ==> (#[trigger] orig_rows[a]).row.request != (#[trigger] orig_rows[b]).row.request)
                    ==> (forall|a: int, b: int| 0 <= a < b < self.aside@.len()
                        ==> (#[trigger] self.aside@[a]).1.row.request != (#[trigger] self.aside@[b]).1.row.request),
            decreases self.aside@.len() - i,
        {
            if self.aside[i].1.row.request == request {
                let ghost cur_a = self.aside@;
                let row = self.aside.remove(i);
                stated = Some(row.2);
                proof {
                    if spec_aside_wf(orig_aside) {
                        assert forall|k: int| 0 <= k < self.aside@.len()
                            implies (#[trigger] self.aside@[k]).0.request == self.aside@[k].1.row.request by {
                            let k0 = if k < i as int { k } else { k + 1 };
                            assert(self.aside@[k] == cur_a[k0]);
                        };
                    }
                    assert forall|k: int| 0 <= k < self.aside@.len()
                        implies orig_rows.contains((#[trigger] self.aside@[k]).1) by {
                        let k0 = if k < i as int { k } else { k + 1 };
                        assert(self.aside@[k] == cur_a[k0]);
                    };
                    let cur_rows = cur_a.map_values(|a: (Work, Planned, u32)| a.1);
                    let new_rows = self.aside@.map_values(|a: (Work, Planned, u32)| a.1);
                    assert forall|k: int| 0 <= k < orig_rows.len() && (#[trigger] orig_rows[k]).row.request != request
                        implies new_rows.contains(orig_rows[k]) by {
                        assert(cur_rows.contains(orig_rows[k]));
                        let j = choose|j: int| 0 <= j < cur_rows.len() && cur_rows[j] == orig_rows[k];
                        assert(j != i as int);
                        let j1 = if j < i as int { j } else { j - 1 };
                        assert(new_rows[j1] == cur_rows[j]);
                    };
                    if forall|a: int, b: int| 0 <= a < b < orig_rows.len()
                        ==> (#[trigger] orig_rows[a]).row.request != (#[trigger] orig_rows[b]).row.request
                    {
                        assert forall|a: int, b: int| 0 <= a < b < self.aside@.len()
                            implies (#[trigger] self.aside@[a]).1.row.request != (#[trigger] self.aside@[b]).1.row.request by {
                            let a0 = if a < i as int { a } else { a + 1 };
                            let b0 = if b < i as int { b } else { b + 1 };
                            assert(self.aside@[a] == cur_a[a0] && self.aside@[b] == cur_a[b0] && a0 < b0);
                        };
                    }
                }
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

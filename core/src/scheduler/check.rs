//! `Check` and `JudgeStall` of `Scheduler.tla`: the judgment of an answer of the step's
//! decision, and of a decision that passed a ready request over for too long.

// The scheduler's imports, types and specification.
use super::*;

verus! {

impl Scheduler {
    /// Counts an accepted answer against every request that was ready: one the answer gave tokens
    /// starts over, one it passed over is one step closer to the bound.
    pub(super) fn judge_stall_marked(
        &mut self,
        given: &IndexSet,
        Ghost(batches): Ghost<Seq<Batch>>,
    )
        requires
            old(self).inv(),
            given.wf(),
            given.len_spec() == old(self).requests.keys_spec().len(),
            forall|idx: int| 0 <= idx < old(self).requests.keys_spec().len() ==>
                ((#[trigger] given.has(idx)) <==> spec_batches_mention(batches, old(self).requests.keys_spec()[idx])),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running@ =~= old(self).running@,
            final(self).group_batches@ =~= old(self).group_batches@,
            final(self).group_steps@ =~= old(self).group_steps@,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).spec_req_map().dom() == old(self).spec_req_map().dom(),
            forall|id: RequestId| #[trigger] old(self).spec_req_map().dom().contains(id) ==> {
                let old_r = old(self).spec_req_map()[id];
                let new_r = final(self).spec_req_map()[id];
                &&& new_r.pending == old_r.pending
                &&& new_r.group == old_r.group
                &&& new_r.in_flight == old_r.in_flight
                &&& new_r.idle == Self::spec_next_idle(*old(self), batches, id)
            },
            if Self::spec_step_stalled(*old(self), batches) {
                exists|stalled_req: RequestId, steps: u32|
                    old(self).spec_ready(stalled_req)
                    && !spec_batches_mention(batches, stalled_req)
                    && steps == Self::spec_next_idle(*old(self), batches, stalled_req)
                    && steps > old(self).stall
                    && final(self).outputs.view() =~= old(self).outputs.view()
                        .push(Output::Fault(Fault::Stalled { request: stalled_req, steps }))
            } else {
                final(self).outputs.view() =~= old(self).outputs.view()
            },
    {
        if !self.has_free_group() {
            // No group has room, so no request is ready and the answer is judged against none.
            proof {
                assert forall|id: RequestId| #[trigger] old(self).spec_req_map().dom().contains(id) implies
                    self.spec_req_map()[id].idle == Self::spec_next_idle(*old(self), batches, id)
                by {
                    if old(self).spec_ready(id) {
                        lemma_ready_has_free_group(*old(self), id);
                    }
                };
                assert(!Self::spec_step_stalled(*old(self), batches)) by {
                    if Self::spec_step_stalled(*old(self), batches) {
                        let r = choose|r: RequestId|
                            old(self).spec_ready(r)
                            && !spec_batches_mention(batches, r)
                            && Self::spec_next_idle(*old(self), batches, r) > old(self).stall;
                        lemma_ready_has_free_group(*old(self), r);
                    }
                };
            }
            return;
        }

        let mut stalled: Option<Fault> = None;
        let ghost mut stalled_req_id: RequestId = 0;
        let ghost mut stalled_steps: u32 = 0;
        let n = self.requests.len();
        proof {
            self.requests.lemma_wf_facts();
        }
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == old(self).requests.keys_spec().len(),
                self.requests.wf(),
                self.requests.keys_spec() == old(self).requests.keys_spec(),
                self.spec_req_map().dom() == old(self).spec_req_map().dom(),
                self.budget == old(self).budget,
                self.stall == old(self).stall,
                self.running == old(self).running,
                self.group_batches == old(self).group_batches,
                self.group_steps == old(self).group_steps,
                self.step == old(self).step,
                self.refused == old(self).refused,
                self.now == old(self).now,
                self.outputs == old(self).outputs,
                old(self).inv(),
                old(self).spec_any_group_free(),
                given.wf(),
                given.len_spec() == n,
                forall|a: int, b: int|
                    0 <= a < n && 0 <= b < n && a != b ==>
                        old(self).requests.keys_spec()[a] != old(self).requests.keys_spec()[b],
                forall|idx: int| 0 <= idx < n ==>
                    ((#[trigger] given.has(idx)) <==> spec_batches_mention(batches, old(self).requests.keys_spec()[idx])),
                forall|k: int| 0 <= k < i ==> {
                    let id = #[trigger] old(self).requests.keys_spec()[k];
                    let old_r = old(self).spec_req_map()[id];
                    let new_r = self.spec_req_map()[id];
                    &&& new_r.pending == old_r.pending
                    &&& new_r.group == old_r.group
                    &&& new_r.in_flight == old_r.in_flight
                    &&& new_r.idle == Self::spec_next_idle(*old(self), batches, id)
                },
                forall|k: int| i <= k < n ==> {
                    let id = #[trigger] old(self).requests.keys_spec()[k];
                    self.spec_req_map()[id] == old(self).spec_req_map()[id]
                },
                match stalled {
                    Some(f) => {
                        &&& f == Fault::Stalled { request: stalled_req_id, steps: stalled_steps }
                        &&& old(self).spec_ready(stalled_req_id)
                        &&& !spec_batches_mention(batches, stalled_req_id)
                        &&& stalled_steps == Self::spec_next_idle(*old(self), batches, stalled_req_id)
                        &&& stalled_steps > old(self).stall
                    }
                    None => forall|k: int| 0 <= k < i ==> !(
                        old(self).spec_ready(#[trigger] old(self).requests.keys_spec()[k])
                        && !spec_batches_mention(batches, old(self).requests.keys_spec()[k])
                        && Self::spec_next_idle(*old(self), batches, old(self).requests.keys_spec()[k]) > old(self).stall
                    ),
                },
            decreases n - i,
        {
            let id = *self.requests.key_at(i);
            let r = *self.requests.val_at(i);
            proof {
                self.lemma_record_at(i as int);
                old(self).lemma_record_at(i as int);
                assert(r == old(self).spec_req_map()[id]);
            }
            let room = match r.group {
                None => true,
                Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
            };
            proof {
                assert((r.pending > 0 && r.in_flight < self.budget.call_window && room) <==> old(self).spec_ready(id));
            }

            if r.pending > 0 && r.in_flight < self.budget.call_window && room {
                if given.contains(i) {
                    self.set_record(i, Request { pending: r.pending, group: r.group, in_flight: r.in_flight, idle: 0 });
                } else {
                    let next_idle = r.idle.saturating_add(1);
                    self.set_record(i, Request { pending: r.pending, group: r.group, in_flight: r.in_flight, idle: next_idle });
                    let pick_stalled = match stalled {
                        None => true,
                        Some(Fault::Stalled { request: cur, .. }) => id < cur,
                        Some(_) => false,
                    };
                    if next_idle > self.stall && pick_stalled {
                        stalled = Some(Fault::Stalled {
                            request: id,
                            steps: next_idle,
                        });
                        proof {
                            stalled_req_id = id;
                            stalled_steps = next_idle;
                        }
                    }
                }
            }
            proof {
                assert(self.spec_req_map().dom() =~= old(self).spec_req_map().dom());
            }
            i += 1;
        }

        if let Some(fault) = stalled {
            self.outputs.push_back(Output::Fault(fault));
            proof {
                assert(Self::spec_step_stalled(*old(self), batches));
            }
        } else {
            proof {
                assert(!Self::spec_step_stalled(*old(self), batches)) by {
                    if Self::spec_step_stalled(*old(self), batches) {
                        let r = choose|r: RequestId|
                            old(self).spec_ready(r)
                            && !spec_batches_mention(batches, r)
                            && Self::spec_next_idle(*old(self), batches, r) > old(self).stall;
                        let k = old(self).lemma_index_exists(r);
                        assert(old(self).requests.keys_spec()[k] == r);
                        assert(false);
                    }
                };
            }
        }
        proof {
            assert forall|id: RequestId| #[trigger] old(self).spec_req_map().dom().contains(id) implies {
                let old_r = old(self).spec_req_map()[id];
                let new_r = self.spec_req_map()[id];
                &&& new_r.pending == old_r.pending
                &&& new_r.group == old_r.group
                &&& new_r.in_flight == old_r.in_flight
                &&& new_r.idle == Self::spec_next_idle(*old(self), batches, id)
            } by {
                let k = old(self).lemma_index_exists(id);
                assert(old(self).requests.keys_spec()[k] == id);
            };
        }
    }

    /// Holds a step's answer to the facts no type states: a request with steps in flight
    /// computes on the group computing them (`Pinned`), no request computes more tokens than it
    /// has waiting (`BeyondPending`), and the step stays within its budget (`BeyondBudget`). The
    /// answer's form is a decision's ([`Self::spec_batches_formed`]). On success, the set of
    /// requests the answer gives tokens. Zero heap allocations when `requests <= 256`.
    pub(super) fn check_and_mark(&self, batches: &[Batch]) -> (res: Result<IndexSet, Fault>)
        requires
            self.inv(),
            self.spec_batches_formed(batches@),
        ensures
            res.is_ok() <==> self.spec_batches_valid(batches@),
            match res {
                Ok(seen) => {
                    &&& seen.wf()
                    &&& seen.len_spec() == self.requests.keys_spec().len()
                    &&& forall|idx: int| 0 <= idx < self.requests.keys_spec().len() ==>
                        ((#[trigger] seen.has(idx)) <==> spec_batches_mention(batches@, self.requests.keys_spec()[idx]))
                }
                Err(_) => true,
            }
    {
        let mut seen_requests = IndexSet::new(self.requests.len());
        let mut tokens: u64 = 0;
        let mut tokens_overflow: bool = false;
        let mut req_count: usize = 0;

        proof {
            self.requests.lemma_wf_facts();
            assert(batches@.subrange(0, 0).len() == 0);
        }

        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                self.inv(),
                self.spec_batches_formed(batches@),
                bi <= batches@.len(),
                seen_requests.wf(),
                seen_requests.len_spec() == self.requests.keys_spec().len(),
                forall|a: int, b: int|
                    0 <= a < self.requests.keys_spec().len() && 0 <= b < self.requests.keys_spec().len() && a != b
                        ==> self.requests.keys_spec()[a] != self.requests.keys_spec()[b],
                forall|idx: int| 0 <= idx < self.requests.keys_spec().len() ==>
                    ((#[trigger] seen_requests.has(idx)) <==> spec_batches_mention(batches@.subrange(0, bi as int), self.requests.keys_spec()[idx])),
                forall|pb: int, pw: int|
                    0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() ==> {
                        let w = #[trigger] batches@[pb].work@[pw];
                        &&& match self.spec_requests_map()[w.request].1 {
                            None => true,
                            Some(rg) => rg == batches@[pb].group,
                        }
                        &&& w.tokens <= self.spec_requests_map()[w.request].0
                    },
                req_count as int == spec_total_requests(batches@.subrange(0, bi as int)),
                !tokens_overflow ==> tokens as int == spec_total_tokens(batches@.subrange(0, bi as int)),
                tokens_overflow ==> spec_total_tokens(batches@.subrange(0, bi as int)) > u64::MAX as int,
            decreases batches@.len() - bi,
        {
            let batch = &batches[bi];
            let ghost prev_batches = batches@.subrange(0, bi as int);
            let ghost prev_tokens = spec_total_tokens(prev_batches);
            let ghost prev_reqs = spec_total_requests(prev_batches);

            let mut wi: usize = 0;
            while wi < batch.work.len()
                invariant
                    self.inv(),
                    self.spec_batches_formed(batches@),
                    bi < batches@.len(),
                    batch == &batches@[bi as int],
                    wi <= batch.work@.len(),
                    prev_batches =~= batches@.subrange(0, bi as int),
                    prev_tokens == spec_total_tokens(prev_batches),
                    prev_reqs == spec_total_requests(prev_batches),
                    seen_requests.wf(),
                    seen_requests.len_spec() == self.requests.keys_spec().len(),
                    forall|a: int, b: int|
                        0 <= a < self.requests.keys_spec().len() && 0 <= b < self.requests.keys_spec().len() && a != b
                            ==> self.requests.keys_spec()[a] != self.requests.keys_spec()[b],
                    forall|idx: int| 0 <= idx < self.requests.keys_spec().len() ==>
                        ((#[trigger] seen_requests.has(idx)) <==> (
                            spec_batches_mention(prev_batches, self.requests.keys_spec()[idx])
                            || exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == self.requests.keys_spec()[idx]
                        )),
                    forall|pb: int, pw: int|
                        0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() ==> {
                            let w = #[trigger] batches@[pb].work@[pw];
                            &&& match self.spec_requests_map()[w.request].1 {
                                None => true,
                                Some(rg) => rg == batches@[pb].group,
                            }
                            &&& w.tokens <= self.spec_requests_map()[w.request].0
                        },
                    forall|pw: int|
                        0 <= pw < wi ==> {
                            let w = #[trigger] batch.work@[pw];
                            &&& match self.spec_requests_map()[w.request].1 {
                                None => true,
                                Some(rg) => rg == batch.group,
                            }
                            &&& w.tokens <= self.spec_requests_map()[w.request].0
                        },
                    req_count as int == prev_reqs + wi as int,
                    !tokens_overflow ==> tokens as int == prev_tokens + spec_batch_tokens(batch.work@.subrange(0, wi as int)),
                    tokens_overflow ==> prev_tokens + spec_batch_tokens(batch.work@.subrange(0, wi as int)) > u64::MAX as int,
                decreases batch.work@.len() - wi,
            {
                let work = &batch.work[wi];
                proof {
                    // The decision lent the request: the table holds it.
                    assert(self.spec_requests_map().dom().contains(batches@[bi as int].work@[wi as int].request));
                }
                let idx = match self.index_of(work.request) {
                    Some(idx) => idx,
                    None => {
                        proof {
                            assert(false);
                        }
                        0
                    },
                };
                let r = *self.requests.val_at(idx);

                let pinned = match r.group {
                    Some(rg) => rg != batch.group,
                    None => false,
                };
                if pinned {
                    proof {
                        assert(!self.spec_batches_valid(batches@));
                    }
                    return Err(Fault::Pinned {
                        request: work.request,
                        group: batch.group,
                    });
                }

                let req_pending = r.pending;
                if work.tokens > req_pending {
                    proof {
                        assert(!self.spec_batches_valid(batches@));
                    }
                    return Err(Fault::BeyondPending {
                        request: work.request,
                        tokens: work.tokens,
                        pending: req_pending,
                    });
                }

                // The answer names each request once, so this one is not marked yet.
                let ghost pre_seen_reqs = seen_requests;
                proof {
                    if pre_seen_reqs.has(idx as int) {
                        if spec_batches_mention(prev_batches, self.requests.keys_spec()[idx as int]) {
                            let (pb, pw) = choose|pb: int, pw: int|
                                0 <= pb < prev_batches.len()
                                && 0 <= pw < prev_batches[pb].work@.len()
                                && prev_batches[pb].work@[pw].request == work.request;
                            assert(batches@[pb].work@[pw].request == batches@[bi as int].work@[wi as int].request);
                            assert(pb != bi as int);
                        } else {
                            let pw = choose|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request;
                            assert(batches@[bi as int].work@[pw].request == batches@[bi as int].work@[wi as int].request);
                            assert(pw != wi as int);
                        }
                        assert(false);
                    }
                }
                seen_requests.insert(idx);

                // Every work item maps injectively into `0..self.requests.len()`, so
                // `req_count < self.requests.len() <= usize::MAX` before incrementing.
                proof {
                    assert(!pre_seen_reqs.has(idx as int));
                    assert(!spec_batches_mention(prev_batches, work.request));
                    assert(!(exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request));
                    assert forall|pb: int, pw: int|
                        0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() implies
                            self.requests.keys_spec().to_set().contains(batches@[pb].work@[pw].request)
                    by {
                        let r_id = batches@[pb].work@[pw].request;
                        assert(self.spec_requests_map().dom().contains(r_id));
                        let k = self.lemma_index_exists(r_id);
                        assert(self.requests.keys_spec()[k] == r_id);
                    };
                    assert forall|pw: int| 0 <= pw <= wi implies
                        self.requests.keys_spec().to_set().contains(batches@[bi as int].work@[pw].request)
                    by {
                        let r_id = batches@[bi as int].work@[pw].request;
                        assert(self.spec_requests_map().dom().contains(r_id));
                        let k = self.lemma_index_exists(r_id);
                        assert(self.requests.keys_spec()[k] == r_id);
                    };
                    assert forall|pb: int, pw1: int, pw2: int|
                        0 <= pb < bi && 0 <= pw1 < batches@[pb].work@.len()
                        && 0 <= pw2 <= wi implies
                            batches@[pb].work@[pw1].request != batches@[bi as int].work@[pw2].request
                    by {
                        assert(pb != bi as int);
                    };
                    assert forall|pw1: int, pw2: int|
                        0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 implies
                            batches@[bi as int].work@[pw1].request != batches@[bi as int].work@[pw2].request
                    by {
                        assert(pw1 != pw2);
                    };
                    lemma_distinct_req_count_bound(
                        self.requests.keys_spec(),
                        batches@,
                        bi as int,
                        wi as int,
                        &seen_requests,
                        req_count as int,
                    );
                    assert forall|k: int| 0 <= k < self.requests.keys_spec().len() implies
                        ((#[trigger] seen_requests.has(k)) <==> (
                            spec_batches_mention(prev_batches, self.requests.keys_spec()[k])
                            || exists|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == self.requests.keys_spec()[k]
                        ))
                    by {
                        if k == idx as int {
                            assert(0 <= (wi as int) && (wi as int) < (wi + 1) && batch.work@[wi as int].request == self.requests.keys_spec()[k]);
                        } else {
                            assert(seen_requests.has(k) == pre_seen_reqs.has(k));
                            assert(self.requests.keys_spec()[k] != work.request);
                            if exists|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == self.requests.keys_spec()[k] {
                                let pw = choose|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == self.requests.keys_spec()[k];
                                assert(pw < wi as int);
                            }
                        }
                    };
                }
                req_count += 1;

                let ghost w_prefix_next = batch.work@.subrange(0, (wi + 1) as int);
                proof {
                    assert(w_prefix_next.drop_last() =~= batch.work@.subrange(0, wi as int));
                    assert(w_prefix_next.last() == batch.work@[wi as int]);
                    assert(spec_batch_tokens(w_prefix_next)
                        == spec_batch_tokens(batch.work@.subrange(0, wi as int)) + work.tokens as int);
                }

                match tokens.checked_add(work.tokens as u64) {
                    Some(next_tokens) => {
                        tokens = next_tokens;
                    }
                    None => {
                        tokens_overflow = true;
                    }
                }

                wi += 1;
            }

            proof {
                let next_batches = batches@.subrange(0, (bi + 1) as int);
                assert(next_batches.drop_last() =~= prev_batches);
                assert(next_batches.last() == batches@[bi as int]);
                assert(batch.work@.subrange(0, batch.work@.len() as int) =~= batch.work@);
                assert(spec_total_tokens(next_batches)
                    == prev_tokens + spec_batch_tokens(batch.work@));
                assert(spec_total_requests(next_batches)
                    == prev_reqs + batch.work@.len());
                assert forall|idx: int| 0 <= idx < self.requests.keys_spec().len() implies
                    ((#[trigger] seen_requests.has(idx)) <==> spec_batches_mention(next_batches, self.requests.keys_spec()[idx]))
                by {
                    if seen_requests.has(idx) {
                        if spec_batches_mention(prev_batches, self.requests.keys_spec()[idx]) {
                            let (pb, pw) = choose|pb: int, pw: int|
                                0 <= pb < prev_batches.len()
                                && 0 <= pw < prev_batches[pb].work@.len()
                                && prev_batches[pb].work@[pw].request == self.requests.keys_spec()[idx];
                            assert(next_batches[pb].work@[pw].request == self.requests.keys_spec()[idx]);
                        } else {
                            let pw = choose|pw: int| 0 <= pw < batch.work@.len()
                                && batch.work@[pw].request == self.requests.keys_spec()[idx];
                            assert(next_batches[bi as int].work@[pw].request == self.requests.keys_spec()[idx]);
                        }
                    } else {
                        assert forall|pb: int, pw: int|
                            0 <= pb < next_batches.len() && 0 <= pw < next_batches[pb].work@.len()
                            implies next_batches[pb].work@[pw].request != self.requests.keys_spec()[idx]
                        by {
                            if pb < bi as int {
                                assert(prev_batches[pb] == next_batches[pb]);
                            } else {
                                assert(pb == bi as int);
                            }
                        };
                    }
                };
            }

            bi += 1;
        }

        proof {
            assert(batches@.subrange(0, batches@.len() as int) =~= batches@);
        }

        if tokens_overflow
            || tokens > self.budget.tokens as u64
            || req_count > self.budget.requests as usize
        {
            proof {
                assert(!self.spec_batches_valid(batches@));
            }
            return Err(Fault::BeyondBudget);
        }

        Ok(seen_requests)
    }

    /// Whether `batches`, an answer of the step's decision, is a step's work the scheduler can
    /// carry out. It borrows the scheduler shared, so a refused answer cannot have changed
    /// anything.
    ///
    /// # Errors
    ///
    /// The first fault found, in the order the answer lists its work.
    pub(crate) fn check(&self, batches: &[Batch]) -> (res: Result<(), Fault>)
        requires
            self.inv(),
            self.spec_batches_formed(batches@),
        ensures
            res.is_ok() <==> self.spec_batches_valid(batches@),
    {
        match self.check_and_mark(batches) {
            Ok(_) => Ok(()),
            Err(fault) => Err(fault),
        }
    }

    /// Checks whether at least one group currently has capacity for another batch.
    pub(super) fn has_free_group(&self) -> (res: bool)
        ensures
            res <==> self.spec_any_group_free(),
    {
        let mut g: usize = 0;
        while g < self.running.len()
            invariant
                g <= self.running@.len(),
                forall|k: int| 0 <= k < g ==> self.running@[k] >= self.budget.queue_depth,
            decreases self.running@.len() - g,
        {
            if self.running[g] < self.budget.queue_depth {
                proof {
                    assert(0 <= (g as int)
                        && (g as int) < self.spec_running().len()
                        && self.spec_running()[g as int] < self.spec_budget().queue_depth);
                }
                return true;
            }
            g += 1;
        }
        false
    }
}

/// A ready request has a group with room: the group of its steps in flight, else any.
pub(super) proof fn lemma_ready_has_free_group(s: Scheduler, r: RequestId)
    requires
        s.spec_ready(r),
    ensures
        s.spec_any_group_free(),
{
    match s.spec_requests_map()[r].1 {
        Some(g) => {
            assert(0 <= g as int && (g as int) < s.spec_running().len()
                && s.spec_running()[g as int] < s.spec_budget().queue_depth);
        }
        None => {}
    }
}

/// Injectivity bound: every distinct accepted work item before `(bi, wi)` maps to a distinct
/// index in `0..keys.len()` already marked in `seen`, while the current index `idx` was
/// just newly inserted into `seen`, so `req_count < keys.len()`.
pub(super) proof fn lemma_distinct_req_count_bound(
    keys: Seq<RequestId>,
    batches: Seq<Batch>,
    bi: int,
    wi: int,
    seen: &IndexSet,
    req_count: int,
)
    requires
        0 <= bi < batches.len(),
        0 <= wi < batches[bi].work@.len(),
        seen.wf(),
        seen.len_spec() == keys.len(),
        forall|pb: int, pw: int|
            0 <= pb < bi && 0 <= pw < batches[pb].work@.len() ==>
                keys.to_set().contains(batches[pb].work@[pw].request),
        forall|pw: int|
            0 <= pw <= wi ==>
                keys.to_set().contains(batches[bi].work@[pw].request),
        forall|pb1: int, pw1: int, pb2: int, pw2: int|
            0 <= pb1 < bi && 0 <= pw1 < batches[pb1].work@.len()
            && 0 <= pb2 < bi && 0 <= pw2 < batches[pb2].work@.len()
            && (pb1 != pb2 || pw1 != pw2) ==>
                batches[pb1].work@[pw1].request != batches[pb2].work@[pw2].request,
        forall|pb: int, pw1: int, pw2: int|
            0 <= pb < bi && 0 <= pw1 < batches[pb].work@.len()
            && 0 <= pw2 <= wi ==>
                batches[pb].work@[pw1].request != batches[bi].work@[pw2].request,
        forall|pw1: int, pw2: int|
            0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 ==>
                batches[bi].work@[pw1].request != batches[bi].work@[pw2].request,
        req_count == spec_total_requests(batches.subrange(0, bi)) + wi,
    ensures
        req_count < keys.len(),
{
    let req_ids: Set<RequestId> = keys.to_set();
    let seen_ids = spec_prefix_work_set(batches, bi, wi);
    lemma_prefix_work_set_card(batches, bi, wi);
    assert(seen_ids.len() == req_count + 1);
    assert(seen_ids.subset_of(req_ids)) by {
        assert forall|r: RequestId| seen_ids.contains(r) implies req_ids.contains(r) by {
            lemma_prefix_work_set_mem(batches, bi, wi, r);
        };
    };
    lemma_seq_to_set_len_le(keys);
    vstd::set_lib::lemma_len_subset(seen_ids, req_ids);
}

pub(super) proof fn lemma_seq_to_set_len_le<T>(s: Seq<T>)
    ensures
        s.to_set().len() <= s.len(),
    decreases s.len(),
{
    if s.len() == 0 {
        assert(s.to_set() =~= Set::empty());
    } else {
        let pre = s.drop_last();
        lemma_seq_to_set_len_le(pre);
        assert(s.to_set() =~= pre.to_set().insert(s.last())) by {
            assert forall|x: T| s.to_set().contains(x) <==> pre.to_set().insert(s.last()).contains(x) by {
                if s.to_set().contains(x) {
                    let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
                    if i < s.len() - 1 {
                        assert(pre[i] == x);
                    }
                }
                if pre.to_set().contains(x) {
                    let i = choose|i: int| 0 <= i < pre.len() && pre[i] == x;
                    assert(s[i] == x);
                }
                if x == s.last() {
                    assert(s[s.len() - 1] == x);
                }
            };
        };
    }
}

pub(super) open spec fn spec_work_set(work: Seq<Work>) -> Set<RequestId>
    decreases work.len(),
{
    if work.len() == 0 {
        Set::empty()
    } else {
        spec_work_set(work.drop_last()).insert(work.last().request)
    }
}

pub(super) open spec fn spec_batches_work_set(batches: Seq<Batch>) -> Set<RequestId>
    decreases batches.len(),
{
    if batches.len() == 0 {
        Set::empty()
    } else {
        spec_batches_work_set(batches.drop_last()).union(spec_work_set(batches.last().work@))
    }
}

pub(super) open spec fn spec_prefix_work_set(batches: Seq<Batch>, bi: int, wi: int) -> Set<RequestId> {
    spec_batches_work_set(batches.subrange(0, bi))
        .union(spec_work_set(batches[bi].work@.subrange(0, wi + 1)))
}

pub(super) proof fn lemma_work_set_mem(work: Seq<Work>, r: RequestId)
    ensures
        spec_work_set(work).contains(r) <==> exists|i: int| 0 <= i < work.len() && work[i].request == r,
    decreases work.len(),
{
    if work.len() > 0 {
        lemma_work_set_mem(work.drop_last(), r);
        if exists|i: int| 0 <= i < work.len() && work[i].request == r {
            let i = choose|i: int| 0 <= i < work.len() && work[i].request == r;
            if i < work.len() - 1 {
                assert(work.drop_last()[i].request == r);
            }
        }
    }
}

pub(super) proof fn lemma_batches_work_set_mem(batches: Seq<Batch>, r: RequestId)
    ensures
        spec_batches_work_set(batches).contains(r) <==> spec_batches_mention(batches, r),
    decreases batches.len(),
{
    if batches.len() > 0 {
        lemma_batches_work_set_mem(batches.drop_last(), r);
        lemma_work_set_mem(batches.last().work@, r);
        if spec_batches_mention(batches, r) {
            let (bi, wi) = choose|bi: int, wi: int|
                0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len()
                && batches[bi].work@[wi].request == r;
            if bi < batches.len() - 1 {
                assert(batches.drop_last()[bi].work@[wi].request == r);
            }
        }
    }
}

pub(super) proof fn lemma_prefix_work_set_mem(batches: Seq<Batch>, bi: int, wi: int, r: RequestId)
    requires
        0 <= bi < batches.len(),
        0 <= wi < batches[bi].work@.len(),
    ensures
        spec_prefix_work_set(batches, bi, wi).contains(r) <==> (
            spec_batches_mention(batches.subrange(0, bi), r)
            || exists|pw: int| 0 <= pw <= wi && batches[bi].work@[pw].request == r
        ),
{
    let cur_w = batches[bi].work@.subrange(0, wi + 1);
    lemma_batches_work_set_mem(batches.subrange(0, bi), r);
    lemma_work_set_mem(cur_w, r);
    if exists|pw: int| 0 <= pw < cur_w.len() && cur_w[pw].request == r {
        let pw = choose|pw: int| 0 <= pw < cur_w.len() && cur_w[pw].request == r;
        assert(0 <= pw <= wi && batches[bi].work@[pw].request == r);
    }
    if exists|pw: int| 0 <= pw <= wi && batches[bi].work@[pw].request == r {
        let pw = choose|pw: int| 0 <= pw <= wi && batches[bi].work@[pw].request == r;
        assert(0 <= pw < cur_w.len() && cur_w[pw].request == r);
    }
}

pub(super) proof fn lemma_work_set_card(work: Seq<Work>)
    requires
        forall|i: int, j: int| 0 <= i < work.len() && 0 <= j < work.len() && i != j ==>
            work[i].request != work[j].request,
    ensures
        spec_work_set(work).len() == work.len(),
    decreases work.len(),
{
    if work.len() > 0 {
        let pre = work.drop_last();
        lemma_work_set_card(pre);
        lemma_work_set_mem(pre, work.last().request);
        assert(!spec_work_set(pre).contains(work.last().request)) by {
            if exists|i: int| 0 <= i < pre.len() && pre[i].request == work.last().request {
                let i = choose|i: int| 0 <= i < pre.len() && pre[i].request == work.last().request;
                assert(work[i].request == work[work.len() - 1].request);
                assert(i != work.len() - 1);
            }
        };
    }
}

pub(super) proof fn lemma_batches_work_set_card(batches: Seq<Batch>)
    requires
        forall|b1: int, w1: int, b2: int, w2: int|
            0 <= b1 < batches.len() && 0 <= w1 < batches[b1].work@.len()
            && 0 <= b2 < batches.len() && 0 <= w2 < batches[b2].work@.len()
            && (b1 != b2 || w1 != w2) ==>
                batches[b1].work@[w1].request != batches[b2].work@[w2].request,
    ensures
        spec_batches_work_set(batches).len() == spec_total_requests(batches),
    decreases batches.len(),
{
    if batches.len() > 0 {
        let pre = batches.drop_last();
        let last_w = batches.last().work@;
        lemma_batches_work_set_card(pre);
        lemma_work_set_card(last_w);
        let s1 = spec_batches_work_set(pre);
        let s2 = spec_work_set(last_w);
        assert(s1.disjoint(s2)) by {
            assert forall|r: RequestId| !(s1.contains(r) && s2.contains(r)) by {
                lemma_batches_work_set_mem(pre, r);
                lemma_work_set_mem(last_w, r);
                if s1.contains(r) && s2.contains(r) {
                    let (pb, pw) = choose|pb: int, pw: int|
                        0 <= pb < pre.len() && 0 <= pw < pre[pb].work@.len()
                        && pre[pb].work@[pw].request == r;
                    let lw = choose|lw: int| 0 <= lw < last_w.len() && last_w[lw].request == r;
                    assert(batches[pb].work@[pw].request == batches[batches.len() - 1].work@[lw].request);
                    assert(pb != batches.len() - 1);
                }
            };
        };
        vstd::set_lib::lemma_set_disjoint_lens(s1, s2);
    }
}

pub(super) proof fn lemma_prefix_work_set_card(batches: Seq<Batch>, bi: int, wi: int)
    requires
        0 <= bi < batches.len(),
        0 <= wi < batches[bi].work@.len(),
        forall|pb1: int, pw1: int, pb2: int, pw2: int|
            0 <= pb1 < bi && 0 <= pw1 < batches[pb1].work@.len()
            && 0 <= pb2 < bi && 0 <= pw2 < batches[pb2].work@.len()
            && (pb1 != pb2 || pw1 != pw2) ==>
                batches[pb1].work@[pw1].request != batches[pb2].work@[pw2].request,
        forall|pb: int, pw1: int, pw2: int|
            0 <= pb < bi && 0 <= pw1 < batches[pb].work@.len()
            && 0 <= pw2 <= wi ==>
                batches[pb].work@[pw1].request != batches[bi].work@[pw2].request,
        forall|pw1: int, pw2: int|
            0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 ==>
                batches[bi].work@[pw1].request != batches[bi].work@[pw2].request,
    ensures
        spec_prefix_work_set(batches, bi, wi).len()
            == spec_total_requests(batches.subrange(0, bi)) + wi + 1,
{
    let pre_b = batches.subrange(0, bi);
    let cur_w = batches[bi].work@.subrange(0, wi + 1);
    lemma_batches_work_set_card(pre_b);
    lemma_work_set_card(cur_w);
    let s1 = spec_batches_work_set(pre_b);
    let s2 = spec_work_set(cur_w);
    assert(s1.disjoint(s2)) by {
        assert forall|r: RequestId| !(s1.contains(r) && s2.contains(r)) by {
            lemma_batches_work_set_mem(pre_b, r);
            lemma_work_set_mem(cur_w, r);
            if s1.contains(r) && s2.contains(r) {
                let (pb, pw1) = choose|pb: int, pw1: int|
                    0 <= pb < pre_b.len() && 0 <= pw1 < pre_b[pb].work@.len()
                    && pre_b[pb].work@[pw1].request == r;
                let pw2 = choose|pw2: int| 0 <= pw2 < cur_w.len() && cur_w[pw2].request == r;
                assert(batches[pb].work@[pw1].request == batches[bi].work@[pw2].request);
            }
        };
    };
    vstd::set_lib::lemma_set_disjoint_lens(s1, s2);
}

} // verus!

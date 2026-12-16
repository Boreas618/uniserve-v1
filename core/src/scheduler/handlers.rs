//! The input handlers: the demand a request states, a request dropped, the step's answer
//! applied, a batch finished and the time, each kept within the invariant.

// The scheduler's imports, types and specification.
use super::*;

verus! {

impl Scheduler {
    /// Counts an input that answered or reported nothing the scheduler asked for.
    pub(crate) fn refuse(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_refused_input(*old(self), *final(self)),
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    /// Records the positions the model stated for `request`'s next step, registering the request
    /// when it is new.
    pub(super) fn set_pending(&mut self, request: RequestId, pending: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_batches == old(self).group_batches,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
            final(self).spec_requests_map() == if old(self).spec_requests_map().dom().contains(request) {
                let old_r = old(self).spec_requests_map()[request];
                old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3))
            } else {
                old(self).spec_requests_map().insert(request, (pending, None, 0u32, 0u32))
            },
    {
        match self.index_of(request) {
            Some(idx) => {
                let r = *self.requests.val_at(idx);
                self.set_record(
                    idx,
                    Request {
                        pending,
                        group: r.group,
                        in_flight: r.in_flight,
                        idle: r.idle,
                    },
                );
                proof {
                    let old_r = old(self).spec_requests_map()[request];
                    assert(self.spec_requests_map()
                        =~= old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3)));
                }
            },
            None => {
                let req = Request {
                    pending,
                    group: None,
                    in_flight: 0,
                    idle: 0,
                };
                self.insert_record(request, req);
                proof {
                    // A request the table did not hold is named by no batch in flight.
                    assert forall|g: int| 0 <= g < self.running@.len() implies
                        spec_queue_count(self.group_batches@[g]@, request) == 0
                    by {
                        lemma_queue_count_zero_iff(self.group_batches@[g]@, request);
                        assert forall|bi: int| 0 <= bi < self.group_batches@[g]@.len() implies
                            !spec_vec_contains(self.group_batches@[g]@[bi]@, request)
                        by {
                            if spec_vec_contains(self.group_batches@[g]@[bi]@, request) {
                                let wi = choose|wi: int| 0 <= wi < self.group_batches@[g]@[bi]@.len()
                                    && self.group_batches@[g]@[bi]@[wi] == request;
                                assert(old(self).spec_req_map().dom().contains(self.group_batches@[g]@[bi]@[wi]));
                            }
                        };
                    };
                    assert(self.spec_requests_map()
                        =~= old(self).spec_requests_map().insert(request, (pending, None, 0u32, 0u32)));
                }
            },
        }
    }

    pub(super) fn handle_demand(&mut self, request: RequestId, pending: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_demand(*old(self), *final(self), request, pending),
    {
        self.set_pending(request, pending);
    }

    /// Removes `request` from the table and from every batch in flight, in O(1) for the table and
    /// time linear in the batches of its group.
    pub(super) fn remove_request(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
            final(self).group_batches@.len() == old(self).group_batches@.len(),
            forall|g: int| 0 <= g < old(self).group_batches@.len() ==>
                #[trigger] final(self).group_batches@[g]@.len() == old(self).group_batches@[g]@.len(),
            forall|g: int, bi: int, r: RequestId|
                0 <= g < old(self).group_batches@.len() && 0 <= bi < old(self).group_batches@[g]@.len() ==>
                    (spec_vec_contains(final(self).group_batches@[g]@[bi]@, r)
                        <==> (r != request && spec_vec_contains(old(self).group_batches@[g]@[bi]@, r))),
            final(self).spec_requests_map() == old(self).spec_requests_map().remove(request),
    {
        // Only the group of the request's steps in flight has batches naming it.
        let rgroup = match self.record(request) {
            Some(r) => r.group,
            None => None,
        };
        match rgroup {
            Some(g) => {
                let g_idx = g as usize;
                let mut g_q = vec_replace(&mut self.group_batches, g_idx, FifoQueue::new());
                strip_req_from_queue(&mut g_q, request);
                let _ = vec_replace(&mut self.group_batches, g_idx, g_q);
            },
            None => {},
        }
        self.remove_record(request);
        proof {
            let pre = *old(self);
            assert(self.spec_requests_map() =~= pre.spec_requests_map().remove(request));
            // Every other group's batches never named the request.
            assert forall|g: int, bi: int, r: RequestId|
                0 <= g < pre.group_batches@.len() && 0 <= bi < pre.group_batches@[g]@.len() implies
                    (spec_vec_contains(self.group_batches@[g]@[bi]@, r)
                        <==> (r != request && spec_vec_contains(pre.group_batches@[g]@[bi]@, r)))
            by {
                if rgroup != Some(g as GroupId) {
                    assert(self.group_batches@[g] == pre.group_batches@[g]);
                    if pre.spec_req_map().dom().contains(request) {
                        lemma_queue_count_zero_iff(pre.group_batches@[g]@, request);
                        assert(!spec_vec_contains(pre.group_batches@[g]@[bi]@, request));
                    } else if spec_vec_contains(pre.group_batches@[g]@[bi]@, request) {
                        let wi = choose|wi: int| 0 <= wi < pre.group_batches@[g]@[bi]@.len()
                            && pre.group_batches@[g]@[bi]@[wi] == request;
                        assert(pre.spec_req_map().dom().contains(pre.group_batches@[g]@[bi]@[wi]));
                    }
                }
            };
            assert forall|g: int, bi: int|
                0 <= g < self.group_batches@.len() && 0 <= bi < self.group_batches@[g]@.len()
                implies spec_members_distinct(#[trigger] self.group_batches@[g]@[bi]@)
            by {
                if rgroup != Some(g as GroupId) {
                    assert(self.group_batches@[g] == pre.group_batches@[g]);
                }
            };
            assert forall|g: int, bi: int, wi: int|
                0 <= g < self.group_batches@.len()
                && 0 <= bi < self.group_batches@[g]@.len()
                && 0 <= wi < self.group_batches@[g]@[bi]@.len()
                implies self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
            by {
                let id = self.group_batches@[g]@[bi]@[wi];
                assert(spec_vec_contains(self.group_batches@[g]@[bi]@, id));
                assert(spec_vec_contains(pre.group_batches@[g]@[bi]@, id));
                let owi = choose|owi: int| 0 <= owi < pre.group_batches@[g]@[bi]@.len()
                    && pre.group_batches@[g]@[bi]@[owi] == id;
                assert(pre.spec_req_map().dom().contains(pre.group_batches@[g]@[bi]@[owi]));
            };
            assert forall|id: RequestId| #[trigger] self.spec_req_map().dom().contains(id) implies
                forall|g2: int| 0 <= g2 < self.running@.len() ==>
                    spec_queue_count(#[trigger] self.group_batches@[g2]@, id)
                        == spec_queue_count(pre.group_batches@[g2]@, id)
            by {
                assert forall|g2: int| 0 <= g2 < self.running@.len() implies
                    spec_queue_count(#[trigger] self.group_batches@[g2]@, id)
                        == spec_queue_count(pre.group_batches@[g2]@, id)
                by {
                    if rgroup != Some(g2 as GroupId) {
                        assert(self.group_batches@[g2] == pre.group_batches@[g2]);
                    }
                };
            };
        }
    }

    pub(super) fn handle_dropped(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_dropped(*old(self), *final(self), request),
    {
        self.remove_request(request);
    }

    /// Checks that `batches` satisfies [`Scheduler::spec_batches_formed`] inside `verus!` before
    /// delegating to [`Self::apply`], refusing malformed answers cleanly without trusting an
    /// unverified caller-side precondition.
    pub(crate) fn apply_checked(&mut self, batches: Vec<Batch>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_decided(*old(self), *final(self), batches@)
                || Self::spec_refused_input(*old(self), *final(self)),
    {
        if !self.formed(&batches) {
            self.refuse();
            return;
        }
        self.apply(batches);
    }

    /// Applies `batches`, the answer of the step's decision ([`Scheduler::dispatch`]), whose form
    /// the decision's candidates give it: the numeric checks refuse it whole, or the watchdog
    /// judges the step and its batches launch under the decision's step.
    pub(crate) fn apply(&mut self, batches: Vec<Batch>)
        requires
            old(self).inv(),
            old(self).spec_batches_formed(batches@),
        ensures
            final(self).inv(),
            Self::spec_decided(*old(self), *final(self), batches@),
    {
        // 2^64 decisions are never made; the guard keeps the step counter from wrapping.
        if self.step == u64::MAX {
            self.refuse();
            return;
        }
        let step = self.step;

        match self.check_and_mark(&batches) {
            // A refused answer changes nothing: its fault is the step's only output.
            Err(fault) => {
                let ghost f = fault;
                self.outputs.push_back(Output::Fault(fault));
                proof {
                    assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Fault(f)));
                    assert(Self::spec_picked_refused(*old(self), *self, batches@));
                }
            }
            Ok(seen) => {
                let ghost orig_batches = batches@;

                // The decision's step is spent: the batches launch under it, every later
                // decision's step lies above it.
                self.step = step + 1;
                let ghost bumped = *self;
                proof {
                    assert(bumped.spec_batches_valid(orig_batches) == old(self).spec_batches_valid(orig_batches));
                    assert forall|r: RequestId| bumped.spec_ready(r) == old(self).spec_ready(r) by {};
                    assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies
                        Self::spec_next_idle(bumped, orig_batches, r) == Self::spec_next_idle(*old(self), orig_batches, r)
                    by {};
                    assert(Self::spec_step_stalled(bumped, orig_batches) == Self::spec_step_stalled(*old(self), orig_batches));
                    assert(bumped.steps_below(bumped.step)) by {
                        assert forall|g: int, k: int| 0 <= g < bumped.group_steps@.len() && 0 <= k < bumped.group_steps@[g]@.len()
                            implies #[trigger] bumped.group_steps@[g]@[k] < bumped.step
                        by {
                            assert(old(self).group_steps@[g]@[k] < step);
                        };
                    };
                }
                self.judge_stall_marked(&seen, Ghost(orig_batches));
                let ghost mid = *self;
                proof {
                    assert(mid.spec_requests_map().dom() =~= old(self).spec_requests_map().dom());
                    assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies
                        mid.spec_requests_map()[r].0 == old(self).spec_requests_map()[r].0
                        && mid.spec_requests_map()[r].1 == old(self).spec_requests_map()[r].1
                        && mid.spec_requests_map()[r].2 == old(self).spec_requests_map()[r].2
                    by {};
                    assert(mid.spec_batches_valid(orig_batches));
                    assert(mid.steps_below(step)) by {
                        assert forall|g: int, k: int| 0 <= g < mid.group_steps@.len() && 0 <= k < mid.group_steps@[g]@.len()
                            implies #[trigger] mid.group_steps@[g]@[k] < step
                        by {
                            assert(old(self).group_steps@[g]@[k] < step);
                        };
                    };
                }
                self.launch_valid(step, batches);
                proof {
                    assert(Self::spec_picked_accepted(*old(self), *self, step, orig_batches)) by {
                        assert(self.spec_requests_map().dom() =~= old(self).spec_requests_map().dom());
                        assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies {
                            let old_r = old(self).spec_requests_map()[r];
                            let new_r = self.spec_requests_map()[r];
                            &&& new_r.3 == Self::spec_next_idle(*old(self), orig_batches, r)
                            &&& if spec_batches_mention(orig_batches, r) {
                                exists|bi: int, wi: int|
                                    0 <= bi < orig_batches.len()
                                    && 0 <= wi < orig_batches[bi].work@.len()
                                    && orig_batches[bi].work@[wi].request == r
                                    && new_r.0 == 0
                                    && new_r.1 == Some(orig_batches[bi].group)
                                    && new_r.2 == old_r.2 + 1
                            } else {
                                new_r.0 == old_r.0 && new_r.1 == old_r.1 && new_r.2 == old_r.2
                            }
                        } by {
                            assert(mid.spec_req_map().dom().contains(r));
                        };
                        if Self::spec_step_stalled(*old(self), orig_batches) {
                            let (sr, st) = choose|stalled_req: RequestId, steps: u32|
                                old(self).spec_ready(stalled_req)
                                && !spec_batches_mention(orig_batches, stalled_req)
                                && steps == Self::spec_next_idle(*old(self), orig_batches, stalled_req)
                                && steps > old(self).stall
                                && mid.outputs.view() =~= old(self).outputs.view()
                                    .push(Output::Fault(Fault::Stalled { request: stalled_req, steps }));
                            assert(self.spec_outputs() =~= old(self).spec_outputs()
                                .push(Output::Fault(Fault::Stalled { request: sr, steps: st }))
                                + spec_launch_outputs(step, orig_batches));
                        } else {
                            assert(self.spec_outputs() =~= old(self).spec_outputs() + spec_launch_outputs(step, orig_batches));
                        }
                    };
                }
            }
        }
    }

    pub(super) fn handle_finished(&mut self, step: u64, group: GroupId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_finished(*old(self), *final(self), step, group),
    {
        let g_idx = group as usize;
        let matches_oldest = if g_idx < self.group_steps.len() {
            proof {
                assert(self.running@[g_idx as int] <= self.budget.queue_depth);
            }
            match self.group_steps[g_idx].peek_front() {
                Some(front) => *front == step,
                None => false,
            }
        } else {
            false
        };
        if !matches_oldest {
            // Not the oldest batch in flight on the group: never launched, already ended, or
            // reported before the batch launched ahead of it. Refused, counted.
            self.refuse();
            return;
        }

        let ghost done_batch = self.group_batches@[g_idx as int]@[0]@;
        self.finish_head(group);
        proof {
            assert(self.spec_requests_map().dom() =~= old(self).spec_requests_map().dom());
            assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies {
                let old_r = old(self).spec_requests_map()[r];
                let new_r = self.spec_requests_map()[r];
                if old_r.1 == Some(group) && spec_vec_contains(done_batch, r) {
                    if old_r.2 == 1 {
                        new_r == (old_r.0, None::<GroupId>, 0u32, old_r.3)
                    } else {
                        new_r == (old_r.0, Some(group), (old_r.2 - 1) as u32, old_r.3)
                    }
                } else {
                    new_r == old_r
                }
            } by {
                assert(old(self).spec_req_map().dom().contains(r));
            };
            assert(self.spec_group_batches()[group as int]@
                == old(self).spec_group_batches()[group as int]@.subrange(1, old(self).spec_group_batches()[group as int]@.len() as int));
        }
    }

    pub(super) fn handle_tick(&mut self, now: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_tick(*old(self), *final(self), now),
    {
        self.now = now;
    }
}

} // verus!

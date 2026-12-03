//! The input handlers: the demand a request states, a request dropped, the step's answer
//! applied, a batch finished and the time, each kept within the invariant.

// The scheduler's imports, types and specification.
use super::*;

verus! {

/// Replacing the request at index `idx` under its own key keeps the table sorted and replaces
/// that key's entry in the map view.
pub(super) proof fn lemma_reqs_set_map(
    old_e: Seq<(RequestId, Request)>,
    new_e: Seq<(RequestId, Request)>,
    idx: int,
    id: RequestId,
    req: Request,
)
    requires
        reqs_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, req)),
    ensures
        reqs_sorted(new_e),
        reqs_to_map(new_e) =~= reqs_to_map(old_e).insert(id, req),
{
    assert(reqs_sorted(new_e));
    let target = reqs_to_map(old_e).insert(id, req);
    assert forall|k: RequestId| reqs_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_reqs_map_at(new_e, idx);
            } else {
                lemma_reqs_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_reqs_map_at(new_e, j);
            }
        }
        if reqs_to_map(new_e).dom().contains(k) {
            lemma_reqs_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_reqs_map_at(old_e, j);
        }
    };
    assert forall|k: RequestId| reqs_to_map(new_e).dom().contains(k) implies
        reqs_to_map(new_e)[k] == target[k]
    by {
        lemma_reqs_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_reqs_map_at(new_e, j);
        lemma_reqs_map_at(old_e, j);
    };
}

/// Inserting `(id, req)` at its sorted index `ins` keeps the request table sorted.
pub(super) proof fn lemma_reqs_insert_sorted(
    old_e: Seq<(RequestId, Request)>,
    new_e: Seq<(RequestId, Request)>,
    ins: int,
    id: RequestId,
    req: Request,
)
    requires
        reqs_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, req)),
    ensures
        reqs_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        if b < ins {
            assert(new_e[a] == old_e[a]);
            assert(new_e[b] == old_e[b]);
        } else if a > ins {
            assert(new_e[a] == old_e[a - 1]);
            assert(new_e[b] == old_e[b - 1]);
        } else if b == ins {
            assert(new_e[a] == old_e[a]);
        } else if a == ins {
            assert(new_e[b] == old_e[b - 1]);
        } else {
            assert(new_e[a] == old_e[a]);
            assert(new_e[b] == old_e[b - 1]);
            assert(old_e[a].0 < id);
            assert(id < old_e[b - 1].0);
        }
    };
}

/// Inserting `(id, req)` at its sorted index `ins` keeps the request table sorted and inserts
/// `id -> req` into its map view.
///
/// The order comes from [`lemma_reqs_insert_sorted`]; the map view is proved with the order and
/// the map view hidden, every fact about them coming from [`lemma_reqs_map_at`] and
/// [`lemma_reqs_dom_index`] at the indices named below. Unfolded, the quadratic order
/// quantifier of both tables and the `choose` of each map view instantiate against every index
/// term of the query.
pub(super) proof fn lemma_reqs_insert_map(
    old_e: Seq<(RequestId, Request)>,
    new_e: Seq<(RequestId, Request)>,
    ins: int,
    id: RequestId,
    req: Request,
)
    requires
        reqs_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, req)),
    ensures
        reqs_sorted(new_e),
        reqs_to_map(new_e) =~= reqs_to_map(old_e).insert(id, req),
{
    hide(reqs_sorted);
    hide(reqs_to_map);
    lemma_reqs_insert_sorted(old_e, new_e, ins, id, req);
    let n = old_e.len();
    let old_m = reqs_to_map(old_e);
    let new_m = reqs_to_map(new_e);
    let target = old_m.insert(id, req);
    lemma_reqs_map_at(new_e, ins);
    assert forall|k: RequestId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if k != id {
            if old_m.dom().contains(k) {
                lemma_reqs_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                // Entry `j` of `old_e` is entry `j` of `new_e` below `ins` and `j + 1` from it on.
                let nj = if j < ins { j } else { j + 1 };
                assert(new_e[nj] == old_e[j]);
                lemma_reqs_map_at(new_e, nj);
            }
            if new_m.dom().contains(k) {
                lemma_reqs_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                // `new_e[ins]` holds `id`, so `j` maps back to `j` or `j - 1` of `old_e`.
                let oj = if j < ins { j } else { j - 1 };
                assert(new_e[j] == old_e[oj]);
                lemma_reqs_map_at(old_e, oj);
            }
        }
    };
    assert forall|k: RequestId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        if k != id {
            lemma_reqs_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
            let oj = if j < ins { j } else { j - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_reqs_map_at(new_e, j);
            lemma_reqs_map_at(old_e, oj);
        }
    };
    assert(new_m =~= target);
}

impl Scheduler {
    /// Counts an input that answered or reported nothing the scheduler asked for.
    pub(super) fn refuse(&mut self)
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
        // The table's order and map view change only through `lemma_reqs_set_map` and
        // `lemma_reqs_insert_map`, so both pass through as facts. Unfolded, the quadratic order
        // quantifier and the `choose` of the map view instantiate against every table term of
        // the query.
        hide(reqs_sorted);
        hide(reqs_to_map);
        match self.search_request(request) {
            Ok(idx) => {
                let group = self.requests[idx].1.group;
                let in_flight = self.requests[idx].1.in_flight;
                let idle = self.requests[idx].1.idle;
                self.requests.set(
                    idx,
                    (
                        request,
                        Request {
                            pending,
                            group,
                            in_flight,
                            idle,
                        },
                    ),
                );
                proof {
                    lemma_reqs_map_at(old(self).requests@, idx as int);
                    lemma_reqs_set_map(
                        old(self).requests@,
                        self.requests@,
                        idx as int,
                        request,
                        Request { pending, group, in_flight, idle },
                    );
                    let old_r = old(self).spec_requests_map()[request];
                    assert(self.spec_requests_map()
                        =~= old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3)));
                }
            }
            Err(pos) => {
                let req = Request {
                    pending,
                    group: None,
                    in_flight: 0,
                    idle: 0,
                };
                self.requests.insert(pos, (request, req));
                proof {
                    lemma_reqs_insert_map(old(self).requests@, self.requests@, pos as int, request, req);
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
            }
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

    /// Removes `request` from the table and from every batch in flight.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(200)]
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
        if let Ok(idx) = self.search_request(request) {
            let rgroup = self.requests[idx].1.group;
            if let Some(g) = rgroup {
                let g_idx = g as usize;
                let mut g_q = vec_replace(&mut self.group_batches, g_idx, Vec::new());
                strip_req_from_queue(&mut g_q, request);
                let _ = vec_replace(&mut self.group_batches, g_idx, g_q);
            }
            let _ = self.requests.remove(idx);
            proof {
                let n = old(self).requests@.len();
                lemma_reqs_map_at(old(self).requests@, idx as int);
                assert(reqs_sorted(self.requests@)) by {
                    assert forall|a: int, b: int| 0 <= a < b < self.requests@.len() implies
                        self.requests@[a].0 < self.requests@[b].0
                    by {
                        let oa = if a < idx as int { a } else { a + 1 };
                        let ob = if b < idx as int { b } else { b + 1 };
                        assert(self.requests@[a] == old(self).requests@[oa]);
                        assert(self.requests@[b] == old(self).requests@[ob]);
                        assert(oa < ob);
                    };
                };
                assert(self.spec_requests_map()
                    =~= old(self).spec_requests_map().remove(request))
                by {
                    assert forall|k: RequestId|
                        self.spec_requests_map().dom().contains(k) <==>
                            old(self).spec_requests_map().remove(request).dom().contains(k)
                    by {
                        if self.spec_requests_map().dom().contains(k) {
                            lemma_reqs_dom_index(self.requests@, k);
                            let j = choose|j: int| 0 <= j < self.requests@.len()
                                && self.requests@[j].0 == k;
                            let oj = if j < idx as int { j } else { j + 1 };
                            assert(old(self).requests@[oj].0 == k);
                            assert(oj != idx as int);
                            if oj < idx as int {
                                assert(old(self).requests@[oj].0 < old(self).requests@[idx as int].0);
                            } else {
                                assert(old(self).requests@[idx as int].0 < old(self).requests@[oj].0);
                            }
                            lemma_reqs_map_at(old(self).requests@, oj);
                        }
                        if old(self).spec_requests_map().remove(request).dom().contains(k) {
                            lemma_reqs_dom_index(old(self).requests@, k);
                            let oj = choose|oj: int| 0 <= oj < n && old(self).requests@[oj].0 == k;
                            assert(oj != idx as int);
                            let j = if oj < idx as int { oj } else { oj - 1 };
                            assert(self.requests@[j].0 == k);
                            lemma_reqs_map_at(self.requests@, j);
                        }
                    };
                    assert forall|k: RequestId| self.spec_requests_map().dom().contains(k) implies
                        self.spec_requests_map()[k]
                            == old(self).spec_requests_map().remove(request)[k]
                    by {
                        lemma_reqs_dom_index(self.requests@, k);
                        let j = choose|j: int| 0 <= j < self.requests@.len()
                            && self.requests@[j].0 == k;
                        let oj = if j < idx as int { j } else { j + 1 };
                        lemma_reqs_map_at(self.requests@, j);
                        lemma_reqs_map_at(old(self).requests@, oj);
                    };
                };
                assert(self.spec_req_map().dom() =~= old(self).spec_req_map().dom().remove(request));
                // The request's batches are its group's; every other group's batches never named it.
                assert forall|g: int, bi: int, r: RequestId|
                    0 <= g < old(self).group_batches@.len() && 0 <= bi < old(self).group_batches@[g]@.len() implies
                        (spec_vec_contains(self.group_batches@[g]@[bi]@, r)
                            <==> (r != request && spec_vec_contains(old(self).group_batches@[g]@[bi]@, r)))
                by {
                    if rgroup != Some(g as GroupId) {
                        assert(self.group_batches@[g] == old(self).group_batches@[g]);
                        lemma_queue_count_zero_iff(old(self).group_batches@[g]@, request);
                        assert(!spec_vec_contains(old(self).group_batches@[g]@[bi]@, request));
                    }
                };
                assert forall|g: int, bi: int, wi: int|
                    0 <= g < self.group_batches@.len()
                    && 0 <= bi < self.group_batches@[g]@.len()
                    && 0 <= wi < self.group_batches@[g]@[bi]@.len()
                    implies self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
                by {
                    let id = self.group_batches@[g]@[bi]@[wi];
                    if rgroup == Some(g as GroupId) {
                        assert(id != request);
                        assert(spec_vec_contains(old(self).group_batches@[g]@[bi]@, id));
                        let owi = choose|owi: int| 0 <= owi < old(self).group_batches@[g]@[bi]@.len()
                            && old(self).group_batches@[g]@[bi]@[owi] == id;
                        assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[owi]));
                    } else {
                        assert(self.group_batches@[g] == old(self).group_batches@[g]);
                        assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[wi]));
                        lemma_queue_count_zero_iff(old(self).group_batches@[g]@, request);
                        assert(!spec_vec_contains(old(self).group_batches@[g]@[bi]@, request));
                        assert(id != request);
                    }
                };
                assert forall|j: int| 0 <= j < self.requests@.len() implies {
                    let id = (#[trigger] self.requests@[j]).0;
                    let r = self.requests@[j].1;
                    &&& r.in_flight <= self.budget.call_window
                    &&& match r.group {
                        Some(g) => {
                            &&& (g as int) < self.running@.len()
                            &&& r.in_flight >= 1
                            &&& r.in_flight <= self.running@[g as int]
                            &&& r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, id)
                            &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                                spec_queue_count(self.group_batches@[g2]@, id) == 0
                        }
                        None => {
                            &&& r.in_flight == 0
                            &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                                spec_queue_count(self.group_batches@[g2]@, id) == 0
                        }
                    }
                } by {
                    let oj = if j < idx as int { j } else { j + 1 };
                    assert(self.requests@[j] == old(self).requests@[oj]);
                    let id = self.requests@[j].0;
                    assert(id != request) by {
                        if oj < idx as int {
                            assert(old(self).requests@[oj].0 < old(self).requests@[idx as int].0);
                        } else {
                            assert(old(self).requests@[idx as int].0 < old(self).requests@[oj].0);
                        }
                    };
                    assert forall|g2: int| 0 <= g2 < self.running@.len() implies
                        spec_queue_count(self.group_batches@[g2]@, id)
                            == spec_queue_count(old(self).group_batches@[g2]@, id)
                    by {
                        if rgroup != Some(g2 as GroupId) {
                            assert(self.group_batches@[g2] == old(self).group_batches@[g2]);
                        }
                    };
                };
            }
        } else {
            proof {
                assert(self.spec_requests_map() =~= old(self).spec_requests_map().remove(request));
                assert forall|g: int, bi: int, r: RequestId|
                    0 <= g < old(self).group_batches@.len() && 0 <= bi < old(self).group_batches@[g]@.len() implies
                        (spec_vec_contains(self.group_batches@[g]@[bi]@, r)
                            <==> (r != request && spec_vec_contains(old(self).group_batches@[g]@[bi]@, r)))
                by {
                    if spec_vec_contains(old(self).group_batches@[g]@[bi]@, request) {
                        let wi = choose|wi: int| 0 <= wi < old(self).group_batches@[g]@[bi]@.len()
                            && old(self).group_batches@[g]@[bi]@[wi] == request;
                        assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[wi]));
                    }
                };
            }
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

    /// Applies `batches`, the answer of the step's decision ([`Scheduler::dispatch`]), whose form
    /// the decision's candidates give it: the numeric checks refuse it whole, or the watchdog
    /// judges the step and its batches launch under the decision's step.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(200)]
    pub(crate) fn apply(&mut self, batches: Vec<Batch>)
        requires
            old(self).inv(),
            old(self).spec_batches_formed(batches@),
        ensures
            final(self).inv(),
            Self::spec_decided(*old(self), *final(self), batches@),
    {
        // The request table's order and map view are read only through `lemma_reqs_map_at` and
        // `lemma_reqs_dom_index` at the indices named below, so both pass through as facts.
        // Unfolded, the quadratic order quantifier and the `choose` of the map view instantiate
        // against every table term of the query.
        hide(reqs_sorted);
        hide(reqs_to_map);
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
                    assert(mid.spec_batches_valid(orig_batches)) by {
                        assert forall|r: RequestId| mid.spec_requests_map().dom().contains(r) <==>
                            old(self).spec_requests_map().dom().contains(r)
                        by {
                            if old(self).spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(old(self).requests@, r);
                                let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                    && old(self).requests@[k].0 == r;
                                lemma_reqs_map_at(mid.requests@, k);
                            }
                            if mid.spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(mid.requests@, r);
                                let k = choose|k: int| 0 <= k < mid.requests@.len()
                                    && mid.requests@[k].0 == r;
                                lemma_reqs_map_at(old(self).requests@, k);
                            }
                        };
                        assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies
                            mid.spec_requests_map()[r].0 == old(self).spec_requests_map()[r].0
                            && mid.spec_requests_map()[r].1 == old(self).spec_requests_map()[r].1
                            && mid.spec_requests_map()[r].2 == old(self).spec_requests_map()[r].2
                        by {
                            lemma_reqs_dom_index(old(self).requests@, r);
                            let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                && old(self).requests@[k].0 == r;
                            lemma_reqs_map_at(old(self).requests@, k);
                            lemma_reqs_map_at(mid.requests@, k);
                        };
                    };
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
                        assert forall|r: RequestId|
                            self.spec_requests_map().dom().contains(r) <==>
                                old(self).spec_requests_map().dom().contains(r)
                        by {
                            if old(self).spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(old(self).requests@, r);
                                let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                    && old(self).requests@[k].0 == r;
                                lemma_reqs_map_at(self.requests@, k);
                            }
                            if self.spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(self.requests@, r);
                                let k = choose|k: int| 0 <= k < self.requests@.len()
                                    && self.requests@[k].0 == r;
                                lemma_reqs_map_at(old(self).requests@, k);
                            }
                        };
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
                            lemma_reqs_dom_index(old(self).requests@, r);
                            let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                && old(self).requests@[k].0 == r;
                            lemma_reqs_map_at(old(self).requests@, k);
                            lemma_reqs_map_at(mid.requests@, k);
                            lemma_reqs_map_at(self.requests@, k);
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

    #[verifier::spinoff_prover]
    #[verifier::rlimit(100)]
    pub(super) fn handle_finished(&mut self, step: u64, group: GroupId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_finished(*old(self), *final(self), step, group),
    {
        let g_idx = group as usize;
        if g_idx >= self.group_steps.len()
            || self.group_steps[g_idx].len() == 0
            || self.group_steps[g_idx][0] != step
        {
            // Not the oldest batch in flight on the group: never launched, already ended, or
            // reported before the batch launched ahead of it. Refused, counted.
            self.refuse();
            return;
        }

        let ghost done_batch = self.group_batches@[g_idx as int]@[0]@;
        self.finish_head(group);
        proof {
            lemma_same_keys_same_dom(old(self).requests@, self.requests@);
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
                lemma_reqs_dom_index(old(self).requests@, r);
                let k = choose|k: int| 0 <= k < old(self).requests@.len() && old(self).requests@[k].0 == r;
                lemma_reqs_map_at(old(self).requests@, k);
                lemma_reqs_map_at(self.requests@, k);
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

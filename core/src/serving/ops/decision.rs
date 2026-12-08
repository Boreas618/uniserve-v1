//! The step's decision: the scheduler's batches reserved, placed and launched once every
//! request they name is placed, and what is withdrawn, deferred or asked again.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

/// Whether a row of `planned` is of `request`.
pub(crate) open spec fn spec_planned_has(planned: Seq<Planned>, request: RequestId) -> bool {
    exists|k: int| 0 <= k < planned.len() && (#[trigger] planned[k]).row.request == request
}

/// Collects every request named by a work of `batches` into a [`DenseMap`] in `O(B)` time,
/// replacing per-request linear scans (`mentions` / `covers`).
pub(super) fn batch_requests(batches: &Vec<Batch>) -> (res: DenseMap<RequestId, ()>)
    ensures
        res.wf(),
        forall|r: RequestId| res.dom_spec().contains(r)
            <==> #[trigger] crate::scheduler::spec_batches_mention(batches@, r),
{
    let mut seen: DenseMap<RequestId, ()> = DenseMap::new();
    let mut bi: usize = 0;
    while bi < batches.len()
        invariant
            seen.wf(),
            bi <= batches@.len(),
            forall|r: RequestId| seen.dom_spec().contains(r) <==> (
                exists|b: int, w: int|
                    0 <= b < bi
                    && 0 <= w < batches@[b].work@.len()
                    && (#[trigger] batches@[b].work@[w]).request == r
            ),
        decreases batches@.len() - bi,
    {
        let mut wi: usize = 0;
        while wi < batches[bi].work.len()
            invariant
                seen.wf(),
                bi < batches@.len(),
                wi <= batches@[bi as int].work@.len(),
                forall|r: RequestId| seen.dom_spec().contains(r) <==> (
                    (exists|b: int, w: int|
                        0 <= b < bi
                        && 0 <= w < batches@[b].work@.len()
                        && (#[trigger] batches@[b].work@[w]).request == r)
                    || (exists|w: int|
                        0 <= w < wi
                        && (#[trigger] batches@[bi as int].work@[w]).request == r)
                ),
            decreases batches@[bi as int].work@.len() - wi,
        {
            let req = batches[bi].work[wi].request;
            let ghost pre_seen = seen;
            let _ = seen.insert(req, ());
            proof {
                assert forall|r: RequestId| seen.dom_spec().contains(r) <==> (
                    (exists|b: int, w: int|
                        0 <= b < bi
                        && 0 <= w < batches@[b].work@.len()
                        && (#[trigger] batches@[b].work@[w]).request == r)
                    || (exists|w: int|
                        0 <= w < wi + 1
                        && (#[trigger] batches@[bi as int].work@[w]).request == r)
                ) by {
                    if r == req {
                        assert(batches@[bi as int].work@[wi as int].request == r);
                    } else {
                        assert(seen.dom_spec().contains(r) == pre_seen.dom_spec().contains(r));
                        if exists|w: int| 0 <= w < wi + 1 && batches@[bi as int].work@[w].request == r {
                            let w = choose|w: int| 0 <= w < wi + 1 && batches@[bi as int].work@[w].request == r;
                            assert(w < wi as int);
                        }
                    }
                };
            }
            wi += 1;
        }
        proof {
            assert forall|r: RequestId| seen.dom_spec().contains(r) <==> (
                exists|b: int, w: int|
                    0 <= b < bi + 1
                    && 0 <= w < batches@[b].work@.len()
                    && (#[trigger] batches@[b].work@[w]).request == r
            ) by {
                if seen.dom_spec().contains(r) {
                    if exists|w: int| 0 <= w < batches@[bi as int].work@.len() && batches@[bi as int].work@[w].request == r {
                        let w = choose|w: int| 0 <= w < batches@[bi as int].work@.len() && batches@[bi as int].work@[w].request == r;
                        assert(0 <= (bi as int) < bi + 1 && 0 <= w < batches@[bi as int].work@.len() && batches@[bi as int].work@[w].request == r);
                    }
                }
                if exists|b: int, w: int| 0 <= b < bi + 1 && 0 <= w < batches@[b].work@.len() && batches@[b].work@[w].request == r {
                    let (b, w) = choose|b: int, w: int| 0 <= b < bi + 1 && 0 <= w < batches@[b].work@.len() && batches@[b].work@[w].request == r;
                    if b == bi as int {
                        assert(batches@[bi as int].work@[w].request == r);
                    }
                }
            };
        }
        bi += 1;
    }
    proof {
        assert forall|r: RequestId| seen.dom_spec().contains(r)
            <==> #[trigger] crate::scheduler::spec_batches_mention(batches@, r) by {
            if seen.dom_spec().contains(r) {
                let (b, w) = choose|b: int, w: int|
                    0 <= b < batches@.len() && 0 <= w < batches@[b].work@.len() && batches@[b].work@[w].request == r;
                assert(batches@[b].work@[w].request == r);
            }
            if crate::scheduler::spec_batches_mention(batches@, r) {
                let (b, w) = choose|b: int, w: int|
                    0 <= b < batches@.len() && 0 <= w < batches@[b].work@.len() && batches@[b].work@[w].request == r;
                assert(0 <= b < batches@.len() && 0 <= w < batches@[b].work@.len() && batches@[b].work@[w].request == r);
            }
        };
    }
    seen
}

/// A row of the pending answer that can launch in `s`: its request holds the slot, has the
/// reservation, placed and of the row's bound, and `Requests` takes its step.
pub(crate) open spec fn spec_launchable(s: Serving, p: Planned) -> bool {
    let slot = p.row.slot as int;
    let id = p.row.request;
    &&& 0 <= slot < s.entries@.len()
    &&& slot < s.contexts.reqs@.len()
    &&& s.entries@[slot] is Some
    &&& s.entries@[slot].unwrap().id == id
    &&& s.entries@[slot].unwrap().reserved
    &&& s.entries@[slot].unwrap().ended is None
    &&& s.ids.map_view().dom().contains(id)
    &&& s.ids.map_view()[id] == slot
    &&& s.contexts.reqs@[slot].steps@.len() > 0
    &&& s.contexts.reqs@[slot].steps@.last().placed
    &&& s.contexts.reqs@[slot].steps@.last().bound == p.row.bound
    &&& p.row.bound >= 1
    &&& crate::requests::spec_launch_guard(s.requests, id, p.row.bound)
    &&& s.spec_scheduled(id) is Some
}

impl Serving {
    /// Whether `p` can launch now ([`spec_launchable`]).
    pub(super) fn launchable(&self, p: &Planned) -> (res: bool)
        requires
            self.spec_inv(),
        ensures
            res ==> spec_launchable(*self, *p),
    {
        let slot = p.row.slot;
        let request = p.row.request;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() || p.row.bound == 0 {
            return false;
        }
        let ours = match &self.entries[slot] {
            Some(e) => e.id == request && e.reserved && e.ended.is_none(),
            None => false,
        };
        if !ours {
            return false;
        }
        match self.slot_of(request) {
            Some(s) => {
                if s != slot {
                    return false;
                }
            },
            None => return false,
        }
        let steps = &self.contexts.reqs[slot].steps;
        if steps.len() == 0 || !steps[steps.len() - 1].placed || steps[steps.len() - 1].bound != p.row.bound {
            return false;
        }
        if self.scheduler.pending(request).is_none() {
            return false;
        }
        match self.requests.get(request) {
            Some(record) => {
                let runs = match record.state {
                    RecordState::Running => true,
                    RecordState::Done => false,
                };
                let in_flight = record.in_flight();
                runs && record.mounted && record.steps.len() < self.requests.max_in_flight()
                    && in_flight < usize::MAX && record.rec_pos <= usize::MAX - in_flight
                    && p.row.bound <= usize::MAX - record.rec_pos - in_flight
            },
            None => false,
        }
    }

    /// Withdraws the reservation the request of `p` holds in the pending answer, if it holds one.
    /// A reservation the pool has not placed leaves the cells only it reserved unreleased, kept
    /// with the request until the pool answers its `Grow` ([`Unanswered`]).
    #[verifier::spinoff_prover]
    pub(super) fn withdraw_planned(&mut self, p: &Planned)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = p.row.slot;
        let request = p.row.request;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (ours, group, rows) = match &self.entries[slot] {
            Some(e) => (e.id == request && e.reserved && e.ended.is_none(), e.group, e.rows),
            None => (false, 0, 0),
        };
        if !ours {
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        // The reservation is the request's newest step; the pool has answered its `Grow` only
        // if the step is placed.
        let count = self.contexts.reqs[slot].steps.len();
        let (unplaced, through) = if count > 0 {
            let newest = &self.contexts.reqs[slot].steps[count - 1];
            (!newest.placed, newest.asked)
        } else {
            (false, 0)
        };
        self.contexts.withdraw(slot);
        let mut none: Vec<(usize, usize)> = Vec::new();
        let drained = self.drain_contexts(request, slot, group, rows, &mut none);
        let ghost withdrawn = *self;
        self.set_marks(slot, false, rows);
        proof {
            reveal(spec_withdraw);
            lemma_ctx_frame(pre, withdrawn, slot as int, request);
            lemma_same_frame(withdrawn, *self, slot as int, request);
            lemma_frame_trans(pre, withdrawn, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c0 = pre.contexts.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            // The withdrawn reservation was the request's newest step: the steps before it are
            // the record's steps in flight, linked as before (`spec_runs`).
            assert(r == pre.requests.records_spec()[request]);
            assert(spec_runs(r, c0, pre.entries@[slot as int].unwrap(), pre.spec_scheduled(request), 0));
            assert(c.steps@ == c0.steps@.subrange(0, c0.steps@.len() - 1));
            assert forall|i: int| 0 <= i < r.steps@.len() implies {
                &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                &&& c.steps@[i].placed
                &&& !c.steps@[i].forwarded
                &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                &&& !r.steps@[i].context_committed
                &&& r.steps@[i].committed == 0
            } by {
                assert(c.steps@[i] == c0.steps@[i]);
            };
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.hand_withdrawn(slot, request, group, unplaced, through, drained.dropped);
        let ghost before = *self;
        self.drop_planned(request);
        proof {
            lemma_same_links(before, *self, Set::empty());
        }
    }

    /// Hands over what a withdrawal of the newest step of the request in `slot` leaves to the
    /// pool's answer: the cells only the withdrawn reservation reserved (`dropped`) and those a
    /// commit left to the same answer ([`Entry::held`]). Withdrawn unplaced (`unplaced`), they
    /// wait with the request for the answer to its `Grow` through position `through`
    /// ([`Unanswered`]), and the request is no candidate of a decision until it arrives. Withdrawn
    /// placed, the pool holds them whatever happens next, and they are released now.
    #[verifier::spinoff_prover]
    fn hand_withdrawn(
        &mut self,
        slot: usize,
        request: RequestId,
        group: GroupId,
        unplaced: bool,
        through: usize,
        dropped: Vec<(usize, usize)>,
    )
        requires
            old(self).spec_inv(),
            slot < old(self).entries@.len(),
        ensures
            final(self).spec_inv(),
    {
        let ghost before = *self;
        let mut held = self.take_held(slot);
        proof {
            lemma_same_marks(before, *self, Set::empty());
        }
        if unplaced {
            // The scheduler holds no positions for the request, and it is asked again with the
            // answer.
            let mut cells = dropped;
            cells.append(&mut held);
            let ghost before = *self;
            self.set_unanswered(slot, Some(Unanswered { through, cells }));
            proof {
                lemma_same_marks(before, *self, Set::empty());
            }
            self.demand(request, 0);
        } else if held.len() > 0 {
            let ghost before = *self;
            self.emit(Output::Release(Release { request, slot, group, cells: held }));
            proof {
                lemma_same_links(before, *self, Set::empty());
            }
        }
    }
}

/// The steps in flight a scheduler entry counts (none when it holds no entry).
pub(crate) open spec fn spec_count(scheduled: Option<(u32, Option<GroupId>, u32, u32)>) -> int {
    match scheduled {
        Some(x) => x.2 as int,
        None => 0,
    }
}

/// The agreements of a running request read of the scheduler only the steps it counts, less
/// the ones it counted out.
pub(super) proof fn lemma_runs_recounted(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    a: Option<(u32, Option<GroupId>, u32, u32)>,
    la: int,
    b: Option<(u32, Option<GroupId>, u32, u32)>,
    lb: int,
)
    requires
        spec_runs(r, c, e, a, la),
        spec_count(b) + lb == spec_count(a) + la,
    ensures
        spec_runs(r, c, e, b, lb),
{
    assert(spec_count(a) == r.steps@.len() - la);
    match b {
        Some(x) => assert(x.2 as int == r.steps@.len() - lb),
        None => assert(r.steps@.len() - lb == 0),
    }
}

/// The agreements of a request whose record has not ended read of the scheduler only the steps
/// it counts, less the ones it counted out, and whether it holds the request.
pub(super) proof fn lemma_live_recounted(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    a: Option<(u32, Option<GroupId>, u32, u32)>,
    la: int,
    b: Option<(u32, Option<GroupId>, u32, u32)>,
    lb: int,
)
    requires
        spec_live(r, c, e, a, la),
        spec_count(b) + lb == spec_count(a) + la,
        a.is_none() ==> b.is_none(),
    ensures
        spec_live(r, c, e, b, lb),
{
    if c.state != RequestState::Waiting {
        lemma_runs_recounted(r, c, e, a, la, b, lb);
    }
}

/// Steps of equal bounds reserve as many positions.
pub(super) proof fn lemma_in_flight_eq(a: Seq<crate::requests::ActiveStep>, b: Seq<crate::requests::ActiveStep>)
    requires
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> (#[trigger] a[i]).bound == b[i].bound,
    ensures
        crate::requests::spec_in_flight_sum(a) == crate::requests::spec_in_flight_sum(b),
    decreases a.len(),
{
    if a.len() > 0 {
        lemma_in_flight_eq(a.drop_last(), b.drop_last());
    }
}

/// The scheduler launched the answer `batches` whose rows `planned` `Requests` already holds in
/// flight (their slots `lagged`): the agreements hold of every slot again.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_launched(
    pre: Serving,
    post: Serving,
    taken: Scheduler,
    lagged: Set<int>,
    planned: Seq<Planned>,
    batches: Seq<Batch>,
)
    requires
        pre.spec_linked(lagged),
        pre.scheduler.inv(),
        Scheduler::spec_picked_accepted(pre.scheduler, taken, pre.scheduler.spec_question(), batches),
        post.scheduler.spec_requests_map() == taken.spec_requests_map(),
        post.requests == pre.requests,
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.entries@ == pre.entries@,
        post.ids == pre.ids,
        forall|s: int| #[trigger] lagged.contains(s) ==> exists|j: int| 0 <= j < planned.len() && (#[trigger] planned[j]).row.slot == s,
        forall|j: int| 0 <= j < planned.len() ==> {
            let p = #[trigger] planned[j];
            &&& lagged.contains(p.row.slot as int)
            &&& crate::scheduler::spec_batches_mention(batches, p.row.request)
            &&& pre.ids.map_view().dom().contains(p.row.request)
            &&& pre.ids.map_view()[p.row.request] == p.row.slot
        },
        forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches, r)
            ==> spec_planned_has(planned, r),
    ensures
        post.spec_linked(Set::empty()),
{
    let m0 = pre.scheduler.spec_requests_map();
    let m1 = post.scheduler.spec_requests_map();
    assert(m1.dom() == m0.dom());
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(lagged, s)));
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let id = e.id;
                if lagged.contains(s) {
                    let j = choose|j: int| 0 <= j < planned.len() && (#[trigger] planned[j]).row.slot == s;
                    assert(planned[j].row.request == id);
                    assert(crate::scheduler::spec_batches_mention(batches, id));
                    // A request the answer names is one the scheduler holds: one more of its steps
                    // is in flight.
                    let (bi, wi) = choose|bi: int, wi: int|
                        0 <= bi < batches.len()
                        && 0 <= wi < batches[bi].work@.len()
                        && batches[bi].work@[wi].request == id;
                    assert(pre.scheduler.spec_batches_valid(batches));
                    assert(m0.dom().contains(batches[bi].work@[wi].request));
                    assert(m1[id].2 == m0[id].2 + 1);
                    assert(post.spec_scheduled(id) == Some(m1[id]));
                    assert(pre.spec_scheduled(id) == Some(m0[id]));
                    if e.ended is None {
                        lemma_live_recounted(
                            pre.requests.records_spec()[id],
                            pre.contexts.reqs@[s],
                            e,
                            pre.spec_scheduled(id),
                            1,
                            post.spec_scheduled(id),
                            0,
                        );
                    }
                } else {
                    if crate::scheduler::spec_batches_mention(batches, id) {
                        assert(spec_planned_has(planned, id));
                        let k = choose|k: int| 0 <= k < planned.len() && (#[trigger] planned[k]).row.request == id;
                        assert(lagged.contains(planned[k].row.slot as int));
                        assert(planned[k].row.slot == s);
                    }
                    assert(!crate::scheduler::spec_batches_mention(batches, id));
                    if m0.dom().contains(id) {
                        assert(m1[id].2 == m0[id].2);
                        assert(post.spec_scheduled(id) == Some(m1[id]));
                        assert(pre.spec_scheduled(id) == Some(m0[id]));
                    } else {
                        assert(post.spec_scheduled(id) is None);
                    }
                    if e.ended is None {
                        lemma_live_recounted(
                            pre.requests.records_spec()[id],
                            pre.contexts.reqs@[s],
                            e,
                            pre.spec_scheduled(id),
                            0,
                            post.spec_scheduled(id),
                            0,
                        );
                    }
                }
            },
        }
    };
    assert forall|id: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(id)
        implies post.ids.map_view().dom().contains(id) by {
        assert(m0.dom().contains(id));
    };
}

impl Serving {
    // -----------------------------------------------------------------------
    // The step's decision: reserve, place, launch
    // -----------------------------------------------------------------------

    /// Reserves the positions of an answer of the step's decision, which has the form the
    /// decision's brand gives it. An answer the scheduler refuses, or one that names a request
    /// whose positions cannot be reserved, changes nothing and leaves as a fault.
    pub(crate) fn reserve(&mut self, batches: Vec<Batch>)
        requires
            old(self).spec_inv(),
            old(self).scheduler.spec_batches_formed(batches@),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if self.pending.is_some() {
            return;
        }
        match self.scheduler.check(&batches) {
            Err(fault) => {
                self.emit(Output::Fault(fault));
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
            Ok(()) => {},
        }

        // An answer that computes nothing is the step's whole decision: the scheduler judges it
        // now (its watchdog counts the steps a ready request is passed over).
        let mut works: usize = 0;
        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                bi <= batches@.len(),
                works == 0 ==> forall|b: int| 0 <= b < bi ==> (#[trigger] batches@[b]).work@.len() == 0,
            decreases batches@.len() - bi,
        {
            if batches[bi].work.len() > 0 {
                works = 1;
            }
            bi += 1;
        }
        if works == 0 {
            let ghost before = *self;
            self.scheduler.apply(batches);
            let ghost taken = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                assert forall|r: RequestId| !crate::scheduler::spec_batches_mention(batches@, r) by {};
                assert forall|x: RequestId| spec_counted(#[trigger] self.spec_scheduled(x), before.spec_scheduled(x)) by {};
                lemma_sched_frame(before, *self, 0, 0);
                assert forall|s: int| 0 <= s < self.entries@.len()
                    implies #[trigger] self.spec_link(s, spec_lag(Set::empty(), s)) by {
                    assert(before.spec_link(s, spec_lag(Set::empty(), s)));
                    lemma_link_frame(before, *self, s, 0);
                };
                assert forall|id: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(id)
                    implies self.ids.map_view().dom().contains(id) by {
                    assert(before.scheduler.spec_requests_map().dom().contains(id));
                };
            }
            return;
        }

        // Every work's positions are reserved and asked of the pool, or none are.
        let mut planned: Vec<Planned> = Vec::new();
        let mut failed: Option<Fault> = None;
        let mut bi: usize = 0;
        while bi < batches.len() && failed.is_none()
            invariant
                self.spec_inv(),
            decreases batches@.len() - bi,
        {
            let group = batches[bi].group;
            let mut wi: usize = 0;
            while wi < batches[bi].work.len() && failed.is_none()
                invariant
                    self.spec_inv(),
                    bi < batches@.len(),
                decreases batches@[bi as int].work@.len() - wi,
            {
                let request = batches[bi].work[wi].request;
                let tokens = batches[bi].work[wi].tokens;
                let bound = tokens as usize;
                let slot = match self.slot_of(request) {
                    Some(slot) => slot,
                    None => {
                        failed = Some(Fault::BeyondPending { request, tokens, pending: 0 });
                        break;
                    },
                };
                let (function, prompt, rows, free) = match &self.entries[slot] {
                    Some(e) => (e.function, e.prompt, e.rows, e.id == request && !e.reserved && e.group == group
                        && e.ended.is_none() && e.handoff.is_none() && e.unanswered.is_none()),
                    None => (0, 0, 0, false),
                };
                let runs = match self.contexts.reqs[slot].state {
                    RequestState::Running => true,
                    _ => false,
                };
                if !free || !runs || self.contexts.reqs[slot].steps.len() >= self.contexts.max_in_flight
                    || bound == 0 || bound > self.contexts.max_bound
                {
                    failed = Some(Fault::BeyondPending { request, tokens, pending: 0 });
                    break;
                }
                let base = self.contexts.upper_of(slot);
                if base > self.contexts.max_len || bound > self.contexts.max_len - base {
                    failed = Some(Fault::BeyondPending { request, tokens, pending: 0 });
                    break;
                }
                let ghost before = *self;
                proof {
                    assert(spec_pick_enabled(self.contexts, slot, bound));
                    assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    lemma_except(before, Set::empty(), slot as int);
                }
                self.contexts.pick(slot, bound);
                let mut none: Vec<(usize, usize)> = Vec::new();
                let mut drained = self.drain_contexts(request, slot, group, 0, &mut none);
                let ghost picked = *self;
                self.set_marks(slot, true, rows);
                proof {
                    reveal(spec_reserve);
                    lemma_ctx_frame(before, picked, slot as int, request);
                    lemma_same_frame(picked, *self, slot as int, request);
                    lemma_frame_trans(before, picked, *self, slot as int, request);
                    let r = self.requests.records_spec()[request];
                    let c0 = before.contexts.reqs@[slot as int];
                    let c = self.contexts.reqs@[slot as int];
                    assert(c0.state == RequestState::Running);
                    assert(r == before.requests.records_spec()[request]);
                    assert(spec_runs(r, c0, before.entries@[slot as int].unwrap(), before.spec_scheduled(request), 0));
                    assert forall|i: int| 0 <= i < r.steps@.len() implies {
                        &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                        &&& c.steps@[i].placed
                        &&& !c.steps@[i].forwarded
                        &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                        &&& !r.steps@[i].context_committed
                        &&& r.steps@[i].committed == 0
                    } by {
                        assert(c.steps@[i] == c0.steps@[i]);
                    };
                    assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    lemma_conclude(before, *self, slot as int, request, Set::empty());
                }
                let top = base + bound;
                let ghost reserved = *self;
                match drained.picked.pop() {
                    Some((b, t, reserve)) => {
                        self.emit(Output::Grow(Grow { request, slot, group, base: b, top: t, reserve }));
                    },
                    None => {
                        self.emit(Output::Grow(Grow { request, slot, group, base, top, reserve: Vec::new() }));
                    },
                }
                proof {
                    lemma_same_links(reserved, *self, Set::empty());
                }
                let staged = if base < prompt {
                    Some((base, if top < prompt { top } else { prompt }))
                } else {
                    None
                };
                let encodes = encodes_of(&self.contexts.reqs[slot].inputs, base, top);
                planned.push(Planned {
                    group,
                    row: LaunchRow { request, slot, function, bound, base, staged, samples: top >= prompt, encodes },
                });
                wi += 1;
            }
            bi += 1;
        }

        match failed {
            Some(fault) => {
                // Withdraw what was reserved: the answer changes nothing.
                let mut k: usize = 0;
                while k < planned.len()
                    invariant
                        self.spec_inv(),
                    decreases planned@.len() - k,
                {
                    self.withdraw_planned(&planned[k]);
                    k += 1;
                }
                let ghost withdrawn = *self;
                self.emit(Output::Fault(fault));
                proof {
                    lemma_same_links(withdrawn, *self, Set::empty());
                }
            },
            None => {
                let ghost reserved = *self;
                self.pending = Some((batches, planned));
                proof {
                    lemma_same_links(reserved, *self, Set::empty());
                }
            },
        }
    }

    /// The pool's answer to a reservation.
    #[verifier::spinoff_prover]
    pub(super) fn grown(&mut self, grown: Grown)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let request = grown.request;
        let slot = grown.slot;
        let through = grown.through;
        let placed = grown.placed;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (reserved, group, rows, awaited) = match &self.entries[slot] {
            Some(e) => (
                e.id == request && e.reserved && e.ended.is_none(),
                e.group,
                e.rows,
                // An ended request awaits no answer: its cells go with its detachment.
                e.id == request && e.ended.is_none() && match &e.unanswered {
                    Some(u) => u.through == through,
                    None => false,
                },
            ),
            None => (false, 0, 0, false),
        };
        // The answer to a reservation withdrawn before it arrived.
        if awaited {
            self.answered(request, slot, group, placed);
            return;
        }
        if !reserved {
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
        let mut none: Vec<(usize, usize)> = Vec::new();
        if placed {
            // Whether the request's newest step is the reservation this answer places.
            let count = self.contexts.reqs[slot].steps.len();
            let awaiting = count > 0 && !self.contexts.reqs[slot].steps[count - 1].placed;
            self.contexts.take(CtxInput::Placed { request: slot, through });
            let ghost taken = self.contexts;
            let _ = self.drain_contexts(request, slot, group, rows, &mut none);
            proof {
                reveal(spec_placed);
                lemma_ctx_frame(pre, *self, slot as int, request);
                let r = self.requests.records_spec()[request];
                let c0 = pre.contexts.reqs@[slot as int];
                let c = self.contexts.reqs@[slot as int];
                let e = pre.entries@[slot as int].unwrap();
                assert(r == pre.requests.records_spec()[request]);
                assert(spec_runs(r, c0, e, pre.spec_scheduled(request), 0));
                if !spec_stutter(pre.contexts, taken) {
                    assert(spec_placed(pre.contexts, taken, slot, through));
                }
                assert(c.steps@.len() == c0.steps@.len());
                assert forall|i: int| 0 <= i < c.steps@.len() implies {
                    &&& (#[trigger] c.steps@[i]).bound == c0.steps@[i].bound
                    &&& c.steps@[i].forwarded == c0.steps@[i].forwarded
                    &&& c0.steps@[i].placed ==> c.steps@[i].placed
                } by {};
                assert forall|i: int| 0 <= i < r.steps@.len() implies {
                    &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                    &&& c.steps@[i].placed
                    &&& !c.steps@[i].forwarded
                    &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                    &&& !r.steps@[i].context_committed
                    &&& r.steps@[i].committed == 0
                } by {
                    assert(r.steps@[i].bound == c0.steps@[i].bound);
                    assert(c0.steps@[i].placed);
                };
                assert(c.steps@.last() == c.steps@[c.steps@.len() - 1]);
                assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                lemma_conclude(pre, *self, slot as int, request, Set::empty());
            }
            // The pool holds what it placed: the cells a commit left to this answer are released.
            let count = self.contexts.reqs[slot].steps.len();
            if awaiting && count > 0 && self.contexts.reqs[slot].steps[count - 1].placed {
                let ghost before = *self;
                let held = self.take_held(slot);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                if held.len() > 0 {
                    let ghost before = *self;
                    self.emit(Output::Release(Release { request, slot, group, cells: held }));
                    proof {
                        lemma_same_links(before, *self, Set::empty());
                    }
                }
            }
        } else {
            // The reservation's step is dropped and its positions released; the request stays
            // ready with the positions the model stated.
            let before_len = self.contexts.reqs[slot].steps.len();
            self.contexts.take(CtxInput::Short { request: slot });
            let ghost taken = self.contexts;
            let _ = self.drain_contexts(request, slot, group, rows, &mut none);
            let shorted = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() < before_len;
            let ghost shrunk = *self;
            if shorted {
                self.set_marks(slot, false, rows);
            }
            proof {
                reveal(spec_short);
                let r = self.requests.records_spec()[request];
                let c0 = pre.contexts.reqs@[slot as int];
                let c = self.contexts.reqs@[slot as int];
                let e = pre.entries@[slot as int].unwrap();
                assert(r == pre.requests.records_spec()[request]);
                assert(spec_runs(r, c0, e, pre.spec_scheduled(request), 0));
                lemma_ctx_frame(pre, shrunk, slot as int, request);
                lemma_same_frame(shrunk, *self, slot as int, request);
                lemma_frame_trans(pre, shrunk, *self, slot as int, request);
                if shorted {
                    // The short reservation was the last step, the only one not placed.
                    assert(!spec_stutter(pre.contexts, taken));
                    assert(spec_short(pre.contexts, taken, slot));
                    if c0.steps@.last().placed {
                        lemma_all_placed(c0.steps@);
                    } else {
                        assert forall|i: int| 0 <= i < c0.steps@.len() - 1 implies (#[trigger] c0.steps@[i]).placed by {
                            assert(r.steps@[i].bound == c0.steps@[i].bound);
                        };
                        lemma_placed_but_last(c0.steps@);
                    }
                    assert(c.steps@ == c0.steps@.subrange(0, c0.steps@.len() - 1));
                    assert forall|i: int| 0 <= i < r.steps@.len() implies {
                        &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                        &&& c.steps@[i].placed
                        &&& !c.steps@[i].forwarded
                        &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                        &&& !r.steps@[i].context_committed
                        &&& r.steps@[i].committed == 0
                    } by {
                        assert(c.steps@[i] == c0.steps@[i]);
                    };
                } else {
                    assert(c.steps@.len() >= c0.steps@.len());
                    if !spec_stutter(pre.contexts, taken) {
                        assert(spec_short(pre.contexts, taken, slot));
                        assert(false);
                    }
                }
                assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                lemma_conclude(pre, *self, slot as int, request, Set::empty());
            }
            if shorted {
                // The pool gave up what only the short reservation made private: the cells a
                // commit left to this answer are forgotten.
                let ghost before = *self;
                let _ = self.take_held(slot);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                let ghost before = *self;
                let stated = self.drop_planned(request);
                proof {
                    lemma_same_links(before, *self, Set::empty());
                }
                // A row set aside left the scheduler without the request's stated positions:
                // it holds them again, so the request stays ready, as any short row's does.
                if let Some(stated) = stated {
                    self.restate(slot, request, stated);
                }
            } else {
                let ghost before = *self;
                self.refuse();
                proof {
                    lemma_same_links(before, *self, Set::empty());
                }
            }
        }
    }

    /// The pool's answer to the `Grow` of a reservation of the request in `slot` withdrawn before
    /// it arrived ([`Unanswered`]). Placed, the pool holds the blocks of the cells only that
    /// reservation reserved, which are released; short, it gave them up, and they are
    /// forgotten. Either way the request may take its next step, and the model is asked it again
    /// ([`Serving::ask_again`]): whatever it stated before may name functions the groups no longer
    /// serve ([`Input::Invalidate`] while the answer was awaited).
    pub(super) fn answered(&mut self, request: RequestId, slot: usize, group: GroupId, placed: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() {
            return;
        }
        let unanswered = match self.take_entry(slot) {
            Some(mut e) => {
                let u = e.unanswered.take();
                self.put_entry(slot, Some(e));
                u
            },
            None => None,
        };
        let ghost taken = *self;
        proof {
            lemma_same_marks(pre, taken, Set::empty());
        }
        if let Some(u) = unanswered {
            if placed && u.cells.len() > 0 {
                self.emit(Output::Release(Release { request, slot, group, cells: u.cells }));
                proof {
                    lemma_same_links(taken, *self, Set::empty());
                }
            }
            self.ask_again(slot);
        }
    }

    /// `Input::Withdraw`: the open answer leaves whole, each of its reservations withdrawn,
    /// placed or not, and each of its requests asked again; nothing of it launches. The rows set
    /// aside from an answer leave the same way.
    pub(super) fn withdraw(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let planned = match self.pending.take() {
            Some((_, planned)) => planned,
            None => Vec::new(),
        };
        let mut aside: Vec<(Work, Planned, u32)> = Vec::new();
        core::mem::swap(&mut aside, &mut self.aside);
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
        if planned.len() == 0 && aside.len() == 0 {
            let ghost taken = *self;
            self.refuse();
            proof {
                lemma_same_links(taken, *self, Set::empty());
            }
            return;
        }
        let mut k: usize = 0;
        while k < planned.len()
            invariant
                self.spec_inv(),
            decreases planned@.len() - k,
        {
            self.withdraw_planned(&planned[k]);
            self.ask_next(planned[k].row.slot);
            proof {
                assert(self.spec_linked(Set::empty()));
            }
            k += 1;
        }
        let mut k: usize = 0;
        while k < aside.len()
            invariant
                self.spec_inv(),
            decreases aside@.len() - k,
        {
            self.withdraw_planned(&aside[k].1);
            self.ask_next(aside[k].1.row.slot);
            proof {
                assert(self.spec_linked(Set::empty()));
            }
            k += 1;
        }
    }

    /// `Input::Defer`: the row of `request` leaves the open answer, its reservation kept and its
    /// `Grow` outstanding, and is set aside until the pool answers it ([`Serving::rejoin`]); the
    /// rest of the answer launches without it once the pool placed the rest. Refused unless the
    /// answer holds a reservation of `request` the pool has not placed and at least one other row.
    pub(super) fn defer(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let rows = match &self.pending {
            Some((_, planned)) => planned.len(),
            None => 0,
        };
        let unplaced = match self.slot_of(request) {
            Some(slot) => {
                let ours = match &self.entries[slot] {
                    Some(e) => e.id == request && e.reserved && e.ended.is_none(),
                    None => false,
                };
                let steps = &self.contexts.reqs[slot].steps;
                ours && steps.len() > 0 && !steps[steps.len() - 1].placed
            },
            None => false,
        };
        if rows < 2 || !unplaced {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let stated = match self.scheduler.pending(request) {
            Some(stated) => stated,
            None => 0,
        };
        match self.take_planned(request) {
            Some((work, row)) => {
                let slot = row.row.slot;
                self.aside.push((work, row, stated));
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                // While aside the scheduler holds no positions of the request: no decision
                // picks it, as none picks a request whose row waits in the open answer.
                self.restate(slot, request, 0);
            },
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
            },
        }
    }

    /// The scheduler holds `pending` positions as those the model stated for the next step of
    /// `request`, the request in `slot` (`Demand`), which keeps the steps it counts in flight.
    pub(super) fn restate(&mut self, slot: usize, request: RequestId, pending: u32)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let ours = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none(),
            None => false,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        let held = match self.slot_of(request) {
            Some(s) => s == slot,
            None => false,
        };
        if !ours || !runs || !held || self.scheduler.pending(request).is_none() {
            return;
        }
        let ghost before = *self;
        self.scheduler.take(SchedInput::Demand { request, pending });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, SchedInput::Demand { request, pending });
            assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
            lemma_sched_frame(before, *self, slot as int, request);
            lemma_except(before, Set::empty(), slot as int);
            assert(before.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            let e = self.entries@[slot as int].unwrap();
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(spec_live(r, c, e, before.spec_scheduled(request), 0));
            assert(spec_runs(r, c, e, before.spec_scheduled(request), 0));
            assert(self.spec_scheduled(request) is Some);
            assert(spec_count(self.spec_scheduled(request)) == spec_count(before.spec_scheduled(request)));
            lemma_runs_recounted(r, c, e, before.spec_scheduled(request), 0, self.spec_scheduled(request), 0);
            assert(spec_runs(r, c, e, self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(before, *self, slot as int, request, Set::empty());
        }
    }

    /// The rows set aside that the pool placed form the open answer, when none is open: their
    /// works in batches by group, in the order they were set aside. The scheduler judges them as
    /// they launch ([`Serving::try_launch`]). Rows the pool has not answered stay aside, and so
    /// do placed rows whose batches the scheduler has no room for.
    pub fn rejoin(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if self.pending.is_some() || self.aside.len() == 0 {
            return;
        }
        let mut held: Vec<(Work, Planned, u32)> = Vec::new();
        core::mem::swap(&mut held, &mut self.aside);
        let mut rest = reversed(held);
        let mut joined: Vec<(Work, Planned, u32)> = Vec::new();
        let mut waiting: Vec<(Work, Planned, u32)> = Vec::new();
        let mut batches: Vec<Batch> = Vec::new();
        let mut planned: Vec<Planned> = Vec::new();
        while rest.len() > 0
            invariant
                self.wf(),
            decreases rest@.len(),
        {
            let (work, row, stated) = match rest.pop() {
                Some(r) => r,
                None => break,
            };
            let slot = row.row.slot;
            let placed = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() > 0
                && self.contexts.reqs[slot].steps[self.contexts.reqs[slot].steps.len() - 1].placed;
            if placed {
                // The row's work joins its group's batch, or opens one.
                let mut at: Option<usize> = None;
                let mut bi: usize = 0;
                while bi < batches.len()
                    invariant
                        bi <= batches@.len(),
                        at matches Some(i) ==> i < batches@.len(),
                    decreases batches@.len() - bi,
                {
                    if at.is_none() && batches[bi].group == row.group {
                        at = Some(bi);
                    }
                    bi += 1;
                }
                if let Some(i) = at {
                    let mut batch = batches.remove(i);
                    batch.work.push(work.clone());
                    batches.insert(i, batch);
                } else {
                    let mut work_of: Vec<Work> = Vec::new();
                    work_of.push(work.clone());
                    batches.push(Batch { group: row.group, work: work_of });
                }
                planned.push(row.clone());
                joined.push((work, row, stated));
            } else {
                waiting.push((work, row, stated));
            }
        }
        if planned.len() > 0 && self.scheduler.formed(&batches) {
            self.aside = waiting;
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            // The scheduler holds each joined request's stated positions again, from which the
            // launch takes the row's.
            let mut k: usize = 0;
            while k < joined.len()
                invariant
                    self.spec_inv(),
                decreases joined@.len() - k,
            {
                self.restate(joined[k].1.row.slot, joined[k].1.row.request, joined[k].2);
                k += 1;
            }
            let ghost restated = *self;
            self.pending = Some((batches, planned));
            proof {
                lemma_same_links(restated, *self, Set::empty());
            }
        } else {
            // No room for the placed rows' batches yet: every row stays aside, in its order.
            let mut back = reversed(joined);
            while back.len() > 0
                decreases back@.len(),
            {
                match back.pop() {
                    Some(r) => waiting.push(r),
                    None => {},
                }
            }
            self.aside = waiting;
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
        }
        self.try_launch();
    }

    /// `Input::Invalidate`: no answer the model gave before stands. The open answer leaves whole
    /// ([`Serving::withdraw`]), and each slot's request is asked again ([`Serving::ask_again`]).
    pub(super) fn invalidate(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.pending.is_some() || self.aside.len() > 0 {
            self.withdraw();
        }
        let count = self.entries.len();
        let mut slot: usize = 0;
        while slot < count
            invariant
                self.spec_inv(),
            decreases count - slot,
        {
            self.ask_again(slot);
            slot += 1;
        }
    }

    /// Asks the model again what the request in `slot` computes next, when it runs, has no
    /// question open, no reservation, no copy between hosts, no withdrawn reservation awaiting
    /// the pool's answer and no lending drain holds it: the positions the model stated for its
    /// next step before are cleared (`Demand` of none), so no decision picks it until the new
    /// answer, and the question is asked whatever was asked before. A request whose question is
    /// open is left to that question's answer; one awaiting the pool's answer is asked again
    /// with it.
    pub(super) fn ask_again(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (request, prompt, eligible) = match &self.entries[slot] {
            Some(e) => (
                e.id,
                e.prompt,
                // A request a lending drain holds is asked nothing more ([`Serving::hold`]).
                e.ended.is_none() && !e.reserved && e.question.is_none() && e.handoff.is_none()
                    && e.unanswered.is_none() && !e.lend_due,
            ),
            None => return,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs || !eligible {
            return;
        }

        // The scheduler holds no positions for the request until the model answers again.
        self.demand(request, 0);
        self.ask(slot, request, prompt);
    }

    /// Launches the pending answer once the pool placed every reservation it holds: `Requests`
    /// records each work's step in flight, the scheduler launches the answer, and each group's
    /// batch leaves as a [`Launch`]. An answer the scheduler no longer takes, or one of whose rows
    /// can no longer launch, withdraws every reservation it holds and launches nothing.
    pub(super) fn try_launch(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let ready = match &self.pending {
            None => false,
            Some((_, planned)) => {
                let mut all = true;
                let mut k: usize = 0;
                while k < planned.len()
                    invariant
                        self.spec_inv(),
                    decreases planned@.len() - k,
                {
                    let slot = planned[k].row.slot;
                    let placed = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() > 0
                        && self.contexts.reqs[slot].steps[self.contexts.reqs[slot].steps.len() - 1].placed;
                    if !placed {
                        all = false;
                        break;
                    }
                    k += 1;
                }
                all
            },
        };
        if !ready {
            return;
        }
        let (batches, planned) = match self.pending.take() {
            Some(p) => p,
            None => return,
        };
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }

        // The answer as the scheduler now judges it, and every row of it, checked in `O(B)`.
        let formed = self.scheduler.question() < u64::MAX && self.scheduler.formed(&batches);
        let mut valid = formed && match self.scheduler.check(&batches) {
            Ok(()) => true,
            Err(_) => false,
        };
        let mentioned = batch_requests(&batches);
        let mut seen_slots: DenseMap<usize, ()> = DenseMap::new();
        let mut planned_reqs: DenseMap<RequestId, ()> = DenseMap::new();
        let mut k: usize = 0;
        while k < planned.len() && valid
            invariant
                self.spec_inv(),
                k <= planned@.len(),
                mentioned.wf(),
                seen_slots.wf(),
                planned_reqs.wf(),
                forall|r: RequestId| mentioned.dom_spec().contains(r)
                    <==> #[trigger] crate::scheduler::spec_batches_mention(batches@, r),
                valid ==> forall|s: usize| seen_slots.dom_spec().contains(s)
                    <==> exists|j: int| 0 <= j < k && (#[trigger] planned@[j]).row.slot == s,
                valid ==> forall|r: RequestId| planned_reqs.dom_spec().contains(r)
                    <==> exists|j: int| 0 <= j < k && (#[trigger] planned@[j]).row.request == r,
                valid ==> self.scheduler.spec_question() < u64::MAX,
                valid ==> self.scheduler.spec_batches_formed(batches@),
                valid ==> self.scheduler.spec_batches_valid(batches@),
                valid ==> forall|j: int| 0 <= j < k ==> {
                    &&& spec_launchable(*self, #[trigger] planned@[j])
                    &&& crate::scheduler::spec_batches_mention(batches@, planned@[j].row.request)
                },
                valid ==> forall|i: int, j: int| 0 <= i < j < k ==> (#[trigger] planned@[i]).row.slot != (#[trigger] planned@[j]).row.slot,
            decreases planned@.len() - k,
        {
            let req = planned[k].row.request;
            let slot = planned[k].row.slot;
            let fits = self.launchable(&planned[k])
                && mentioned.contains_key(&req)
                && !seen_slots.contains_key(&slot);
            if !fits {
                valid = false;
            } else {
                let ghost pre_slots = seen_slots;
                let ghost pre_reqs = planned_reqs;
                let _ = seen_slots.insert(slot, ());
                let _ = planned_reqs.insert(req, ());
                proof {
                    assert forall|j: int| 0 <= j < k implies (#[trigger] planned@[j]).row.slot != slot by {
                        if planned@[j].row.slot == slot {
                            assert(exists|j0: int| 0 <= j0 < k && (#[trigger] planned@[j0]).row.slot == slot);
                            assert(pre_slots.dom_spec().contains(slot));
                        }
                    };
                    assert forall|s: usize| seen_slots.dom_spec().contains(s)
                        <==> exists|j: int| 0 <= j < k + 1 && (#[trigger] planned@[j]).row.slot == s by {
                        if s == slot {
                            assert(planned@[k as int].row.slot == slot);
                        } else {
                            assert(seen_slots.dom_spec().contains(s) == pre_slots.dom_spec().contains(s));
                            if exists|j: int| 0 <= j < k + 1 && planned@[j].row.slot == s {
                                let j = choose|j: int| 0 <= j < k + 1 && planned@[j].row.slot == s;
                                assert(j < k as int);
                            }
                        }
                    };
                    assert forall|r: RequestId| planned_reqs.dom_spec().contains(r)
                        <==> exists|j: int| 0 <= j < k + 1 && (#[trigger] planned@[j]).row.request == r by {
                        if r == req {
                            assert(planned@[k as int].row.request == req);
                        } else {
                            assert(planned_reqs.dom_spec().contains(r) == pre_reqs.dom_spec().contains(r));
                            if exists|j: int| 0 <= j < k + 1 && planned@[j].row.request == r {
                                let j = choose|j: int| 0 <= j < k + 1 && planned@[j].row.request == r;
                                assert(j < k as int);
                            }
                        }
                    };
                }
            }
            k += 1;
        }
        if valid {
            let mut m: usize = 0;
            while m < mentioned.len() && valid
                invariant
                    mentioned.wf(),
                    planned_reqs.wf(),
                    m <= mentioned.keys_spec().len(),
                    valid ==> forall|idx: int| 0 <= idx < m
                        ==> planned_reqs.dom_spec().contains(#[trigger] mentioned.keys_spec()[idx]),
                decreases mentioned.keys_spec().len() - m,
            {
                if !planned_reqs.contains_key(mentioned.key_at(m)) {
                    valid = false;
                }
                m += 1;
            }
            proof {
                if valid {
                    assert forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches@, r)
                        implies spec_planned_has(planned@, r) by {
                        assert(mentioned.dom_spec().contains(r));
                        assert(mentioned.keys_spec().to_set().contains(r));
                        let idx = choose|idx: int| 0 <= idx < mentioned.keys_spec().len() && mentioned.keys_spec()[idx] == r;
                        assert(planned_reqs.dom_spec().contains(mentioned.keys_spec()[idx]));
                    };
                }
            }
        }
        if !valid {
            let ghost taken = *self;
            self.refuse();
            proof {
                lemma_same_links(taken, *self, Set::empty());
            }
            let mut k: usize = 0;
            while k < planned.len()
                invariant
                    self.spec_inv(),
                decreases planned@.len() - k,
            {
                self.withdraw_planned(&planned[k]);
                self.ask_next(planned[k].row.slot);
                proof {
                    assert(self.spec_linked(Set::empty()));
                }
                k += 1;
            }
            return;
        }
        let ghost scheduled = self.scheduler;

        // `Requests`: each work's step is in flight; the scheduler counts them once it launches.
        let ghost mut lagged: Set<int> = Set::empty();
        let mut k: usize = 0;
        while k < planned.len()
            invariant
                k <= planned@.len(),
                self.wf(),
                self.spec_linked(lagged),
                self.scheduler == scheduled,
                scheduled.spec_question() < u64::MAX,
                scheduled.spec_batches_formed(batches@),
                scheduled.spec_batches_valid(batches@),
                forall|r: RequestId| #[trigger] crate::scheduler::spec_batches_mention(batches@, r)
                    ==> spec_planned_has(planned@, r),
                forall|j: int| 0 <= j < planned@.len()
                    ==> crate::scheduler::spec_batches_mention(batches@, (#[trigger] planned@[j]).row.request),
                forall|j: int| k <= j < planned@.len() ==> spec_launchable(*self, #[trigger] planned@[j]),
                forall|i: int, j: int| 0 <= i < j < planned@.len() ==> (#[trigger] planned@[i]).row.slot != (#[trigger] planned@[j]).row.slot,
                forall|j: int| 0 <= j < k ==> lagged.contains((#[trigger] planned@[j]).row.slot as int),
                forall|j: int| 0 <= j < planned@.len() ==> {
                    &&& self.ids.map_view().dom().contains((#[trigger] planned@[j]).row.request)
                    &&& self.ids.map_view()[planned@[j].row.request] == planned@[j].row.slot
                },
                forall|s: int| #[trigger] lagged.contains(s) ==> exists|j: int| 0 <= j < k && (#[trigger] planned@[j]).row.slot == s,
            decreases planned@.len() - k,
        {
            let slot = planned[k].row.slot;
            let request = planned[k].row.request;
            let bound = planned[k].row.bound;
            let rows = match &self.entries[slot] {
                Some(e) => e.rows,
                None => 0,
            };
            let ghost before = *self;
            proof {
                assert(spec_launchable(before, planned@[k as int]));
                assert(!lagged.contains(slot as int)) by {
                    if lagged.contains(slot as int) {
                        let j = choose|j: int| 0 <= j < k && (#[trigger] planned@[j]).row.slot == slot;
                        assert(planned@[j].row.slot != planned@[k as int].row.slot);
                    }
                };
                assert(before.spec_link(slot as int, spec_lag(lagged, slot as int)));
                lemma_except(before, lagged, slot as int);
            }
            self.requests.take(ReqInput::Launch { request, bound });
            self.drain_requests(End::Failed);
            let ghost launched = *self;
            if rows < usize::MAX {
                self.set_marks(slot, false, rows + 1);
            }
            proof {
                lemma_req_frame(before, launched, slot as int, request);
                lemma_same_frame(launched, *self, slot as int, request);
                lemma_frame_trans(before, launched, *self, slot as int, request);
                let l2 = lagged.insert(slot as int);
                let r0 = before.requests.records_spec()[request];
                let r = self.requests.records_spec()[request];
                let c = self.contexts.reqs@[slot as int];
                assert(r.steps@.len() == r0.steps@.len() + 1);
                assert(r0.steps@.len() < usize::MAX);
                assert forall|i: int| 0 <= i < r.steps@.len() implies {
                    &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
                    &&& c.steps@[i].placed
                    &&& !c.steps@[i].forwarded
                    &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
                    &&& !r.steps@[i].context_committed
                    &&& r.steps@[i].committed == 0
                } by {
                    if i < r0.steps@.len() {
                        assert(r.steps@[i] == r0.steps@[i]);
                    } else {
                        assert(c.steps@[i] == c.steps@.last());
                    }
                };
                assert(spec_linked_except(before, l2, slot as int)) by {
                    assert forall|s: int| 0 <= s < before.entries@.len() && s != slot implies
                        #[trigger] before.spec_link(s, spec_lag(l2, s)) by {
                        assert(before.spec_link(s, spec_lag(lagged, s)));
                    };
                };
                assert(self.spec_link(slot as int, spec_lag(l2, slot as int)));
                lemma_conclude(before, *self, slot as int, request, l2);
                assert forall|j: int| k < j < planned@.len() implies spec_launchable(*self, #[trigger] planned@[j]) by {
                    let pj = planned@[j];
                    let x = pj.row.request;
                    assert(spec_launchable(before, pj));
                    assert(pj.row.slot != slot);
                    assert(x != request);
                    assert(before.ids.map_view().dom().contains(x));
                    let a = before.requests.records_spec()[x];
                    let b = self.requests.records_spec()[x];
                    assert(crate::requests::rec_tla_eq(b, a));
                    assert forall|i: int| 0 <= i < a.steps@.len() implies (#[trigger] a.steps@[i]).bound == b.steps@[i].bound by {
                        assert(crate::requests::step_tla_eq(b.steps@[i], a.steps@[i]));
                    };
                    lemma_in_flight_eq(a.steps@, b.steps@);
                    assert(spec_counted(self.spec_scheduled(x), before.spec_scheduled(x)));
                };
                lagged = l2;
            }
            k += 1;
        }

        // The scheduler launches the answer and counts every row of it.
        let ghost before = *self;
        self.scheduler.apply(batches);
        let ghost taken = self.scheduler;
        let launches = self.drain_scheduler();
        proof {
            assert(Scheduler::spec_picked_accepted(before.scheduler, taken, before.scheduler.spec_question(), batches@));
            lemma_launched(before, *self, taken, lagged, planned@, batches@);
        }

        // Bucket planned rows by group in one `O(B)` pass (preserving row order per group).
        let mut buckets: DenseMap<GroupId, Vec<LaunchRow>> = DenseMap::new();
        let mut pending_rows = reversed(planned);
        while pending_rows.len() > 0
            invariant
                buckets.wf(),
            decreases pending_rows@.len(),
        {
            match pending_rows.pop() {
                Some(p) => {
                    let group = p.group;
                    let idx = buckets.insert_or_get_index(group, Vec::new());
                    let mut rows: Vec<LaunchRow> = Vec::new();
                    buckets.swap_val(idx, &mut rows);
                    rows.push(p.row);
                    buckets.swap_val(idx, &mut rows);
                },
                None => {},
            }
        }

        // Each group's batch leaves with its bucketed rows.
        let mut slots: Vec<usize> = Vec::new();
        let mut launches = reversed(launches);
        while launches.len() > 0
            invariant
                self.spec_inv(),
                buckets.wf(),
            decreases launches@.len(),
        {
            let launch = match launches.pop() {
                Some(l) => l,
                None => break,
            };
            let group = launch.group();
            let rows = match buckets.remove(&group) {
                Some(r) => r,
                None => Vec::new(),
            };
            let mut j: usize = 0;
            while j < rows.len()
                invariant
                    j <= rows@.len(),
                decreases rows@.len() - j,
            {
                slots.push(rows[j].slot);
                j += 1;
            }
            let ghost before = *self;
            self.emit(Output::Launch(Launch { launch, rows }));
            proof {
                lemma_same_links(before, *self, Set::empty());
            }
        }

        // The steps in flight changed: the model is asked for the step after them.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.spec_inv(),
            decreases slots@.len() - k,
        {
            self.ask_next(slots[k]);
            k += 1;
        }
    }

    /// Whether planned row `p` has its reservation placed in `Contexts`.
    pub(crate) open spec fn spec_row_placed(&self, p: Planned) -> bool {
        0 <= p.row.slot < self.contexts.reqs@.len()
            && self.contexts.reqs@[p.row.slot as int].steps@.len() > 0
            && self.contexts.reqs@[p.row.slot as int].steps@.last().placed
    }

    /// Whether the open answer holds at least one placed row.
    pub open(crate) spec fn spec_has_placed_open_row(&self) -> bool {
        match self.pending {
            Some(pending) => exists|i: int|
                0 <= i < pending.1@.len() && self.spec_row_placed(#[trigger] pending.1@[i]),
            None => false,
        }
    }

    /// Whether the open answer holds at least one unplaced row.
    pub open(crate) spec fn spec_has_unplaced_open_row(&self) -> bool {
        match self.pending {
            Some(pending) => exists|i: int|
                0 <= i < pending.1@.len() && !self.spec_row_placed(#[trigger] pending.1@[i]),
            None => false,
        }
    }

    /// Whether the open answer has at least one placed row and at least one unplaced row eligible
    /// for [`Input::Defer`] (`NoZeroPlacedBusySpin`).
    pub fn has_deferrable_withheld(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == (self.spec_has_placed_open_row() && self.spec_has_unplaced_open_row()),
            !self.spec_has_placed_open_row() ==> !res,
    {
        let planned = match &self.pending {
            Some((_, planned)) => planned,
            None => return false,
        };
        let mut has_placed = false;
        let mut has_unplaced = false;
        let mut i: usize = 0;
        while i < planned.len()
            invariant
                i <= planned@.len(),
                has_placed <==> exists|k: int|
                    0 <= k < i && self.spec_row_placed(#[trigger] planned@[k]),
                has_unplaced <==> exists|k: int|
                    0 <= k < i && !self.spec_row_placed(#[trigger] planned@[k]),
            decreases planned@.len() - i,
        {
            let slot = planned[i].row.slot;
            let placed = if slot < self.contexts.reqs.len() {
                let steps = &self.contexts.reqs[slot].steps;
                steps.len() > 0 && steps[steps.len() - 1].placed
            } else {
                false
            };
            if placed {
                has_placed = true;
                proof {
                    assert(self.spec_row_placed(planned@[i as int]));
                }
            } else {
                has_unplaced = true;
                proof {
                    assert(!self.spec_row_placed(planned@[i as int]));
                }
            }
            i += 1;
        }
        has_placed && has_unplaced
    }

    /// Authoritative deadline (`asked_at + bound`) when withheld rows of the open answer are due
    /// to be deferred (`Input::Defer`). Returns `None` when paused, when no timestamp was recorded,
    /// or when zero rows of the open answer are placed (`NoZeroPlacedBusySpin`), preventing a
    /// scheduler busy-spin on `Some(now)`.
    pub fn withheld_due_at(
        &self,
        paused: bool,
        asked_at: Option<u64>,
        bound: u64,
    ) -> (due: Option<u64>)
        requires
            self.wf(),
        ensures
            paused ==> due is None,
            asked_at is None ==> due is None,
            !self.spec_has_placed_open_row() ==> due is None,
            due is Some ==> (self.spec_has_placed_open_row() && self.spec_has_unplaced_open_row()),
    {
        if paused {
            return None;
        }
        let asked = match asked_at {
            Some(ts) => ts,
            None => return None,
        };
        if !self.has_deferrable_withheld() {
            return None;
        }
        let due = if bound > u64::MAX - asked {
            u64::MAX
        } else {
            asked + bound
        };
        Some(due)
    }
}

} // verus!

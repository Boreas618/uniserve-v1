//! The end of a batch: what each machine's transition leaves of each request whose row the
//! batch computed, and the rows finished, landed, recorded and retired.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

/// `Forward` of a request none of whose steps ran: its oldest step ran, its record the request's
/// followed by the tokens it committed.
pub(super) proof fn lemma_forwarded(pre: Contexts, post: Contexts, slot: usize, tokens: Seq<Token>)
    requires
        spec_forward(pre, post, slot, tokens),
        spec_ran_count(pre.reqs@[slot as int].steps@) == 0,
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        pre.reqs@[slot as int].steps@.len() > 0,
        ({
            let p = pre.reqs@[slot as int];
            let q = post.reqs@[slot as int];
            &&& q.state == RequestState::Running
            &&& q.n == p.n
            &&& q.rec@ == p.rec@
            &&& q.steps@.len() == p.steps@.len()
            &&& forall|j: int| 0 < j < p.steps@.len() ==> #[trigger] q.steps@[j] == p.steps@[j]
            &&& q.steps@[0].forwarded
            &&& q.steps@[0].bound == p.steps@[0].bound
            &&& q.steps@[0].record@ == p.rec@ + tokens
        }),
{
    reveal(spec_forward);
    let p = pre.reqs@[slot as int];
    let s = p.steps@[0];
    let top = spec_dev_n(p) + s.bound as int;
    if top < spec_dev_rec(p).len() as int {
        assert(p.rec@ + tokens =~= p.rec@);
    }
}

/// `Commit` of a request whose oldest step ran: below the length limit the step lands, its
/// committed positions and record becoming the request's; at the limit the request ends.
pub(super) proof fn lemma_committed(
    pre: Contexts,
    post: Contexts,
    slot: usize,
    snapshots: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        spec_commit(pre, post, slot, snapshots, adopted),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].state == RequestState::Running
            || post.reqs@[slot as int].state == RequestState::Done,
        post.reqs@[slot as int].state == RequestState::Running ==> {
            let p = pre.reqs@[slot as int];
            let q = post.reqs@[slot as int];
            &&& p.steps@.len() > 0
            &&& q.n == p.steps@[0].committed_pos
            &&& q.rec@ == p.steps@[0].record@
            &&& q.steps@ == p.steps@.subrange(1, p.steps@.len() as int)
        },
{
    reveal(spec_commit);
}

/// What a step of `Requests` keeps of record `q` and of every other record (`a` before, `b`
/// after): all but its steps, and the steps but the oldest.
pub(crate) open spec fn spec_head_only(pre: Requests, post: Requests, q: RequestId) -> bool {
    let a = pre.records_spec()[q];
    let b = post.records_spec()[q];
    &&& post.records_spec().dom() =~= pre.records_spec().dom()
    &&& crate::requests::other_records_unchanged(pre, post, q)
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& b.state == a.state
    &&& b.prompt@ == a.prompt@
    &&& b.generated@ == a.generated@
    &&& b.rec_pos == a.rec_pos
    &&& b.mounted == a.mounted
    &&& b.steps@.len() == a.steps@.len()
    &&& forall|j: int| 0 < j < a.steps@.len() ==> #[trigger] b.steps@[j] == a.steps@[j]
    &&& b.steps@[0].bound == a.steps@[0].bound
}

/// `RankFinish` on the only rank, of a request whose oldest step no rank ended and nothing of
/// it committed: rank 0 ended it.
pub(super) proof fn lemma_rank_finished(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_take(pre, post, ReqInput::RankFinish { request: q, rank: 0 }),
        pre.ranks_spec() =~= Set::<u32>::empty().insert(0),
        pre.records_spec().dom().contains(q),
        pre.records_spec()[q].mounted,
        pre.records_spec()[q].steps@.len() >= 1,
        !pre.records_spec()[q].steps@[0].context_committed,
        pre.records_spec()[q].steps@[0].ranks_done.set_view() =~= Set::<u32>::empty(),
    ensures
        spec_head_only(pre, post, q),
        post.records_spec()[q].steps@[0].ranks_done.set_view() =~= pre.ranks_spec(),
        !post.records_spec()[q].steps@[0].context_committed,
{
    let a = pre.records_spec()[q];
    assert(!a.steps@[0].ranks_done.set_view().contains(0));
    assert(crate::requests::spec_rank_finish_guard(pre, q, 0));
    // The step rank 0 ends is the oldest: no older one was ended or committed.
    assert forall|idx: int|
        #![trigger a.steps@[idx]]
        0 <= idx < a.steps@.len()
        && (forall|j: int| 0 <= j < idx ==>
            (a.steps@[j].context_committed || a.steps@[j].ranks_done.set_view().contains(0)))
        implies idx == 0 by {
        if idx > 0 {
            assert(a.steps@[0].context_committed || a.steps@[0].ranks_done.set_view().contains(0));
        }
    };
}

/// `ContextCommit` that took the oldest step of a request, which nothing committed before: its
/// `committed` positions committed.
pub(super) proof fn lemma_context_committed(pre: Requests, post: Requests, q: RequestId, committed: usize)
    requires
        spec_take(pre, post, ReqInput::ContextCommit { request: q, committed }),
        pre.records_spec().dom().contains(q),
        pre.records_spec()[q].steps@.len() >= 1,
        !pre.records_spec()[q].steps@[0].context_committed,
        post.records_spec().dom().contains(q),
        post.records_spec()[q].steps@.len() >= 1,
        post.records_spec()[q].steps@[0].context_committed,
    ensures
        spec_head_only(pre, post, q),
        post.records_spec()[q].steps@[0].context_committed,
        post.records_spec()[q].steps@[0].committed == committed,
{
    let a = pre.records_spec()[q];
    if !crate::requests::spec_context_commit_guard(pre, q, committed) {
        assert(post.records_spec()[q] == pre.records_spec()[q]);
    }
    assert forall|idx: int|
        #![trigger a.steps@[idx]]
        0 <= idx < a.steps@.len() && (forall|j: int| 0 <= j < idx ==> a.steps@[j].context_committed)
        implies idx == 0 by {
        if idx > 0 {
            assert(a.steps@[0].context_committed);
        }
    };
}

/// `RecordCommitTokens` that took the oldest step of a request and left it running: the step's
/// committed positions and tokens are the record's.
pub(super) proof fn lemma_recorded(
    pre: Requests,
    post: Requests,
    q: RequestId,
    tokens: Vec<Token>,
    named: BTreeMap<String, Vec<u8>>,
)
    requires
        spec_take(pre, post, ReqInput::RecordCommitTokens { request: q, tokens, named_outputs: named }),
        pre.records_spec().dom().contains(q),
        pre.records_spec()[q].state == RecordState::Running,
        post.records_spec().dom().contains(q),
        post.records_spec()[q].state == RecordState::Running,
        post.records_spec()[q].steps@.len() < pre.records_spec()[q].steps@.len(),
    ensures
        crate::requests::spec_record_commit_tokens(pre, post, q, tokens@),
{
    if !crate::requests::spec_record_guard(pre, q, tokens@) {
        assert(post.records_spec()[q] == pre.records_spec()[q]);
    }
}

/// The agreements of a request whose oldest step landed in `Contexts` and in `Requests`, below
/// the length limit and meeting no stop fact: L1 to L3 hold again, the scheduler's count no
/// longer lagging.
pub(super) proof fn lemma_landed(
    r0: RequestRecord,
    r3: RequestRecord,
    c0: CtxRequest,
    c3: CtxRequest,
    e0: Entry,
    e3: Entry,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
    tokens: Seq<Token>,
)
    requires
        spec_runs(r0, c0, e0, scheduled, 1),
        r3.state == RecordState::Running,
        r3.mounted,
        c3.state == RequestState::Running,
        r3.rec_pos == c3.n,
        c3.rec@ == c0.rec@ + tokens,
        r3.prompt@ == r0.prompt@,
        r3.generated@ == r0.generated@ + tokens,
        c3.steps@.len() == c0.steps@.len() - 1,
        forall|i: int| 0 <= i < c3.steps@.len() ==> #[trigger] c3.steps@[i] == c0.steps@[i + 1],
        r3.steps@.len() == r0.steps@.len() - 1,
        forall|i: int| 0 <= i < r3.steps@.len() ==> #[trigger] r3.steps@[i] == r0.steps@[i + 1],
        e3.reserved == e0.reserved,
        e3.rows as int == e0.rows as int - 1,
    ensures
        spec_runs(r3, c3, e3, scheduled, 0),
{
    assert(c3.rec@ =~= r3.prompt@ + r3.generated@) by {
        assert(r0.prompt@ + r0.generated@ + tokens =~= r0.prompt@ + (r0.generated@ + tokens));
    };
    assert forall|i: int| 0 <= i < r3.steps@.len() implies {
        &&& (#[trigger] r3.steps@[i]).bound == c3.steps@[i].bound
        &&& c3.steps@[i].placed
        &&& !c3.steps@[i].forwarded
        &&& r3.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
        &&& !r3.steps@[i].context_committed
        &&& r3.steps@[i].committed == 0
    } by {
        assert(r3.steps@[i] == r0.steps@[i + 1]);
        assert(c3.steps@[i] == c0.steps@[i + 1]);
        assert(r0.steps@[i + 1].bound == c0.steps@[i + 1].bound);
    };
    if e3.reserved {
        assert(c3.steps@.last() == c3.steps@[c3.steps@.len() - 1]);
        assert(c3.steps@[c3.steps@.len() - 1] == c0.steps@[c0.steps@.len() - 1]);
    }
}

/// A row of the batch that ended, its request held in slot `slot` and counted out of the batch
/// by the scheduler (`(request, slot)`): the request runs there.
pub(crate) open spec fn spec_member(s: Serving, group: GroupId, m: (RequestId, usize)) -> bool {
    let (request, slot) = m;
    &&& s.ids.map_view().dom().contains(request)
    &&& s.ids.map_view()[request] == slot
    &&& (slot as int) < s.entries@.len()
    &&& s.entries@[slot as int] is Some
    &&& s.entries@[slot as int].unwrap().id == request
    &&& s.entries@[slot as int].unwrap().ended is None
    &&& s.scheduler.spec_requests_map().dom().contains(request)
    &&& s.scheduler.spec_requests_map()[request].1 == Some(group)
    &&& s.scheduler.spec_requests_map()[request].2 >= 1
}

/// `l` holds the slots of `members` from the `k`th on.
pub(crate) open spec fn spec_member_slots(l: Set<int>, members: Seq<(RequestId, usize)>, k: int) -> bool {
    forall|s: int| #[trigger] l.contains(s) <==> exists|j: int| k <= j < members.len() && (#[trigger] members[j]).1 as int == s
}

/// The scheduler counted the batch `done` out of group `group`: its members (the requests of it
/// whose steps run on the group, `members`) lag by one step, and every other request is as it was.
pub(super) proof fn lemma_counted_out(
    pre: Serving,
    post: Serving,
    taken: Scheduler,
    step: u64,
    group: GroupId,
    done: Seq<RequestId>,
    members: Seq<(RequestId, usize)>,
    lagged: Set<int>,
)
    requires
        pre.spec_inv(),
        spec_member_slots(lagged, members, 0),
        pre.scheduler.spec_finishes_oldest(step, group),
        Scheduler::spec_finished(pre.scheduler, taken, step, group),
        (group as int) < pre.scheduler.spec_group_batches().len(),
        pre.scheduler.spec_group_batches()[group as int]@.len() > 0,
        done == pre.scheduler.spec_group_batches()[group as int]@[0]@,
        post.scheduler.spec_requests_map() == taken.spec_requests_map(),
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
        forall|j: int| 0 <= j < members.len() ==> spec_member(pre, group, #[trigger] members[j]),
        forall|j: int| 0 <= j < members.len()
            ==> crate::scheduler::spec_vec_contains(done, (#[trigger] members[j]).0),
        forall|r: RequestId|
            pre.scheduler.spec_requests_map().dom().contains(r)
            && pre.scheduler.spec_requests_map()[r].1 == Some(group)
            && #[trigger] crate::scheduler::spec_vec_contains(done, r)
            ==> exists|j: int| 0 <= j < members.len() && (#[trigger] members[j]).0 == r,
    ensures
        post.spec_linked(lagged),
        spec_answered(post, Seq::empty()),
{
    lemma_same_answers(pre, post, Seq::empty());
    let m0 = pre.scheduler.spec_requests_map();
    let m1 = post.scheduler.spec_requests_map();
    assert(m1.dom() == m0.dom());
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(lagged, s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let id = e.id;
                if lagged.contains(s) {
                    let j = choose|j: int| 0 <= j < members.len() && (#[trigger] members[j]).1 as int == s;
                    assert(spec_member(pre, group, members[j]));
                    assert(members[j].0 == id);
                    assert(crate::scheduler::spec_vec_contains(done, id));
                    assert(e.ended is None);
                } else {
                    if m0.dom().contains(id) && m0[id].1 == Some(group) && crate::scheduler::spec_vec_contains(done, id) {
                        let j = choose|j: int| 0 <= j < members.len() && (#[trigger] members[j]).0 == id;
                        assert(spec_member(pre, group, members[j]));
                        assert(members[j].1 as int == s);
                        assert(lagged.contains(s));
                    }
                    if m0.dom().contains(id) {
                        assert(m1[id] == m0[id]);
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
    /// Ends the request in `slot`, which stays held there in every machine since `pre` while
    /// nothing but what is kept of it changed.
    pub(super) fn end_framed(
        &mut self,
        slot: usize,
        cause: End,
        Ghost(pre): Ghost<Serving>,
        Ghost(l): Ghost<Set<int>>,
        Ghost(id): Ghost<RequestId>,
    )
        requires
            old(self).wf(),
            spec_linked_except(pre, l, slot as int),
            spec_answered(*old(self), Seq::empty()),
            spec_frame(pre, *old(self), slot as int, id),
            slot < pre.entries@.len(),
            pre.entries@[slot as int] is Some,
            pre.entries@[slot as int].unwrap().id == id,
            pre.ids.map_view().dom().contains(id),
            pre.ids.map_view()[id] == slot,
            pre.requests.records_spec().dom().contains(id),
            old(self).entries@.len() == pre.entries@.len(),
            old(self).contexts.reqs@.len() == pre.contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().id == id,
            old(self).ids.map_view() == pre.ids.map_view(),
            old(self).requests.records_spec().dom().contains(id),
            old(self).contexts.reqs@[slot as int].state != RequestState::Free,
        ensures
            final(self).wf(),
            final(self).spec_linked(l.remove(slot as int)),
            spec_answered(*final(self), Seq::empty()),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        proof {
            lemma_except_frame(pre, *self, l, slot as int, id);
            assert(self.entries@.len() <= self.contexts.reqs@.len());
        }
        self.end(slot, cause, Ghost(l));
    }

    /// The end of a launched batch: the scheduler counts the batch out of its group, then each
    /// request it counted out commits its row (or ends, for a row that failed), and each row of
    /// a request that already ended leaves the device. A batch reported out of the order its
    /// group ran them changes nothing.
    pub(super) fn finished(&mut self, finished: Finished)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let launch = finished.launch;
        let rows = finished.rows;
        let outcomes = finished.outcomes;
        let group = launch.group();
        let step = launch.step();
        if !self.scheduler.finishes_oldest(step, group) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // The requests the scheduler counts out of the batch: those of it whose steps run on the
        // group, each slot once.
        let batch = self.scheduler.oldest_batch(group);
        let mut members: Vec<(RequestId, usize)> = Vec::new();
        let mut seen_slots: DenseMap<usize, ()> = DenseMap::new();
        let ghost mut l: Set<int> = Set::empty();
        let mut i: usize = 0;
        while i < batch.len()
            invariant
                *self == pre,
                pre.spec_inv(),
                i <= batch@.len(),
                seen_slots.wf(),
                forall|s: usize| seen_slots.dom_spec().contains(s)
                    <==> exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 == s,
                spec_member_slots(l, members@, 0),
                forall|j: int| 0 <= j < members@.len() ==> spec_member(pre, group, #[trigger] members@[j]),
                forall|j: int| 0 <= j < members@.len()
                    ==> crate::scheduler::spec_vec_contains(batch@, (#[trigger] members@[j]).0),
                forall|j: int, k: int| 0 <= j < k < members@.len()
                    ==> (#[trigger] members@[j]).1 != (#[trigger] members@[k]).1,
                forall|k: int| 0 <= k < i
                    && pre.scheduler.spec_requests_map().dom().contains(#[trigger] batch@[k])
                    && pre.scheduler.spec_requests_map()[batch@[k]].1 == Some(group)
                    ==> exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == batch@[k],
            decreases batch@.len() - i,
        {
            let ghost members0 = members@;
            let request = batch[i];
            let counted = match self.scheduler.scheduled_group(request) {
                Some(Some(g)) => g == group,
                _ => false,
            };
            if counted {
                proof {
                    // The scheduler holds only requests `Serving` holds, and none that ended.
                    assert(pre.ids.map_view().dom().contains(request));
                    let s = pre.ids.map_view()[request];
                    assert(pre.spec_link(s as int, spec_lag(Set::empty(), s as int)));
                }
                match self.slot_of(request) {
                    Some(slot) => {
                        if !seen_slots.contains_key(&slot) {
                            let ghost listed = members@;
                            let ghost pre_seen = seen_slots;
                            members.push((request, slot));
                            let _ = seen_slots.insert(slot, ());
                            proof {
                                let l2 = l.insert(slot as int);
                                assert forall|j: int| 0 <= j < listed.len() implies (#[trigger] listed[j]).1 != slot by {
                                    if listed[j].1 == slot {
                                        assert(exists|j0: int| 0 <= j0 < listed.len() && (#[trigger] listed[j0]).1 == slot);
                                        assert(pre_seen.dom_spec().contains(slot));
                                    }
                                };
                                assert forall|s: usize| seen_slots.dom_spec().contains(s)
                                    <==> exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 == s by {
                                    if s == slot {
                                        assert(members@[listed.len() as int].1 == slot);
                                    } else {
                                        assert(seen_slots.dom_spec().contains(s) == pre_seen.dom_spec().contains(s));
                                        if pre_seen.dom_spec().contains(s) {
                                            let j = choose|j: int| 0 <= j < listed.len() && listed[j].1 == s;
                                            assert(members@[j] == listed[j]);
                                        }
                                        if exists|j: int| 0 <= j < members@.len() && members@[j].1 == s {
                                            let j = choose|j: int| 0 <= j < members@.len() && members@[j].1 == s;
                                            assert(j < listed.len());
                                            assert(listed[j] == members@[j]);
                                        }
                                    }
                                };
                                assert forall|s: int| #[trigger] l2.contains(s) <==> exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s by {
                                    if s == slot as int {
                                        assert(members@[members@.len() - 1].1 as int == s);
                                    } else if l2.contains(s) {
                                        let j = choose|j: int| 0 <= j < listed.len() && (#[trigger] listed[j]).1 as int == s;
                                        assert(members@[j] == listed[j]);
                                    } else if exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s {
                                        let j = choose|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                                        assert(j < listed.len());
                                        assert(listed[j] == members@[j]);
                                    }
                                };
                                l = l2;
                                assert(spec_member(pre, group, members@[members@.len() - 1]));
                                assert(crate::scheduler::spec_vec_contains(batch@, request));
                            }
                        } else {
                            proof {
                                let j = choose|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).1 == slot;
                                assert(spec_member(pre, group, members@[j]));
                                assert(members@[j].0 == request);
                            }
                        }
                    },
                    None => {},
                }
                proof {
                    assert(exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == request);
                }
            }
            proof {
                assert forall|k: int| 0 <= k < i + 1
                    && pre.scheduler.spec_requests_map().dom().contains(#[trigger] batch@[k])
                    && pre.scheduler.spec_requests_map()[batch@[k]].1 == Some(group)
                    implies exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == batch@[k] by {
                    if k == i {
                        assert(counted);
                    } else {
                        let j = choose|j: int| 0 <= j < members0.len() && (#[trigger] members0[j]).0 == batch@[k];
                        assert(members@[j] == members0[j]);
                    }
                };
            }
            i += 1;
        }

        // The scheduler counts the batch out of its group.
        let ghost before = *self;
        let ghost counted_out = SchedInput::Finished(crate::scheduler::Finished { step, group });
        self.scheduler.take(SchedInput::Finished(crate::scheduler::Finished { step, group }));
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(before.scheduler, taken, counted_out);
            assert forall|r: RequestId|
                pre.scheduler.spec_requests_map().dom().contains(r)
                && pre.scheduler.spec_requests_map()[r].1 == Some(group)
                && #[trigger] crate::scheduler::spec_vec_contains(batch@, r)
                implies exists|j: int| 0 <= j < members@.len() && (#[trigger] members@[j]).0 == r by {
                let k = choose|k: int| 0 <= k < batch@.len() && batch@[k] == r;
                assert(pre.scheduler.spec_requests_map().dom().contains(batch@[k]));
            };
            lemma_counted_out(pre, *self, taken, step, group, batch@, members@, l);
        }

        // Index each row's outcome by request id in `O(B)` for `O(1)` lookup per member.
        let mut outcomes = outcomes;
        while outcomes.len() > rows.len()
            invariant
                self.wf(),
                self.spec_linked(l),
                spec_answered(*self, Seq::empty()),
            decreases outcomes@.len(),
        {
            let _ = outcomes.pop();
        }
        let mut by_req: DenseMap<RequestId, (usize, RowOutcome)> = DenseMap::new();
        let mut extras: Vec<(RequestId, usize)> = Vec::new();
        let mut i: usize = rows.len();
        while i > 0
            invariant
                self.wf(),
                self.spec_linked(l),
                spec_answered(*self, Seq::empty()),
                by_req.wf(),
                i <= rows@.len(),
                outcomes@.len() <= i,
            decreases i,
        {
            i -= 1;
            let outcome = if outcomes.len() == i + 1 {
                match outcomes.pop() {
                    Some(o) => o,
                    None => RowOutcome::Failed,
                }
            } else {
                RowOutcome::Failed
            };
            let req = rows[i].request;
            let slot = rows[i].slot;
            if let Some((prev_slot, _)) = by_req.insert(req, (slot, outcome)) {
                extras.push((req, prev_slot));
            }
        }

        // Each request the scheduler counted out commits its row.
        let mut k: usize = 0;
        while k < members.len()
            invariant
                self.wf(),
                self.spec_linked(l),
                spec_answered(*self, Seq::empty()),
                by_req.wf(),
                k <= members@.len(),
                spec_member_slots(l, members@, k as int),
                forall|j: int, j2: int| 0 <= j < j2 < members@.len()
                    ==> (#[trigger] members@[j]).1 != (#[trigger] members@[j2]).1,
                self.entries@.len() == pre.entries@.len(),
                forall|j: int| k <= j < members@.len() ==> {
                    let slot = (#[trigger] members@[j]).1 as int;
                    &&& slot < self.entries@.len()
                    &&& self.entries@[slot] is Some
                    &&& self.entries@[slot].unwrap().ended is None
                },
            decreases members@.len() - k,
        {
            let (request, slot) = members[k];
            let outcome = match by_req.remove(&request) {
                Some((_, o)) => o,
                None => RowOutcome::Failed,
            };
            let ghost before = *self;
            proof {
                assert(l.contains(slot as int)) by {
                    assert(members@[k as int].1 as int == slot as int);
                };
            }
            self.finish_row(slot, outcome, Ghost(l));
            proof {
                let l2 = l.remove(slot as int);
                assert forall|s: int| #[trigger] l2.contains(s) <==> exists|j: int| k + 1 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s by {
                    if exists|j: int| k + 1 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s {
                        let j = choose|j: int| k + 1 <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                        assert(members@[k as int].1 != members@[j].1);
                        assert(l.contains(s));
                    }
                    if l2.contains(s) {
                        assert(l.contains(s));
                        let j = choose|j: int| k <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                        assert(j != k);
                    }
                };
                assert forall|j: int| k + 1 <= j < members@.len() implies {
                    let slot2 = (#[trigger] members@[j]).1 as int;
                    &&& slot2 < self.entries@.len()
                    &&& self.entries@[slot2] is Some
                    &&& self.entries@[slot2].unwrap().ended is None
                } by {
                    assert(members@[k as int].1 != members@[j].1);
                    assert(before.entries@[members@[j].1 as int] is Some);
                };
                l = l2;
            }
            k += 1;
        }
        proof {
            assert(l =~= Set::<int>::empty()) by {
                assert forall|s: int| !l.contains(s) by {
                    if l.contains(s) {
                        let j = choose|j: int| k <= j < members@.len() && (#[trigger] members@[j]).1 as int == s;
                    }
                };
            };
        }

        // The rows of requests that already ended leave the device.
        while by_req.len() > 0
            invariant
                self.spec_inv(),
                by_req.wf(),
            decreases by_req.keys_spec().len(),
        {
            let last = by_req.len() - 1;
            let (request, (slot, _)) = by_req.remove_at(last);
            self.retire_row(request, slot);
        }
        while extras.len() > 0
            invariant
                self.spec_inv(),
            decreases extras@.len(),
        {
            match extras.pop() {
                Some((request, slot)) => self.retire_row(request, slot),
                None => {},
            }
        }
    }

    /// One row of the batch that ended, of the running request in `slot` the scheduler counted
    /// out of the batch (`l` holds the slot): `Contexts` records what the device computed and
    /// commits the step, then `Requests` commits the same positions and records the tokens. A
    /// row that failed, or a result a machine does not take, ends the request; so does a token
    /// meeting a stop fact, or the record reaching the length limit.
    pub(super) fn finish_row(&mut self, slot: usize, outcome: RowOutcome, Ghost(l): Ghost<Set<int>>)
        requires
            old(self).wf(),
            old(self).spec_linked(l),
            spec_answered(*old(self), Seq::empty()),
            l.contains(slot as int),
            slot < old(self).entries@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().ended is None,
        ensures
            final(self).wf(),
            final(self).spec_linked(l.remove(slot as int)),
            spec_answered(*final(self), Seq::empty()),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==> {
                &&& (#[trigger] final(self).entries@[s]).is_some() == old(self).entries@[s].is_some()
                &&& old(self).entries@[s].is_some() ==> {
                    &&& final(self).entries@[s].unwrap().id == old(self).entries@[s].unwrap().id
                    &&& final(self).entries@[s].unwrap().ended == old(self).entries@[s].unwrap().ended
                }
            },
    {
        let ghost pre = *self;
        let (request, group, reserved, rows) = match &self.entries[slot] {
            Some(e) => (e.id, e.group, e.reserved, e.rows),
            None => return,
        };
        let ghost r0 = pre.requests.records_spec()[request];
        let ghost c0 = pre.contexts.reqs@[slot as int];
        let ghost e0 = pre.entries@[slot as int].unwrap();
        proof {
            assert(pre.spec_link(slot as int, spec_lag(l, slot as int)));
            lemma_except(pre, l, slot as int);
            assert(spec_runs(r0, c0, e0, pre.spec_scheduled(request), 1));
            assert(r0.steps@.len() >= 1);
            assert(slot < pre.contexts.reqs@.len());
            // No step of the request ran: each runs only once its batch ended.
            assert forall|i: int| 0 <= i < c0.steps@.len() implies !(#[trigger] c0.steps@[i]).forwarded by {
                if i < r0.steps@.len() {
                    assert(r0.steps@[i].bound == c0.steps@[i].bound);
                } else {
                    assert(c0.steps@[i] == c0.steps@.last());
                }
            };
            lemma_none_ran(c0.steps@);
        }

        // The row is off the device.
        self.set_marks(slot, reserved, rows - 1);
        proof {
            lemma_same_frame(pre, *self, slot as int, request);
            lemma_same_answers(pre, *self, Seq::empty());
        }
        let (tokens, named) = match outcome {
            RowOutcome::Failed => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            RowOutcome::Completed => {
                self.end_framed(slot, End::Completed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            RowOutcome::Done { tokens, named } => (tokens, named),
        };

        // `Contexts`: the oldest step ran on the device and lands.
        let mut held: Vec<(usize, usize)> = Vec::new();
        let landed = self.land_row((slot, request, group), rows - 1, &tokens, Vec::new(), &mut held, Ghost(pre));
        proof {
            lemma_same_answers(pre, *self, Seq::empty());
        }
        let (n, m, length) = match landed {
            Some(landed) => landed,
            None => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
        };

        // `Requests`: the same positions commit, and the tokens are recorded.
        let ghost toks = tokens@;
        let recorded = self.record_row(Ghost(slot as int), request, (n, m), tokens, named, Ghost(pre));
        proof {
            lemma_same_answers(pre, *self, Seq::empty());
        }
        match recorded {
            None => {
                self.end_framed(slot, End::Failed, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            Some(true) => {
                self.end_framed(slot, End::Stopped, Ghost(pre), Ghost(l), Ghost(request));
                return;
            },
            Some(false) => {},
        }
        if length {
            self.end_framed(slot, End::Length, Ghost(pre), Ghost(l), Ghost(request));
            return;
        }
        proof {
            let r3 = self.requests.records_spec()[request];
            let c3 = self.contexts.reqs@[slot as int];
            lemma_landed(r0, r3, c0, c3, e0, self.entries@[slot as int].unwrap(), pre.spec_scheduled(request), toks);
            let l2 = l.remove(slot as int);
            assert(spec_linked_except(pre, l2, slot as int)) by {
                assert forall|s: int| 0 <= s < pre.entries@.len() && s != slot implies
                    #[trigger] pre.spec_link(s, spec_lag(l2, s)) by {
                    assert(pre.spec_link(s, spec_lag(l, s)));
                };
            };
            assert(self.spec_scheduled(request) == pre.spec_scheduled(request));
            assert(self.spec_link(slot as int, spec_lag(l2, slot as int)));
            lemma_conclude(pre, *self, slot as int, request, l2);
        }
        // The cells the commit left to the pool's answer to the request's unplaced reservation
        // stay with the request until that answer ([`Entry::held`]). A request the commit ended
        // forgets them with it: its owner's detachment frees them.
        if held.len() > 0 {
            let ghost before = *self;
            self.keep_held(slot, held);
            proof {
                lemma_same_marks(before, *self, l.remove(slot as int));
            }
        }
        self.ask_next(slot);
    }

    /// `Contexts`' part of a row that computed: the oldest step of the request in `slot` (`c0`
    /// there, none of whose steps ran) ran on the device committing `tokens` past the record,
    /// and lands. `Some((n, m, length))` when both inputs were taken and the step committed
    /// positions `n .. m` within its bound: `length` when the record reached the length limit
    /// and the request ended, else the request's committed positions and record are the step's.
    /// `None` when either was refused. `dropped` receives the cells the commit emptied that only
    /// the request's unplaced reservation made private (`Committed`'s `dropped`), which wait for
    /// the pool's answer to it.
    pub(super) fn land_row(
        &mut self,
        target: (usize, RequestId, GroupId),
        rows: usize,
        tokens: &Vec<Token>,
        adopted: Vec<CellRange>,
        dropped: &mut Vec<(usize, usize)>,
        Ghost(pre): Ghost<Serving>,
    ) -> (res: Option<(usize, usize, bool)>)
        requires
            old(self).wf(),
            spec_frame(pre, *old(self), target.0 as int, target.1),
            (target.0 as int) < old(self).contexts.reqs@.len(),
            old(self).contexts.reqs@[target.0 as int].state == RequestState::Running,
            spec_ran_count(old(self).contexts.reqs@[target.0 as int].steps@) == 0,
            old(self).contexts.reqs@[target.0 as int].steps@.len() > 0,
            !old(self).contexts.reqs@[target.0 as int].steps@[0].forwarded,
        ensures
            final(self).wf(),
            spec_frame(pre, *final(self), target.0 as int, target.1),
            final(self).requests == old(self).requests,
            final(self).scheduler == old(self).scheduler,
            final(self).entries@ == old(self).entries@,
            final(self).ids == old(self).ids,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).contexts.reqs@.len() == old(self).contexts.reqs@.len(),
            final(self).contexts.reqs@[target.0 as int].state != RequestState::Free,
            match res {
                Some((n, m, length)) => {
                    let c0 = old(self).contexts.reqs@[target.0 as int];
                    let c = final(self).contexts.reqs@[target.0 as int];
                    &&& n == c0.n
                    &&& n < m
                    &&& m - n <= c0.steps@[0].bound
                    &&& length == (c.state == RequestState::Done)
                    &&& !length ==> {
                        &&& c.state == RequestState::Running
                        &&& c.n == m
                        &&& c.rec@ == c0.rec@ + tokens@
                        &&& c.steps@.len() == c0.steps@.len() - 1
                        &&& forall|i: int| 0 <= i < c.steps@.len() ==> #[trigger] c.steps@[i] == c0.steps@[i + 1]
                    }
                },
                None => true,
            },
    {
        let (slot, request, group) = target;
        let ghost start = *self;
        let ghost c0 = start.contexts.reqs@[slot as int];
        let n = self.contexts.reqs[slot].n;
        let ran_tokens = copy_vec(tokens);
        let mut none: Vec<(usize, usize)> = Vec::new();
        self.contexts.take(CtxInput::Forward { request: slot, tokens: ran_tokens });
        let ghost forwarded = self.contexts;
        let _ = self.drain_contexts(request, slot, group, rows, &mut none);
        let ghost fwd = *self;
        proof {
            if !spec_stutter(start.contexts, forwarded) {
                lemma_forwarded(start.contexts, forwarded, slot, tokens@);
            }
            lemma_ctx_frame(start, fwd, slot as int, request);
            lemma_frame_trans(pre, start, fwd, slot as int, request);
        }
        let ran = self.contexts.reqs[slot].steps.len() > 0 && self.contexts.reqs[slot].steps[0].forwarded;
        if !ran {
            return None;
        }
        proof {
            assert(!spec_stutter(start.contexts, forwarded));
        }

        let m = self.contexts.reqs[slot].steps[0].committed_pos;
        let bound = self.contexts.reqs[slot].steps[0].bound;
        let held = self.contexts.reqs[slot].steps.len();
        // A request that writes nothing, or any request while publication is paused, or a step
        // between `checkpoint_interval` multiples before the prompt's end / reusable boundaries,
        // takes no snapshot.
        let (prompt_len, reach, interval) = if slot < self.entries.len() {
            match &self.entries[slot] {
                Some(e) => (e.prompt, e.reach, e.checkpoint_interval),
                None => (0, 0, self.checkpoint_interval),
            }
        } else {
            (0, 0, self.checkpoint_interval)
        };
        let take_snap = should_snapshot(n, m, prompt_len, reach, self.contexts.block_size, interval);
        let snapshots = if self.contexts.reqs[slot].no_write || !self.contexts.publishing || !take_snap {
            Vec::new()
        } else {
            copy_vec(&self.snapshots)
        };
        let ghost snapped = snapshots@;
        let ghost adopted_view = adopted@;
        self.contexts.take(CtxInput::Commit { request: slot, snapshots, adopted });
        let ghost landed_c = self.contexts;
        let drained = self.drain_contexts(request, slot, group, rows, &mut none);
        *dropped = drained.dropped;
        let ghost com = *self;
        proof {
            if !spec_stutter(fwd.contexts, landed_c) {
                lemma_committed(fwd.contexts, landed_c, slot, snapped, adopted_view);
            }
            lemma_ctx_frame(fwd, com, slot as int, request);
            lemma_frame_trans(pre, fwd, com, slot as int, request);
        }
        let (landed, length) = match self.contexts.reqs[slot].state {
            RequestState::Running => (self.contexts.reqs[slot].steps.len() < held, false),
            RequestState::Done => (true, true),
            _ => (false, false),
        };
        if !landed || m <= n || m - n > bound {
            return None;
        }
        proof {
            assert(!spec_stutter(fwd.contexts, landed_c));
            let cf = forwarded.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            if !length {
                assert forall|i: int| 0 <= i < c.steps@.len() implies #[trigger] c.steps@[i] == c0.steps@[i + 1] by {
                    assert(c.steps@[i] == cf.steps@[i + 1]);
                };
            }
        }
        Some((n, m, length))
    }

    /// `Requests`' part of a row that computed: rank 0 ended the oldest step of `request`
    /// (record `r0`), positions `n .. m` commit and `tokens` are recorded. `Some(false)` when
    /// all three were taken and the record runs on, its committed positions `m` and its tokens
    /// followed by `tokens`; `Some(true)` when a token met a stop fact and the record ended;
    /// `None` when an input was refused.
    pub(super) fn record_row(
        &mut self,
        Ghost(slot): Ghost<int>,
        request: RequestId,
        range: (usize, usize),
        tokens: Vec<Token>,
        named: BTreeMap<String, Vec<u8>>,
        Ghost(pre): Ghost<Serving>,
    ) -> (res: Option<bool>)
        requires
            old(self).wf(),
            spec_frame(pre, *old(self), slot, request),
            old(self).requests.records_spec().dom().contains(request),
            old(self).requests.ranks_spec() =~= Set::<u32>::empty().insert(0),
            ({
                let r0 = old(self).requests.records_spec()[request];
                &&& r0.state == RecordState::Running
                &&& r0.mounted
                &&& r0.steps@.len() >= 1
                &&& !r0.steps@[0].context_committed
                &&& r0.steps@[0].ranks_done.set_view() =~= Set::<u32>::empty()
                &&& r0.rec_pos == range.0
            }),
            range.0 < range.1,
        ensures
            final(self).wf(),
            spec_frame(pre, *final(self), slot, request),
            final(self).contexts == old(self).contexts,
            final(self).scheduler == old(self).scheduler,
            final(self).entries@ == old(self).entries@,
            final(self).ids == old(self).ids,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).requests.records_spec().dom().contains(request),
            res == Some(false) ==> {
                let r0 = old(self).requests.records_spec()[request];
                let r = final(self).requests.records_spec()[request];
                &&& r.state == RecordState::Running
                &&& r.mounted
                &&& r.rec_pos == range.1
                &&& r.prompt@ == r0.prompt@
                &&& r.generated@ == r0.generated@ + tokens@
                &&& r.steps@.len() == r0.steps@.len() - 1
                &&& forall|i: int| 0 <= i < r.steps@.len() ==> #[trigger] r.steps@[i] == r0.steps@[i + 1]
            },
    {
        let (n, m) = range;
        let ghost start = *self;
        let ghost r0 = start.requests.records_spec()[request];
        self.requests.take(ReqInput::RankFinish { request, rank: 0 });
        let ghost ranked_r = self.requests;
        self.drain_requests(End::Failed);
        let ghost ranked = *self;
        proof {
            lemma_rank_finished(start.requests, ranked_r, request);
            lemma_req_frame(start, ranked, slot, request);
            lemma_frame_trans(pre, start, ranked, slot, request);
        }

        self.requests.take(ReqInput::ContextCommit { request, committed: m - n });
        let ghost cc_r = self.requests;
        self.drain_requests(End::Failed);
        let ghost cc = *self;
        proof {
            if crate::requests::spec_stutter(ranked.requests, cc_r) {
                lemma_same_frame(ranked, cc, slot, request);
            } else {
                lemma_req_frame(ranked, cc, slot, request);
            }
            lemma_frame_trans(pre, ranked, cc, slot, request);
        }
        let committed = match self.requests.get(request) {
            Some(record) => record.steps.len() > 0 && record.steps[0].context_committed,
            None => false,
        };
        if !committed {
            return None;
        }
        proof {
            lemma_context_committed(ranked.requests, cc_r, request, (m - n) as usize);
        }

        let held = match self.requests.get(request) {
            Some(record) => record.steps.len(),
            None => 0,
        };
        let ghost toks = tokens;
        let ghost outputs = named;
        self.requests.take(ReqInput::RecordCommitTokens { request, tokens, named_outputs: named });
        let ghost rc_r = self.requests;
        self.drain_requests(End::Failed);
        let ghost rc = *self;
        proof {
            if crate::requests::spec_stutter(cc.requests, rc_r) {
                lemma_same_frame(cc, rc, slot, request);
            } else {
                lemma_req_frame(cc, rc, slot, request);
            }
            lemma_frame_trans(pre, cc, rc, slot, request);
        }
        let (recorded, stopped) = match self.requests.get(request) {
            Some(record) => match record.state {
                RecordState::Running => (record.steps.len() < held, false),
                RecordState::Done => (true, true),
            },
            None => (false, false),
        };
        if !recorded {
            return None;
        }
        if stopped {
            return Some(true);
        }
        proof {
            lemma_recorded(cc.requests, rc_r, request, toks, outputs);
            let r1 = ranked.requests.records_spec()[request];
            let r2 = cc.requests.records_spec()[request];
            let r3 = self.requests.records_spec()[request];
            assert forall|i: int| 0 <= i < r3.steps@.len() implies #[trigger] r3.steps@[i] == r0.steps@[i + 1] by {
                assert(r3.steps@[i] == r2.steps@[i + 1]);
                assert(r2.steps@[i + 1] == r1.steps@[i + 1]);
            };
        }
        Some(false)
    }

    /// A row of a request that ended before its batch did: the row is off the device, and the
    /// request is forgotten once no row of it is.
    pub(super) fn retire_row(&mut self, request: RequestId, slot: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (ours, reserved, rows) = match &self.entries[slot] {
            Some(e) => (e.id == request && e.rows > 0 && e.ended.is_some(), e.reserved, e.rows),
            None => (false, false, 0),
        };
        if !ours {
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
        self.set_marks(slot, reserved, rows - 1);
        proof {
            lemma_same_frame(pre, *self, slot as int, request);
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        if rows == 1 {
            self.forget(slot, Ghost(Set::empty()));
        }
    }
}

} // verus!

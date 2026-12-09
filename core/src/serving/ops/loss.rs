//! A lost batch: what a fault of a group leaves of each machine, and the recovery of every
//! request whose steps were in flight on the group.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

/// `Contexts` request `c` runs on group `group` with steps in flight: a fault of the group loses
/// them (`Contexts.tla` `Fault(g)`'s `lost`).
pub(crate) open spec fn spec_hit(c: CtxRequest, group: GroupId) -> bool {
    &&& c.state == RequestState::Running
    &&& c.steps@.len() > 0
    &&& c.group == group as usize
}

/// What a fault of its group leaves of a request before `Serving` aligns the other machines with
/// `Contexts`: there its steps are gone and it holds its committed positions (or, when a lost step
/// settled an overwritten value in place, it waits holding none); its `Requests` record still
/// runs, mounted, at the positions it committed.
pub(crate) open spec fn spec_faulted(r: RequestRecord, c: CtxRequest, e: Entry) -> bool {
    &&& e.ended is None
    &&& r.state == RecordState::Running
    &&& r.mounted
    &&& c.steps@.len() == 0
    &&& c.rec@ == r.prompt@ + r.generated@
    &&& ((c.state == RequestState::Running && c.n == r.rec_pos)
        || (c.state == RequestState::Waiting && c.n == 0))
}

/// Slot `s` holds a request a fault of its group left as [`spec_faulted`] states.
pub(crate) open spec fn spec_faulted_at(s0: Serving, s: int) -> bool {
    &&& 0 <= s < s0.entries@.len()
    &&& s < s0.contexts.reqs@.len()
    &&& s0.entries@[s] is Some
    &&& ({
        let e = s0.entries@[s].unwrap();
        &&& s0.ids.map_view().dom().contains(e.id)
        &&& s0.ids.map_view()[e.id] == s
        &&& s0.requests.records_spec().dom().contains(e.id)
        &&& spec_faulted(s0.requests.records_spec()[e.id], s0.contexts.reqs@[s], e)
    })
}

/// The agreements hold for every slot but those of `faulted`, each of which holds a request a
/// fault left as [`spec_faulted`] states.
pub(crate) open spec fn spec_linked_but(s0: Serving, faulted: ISet<int>) -> bool {
    &&& s0.spec_tables()
    &&& forall|s: int| 0 <= s < s0.entries@.len() && !faulted.contains(s)
        ==> #[trigger] s0.spec_link(s, spec_lag(Set::empty(), s))
    &&& forall|s: int| #[trigger] faulted.contains(s) ==> spec_faulted_at(s0, s)
}

/// The slots `slots` from the `k`th on.
pub(crate) open spec fn spec_slots_from(slots: Seq<usize>, k: int) -> ISet<int> {
    ISet::new(|s: int| exists|j: int| k <= j < slots.len() && slots[j] as int == s)
}

/// A fault of `group` in `Contexts` (`faulting` before it) leaves every slot it did not hit with
/// its agreements and every slot it hit as [`spec_faulted`] states.
pub(super) proof fn lemma_fault_links(faulting: Serving, mid: Contexts, post: Serving, group: GroupId, hit: ISet<int>)
    requires
        faulting.spec_inv(),
        post.wf(),
        spec_fault(faulting.contexts, mid, group as usize)
            || (mid.reqs@ == faulting.contexts.reqs@ && hit =~= ISet::<int>::empty()),
        post.contexts.reqs@ == mid.reqs@,
        forall|s: int| #[trigger] hit.contains(s)
            <==> (0 <= s < faulting.contexts.reqs@.len() && spec_hit(faulting.contexts.reqs@[s], group)),
        post.requests == faulting.requests,
        post.scheduler == faulting.scheduler,
        post.entries@ == faulting.entries@,
        post.ids == faulting.ids,
    ensures
        spec_linked_but(post, hit),
{
    reveal(spec_fault);
    let pre = faulting;
    assert(post.contexts.reqs@.len() == pre.contexts.reqs@.len());
    assert(mid.reqs@.len() == pre.contexts.reqs@.len());
    assert forall|s: int| 0 <= s < pre.contexts.reqs@.len() && !hit.contains(s)
        implies #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s] by {
        if spec_fault(pre.contexts, mid, group as usize) {
            assert(!spec_hit(pre.contexts.reqs@[s], group));
            assert(mid.reqs@[s] == pre.contexts.reqs@[s]);
        }
    };
    assert forall|s: int| 0 <= s < post.entries@.len() && !hit.contains(s)
        implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        assert(post.contexts.reqs@[s] == pre.contexts.reqs@[s]);
        if pre.entries@[s] is Some {
            assert(post.spec_scheduled(pre.entries@[s].unwrap().id) == pre.spec_scheduled(pre.entries@[s].unwrap().id));
        }
    };
    assert forall|s: int| #[trigger] hit.contains(s) implies spec_faulted_at(post, s) by {
        let p = pre.contexts.reqs@[s];
        let q = post.contexts.reqs@[s];
        assert(spec_hit(p, group));
        if s >= pre.entries@.len() {
            assert(p.state == RequestState::Free);
        }
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        let e = pre.entries@[s].unwrap();
        let r = pre.requests.records_spec()[e.id];
        assert(spec_runs(r, p, e, pre.spec_scheduled(e.id), 0));
        assert(!hit.contains(s) || spec_fault(pre.contexts, mid, group as usize));
        assert(spec_same_record(q, p));
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
        assert(!spec_hit(pre.contexts.reqs@[s], group));
    };
}

impl Serving {
    // -----------------------------------------------------------------------
    // A lost batch
    // -----------------------------------------------------------------------

    /// Whether the model declares a context overwritten in place.
    pub(super) fn overwrites(&self) -> bool {
        let mut c: usize = 0;
        while c < self.contexts.decls.len()
            decreases self.contexts.decls@.len() - c,
        {
            if matches!(self.contexts.decls[c].kind, crate::contexts::Kind::Overwrite) {
                return true;
            }
            c += 1;
        }
        false
    }

    /// The slots, in ascending order, of the requests a fault of `group` hits (running there
    /// with steps in flight), each with whether a launched row of it is on the device.
    pub(super) fn faulted_slots(&self, group: GroupId) -> (res: (Vec<usize>, Vec<bool>))
        requires
            self.spec_inv(),
        ensures
            res.1@.len() == res.0@.len(),
            forall|i: int, j: int| 0 <= i < j < res.0@.len() ==> res.0@[i] < res.0@[j],
            forall|s: int| #[trigger] spec_slots_from(res.0@, 0).contains(s)
                <==> (0 <= s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group)),
    {
        let mut slots: Vec<usize> = Vec::new();
        let mut ran: Vec<bool> = Vec::new();
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                n == self.entries@.len(),
                slot <= n,
                ran@.len() == slots@.len(),
                forall|i: int, j: int| 0 <= i < j < slots@.len() ==> slots@[i] < slots@[j],
                forall|j: int| 0 <= j < slots@.len() ==> slots@[j] < slot,
                forall|s: int| (exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s)
                    <==> (0 <= s < slot && s < self.contexts.reqs@.len() && #[trigger] spec_hit(self.contexts.reqs@[s], group)),
            decreases n - slot,
        {
            let ghost listed = slots@;
            let c = &self.contexts.reqs[slot];
            let hit = matches!(c.state, RequestState::Running) && c.steps.len() > 0 && c.group == group as usize;
            if hit {
                let rows = match &self.entries[slot] {
                    Some(e) => e.rows > 0,
                    None => false,
                };
                slots.push(slot);
                ran.push(rows);
            }
            proof {
                assert forall|s: int| (exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s)
                    <==> (0 <= s < slot + 1 && s < self.contexts.reqs@.len() && #[trigger] spec_hit(self.contexts.reqs@[s], group)) by {
                    if exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s {
                        let j = choose|j: int| 0 <= j < slots@.len() && slots@[j] as int == s;
                        if j < listed.len() {
                            assert(listed[j] == slots@[j]);
                        }
                    }
                    if s == slot && hit {
                        assert(slots@[slots@.len() - 1] as int == s);
                    }
                    if 0 <= s < slot && s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group) {
                        assert(exists|j: int| 0 <= j < listed.len() && listed[j] as int == s);
                        let j = choose|j: int| 0 <= j < listed.len() && listed[j] as int == s;
                        assert(slots@[j] == listed[j]);
                    }
                };
            }
            slot += 1;
        }
        proof {
            assert forall|s: int| 0 <= s < self.contexts.reqs@.len() && #[trigger] spec_hit(self.contexts.reqs@[s], group)
                implies s < n by {
                if s >= n {
                    assert(self.contexts.reqs@[s].state == RequestState::Free);
                }
            };
            assert forall|s: int| #[trigger] spec_slots_from(slots@, 0).contains(s)
                <==> (0 <= s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group)) by {
                assert(spec_slots_from(slots@, 0).contains(s)
                    == (exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s));
                if 0 <= s < self.contexts.reqs@.len() && spec_hit(self.contexts.reqs@[s], group) {
                    assert(s < n);
                }
            };
        }
        (slots, ran)
    }

    /// Whether every request the scheduler runs on `group` holds a slot of `slots` (strictly
    /// ascending, as [`Self::faulted_slots`] builds it), checked in one linear merge (`O(E + S)`).
    pub(super) fn scheduled_within(&self, group: GroupId, slots: &Vec<usize>) -> (res: bool)
        requires
            self.spec_inv(),
            forall|i: int, j: int| 0 <= i < j < slots@.len() ==> slots@[i] < slots@[j],
        ensures
            res ==> forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                && self.scheduler.spec_requests_map()[x].1 == Some(group)
                ==> exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x],
    {
        let n = self.entries.len();
        let mut slot: usize = 0;
        let mut cursor: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                n == self.entries@.len(),
                slot <= n,
                cursor <= slots@.len(),
                forall|i: int, j: int| 0 <= i < j < slots@.len() ==> slots@[i] < slots@[j],
                forall|j: int| 0 <= j < cursor ==> slots@[j] < slot,
                forall|s: int| 0 <= s < slot && (#[trigger] self.entries@[s]) is Some
                    && self.scheduler.spec_requests_map().dom().contains(self.entries@[s].unwrap().id)
                    && self.scheduler.spec_requests_map()[self.entries@[s].unwrap().id].1 == Some(group)
                    ==> exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == s,
            decreases n - slot,
        {
            while cursor < slots.len() && slots[cursor] < slot
                invariant
                    cursor <= slots@.len(),
                    forall|j: int| 0 <= j < cursor ==> slots@[j] < slot,
                decreases slots@.len() - cursor,
            {
                cursor += 1;
            }
            match &self.entries[slot] {
                Some(e) => {
                    let on = match self.scheduler.scheduled_group(e.id) {
                        Some(Some(g)) => g == group,
                        _ => false,
                    };
                    if on {
                        if cursor >= slots.len() || slots[cursor] != slot {
                            return false;
                        }
                        proof {
                            assert(slots@[cursor as int] as int == slot as int);
                        }
                    }
                },
                None => {},
            }
            slot += 1;
        }
        proof {
            assert forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                && self.scheduler.spec_requests_map()[x].1 == Some(group)
                implies exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x] by {
                let s = self.ids.map_view()[x];
                assert(self.entries@[s as int].unwrap().id == x);
            };
        }
        true
    }

    /// Takes `Contexts`' queued outputs after a fault: the cells each request it hit gave up are
    /// released ([`Release`]), one effect per request.
    pub(super) fn drain_fault(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).requests == old(self).requests,
            final(self).scheduler == old(self).scheduler,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).ids == old(self).ids,
    {
        let n = self.contexts.outputs.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.contexts.reqs@ == old(self).contexts.reqs@,
                self.requests == old(self).requests,
                self.scheduler == old(self).scheduler,
                self.pending == old(self).pending,
                self.aside@ == old(self).aside@,
                self.ids == old(self).ids,
            decreases n - i,
        {
            match self.contexts.take_output() {
                Some(CtxOutput::FaultRecovered { released, .. }) => self.release_faulted(released),
                Some(_) => {},
                None => {},
            }
            i += 1;
        }
    }

    /// Releases `released` (`(slot, context, index)`, each request's cells consecutive): one
    /// [`Release`] per request.
    pub(super) fn release_faulted(&mut self, released: Vec<(usize, usize, usize)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        let mut rest = reversed(released);
        let mut cells: Vec<(usize, usize)> = Vec::new();
        let mut current: usize = 0;
        while rest.len() > 0
            invariant
                self.wf(),
                Self::spec_same_tables(*old(self), *self),
            decreases rest@.len(),
        {
            let (slot, c, k) = match rest.pop() {
                Some(cell) => cell,
                None => break,
            };
            if cells.len() > 0 && slot != current {
                let mut flushed: Vec<(usize, usize)> = Vec::new();
                core::mem::swap(&mut cells, &mut flushed);
                self.release_cells(current, flushed);
            }
            current = slot;
            cells.push((c, k));
        }
        if cells.len() > 0 {
            self.release_cells(current, cells);
        }
    }

    /// Releases `cells` of the request in `slot`.
    pub(super) fn release_cells(&mut self, slot: usize, cells: Vec<(usize, usize)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        if slot < self.entries.len() {
            let (request, group) = match &self.entries[slot] {
                Some(e) => (e.id, e.group),
                None => return,
            };
            self.emit(Output::Release(Release { request, slot, group, cells }));
        }
    }

    /// Drops a faulted slot's in-flight steps in `Requests`, mounts its record again at the
    /// committed positions, and preempts it when `Contexts` left it waiting.
    fn recover_slot_requests(&mut self, Ghost(slot): Ghost<usize>, request: RequestId, waits: bool)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            old(self).entries@[slot as int].unwrap().id == request,
            old(self).requests.records_spec().dom().contains(request),
            old(self).requests.records_spec()[request].state == RecordState::Running,
            old(self).requests.records_spec()[request].mounted,
        ensures
            final(self).wf(),
            spec_frame(*old(self), *final(self), slot as int, request),
            final(self).entries@ == old(self).entries@,
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).ids.map_view() == old(self).ids.map_view(),
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).scheduler == old(self).scheduler,
            final(self).requests.records_spec().dom().contains(request),
            final(self).requests.records_spec()[request].state == RecordState::Running,
            final(self).requests.records_spec()[request].mounted == !waits,
            final(self).requests.records_spec()[request].steps@.len() == 0,
            final(self).requests.records_spec()[request].rec_pos
                == if waits { 0 } else { old(self).requests.records_spec()[request].rec_pos },
            final(self).requests.records_spec()[request].prompt@
                == old(self).requests.records_spec()[request].prompt@,
            final(self).requests.records_spec()[request].generated@
                == old(self).requests.records_spec()[request].generated@,
    {
        let ghost planned = *self;
        self.requests.take(ReqInput::Lose { request });
        self.drain_requests(End::Failed);
        let ghost lost_r = *self;
        self.requests.take(ReqInput::Mount { request });
        self.drain_requests(End::Failed);
        let ghost mounted = *self;
        proof {
            lemma_req_frame(planned, lost_r, slot as int, request);
            lemma_req_frame(lost_r, mounted, slot as int, request);
            lemma_frame_trans(planned, lost_r, mounted, slot as int, request);
        }
        if waits {
            // `Contexts` left it waiting with no position: the record reaches none.
            self.requests.take(ReqInput::Preempt { request });
            self.drain_requests(End::Failed);
            proof {
                lemma_req_frame(mounted, *self, slot as int, request);
                lemma_frame_trans(planned, mounted, *self, slot as int, request);
            }
        }
    }

    /// Aligns `Requests`, the scheduler and what `Serving` keeps of the request in `slot`, which
    /// a fault of its group hit, with `Contexts`: `Requests` drops its steps and mounts its record
    /// again at the positions it committed (and, when `Contexts` left it waiting, preempts it),
    /// the scheduler drops it, the pending answer forgets its reservation, and none of its rows
    /// is on the device. The model is asked again once it runs.
    pub(super) fn recover_slot(&mut self, slot: usize, Ghost(faulted): Ghost<ISet<int>>)
        requires
            old(self).wf(),
            spec_linked_but(*old(self), faulted),
            spec_answered(*old(self), Seq::empty()),
            faulted.contains(slot as int),
        ensures
            final(self).wf(),
            spec_linked_but(*final(self), faulted.remove(slot as int)),
            spec_answered(*final(self), Seq::empty()),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).ids.map_view() == old(self).ids.map_view(),
            final(self).entries@[slot as int] is Some,
            final(self).entries@[slot as int].unwrap().id == old(self).entries@[slot as int].unwrap().id,
            !final(self).entries@[slot as int].unwrap().reserved,
            final(self).entries@[slot as int].unwrap().rows == 0,
            final(self).entries@[slot as int].unwrap().ended is None,
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
            final(self).scheduler.spec_requests_map()
                =~= old(self).scheduler.spec_requests_map().remove(old(self).entries@[slot as int].unwrap().id),
    {
        let ghost pre = *self;
        proof {
            assert(spec_faulted_at(pre, slot as int));
        }
        let (request, reserved) = match &self.entries[slot] {
            Some(e) => (e.id, e.reserved),
            None => return,
        };
        let ghost r0 = pre.requests.records_spec()[request];
        let ghost c = pre.contexts.reqs@[slot as int];

        // The pending answer forgets its reservation: its positions `Contexts` already released.
        if reserved {
            self.drop_planned(request);
        }
        let ghost planned = *self;
        proof {
            lemma_same_frame(pre, planned, slot as int, request);
        }

        // `Requests`: the steps are dropped, and the record is mounted again where it committed.
        let waits = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        self.recover_slot_requests(Ghost(slot), request, waits);
        let ghost recorded = *self;

        // The scheduler: the request leaves it, and every batch in flight.
        if self.scheduler.pending(request).is_some() {
            let ghost before = *self;
            self.scheduler.take(SchedInput::Dropped { request });
            let ghost dropped = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                crate::scheduler::lemma_sched_step(before.scheduler, dropped, SchedInput::Dropped { request });
                assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
                lemma_sched_frame(before, *self, slot as int, request);
                lemma_frame_trans(planned, before, *self, slot as int, request);
            }
        }
        let ghost scheduled = *self;
        proof {
            assert(!self.scheduler.spec_requests_map().dom().contains(request));
            assert(spec_frame(planned, recorded, slot as int, request));
            assert(spec_frame(planned, scheduled, slot as int, request));
        }

        // No row of it is on the device, and the model is asked again.
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        e.reserved = false;
        e.rows = 0;
        // The request computes from its committed positions: it is asked again, and a shortage
        // park would keep that question from being asked once the scheduler dropped it.
        e.restart();
        // A copy into the group's pages from another host is lost with the group (E3: the loss
        // is reported once nothing of the group runs): the request computes its positions here,
        // and the copy's late answer is refused.
        e.handoff = None;
        let ghost unput = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(scheduled, unput, slot as int, request);
            lemma_same_frame(unput, *self, slot as int, request);
            lemma_frame_trans(scheduled, unput, *self, slot as int, request);
            lemma_frame_trans(planned, scheduled, *self, slot as int, request);
            lemma_frame_trans(pre, planned, *self, slot as int, request);
            let post = *self;
            let r = post.requests.records_spec()[request];
            let e1 = post.entries@[slot as int].unwrap();
            assert(post.contexts.reqs@[slot as int] == c);
            assert(r.rec_pos == if waits { 0 } else { r0.rec_pos });
            if waits {
                assert(spec_waits(r, c, e1, post.spec_scheduled(request)));
            } else {
                assert(spec_runs(r, c, e1, post.spec_scheduled(request), 0));
            }
            assert(post.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            // Every other slot keeps its agreements, or what the fault left of it.
            lemma_faulted_frame(pre, post, slot as int, request, faulted);
            if reserved {
                assert(spec_entries_indexed(pre)) by {
                    assert forall|k: int| 0 <= k < pre.entries@.len() && (#[trigger] pre.entries@[k]) is Some implies {
                        let x = pre.entries@[k].unwrap().id;
                        &&& pre.ids.map_view().dom().contains(x)
                        &&& pre.ids.map_view()[x] == k
                    } by {
                        if faulted.contains(k) {
                            assert(spec_faulted_at(pre, k));
                        } else {
                            assert(pre.spec_link(k, spec_lag(Set::empty(), k)));
                        }
                    };
                };
                lemma_answered_wf(pre, Seq::empty());
                assert(spec_rows(post, Seq::empty()) =~= spec_rows(planned, Seq::empty()));
                lemma_answered_drop_one(pre, post, slot as int, request);
            } else {
                assert(spec_same_answers(pre, post));
                lemma_same_answers(pre, post, Seq::empty());
            }
        }
    }
}

/// An input that changed only what `Serving` and its machines keep of request `id` in slot
/// `slot` (and the pending answer), leaving the slot's own agreements holding, keeps every
/// other slot's agreements or what a fault left of it.
pub(super) proof fn lemma_faulted_frame(pre: Serving, post: Serving, slot: int, id: RequestId, faulted: ISet<int>)
    requires
        spec_linked_but(pre, faulted),
        faulted.contains(slot),
        spec_frame(pre, post, slot, id),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.ids.map_view()[id] == slot,
        post.entries@.len() == pre.entries@.len(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@[slot] is Some,
        post.entries@[slot].unwrap().id == id,
        post.requests.records_spec().dom().contains(id),
        post.spec_link(slot, spec_lag(Set::empty(), slot)),
    ensures
        spec_linked_but(post, faulted.remove(slot)),
{
    assert(spec_faulted_at(pre, slot));
    lemma_frame_tables(pre, post, slot, id);
    assert forall|s: int| 0 <= s < post.entries@.len() && !faulted.remove(slot).contains(s)
        implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        if s != slot {
            assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
            if pre.entries@[s] is Some {
                let x = pre.entries@[s].unwrap().id;
                assert(pre.ids.map_view()[x] == s);
                assert(x != id);
            }
            lemma_link_frame(pre, post, s, spec_lag(Set::empty(), s));
        }
    };
    assert forall|s: int| #[trigger] faulted.remove(slot).contains(s) implies spec_faulted_at(post, s) by {
        assert(spec_faulted_at(pre, s));
        let x = pre.entries@[s].unwrap().id;
        assert(x != id);
        assert(post.entries@[s] == pre.entries@[s]);
        assert(rec_tla_eq(post.requests.records_spec()[x], pre.requests.records_spec()[x]));
    };
}

impl Serving {
    /// A batch of a group was lost ([`Launch::lost`]): every step in flight on the group is lost.
    /// `Contexts` drops the steps of the group's running requests and the positions they were
    /// given (`Fault(g)`, [`Release`]); each of those requests drops its steps in `Requests` and is
    /// mounted again at the positions it committed, leaves the scheduler and the pending answer,
    /// and has no row on the device; the scheduler counts every batch of the group out; a
    /// request that ended with a row of the group on the device is forgotten. A request one of
    /// whose rows was on the device, when the model declares an overwritten context, may have
    /// lost that context's value to the lost row: it is preempted and waits for
    /// [`Input::Resume`]; every other request continues from its committed positions. A report of
    /// a batch that is not the oldest in flight on its group changes nothing, and so does one
    /// while the scheduler runs on the group a request `Contexts` does not hold there.
    pub(super) fn lost(&mut self, lost: Lost)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let launch = lost.launch;
        let group = launch.group();
        let step = launch.step();
        if !self.scheduler.finishes_oldest(step, group) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // The requests the fault hits, and the agreement that the scheduler runs no other there.
        let (slots, ran) = self.faulted_slots(group);
        let ghost hit = spec_slots_from(slots@, 0);
        if !self.scheduled_within(group, &slots) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let overwrites = self.overwrites();

        // `Contexts`: every step in flight on the group is lost.
        let ghost mut mid = self.contexts;
        if slots.len() > 0 {
            proof {
                let first = slots@[0] as int;
                assert(exists|j: int| 0 <= j < slots@.len() && slots@[j] as int == first);
                assert(hit.contains(first));
                assert(spec_hit(self.contexts.reqs@[first], group));
                assert(spec_fault_enabled(self.contexts, group as usize));
            }
            self.contexts.fault(group as usize);
            proof {
                mid = self.contexts;
            }
            self.drain_fault();
        }
        proof {
            if slots.len() == 0 {
                assert(hit =~= ISet::<int>::empty());
            }
            lemma_fault_links(pre, mid, *self, group, hit);
            lemma_same_answers(pre, *self, Seq::empty());
        }

        // Each request it hit is aligned with `Contexts`.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.wf(),
                k <= slots@.len(),
                spec_linked_but(*self, spec_slots_from(slots@, k as int)),
                spec_answered(*self, Seq::empty()),
                self.entries@.len() == pre.entries@.len(),
                self.ids.map_view() == pre.ids.map_view(),
                forall|i: int, j: int| 0 <= i < j < slots@.len() ==> slots@[i] < slots@[j],
                forall|j: int| 0 <= j < k ==> {
                    let s = (#[trigger] slots@[j]) as int;
                    &&& s < self.entries@.len()
                    &&& self.entries@[s] is Some
                    &&& !self.scheduler.spec_requests_map().dom().contains(self.entries@[s].unwrap().id)
                },
                forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                    && self.scheduler.spec_requests_map()[x].1 == Some(group)
                    ==> exists|j: int| k <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x],
            decreases slots@.len() - k,
        {
            let slot = slots[k];
            let ghost before = *self;
            proof {
                assert(spec_slots_from(slots@, k as int).contains(slot as int));
            }
            self.recover_slot(slot, Ghost(spec_slots_from(slots@, k as int)));
            proof {
                assert(spec_slots_from(slots@, k as int).remove(slot as int) =~= spec_slots_from(slots@, k + 1)) by {
                    assert forall|s: int| spec_slots_from(slots@, k as int).remove(slot as int).contains(s)
                        <==> spec_slots_from(slots@, k + 1).contains(s) by {
                        if spec_slots_from(slots@, k + 1).contains(s) {
                            let j = choose|j: int| k + 1 <= j < slots@.len() && slots@[j] as int == s;
                            assert(slots@[k as int] < slots@[j]);
                        }
                        if spec_slots_from(slots@, k as int).contains(s) && s != slot as int {
                            let j = choose|j: int| k <= j < slots@.len() && slots@[j] as int == s;
                            assert(j != k);
                        }
                    };
                };
                let id = before.entries@[slot as int].unwrap().id;
                assert forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                    && self.scheduler.spec_requests_map()[x].1 == Some(group)
                    implies exists|j: int| k + 1 <= j < slots@.len() && slots@[j] as int == self.ids.map_view()[x] by {
                    assert(before.scheduler.spec_requests_map().dom().contains(x));
                    assert(x != id);
                    let j = choose|j: int| k <= j < slots@.len() && slots@[j] as int == before.ids.map_view()[x];
                    if j == k {
                        assert(before.entries@[slot as int].unwrap().id == x);
                    }
                };
                assert forall|j: int| 0 <= j < k + 1 implies {
                    let s = (#[trigger] slots@[j]) as int;
                    &&& s < self.entries@.len()
                    &&& self.entries@[s] is Some
                    &&& !self.scheduler.spec_requests_map().dom().contains(self.entries@[s].unwrap().id)
                } by {
                    if j < k {
                        assert(slots@[j] < slots@[k as int]);
                        assert(self.entries@[slots@[j] as int] == before.entries@[slots@[j] as int]);
                    }
                };
            }
            k += 1;
        }
        proof {
            assert(spec_slots_from(slots@, k as int) =~= ISet::<int>::empty());
            assert forall|s: int| 0 <= s < self.entries@.len()
                implies #[trigger] self.spec_link(s, spec_lag(Set::empty(), s)) by {};
        }

        // The scheduler counts every batch of the group out: none names a request it holds.
        let mut next = self.scheduler.oldest_step(group);
        while next.is_some()
            invariant
                self.spec_inv(),
                forall|x: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(x)
                    ==> self.scheduler.spec_requests_map()[x].1 != Some(group),
                match next {
                    Some(oldest) => self.scheduler.spec_finishes_oldest(oldest, group),
                    None => true,
                },
            decreases
                if (group as int) < self.scheduler.spec_group_steps().len() {
                    self.scheduler.spec_group_steps()[group as int]@.len()
                } else {
                    0
                },
        {
            if let Some(oldest) = next {
                let ghost before = *self;
                let ghost counted_out = SchedInput::Finished(crate::scheduler::Finished { step: oldest, group });
                self.scheduler.take(SchedInput::Finished(crate::scheduler::Finished { step: oldest, group }));
                let ghost taken = self.scheduler;
                let _ = self.drain_scheduler();
                proof {
                    crate::scheduler::lemma_sched_step(before.scheduler, taken, counted_out);
                    assert(self.scheduler.spec_requests_map() =~= before.scheduler.spec_requests_map());
                    lemma_same_links(before, *self, Set::empty());
                }
            }
            next = self.scheduler.oldest_step(group);
        }

        // The rows of requests that ended with a row of the group on the device are off it.
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
            decreases n - slot,
        {
            self.retire_lost(slot, group);
            slot += 1;
        }

        // A request whose row may have overwritten a context's value in place is preempted; the
        // model is asked again about every other one.
        let mut k: usize = 0;
        while k < slots.len()
            invariant
                self.spec_inv(),
                ran@.len() == slots@.len(),
            decreases slots@.len() - k,
        {
            let slot = slots[k];
            // The fault dropped the request's unplaced reservation and released the cells it
            // reserved: the cells a commit left to the pool's answer to it go with them, before
            // any later step of the request can reserve them again.
            if slot < self.entries.len() {
                let ghost before = *self;
                let held = self.take_held(slot);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                if held.len() > 0 {
                    let ghost before = *self;
                    self.release_cells(slot, held);
                    proof {
                        lemma_same_links(before, *self, Set::empty());
                    }
                }
            }
            let idle = slot < self.entries.len() && slot < self.contexts.reqs.len() && match &self.entries[slot] {
                Some(e) => !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none(),
                None => false,
            } && match self.contexts.reqs[slot].state {
                RequestState::Running => true,
                _ => false,
            } && self.contexts.reqs[slot].steps.len() == 0;
            if overwrites && ran[k] && idle {
                self.preempt_slot(slot);
            } else {
                self.ask_next(slot);
            }
            k += 1;
        }
    }

    /// The request in `slot`, which ended, with a row on the device on `group` that was lost:
    /// none of its rows runs, and it is forgotten.
    pub(super) fn retire_lost(&mut self, slot: usize, group: GroupId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if slot >= self.entries.len() || slot >= self.contexts.reqs.len() {
            return;
        }
        let (reserved, gone) = match &self.entries[slot] {
            Some(e) => (e.reserved, e.ended.is_some() && e.rows > 0 && e.group == group),
            None => return,
        };
        if !gone {
            return;
        }
        let ghost request = pre.entries@[slot as int].unwrap().id;
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        self.set_marks(slot, reserved, 0);
        proof {
            lemma_same_frame(pre, *self, slot as int, request);
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.forget(slot, Ghost(Set::empty()));
    }
}

} // verus!

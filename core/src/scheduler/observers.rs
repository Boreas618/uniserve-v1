//! The scheduler's observers: its budget, groups, steps and requests in flight, what each
//! request has pending, and the candidates the step's decision picks from.

// The scheduler's imports, types and specification.
use super::*;

verus! {

impl Scheduler {
    /// Configured per-step capacity budget.
    pub fn budget(&self) -> (res: Budget)
        ensures
            res == self.spec_budget(),
    {
        self.budget
    }

    /// Number of groups managed by this scheduler.
    pub fn groups(&self) -> (res: u32)
        requires
            self.inv(),
        ensures
            res as int == self.spec_running().len(),
    {
        self.running.len() as u32
    }

    /// Whether `group` has capacity to accept another batch (`running[group] < queue_depth`).
    pub fn is_group_free(&self, group: GroupId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_group_free(group),
    {
        let idx = group as usize;
        idx < self.running.len() && self.running[idx] < self.budget.queue_depth
    }

    /// Number of batches currently in flight on `group` (`0` if `group` is out of range).
    pub fn group_in_flight(&self, group: GroupId) -> (res: u32)
        requires
            self.inv(),
        ensures
            (group as int) < self.spec_running().len() ==> res == self.spec_running()[group as int],
            (group as int) >= self.spec_running().len() ==> res == 0,
    {
        let idx = group as usize;
        if idx < self.running.len() {
            self.running[idx]
        } else {
            0
        }
    }

    /// Number of steps currently in flight for `request` (`0` if absent or idle).
    pub fn request_in_flight(&self, request: RequestId) -> (res: u32)
        requires
            self.inv(),
        ensures
            self.spec_requests_map().dom().contains(request) ==> res == self.spec_requests_map()[request].2,
            !self.spec_requests_map().dom().contains(request) ==> res == 0,
    {
        match self.search_request(request) {
            Ok(idx) => self.requests[idx].1.in_flight,
            Err(_) => 0,
        }
    }

    /// How many inputs answered a question the scheduler did not put, or reported the end of a
    /// batch that was not the oldest in flight on its group. Each changed nothing.
    pub fn refusals(&self) -> (res: u64)
        ensures
            res == self.spec_refused(),
    {
        self.refused
    }

    /// The time of the last tick.
    pub fn now(&self) -> (res: u64)
        ensures
            res == self.spec_now(),
    {
        self.now
    }

    /// The outputs queued and not yet taken.
    pub(crate) fn queued(&self) -> (res: usize)
        requires
            self.inv(),
        ensures
            res as nat == self.spec_outputs().len(),
    {
        self.outputs.len()
    }

    /// The step the next question names: `u64::MAX` once every step number is spent.
    pub(crate) fn question(&self) -> (res: u64)
        ensures
            res == self.spec_question(),
    {
        self.step
    }

    /// Whether the end of the batch launched at `step` on `group` is the end of the oldest batch
    /// in flight there, the only end [`Input::Finished`] takes.
    pub(crate) fn finishes_oldest(&self, step: u64, group: GroupId) -> (res: bool)
        ensures
            res == self.spec_finishes_oldest(step, group),
    {
        let g = group as usize;
        g < self.group_steps.len() && self.group_steps[g].len() > 0 && self.group_steps[g][0] == step
    }

    /// The step of the oldest batch in flight on `group`, the one [`Input::Finished`] takes next;
    /// `None` when nothing runs there.
    pub(crate) fn oldest_step(&self, group: GroupId) -> (res: Option<u64>)
        ensures
            match res {
                Some(step) => self.spec_finishes_oldest(step, group),
                None => !((group as int) < self.spec_group_steps().len()
                    && self.spec_group_steps()[group as int]@.len() > 0),
            },
    {
        let g = group as usize;
        if g < self.group_steps.len() && self.group_steps[g].len() > 0 {
            Some(self.group_steps[g][0])
        } else {
            None
        }
    }

    /// The requests of the oldest batch in flight on `group` that still run (`Input::Dropped`
    /// takes a request out of every batch in flight); empty when nothing runs there.
    pub(crate) fn oldest_batch(&self, group: GroupId) -> (res: Vec<RequestId>)
        requires
            self.inv(),
        ensures
            (group as int) < self.spec_group_steps().len()
                && self.spec_group_steps()[group as int]@.len() > 0
                ==> (group as int) < self.spec_group_batches().len()
                    && self.spec_group_batches()[group as int]@.len() > 0,
            (group as int) < self.spec_group_batches().len()
                && self.spec_group_batches()[group as int]@.len() > 0
                ==> res@ == self.spec_group_batches()[group as int]@[0]@,
    {
        proof {
            // A group's batches and their steps are counted alike (`running`).
            if (group as int) < self.group_steps@.len() {
                assert(self.group_batches@[group as int]@.len() == self.running@[group as int] as nat);
                assert(self.group_steps@[group as int]@.len() == self.running@[group as int] as nat);
            }
        }
        let g = group as usize;
        if g < self.group_batches.len() && self.group_batches[g].len() > 0 {
            let batch = &self.group_batches[g][0];
            let mut out: Vec<RequestId> = Vec::with_capacity(batch.len());
            let mut i: usize = 0;
            while i < batch.len()
                invariant
                    i <= batch@.len(),
                    out@ == batch@.subrange(0, i as int),
                decreases batch@.len() - i,
            {
                out.push(batch[i]);
                i += 1;
                proof {
                    assert(out@ =~= batch@.subrange(0, i as int));
                }
            }
            proof {
                assert(out@ =~= batch@);
            }
            out
        } else {
            Vec::new()
        }
    }

    /// The group the steps in flight of `request` run on, if the scheduler holds it; a request
    /// with steps in flight on a group has at least one.
    pub(crate) fn scheduled_group(&self, request: RequestId) -> (res: Option<Option<GroupId>>)
        requires
            self.inv(),
        ensures
            match res {
                Some(g) => {
                    &&& self.spec_requests_map().dom().contains(request)
                    &&& self.spec_requests_map()[request].1 == g
                    &&& g is Some ==> self.spec_requests_map()[request].2 >= 1
                },
                None => !self.spec_requests_map().dom().contains(request),
            },
    {
        match self.search_request(request) {
            Ok(idx) => {
                proof {
                    // The invariant at the request's row: a group of steps in flight has one.
                    assert(self.requests@[idx as int].0 == request);
                }
                Some(self.requests[idx].1.group)
            },
            Err(_) => None,
        }
    }

    /// Whether `batches` has the form an answer of the step's decision has
    /// ([`Self::spec_batches_formed`]): what the decision's brand gives a schedule's answer, checked
    /// for an answer held across inputs, whose candidates may since have changed.
    pub(crate) fn formed(&self, batches: &Vec<Batch>) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> self.spec_batches_formed(batches@),
    {
        let n = batches.len();
        let mut bi: usize = 0;
        while bi < n
            invariant
                self.inv(),
                bi <= n,
                n == batches@.len(),
                forall|i: int| 0 <= i < bi ==> self.spec_group_free(#[trigger] batches@[i].group),
                forall|i: int, j: int| 0 <= i < bi && 0 <= j < n && i != j ==>
                    #[trigger] batches@[i].group != #[trigger] batches@[j].group,
                forall|i: int, wi: int| 0 <= i < bi && 0 <= wi < batches@[i].work@.len() ==> {
                    let w = #[trigger] batches@[i].work@[wi];
                    &&& self.spec_requests_map().dom().contains(w.request)
                    &&& self.spec_requests_map()[w.request].2 < self.spec_budget().call_window
                    &&& w.tokens >= 1
                },
                forall|i: int, wi: int, j: int, wj: int|
                    0 <= i < bi && 0 <= wi < batches@[i].work@.len()
                    && 0 <= j < n && 0 <= wj < batches@[j].work@.len() && (i != j || wi != wj) ==>
                        #[trigger] batches@[i].work@[wi].request != #[trigger] batches@[j].work@[wj].request,
            decreases n - bi,
        {
            let group = batches[bi].group;
            if !self.is_group_free(group) {
                return false;
            }
            let mut bj: usize = 0;
            while bj < n
                invariant
                    bj <= n,
                    n == batches@.len(),
                    group == batches@[bi as int].group,
                    forall|j: int| 0 <= j < bj && j != bi ==> batches@[j].group != group,
                decreases n - bj,
            {
                if bj != bi && batches[bj].group == group {
                    return false;
                }
                bj += 1;
            }

            let work = &batches[bi].work;
            let m = work.len();
            let mut wi: usize = 0;
            while wi < m
                invariant
                    self.inv(),
                    wi <= m,
                    bi < n,
                    n == batches@.len(),
                    *work == batches@[bi as int].work,
                    m == work@.len(),
                    forall|k: int| 0 <= k < wi ==> {
                        let w = #[trigger] work@[k];
                        &&& self.spec_requests_map().dom().contains(w.request)
                        &&& self.spec_requests_map()[w.request].2 < self.spec_budget().call_window
                        &&& w.tokens >= 1
                    },
                    forall|k: int, j: int, wj: int|
                        0 <= k < wi && 0 <= j < n && 0 <= wj < batches@[j].work@.len()
                        && (bi as int != j || k != wj) ==>
                            #[trigger] work@[k].request != #[trigger] batches@[j].work@[wj].request,
                decreases m - wi,
            {
                let request = work[wi].request;
                if work[wi].tokens == 0 || self.pending(request).is_none()
                    || self.request_in_flight(request) >= self.budget.call_window
                {
                    return false;
                }

                // No other piece of work of the answer names the request.
                let mut bj: usize = 0;
                while bj < n
                    invariant
                        bj <= n,
                        bi < n,
                        wi < m,
                        n == batches@.len(),
                        *work == batches@[bi as int].work,
                        m == work@.len(),
                        request == work@[wi as int].request,
                        forall|j: int, wj: int| 0 <= j < bj && 0 <= wj < batches@[j].work@.len()
                            && (bi as int != j || wi as int != wj) ==>
                                #[trigger] batches@[j].work@[wj].request != request,
                    decreases n - bj,
                {
                    let other = &batches[bj].work;
                    let mut wj: usize = 0;
                    while wj < other.len()
                        invariant
                            bj < n,
                            wi < m,
                            n == batches@.len(),
                            *other == batches@[bj as int].work,
                            *work == batches@[bi as int].work,
                            m == work@.len(),
                            request == work@[wi as int].request,
                            forall|j: int, wj2: int| 0 <= j < bj && 0 <= wj2 < batches@[j].work@.len()
                                && (bi as int != j || wi as int != wj2) ==>
                                    #[trigger] batches@[j].work@[wj2].request != request,
                            forall|wj2: int| 0 <= wj2 < wj && (bi != bj || wi as int != wj2) ==>
                                #[trigger] other@[wj2].request != request,
                        decreases other@.len() - wj,
                    {
                        if (bj != bi || wj != wi) && other[wj].request == request {
                            return false;
                        }
                        wj += 1;
                    }
                    bj += 1;
                }
                wi += 1;
            }
            bi += 1;
        }
        true
    }

    /// Binary search over sorted `self.requests` returning either `Ok(idx)` where
    /// `requests[idx].0 == id` or `Err(pos)` where `id` should be inserted to preserve sortedness.
    pub(super) fn search_request(&self, id: RequestId) -> (res: Result<usize, usize>)
        requires
            reqs_sorted(self.requests@),
        ensures
            match res {
                Ok(idx) => {
                    &&& idx < self.requests@.len()
                    &&& self.requests@[idx as int].0 == id
                    &&& self.spec_requests_map().dom().contains(id)
                    &&& self.spec_req_map()[id] == self.requests@[idx as int].1
                }
                Err(pos) => {
                    &&& pos <= self.requests@.len()
                    &&& forall|i: int| 0 <= i < pos ==> self.requests@[i].0 < id
                    &&& forall|i: int| pos <= i < self.requests@.len() ==> id < self.requests@[i].0
                    &&& !self.spec_requests_map().dom().contains(id)
                }
            }
    {
        let mut lo: usize = 0;
        let mut hi: usize = self.requests.len();
        while lo < hi
            invariant
                lo <= hi <= self.requests@.len(),
                reqs_sorted(self.requests@),
                forall|i: int| 0 <= i < lo ==> self.requests@[i].0 < id,
                forall|i: int| hi <= i < self.requests@.len() ==> id < self.requests@[i].0,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let key = self.requests[mid].0;
            if key < id {
                lo = mid + 1;
            } else if key > id {
                hi = mid;
            } else {
                proof {
                    lemma_reqs_map_at(self.requests@, mid as int);
                }
                return Ok(mid);
            }
        }
        proof {
            assert forall|i: int| 0 <= i < self.requests@.len() implies self.requests@[i].0 != id by {
                if i < lo {
                    assert(self.requests@[i].0 < id);
                } else {
                    assert(id < self.requests@[i].0);
                }
            };
            lemma_reqs_map_absent(self.requests@, id);
        }
        Err(lo)
    }

    /// O(1) hinted lookup with O(log N) binary-search fallback.
    pub(super) fn find_request_hint(&self, id: RequestId, hint: usize) -> (res: Option<usize>)
        requires
            reqs_sorted(self.requests@),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.requests@.len()
                    &&& self.requests@[idx as int].0 == id
                    &&& self.spec_requests_map().dom().contains(id)
                    &&& self.spec_req_map()[id] == self.requests@[idx as int].1
                }
                None => !self.spec_requests_map().dom().contains(id),
            }
    {
        if hint < self.requests.len() && self.requests[hint].0 == id {
            proof {
                lemma_reqs_map_at(self.requests@, hint as int);
            }
            return Some(hint);
        }
        match self.search_request(id) {
            Ok(idx) => Some(idx),
            Err(_) => None,
        }
    }

    /// Remaining pending tokens for `request`, if present.
    pub fn pending(&self, request: RequestId) -> (res: Option<u32>)
        requires
            self.inv(),
        ensures
            match res {
                Some(p) => self.spec_requests_map().dom().contains(request)
                    && self.spec_requests_map()[request].0 == p,
                None => !self.spec_requests_map().dom().contains(request),
            }
    {
        match self.search_request(request) {
            Ok(idx) => Some(self.requests[idx].1.pending),
            Err(_) => None,
        }
    }

    /// Whether a step of a request whose steps in flight run on `group` (`None`: no step in
    /// flight) has a group with room.
    pub(super) fn has_room(&self, group: Option<GroupId>) -> (res: bool)
        ensures
            res <==> match group {
                None => self.spec_any_group_free(),
                Some(g) => self.spec_group_free(g),
            },
    {
        match group {
            None => self.has_free_group(),
            Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
        }
    }

    /// Whether a request is ready for a step: what a schedule's view states as its demand.
    pub fn is_ready(&self, request: RequestId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_ready(request),
    {
        match self.search_request(request) {
            Ok(idx) => {
                let r = &self.requests[idx].1;
                r.pending > 0 && r.in_flight < self.budget.call_window && self.has_room(r.group)
            }
            Err(_) => false,
        }
    }

    // NAME-PENDING: `Scheduler::candidates`.
    /// The candidates of the step's decision, each ascending: the ready requests (stated positions
    /// waiting, a step to spare in their window, room on the group their next step may run on)
    /// and the groups with room for a batch. Which of them compute, and how much, is the
    /// schedule's answer ([`Scheduler::decide`]).
    pub fn candidates(&self) -> (res: (Vec<RequestId>, Vec<GroupId>))
        requires
            self.inv(),
        ensures
            forall|i: int| 0 <= i < res.0@.len() ==> self.spec_ready(#[trigger] res.0@[i]),
            forall|i: int, j: int| 0 <= i < j < res.0@.len() ==> res.0@[i] < res.0@[j],
            forall|i: int| 0 <= i < res.1@.len() ==> self.spec_group_free(#[trigger] res.1@[i]),
            forall|i: int, j: int| 0 <= i < j < res.1@.len() ==> res.1@[i] < res.1@[j],
    {
        let free = self.has_free_group();
        let n = self.requests.len();
        let mut requests: Vec<RequestId> = Vec::new();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                i <= n,
                n == self.requests@.len(),
                free <==> self.spec_any_group_free(),
                forall|k: int| 0 <= k < requests@.len() ==> self.spec_ready(#[trigger] requests@[k]),
                forall|k: int, l: int| 0 <= k < l < requests@.len() ==> requests@[k] < requests@[l],
                forall|k: int| 0 <= k < requests@.len() ==>
                    exists|m: int| 0 <= m < i && self.requests@[m].0 == #[trigger] requests@[k],
            decreases n - i,
        {
            proof {
                lemma_reqs_map_at(self.requests@, i as int);
            }
            let id = self.requests[i].0;
            let r = &self.requests[i].1;
            let room = match r.group {
                None => free,
                Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
            };
            if r.pending > 0 && r.in_flight < self.budget.call_window && room {
                proof {
                    assert(self.spec_ready(id));
                    assert forall|k: int| 0 <= k < requests@.len() implies requests@[k] < id by {
                        let m = choose|m: int| 0 <= m < i && self.requests@[m].0 == requests@[k];
                        assert(self.requests@[m].0 < self.requests@[i as int].0);
                    };
                }
                requests.push(id);
                proof {
                    assert forall|k: int| 0 <= k < requests@.len() implies
                        exists|m: int| 0 <= m < i + 1 && self.requests@[m].0 == #[trigger] requests@[k]
                    by {
                        if k == requests@.len() - 1 {
                            assert(self.requests@[i as int].0 == requests@[k]);
                        } else {
                            let m = choose|m: int| 0 <= m < i && self.requests@[m].0 == requests@[k];
                            assert(self.requests@[m].0 == requests@[k]);
                        }
                    };
                }
            }
            i += 1;
        }

        let mut groups: Vec<GroupId> = Vec::new();
        let mut g: usize = 0;
        while g < self.running.len()
            invariant
                self.inv(),
                g <= self.running@.len(),
                self.running@.len() <= u32::MAX as int,
                forall|k: int| 0 <= k < groups@.len() ==> self.spec_group_free(#[trigger] groups@[k]),
                forall|k: int, l: int| 0 <= k < l < groups@.len() ==> groups@[k] < groups@[l],
                forall|k: int| 0 <= k < groups@.len() ==> (#[trigger] groups@[k] as int) < g,
            decreases self.running@.len() - g,
        {
            if self.running[g] < self.budget.queue_depth {
                groups.push(g as GroupId);
            }
            g += 1;
        }

        (requests, groups)
    }
}

} // verus!

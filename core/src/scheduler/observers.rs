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
        match self.record(request) {
            Some(r) => r.in_flight,
            None => 0,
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
        requires
            self.inv(),
        ensures
            res == self.spec_finishes_oldest(step, group),
    {
        let g = group as usize;
        if g < self.group_steps.len() {
            proof {
                assert(self.running@[g as int] <= self.budget.queue_depth);
            }
            match self.group_steps[g].peek_front() {
                Some(front) => *front == step,
                None => false,
            }
        } else {
            false
        }
    }

    /// The step of the oldest batch in flight on `group`, the one [`Input::Finished`] takes next;
    /// `None` when nothing runs there.
    pub(crate) fn oldest_step(&self, group: GroupId) -> (res: Option<u64>)
        requires
            self.inv(),
        ensures
            match res {
                Some(step) => self.spec_finishes_oldest(step, group),
                None => !((group as int) < self.spec_group_steps().len()
                    && self.spec_group_steps()[group as int]@.len() > 0),
            },
    {
        let g = group as usize;
        if g < self.group_steps.len() {
            proof {
                assert(self.running@[g as int] <= self.budget.queue_depth);
            }
            match self.group_steps[g].peek_front() {
                Some(front) => Some(*front),
                None => None,
            }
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
        if g < self.group_batches.len() {
            match self.group_batches[g].peek_front() {
                Some(batch) => copy_vec(batch),
                None => Vec::new(),
            }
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
        match self.record(request) {
            Some(r) => Some(r.group),
            None => None,
        }
    }

    /// Whether `batches` has the form an answer of the step's decision has
    /// ([`Self::spec_batches_formed`]): what the decision's brand gives a schedule's answer, checked
    /// for an answer held across inputs, whose candidates may since have changed.
    ///
    /// One pass over the answer's work: the groups seen so far are marked by id and the requests by
    /// their index in the table in a packed `u64` bitset, so a group or a request named twice is
    /// caught where it is named again. Linear in the answer's work.
    pub(crate) fn formed(&self, batches: &Vec<Batch>) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> self.spec_batches_formed(batches@),
    {
        let mut seen_groups = IndexSet::new(self.running.len());
        let mut seen_requests = IndexSet::new(self.requests.len());
        proof {
            self.requests.lemma_wf_facts();
        }
        let n = batches.len();
        let mut bi: usize = 0;
        while bi < n
            invariant
                self.inv(),
                bi <= n,
                n == batches@.len(),
                seen_groups.wf(),
                seen_groups.len_spec() == self.running@.len(),
                seen_requests.wf(),
                seen_requests.len_spec() == self.requests.keys_spec().len(),
                forall|a: int, b: int|
                    0 <= a < self.requests.keys_spec().len() && 0 <= b < self.requests.keys_spec().len()
                    && a != b ==> self.requests.keys_spec()[a] != self.requests.keys_spec()[b],
                forall|i: int| 0 <= i < bi ==> {
                    &&& self.spec_group_free(#[trigger] batches@[i].group)
                    &&& seen_groups.has(batches@[i].group as int)
                },
                forall|i: int, j: int| 0 <= i < bi && 0 <= j < bi && i != j ==>
                    #[trigger] batches@[i].group != #[trigger] batches@[j].group,
                spec_work_seen(*self, batches@, bi as int, 0, seen_requests),
            decreases n - bi,
        {
            let group = batches[bi].group;
            if !self.is_group_free(group) {
                return false;
            }
            let ghost groups_before = seen_groups;
            if !seen_groups.insert(group as usize) {
                return false;
            }
            proof {
                // A group seen before is marked: this one is named by no earlier batch.
                assert forall|i: int| 0 <= i < bi implies batches@[i].group != group by {
                    assert(groups_before.has(batches@[i].group as int));
                };
            }

            let work = &batches[bi].work;
            let m = work.len();
            let mut wi: usize = 0;
            while wi < m
                invariant
                    self.inv(),
                    bi < n,
                    n == batches@.len(),
                    wi <= m,
                    *work == batches@[bi as int].work,
                    m == work@.len(),
                    seen_requests.wf(),
                    seen_requests.len_spec() == self.requests.keys_spec().len(),
                    forall|a: int, b: int|
                        0 <= a < self.requests.keys_spec().len() && 0 <= b < self.requests.keys_spec().len()
                        && a != b ==> self.requests.keys_spec()[a] != self.requests.keys_spec()[b],
                    spec_work_seen(*self, batches@, bi as int, wi as int, seen_requests),
                decreases m - wi,
            {
                let request = work[wi].request;
                let idx = match self.index_of(request) {
                    Some(idx) => idx,
                    None => {
                        return false;
                    },
                };
                let in_flight = self.requests.val_at(idx).in_flight;
                if work[wi].tokens == 0 || in_flight >= self.budget.call_window {
                    return false;
                }
                let ghost requests_before = seen_requests;
                if !seen_requests.insert(idx) {
                    return false;
                }
                proof {
                    lemma_work_seen_step(*self, batches@, bi as int, wi as int, requests_before, seen_requests, idx as int);
                }
                wi += 1;
            }
            proof {
                assert forall|i: int, w: int|
                    spec_before(batches@, i, w, bi + 1, 0) == spec_before(batches@, i, w, bi as int, m as int)
                by {};
            }
            bi += 1;
        }
        true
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
        match self.record(request) {
            Some(r) => Some(r.pending),
            None => None,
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
        match self.record(request) {
            Some(r) => r.pending > 0 && r.in_flight < self.budget.call_window && self.has_room(r.group),
            None => false,
        }
    }

    /// The candidates of the step's decision: the ready requests (stated positions waiting, a step
    /// to spare in their window, room on the group their next step may run on), each once, in the
    /// table's order, and the groups with room for a batch, ascending. [`Scheduler::runnable`]
    /// lends them in id order.
    pub(super) fn candidates(&self) -> (res: (Vec<RequestId>, Vec<GroupId>))
        requires
            self.inv(),
        ensures
            forall|i: int| 0 <= i < res.0@.len() ==> self.spec_ready(#[trigger] res.0@[i]),
            forall|i: int, j: int| 0 <= i < res.0@.len() && 0 <= j < res.0@.len() && i != j ==>
                res.0@[i] != res.0@[j],
            forall|i: int| 0 <= i < res.1@.len() ==> self.spec_group_free(#[trigger] res.1@[i]),
            forall|i: int, j: int| 0 <= i < j < res.1@.len() ==> res.1@[i] < res.1@[j],
    {
        let free = self.has_free_group();
        let n = self.requests.len();
        let mut requests: Vec<RequestId> = Vec::with_capacity(n);
        // The table index each lent request was read at, ascending: distinct indices hold
        // distinct requests.
        let ghost mut at: Seq<int> = Seq::empty();
        proof {
            self.requests.lemma_wf_facts();
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                i <= n,
                n == self.requests.keys_spec().len(),
                free <==> self.spec_any_group_free(),
                at.len() == requests@.len(),
                forall|k: int| 0 <= k < requests@.len() ==> self.spec_ready(#[trigger] requests@[k]),
                forall|k: int| 0 <= k < at.len() ==>
                    0 <= #[trigger] at[k] < i && requests@[k] == self.requests.keys_spec()[at[k]],
                forall|k: int, l: int| 0 <= k < l < at.len() ==> at[k] < at[l],
            decreases n - i,
        {
            let id = *self.requests.key_at(i);
            let r = *self.requests.val_at(i);
            proof {
                self.lemma_record_at(i as int);
            }
            let room = match r.group {
                None => free,
                Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
            };
            if r.pending > 0 && r.in_flight < self.budget.call_window && room {
                requests.push(id);
                proof {
                    at = at.push(i as int);
                }
            }
            i += 1;
        }
        proof {
            assert forall|k: int, l: int| 0 <= k < requests@.len() && 0 <= l < requests@.len() && k != l implies
                requests@[k] != requests@[l]
            by {
                if k < l {
                    assert(at[k] < at[l]);
                } else {
                    assert(at[l] < at[k]);
                }
            };
        }

        let mut groups: Vec<GroupId> = Vec::with_capacity(self.running.len());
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

    /// The candidates of the step's decision, each strictly ascending: the ready requests (stated
    /// positions waiting, a step to spare in their window, room on the group their next step may
    /// run on) and the groups with room for a batch. Which of them compute, and how much, is the
    /// schedule's answer ([`Scheduler::dispatch`]).
    pub fn runnable(&self) -> (res: (Vec<RequestId>, Vec<GroupId>))
        requires
            self.inv(),
        ensures
            forall|i: int| 0 <= i < res.0@.len() ==> self.spec_ready(#[trigger] res.0@[i]),
            forall|i: int, j: int| 0 <= i < j < res.0@.len() ==> res.0@[i].0 < res.0@[j].0,
            forall|i: int| 0 <= i < res.1@.len() ==> self.spec_group_free(#[trigger] res.1@[i]),
            forall|i: int, j: int| 0 <= i < j < res.1@.len() ==> res.1@[i] < res.1@[j],
    {
        let (requests, groups) = self.candidates();
        let sorted = sort_distinct_requests(requests);
        proof {
            assert forall|i: int| 0 <= i < sorted@.len() implies self.spec_ready(#[trigger] sorted@[i]) by {
                assert(sorted@.to_set().contains(sorted@[i]));
                assert(requests@.to_set().contains(sorted@[i]));
                let k = choose|k: int| 0 <= k < requests@.len() && requests@[k] == sorted@[i];
                assert(self.spec_ready(requests@[k]));
            };
        }
        (sorted, groups)
    }
}

/// Verified O(n log n) merge sort for distinct [`RequestId`] slices, preserving set membership
/// and proving strict ascending order.
fn sort_distinct_requests(requests: Vec<RequestId>) -> (res: Vec<RequestId>)
    requires
        forall|i: int, j: int|
            0 <= i < requests@.len() && 0 <= j < requests@.len() && i != j ==> requests@[i] != requests@[j],
    ensures
        res@.len() == requests@.len(),
        res@.to_set() =~= requests@.to_set(),
        forall|i: int, j: int| 0 <= i < j < res@.len() ==> res@[i].0 < res@[j].0,
    decreases requests@.len(),
{
    let n = requests.len();
    if n <= 1 {
        return requests;
    }
    let mid = n / 2;
    let mut left: Vec<RequestId> = Vec::with_capacity(mid);
    let mut right: Vec<RequestId> = Vec::with_capacity(n - mid);
    let mut i: usize = 0;
    while i < mid
        invariant
            i <= mid,
            mid < n,
            n == requests@.len(),
            left@.len() == i,
            forall|k: int| 0 <= k < i ==> left@[k] == requests@[k],
        decreases mid - i,
    {
        left.push(requests[i]);
        i += 1;
    }
    while i < n
        invariant
            mid <= i <= n,
            n == requests@.len(),
            right@.len() == i - mid,
            forall|k: int| 0 <= k < right@.len() ==> right@[k] == requests@[mid as int + k],
        decreases n - i,
    {
        right.push(requests[i]);
        i += 1;
    }
    proof {
        assert forall|a: int, b: int|
            0 <= a < left@.len() && 0 <= b < left@.len() && a != b implies left@[a] != left@[b]
        by {
            assert(left@[a] == requests@[a]);
            assert(left@[b] == requests@[b]);
        };
        assert forall|a: int, b: int|
            0 <= a < right@.len() && 0 <= b < right@.len() && a != b implies right@[a] != right@[b]
        by {
            assert(right@[a] == requests@[mid as int + a]);
            assert(right@[b] == requests@[mid as int + b]);
        };
    }
    let sl = sort_distinct_requests(left);
    let sr = sort_distinct_requests(right);
    proof {
        assert forall|a: int, b: int| 0 <= a < sl@.len() && 0 <= b < sr@.len() implies sl@[a] != sr@[b] by {
            assert(sl@.to_set().contains(sl@[a]));
            assert(left@.to_set().contains(sl@[a]));
            let la = choose|k: int| 0 <= k < left@.len() && left@[k] == sl@[a];
            assert(sr@.to_set().contains(sr@[b]));
            assert(right@.to_set().contains(sr@[b]));
            let rb = choose|k: int| 0 <= k < right@.len() && right@[k] == sr@[b];
            assert(requests@[la] == sl@[a]);
            assert(requests@[mid as int + rb] == sr@[b]);
            assert(la != mid as int + rb);
        };
    }
    let merged = merge_disjoint_sorted(sl, sr);
    proof {
        assert(merged@.to_set() =~= requests@.to_set()) by {
            assert forall|x: RequestId| merged@.to_set().contains(x) <==> requests@.to_set().contains(x) by {
                if merged@.to_set().contains(x) {
                    if sl@.to_set().contains(x) {
                        assert(left@.to_set().contains(x));
                        let k = choose|k: int| 0 <= k < left@.len() && left@[k] == x;
                        assert(requests@[k] == x);
                    } else {
                        assert(sr@.to_set().contains(x));
                        assert(right@.to_set().contains(x));
                        let k = choose|k: int| 0 <= k < right@.len() && right@[k] == x;
                        assert(requests@[mid as int + k] == x);
                    }
                }
                if requests@.to_set().contains(x) {
                    let k = choose|k: int| 0 <= k < requests@.len() && requests@[k] == x;
                    if k < mid as int {
                        assert(left@[k] == x);
                        assert(left@.to_set().contains(x));
                        assert(sl@.to_set().contains(x));
                    } else {
                        assert(right@[k - mid as int] == x);
                        assert(right@.to_set().contains(x));
                        assert(sr@.to_set().contains(x));
                    }
                }
            };
        };
    }
    merged
}

/// Merges two disjoint strictly-ascending [`RequestId`] vectors into one strictly-ascending vector.
fn merge_disjoint_sorted(a: Vec<RequestId>, b: Vec<RequestId>) -> (res: Vec<RequestId>)
    requires
        a@.len() + b@.len() <= usize::MAX,
        forall|i: int, j: int| 0 <= i < j < a@.len() ==> a@[i].0 < a@[j].0,
        forall|i: int, j: int| 0 <= i < j < b@.len() ==> b@[i].0 < b@[j].0,
        forall|i: int, j: int| 0 <= i < a@.len() && 0 <= j < b@.len() ==> a@[i] != b@[j],
    ensures
        res@.len() == a@.len() + b@.len(),
        res@.to_set() =~= a@.to_set().union(b@.to_set()),
        forall|i: int, j: int| 0 <= i < j < res@.len() ==> res@[i].0 < res@[j].0,
{
    let na = a.len();
    let nb = b.len();
    let mut out: Vec<RequestId> = Vec::with_capacity(na + nb);
    let mut ia: usize = 0;
    let mut ib: usize = 0;
    while ia < na || ib < nb
        invariant
            ia <= na,
            ib <= nb,
            na == a@.len(),
            nb == b@.len(),
            out@.len() == ia + ib,
            forall|i: int, j: int| 0 <= i < j < a@.len() ==> a@[i].0 < a@[j].0,
            forall|i: int, j: int| 0 <= i < j < b@.len() ==> b@[i].0 < b@[j].0,
            forall|i: int, j: int| 0 <= i < a@.len() && 0 <= j < b@.len() ==> a@[i] != b@[j],
            forall|i: int, j: int| 0 <= i < j < out@.len() ==> out@[i].0 < out@[j].0,
            forall|k: int, r: int| 0 <= k < out@.len() && ia <= r < na ==> out@[k].0 < a@[r].0,
            forall|k: int, r: int| 0 <= k < out@.len() && ib <= r < nb ==> out@[k].0 < b@[r].0,
            out@.to_set() =~= a@.subrange(0, ia as int).to_set().union(b@.subrange(0, ib as int).to_set()),
        decreases (na - ia) + (nb - ib),
    {
        let take_a = if ia < na && ib < nb {
            a[ia].0 < b[ib].0
        } else {
            ia < na
        };
        let ghost pre_out = out@;
        if take_a {
            let x = a[ia];
            out.push(x);
            ia += 1;
            proof {
                assert(a@.subrange(0, ia as int) =~= a@.subrange(0, (ia - 1) as int).push(x));
                assert(out@.to_set() =~= a@.subrange(0, ia as int).to_set().union(b@.subrange(0, ib as int).to_set())) by {
                    assert forall|v: RequestId| out@.to_set().contains(v) <==>
                        (a@.subrange(0, ia as int).to_set().contains(v) || b@.subrange(0, ib as int).to_set().contains(v))
                    by {
                        if v == x {
                            assert(out@[out@.len() - 1] == x);
                            assert(a@.subrange(0, ia as int)[(ia - 1) as int] == x);
                        } else {
                            assert(out@.to_set().contains(v) <==> pre_out.to_set().contains(v)) by {
                                if out@.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < out@.len() && out@[k] == v;
                                    assert(k < pre_out.len());
                                    assert(pre_out[k] == v);
                                }
                                if pre_out.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < pre_out.len() && pre_out[k] == v;
                                    assert(out@[k] == v);
                                }
                            };
                            assert(a@.subrange(0, ia as int).to_set().contains(v) <==> a@.subrange(0, (ia - 1) as int).to_set().contains(v)) by {
                                let sub_new = a@.subrange(0, ia as int);
                                let sub_old = a@.subrange(0, (ia - 1) as int);
                                if sub_new.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < sub_new.len() && sub_new[k] == v;
                                    assert(k < sub_old.len());
                                    assert(sub_old[k] == v);
                                }
                                if sub_old.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < sub_old.len() && sub_old[k] == v;
                                    assert(sub_new[k] == v);
                                }
                            };
                        }
                    };
                };
            }
        } else {
            let x = b[ib];
            out.push(x);
            ib += 1;
            proof {
                assert(b@.subrange(0, ib as int) =~= b@.subrange(0, (ib - 1) as int).push(x));
                assert(out@.to_set() =~= a@.subrange(0, ia as int).to_set().union(b@.subrange(0, ib as int).to_set())) by {
                    assert forall|v: RequestId| out@.to_set().contains(v) <==>
                        (a@.subrange(0, ia as int).to_set().contains(v) || b@.subrange(0, ib as int).to_set().contains(v))
                    by {
                        if v == x {
                            assert(out@[out@.len() - 1] == x);
                            assert(b@.subrange(0, ib as int)[(ib - 1) as int] == x);
                        } else {
                            assert(out@.to_set().contains(v) <==> pre_out.to_set().contains(v)) by {
                                if out@.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < out@.len() && out@[k] == v;
                                    assert(k < pre_out.len());
                                    assert(pre_out[k] == v);
                                }
                                if pre_out.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < pre_out.len() && pre_out[k] == v;
                                    assert(out@[k] == v);
                                }
                            };
                            assert(b@.subrange(0, ib as int).to_set().contains(v) <==> b@.subrange(0, (ib - 1) as int).to_set().contains(v)) by {
                                let sub_new = b@.subrange(0, ib as int);
                                let sub_old = b@.subrange(0, (ib - 1) as int);
                                if sub_new.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < sub_new.len() && sub_new[k] == v;
                                    assert(k < sub_old.len());
                                    assert(sub_old[k] == v);
                                }
                                if sub_old.to_set().contains(v) {
                                    let k = choose|k: int| 0 <= k < sub_old.len() && sub_old[k] == v;
                                    assert(sub_new[k] == v);
                                }
                            };
                        }
                    };
                };
            }
        }
    }
    proof {
        assert(a@.subrange(0, na as int) =~= a@);
        assert(b@.subrange(0, nb as int) =~= b@);
    }
    out
}

/// Whether piece `w` of batch `i` comes before piece `wn` of batch `bn` in the answer's order.
spec fn spec_before(batches: Seq<Batch>, i: int, w: int, bn: int, wn: int) -> bool {
    &&& 0 <= i
    &&& 0 <= w
    &&& (i < bn && w < batches[i].work@.len()) || (i == bn && w < wn)
}

/// What [`Scheduler::formed`] knows of the work before piece `wn` of batch `bn`: each piece names a
/// held request with a step to spare and computes a token, the request's table index is marked
/// in `seen`, and no two pieces name the same request.
spec fn spec_work_seen(s: Scheduler, batches: Seq<Batch>, bn: int, wn: int, seen: IndexSet) -> bool {
    &&& forall|i: int, w: int| spec_before(batches, i, w, bn, wn) ==> {
        let x = #[trigger] batches[i].work@[w];
        &&& s.spec_requests_map().dom().contains(x.request)
        &&& s.spec_requests_map()[x.request].2 < s.spec_budget().call_window
        &&& x.tokens >= 1
        &&& forall|k: int| 0 <= k < s.requests.keys_spec().len() && s.requests.keys_spec()[k] == x.request
            ==> #[trigger] seen.has(k)
    }
    &&& forall|i: int, w: int, j: int, v: int|
        spec_before(batches, i, w, bn, wn) && spec_before(batches, j, v, bn, wn) && (i != j || w != v) ==>
            #[trigger] batches[i].work@[w].request != #[trigger] batches[j].work@[v].request
}

/// Marking the table index `idx` of the request of piece `wn` of batch `bn`, unmarked before,
/// extends what [`Scheduler::formed`] knows by that piece.
proof fn lemma_work_seen_step(s: Scheduler, batches: Seq<Batch>, bn: int, wn: int, before: IndexSet, after: IndexSet, idx: int)
    requires
        s.inv(),
        0 <= bn < batches.len(),
        0 <= wn < batches[bn].work@.len(),
        spec_work_seen(s, batches, bn, wn, before),
        before.wf(),
        before.len_spec() == s.requests.keys_spec().len(),
        0 <= idx < s.requests.keys_spec().len(),
        s.requests.keys_spec()[idx] == batches[bn].work@[wn].request,
        s.spec_req_map().dom().contains(batches[bn].work@[wn].request),
        s.spec_req_map()[batches[bn].work@[wn].request].in_flight < s.budget.call_window,
        batches[bn].work@[wn].tokens >= 1,
        forall|a: int, b: int|
            0 <= a < s.requests.keys_spec().len() && 0 <= b < s.requests.keys_spec().len() && a != b
                ==> s.requests.keys_spec()[a] != s.requests.keys_spec()[b],
        !before.has(idx),
        after.has(idx),
        forall|j: int| 0 <= j < before.len_spec() && j != idx ==> #[trigger] after.has(j) == before.has(j),
    ensures
        spec_work_seen(s, batches, bn, wn + 1, after),
{
    let r = batches[bn].work@[wn].request;
    // No piece before names the request: its index would be marked.
    assert forall|i: int, w: int| spec_before(batches, i, w, bn, wn) implies batches[i].work@[w].request != r by {
        let _ = batches[i].work@[w];
        if batches[i].work@[w].request == r {
            assert(before.has(idx));
        }
    };
    assert forall|i: int, w: int| spec_before(batches, i, w, bn, wn + 1) implies {
        let x = #[trigger] batches[i].work@[w];
        &&& s.spec_requests_map().dom().contains(x.request)
        &&& s.spec_requests_map()[x.request].2 < s.spec_budget().call_window
        &&& x.tokens >= 1
        &&& forall|k: int| 0 <= k < s.requests.keys_spec().len() && s.requests.keys_spec()[k] == x.request
            ==> #[trigger] after.has(k)
    } by {
        let x = batches[i].work@[w];
        if i == bn && w == wn {
            assert forall|k: int| 0 <= k < s.requests.keys_spec().len() && s.requests.keys_spec()[k] == x.request
                implies #[trigger] after.has(k)
            by {
                assert(k == idx);
            };
        } else {
            assert(spec_before(batches, i, w, bn, wn));
            assert forall|k: int| 0 <= k < s.requests.keys_spec().len() && s.requests.keys_spec()[k] == x.request
                implies #[trigger] after.has(k)
            by {
                assert(before.has(k));
                if k != idx {
                    assert(after.has(k) == before.has(k));
                }
            };
        }
    };
    assert forall|i: int, w: int, j: int, v: int|
        spec_before(batches, i, w, bn, wn + 1) && spec_before(batches, j, v, bn, wn + 1) && (i != j || w != v)
        implies #[trigger] batches[i].work@[w].request != #[trigger] batches[j].work@[v].request
    by {
        if i == bn && w == wn {
            assert(spec_before(batches, j, v, bn, wn));
        } else if j == bn && v == wn {
            assert(spec_before(batches, i, w, bn, wn));
        } else {
            assert(spec_before(batches, i, w, bn, wn));
            assert(spec_before(batches, j, v, bn, wn));
        }
    };
}

} // verus!

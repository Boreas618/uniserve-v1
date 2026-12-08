//! A step's answer judged one piece of work at a time: a [`Proposal`] grows by the work
//! [`Scheduler::accepts`] admits, and a [`Refusal`] says why a piece is not admitted.

// The scheduler's imports, types and specification.
use super::*;

verus! {

/// The answers the step's decision accepts ([`Scheduler::dry_run`]): the answer is valid
/// (`Scheduler::spec_batches_valid`), and every request it names is one the decision lends
/// (`Scheduler::spec_ready`). The decision lends every group with room, which validity already
/// states of each batch.
impl Scheduler {
    pub open spec fn spec_accepted(&self, batches: Seq<Batch>) -> bool {
        &&& self.spec_batches_valid(batches)
        &&& forall|bi: int, wi: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len() ==>
                self.spec_ready((#[trigger] batches[bi].work@[wi]).request)
    }
}

/// `trial` is `batches` with `work` appended to the batch of `group` at `bi`: every other batch
/// as it was.
pub open spec fn spec_proposed_at(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
    bi: int,
) -> bool {
    &&& 0 <= bi < batches.len()
    &&& batches[bi].group == group
    &&& trial.len() == batches.len()
    &&& trial[bi].group == group
    &&& trial[bi].work@ == batches[bi].work@.push(work)
    &&& forall|j: int| 0 <= j < batches.len() && j != bi ==> #[trigger] trial[j] == batches[j]
}

/// `trial` is `batches`, none of which is of `group`, followed by a batch of `group` computing
/// `work` alone.
pub open spec fn spec_proposed_new(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
) -> bool {
    &&& forall|j: int| 0 <= j < batches.len() ==> (#[trigger] batches[j]).group != group
    &&& trial.len() == batches.len() + 1
    &&& forall|j: int| 0 <= j < batches.len() ==> #[trigger] trial[j] == batches[j]
    &&& trial[batches.len() as int].group == group
    &&& trial[batches.len() as int].work@ == seq![work]
}

/// `trial` is the step `batches` with `work` added on `group`: appended to the group's batch if
/// the step holds one, else as a batch of its own after the others.
pub open spec fn spec_proposed(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
) -> bool {
    ||| exists|bi: int| spec_proposed_at(batches, trial, group, work, bi)
    ||| spec_proposed_new(batches, trial, group, work)
}

/// One token count more in a batch.
pub(super) proof fn lemma_batch_tokens_push(work: Seq<Work>, added: Work)
    ensures
        spec_batch_tokens(work.push(added)) == spec_batch_tokens(work) + added.tokens as int,
{
    assert(work.push(added).drop_last() =~= work);
}

/// The step's totals with one piece of work appended to batch `bi`.
pub(super) proof fn lemma_totals_update(before: Seq<Batch>, after: Seq<Batch>, bi: int, added: Work)
    requires
        before.len() == after.len(),
        0 <= bi < before.len(),
        after[bi].work@ == before[bi].work@.push(added),
        forall|j: int| 0 <= j < before.len() && j != bi ==> #[trigger] after[j] == before[j],
    ensures
        spec_total_tokens(after) == spec_total_tokens(before) + added.tokens as int,
        spec_total_requests(after) == spec_total_requests(before) + 1,
    decreases before.len(),
{
    lemma_batch_tokens_push(before[bi].work@, added);
    if bi == before.len() - 1 {
        assert(after.drop_last() =~= before.drop_last()) by {
            assert forall|j: int| 0 <= j < after.drop_last().len()
                implies after.drop_last()[j] == before.drop_last()[j]
            by {
                assert(after[j] == before[j]);
            };
        };
    } else {
        assert forall|j: int| 0 <= j < before.drop_last().len() && j != bi
            implies #[trigger] after.drop_last()[j] == before.drop_last()[j]
        by {
            assert(after[j] == before[j]);
        };
        lemma_totals_update(before.drop_last(), after.drop_last(), bi, added);
        assert(after.last() == before.last()) by {
            assert(after[before.len() - 1] == before[before.len() - 1]);
        };
    }
}

/// The shape of a step with one piece of work added (`spec_proposed`): where the work stands,
/// that every piece of work of the step keeps its place, group and value, that every other place
/// is one of them, and the step's totals.
pub(super) proof fn lemma_proposed(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
) -> (at: (int, int))
    requires
        spec_proposed(batches, trial, group, work),
    ensures
        0 <= at.0 < trial.len(),
        trial[at.0].group == group,
        0 <= at.1 < trial[at.0].work@.len(),
        trial[at.0].work@[at.1] == work,
        at.0 < batches.len() ==> at.1 == batches[at.0].work@.len(),
        at.0 < batches.len() ==> batches[at.0].group == group,
        at.0 >= batches.len() ==> at.0 == batches.len() && at.1 == 0,
        at.0 >= batches.len() ==> forall|j: int| 0 <= j < batches.len() ==>
            (#[trigger] batches[j]).group != group,
        batches.len() <= trial.len() <= batches.len() + 1,
        forall|bi: int| 0 <= bi < batches.len() ==> (#[trigger] trial[bi]).group == batches[bi].group,
        forall|bi: int, wi: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len() ==> {
                &&& wi < trial[bi].work@.len()
                &&& #[trigger] trial[bi].work@[wi] == batches[bi].work@[wi]
            },
        forall|bi: int, wi: int|
            #![trigger trial[bi].work@[wi]]
            0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len() ==>
                (bi == at.0 && wi == at.1) || (bi < batches.len() && wi < batches[bi].work@.len()),
        spec_total_tokens(trial) == spec_total_tokens(batches) + work.tokens as int,
        spec_total_requests(trial) == spec_total_requests(batches) + 1,
{
    if exists|bi: int| spec_proposed_at(batches, trial, group, work, bi) {
        let bi = choose|bi: int| spec_proposed_at(batches, trial, group, work, bi);
        lemma_totals_update(batches, trial, bi, work);
        assert forall|j: int| 0 <= j < batches.len() implies (#[trigger] trial[j]).group == batches[j].group by {
            if j != bi {
                assert(trial[j] == batches[j]);
            }
        };
        assert forall|j: int, wi: int|
            0 <= j < batches.len() && 0 <= wi < batches[j].work@.len() implies {
                &&& wi < trial[j].work@.len()
                &&& #[trigger] trial[j].work@[wi] == batches[j].work@[wi]
            }
        by {
            if j != bi {
                assert(trial[j] == batches[j]);
            }
        };
        assert forall|j: int, wi: int|
            #![trigger trial[j].work@[wi]]
            0 <= j < trial.len() && 0 <= wi < trial[j].work@.len() implies
                (j == bi && wi == batches[bi].work@.len()) || (j < batches.len() && wi < batches[j].work@.len())
        by {
            if j != bi {
                assert(trial[j] == batches[j]);
            }
        };
        (bi, batches[bi].work@.len() as int)
    } else {
        let n = batches.len() as int;
        assert(trial.drop_last() =~= batches) by {
            assert forall|j: int| 0 <= j < batches.len() implies trial.drop_last()[j] == batches[j] by {
                assert(trial[j] == batches[j]);
            };
        };
        assert(trial.last() == trial[n]);
        // A batch of `work` alone computes its tokens.
        lemma_batch_tokens_push(Seq::<Work>::empty(), work);
        assert(Seq::<Work>::empty().push(work) =~= seq![work]);
        assert(spec_batch_tokens(Seq::<Work>::empty()) == 0);
        assert forall|j: int, wi: int|
            #![trigger trial[j].work@[wi]]
            0 <= j < trial.len() && 0 <= wi < trial[j].work@.len() implies
                (j == n && wi == 0) || (j < batches.len() && wi < batches[j].work@.len())
        by {
            if j < n {
                assert(trial[j] == batches[j]);
            }
        };
        assert forall|j: int| 0 <= j < batches.len() implies (#[trigger] trial[j]).group == batches[j].group by {
            assert(trial[j] == batches[j]);
        };
        assert forall|j: int, wi: int|
            0 <= j < batches.len() && 0 <= wi < batches[j].work@.len() implies {
                &&& wi < trial[j].work@.len()
                &&& #[trigger] trial[j].work@[wi] == batches[j].work@[wi]
            }
        by {
            assert(trial[j] == batches[j]);
        };
        (n, 0)
    }
}

/// Why the scheduler does not accept one more piece of work of a [`Proposal`]
/// ([`Scheduler::accepts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The step holds no batch of the group, and the group has no room for one: the decision
    /// does not lend it.
    Group(GroupId),
    /// The request is not ready (no tokens waiting, its steps in flight fill its window, or no
    /// room on a group its next step may run on), or the step already names it: the decision
    /// lends no step of it the answer could name.
    Request(RequestId),
    /// The work computes no token.
    Empty(RequestId),
    /// What the step's decision refuses of an answer naming the work: `Pinned`, `BeyondPending`
    /// or `BeyondBudget`.
    Fault(Fault),
}

/// A step's answer formed one piece of work at a time, with the totals and the set of requests
/// it names kept beside its batches, so that [`Scheduler::accepts`] judges one more piece of work
/// in time independent of the step's size and of the number of requests the scheduler holds.
///
/// Its batches are an answer of the step's decision only once the decision accepts them
/// ([`Scheduler::dry_run`], [`Scheduler::dispatch`]): a proposal holds what was proposed, whatever
/// the scheduler accepted of it.
#[derive(Debug)]
pub struct Proposal {
    /// One batch per group, in the order the groups were first proposed; a group's work in the
    /// order it was proposed.
    batches: Vec<Batch>,
    /// The requests the batches name.
    named: DenseMap<RequestId, ()>,
    /// The tokens the batches compute (`spec_total_tokens`).
    tokens: u64,
    /// The pieces of work the batches hold (`spec_total_requests`).
    calls: u64,
}

impl Proposal {
    /// The step's batches.
    pub closed spec fn view(&self) -> Seq<Batch> {
        self.batches@
    }

    /// The set of named requests is the set the batches mention, and the totals are the batches'.
    pub closed spec fn wf(&self) -> bool {
        &&& self.named.wf()
        &&& forall|r: RequestId|
            #[trigger] self.named.dom_spec().contains(r) <==> spec_batches_mention(self.batches@, r)
        &&& self.tokens as int == spec_total_tokens(self.batches@)
        &&& self.calls as int == spec_total_requests(self.batches@)
    }

    /// The empty step.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res@ == Seq::<Batch>::empty(),
    {
        let res = Proposal { batches: Vec::new(), named: DenseMap::new(), tokens: 0, calls: 0 };
        proof {
            assert(res.named.dom_spec() =~= Set::<RequestId>::empty()) by {
                assert(res.named.map_view() =~= Map::<RequestId, ()>::empty());
            };
        }
        res
    }

    /// The step's batches.
    pub fn batches(&self) -> (res: &Vec<Batch>)
        ensures
            res@ == self@,
    {
        &self.batches
    }

    /// The index of the step's batch of `group`, if it holds one.
    pub(super) fn position(&self, group: GroupId) -> (res: Option<usize>)
        ensures
            match res {
                Some(bi) => bi < self@.len() && self@[bi as int].group == group,
                None => forall|j: int| 0 <= j < self@.len() ==> (#[trigger] self@[j]).group != group,
            },
    {
        let mut bi: usize = 0;
        while bi < self.batches.len()
            invariant
                bi <= self.batches@.len(),
                forall|j: int| 0 <= j < bi ==> (#[trigger] self.batches@[j]).group != group,
            decreases self.batches@.len() - bi,
        {
            if self.batches[bi].group == group {
                return Some(bi);
            }
            bi += 1;
        }
        None
    }

    /// Adds `work` on `group` (`spec_proposed`), unless the step already names its request or
    /// its totals would overflow; whether it was added. The scheduler's acceptance is
    /// [`Scheduler::accepts`], asked before.
    pub fn push(&mut self, group: GroupId, work: Work) -> (res: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            res ==> spec_proposed(old(self)@, final(self)@, group, work),
            !res ==> final(self)@ == old(self)@,
            !res ==> spec_batches_mention(old(self)@, work.request)
                || spec_total_tokens(old(self)@) + work.tokens as int > u64::MAX as int
                || spec_total_requests(old(self)@) + 1 > u64::MAX as int,
    {
        if self.named.contains_key(&work.request) {
            return false;
        }
        let tokens = match self.tokens.checked_add(work.tokens as u64) {
            Some(tokens) => tokens,
            None => return false,
        };
        let calls = match self.calls.checked_add(1) {
            Some(calls) => calls,
            None => return false,
        };

        let ghost before = self.batches@;
        let ghost added_work = work;
        let request = work.request;
        match self.position(group) {
            Some(bi) => {
                // Taken out, extended and put back: `Vec` lends no element mutably here.
                let mut batch = vec_replace(&mut self.batches, bi, Batch { group, work: Vec::new() });
                batch.work.push(work);
                let _ = vec_replace(&mut self.batches, bi, batch);
                proof {
                    assert(self.batches@ =~= before.update(bi as int, batch));
                    assert(spec_proposed_at(before, self.batches@, group, added_work, bi as int));
                }
            },
            None => {
                let mut added = Vec::new();
                added.push(work);
                self.batches.push(Batch { group, work: added });
                proof {
                    assert(added@ =~= seq![added_work]);
                    assert(spec_proposed_new(before, self.batches@, group, added_work));
                }
            },
        }
        let ghost named = self.named.dom_spec();
        proof {
            assert(named =~= self.named.map_view().dom());
        }
        self.named.insert(request, ());
        self.tokens = tokens;
        self.calls = calls;

        proof {
            let at = lemma_proposed(before, self.batches@, group, added_work);
            assert forall|r: RequestId|
                #[trigger] self.named.dom_spec().contains(r) <==> spec_batches_mention(self.batches@, r)
            by {
                assert(self.named.dom_spec() =~= self.named.map_view().dom());
                if spec_batches_mention(self.batches@, r) {
                    let (bi, wi) = choose|bi: int, wi: int|
                        0 <= bi < self.batches@.len()
                        && 0 <= wi < self.batches@[bi].work@.len()
                        && self.batches@[bi].work@[wi].request == r;
                    let _ = self.batches@[bi].work@[wi];
                    if !(bi == at.0 && wi == at.1) {
                        assert(before[bi].work@[wi] == self.batches@[bi].work@[wi]);
                        assert(spec_batches_mention(before, r));
                    }
                }
                if r != request && named.contains(r) {
                    let (bi, wi) = choose|bi: int, wi: int|
                        0 <= bi < before.len()
                        && 0 <= wi < before[bi].work@.len()
                        && before[bi].work@[wi].request == r;
                    assert(self.batches@[bi].work@[wi] == before[bi].work@[wi]);
                }
                if r == request {
                    assert(self.batches@[at.0].work@[at.1].request == r);
                }
            };
        }
        true
    }
}

impl Scheduler {
    /// Whether the step's decision accepts the answer `proposal` holds with `work` added on
    /// `group` (`spec_proposed`), changing nothing, in time logarithmic in the requests the
    /// scheduler holds and linear only in the groups the proposal names.
    ///
    /// Relative to the proposal: when the decision accepts the proposal as it stands, the answer
    /// is exactly whether it accepts the proposal with the work added ([`Scheduler::dry_run`] of
    /// that answer); a refusal is a refusal whatever the proposal holds. The refusals are judged
    /// in the order `judge` meets them: the group, the request, the token count, then `Pinned`,
    /// `BeyondPending` and `BeyondBudget`.
    ///
    /// # Errors
    ///
    /// Why the work is not accepted ([`Refusal`]).
    pub fn accepts(&self, proposal: &Proposal, group: GroupId, work: &Work) -> (res: Result<(), Refusal>)
        requires
            self.inv(),
            proposal.wf(),
        ensures
            forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work) ==> {
                &&& res.is_err() ==> !self.spec_accepted(trial)
                &&& (res.is_ok() && self.spec_accepted(proposal@)) ==> self.spec_accepted(trial)
            },
    {
        let held = proposal.position(group);
        if held.is_none() && !self.has_room(Some(group)) {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    assert(!self.spec_group_free(trial[at.0].group));
                };
            }
            return Err(Refusal::Group(group));
        }

        let request = work.request;
        let named = proposal.named.contains_key(&request);
        let record = match self.record(request) {
            Some(record) => record,
            None => {
                proof {
                    assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                        implies !self.spec_accepted(trial)
                    by {
                        let at = lemma_proposed(proposal@, trial, group, *work);
                        let _ = trial[at.0].work@[at.1];
                    };
                }
                return Err(Refusal::Request(request));
            }
        };
        let ready = record.pending > 0
            && record.in_flight < self.budget.call_window
            && self.has_room(record.group);
        if !ready || named {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                    if named {
                        // The request stands at its place in the proposal and at the new one.
                        let (bi, wi) = choose|bi: int, wi: int|
                            0 <= bi < proposal@.len()
                            && 0 <= wi < proposal@[bi].work@.len()
                            && proposal@[bi].work@[wi].request == request;
                        assert(trial[bi].work@[wi] == proposal@[bi].work@[wi]);
                        assert(bi != at.0 || wi != at.1);
                    }
                };
            }
            return Err(Refusal::Request(request));
        }
        if work.tokens == 0 {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                };
            }
            return Err(Refusal::Empty(request));
        }

        let pinned = match record.group {
            Some(on) => on != group,
            None => false,
        };
        if pinned {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                };
            }
            return Err(Refusal::Fault(Fault::Pinned { request, group }));
        }
        if work.tokens > record.pending {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                };
            }
            return Err(Refusal::Fault(Fault::BeyondPending {
                request,
                tokens: work.tokens,
                pending: record.pending,
            }));
        }
        let within = match proposal.tokens.checked_add(work.tokens as u64) {
            Some(tokens) => tokens <= self.budget.tokens as u64
                && proposal.calls < self.budget.requests as u64,
            None => false,
        };
        if !within {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let _ = lemma_proposed(proposal@, trial, group, *work);
                };
            }
            return Err(Refusal::Fault(Fault::BeyondBudget));
        }

        proof {
            assert forall|trial: Seq<Batch>|
                #[trigger] spec_proposed(proposal@, trial, group, *work) && self.spec_accepted(proposal@)
                implies self.spec_accepted(trial)
            by {
                lemma_accepted_added(self, proposal@, trial, group, *work, held);
            };
        }
        Ok(())
    }
}

/// The step `batches` the scheduler accepts, with `work` added on `group` as
/// [`Scheduler::accepts`] found it may be: the step it accepts.
pub(super) proof fn lemma_accepted_added(
    s: &Scheduler,
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
    held: Option<usize>,
)
    requires
        s.inv(),
        spec_proposed(batches, trial, group, work),
        s.spec_accepted(batches),
        match held {
            Some(bi) => bi < batches.len() && batches[bi as int].group == group,
            None => forall|j: int| 0 <= j < batches.len() ==> (#[trigger] batches[j]).group != group,
        },
        held.is_none() ==> s.spec_group_free(group),
        s.spec_ready(work.request),
        !spec_batches_mention(batches, work.request),
        work.tokens >= 1,
        match s.spec_requests_map()[work.request].1 {
            None => true,
            Some(on) => on == group,
        },
        work.tokens <= s.spec_requests_map()[work.request].0,
        spec_total_tokens(batches) + work.tokens as int <= s.spec_budget().tokens as int,
        spec_total_requests(batches) + 1 <= s.spec_budget().requests as int,
    ensures
        s.spec_accepted(trial),
{
    let at = lemma_proposed(batches, trial, group, work);
    // The batch of `group` the proposal held is free: the decision accepted it.
    if at.0 < batches.len() {
        assert(s.spec_group_free(batches[at.0].group));
    }
    assert forall|bi: int| 0 <= bi < trial.len() implies s.spec_group_free(trial[bi].group) by {
        if bi < batches.len() {
            assert(trial[bi].group == batches[bi].group);
        }
    };
    assert forall|bi: int, bj: int|
        0 <= bi < trial.len() && 0 <= bj < trial.len() && bi != bj implies
            trial[bi].group != trial[bj].group
    by {
        if bi < batches.len() {
            assert(trial[bi].group == batches[bi].group);
        }
        if bj < batches.len() {
            assert(trial[bj].group == batches[bj].group);
        }
        if bi >= batches.len() {
            assert(batches[bj].group != group);
        }
        if bj >= batches.len() {
            assert(batches[bi].group != group);
        }
    };
    assert forall|bi: int, wi: int|
        0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len() implies {
            let w = #[trigger] trial[bi].work@[wi];
            &&& s.spec_requests_map().dom().contains(w.request)
            &&& s.spec_requests_map()[w.request].2 < s.spec_budget().call_window
            &&& match s.spec_requests_map()[w.request].1 {
                None => true,
                Some(rg) => rg == trial[bi].group,
            }
            &&& w.tokens >= 1
            &&& w.tokens <= s.spec_requests_map()[w.request].0
            &&& s.spec_ready(w.request)
        }
    by {
        if !(bi == at.0 && wi == at.1) {
            assert(trial[bi].work@[wi] == batches[bi].work@[wi]);
            assert(trial[bi].group == batches[bi].group);
            let _ = batches[bi].work@[wi];
        }
    };
    assert forall|bi: int, wi: int, bj: int, wj: int|
        0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len()
        && 0 <= bj < trial.len() && 0 <= wj < trial[bj].work@.len()
        && (bi != bj || wi != wj) implies
            trial[bi].work@[wi].request != trial[bj].work@[wj].request
    by {
        let _ = trial[bi].work@[wi];
        let _ = trial[bj].work@[wj];
        let a_new = bi == at.0 && wi == at.1;
        let b_new = bj == at.0 && wj == at.1;
        if !a_new {
            assert(trial[bi].work@[wi] == batches[bi].work@[wi]);
        }
        if !b_new {
            assert(trial[bj].work@[wj] == batches[bj].work@[wj]);
        }
        if a_new && !b_new {
            let _ = batches[bj].work@[wj];
        }
        if b_new && !a_new {
            let _ = batches[bi].work@[wi];
        }
        if !a_new && !b_new {
            let _ = batches[bi].work@[wi];
            let _ = batches[bj].work@[wj];
        }
    };
    assert forall|bi: int, wi: int|
        0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len() implies
            s.spec_ready((#[trigger] trial[bi].work@[wi]).request)
    by {
        if !(bi == at.0 && wi == at.1) {
            assert(trial[bi].work@[wi] == batches[bi].work@[wi]);
            let _ = batches[bi].work@[wi];
        }
    };
}

} // verus!

impl Default for Proposal {
    /// The empty step ([`Proposal::new`]).
    fn default() -> Self {
        Self::new()
    }
}

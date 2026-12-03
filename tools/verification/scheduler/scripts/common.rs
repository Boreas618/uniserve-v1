use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU32;

use evoserve_core::decision::{Candidates, Pick};
use evoserve_core::fault::{Fault, GroupId, RequestId};
use evoserve_core::machine::{Machine, drain};
use evoserve_core::scheduler::{
    Batch, Budget, Input, Launch, Output, Proposal, Scheduler, Work, recorded,
};

/// An answer of the step's decision: each batch's group and the requests it computes with their
/// tokens, every one a pick of the decision.
type Picks<'s> = Vec<(Pick<'s, GroupId>, Vec<(Pick<'s, RequestId>, NonZeroU32)>)>;

/// The answer that computes `batches`, made of the decision's picks. When `batches` names a group
/// or a request the decision does not lend, names one twice, or computes no token for a request,
/// no answer of the decision is that step: `lent` turns false and the answer is empty.
fn picks<'s>(
    requests: Candidates<'s, RequestId>,
    groups: Candidates<'s, GroupId>,
    batches: &[Batch],
    lent: &mut bool,
) -> Picks<'s> {
    let mut requests: BTreeMap<RequestId, Pick<'s, RequestId>> =
        requests.split().into_iter().map(|(pick, id)| (id, pick)).collect();
    let mut groups: BTreeMap<GroupId, Pick<'s, GroupId>> =
        groups.split().into_iter().map(|(pick, id)| (id, pick)).collect();

    let mut answer = Vec::with_capacity(batches.len());
    for batch in batches {
        let Some(group) = groups.remove(&batch.group) else {
            *lent = false;
            return Vec::new();
        };
        let mut work = Vec::with_capacity(batch.work.len());
        for w in &batch.work {
            let (Some(request), Some(tokens)) = (requests.remove(&w.request), NonZeroU32::new(w.tokens))
            else {
                *lent = false;
                return Vec::new();
            };
            work.push((request, tokens));
        }
        answer.push((group, work));
    }
    answer
}

/// Whether the step's decision lends every group and request `batches` names (`Lent`).
fn lends(s: &Scheduler, batches: &[Batch]) -> bool {
    let mut lent = true;
    let _ = s.dry_run(|requests, groups| picks(requests, groups, batches, &mut lent));
    lent
}

/// Whether the decision accepts `batches` as its answer (`Accepted`): it lends what they name and
/// its judgment passes them.
fn accepted(s: &Scheduler, batches: &[Batch]) -> bool {
    let mut lent = true;
    let judged = s.dry_run(|requests, groups| picks(requests, groups, batches, &mut lent));
    lent && judged.is_ok()
}

/// The scheduler's state as `Scheduler.tla` names it: per request held, ascending, its `pending`,
/// `group`, `inflight` and `idle` (not capped); per group its `queue`; `step`; `refused` (not
/// capped); and the requests `Ready` holds of.
#[derive(Clone, Debug, PartialEq)]
struct Snapshot {
    requests: Vec<(RequestId, u32, Option<GroupId>, u32, u32)>,
    queues: Vec<Vec<(u64, Vec<RequestId>)>>,
    step: u64,
    refused: u64,
    ready: Vec<RequestId>,
}

fn snapshot(s: &Scheduler) -> Snapshot {
    let requests = recorded::requests(s);
    let ready = requests.iter().map(|r| r.0).filter(|&id| s.is_ready(id)).collect();
    Snapshot {
        requests,
        queues: recorded::queues(s),
        step: recorded::step(s),
        refused: s.refusals(),
        ready,
    }
}

impl Snapshot {
    /// The record of request `id`, if the scheduler holds it.
    fn request(&self, id: RequestId) -> Option<(u32, Option<GroupId>, u32, u32)> {
        self.requests
            .iter()
            .find(|r| r.0 == id)
            .map(|&(_, pending, group, in_flight, idle)| (pending, group, in_flight, idle))
    }
}

/// The step `batches` with `work` added on `group` (`Trials`): appended to the batch at index
/// `at`, which is of `group`, or as a batch of its own after the others.
fn with_work(batches: &[Batch], group: GroupId, work: &Work, at: Option<usize>) -> Vec<Batch> {
    let mut trial = batches.to_vec();
    match at {
        Some(index) => trial[index].work.push(work.clone()),
        None => trial.push(Batch { group, work: vec![work.clone()] }),
    }
    trial
}

/// R4 `Incremental` of the scheduler's present state: for every step of at most two pieces of
/// work over the requests it holds (each piece on any group, of 1 to `max_tokens` tokens), formed
/// with `Proposal::push`, and every piece of work on every group of 0 to `max_tokens + 1` tokens,
/// a refusal of `Scheduler::accepts` is a refusal of the decision of every step holding the work,
/// and an acceptance beside a step the decision accepts gives a step it accepts. Returns how many
/// steps with work added were judged, or the first disagreement.
fn incremental(s: &Scheduler, groups: u32, max_tokens: u32) -> Result<usize, String> {
    let ids: Vec<RequestId> = recorded::requests(s).iter().map(|r| r.0).collect();
    let mut pieces: Vec<(GroupId, Work)> = Vec::new();
    for group in 0..groups {
        for &request in &ids {
            for tokens in 1..=max_tokens {
                pieces.push((group, Work { request, tokens }));
            }
        }
    }
    let mut steps: Vec<Vec<(GroupId, Work)>> = vec![Vec::new()];
    for first in &pieces {
        steps.push(vec![first.clone()]);
        for second in pieces.iter().filter(|p| p.1.request != first.1.request) {
            steps.push(vec![first.clone(), second.clone()]);
        }
    }

    let mut judged = 0;
    for step in &steps {
        let mut proposal = Proposal::new();
        for (group, work) in step {
            assert!(proposal.push(*group, work.clone()), "a step names each request once");
        }
        let prop = proposal.batches().clone();
        let prop_accepted = accepted(s, &prop);

        for group in 0..groups {
            for &request in &ids {
                for tokens in 0..=max_tokens + 1 {
                    let work = Work { request, tokens };
                    let verdict = s.accepts(&proposal, group, &work);
                    let held: Vec<usize> = (0..prop.len()).filter(|&i| prop[i].group == group).collect();
                    let trials: Vec<Vec<Batch>> = if held.is_empty() {
                        vec![with_work(&prop, group, &work, None)]
                    } else {
                        held.iter().map(|&i| with_work(&prop, group, &work, Some(i))).collect()
                    };
                    for trial in trials {
                        let trial_accepted = accepted(s, &trial);
                        if verdict.is_err() && trial_accepted {
                            return Err(format!(
                                "accepts refuses {work:?} on group {group} beside {prop:?} \
                                 ({verdict:?}), but the decision accepts {trial:?}"
                            ));
                        }
                        if verdict.is_ok() && prop_accepted && !trial_accepted {
                            return Err(format!(
                                "accepts admits {work:?} on group {group} beside the accepted \
                                 {prop:?}, but the decision refuses {trial:?}"
                            ));
                        }
                        judged += 1;
                    }
                }
            }
        }
    }
    Ok(judged)
}

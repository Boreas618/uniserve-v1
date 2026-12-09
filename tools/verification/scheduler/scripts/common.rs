use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU32;

use hlse_core::decision::{Candidates, Pick};
use hlse_core::fault::{Fault, GroupId, RequestId};
use hlse_core::machine::{Machine, drain};
use hlse_core::scheduler::{
    Batch, Budget, Input, Launch, Output, Scheduler, Work, recorded,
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
    let (reqs, groups) = s.runnable();
    let mut reqs: BTreeSet<RequestId> = reqs.into_iter().collect();
    let mut groups: BTreeSet<GroupId> = groups.into_iter().collect();
    for batch in batches {
        if !groups.remove(&batch.group) {
            return false;
        }
        for w in &batch.work {
            if !reqs.remove(&w.request) || w.tokens == 0 {
                return false;
            }
        }
    }
    true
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

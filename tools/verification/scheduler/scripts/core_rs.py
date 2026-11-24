"""Rust sources the core scheduler's cross-checks share.

`trace.py`, `tlc_drive.py` and `rust_hazards.py` build their Rust from these.

`COMMON_RS` answers the step's decision the way a package does (`picks`: an answer made of the
decision's picks, built from plain batches), judges a step without changing the scheduler
(`lends`, `accepted`), reads the scheduler's state as `model/Scheduler.tla` names it (`snapshot`)
and compares `Scheduler::accepts` with the decision's judgment of the whole step
(`incremental`, R4).

`RUNS_RS` drives the scheduler through the workloads every Rust-side check shares (`workloads`),
recording each input as the `Scheduler.tla` action it takes, with the state before and after and
the outputs (`Run`, `Event`). A workload proposes answers a package may give; an answer the
decision does not lend is no answer any package can give, so it is not put (`Run::decide`), and
the hazards that lend more than the decision lends are what make it one.
"""

COMMON_RS = r"""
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
    let _ = s.judge(|requests, groups| picks(requests, groups, batches, &mut lent));
    lent
}

/// Whether the decision accepts `batches` as its answer (`Accepted`): it lends what they name and
/// its judgment passes them.
fn accepted(s: &Scheduler, batches: &[Batch]) -> bool {
    let mut lent = true;
    let judged = s.judge(|requests, groups| picks(requests, groups, batches, &mut lent));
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
"""

RUNS_RS = r"""
/// An input of a recorded run, as the `Scheduler.tla` action it takes.
#[derive(Clone, Debug)]
enum Action {
    Demand(RequestId, u32),
    Dropped(RequestId),
    Answer(Vec<Batch>),
    PickRefused(Vec<Batch>),
    Finish(u64, GroupId),
    FinishStale(u64, GroupId),
    /// The clock: no judgment reads it, so it is a stutter of the model.
    Tick(u64),
}

/// An output of the scheduler as a run records it: a launch's step and batch, or a fault.
#[derive(Clone, Debug, PartialEq)]
enum Out {
    Launch(u64, Batch),
    Fault(Fault),
}

/// One input of a run with the scheduler's state before and after it and the outputs it gave.
#[derive(Clone, Debug)]
struct Event {
    action: Action,
    pre: Snapshot,
    post: Snapshot,
    outputs: Vec<Out>,
}

/// A scheduler driven through a workload, every input and its effect recorded.
struct Run {
    name: &'static str,
    groups: u32,
    budget: Budget,
    stall: u32,
    sched: Scheduler,
    /// Each group's launched batches whose end is not reported yet, oldest first.
    launched: BTreeMap<GroupId, VecDeque<Launch>>,
    events: Vec<Event>,
}

impl Run {
    fn new(name: &'static str, groups: u32, budget: Budget, stall: u32) -> Self {
        Self {
            name,
            groups,
            budget,
            stall,
            sched: Scheduler::new(groups, budget, stall),
            launched: BTreeMap::new(),
            events: Vec::new(),
        }
    }

    /// Feeds `input`, keeps the launches it gives for their reports, and records the event the
    /// action `classify` names from the outputs and the state after.
    fn record(
        &mut self,
        feed: impl FnOnce(&mut Scheduler),
        classify: impl FnOnce(&[Out], &Snapshot, &Snapshot) -> Action,
    ) {
        let pre = snapshot(&self.sched);
        feed(&mut self.sched);
        let mut outputs = Vec::new();
        for output in drain(&mut self.sched) {
            match output {
                Output::Launch(launch) => {
                    outputs.push(Out::Launch(launch.step(), launch.batch().clone()));
                    self.launched.entry(launch.group()).or_default().push_back(launch);
                }
                Output::Fault(fault) => outputs.push(Out::Fault(fault)),
            }
        }
        let post = snapshot(&self.sched);
        let action = classify(&outputs, &pre, &post);
        self.events.push(Event { action, pre, post, outputs });
    }

    fn demand(&mut self, request: RequestId, pending: u32) {
        self.record(
            |s| s.take(Input::Demand { request, pending }),
            |_, _, _| Action::Demand(request, pending),
        );
    }

    fn drop(&mut self, request: RequestId) {
        self.record(|s| s.take(Input::Dropped { request }), |_, _, _| Action::Dropped(request));
    }

    fn tick(&mut self, now: u64) {
        self.record(|s| s.take(Input::Tick { now }), |_, _, _| Action::Tick(now));
    }

    /// Puts the step `batches` to the decision, `(group, [(request, tokens)])` each, unless the
    /// decision does not lend it; whether it was put. An answer the decision refuses gives a fault
    /// other than `Stalled` and is `PickRefused`; else it is `Answer`.
    fn decide(&mut self, plan: &[(GroupId, &[(RequestId, u32)])]) -> bool {
        let batches: Vec<Batch> = plan
            .iter()
            .map(|&(group, work)| Batch {
                group,
                work: work.iter().map(|&(request, tokens)| Work { request, tokens }).collect(),
            })
            .collect();
        if !lends(&self.sched, &batches) {
            return false;
        }
        let answered = batches.clone();
        self.record(
            |s| {
                let mut lent = true;
                s.decide(|requests, groups| picks(requests, groups, &answered, &mut lent));
            },
            |outputs, _, _| {
                let refused = outputs
                    .iter()
                    .any(|o| matches!(o, Out::Fault(f) if !matches!(f, Fault::Stalled { .. })));
                if refused { Action::PickRefused(batches) } else { Action::Answer(batches) }
            },
        );
        true
    }

    /// Reports the end of group `group`'s `nth` launched batch not reported yet (0: the oldest)
    /// by consuming its launch: `Finish` when the scheduler takes it, `FinishStale` when it
    /// refuses it. Nothing is reported when the run launched no such batch (a hazard's run may
    /// launch elsewhere than the workload expects).
    fn finish(&mut self, group: GroupId, nth: usize) {
        let Some(launch) = self.launched.get_mut(&group).and_then(|q| q.remove(nth)) else {
            return;
        };
        let step = launch.step();
        self.record(|s| s.take(launch.finished()), move |_, pre, post| report(step, group, pre, post));
    }

    /// A report of step `step` on `group` that no launch of this run gives: the batch was
    /// reported before, or never launched there.
    fn report(&mut self, step: u64, group: GroupId) {
        self.record(
            |s| s.take(recorded::finished(step, group)),
            move |_, pre, post| report(step, group, pre, post),
        );
    }
}

/// A report the scheduler took is `Finish`, one it refused (counted) `FinishStale`.
fn report(step: u64, group: GroupId, pre: &Snapshot, post: &Snapshot) -> Action {
    if post.refused > pre.refused {
        Action::FinishStale(step, group)
    } else {
        Action::Finish(step, group)
    }
}

fn budget(tokens: u32, requests: u32, queue_depth: u32, call_window: u32) -> Budget {
    Budget { tokens, requests, queue_depth, call_window }
}

/// The workloads every Rust-side check of the core scheduler runs.
fn workloads() -> Vec<Run> {
    // Two groups two batches deep, requests two steps deep: a request's steps pipelined on its
    // group, both groups launched by one step, ends reported in order, out of order and twice, a
    // drop while a step is in flight, and the clock.
    let mut pipeline = Run::new("pipeline", 2, budget(3, 2, 2, 2), 2);
    pipeline.demand(1, 2);
    pipeline.demand(2, 1);
    pipeline.decide(&[(0, &[(1, 1)])]);
    pipeline.demand(1, 1);
    pipeline.decide(&[(0, &[(1, 1)]), (1, &[(2, 1)])]);
    pipeline.tick(1);
    // Group 0's second batch reported before its first: refused; the first then ends.
    pipeline.finish(0, 1);
    pipeline.finish(0, 0);
    // Step 0's batch on group 0 reported again, and step 0 on group 1, where it launched
    // nothing: both refused.
    pipeline.report(0, 0);
    pipeline.report(0, 1);
    pipeline.finish(1, 0);
    // The second batch's launch was consumed by the refused report; the batch ends on a report
    // of its step.
    pipeline.report(1, 0);
    pipeline.demand(2, 1);
    pipeline.decide(&[(0, &[(2, 1)])]);
    pipeline.drop(2);
    pipeline.finish(0, 0);
    pipeline.demand(2, 2);
    pipeline.decide(&[(1, &[(1, 1), (2, 2)])]);
    pipeline.tick(2);

    // The decision's judgment: a request pinned to its group, more tokens than stated (within
    // the token budget), a step of more pieces of work than the budget holds, a full group and a
    // consumed statement not lent, and a refused answer that changes nothing.
    let mut judgment = Run::new("judgment", 2, budget(3, 1, 2, 2), 3);
    judgment.demand(1, 1);
    judgment.demand(2, 2);
    judgment.decide(&[(0, &[(1, 1)])]);
    // Request 1's statement is consumed: the decision does not lend it again.
    judgment.decide(&[(0, &[(1, 1)])]);
    judgment.demand(1, 1);
    judgment.decide(&[(1, &[(1, 1)])]);
    judgment.decide(&[(1, &[(2, 3)])]);
    judgment.decide(&[(0, &[(1, 1)]), (1, &[(2, 1)])]);
    judgment.decide(&[(0, &[(2, 2)])]);
    // Group 0 is full; request 3 waits for no group, so it is lent, but group 0 is not.
    judgment.demand(3, 1);
    judgment.decide(&[(0, &[(3, 1)])]);
    judgment.decide(&[(1, &[(3, 1)])]);
    judgment.finish(0, 0);
    judgment.finish(0, 0);
    judgment.finish(1, 0);

    // One group two batches deep, requests one step deep: the window holds a request's next step
    // back until its step in flight ends.
    let mut window = Run::new("window", 1, budget(2, 2, 2, 1), 2);
    window.demand(1, 1);
    window.decide(&[(0, &[(1, 1)])]);
    window.demand(1, 1);
    window.decide(&[(0, &[(1, 1)])]);
    window.finish(0, 0);
    window.decide(&[(0, &[(1, 1)])]);
    window.finish(0, 0);

    // A schedule that passes a ready request over: the watchdog faults it once the request was
    // passed over more than `stall` steps in a row, and again at every step after.
    let mut watchdog = Run::new("watchdog", 1, budget(2, 2, 3, 3), 1);
    watchdog.demand(1, 1);
    watchdog.demand(2, 1);
    watchdog.decide(&[(0, &[(1, 1)])]);
    watchdog.demand(1, 1);
    watchdog.decide(&[(0, &[(1, 1)])]);
    watchdog.finish(0, 0);
    watchdog.demand(1, 1);
    watchdog.decide(&[(0, &[(1, 1)])]);
    watchdog.decide(&[]);
    watchdog.decide(&[(0, &[(2, 1)])]);

    vec![pipeline, judgment, window, watchdog]
}
"""

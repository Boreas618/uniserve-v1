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

    fn demand(&mut self, request: u64, pending: u32) {
        let request = RequestId(request);
        self.record(
            |s| s.take(Input::PendingPositions { request, pending }),
            |_, _, _| Action::Demand(request, pending),
        );
    }

    fn drop(&mut self, request: u64) {
        let request = RequestId(request);
        self.record(|s| s.take(Input::Dropped { request }), |_, _, _| Action::Dropped(request));
    }

    fn tick(&mut self, now: u64) {
        self.record(|s| s.take(Input::Tick { now }), |_, _, _| Action::Tick(now));
    }

    /// Puts the step `batches` to the decision, `(group, [(request, tokens)])` each, unless the
    /// decision does not lend it; whether it was put. An answer the decision refuses gives a fault
    /// other than `Stalled` and is `PickRefused`; else it is `Answer`.
    fn decide(&mut self, plan: &[(GroupId, &[(u64, u32)])]) -> bool {
        let batches: Vec<Batch> = plan
            .iter()
            .map(|&(group, work)| Batch {
                group,
                work: work
                    .iter()
                    .map(|&(request, tokens)| Work { request: RequestId(request), tokens })
                    .collect(),
            })
            .collect();
        if !lends(&self.sched, &batches) {
            return false;
        }
        let answered = batches.clone();
        self.record(
            |s| {
                let mut lent = true;
                s.dispatch(|requests, groups| picks(requests, groups, &answered, &mut lent));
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

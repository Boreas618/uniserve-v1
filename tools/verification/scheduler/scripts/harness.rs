use evoserve_core::scheduler::{BatchSeq, Executor, ExecutorInput, ExecutorOutput, Position, Unit};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

/// The properties of `properties/SchedulerCore.tla` of every event of `run`, in the order they
/// are listed there, and the core's half of S1 `Reads`.
fn check_run(run: &Run) {
    let depth = run.budget.queue_depth;
    let window = run.budget.call_window;
    // Requests stated since their last launch (R3), and whether the watchdog faulted (S2).
    let mut fresh: BTreeSet<RequestId> = BTreeSet::new();
    let mut stalled = false;

    for (index, event) in run.events.iter().enumerate() {
        let ctx = format!("{} event {index} {:?}", run.name, event.action);
        let (pre, post) = (&event.pre, &event.post);

        // C1 `Depth`, C4 `Order`.
        for (group, queue) in post.queues.iter().enumerate() {
            if queue.len() > depth as usize {
                fail("Depth", &format!("{ctx}: group {group} holds {} batches", queue.len()));
            }
            if queue.windows(2).any(|pair| pair[0].0 >= pair[1].0) || queue.iter().any(|b| b.0 >= post.step) {
                fail("Order", &format!("{ctx}: group {group}'s steps {queue:?}, next {}", post.step));
            }
        }
        // C2 `Window`, C3 `Isolation`.
        for &(id, _, group, in_flight, _) in &post.requests {
            if in_flight > window {
                fail("Window", &format!("{ctx}: request {id} has {in_flight} steps in flight"));
            }
            if group.is_none() != (in_flight == 0) {
                fail("Isolation", &format!("{ctx}: request {id} on {group:?} with {in_flight} in flight"));
            }
            for (g, queue) in post.queues.iter().enumerate() {
                let named = queue.iter().filter(|b| b.1.contains(&id)).count() as u32;
                let expected = if group == Some(g as GroupId) { in_flight } else { 0 };
                if named != expected {
                    fail("Isolation", &format!("{ctx}: request {id} named by {named} batches of group {g}, expected {expected}"));
                }
            }
        }
        for queue in &post.queues {
            for (_, members) in queue {
                if members.iter().any(|&id| post.request(id).is_none()) {
                    fail("Isolation", &format!("{ctx}: a batch names a request not held: {queue:?}"));
                }
            }
        }

        match &event.action {
            Action::Demand(request, pending) => {
                if *pending > 0 {
                    fresh.insert(*request);
                } else {
                    fresh.remove(request);
                }
            }
            Action::Dropped(request) => {
                fresh.remove(request);
            }
            Action::Answer(batches) => {
                let mut named = BTreeSet::new();
                for batch in batches {
                    // R1 `FromCandidates`: a group with room, ready requests, each once.
                    if pre.queues[batch.group as usize].len() >= depth as usize {
                        fail("FromCandidates", &format!("{ctx}: group {} had no room", batch.group));
                    }
                    for work in &batch.work {
                        if !pre.ready.contains(&work.request) || !named.insert(work.request) {
                            fail("FromCandidates", &format!("{ctx}: request {} was not lent", work.request));
                        }
                        // S1 `Reads`, the core's half: no more tokens than stated.
                        let stated = pre.request(work.request).map_or(0, |r| r.0);
                        if work.tokens > stated {
                            fail("Reads", &format!("{ctx}: {} tokens of request {}, {stated} stated", work.tokens, work.request));
                        }
                        // R3 `Stated`: the launch consumes a statement made since the last one.
                        if !fresh.remove(&work.request) {
                            fail("Stated", &format!("{ctx}: request {} launched on no new statement", work.request));
                        }
                        if post.request(work.request).map_or(1, |r| r.0) != 0 {
                            fail("Stated", &format!("{ctx}: request {} keeps its statement", work.request));
                        }
                    }
                }
            }
            Action::Finish(step, group) => {
                // R2 `InOrder`: the batch that ends is the group's oldest, launched by `step`.
                let queue = &pre.queues[*group as usize];
                if queue.first().map(|b| b.0) != Some(*step) {
                    fail("InOrder", &format!("{ctx}: the report of step {step} ended {:?}", queue.first()));
                }
            }
            Action::PickRefused(_) | Action::FinishStale(..) | Action::Tick(_) => {
                if post.requests != pre.requests || post.queues != pre.queues || post.step != pre.step {
                    fail("Unchanged", &format!("{ctx}: a refused input changed the scheduler"));
                }
            }
        }

        // S2 `Watchdog`: a request passed over beyond the bound faulted the schedule.
        stalled |= event.outputs.iter().any(|o| matches!(o, Out::Fault(Fault::Stalled { .. })));
        if let Some(r) = post.requests.iter().find(|r| r.4 > run.stall) {
            if !stalled {
                fail("Watchdog", &format!("{ctx}: request {} passed over {} steps, no fault", r.0, r.4));
            }
        }
    }

}

/// The largest statement of `run`: the probes of R4 ask up to one token more.
fn max_tokens(run: &Run) -> u32 {
    run.events
        .iter()
        .filter_map(|e| match e.action {
            Action::Demand(_, pending) => Some(pending),
            _ => None,
        })
        .max()
        .unwrap_or(1)
}

/// Replays the inputs of `run` on a new scheduler, which reaches every state the run recorded,
/// and checks R4 `Incremental` in each.
fn replay_probing(run: &Run, max_tokens: u32) {
    let mut s = Scheduler::new(run.groups, run.budget, run.stall);
    for event in &run.events {
        if let Err(msg) = incremental(&s, run.groups, max_tokens) {
            fail("Incremental", &format!("{} before {:?}: {msg}", run.name, event.action));
        }
        match &event.action {
            Action::Demand(request, pending) => s.take(Input::Demand { request: *request, pending: *pending }),
            Action::Dropped(request) => s.take(Input::Dropped { request: *request }),
            Action::Tick(now) => s.take(Input::Tick { now: *now }),
            Action::Answer(batches) | Action::PickRefused(batches) => {
                let mut lent = true;
                s.dispatch(|requests, groups| picks(requests, groups, batches, &mut lent));
            }
            Action::Finish(step, group) | Action::FinishStale(step, group) => {
                s.take(recorded::finished(*step, *group));
            }
        }
        let _ = drain(&mut s);
        if snapshot(&s) != event.post {
            fail("Replay", &format!("{}: replaying {:?} reached another state", run.name, event.action));
        }
    }
    if let Err(msg) = incremental(&s, run.groups, max_tokens) {
        fail("Incremental", &format!("{} at its end: {msg}", run.name));
    }
}

fn executor_checks() {
    // =========================================================================
    // S4 (`Stamps`) — `Unstamped`: stamped release submitted after batch 1
    //    (even after batch 1 finished!) must carry `stamp >= min_launched`
    // =========================================================================
    {
        let mut exec = Executor::new(2);
        exec.take(ExecutorInput::Map { position: 0, unit: 1 });
        exec.take(ExecutorInput::HandBatch); // batch 1 launched
        for rank in 0..2 {
            exec.take(ExecutorInput::RankStep { rank }); // Map
            exec.take(ExecutorInput::RankStep { rank }); // Batch 1
            exec.take(ExecutorInput::DeviceEnd { rank }); // done = 1, launched = 1
        }
        let _ = drain(&mut exec);

        // Hand a release after batch 1 (`min_launched = 1`).
        let min_launched: BatchSeq = exec.last_batch();
        assert_eq!(min_launched, 1);
        exec.take(ExecutorInput::Release { position: 0, unit: 1 });
        exec.take(ExecutorInput::RankStep { rank: 0 });
        let _ = drain(&mut exec);
        exec.take(ExecutorInput::RankStep { rank: 1 });
        let outs = drain(&mut exec);
        match outs.as_slice() {
            [ExecutorOutput::SubmitStamped { stamp, .. }] => {
                if *stamp < min_launched {
                    fail(
                        "Stamps",
                        &format!("submitted stamp {stamp} < min_launched {min_launched} (Unstamped)"),
                    );
                }
            }
            other => fail("Stamps", &format!("expected SubmitStamped, got {other:?}")),
        }
    }

    // =========================================================================
    // X2 (`Stamped`) + X4 (`Isolated`) — `EndedStamp`: stamp taken while
    //    batch 1 is still in flight on device must be >= 1 (launched, not done=0)
    // =========================================================================
    {
        let mut exec = Executor::new(2);
        let mut pool_free = vec![1u32, 2u32];
        let mut pool_owner: BTreeMap<Position, Unit> = BTreeMap::new();

        // Allocate (0, 1)
        pool_free.retain(|&u| u != 1);
        pool_owner.insert(0, 1);
        exec.take(ExecutorInput::Map { position: 0, unit: 1 });
        exec.take(ExecutorInput::HandBatch); // batch 1 reads (0, 1)
        for rank in 0..2 {
            exec.take(ExecutorInput::RankStep { rank }); // Map(0, 1)
            exec.take(ExecutorInput::RankStep { rank }); // Batch 1 now running on stream (done=0)
        }
        let _ = drain(&mut exec);

        // Release (0, 1) while batch 1 is STILL running on both ranks (`done=0`, `launched=1`).
        exec.take(ExecutorInput::Release { position: 0, unit: 1 });
        exec.take(ExecutorInput::RankStep { rank: 0 });
        let _ = drain(&mut exec);
        exec.take(ExecutorInput::RankStep { rank: 1 });
        let outs = drain(&mut exec);
        let stamp = match outs.as_slice() {
            [ExecutorOutput::SubmitStamped { stamp, .. }] => *stamp,
            other => fail("Stamped", &format!("expected SubmitStamped, got {other:?}")),
        };
        // X2 (`Stamped`): batch 1 is running and reads `(0, 1)` -> `stamp >= 1`.
        if stamp < 1 {
            fail(
                "Stamped",
                &format!("in-flight batch 1 reads (0,1) but release stamp was {stamp} (EndedStamp)"),
            );
        }
        // Check X4 (`Isolated`): pool cannot free unit 1 because `completed_word (0) < stamp (1)`.
        if exec.completed_word() >= stamp {
            pool_owner.remove(&0);
            pool_free.push(1);
            fail("Isolated", "pool freed unit 1 while batch 1 still running");
        }
    }

    // =========================================================================
    // X3 (`Completed` & `Rising`) + X1 (`Mapped`) + X4 (`Isolated`) —
    //    `LaunchReport` (reporting launched before DeviceEnd) &
    //    `LargestWord` (advancing word by max across ranks instead of min)
    // =========================================================================
    {
        let mut exec = Executor::new(2);
        exec.take(ExecutorInput::Map { position: 0, unit: 1 });
        exec.take(ExecutorInput::HandBatch); // batch 1
        for rank in 0..2 {
            exec.take(ExecutorInput::RankStep { rank }); // Map
            exec.take(ExecutorInput::RankStep { rank }); // Batch 1 running on stream
        }
        let _ = drain(&mut exec);

        // 8a. Neither rank has awaited batch 1 (`DeviceEnd` NOT called yet).
        // Calling `ReportEnded` must leave `word == 0` (guards `LaunchReport`).
        let w0 = exec.completed_word();
        exec.take(ExecutorInput::ReportEnded { rank: 0 });
        exec.take(ExecutorInput::ReportEnded { rank: 1 });
        let outs_pre = drain(&mut exec);
        if exec.completed_word() > 0 || !outs_pre.is_empty() || exec.check().is_err() {
            fail(
                "Completed",
                &format!(
                    "completed word rose to {} while batch 1 was still running on both ranks (LaunchReport)",
                    exec.completed_word()
                ),
            );
        }
        if exec.completed_word() < w0 {
            fail("Rising", "completed word decreased");
        }

        // 8b. Only rank 0 finishes & reports batch 1; rank 1 STILL runs batch 1.
        // Group word MUST remain 0 (min across ranks; guards `LargestWord`).
        exec.take(ExecutorInput::DeviceEnd { rank: 0 });
        exec.take(ExecutorInput::ReportEnded { rank: 0 });
        let outs_r0 = drain(&mut exec);
        if exec.completed_word() > 0 || !outs_r0.is_empty() || exec.check().is_err() {
            fail(
                "Completed",
                &format!(
                    "completed word rose to {} while rank 1 still ran batch 1 (LargestWord)",
                    exec.completed_word()
                ),
            );
        }

        // 8c. Rank 1 finishes & reports batch 1 -> word rises monotonically to 1.
        exec.take(ExecutorInput::DeviceEnd { rank: 1 });
        exec.take(ExecutorInput::ReportEnded { rank: 1 });
        let outs_r1 = drain(&mut exec);
        if outs_r1 != vec![ExecutorOutput::WordAdvanced { word: 1 }]
            || exec.completed_word() != 1
            || exec.check().is_err()
        {
            fail("Completed", "word failed to advance cleanly once all ranks ended batch 1");
        }
    }
}

fn main() {
    // The properties of every input first, then R4 of every state the runs reached.
    let runs = workloads();
    for run in &runs {
        check_run(run);
    }
    for run in &runs {
        replay_probing(run, max_tokens(run));
    }
    executor_checks();
}

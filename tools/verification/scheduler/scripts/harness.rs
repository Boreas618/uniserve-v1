use hlse_core::scheduler::{BatchSeq, Position, Rank, Sequencer, Unit, Word, merge};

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

/// The executor's parties as the engine runs them for one group (`KvExecutor.tla`): the route's
/// `Sequencer`, each rank's `Rank` beside its device table and the entries each of its open
/// batches read, the stamps of a release folded through `merge`, and the `Word` each rank
/// reports its ended number to. The tables and reads exist only in the model; they are kept here
/// to state X2 and X3 of the parties' values.
struct Group {
    sequencer: Sequencer,
    ranks: Vec<Rank>,
    tables: Vec<BTreeMap<Position, Unit>>,
    running: Vec<BTreeMap<BatchSeq, Vec<(Position, Unit)>>>,
    word: Word,
}

impl Group {
    fn new(ranks: usize) -> Self {
        Self {
            sequencer: Sequencer::new(),
            ranks: (0..ranks).map(|_| Rank::new()).collect(),
            tables: vec![BTreeMap::new(); ranks],
            running: vec![BTreeMap::new(); ranks],
            word: Word::new(ranks),
        }
    }

    /// Every rank maps `unit` at `position`.
    fn map(&mut self, position: Position, unit: Unit) {
        for table in &mut self.tables {
            table.insert(position, unit);
        }
    }

    /// The group's next batch, launched on every rank with the entries of its table.
    fn batch(&mut self) -> BatchSeq {
        let seq = self.sequencer.hand().expect("batch numbers spent");
        for r in 0..self.ranks.len() {
            if !self.ranks[r].launch(seq) {
                fail("Completed", &format!("rank {r} refused the launch of batch {seq}"));
            }
            let reads = self.tables[r].iter().map(|(&p, &u)| (p, u)).collect();
            self.running[r].insert(seq, reads);
        }
        seq
    }

    /// Every rank applies the release of `position`: the entry leaves its table and the release
    /// takes the last batch the rank launched; the stamps fold through `merge`.
    fn release(&mut self, position: Position) -> BatchSeq {
        let mut stamp: Option<BatchSeq> = None;
        for r in 0..self.ranks.len() {
            self.tables[r].remove(&position);
            let launched = self.ranks[r].launched();
            stamp = Some(stamp.map_or(launched, |s| merge(s, launched)));
        }
        stamp.unwrap()
    }

    /// Rank `r`'s batch `seq` ends, and the rank reports the number it states ended.
    fn end(&mut self, r: usize, seq: BatchSeq) {
        let Some(through) = self.ranks[r].end(seq) else {
            fail("Completed", &format!("rank {r} did not count batch {seq} open"));
        };
        self.running[r].remove(&seq);
        let before = self.word.word();
        self.word.report(r, through);
        if self.word.word() < before {
            fail("Rising", &format!("the word fell from {before} to {}", self.word.word()));
        }
        self.completed(&format!("rank {r} ended batch {seq} and reported {through}"));
    }

    /// X3 `Completed`: the word lies below every batch still running on any rank.
    fn completed(&self, ctx: &str) {
        for (r, running) in self.running.iter().enumerate() {
            if let Some(&seq) = running.keys().find(|&&seq| seq <= self.word.word()) {
                fail("Completed", &format!("{ctx}: word {} while batch {seq} still runs on rank {r}", self.word.word()));
            }
        }
    }

    /// X2 `Stamped`: a release of `(position, unit)` stamped `stamp` lies at or above every batch
    /// still running on any rank that reads its entry.
    fn stamped(&self, position: Position, unit: Unit, stamp: BatchSeq) {
        for (r, running) in self.running.iter().enumerate() {
            for (&seq, reads) in running {
                if reads.contains(&(position, unit)) && seq > stamp {
                    fail("Stamped", &format!("batch {seq} on rank {r} reads ({position},{unit}), release stamped {stamp}"));
                }
            }
        }
    }
}

fn executor_checks() {
    // S4 `Stamps` (`KvScheduler`): a release handed after batch 1, every batch of which already
    // ended, is stamped no earlier than the last batch handed before it.
    {
        let mut g = Group::new(2);
        g.map(0, 1);
        let seq = g.batch();
        g.end(0, seq);
        g.end(1, seq);

        let handed = g.sequencer.last();
        let stamp = g.release(0);
        if stamp < handed {
            fail("Stamps", &format!("release stamped {stamp} after batch {handed} was handed"));
        }
    }

    // X2 `Stamped`, X4 `Isolated`: a release applied while batch 1, which reads its entry, still
    // runs on both ranks is stamped at least 1, and the pool cannot free its unit before batch 1
    // ended everywhere.
    {
        let mut g = Group::new(2);
        g.map(0, 1);
        g.batch();
        let stamp = g.release(0);
        g.stamped(0, 1, stamp);
        if g.word.word() >= stamp {
            fail("Isolated", &format!("the pool may free unit 1 (word {}, stamp {stamp}) while batch 1 runs", g.word.word()));
        }
    }

    // X3 `Completed` and `Rising`, with batches that end out of order: every rank launches
    // batches 1 to 3, and a batch of several turns ends after batches launched behind it.
    {
        let mut g = Group::new(2);
        g.map(0, 1);
        for _ in 0..3 {
            g.batch();
        }

        // Batch 2 ends first on both ranks: nothing below batch 1 ended, so the word stays 0.
        g.end(0, 2);
        g.end(1, 2);
        // Rank 0 ends batch 1: it states 2 ended, but rank 1 still runs batch 1.
        g.end(0, 1);
        // Rank 1 ends batch 3, then 1: it states 0, then 3, and the word rises to rank 0's 2.
        g.end(1, 3);
        g.end(1, 1);
        if g.word.word() != 2 {
            fail("Completed", &format!("word {} once batches 1 and 2 ended on both ranks, expected 2", g.word.word()));
        }
        g.end(0, 3);
        if g.word.word() != 3 {
            fail("Completed", &format!("word {} once every batch ended on both ranks, expected 3", g.word.word()));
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

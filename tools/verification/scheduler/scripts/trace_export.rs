use hlse_core::executor::{BatchSeq, Position, Rank, Sequencer, Unit, Watermark, merge};

fn json_batches(batches: &[Batch]) -> String {
    let items: Vec<String> = batches
        .iter()
        .map(|b| {
            let work: Vec<String> = b.work.iter().map(|w| format!("[{},{}]", w.request.0, w.tokens)).collect();
            format!("[{},[{}]]", b.group, work.join(","))
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn json_snapshot(s: &Snapshot) -> String {
    let requests: Vec<String> = s
        .requests
        .iter()
        .map(|&(id, pending, group, in_flight, idle)| {
            let group = group.map_or("null".to_owned(), |g| g.to_string());
            format!("[{},{pending},{group},{in_flight},{idle}]", id.0)
        })
        .collect();
    let queues: Vec<String> = s
        .queues
        .iter()
        .map(|queue| {
            let batches: Vec<String> = queue
                .iter()
                .map(|(step, members)| {
                    let members: Vec<String> = members.iter().map(|m| m.0.to_string()).collect();
                    format!("[{step},[{}]]", members.join(","))
                })
                .collect();
            format!("[{}]", batches.join(","))
        })
        .collect();
    format!(
        r#"{{"requests":[{}],"queues":[{}],"step":{},"refused":{}}}"#,
        requests.join(","),
        queues.join(","),
        s.step,
        s.refused
    )
}

fn json_action(action: &Action) -> String {
    match action {
        Action::Demand(r, p) => format!(r#"{{"name":"Demand","args":[{},{p}]}}"#, r.0),
        Action::Dropped(r) => format!(r#"{{"name":"Dropped","args":[{}]}}"#, r.0),
        Action::Answer(b) => format!(r#"{{"name":"Answer","batches":{}}}"#, json_batches(b)),
        Action::PickRefused(b) => format!(r#"{{"name":"PickRefused","batches":{}}}"#, json_batches(b)),
        Action::Finish(s, g) => format!(r#"{{"name":"Finish","args":[{s},{g}]}}"#),
        Action::FinishStale(s, g) => format!(r#"{{"name":"FinishStale","args":[{s},{g}]}}"#),
        Action::Tick(now) => format!(r#"{{"name":"Tick","args":[{now}]}}"#),
    }
}

fn json_run(run: &Run) -> String {
    let events: Vec<String> = run
        .events
        .iter()
        .map(|e| format!(r#"{{"action":{},"post":{}}}"#, json_action(&e.action), json_snapshot(&e.post)))
        .collect();
    format!(
        r#"{{"name":"{}","groups":{},"budget":[{},{},{},{}],"stall":{},"events":[{}]}}"#,
        run.name,
        run.groups,
        run.budget.tokens,
        run.budget.requests,
        run.budget.queue_depth,
        run.budget.call_window,
        run.stall,
        events.join(",")
    )
}


/// A scripted run of the executor's parties for one group of two ranks, as the engine runs them
/// (`Sequencer` on the route, a `Rank` per worker thread, `merge` of a release's stamps, the
/// `Watermark` under `Sequences`), recorded as a behaviour of `KvExecutor.tla`: every event names the
/// action and its parameters with the parties' values after it (`nbatch`, how many table jobs
/// each rank applied, each rank's `launched` and `done`, what each rank reported, `ended`, and the
/// `word`), which `trace.py` makes TLC check against `KvExecutor!Next` and `ExecutorSafety`. The
/// table jobs and the ranks' tables exist only in the model; the run states them through the
/// actions it takes. Each rank interleaves its table jobs and its batches as the worker's two
/// lanes let it (`worker::queue`, "Two lanes"): a batch launches once the rank applied the table
/// jobs it reads the tables behind, and a release is applied once the rank launched the last
/// batch handed before it.
struct GroupTrace {
    sequencer: Sequencer,
    ranks: Vec<Rank>,
    word: Watermark,
    /// Per rank, what it last reported to the word (`ended`).
    reported: Vec<BatchSeq>,
    /// Per release handed (by its stamp job's index among the table jobs), each rank's stamp.
    stamps: BTreeMap<usize, Vec<BatchSeq>>,
    /// Per release handed, its position, unit and the last batch handed before it.
    releases: BTreeMap<usize, (Position, Unit, BatchSeq)>,
    /// The number of table jobs handed, and how many each rank applied.
    tables: usize,
    applied: Vec<usize>,
    /// Per batch handed, by its number from 1, the table jobs it reads the tables behind.
    needs: Vec<usize>,
    events: Vec<String>,
}

fn position_name(p: Position) -> &'static str {
    ["p1", "p2"][p as usize]
}

fn unit_name(u: Unit) -> &'static str {
    ["u1", "u2"][u as usize - 1]
}

fn rank_name(r: usize) -> &'static str {
    ["r1", "r2"][r]
}

impl GroupTrace {
    fn new() -> Self {
        Self {
            sequencer: Sequencer::new(),
            ranks: vec![Rank::new(), Rank::new()],
            word: Watermark::new(2),
            reported: vec![0, 0],
            stamps: BTreeMap::new(),
            releases: BTreeMap::new(),
            tables: 0,
            applied: vec![0, 0],
            needs: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Records `action` (its JSON fields) with the parties' values after it.
    fn record(&mut self, action: &str, fields: &str) {
        let list = |v: Vec<BatchSeq>| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let launched = list(self.ranks.iter().map(Rank::launched).collect());
        let done = list(self.ranks.iter().map(Rank::ended).collect());
        let ended = list(self.reported.clone());
        let applied = self.applied.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let comma = if fields.is_empty() { "" } else { "," };
        self.events.push(format!(
            r#"{{"action":"{action}"{comma}{fields},"nbatch":{},"applied":[{applied}],"launched":[{launched}],"done":[{done}],"ended":[{ended}],"word":{}}}"#,
            self.sequencer.last(),
            self.word.word()
        ));
    }

    /// `Allocate(p, u)`: the map of `u` at `p` is handed.
    fn allocate(&mut self, p: Position, u: Unit) {
        self.tables += 1;
        self.record("Allocate", &format!(r#""p":"{}","u":"{}""#, position_name(p), unit_name(u)));
    }

    /// `Release(p)`: the release of `p`, holding `u`, is handed to every rank to stamp behind the
    /// last batch handed.
    fn release(&mut self, p: Position, u: Unit) {
        self.tables += 1;
        self.releases.insert(self.tables, (p, u, self.sequencer.last()));
        self.stamps.insert(self.tables, Vec::new());
        self.record("Release", &format!(r#""p":"{}""#, position_name(p)));
    }

    /// `Batch(need)`: the route draws the next number for a batch that reads the tables behind
    /// the first `need` table jobs.
    fn batch(&mut self, need: usize) -> BatchSeq {
        assert!(need <= self.tables, "a batch reads behind a table job not handed");
        let seq = self.sequencer.hand().expect("batch numbers spent");
        self.needs.push(need);
        self.record("Batch", &format!(r#""need":{need}"#));
        seq
    }

    /// `Launch(r)`: rank `r` launches its next batch, which has to read the tables behind the
    /// table jobs the rank applied.
    fn launch(&mut self, r: usize) {
        let seq = self.ranks[r].launched() + 1;
        assert!(self.applied[r] >= self.needs[seq as usize - 1], "rank {r} launched batch {seq} early");
        assert!(self.ranks[r].launch(seq), "rank {r} refused batch {seq}");
        self.record("Launch", &format!(r#""r":"{}""#, rank_name(r)));
    }

    /// `Apply(r)`: rank `r` applies its next table job; a release is stamped with the rank's last
    /// launched batch, which is at or after the batch handed before it. Once every rank stamped a
    /// release, its stamps merge and it is submitted (`Submit(i)`).
    fn apply(&mut self, r: usize) {
        let index = self.applied[r] + 1;
        self.applied[r] = index;
        let launched = self.ranks[r].launched();
        if let Some(&(_, _, after)) = self.releases.get(&index) {
            assert!(launched >= after, "rank {r} applied release {index} before batch {after}");
        }
        let stamped = self.stamps.get_mut(&index).map(|stamps| {
            stamps.push(launched);
            stamps.clone()
        });
        self.record("Apply", &format!(r#""r":"{}""#, rank_name(r)));

        if let Some(stamps) = stamped.filter(|s| s.len() == self.ranks.len()) {
            let stamp = stamps.into_iter().reduce(merge).unwrap();
            let (p, u, _) = self.releases[&index];
            self.record(
                "Submit",
                &format!(r#""job":{index},"p":"{}","u":"{}","s":{stamp}"#, position_name(p), unit_name(u)),
            );
        }
    }

    /// `DeviceEnd(r, b, d)` and the report that follows: rank `r`'s batch `seq` ends and the rank
    /// states `d` ended; it reports `d` to the word, which is `Report(r)` when the reporter's
    /// number rises and changes nothing otherwise.
    fn end(&mut self, r: usize, seq: BatchSeq) -> BatchSeq {
        let through = self.ranks[r].end(seq).expect("batch not open");
        self.record("DeviceEnd", &format!(r#""r":"{}","n":{seq},"d":{through}"#, rank_name(r)));

        let (rose, _) = self.word.report(r, through);
        if rose {
            self.reported[r] = through;
            self.record("Report", &format!(r#""r":"{}""#, rank_name(r)));
        } else {
            self.record("Unchanged", "");
        }
        through
    }

    /// `Take(q)`: the pool takes the release of `p` with stamp `s` once the word reached it.
    fn take(&mut self, p: Position, u: Unit, s: BatchSeq) {
        assert!(self.word.word() >= s, "take before the word reached the stamp");
        self.record("Take", &format!(r#""p":"{}","u":"{}","s":{s}"#, position_name(p), unit_name(u)));
    }
}

fn export_executor_trace() -> String {
    let mut t = GroupTrace::new();

    // Batch 1 reads p1's entry, the first table job; p2's map, handed after it, is not one it
    // reads behind. Rank 0 launches batch 1 before it applies p2's map, rank 1 after it. p1 is
    // released behind batch 1 while batch 1 may still run, so both ranks stamp it 1, and the pool
    // takes it only once batch 1 ended on both ranks.
    t.allocate(0, 1);
    let first = t.batch(1);
    t.allocate(1, 2);
    t.release(0, 1);
    t.apply(0);
    t.launch(0);
    t.apply(0);
    t.apply(0);
    t.apply(1);
    t.apply(1);
    t.launch(1);
    t.apply(1);
    assert_eq!(t.end(0, first), 1);
    assert_eq!(t.word.word(), 0);
    assert_eq!(t.end(1, first), 1);
    assert_eq!(t.word.word(), 1);
    t.take(0, 1, 1);

    // u1 goes to p1 again and batches 2 and 3, which read p1's new entry, run on both ranks;
    // batch 2 takes several turns and ends after batch 3 on rank 0, so rank 0 states nothing new
    // ended until batch 2 ends.
    t.allocate(0, 1);
    let second = t.batch(4);
    let third = t.batch(4);
    for r in 0..2 {
        t.apply(r);
        t.launch(r);
        t.launch(r);
    }
    assert_eq!(t.end(0, third), 1);
    assert_eq!(t.end(0, second), 3);
    assert_eq!(t.word.word(), 1);
    assert_eq!(t.end(1, second), 2);
    assert_eq!(t.word.word(), 2);
    assert_eq!(t.end(1, third), 3);
    assert_eq!(t.word.word(), 3);

    format!("[{}]", t.events.join(","))
}

fn main() {
    let out_dir = std::env::args().nth(1).expect("output dir");
    let runs: Vec<String> = workloads().iter().map(json_run).collect();
    std::fs::write(format!("{out_dir}/scheduler.json"), format!("[{}]", runs.join(","))).expect("write scheduler.json");
    std::fs::write(format!("{out_dir}/executor.json"), export_executor_trace()).expect("write executor.json");
}

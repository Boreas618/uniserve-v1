use evoserve_core::scheduler::{BatchSeq, Executor, ExecutorInput, ExecutorOutput, Position, Unit};

fn json_batches(batches: &[Batch]) -> String {
    let items: Vec<String> = batches
        .iter()
        .map(|b| {
            let work: Vec<String> = b.work.iter().map(|w| format!("[{},{}]", w.request, w.tokens)).collect();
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
            format!("[{id},{pending},{group},{in_flight},{idle}]")
        })
        .collect();
    let queues: Vec<String> = s
        .queues
        .iter()
        .map(|queue| {
            let batches: Vec<String> = queue
                .iter()
                .map(|(step, members)| {
                    let members: Vec<String> = members.iter().map(|m| m.to_string()).collect();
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
        Action::Demand(r, p) => format!(r#"{{"name":"Demand","args":[{r},{p}]}}"#),
        Action::Dropped(r) => format!(r#"{{"name":"Dropped","args":[{r}]}}"#),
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


fn export_executor_trace() -> String {
    let mut exec = Executor::new(2);
    let mut events: Vec<String> = Vec::new();
    let mut owner: BTreeMap<Position, Unit> = BTreeMap::new();
    let mut pending_submitted: Vec<(Position, Unit, BatchSeq)> = Vec::new();

    let pos_name = |p: Position| if p == 0 { "p1" } else { "p2" };
    let unit_name = |u: Unit| if u == 1 { "u1" } else { "u2" };
    let rank_name = |r: u32| if r == 0 { "r1" } else { "r2" };

    // 1. Allocate(p1, u1) -> Map(0, 1)
    owner.insert(0, 1);
    exec.take(ExecutorInput::Map { position: 0, unit: 1 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Allocate","p":"{}","u":"{}","word":{},"nbatch":{}}}"#,
        pos_name(0), unit_name(1), exec.completed_word(), exec.last_batch()
    ));

    // 2. Batch (n=1)
    exec.take(ExecutorInput::HandBatch);
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Batch","word":{},"nbatch":{}}}"#,
        exec.completed_word(), exec.last_batch()
    ));

    // 3. Allocate(p2, u2) -> Map(1, 2)
    owner.insert(1, 2);
    exec.take(ExecutorInput::Map { position: 1, unit: 2 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Allocate","p":"{}","u":"{}","word":{},"nbatch":{}}}"#,
        pos_name(1), unit_name(2), exec.completed_word(), exec.last_batch()
    ));

    // 4. Release(p1) -> Stamp(id=1, p1, u1)
    let u = owner[&0];
    exec.take(ExecutorInput::Release { position: 0, unit: u });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Release","p":"{}","word":{},"nbatch":{}}}"#,
        pos_name(0), exec.completed_word(), exec.last_batch()
    ));

    // 5. Rank 0 steps through all 4 jobs (Map p1, Batch 1, Map p2, Stamp p1).
    for _ in 0..4 {
        exec.take(ExecutorInput::RankStep { rank: 0 });
        assert!(drain(&mut exec).is_empty());
        events.push(format!(
            r#"{{"action":"Step","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(0), exec.completed_word(), exec.last_batch()
        ));
    }

    // 6. Rank 1 steps through first 3 jobs (Map p1, Batch 1, Map p2), then Stamp p1 (emits SubmitStamped!).
    for s in 0..4 {
        exec.take(ExecutorInput::RankStep { rank: 1 });
        let outs = drain(&mut exec);
        events.push(format!(
            r#"{{"action":"Step","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(1), exec.completed_word(), exec.last_batch()
        ));
        if s < 3 {
            assert!(outs.is_empty());
        } else {
            match outs.as_slice() {
                [ExecutorOutput::SubmitStamped { id, position, unit, stamp }] => {
                    assert_eq!((*id, *position, *unit, *stamp), (1, 0, 1, 1));
                    pending_submitted.push((*position, *unit, *stamp));
                    events.push(format!(
                        r#"{{"action":"Submit","job_idx":4,"p":"{}","u":"{}","s":{},"word":{},"nbatch":{}}}"#,
                        pos_name(*position), unit_name(*unit), stamp, exec.completed_word(), exec.last_batch()
                    ));
                }
                other => panic!("expected SubmitStamped, got {other:?}"),
            }
        }
    }

    // 7. Rank 0 ends batch 1 and reports -> word stays 0!
    exec.take(ExecutorInput::DeviceEnd { rank: 0 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"DeviceEnd","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(0), exec.completed_word(), exec.last_batch()
    ));
    exec.take(ExecutorInput::ReportEnded { rank: 0 });
    assert!(drain(&mut exec).is_empty());
    assert_eq!(exec.completed_word(), 0);
    events.push(format!(
        r#"{{"action":"Report","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(0), exec.completed_word(), exec.last_batch()
    ));

    // 8. Rank 1 ends batch 1 and reports -> word rises to 1!
    exec.take(ExecutorInput::DeviceEnd { rank: 1 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"DeviceEnd","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(1), exec.completed_word(), exec.last_batch()
    ));
    exec.take(ExecutorInput::ReportEnded { rank: 1 });
    assert_eq!(drain(&mut exec), vec![ExecutorOutput::WordAdvanced { word: 1 }]);
    assert_eq!(exec.completed_word(), 1);
    events.push(format!(
        r#"{{"action":"Report","r":"{}","word":{},"nbatch":{}}}"#,
        rank_name(1), exec.completed_word(), exec.last_batch()
    ));

    // 9. Pool Take(p1, u1, s=1) now enabled since word=1 >= 1!
    let (tp, tu, ts) = pending_submitted.remove(0);
    assert!(exec.completed_word() >= ts);
    owner.remove(&tp);
    events.push(format!(
        r#"{{"action":"Take","p":"{}","u":"{}","s":{},"word":{},"nbatch":{}}}"#,
        pos_name(tp), unit_name(tu), ts, exec.completed_word(), exec.last_batch()
    ));

    // 10. Reuse unit u1 on p1, launch Batch 2, run on both ranks, end & advance word to 2!
    owner.insert(0, 1);
    exec.take(ExecutorInput::Map { position: 0, unit: 1 });
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Allocate","p":"{}","u":"{}","word":{},"nbatch":{}}}"#,
        pos_name(0), unit_name(1), exec.completed_word(), exec.last_batch()
    ));

    exec.take(ExecutorInput::HandBatch);
    assert!(drain(&mut exec).is_empty());
    events.push(format!(
        r#"{{"action":"Batch","word":{},"nbatch":{}}}"#,
        exec.completed_word(), exec.last_batch()
    ));

    for rank in 0..2 {
        for _ in 0..2 {
            exec.take(ExecutorInput::RankStep { rank });
            assert!(drain(&mut exec).is_empty());
            events.push(format!(
                r#"{{"action":"Step","r":"{}","word":{},"nbatch":{}}}"#,
                rank_name(rank), exec.completed_word(), exec.last_batch()
            ));
        }
        exec.take(ExecutorInput::DeviceEnd { rank });
        assert!(drain(&mut exec).is_empty());
        events.push(format!(
            r#"{{"action":"DeviceEnd","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(rank), exec.completed_word(), exec.last_batch()
        ));
        exec.take(ExecutorInput::ReportEnded { rank });
        let outs = drain(&mut exec);
        if rank == 0 {
            assert!(outs.is_empty());
        } else {
            assert_eq!(outs, vec![ExecutorOutput::WordAdvanced { word: 2 }]);
        }
        events.push(format!(
            r#"{{"action":"Report","r":"{}","word":{},"nbatch":{}}}"#,
            rank_name(rank), exec.completed_word(), exec.last_batch()
        ));
    }

    exec.check().unwrap();
    format!("[{}]", events.join(","))
}


fn main() {
    let out_dir = std::env::args().nth(1).expect("output dir");
    let runs: Vec<String> = workloads().iter().map(json_run).collect();
    std::fs::write(format!("{out_dir}/scheduler.json"), format!("[{}]", runs.join(","))).expect("write scheduler.json");
    std::fs::write(format!("{out_dir}/executor.json"), export_executor_trace()).expect("write executor.json");
}

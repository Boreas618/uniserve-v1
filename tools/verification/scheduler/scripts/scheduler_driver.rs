use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};

fn batches_of(v: &JsonValue) -> Vec<Batch> {
    v.as_arr()
        .iter()
        .map(|b| {
            let b = b.as_arr();
            Batch {
                group: b[0].as_u64() as GroupId,
                work: b[1]
                    .as_arr()
                    .iter()
                    .map(|w| Work { request: RequestId(w.as_arr()[0].as_u64()), tokens: w.as_arr()[1].as_u64() as u32 })
                    .collect(),
            }
        })
        .collect()
}

fn fault_of(v: &JsonValue) -> Fault {
    let request = RequestId(v.get("request").as_u64());
    match v.get("name").as_str() {
        "Pinned" => Fault::Pinned { request, group: v.get("group").as_u64() as GroupId },
        "BeyondPending" => Fault::BeyondPending {
            request,
            tokens: v.get("tokens").as_u64() as u32,
            pending: v.get("pending").as_u64() as u32,
        },
        other => panic!("unexpected fault {other}"),
    }
}

/// The scheduler's state against the model's: `idle` capped at `Stall + 1` and `refused` at
/// `MaxRefused`, as the model caps them.
fn assert_state(s: &Scheduler, expect: &JsonValue, stall: u32, max_refused: u64, ctx: &str) {
    s.check_invariants().unwrap_or_else(|e| panic!("{ctx}: check_invariants: {e}"));
    let got = snapshot(s);
    let requests: Vec<(RequestId, u32, Option<GroupId>, u32, u32)> = expect
        .get("requests")
        .as_arr()
        .iter()
        .map(|r| {
            let r = r.as_arr();
            let group = match &r[2] {
                JsonValue::Null => None,
                g => Some(g.as_u64() as GroupId),
            };
            (RequestId(r[0].as_u64()), r[1].as_u64() as u32, group, r[3].as_u64() as u32, r[4].as_u64() as u32)
        })
        .collect();
    let capped: Vec<_> = got.requests.iter().map(|&(id, p, g, f, idle)| (id, p, g, f, idle.min(stall + 1))).collect();
    assert_eq!(capped, requests, "{ctx}: requests (id, pending, group, inflight, idle)");
    let queues: Vec<Vec<(u64, Vec<RequestId>)>> = expect
        .get("queues")
        .as_arr()
        .iter()
        .map(|q| {
            q.as_arr()
                .iter()
                .map(|b| {
                    let b = b.as_arr();
                    (b[0].as_u64(), b[1].as_arr().iter().map(|m| RequestId(m.as_u64())).collect())
                })
                .collect()
        })
        .collect();
    let sorted: Vec<Vec<(u64, Vec<RequestId>)>> = got
        .queues
        .iter()
        .map(|q| q.iter().map(|(step, m)| { let mut m = m.clone(); m.sort(); (*step, m) }).collect())
        .collect();
    assert_eq!(sorted, queues, "{ctx}: queues");
    assert_eq!(got.step, expect.get("step").as_u64(), "{ctx}: step");
    assert_eq!(got.refused.min(max_refused), expect.get("refused").as_u64(), "{ctx}: refused");
    let ready: Vec<RequestId> = expect.get("ready").as_arr().iter().map(|r| RequestId(r.as_u64())).collect();
    assert_eq!(got.ready, ready, "{ctx}: Ready");
}

struct SchedulerTraceState {
    scheduler: Scheduler,
    launched: BTreeMap<GroupId, VecDeque<Launch>>,
}

struct SchedulerReplay {
    groups: u32,
    budget: Budget,
    stall: u32,
    max_refused: u64,
    launches: usize,
}

impl TraceReplay for SchedulerReplay {
    type State = SchedulerTraceState;

    fn has_init_step(&self) -> bool {
        false
    }

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        _steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        SchedulerTraceState {
            scheduler: Scheduler::new(self.groups, self.budget, self.stall),
            launched: BTreeMap::new(),
        }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let s = &mut state.scheduler;
        let launched = &mut state.launched;
        let input = step.step.get("input");
        let ctx = step.context();

        let before = snapshot(s);
        let outputs = match input.get("kind").as_str() {
            "init" => Vec::new(),
            "demand" => {
                s.take(Input::PendingPositions {
                    request: RequestId(input.get("request").as_u64()),
                    pending: input.get("pending").as_u64() as u32,
                });
                drain(s)
            }
            "dropped" => {
                s.take(Input::Dropped { request: RequestId(input.get("request").as_u64()) });
                drain(s)
            }
            "decide" | "refuse" => {
                let batches = batches_of(input.get("batches"));
                assert!(lends(s, &batches), "{ctx}: the decision lends no answer {batches:?}");
                let mut lent = true;
                s.dispatch(|requests, groups| picks(requests, groups, &batches, &mut lent));
                drain(s)
            }
            "finish" => {
                let group = input.get("group").as_u64() as GroupId;
                let launch = launched
                    .get_mut(&group)
                    .and_then(|q| q.pop_front())
                    .unwrap_or_else(|| panic!("{ctx}: no batch in flight on group {group}"));
                assert_eq!(launch.step(), input.get("step").as_u64(), "{ctx}: the oldest launch's step");
                s.take(launch.finished());
                drain(s)
            }
            "stale" => {
                s.take(recorded::finished(input.get("step").as_u64(), input.get("group").as_u64() as GroupId));
                drain(s)
            }
            other => panic!("{ctx}: unknown input {other}"),
        };

        // The outputs the model's step gives, item for item.
        let mut expected: Vec<Out> = Vec::new();
        match input.get("kind").as_str() {
            "decide" => {
                if let JsonValue::Int(r) = input.get("stalled") {
                    let id = RequestId(*r as u64);
                    let idle = before.request(id).map_or(0, |r| r.3);
                    expected.push(Out::Fault(Fault::Stalled { request: id, steps: idle + 1 }));
                }
                for batch in batches_of(input.get("batches")) {
                    expected.push(Out::Launch(input.get("step").as_u64(), batch));
                }
            }
            "refuse" => expected.push(Out::Fault(fault_of(input.get("fault")))),
            _ => {}
        }
        let mut got: Vec<Out> = Vec::new();
        for output in outputs {
            match output {
                Output::Launch(launch) => {
                    got.push(Out::Launch(launch.step(), launch.batch().clone()));
                    self.launches += 1;
                    launched.entry(launch.group()).or_default().push_back(launch);
                }
                Output::Fault(fault) => got.push(Out::Fault(fault)),
            }
        }
        assert_eq!(got, expected, "{ctx}: outputs");

        assert_state(s, step.step.get("expect"), self.stall, self.max_refused, &ctx);
        StepAction::Continue
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JsonValue::parse(&raw).expect("parse JSON");
    let replay = SchedulerReplay {
        groups: root.get("groups").as_u64() as u32,
        budget: Budget {
            tokens: root.get("tokens").as_u64() as u32,
            requests: root.get("works").as_u64() as u32,
            queue_depth: root.get("queue_depth").as_u64() as u32,
            call_window: root.get("call_window").as_u64() as u32,
        },
        stall: root.get("stall").as_u64() as u32,
        max_refused: root.get("max_refused").as_u64(),
        launches: 0,
    };
    let mut driver = ReplayDriver::new(replay);
    let report = driver.run(&root);
    let state = driver.into_inner();
    let actions: Vec<String> = report.actions.iter().map(|(a, n)| format!("{a} {n}")).collect();
    println!(
        "ok    tlc->rust scheduler {}: {} traces, {} steps ({}), {} launches, 0 mismatches",
        report.config,
        report.traces,
        report.steps,
        actions.join(", "),
        state.launches,
    );
}

/// An output as the replay compares it: a launch's step and batch, or a fault.
#[derive(Debug, PartialEq)]
enum Out {
    Launch(u64, Batch),
    Fault(Fault),
}

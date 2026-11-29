//! The schedule a scheduler calls: the
//! deployment's module covers the built-in one at `"schedule"`, a switch serves a generation's
//! module from the next step and a rollback the one it replaced, and a schedule that traps is the
//! package's fault: the scheduler serves the kept or a fresh instance, and a fresh instance that
//! faults again before it decides a step fails it. A value the interface refuses is counted and
//! forms nothing; on trial the kept schedule serves again. A waiting request the schedule's
//! `reject` names ends rejected before the step's `pick`, and a rejection the interface refuses
//! rejects nothing. A prompt the schedule names behind pipelined decodes in every step is computed
//! between them, where the group's queue holds one more batch only. Requests that wait together
//! for a slot enter it in the order the schedule's answer names them.
//!
//! The deployment's module is `tests/deployment` (`Ranked`): requests by priority, faulting on
//! and rejecting the priorities its cases name.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use engine::scheduler::{Message, Output};
use proto::request::{Event, FinishReason, RejectionKind, RequestId};

use crate::harness::{Deployment, Harness, builtins, token};

/// The priority of a request `Ranked` panics on, and of one it asks a token too many of.
const TRAP: i32 = -1;
const EXCESS: i32 = -2;

/// The priority of a request `Ranked` rejects while it waits, panicking should `pick` be lent
/// it.
const REJECTED: i32 = -3;

/// The suite's deployment module, built once for wasm32 with the cargo that runs the suite.
pub(crate) fn ranked() -> registry::Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();

    let bytes = BYTES.get_or_init(|| {
        let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("packages");
        let build = Command::new(env!("CARGO"))
            .args(["build", "--release", "--offline", "--quiet"])
            .args(["--target", "wasm32-unknown-unknown"])
            .args(["--package", "testkit-deployment"])
            .arg("--target-dir")
            .arg(&target)
            .output()
            .expect("cargo runs");
        assert!(
            build.status.success(),
            "building the deployment: {}",
            String::from_utf8_lossy(&build.stderr)
        );

        std::fs::read(target.join("wasm32-unknown-unknown/release/testkit-deployment.wasm"))
            .expect("the build wrote the module")
    });
    registry::Module::new(bytes).expect("the module compiles")
}

/// The module of the deployment `tests/deployments/reclaim`, whose schedule is the package
/// `reclaim` (`packages/schedules/reclaim`), built once for wasm32 with the cargo that runs the
/// suite.
pub(crate) fn reclaim() -> registry::Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();

    let bytes = BYTES.get_or_init(|| {
        let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("deployments");
        // The test deployments are a workspace of their own beside this suite's crate.
        let manifest =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../deployments/Cargo.toml");
        let build = Command::new(env!("CARGO"))
            .args(["build", "--release", "--offline", "--quiet"])
            .args(["--target", "wasm32-unknown-unknown"])
            .args(["--package", "deployment-reclaim"])
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target)
            .output()
            .expect("cargo runs");
        assert!(
            build.status.success(),
            "building the deployment: {}",
            String::from_utf8_lossy(&build.stderr)
        );

        std::fs::read(target.join("wasm32-unknown-unknown/release/deployment-reclaim.wasm"))
            .expect("the build wrote the module")
    });
    registry::Module::new(bytes).expect("the module compiles")
}

/// Which of `low` (priority 5) and `high` (priority 1), submitted together in that order to a
/// deployment whose steps hold one request, the serving schedule's `pick` serves first: `low` by
/// arrival, `high` by priority.
fn served_first(harness: &mut Harness, (low, high): (u64, u64)) -> RequestId {
    let mut low = token(low, 6, 2);
    low.priority = 5;
    let mut high = token(high, 6, 2);
    high.priority = 1;
    let skip = harness.batches().len();
    let (low, high) = (harness.submit(low), harness.submit(high));
    harness.settle(300);
    let batches = harness.batches().into_iter().skip(skip);
    let mut carried = batches.flat_map(|batch| batch.requests);
    let first = carried.find(|id| *id == low || *id == high);
    first.expect("both requests are served")
}

/// Switches to the schedule of `module` over the built-in packages as a generation's switch does:
/// `Prepare` hands out what the scheduler's schedules are instantiated over, the schedule is
/// instantiated from it beside the scheduler (`Preparation::prepare`), and `SetSchedule` serves
/// it from the next step. Returns the switch's reply, or the preparation's refusal.
fn switch(harness: &mut Harness, module: Option<registry::Module>) -> Result<(), String> {
    let (asked, preparation) = crossbeam_channel::bounded(1);
    harness.apply(Message::Prepare(asked));
    let prepared = preparation
        .try_recv()
        .unwrap()
        .prepare(builtins().clone(), module)
        .map_err(|fault| fault.to_string())?;

    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::SetSchedule(Box::new(prepared), reply));
    replied
        .try_recv()
        .unwrap()
        .map_err(|error| error.to_string())
}

/// Sends `RollbackSchedule` and returns its reply.
fn rollback(harness: &mut Harness) -> Result<(), String> {
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::RollbackSchedule(reply));
    replied
        .try_recv()
        .unwrap()
        .map_err(|error| error.to_string())
}

/// The faults the scheduler reported serving another instance for, in order.
fn rolled_back(harness: &Harness) -> Vec<String> {
    harness
        .outputs()
        .iter()
        .filter_map(|output| match output {
            Output::ScheduleRolledBack(fault) => Some(fault.clone()),
            _ => None,
        })
        .collect()
}

/// The built-in schedule picks the ready requests by arrival; a deployment's module that
/// registers a schedule covers it, here one that picks by priority.
#[test]
fn a_deployments_schedule_covers_the_built_in_one() {
    let mut built_in = Deployment::tokens().batch(1, 64).build();
    assert_eq!(served_first(&mut built_in, (1, 2)), RequestId(1));

    let mut deployed = Deployment::tokens().batch(1, 64).schedule(ranked()).build();
    assert_eq!(served_first(&mut deployed, (1, 2)), RequestId(2));
    assert_eq!(deployed.failure(), None);
}

/// Which of `low` (priority 5) and `high` (priority 1) the serving schedule admits first when
/// both arrive, in that order, while a request of priority 0 holds the deployment's one slot:
/// `low` by arrival, `high` by priority.
fn admitted_first(harness: &mut Harness, (holder, low, high): (u64, u64, u64)) -> RequestId {
    let holder = harness.submit(token(holder, 6, 8));
    harness.run_until(100, |harness| !harness.tokens(holder).is_empty());
    assert!(!harness.tokens(holder).is_empty(), "{}", harness.summary());

    let mut low = token(low, 6, 2);
    low.priority = 5;
    let mut high = token(high, 6, 2);
    high.priority = 1;
    let skip = harness.batches().len();
    let (low, high) = (harness.submit(low), harness.submit(high));
    harness.settle(300);

    assert_eq!(harness.tokens(low).len(), 2, "{}", harness.summary());
    assert_eq!(harness.tokens(high).len(), 2, "{}", harness.summary());
    let batches = harness.batches().into_iter().skip(skip);
    let mut carried = batches.flat_map(|batch| batch.requests);
    let first = carried.find(|id| *id == low || *id == high);
    first.expect("both requests are served")
}

/// Requests that wait together for a slot enter it in the order the serving schedule's answer
/// names them, as any waiting request's admission is the schedule's: with the one slot held, the
/// built-in schedule admits the earlier arrival first and a deployment's schedule that ranks by
/// priority the higher priority, whatever the arrival order.
#[test]
fn requests_waiting_for_a_slot_enter_in_the_schedules_order() {
    let mut built_in = Deployment::tokens().slots(1).build();
    assert_eq!(admitted_first(&mut built_in, (1, 2, 3)), RequestId(2));
    assert_eq!(built_in.failure(), None);

    let mut deployed = Deployment::tokens().slots(1).schedule(ranked()).build();
    assert_eq!(admitted_first(&mut deployed, (1, 2, 3)), RequestId(3));
    assert_eq!(deployed.failure(), None);
}

/// A switch serves the generation's module from the next step on, keeping the schedule it
/// replaced; a rollback serves that one again, and keeps nothing to roll back to after it.
#[test]
fn a_switch_serves_the_new_schedule_and_a_rollback_the_one_it_replaced() {
    let mut harness = Deployment::tokens().batch(1, 64).build();
    switch(&mut harness, Some(ranked())).unwrap();
    assert_eq!(served_first(&mut harness, (1, 2)), RequestId(2));

    rollback(&mut harness).unwrap();
    assert_eq!(served_first(&mut harness, (3, 4)), RequestId(3));
    assert!(rollback(&mut harness).is_err(), "nothing is kept");
}

/// A schedule that traps while a trial keeps the one it replaced is replaced by that one, which
/// serves on: the request it trapped on is computed by the kept schedule, and the generation's
/// rollback that follows the fault finds it serving.
#[test]
fn a_trap_of_a_switched_schedule_serves_the_kept_one() {
    let mut harness = Deployment::tokens().build();
    switch(&mut harness, Some(ranked())).unwrap();
    let mut trapping = token(1, 6, 3);
    trapping.priority = TRAP;
    let id = harness.submit(trapping);
    harness.settle(200);

    let faults = rolled_back(&harness);
    assert_eq!(faults.len(), 1, "{faults:?}");
    assert!(faults[0].contains("instance ended"), "{faults:?}");
    assert_eq!(harness.tokens(id).len(), 3);
    assert_eq!(harness.failure(), None);
    assert_eq!(rollback(&mut harness), Ok(()));
}

/// A value the interface refuses forms nothing of the step it was returned for and leaves the
/// serving instance whole: outside a trial it is counted (`schedule_refusals`) and the serving
/// schedule is asked again at the next step, so a schedule that keeps returning it serves nothing
/// and the scheduler keeps running, rolling nothing back.
#[test]
fn an_illegal_value_is_refused_and_the_serving_schedule_is_asked_again() {
    let mut harness = Deployment::tokens().schedule(ranked()).build();
    let mut excess = token(1, 6, 3);
    excess.priority = EXCESS;
    let id = harness.submit(excess);
    for _ in 0..20 {
        harness.step();
    }

    // Each report counts the refusals of its interval.
    harness.next_report();
    let reports = harness.reports().into_iter();
    let refused: u64 = reports.map(|report| report.schedule_refusals).sum();
    assert!(refused > 1, "{refused} refusals");
    assert!(rolled_back(&harness).is_empty());
    assert_eq!(harness.failure(), None);
    assert!(harness.tokens(id).is_empty());
}

/// A schedule whose every answer names a request it is refused for passes that request over in
/// every step: once the request has been passed over for longer than the starvation bound while
/// its group had room, the serving schedule is unregistered for the fault (the stall is named),
/// and the built-in schedule it covered serves the request to its end.
#[test]
fn a_request_every_answer_passes_over_is_served_by_the_covered_schedule_past_the_bound() {
    let mut harness = Deployment::tokens().schedule(ranked()).build();
    harness.tune(|tuning| tuning.starvation_timeout = Duration::from_millis(50));
    let mut excess = token(1, 6, 3);
    excess.priority = EXCESS;
    let id = harness.submit(excess);

    let started = Instant::now();
    while harness.terminal(id).is_none() && started.elapsed() < Duration::from_secs(10) {
        harness.step();
        std::thread::sleep(Duration::from_millis(5));
    }

    assert_eq!(harness.tokens(id).len(), 3, "{}", harness.summary());
    let faults = rolled_back(&harness);
    assert_eq!(faults.len(), 1, "{faults:?}");
    assert!(
        faults[0].contains("stalled ready request 1 past starvation_timeout"),
        "{faults:?}"
    );
    assert_eq!(harness.failure(), None);
}

/// Request `id` of `priority`, a prompt of six tokens that generates three.
fn ranked_token(id: u64, priority: i32) -> proto::request::GenerationRequest {
    let mut request = token(id, 6, 3);
    request.priority = priority;
    request
}

/// A waiting request the schedule's `reject` names ends with a rejection of kind `Rejected` and
/// never reaches `pick`, which would trap on it; the request beside it is served whole, and
/// nothing is refused or rolled back.
#[test]
fn a_request_the_schedule_rejects_ends_rejected_before_any_pick() {
    let mut harness = Deployment::tokens().schedule(ranked()).build();
    let served = harness.submit(ranked_token(1, 0));
    let rejected = harness.submit(ranked_token(2, REJECTED));
    harness.settle(200);

    let events = harness.events(rejected);
    let [Event::Rejected { kind, .. }] = &events[..] else {
        panic!("the rejected request's events: {events:?}");
    };
    assert_eq!(*kind, RejectionKind::Rejected);
    assert_eq!(harness.tokens(served).len(), 3);

    harness.next_report();
    let refused: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.schedule_refusals)
        .sum();
    assert_eq!(refused, 0);
    assert!(rolled_back(&harness).is_empty());
    assert_eq!(harness.failure(), None);
}

/// A schedule that names a running request's prompt behind the decodes of an earlier request
/// in every step has both computed on a device that keeps each batch through the step after it,
/// where the group's queue holds one more batch only: the prompt's chunks run between the
/// decodes, and its request ends while the earlier one still decodes, rather than waiting for
/// the earlier request's last token or the starvation bound (SD §3.4, §7.2 "Starvation bound").
#[test]
fn a_prompt_named_behind_pipelined_decodes_is_computed_between_them() {
    let mut harness = Deployment::tokens()
        .batch(8, 32)
        .chunk(8)
        .schedule(ranked())
        .build();
    harness.fake.hold();
    let decoding = harness.submit(token(1, 4, 40));
    for _ in 0..20 {
        if harness.tokens(decoding).len() >= 2 {
            break;
        }
        harness.step_slow();
    }
    let decoded = harness.tokens(decoding).len();

    // `Ranked` names the decode first, by arrival, and the prompt of five chunks after it.
    let prompt = harness.submit(token(2, 40, 2));
    for _ in 0..100 {
        if harness.terminal(prompt).is_some() {
            break;
        }
        harness.step_slow();
    }
    assert!(
        harness.finished_with(prompt, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert!(harness.terminal(decoding).is_none(), "it still decodes");
    assert!(
        harness.tokens(decoding).len() > decoded,
        "it decoded beside the prompt"
    );

    harness.fake.resume();
    harness.settle(200);
    assert_eq!(harness.tokens(decoding).len(), 40);
    assert_eq!(harness.tokens(prompt).len(), 2);
    assert_eq!(harness.failure(), None);
}

/// Benchmarks the real engine scheduler thread (`engine::scheduler::Scheduler::step`) over
/// `InProcessPool` + real `QueuePair` + built-in wasm `arrival` schedule.
#[test]
#[ignore]
fn bench_engine_scheduler_step_latency() {
    use std::time::Instant;

    let mut report = std::collections::BTreeMap::new();
    for &(label, batch, steps) in &[
        ("engine_sched_b1", 1usize, 500usize),
        ("engine_sched_b16", 16, 400),
        ("engine_sched_b64", 64, 300),
    ] {
        let mut harness = Deployment::tokens()
            .slots((batch as u32).max(4))
            .batch((batch as u32).max(4), (batch as u32 * 8).max(64))
            .kv_units((batch as u32 * 64).max(256))
            .build();
        for i in 1..=(batch as u64) {
            harness.submit(token(i, 8, steps + 32));
        }
        // Warmup prefill + initial decode steps.
        for _ in 0..20 {
            harness.step();
        }
        let mut samples = Vec::with_capacity(steps);
        for _ in 0..steps {
            // Measure just the scheduler thread's own `step()` call (not pool/fake executor).
            harness.pump_inputs();
            let t0 = Instant::now();
            harness.scheduler_step_only();
            samples.push(t0.elapsed().as_nanos());
        }
        samples.sort_unstable();
        let n = samples.len().max(1);
        let mean = samples.iter().sum::<u128>() as f64 / n as f64;
        report.insert(
            label,
            serde_json::json!({
                "batch": batch,
                "steps": steps,
                "mean_ns": mean,
                "p50_ns": samples[n / 2],
                "p95_ns": samples[(n * 95) / 100],
                "p99_ns": samples[(n * 99) / 100],
                "max_ns": *samples.last().unwrap_or(&0),
            }),
        );
    }
    let json = serde_json::to_string_pretty(&report).unwrap();
    println!("ENGINE_BENCH_JSON_START\n{json}\nENGINE_BENCH_JSON_END");
    if let Ok(path) = std::env::var("ENGINE_BENCH_OUT") {
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, json).unwrap();
    }
}

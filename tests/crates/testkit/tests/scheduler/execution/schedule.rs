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
use std::time::Duration;

use engine::scheduler::{Message, Output};
use proto::request::{Event, FinishReason, RejectionKind, RequestId};

use crate::harness::{Deployment, Harness, builtins, token};

/// The priority of a request `Ranked` panics on, and of one it asks a token too many of.
const TRAP: i32 = -1;
const EXCESS: i32 = -2;

/// The priority of a request `Ranked` rejects while it waits, panicking should `pick` be lent
/// it.
const REJECTED: i32 = -3;

/// The rustc beside the cargo that compiled this suite, which compiles every crate of the suite's
/// deployment builds: the rustc on the `PATH` is rustup's proxy, which picks its toolchain by the
/// working directory and the host's default when the suite runs outside `cargo test`, and could
/// build host dependencies with another release than the one that later reads them.
fn cargo_rustc() -> PathBuf {
    PathBuf::from(env!("CARGO")).with_file_name("rustc")
}

/// The suite's deployment module, built once for wasm32 with the cargo that runs the suite.
pub(crate) fn ranked() -> registry::Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();

    let bytes = BYTES.get_or_init(|| {
        let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("packages");
        let build = Command::new(env!("CARGO"))
            .env("RUSTC", cargo_rustc())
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

/// The module of the deployment `tests/deployments/reclaim`, whose schedule is
/// `schedules::reclaim` (`packages/schedules`), built once for wasm32 with the cargo that runs
/// the suite.
pub(crate) fn reclaim() -> registry::Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();

    let bytes = BYTES.get_or_init(|| {
        let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("deployments");
        // The test deployments are a workspace of their own beside this suite's crate.
        let manifest =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../deployments/Cargo.toml");
        let build = Command::new(env!("CARGO"))
            .env("RUSTC", cargo_rustc())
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
    harness.tune(|tuning| tuning.starvation_timeout = Some(Duration::from_millis(50)));
    let mut excess = token(1, 6, 3);
    excess.priority = EXCESS;
    let id = harness.submit(excess);

    for _ in 0..100 {
        if harness.terminal(id).is_some() {
            break;
        }
        harness.advance(Duration::from_millis(10));
        harness.step();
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

/// A schedule that names a running request's prompt behind the decodes of an earlier request in
/// every step has both computed on a device that keeps each batch through the step after it, where
/// the group's queue holds one more batch only: the prompt's chunks run between the decodes, and
/// its request ends while the earlier one still decodes, rather than waiting for the earlier
/// request's last token or the starvation bound.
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

/// Opaque handler-defined `GenerationRequest::extras` flow unmodified into `Schedule::reject`,
/// `Schedule::pick`, and `Model::next`, and a single speculating deployment serves concurrent
/// requests with distinct `(function, positions)` step widths (`1` on `decode`, `2` and `4` on
/// `verify`) without over-launching past `max_und_tokens`.
#[test]
fn opaque_request_extras_reach_schedule_and_model_next_with_variable_step_widths() {
    // 1. `Schedule::reject` and `Schedule::pick` read opaque extras across groups.
    //    On a 2-group deployment (`A`, `B`), a lone request defaults to group `A`; adding opaque
    //    `route_group = "1"` causes `Ranked::pick` to route the lone request to group `B` instead.
    let mut default_group = Deployment::tokens().copies(2).schedule(ranked()).build();
    let mut dropped = token(1, 6, 3);
    dropped
        .extras
        .insert("reject_tag".to_owned(), "drop".to_owned());
    let group_zero = token(2, 6, 3);

    let dropped_id = default_group.submit(dropped);
    let group_zero_id = default_group.submit(group_zero);
    default_group.settle(200);

    assert!(
        matches!(
            default_group.events(dropped_id).as_slice(),
            [Event::Rejected {
                kind: RejectionKind::Rejected,
                ..
            }]
        ),
        "request carrying reject_tag=drop must be rejected by Schedule::reject: {:?}",
        default_group.events(dropped_id)
    );
    assert!(default_group.finished_with(group_zero_id, FinishReason::MaxTokens));
    assert!(
        default_group
            .batches_of(group_zero_id)
            .iter()
            .all(|batch| batch.group == crate::harness::A),
        "lone request without route_group extra must run on group A: {:?}",
        default_group
            .batches_of(group_zero_id)
            .iter()
            .map(|batch| batch.group)
            .collect::<Vec<_>>()
    );

    let mut routed_group = Deployment::tokens().copies(2).schedule(ranked()).build();
    let mut group_one = token(3, 6, 3);
    group_one
        .extras
        .insert("route_group".to_owned(), "1".to_owned());
    let group_one_id = routed_group.submit(group_one);
    routed_group.settle(200);

    assert!(routed_group.finished_with(group_one_id, FinishReason::MaxTokens));
    assert!(
        routed_group
            .batches_of(group_one_id)
            .iter()
            .any(|batch| batch.group == crate::harness::B)
            && routed_group
                .batches_of(group_one_id)
                .last()
                .is_some_and(|batch| batch.group == crate::harness::B),
        "route_group=1 extra must route request to group B via Schedule::pick: {:?}",
        routed_group
            .batches_of(group_one_id)
            .iter()
            .map(|batch| batch.group)
            .collect::<Vec<_>>()
    );

    // 2. Single speculating deployment (`draft_tokens = 3`, serving `prefill`, `decode`, `verify`)
    //    serves concurrent requests choosing width 1 (`decode`), width 2 (`verify`), and width 4
    //    (`verify`) via `Model::next` reading `request.extra("step_width")`.
    let mut adaptive = Deployment::tokens()
        .speculative(3)
        .slots(4)
        .queue_depth(2)
        .schedule(ranked())
        .adaptive_model()
        .build();

    let mut width_one = token(10, 8, 2);
    width_one
        .extras
        .insert("step_width".to_owned(), "1".to_owned());
    let mut width_two = token(11, 8, 6);
    width_two
        .extras
        .insert("step_width".to_owned(), "2".to_owned());
    let mut width_four = token(12, 8, 8);
    width_four
        .extras
        .insert("step_width".to_owned(), "4".to_owned());

    let id1 = adaptive.submit(width_one);
    let id2 = adaptive.submit(width_two);
    let id4 = adaptive.submit(width_four);
    adaptive.settle(300);

    assert!(
        adaptive.finished_with(id1, FinishReason::MaxTokens),
        "width-1 request failed: {}",
        adaptive.summary()
    );
    assert!(
        adaptive.finished_with(id2, FinishReason::MaxTokens),
        "width-2 request failed: {}",
        adaptive.summary()
    );
    assert!(
        adaptive.finished_with(id4, FinishReason::MaxTokens),
        "width-4 request failed: {}",
        adaptive.summary()
    );
    assert_eq!(adaptive.tokens(id1).len(), 2);
    assert_eq!(adaptive.tokens(id2).len(), 6);
    assert_eq!(adaptive.tokens(id4).len(), 8);

    // Width-1 request runs on `decode` (0 `verify` batches) and never over-launches past budget 2.
    assert!(
        adaptive.batches_of_function(id1, "verify").is_empty(),
        "width-1 request must dispatch to decode rather than verify"
    );
    let decode_batches = adaptive.batches_of_function(id1, "decode");
    assert_eq!(
        decode_batches.len(),
        1,
        "1 prompt-ending prefill + 1 decode step meets max_und_tokens=2 without over-launching"
    );

    // Width-2 request runs `verify` batches with row span == 2 (< 1 + draft_tokens = 4).
    let verify2 = adaptive.batches_of_function(id2, "verify");
    assert!(!verify2.is_empty(), "width-2 request must run verify steps");
    for batch in &verify2 {
        let span = crate::harness::row_span(batch, id2).expect("row span for width-2 verify");
        assert_eq!(
            span.len(),
            2,
            "width-2 request verify row must hold 2 positions, got {span:?}"
        );
    }

    // Width-4 request runs `verify` batches with row span == 4 on the exact same deployment.
    let verify4 = adaptive.batches_of_function(id4, "verify");
    assert!(!verify4.is_empty(), "width-4 request must run verify steps");
    for batch in &verify4 {
        let span = crate::harness::row_span(batch, id4).expect("row span for width-4 verify");
        assert_eq!(
            span.len(),
            4,
            "width-4 request verify row must hold 4 positions, got {span:?}"
        );
    }
    assert_eq!(adaptive.failure(), None);
}

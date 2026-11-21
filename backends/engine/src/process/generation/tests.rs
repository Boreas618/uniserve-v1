//! The generation update's jobs over the parts of a serving engine on the meta device
//! (`operations::tests::Node`), whose rank serves generation 1 of no kernel.

use std::sync::Arc;

use crate::worker::completion::Status;

use super::{
    IDLE, commit, reclaim_at_boundary, reclaim_local, rollback, shadow as shadow_pass, switch,
};
use crate::executor::Shadow;
use crate::executor::tests::{Behaviour, GROUP, behaving, decode};
use crate::process::epoch::ask;
use crate::process::operations::tests::Node;
use crate::scheduler::Message;
use testkit::LONG;

/// The generation every rank's graphs serve, in rank order.
fn serving(node: &Node) -> Vec<u64> {
    node.workers
        .iter()
        .map(|worker| {
            worker
                .call("reading the generation the rank serves", |runners| {
                    Ok(runners[0].graphs().generation())
                })
                .unwrap()
        })
        .collect()
}

/// Whether every rank prepares `generation` beside the one it serves, which it refuses while
/// another update is prepared or on trial. A rank that prepared it is left preparing it.
fn prepares(node: &Node, generation: u64) -> bool {
    node.workers.iter().all(|worker| {
        let submission = worker
            .prepare(
                Arc::new(crate::modules::kernels::generation(generation)),
                crate::worker::Change::Kernels,
            )
            .unwrap();
        matches!(submission.wait_timeout(LONG), Some(Status::Success(_)))
    })
}

/// Whether every rank holds one generation: it prepares another beside it, which is then given
/// back.
fn holds_one(node: &Node) -> bool {
    let steady = prepares(node, 99);
    for worker in &node.workers {
        let rolled = worker.rollback(99).unwrap();
        assert!(matches!(
            rolled.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
    }
    steady
}

/// Whether some scheduler keeps a schedule to roll back to. Asked of a scheduler that keeps
/// none, the rollback is refused and changes nothing.
fn keeps_a_schedule(node: &Node) -> bool {
    let replies = ask(&node.schedulers, Message::RollbackSchedule).unwrap();
    replies.iter().any(Result::is_ok)
}

/// A deployment's module whose `main` traps: no registry of it is made.
fn trapping() -> registry::Module {
    let text = format!(
        r#"(module
        (@custom "uniserve_abi" "{}")
        (memory (export "memory") 1)
        (func (export "uniserve_alloc") (param i32) (result i32) i32.const 0)
        (func (export "uniserve_free") (param i32 i32))
        (func (export "uniserve_invoke") (param i32 i32 i32 i32 i32) (result i64) i64.const 0)
        (func (export "main") (param i32 i32) (result i32) unreachable))"#,
        uniserve::abi::IDENTITY,
    );
    registry::Module::new(&wat::parse_str(&text).unwrap()).unwrap()
}

/// The modules of a generation that serves the source tree's built-in packages and `module`.
fn modules(module: Option<registry::Module>) -> (registry::Module, Option<registry::Module>) {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    (builtins.clone(), module)
}

/// The node with generation 2 switched to: on trial, generation 1 kept.
fn on_trial() -> Node {
    let node = Node::start();
    assert!(prepares(&node, 2));
    let switching = switch(
        &node.schedulers,
        Some(&node.route),
        &node.workers,
        &node.served,
        (2, Box::new(drop)),
        &modules(None),
        None,
    )
    .unwrap();
    // Every bucket switched with the generation: nothing goes on during the trial.
    if let Some(switching) = switching {
        switching.finish().unwrap();
    }
    node
}

#[test]
fn a_switch_moves_the_schedulers_and_every_worker_to_the_generation() {
    let node = on_trial();

    assert_eq!(node.served.kernels(), 2);
    assert_eq!(serving(&node), [2]);
    // Generation 1 is kept for the trial: no other update is prepared beside it.
    assert!(!holds_one(&node));
}

#[test]
fn a_commit_leaves_the_generation_on_trial_alone() {
    let node = on_trial();

    commit(
        &node.schedulers,
        Some(&node.route),
        (&node.workers, &node.binding),
        2,
    )
    .unwrap();
    assert_eq!(node.served.kernels(), 2);
    assert_eq!(serving(&node), [2]);
    assert!(holds_one(&node));
    assert!(!keeps_a_schedule(&node));
}

#[test]
fn a_rollback_leaves_the_kept_generation_alone() {
    let node = on_trial();

    rollback(
        &node.schedulers,
        Some(&node.route),
        (&node.workers, &node.binding),
        &node.served,
        (2, 1),
        None,
    )
    .unwrap();
    assert_eq!(node.served.kernels(), 1);
    assert_eq!(serving(&node), [1]);
    assert!(holds_one(&node));
    assert!(!keeps_a_schedule(&node));
}

#[test]
fn a_schedule_a_scheduler_refuses_rolls_the_switch_back() {
    let node = Node::start();
    assert!(prepares(&node, 2));

    let refused = modules(Some(trapping()));
    let failed = switch(
        &node.schedulers,
        Some(&node.route),
        &node.workers,
        &node.served,
        (2, Box::new(drop)),
        &refused,
        None,
    );
    assert!(failed.is_err());

    // Generation 1 serves alone, under the schedule it had, and the batches carry it.
    assert_eq!(node.served.kernels(), 1);
    assert_eq!(serving(&node), [1]);
    assert!(holds_one(&node));
    assert!(!keeps_a_schedule(&node));
}

#[test]
fn boundary_reclamation_succeeds_on_meta_workers_without_blocking() {
    let node = Node::start();
    reclaim_local(&node.workers).unwrap();
    reclaim_at_boundary(&node.schedulers, &node.workers, &node.binding).unwrap();
    // Empty schedulers (peer process) is a no-op outside the scheduler node's boundary.
    reclaim_at_boundary(&[], &node.workers, &node.binding).unwrap();
}

/// A node's route over its ranks of `GROUP`, the ranks, and the batches every rank paired.
type Ranks = (
    Arc<crate::executor::Route>,
    Vec<Arc<crate::worker::Worker>>,
    Arc<std::sync::Mutex<Vec<u64>>>,
);

/// Ranks of `GROUP` on the meta device, each forming `sequence` as the steps of its own and
/// failing the paired forward of a batch of `refused` rows on rank `refusing`, with generation
/// 2 prepared beside the serving one; the batches every rank paired are recorded.
fn preparing(
    ranks: usize,
    sequence: &[crate::batch::Batch],
    (refusing, refused): (usize, Option<u32>),
) -> Ranks {
    let shadowed = Arc::default();
    let (route, workers) = behaving(ranks, &shadowed, |rank| Behaviour {
        refused_rows: refused.filter(|_| rank == refusing),
        synthetic: match sequence.is_empty() {
            true => Vec::new(),
            false => vec![sequence.to_vec()],
        },
    });
    for worker in &workers {
        let prepared = worker
            .prepare(
                Arc::new(crate::modules::kernels::generation(2)),
                crate::worker::Change::Kernels,
            )
            .unwrap();
        assert!(matches!(
            prepared.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
    }
    (route, workers, shadowed)
}

/// The pass of a scheduler that hands it no batch gives way to the engine's own steps once
/// `IDLE` passed, not at the comparison's bound: every rank of the scheduler's group runs every
/// step of the sequence its first rank formed. Ranks whose paired forwards then compare nothing
/// (the meta device's) refuse the update at once, as nothing was compared.
#[test]
fn an_idle_scheduler_s_pass_gives_way_to_the_engine_s_own_steps_on_every_rank() {
    let (route, workers, shadowed) = preparing(2, &[decode(0, 1), decode(0, 2)], (0, None));
    let shadow = Arc::new(std::sync::Mutex::new(Shadow::over(vec![GROUP])));

    let began = std::time::Instant::now();
    let refused = shadow_pass(
        &[shadow],
        (Some(&route), &workers),
        2,
        &["f".to_owned()],
        LONG,
    )
    .unwrap_err()
    .to_string();
    let waited = began.elapsed();

    assert!(refused.contains("paired nothing"), "{refused}");
    assert!(waited >= IDLE && waited < LONG / 2, "waited {waited:?}");
    let mut ran = service::lock(&shadowed).clone();
    ran.sort_unstable();
    assert_eq!(ran, [u64::MAX - 1, u64::MAX - 1, u64::MAX, u64::MAX]);
}

/// A step of the engine's own that a rank fails refuses the update with that rank's failure, as
/// a served batch's shadow that fails does.
#[test]
fn a_step_of_the_engine_s_own_a_rank_fails_refuses_the_update() {
    let (route, workers, _) = preparing(2, &[decode(0, 1), decode(0, 3)], (1, Some(3)));
    let shadow = Arc::new(std::sync::Mutex::new(Shadow::over(vec![GROUP])));

    let refused = shadow_pass(
        &[shadow],
        (Some(&route), &workers),
        2,
        &["f".to_owned()],
        LONG,
    )
    .unwrap_err();
    let refused = format!("{refused:#}");
    assert!(
        refused.contains("rank 1 computes no paired forward of 3 rows"),
        "{refused}"
    );
}

/// A process that forms no step of its own for a scheduler's groups keeps the pass open for a
/// running request's step, and refuses the update once the comparison's bound passed.
#[test]
fn a_scheduler_no_step_of_the_engine_s_own_reaches_waits_for_traffic_up_to_the_bound() {
    let (route, workers, shadowed) = preparing(1, &[], (0, None));
    let shadow = Arc::new(std::sync::Mutex::new(Shadow::over(vec![GROUP])));
    let bound = IDLE * 2;

    let began = std::time::Instant::now();
    let refused = shadow_pass(
        &[shadow],
        (Some(&route), &workers),
        2,
        &["f".to_owned()],
        bound,
    )
    .unwrap_err()
    .to_string();

    assert!(began.elapsed() >= bound);
    assert!(refused.contains("forms no step of its own"), "{refused}");
    assert!(service::lock(&shadowed).is_empty());
}

//! The generation update's jobs over the parts of a serving engine on the meta device
//! (`operations::tests::Node`), whose rank serves generation 1 of no kernel.

use std::sync::Arc;

use crate::worker::completion::Status;

use super::{
    commit, reclaim_at_boundary, reclaim_local, rollback, shadow as shadow_pass, switch,
};
use crate::batch::Numerics;
use crate::executor::Shadow;
use crate::executor::tests::{Behaviour, GROUP, behaving};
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
        (@custom "evoserve_abi" "{}")
        (memory (export "memory") 1)
        (func (export "evoserve_alloc") (param i32) (result i32) i32.const 0)
        (func (export "evoserve_free") (param i32 i32))
        (func (export "evoserve_invoke") (param i32 i32 i32 i32 i32) (result i64) i64.const 0)
        (func (export "main") (param i32 i32) (result i32) unreachable))"#,
        evoserve::abi::IDENTITY,
    );
    registry::Module::new(&wat::parse_str(&text).unwrap()).unwrap()
}

/// What the kernels of generation `generation` compute with: generation 1's are those every
/// scheduler of the node started with, and every later generation computes otherwise.
fn numerics(generation: u64) -> Numerics {
    match generation {
        1 => crate::scheduler::tests::numerics(),
        _ => Numerics(storage::Key([u8::try_from(generation).unwrap(); 32])),
    }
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
        (numerics(1), numerics(2)),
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
        Some(numerics(2)),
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
        ((2, 1), numerics(1)),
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
        (numerics(1), numerics(2)),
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

/// Ranks of `GROUP` on the meta device with generation 2 prepared beside the serving one.
fn preparing(ranks: usize) -> Vec<Arc<crate::worker::Worker>> {
    let shadowed = Arc::default();
    let (_route, workers) = behaving(ranks, &shadowed, |_| Behaviour::default());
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
    workers
}

/// An idle scheduler waits up to `bound` for served traffic to pair, and refuses the update once
/// the comparison's bound passes without generating synthetic runner batches.
#[test]
fn an_idle_scheduler_waits_for_traffic_up_to_the_bound() {
    let workers = preparing(1);
    let shadow = Arc::new(std::sync::Mutex::new(Shadow::over(
        vec![GROUP],
        std::collections::HashMap::new(),
    )));
    let bound = std::time::Duration::from_millis(200);

    let began = std::time::Instant::now();
    let refused = shadow_pass(&[shadow], &workers, 2, &["f".to_owned()], bound)
        .unwrap_err()
        .to_string();

    assert!(began.elapsed() >= bound);
    assert!(refused.contains("no running request ran a step"), "{refused}");
}

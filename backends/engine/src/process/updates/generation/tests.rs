//! The generation update's jobs over the parts of a serving engine on the meta device
//! (`operations::tests::Node`), whose rank serves generation 1 of no kernel.

use std::sync::Arc;

use crate::worker::completion::Status;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use super::{
    Options, Plan, commit, generation_sources, measure, reclaim_at_boundary, reclaim_local,
    relaunched, rollback, serving_kernels, superseded, switch, unreached,
};
use crate::batch::Numerics;
use crate::modules::kernels::Keys;
use crate::process::updates::epoch::ask;
use crate::process::updates::operations::tests::Node;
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
        (@custom "hlse_abi" "{}")
        (memory (export "memory") 1)
        (func (export "hlse_alloc") (param i32) (result i32) i32.const 0)
        (func (export "hlse_free") (param i32 i32))
        (func (export "hlse_invoke") (param i32 i32 i32 i32 i32) (result i64) i64.const 0)
        (func (export "main") (param i32 i32) (result i32) unreachable))"#,
        hlse::abi::IDENTITY,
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
    reclaim_local(&node.workers, &node.binding).unwrap();
    reclaim_at_boundary(&node.schedulers, &node.workers, &node.binding).unwrap();
    // Empty schedulers (peer process) is a no-op outside the scheduler node's boundary.
    reclaim_at_boundary(&[], &node.workers, &node.binding).unwrap();
}

/// The module key `index` names, as a launch entry writes it.
fn module(index: u8) -> builder::Key {
    builder::Key::parse(&format!("{index:064x}")).unwrap()
}

/// A runner's launch table entries: one call of `operator` per module, each reaching it.
fn entries(modules: &[u8]) -> Keys {
    modules
        .iter()
        .map(|&index| {
            (
                Cow::Borrowed("gemm"),
                format!("gemm/{index} package {}", module(index)),
            )
        })
        .collect()
}

fn keys(modules: &[u8]) -> BTreeSet<builder::Key> {
    modules.iter().copied().map(module).collect()
}

/// A generation of other kernel sources holds none of the modules whose keys it replaces, so the
/// serving generation's release leaves them unreferenced; a module it maps another key to is
/// still launched, and a generation that only adds modules supersedes none.
#[test]
fn a_generation_of_other_sources_supersedes_the_replaced_modules() {
    // One worker of two runners: the second launches module 3 as well.
    let launched = vec![vec![entries(&[1, 2, 3]), entries(&[3])]];

    let replaced = BTreeMap::from([(module(3), module(4))]);
    let sourced = superseded(&launched, &Plan::Sources(Arc::new(replaced))).unwrap();
    assert_eq!(sourced, [keys(&[3])]);

    // Exchanging two modules' keys keeps both launched.
    let swapped = BTreeMap::from([(module(1), module(2)), (module(2), module(1))]);
    let sourced = superseded(&launched, &Plan::Sources(Arc::new(swapped))).unwrap();
    assert_eq!(sourced, [BTreeSet::new()]);

    assert_eq!(
        superseded(&launched, &Plan::Kernels).unwrap(),
        [BTreeSet::new()]
    );
}

/// Under a generation that profiles or measures some runners, a module is superseded once no
/// runner launches it: a runner the generation states nothing of launches what it serves, and so
/// keeps its modules.
#[test]
fn a_module_another_runner_still_launches_is_not_superseded() {
    let serving = vec![keys(&[1, 2]), keys(&[2, 5])];

    // The first runner relaunches with module 3 in place of 1 and 2; the second keeps serving.
    let profiled = vec![Some(entries(&[3])), None];
    let next = relaunched(&serving, Some(&profiled), |keys| keys).unwrap();
    assert_eq!(next, [keys(&[3]), keys(&[2, 5])]);
    assert_eq!(unreached(&serving, &next), keys(&[1]));

    // A worker the generation states nothing of supersedes nothing.
    let next = relaunched::<Keys>(&serving, None, |keys| keys).unwrap();
    assert!(unreached(&serving, &next).is_empty());
}

/// A minimal meta runner whose `measure` resolves `expected_file` in `kernels.sources()`,
/// mirroring a real package profile run that launches a kernel from a newly added source file.
struct SourceCheckRunner {
    functions: Vec<String>,
    graphs: crate::runner::graphs::Graphs,
    expected_pkg: &'static str,
    expected_file: &'static str,
}

impl crate::runner::Forward for SourceCheckRunner {
    fn buckets(&self) -> Vec<crate::runner::buckets::Bucket> {
        Vec::new()
    }

    fn forward(
        &self,
        _: &crate::runner::buckets::Bucket,
    ) -> crate::worker::Result<Vec<tensor::Tensor>> {
        Err(crate::worker::Error::Unsupported(
            "the test runner executes no forward".to_owned(),
        ))
    }

    fn idle_inputs(
        &self,
        _: &crate::runner::buckets::Bucket,
        _: &mut [u8],
    ) -> crate::worker::Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &crate::runner::graphs::Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        crate::runner::graphs::tests::packages()
    }
}

impl crate::runner::Runner for SourceCheckRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(
        &self,
        graphs: crate::runner::graphs::Graphs,
    ) -> crate::worker::Result<Box<dyn crate::runner::Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(
            graphs,
            crate::runner::graphs::tests::packages(),
        )))
    }

    fn prepare_inputs(
        &mut self,
        batch: &crate::batch::ScheduleOutput,
        _: &crate::storage::pool::PageTable,
    ) -> crate::worker::Result<crate::runner::buckets::Bucket> {
        Ok(crate::runner::buckets::Bucket::decode(
            batch.shape.rows,
            batch.shape.mode.is_greedy(),
        ))
    }

    fn execute(
        &mut self,
        _: &crate::batch::ScheduleOutput,
        _: &crate::storage::pool::PageTable,
    ) -> crate::worker::Result<platform::Event<platform::Completed, crate::batch::BatchOutput>>
    {
        // The runner holds no device and issues nothing: its work ends as it is made.
        Ok(
            platform::Event::pending(crate::batch::BatchOutput::default(), Vec::new(), Vec::new())
                .wait()?,
        )
    }

    fn copy(
        &mut self,
        _: &[crate::storage::pool::BlockCopy],
    ) -> platform::Event<platform::Pending, crate::worker::Result<()>> {
        platform::Event::pending(Ok(()), Vec::new(), Vec::new())
    }

    fn maps(&mut self, _: u8) -> bool {
        false
    }

    fn measure(
        &self,
        _: &crate::runner::GraphOptions,
        _: Option<&crate::runner::model::Model>,
        kernels: &Arc<ops::Generation>,
    ) -> crate::worker::Result<Option<crate::runner::Measure>> {
        kernels
            .sources()
            .file(self.expected_pkg, self.expected_file)
            .map_err(|error| crate::worker::Error::Invalid(error.to_string()))?;
        Ok(None)
    }
}

/// Measuring a generation that reshapes runners and adds a new kernel source file
/// must key `Runner::measure` against the update's stated kernel sources rather than the serving
/// epoch's narrower source table.
#[test]
fn generation_measurement_exposes_new_kernel_sources_from_stated_package() {
    let old_text = "// existing kernel source";
    let new_text = "// newly added kernel source";
    let old_digest = builder::digest(old_text.as_bytes());
    let new_digest = builder::digest(new_text.as_bytes());
    service::keep_kernel_source(&old_digest, old_text.as_bytes()).unwrap();
    service::keep_kernel_source(&new_digest, new_text.as_bytes()).unwrap();

    let serving_sources = Arc::new(ops::compute::Sources::of([(
        "builtin-kernels",
        "existing.cu",
        old_text,
    )]));
    let kernels = Arc::new(crate::modules::kernels::generation(1).with_sources(serving_sources));
    let runner = SourceCheckRunner {
        functions: vec!["decode".to_owned()],
        graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&kernels), 0),
        expected_pkg: "builtin-kernels",
        expected_file: "element/residual/gated_residual_norm_cuda.cu",
    };
    let worker = Arc::new(
        crate::worker::Worker::spawn(
            None,
            vec![Box::new(runner)],
            kernels,
            crate::storage::pool::PageTable::new(crate::executor::tests::GROUP, &[(0, 64)], &[0]),
            crate::worker::Watermark::new(crate::executor::tests::GROUP, 1, Vec::new()),
            0,
        )
        .unwrap(),
    );

    let config = testkit::serving::launch().engine_config;
    let serving_opts = config.graph_options();
    let mut stated = serving_opts.clone();
    stated.builtins.kernels.insert(
        "builtin-kernels".to_owned(),
        BTreeMap::from([
            ("existing.cu".to_owned(), old_digest),
            (
                "element/residual/gated_residual_norm_cuda.cu".to_owned(),
                new_digest,
            ),
        ]),
    );
    let runners = crate::runner::GraphOptions {
        buckets: crate::runner::buckets::Buckets::new(Vec::new()),
        candidates: stated.max_logprobs,
        drafts: stated.num_draft_tokens,
        rejection_sampling: (
            stated.rejection_sample_method,
            stated.draft_sample_method,
            stated.synthetic_acceptance_length,
        ),
        drafter: stated.drafter.as_ref().map(std::path::PathBuf::from),
        package: stated.package.clone(),
        builtins: stated.builtins.clone(),
    };
    let options = Options {
        stated,
        runners,
        reshapes: true,
        recapture: false,
        serving: serving_opts,
    };
    let binding = crate::process::topology::binding::WeightBinding::new(
        Vec::new(),
        crate::process::topology::binding::Target::of(&config, BTreeMap::new()),
        Vec::new(),
    );

    let held = serving_kernels(&[Arc::clone(&worker)]).unwrap();
    let sources = generation_sources(&options.stated, held.first()).unwrap();
    let shapes = measure(
        &[Arc::clone(&worker)],
        &binding,
        Some(&held),
        &options.runners,
        sources.as_ref(),
    )
    .unwrap();
    assert_eq!(shapes.len(), 1);
    worker.close_queue();
}

/// Scoped worker threads spawned by generation staging (`stage_modules`, `profile`,
/// `finish_prepared`, `measure`) must inherit the parent thread's [`ops::SourceScope`] and its
/// configured non-meta [`builder::Build`] rather than observing `None` or falling back to a meta
/// build.
#[test]
fn generation_scoped_threads_inherit_non_meta_source_scope() {
    let expected_build = Arc::new(builder::Build::new("sm_100a", "cuda-12.8", "triton-slot"));
    let expected_sources = Arc::new(ops::compute::Sources::of([(
        "builtin-kernels",
        "slot_probe.cu",
        "// slot source",
    )]));
    let scope = ops::SourceScope::with_build_and_sources(
        Some(Arc::clone(&expected_build)),
        Some(expected_sources),
    );
    let _scope_guard = scope.enter();

    let observed: Vec<(Option<Arc<builder::Build>>, bool)> =
        super::map_in_slot(0..4usize, "checking slot scope", |_rank, _item| {
            let child_scope = ops::current_scope();
            let build = child_scope.as_ref().and_then(ops::SourceScope::build);
            let has_file = child_scope
                .as_ref()
                .is_some_and(|s| s.sources().file("builtin-kernels", "slot_probe.cu").is_ok());
            Ok((build, has_file))
        })
        .unwrap();

    assert_eq!(observed.len(), 4);
    for (build, has_file) in observed {
        let build = build.expect("scoped child thread must inherit parent Build");
        assert_eq!(build.as_ref(), expected_build.as_ref());
        assert_ne!(build.as_ref(), &builder::Build::new("meta", "meta", "meta"));
        assert!(has_file, "scoped child thread must inherit parent sources");
    }

    // Named scoped helper threads (`rank-profile-*`) inherit the same slot scope too.
    let slot_ctx = crate::process::control::host::SlotContext::current();
    let named_build = std::thread::scope(|s| {
        slot_ctx
            .spawn_scoped_named(s, "gen-scope-test".to_owned(), || {
                ops::current_scope().and_then(|sc| sc.build())
            })
            .unwrap()
            .join()
            .unwrap()
    });
    assert_eq!(named_build.as_deref(), Some(expected_build.as_ref()));

    // Dropping the parent scope restores clean state on the calling thread.
    drop(_scope_guard);
    assert!(ops::current_scope().is_none());
}

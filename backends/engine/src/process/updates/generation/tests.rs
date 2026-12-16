//! The generation update's jobs over the parts of a serving engine on the meta device
//! (`operations::tests::Node`), whose rank serves generation 1 of no kernel.

use std::sync::Arc;

use crate::worker::completion::Status;

use std::collections::{BTreeMap, BTreeSet};

use super::{
    Options, Plan, commit, generation_sources, measure, reclaim_at_boundary, reclaim_local,
    relaunched, rollback, serving_kernels, superseded, switch, unreached,
};
use crate::batch::Numerics;
use crate::process::updates::epoch::ask;
use crate::process::updates::operations::tests::Node;
use crate::scheduler::Message;
use testkit::LONG;

/// The work `generation::kernels` hands its boundary: it runs with the capability of the thread
/// the boundary runs it on.
type BoundaryJob = Box<dyn FnOnce(&platform::Background) -> anyhow::Result<()> + Send>;

/// The generation every rank's graphs serve, in rank order.
fn serving(node: &Node) -> Vec<u64> {
    node.workers
        .iter()
        .map(|worker| {
            worker
                .call("reading the generation the rank serves", |_, runners| {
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
                Arc::new(crate::modules::kernels::meta_generation(generation)),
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
fn on_trial(background: &platform::Background) -> Node {
    let node = Node::start(background);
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = on_trial(background);

        assert_eq!(node.served.kernels(), 2);
        assert_eq!(serving(&node), [2]);
        // Generation 1 is kept for the trial: no other update is prepared beside it.
        assert!(!holds_one(&node));
    });
}

#[test]
fn a_commit_leaves_the_generation_on_trial_alone() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = on_trial(background);

        commit(
            background,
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
    });
}

#[test]
fn a_rollback_leaves_the_kept_generation_alone() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = on_trial(background);

        rollback(
            background,
            &node.schedulers,
            Some(&node.route),
            (&node.workers, &node.binding),
            &node.served,
            (2, true),
            (1, numerics(1), None),
        )
        .unwrap();
        assert_eq!(node.served.kernels(), 1);
        assert_eq!(serving(&node), [1]);
        assert!(holds_one(&node));
        assert!(!keeps_a_schedule(&node));
    });
}

#[test]
fn cancelling_an_unanswered_schedule_change_returns_the_live_scheduler_to_service() {
    use crate::process::control::host::{CancelSignal, EpochContext};

    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let first = node.schedulers[0].clone();
        let prepared =
            super::prepare_schedules(&[first.clone(), first.clone()], &modules(None)).unwrap();

        // The second endpoint accepts the change but cannot answer. Keep the
        // receiver alive so that cancellation, not disconnection, ends the wait.
        let (unanswered, waiting) = crossbeam_channel::unbounded();
        let cancel = Arc::new(CancelSignal::new().unwrap());
        let mut context = EpochContext::default();
        context.cancel = Some(Arc::clone(&cancel));
        let (done, result) = crossbeam_channel::bounded(1);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let _entered = context.enter();
                done.send(super::swap_schedule(&[first, unanswered], prepared))
                    .unwrap();
            });
            let _pending = waiting.recv_timeout(LONG).unwrap();
            cancel.trigger();
            let error = result.recv_timeout(LONG).unwrap().unwrap_err();
            assert!(error.to_string().contains("cancelled"), "{error:#}");
        });

        assert!(!keeps_a_schedule(&node));
        assert!(node.steps_in_a_second() > 0);
    });
}

#[test]
fn a_schedule_a_scheduler_refuses_rolls_the_switch_back() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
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
    });
}

/// When `commit` transitions off `Numerics::trial` (`numerics.is_some()`), it must pause and
/// drain all in-flight trial batches while `publishing == false`, switch to the committed
/// `numerics`, and only then send `Message::CommitSchedule` inside the same quiescent boundary
/// before `Resume`.
#[test]
fn commit_with_new_numerics_switches_off_trial_before_re_enabling_publication() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = on_trial(background);
        let committed_numerics = numerics(2);
        let (spy_tx, spy_rx) = crossbeam_channel::unbounded::<Message>();
        let real_tx = node.schedulers[0].clone();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_thread = Arc::clone(&seen);

        let forwarder = std::thread::spawn(move || {
            while let Ok(msg) = spy_rx.recv() {
                let label = match &msg {
                    Message::Pause(_) => "Pause".to_owned(),
                    Message::Resume => "Resume".to_owned(),
                    Message::CommitSchedule => "CommitSchedule".to_owned(),
                    Message::Numerics(num, force_preempt, _) => {
                        let which = if *num == committed_numerics {
                            "committed"
                        } else {
                            "other"
                        };
                        format!("Numerics({which}, force_preempt={force_preempt})")
                    }
                    _ => "Other".to_owned(),
                };
                seen_thread.lock().unwrap().push(label);
                let _ = real_tx.send(msg);
            }
        });

        commit(
            background,
            &[spy_tx],
            Some(&node.route),
            (&node.workers, &node.binding),
            2,
            Some(committed_numerics),
        )
        .unwrap();
        forwarder.join().unwrap();

        let events = seen.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                "Pause",
                "Numerics(committed, force_preempt=false)",
                "CommitSchedule",
                "Resume",
            ],
            "commit must drain trial batches under Pause and switch off trial numerics BEFORE \
         sending CommitSchedule to re-enable publication"
        );
        assert_eq!(serving(&node), [2]);
        assert!(!keeps_a_schedule(&node));
    });
}

/// When `switch_whole` fails mid-switch (after `SetSchedule`, `route.switch`, and
/// `Numerics(trial)` already executed on live ranks/schedulers), the entire rollback must run
/// inside the same halting boundary without ever sending `Resume` in a half-switched state,
/// and must invoke `Numerics(kept, force_preempt=true)` consistently with `switch`.
#[test]
fn switch_whole_failure_rolls_back_inside_the_same_boundary_without_resuming_half_switched() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        assert!(prepares(&node, 2));
        let kept_numerics = numerics(1);
        let next_numerics = numerics(2);
        let trial_numerics = Numerics::trial(kept_numerics, next_numerics);

        let (proxy_tx, proxy_rx) = crossbeam_channel::unbounded::<Message>();
        let real_tx = node.schedulers[0].clone();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_thread = Arc::clone(&seen);
        let forwarder = std::thread::spawn(move || {
            while let Ok(msg) = proxy_rx.recv() {
                let label = match &msg {
                    Message::Prepare(_) => "Prepare".to_owned(),
                    Message::Halt(_) => "Halt".to_owned(),
                    Message::Resume => "Resume".to_owned(),
                    Message::SetSchedule(_, _) => "SetSchedule".to_owned(),
                    Message::RollbackSchedule(_) => "RollbackSchedule".to_owned(),
                    Message::SetGraphs(_, _) => "SetGraphs".to_owned(),
                    Message::Numerics(num, force_preempt, _) => {
                        let which = if *num == trial_numerics {
                            "trial"
                        } else if *num == kept_numerics {
                            "kept"
                        } else {
                            "other"
                        };
                        format!("Numerics({which}, force_preempt={force_preempt})")
                    }
                    _ => "Other".to_owned(),
                };
                seen_thread.lock().unwrap().push(label);
                let _ = real_tx.send(msg);
            }
        });

        // Second synthetic scheduler accepts Prepare/Halt/SetSchedule/Numerics(trial), then fails
        // on SetGraphs(next) so `switch_whole` hits a failure AFTER `route.switch(2)` already ran.
        let (fail_tx, fail_rx) = crossbeam_channel::unbounded::<Message>();
        let real_for_prep = node.schedulers[0].clone();
        let failing = std::thread::spawn(move || {
            let mut saw_set_graphs = false;
            while let Ok(msg) = fail_rx.recv() {
                match msg {
                    Message::Prepare(reply) => {
                        let _ = real_for_prep.send(Message::Prepare(reply));
                    }
                    Message::Halt(reply) => {
                        let _ = reply.send(());
                    }
                    Message::SetSchedule(_, reply) => {
                        let _ = reply.send(Ok(()));
                    }
                    Message::RollbackSchedule(reply) => {
                        let _ = reply.send(Ok(()));
                    }
                    Message::Numerics(_, _, reply) => {
                        let _ = reply.send(());
                    }
                    Message::SetGraphs(_, reply) => {
                        if !saw_set_graphs {
                            // Drop the first `SetGraphs` reply to fail `switch_whole` right after
                            // `route.switch` and `Numerics(trial)`.
                            saw_set_graphs = true;
                            drop(reply);
                        } else {
                            let _ = reply.send(());
                        }
                    }
                    Message::Resume => {}
                    _ => {}
                }
            }
        });

        let empty_limits = || {
            Arc::new(crate::scheduler::GraphLimits {
                config: proto::config::SchedulerConfig::default(),
                buckets: Vec::new(),
                functions: Vec::new(),
                max_logprobs: 0,
                model: None,
            })
        };
        let kept_limits = empty_limits();
        let next_limits = empty_limits();
        let failed = switch(
            &[proxy_tx, fail_tx],
            Some(&node.route),
            &node.workers,
            &node.served,
            (2, Box::new(drop)),
            &modules(None),
            Some((&next_limits, &kept_limits)),
            (kept_numerics, next_numerics),
        );
        assert!(failed.is_err(), "failing SetGraphs must fail switch_whole");
        forwarder.join().unwrap();
        failing.join().unwrap();

        let events = seen.lock().unwrap().clone();
        assert_eq!(
            events.iter().filter(|e| e.as_str() == "Halt").count(),
            1,
            "rollback must stay inside the same single boundary: {events:?}"
        );
        assert_eq!(
            events.iter().filter(|e| e.as_str() == "Resume").count(),
            1,
            "must never send an intermediate Resume in a half-switched state: {events:?}"
        );
        assert_eq!(
            events,
            vec![
                "Prepare",
                "Halt",
                "SetSchedule",
                "Numerics(trial, force_preempt=false)",
                "SetGraphs",
                "RollbackSchedule",
                "Numerics(kept, force_preempt=true)",
                "SetGraphs",
                "Resume",
            ],
            "switch_whole rollback sequence inside one quiescent boundary"
        );
        assert_eq!(node.served.kernels(), 1);
        assert_eq!(node.served.schedule(), 1);
        assert_eq!(serving(&node), [1]);
        assert!(holds_one(&node));
        assert!(!keeps_a_schedule(&node));
    });
}

#[test]
fn boundary_reclamation_succeeds_on_meta_workers_without_blocking() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        reclaim_local(background, &node.workers, &node.binding).unwrap();
        reclaim_at_boundary(background, &node.schedulers, &node.workers, &node.binding).unwrap();
        // Empty schedulers (peer process) is a no-op outside the scheduler node's boundary.
        reclaim_at_boundary(background, &[], &node.workers, &node.binding).unwrap();
    });
}

/// The module key `index` names, as a launch entry writes it.
fn module(index: u8) -> builder::Key {
    builder::Key::parse(&format!("{index:064x}")).unwrap()
}

/// A runner's launch table entries: one call of `operator` per module, each reaching it.
fn entries(modules: &[u8]) -> BTreeSet<ops::LaunchRecord> {
    modules
        .iter()
        .map(|&index| {
            ops::LaunchRecord::new(
                "gemm",
                ops::LaunchKey::registered(format!("gemm/{index}"), "package", vec![module(index)]),
                "",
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
    let sourced = superseded(
        &launched,
        &Plan::Sources {
            replaced: Arc::new(replaced),
            _pins: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(sourced, [keys(&[3])]);

    // Exchanging two modules' keys keeps both launched.
    let swapped = BTreeMap::from([(module(1), module(2)), (module(2), module(1))]);
    let sourced = superseded(
        &launched,
        &Plan::Sources {
            replaced: Arc::new(swapped),
            _pins: Vec::new(),
        },
    )
    .unwrap();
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
    let next = relaunched::<BTreeSet<ops::LaunchRecord>>(&serving, None, |keys| keys).unwrap();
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

    fn copy(&mut self, _: &[crate::storage::pool::BlockCopy]) -> crate::runner::CopyWork {
        crate::runner::CopyWork::immediate(platform::Event::pending(Ok(()), Vec::new(), Vec::new()))
    }

    fn maps(&mut self, _: u8) -> bool {
        false
    }

    fn measure(
        &self,
        _: &platform::Background,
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
    platform::background::run(platform::Admission::Immediate, |background| {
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
        let kernels =
            Arc::new(crate::modules::kernels::meta_generation(1).with_sources(serving_sources));
        let runner = SourceCheckRunner {
            functions: vec!["decode".to_owned()],
            graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&kernels), 0),
            expected_pkg: "builtin-kernels",
            expected_file: "element/residual/gated_residual_norm_cuda.cu",
        };
        let worker = Arc::new(
            crate::worker::Worker::spawn(
                background,
                None,
                vec![Box::new(runner)],
                kernels,
                crate::storage::pool::PageTable::new(
                    crate::executor::tests::GROUP,
                    &[(0, 64)],
                    &[0],
                ),
                crate::worker::Watermark::new(crate::executor::tests::GROUP, 1, Vec::new()),
                0,
                crate::worker::WorkerTelemetry::default(),
            )
            .unwrap(),
        );

        let config = testkit::serving::launch().engine_config;
        let serving_opts = config.graph_options();
        let mut stated = serving_opts.clone();
        Arc::make_mut(&mut stated.builtins).kernels.insert(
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
            drafts: stated.num_speculative_tokens,
            rejection_sampling: (
                stated.rejection_sample_method,
                stated.draft_sample_method,
                stated.synthetic_acceptance_length,
            ),
            drafter: stated.drafter.as_ref().map(std::path::PathBuf::from),
            package: stated.package.clone(),
            builtins: Arc::clone(&stated.builtins),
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
            background,
            &[Arc::clone(&worker)],
            &binding,
            Some(&held),
            &options.runners,
            sources.as_ref(),
        )
        .unwrap();
        assert_eq!(shapes.len(), 1);
        worker.close_queue();
    });
}

/// Scoped worker threads spawned by generation staging (`stage_modules`, `profile`,
/// `finish_prepared`, `measure`) must inherit the parent thread's [`ops::SourceScope`] and its
/// configured non-meta [`builder::Build`] rather than observing `None` or falling back to a meta
/// build.
#[test]
fn generation_scoped_threads_inherit_non_meta_source_scope() {
    platform::background::run(platform::Admission::Immediate, |background| {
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

        let observed: Vec<(Option<Arc<builder::Build>>, bool)> = super::map_in_slot(
            background,
            0..4usize,
            "checking slot scope",
            |_, _rank, _item| {
                let child_scope = ops::current_scope();
                let build = child_scope.as_ref().and_then(ops::SourceScope::build);
                let has_file = child_scope
                    .as_ref()
                    .is_some_and(|s| s.sources().file("builtin-kernels", "slot_probe.cu").is_ok());
                Ok((build, has_file))
            },
        )
        .unwrap();

        assert_eq!(observed.len(), 4);
        for (build, has_file) in observed {
            let build = build.expect("scoped child thread must inherit parent Build");
            assert_eq!(build.as_ref(), expected_build.as_ref());
            assert_ne!(build.as_ref(), &builder::Build::new("meta", "meta", "meta"));
            assert!(has_file, "scoped child thread must inherit parent sources");
        }

        // Named scoped helper threads (`rank-profile-*`) inherit the same slot scope too.
        let slot_ctx = crate::process::control::host::EpochContext::current();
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
    });
}

/// Even when a generation has no uncached CUDA modules to load (`needs_load == false`),
/// `generation::kernels` must execute `worker.prepare` inside the quiescent batch boundary so
/// every rank observes an identical `Graphs::held()` / `uses` snapshot when transitioning
/// `Steady -> Preparing`.
#[test]
fn generation_kernels_runs_worker_prepare_inside_boundary_without_module_load() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let node = Node::start(background);
        let markers = crate::profiling::markers::Markers::with_calibration_interval(
            background,
            Vec::new(),
            Arc::new(drop),
            None,
        )
        .unwrap();
        // Moving probe points forces `stage_kernels` to emit a `Plan::Kernels` preparation with zero
        // uncached modules (`local_needs_load == false`).
        markers.place(2, Arc::new(BTreeSet::from(["probe_point".to_owned()])));

        let boundary_calls = AtomicUsize::new(0);
        let prepared_before_boundary = AtomicUsize::new(0);
        let prepared_after_boundary = AtomicUsize::new(0);
        let workers = &node.workers;
        let schedulers = &node.schedulers;
        let boundary = |job: BoundaryJob| -> anyhow::Result<()> {
            boundary_calls.fetch_add(1, Ordering::SeqCst);
            if workers.iter().any(|w| w.order(2).is_some()) {
                prepared_before_boundary.fetch_add(1, Ordering::SeqCst);
            }
            let outcome =
                crate::process::updates::epoch::at_boundary(schedulers, || job(background));
            if workers.iter().all(|w| w.order(2).is_some()) {
                prepared_after_boundary.fetch_add(1, Ordering::SeqCst);
            }
            outcome
        };

        super::kernels(
            background,
            &node.workers,
            (2, None),
            &node.binding,
            None,
            Some(&markers),
            (&boundary, &|_| Ok(())),
        )
        .unwrap();

        assert_eq!(boundary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(prepared_before_boundary.load(Ordering::SeqCst), 0);
        assert_eq!(prepared_after_boundary.load(Ordering::SeqCst), 1);
        assert!(node.workers.iter().all(|w| w.order(2).is_some()));

        for worker in &node.workers {
            let rolled = worker.rollback(2).unwrap();
            assert!(matches!(
                rolled.wait_timeout(LONG),
                Some(Status::Success(_))
            ));
        }
    });
}

/// The staging of a generation states whether the runners compute it in shapes of their own,
/// which the engine's switch follows: a generation that moves the probe points alone keeps every
/// runner's shape, and one whose options shape the runners otherwise is staged in shapes.
#[test]
fn a_generations_staging_states_whether_its_runners_compute_it_in_shapes_of_their_own() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let schedulers = &node.schedulers;
        let boundary = |job: BoundaryJob| -> anyhow::Result<()> {
            crate::process::updates::epoch::at_boundary(schedulers, || job(background))
        };
        let give_back = |generation: u64| {
            for worker in &node.workers {
                let rolled = worker.rollback(generation).unwrap();
                assert!(matches!(
                    rolled.wait_timeout(LONG),
                    Some(Status::Success(_))
                ));
            }
        };

        // Other probe points alone: the generation captures the serving shapes' buckets again.
        let markers = crate::profiling::markers::Markers::with_calibration_interval(
            background,
            Vec::new(),
            Arc::new(drop),
            None,
        )
        .unwrap();
        markers.place(2, Arc::new(BTreeSet::from(["probe_point".to_owned()])));
        let (_, reshaped) = super::kernels(
            background,
            &node.workers,
            (2, None),
            &node.binding,
            None,
            Some(&markers),
            (&boundary, &|_| Ok(())),
        )
        .unwrap();
        assert!(!reshaped);
        give_back(2);

        // Other candidates: the model opens with them, so every runner's shape is measured again.
        let config = testkit::serving::launch().engine_config;
        let serving = config.graph_options();
        let mut stated = serving.clone();
        stated.max_logprobs += 1;
        let runners = crate::runner::GraphOptions {
            buckets: crate::runner::buckets::Buckets::new(Vec::new()),
            candidates: stated.max_logprobs,
            drafts: stated.num_speculative_tokens,
            rejection_sampling: (
                stated.rejection_sample_method,
                stated.draft_sample_method,
                stated.synthetic_acceptance_length,
            ),
            drafter: stated.drafter.as_ref().map(std::path::PathBuf::from),
            package: stated.package.clone(),
            builtins: Arc::clone(&stated.builtins),
        };
        let options = Options {
            reshapes: stated.reshapes(&serving),
            stated,
            runners,
            recapture: false,
            serving,
        };
        assert!(options.reshapes);
        let (_, reshaped) = super::kernels(
            background,
            &node.workers,
            (3, Some(&options)),
            &node.binding,
            None,
            None,
            (&boundary, &|_| Ok(())),
        )
        .unwrap();
        assert!(reshaped);
        give_back(3);
    });
}

/// Verifies `PeerModules`' two-phase boundary coordination deterministically (no sleeps):
/// 1. Combined in-place flow (`stage_combined_and_wait`) resolves Phase 1 as `false` (no extra
///    boundary) and executes the combined load+prepare closure inside Phase 2 (`run_prepare`).
/// 2. Split reshaped flow (`stage_and_wait` -> `stage_prepare_and_wait`) executes Phase 1 and
///    Phase 2 in order across separate boundaries.
/// 3. Post-Phase-1 failure (`finish_prepare_early(Err)`) and `cancel` wake waiting threads
///    immediately without hanging.
#[test]
fn peer_modules_two_phase_combined_split_error_and_cancel() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let peer = Arc::new(super::PeerModules::default());
        let bound = Duration::from_secs(5);

        // 1. Combined in-place flow on generation 2.
        let combined_ran = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            let p = Arc::clone(&peer);
            let ran = Arc::clone(&combined_ran);
            let worker = scope.spawn(move || {
                p.stage_combined_and_wait(
                    2,
                    Box::new(move |_| {
                        ran.store(true, Ordering::SeqCst);
                        Ok(())
                    }),
                )
            });
            assert!(!peer.await_staged(2).unwrap());
            assert!(peer.await_prepare(2).unwrap());
            assert!(!combined_ran.load(Ordering::SeqCst));
            peer.run_prepare(background, 2).unwrap();
            worker.join().unwrap().unwrap();
        });
        assert!(combined_ran.load(Ordering::SeqCst));

        // 2. Split two-phase flow on generation 3 (e.g., `Plan::Shapes` with uncached modules).
        let phase1_ran = Arc::new(AtomicBool::new(false));
        let phase2_ran = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            let p = Arc::clone(&peer);
            let p1 = Arc::clone(&phase1_ran);
            let p2 = Arc::clone(&phase2_ran);
            let worker = scope.spawn(move || {
                p.stage_and_wait(
                    3,
                    Box::new(move |_| {
                        p1.store(true, Ordering::SeqCst);
                        Ok(())
                    }),
                )?;
                p.stage_prepare_and_wait(
                    3,
                    Box::new(move |_| {
                        p2.store(true, Ordering::SeqCst);
                        Ok(())
                    }),
                )
            });
            assert!(peer.await_staged(3).unwrap());
            peer.run_load(background, 3).unwrap();
            assert!(phase1_ran.load(Ordering::SeqCst));
            assert!(!phase2_ran.load(Ordering::SeqCst));
            assert!(peer.await_prepare(3).unwrap());
            peer.run_prepare(background, 3).unwrap();
            worker.join().unwrap().unwrap();
        });
        assert!(phase2_ran.load(Ordering::SeqCst));

        // 3. Post-Phase-1 failure propagates immediately to `await_prepare`.
        peer.finish_prepare_early(4, Err("off-boundary shape open failed".to_owned()));
        let err = peer.await_prepare(4).unwrap_err();
        assert!(
            err.to_string().contains("off-boundary shape open failed"),
            "{err:#}"
        );

        // 4. Cancelling generation 5 wakes a parked combined waiter with the reason and causes
        //    `run_prepare` to fail instead of silently succeeding after cancellation.
        std::thread::scope(|scope| {
            let p = Arc::clone(&peer);
            let (staged_tx, staged_rx) = crossbeam_channel::bounded(1);
            let worker = scope.spawn(move || {
                let res = p.stage_combined_and_wait(5, Box::new(|_| Ok(())));
                let _ = staged_tx.send(());
                res
            });
            assert!(!peer.await_staged(5).unwrap());
            assert!(peer.await_prepare(5).unwrap());
            peer.cancel(5, "leader rolled back");
            let _ = staged_rx.recv_timeout(bound);
            let err = worker.join().unwrap().unwrap_err();
            assert!(err.to_string().contains("leader rolled back"), "{err:#}");
        });
        assert!(peer.run_prepare(background, 5).is_err());

        // 5. Multi-peer broadcast no-op: a peer that finished early without needing Phase 2 returns
        //    `false` from `await_prepare` and treats a subsequent broadcast `run_prepare` as `Ok(())`.
        peer.finish_early(6, Ok(()));
        assert!(!peer.await_staged(6).unwrap());
        assert!(!peer.await_prepare(6).unwrap());
        peer.run_prepare(background, 6).unwrap();
    });
}

/// Cross-node synchronized prepare regression: when a peer stages a generation ahead of the
/// scheduler node (with `needs_load == false`), neither the peer's worker nor the leader's worker
/// transitions `Steady -> Preparing` before the scheduler node enters its quiescent batch
/// boundary; both execute `worker.prepare` synchronously inside that single boundary.
#[test]
fn generation_kernels_synchronizes_leader_and_peer_prepare_inside_one_boundary() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        use crate::executor::Route;
        use crate::executor::messages::{DataOperation, OperatedReply};
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::executor::upstream::{Operate, PeerCancelHooks, Upstream};
        use crate::process::topology::binding::{Target, WeightBinding};

        let leader = Node::start(background);
        let config = testkit::serving::launch().engine_config;
        let peer_kernels = Arc::new(crate::modules::kernels::meta_generation(1));
        let peer_runner = SourceCheckRunner {
            functions: vec!["decode".to_owned()],
            graphs: crate::runner::graphs::Graphs::meta(Arc::clone(&peer_kernels), 0),
            expected_pkg: "builtin-kernels",
            expected_file: "unused.cu",
        };
        let peer_worker = Arc::new(
            crate::worker::Worker::spawn(
                background,
                None,
                vec![Box::new(peer_runner)],
                peer_kernels,
                crate::storage::pool::PageTable::new(
                    crate::executor::tests::GROUP,
                    &[(0, 64)],
                    &[0],
                ),
                crate::worker::Watermark::new(crate::executor::tests::GROUP, 1, Vec::new()),
                0,
                crate::worker::WorkerTelemetry::default(),
            )
            .unwrap(),
        );
        let peer_binding = Arc::new(WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            Vec::new(),
        ));
        let peer_modules = Arc::new(super::PeerModules::default());

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let op_modules = Arc::clone(&peer_modules);
        let peer_operate: Operate =
            std::sync::Arc::new(move |background, operation| match operation {
                DataOperation::AwaitModules { generation } => op_modules
                    .await_staged(generation)
                    .map(OperatedReply::Bool)
                    .map_err(|e| {
                        crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                            "{e:#}"
                        ))
                    }),
                DataOperation::LoadModules { generation } => op_modules
                    .run_load(background, generation)
                    .map(|()| OperatedReply::Unit)
                    .map_err(|e| {
                        crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                            "{e:#}"
                        ))
                    }),
                DataOperation::AwaitRoom { generation } => op_modules
                    .await_room(generation)
                    .map(OperatedReply::Room)
                    .map_err(|e| {
                        crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                            "{e:#}"
                        ))
                    }),
                DataOperation::RoomMade { generation } => op_modules
                    .room_made(generation)
                    .map(|()| OperatedReply::Unit)
                    .map_err(|e| {
                        crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                            "{e:#}"
                        ))
                    }),
                DataOperation::AwaitPrepare { generation } => op_modules
                    .await_prepare(generation)
                    .map(OperatedReply::Bool)
                    .map_err(|e| {
                        crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                            "{e:#}"
                        ))
                    }),
                DataOperation::PrepareWorkers { generation } => op_modules
                    .run_prepare(background, generation)
                    .map(|()| OperatedReply::Unit)
                    .map_err(|e| {
                        crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                            "{e:#}"
                        ))
                    }),
                other => Err(
                    crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                        "unexpected test data operation: {other:?}"
                    )),
                ),
            });

        let cancel_modules = Arc::clone(&peer_modules);
        let close_modules = Arc::clone(&peer_modules);
        let hooks = PeerCancelHooks {
            on_cancel_prepare: Some(Arc::new(move |generation, reason| {
                cancel_modules.cancel(generation, reason);
            })),
            on_disconnect: Some(Arc::new(move |reason| {
                close_modules.close(reason);
            })),
        };
        let upstream_thread = std::thread::spawn(move || {
            let channel = register(&address, 1, 1, Duration::from_secs(5)).unwrap();
            let route = Arc::new(Route::new(Vec::new(), Vec::new(), Vec::new()).unwrap());
            let liveness = Liveness::new(Arc::new(|| {}));
            Upstream::serve(channel, route, liveness, peer_operate, hooks).unwrap()
        });
        let (peer_rank, channel) = accept(&listener, 1, 1, Duration::from_secs(5))
            .unwrap()
            .pop()
            .unwrap();
        let remote = Remote::spawn(peer_rank, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let upstream = upstream_thread.join().unwrap();

        let leader_binding = Arc::new(WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![crate::executor::tests::GROUP], Arc::clone(&remote))],
        ));

        let leader_markers = crate::profiling::markers::Markers::with_calibration_interval(
            background,
            Vec::new(),
            Arc::new(drop),
            None,
        )
        .unwrap();
        let peer_markers = crate::profiling::markers::Markers::with_calibration_interval(
            background,
            Vec::new(),
            Arc::new(drop),
            None,
        )
        .unwrap();
        leader_markers.place(2, Arc::new(BTreeSet::from(["probe_point".to_owned()])));
        peer_markers.place(2, Arc::new(BTreeSet::from(["probe_point".to_owned()])));

        let boundary_calls = AtomicUsize::new(0);
        let peer_workers = [Arc::clone(&peer_worker)];
        std::thread::scope(|scope| {
            let peer_task = background.spawn_in(scope, |background| {
                let unused_boundary = |_job: BoundaryJob| -> anyhow::Result<()> {
                    anyhow::bail!("peer must coordinate through PeerModules, not local boundary")
                };
                super::kernels(
                    background,
                    &peer_workers,
                    (2, None),
                    &peer_binding,
                    Some(&peer_modules),
                    Some(&peer_markers),
                    (&unused_boundary, &|_| Ok(())),
                )
            });

            let leader_workers = &leader.workers;
            let schedulers = &leader.schedulers;
            let peer_ref = &peer_worker;
            let boundary = |job: BoundaryJob| -> anyhow::Result<()> {
                boundary_calls.fetch_add(1, Ordering::SeqCst);
                assert!(
                    leader_workers.iter().all(|w| w.order(2).is_none()),
                    "leader must not enter Preparing before quiescent boundary"
                );
                assert!(
                    peer_ref.order(2).is_none(),
                    "peer must not enter Preparing before quiescent boundary"
                );
                let outcome =
                    crate::process::updates::epoch::at_boundary(schedulers, || job(background));
                assert!(
                    leader_workers.iter().all(|w| w.order(2).is_some()),
                    "leader must finish worker.prepare inside boundary"
                );
                assert!(
                    peer_ref.order(2).is_some(),
                    "peer must finish worker.prepare inside boundary"
                );
                outcome
            };

            super::kernels(
                background,
                &leader.workers,
                (2, None),
                &leader_binding,
                None,
                Some(&leader_markers),
                (&boundary, &|_| Ok(())),
            )
            .unwrap();
            peer_task.join().unwrap().unwrap();
        });

        assert_eq!(boundary_calls.load(Ordering::SeqCst), 1);
        assert!(leader.workers.iter().all(|w| w.order(2).is_some()));
        assert!(peer_worker.order(2).is_some());

        for worker in leader.workers.iter().chain(std::iter::once(&peer_worker)) {
            let rolled = worker.rollback(2).unwrap();
            assert!(matches!(
                rolled.wait_timeout(LONG),
                Some(Status::Success(_))
            ));
        }
        remote.close();
        upstream.close();
        peer_worker.close_queue();
    });
}

/// The shapes of a peer take room in its GPUs' quotas that only the scheduler node can make, since
/// only it releases the epoch's KV segments. The scheduler node asks the peer for the bytes each
/// of its GPUs needs, makes the room of its own GPUs and the peer's in one call, and the peer
/// goes on to raise its quota only once that room is made. A room that cannot be made reaches
/// the peer with the shortfall when the scheduler node cancels the generation, a peer that needs
/// no room is not waited for, and a peer that failed before asking makes the scheduler node fail
/// without giving back any of the KV cache.
#[test]
fn the_scheduler_node_makes_a_peers_room_with_its_own_before_the_peer_raises_its_quota() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use service::lock;

    use crate::executor::Route;
    use crate::executor::messages::{DataOperation, MainProcessResponseError, OperatedReply};
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::executor::upstream::{Operate, PeerCancelHooks, Upstream};
    use crate::process::topology::binding::{Target, WeightBinding};

    const MIB: u64 = 1 << 20;
    let leader_gpu = [1; 16];
    let peer_gpu = [2; 16];
    let idle_gpu = [3; 16];

    // A peer whose operations thread answers the room steps through its `PeerModules`, as
    // `operations::operate` does.
    let peer_modules = Arc::new(super::PeerModules::default());
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let op_modules = Arc::clone(&peer_modules);
    let peer_operate: Operate = Arc::new(move |_, operation| {
        let reply = match operation {
            DataOperation::AwaitRoom { generation } => {
                op_modules.await_room(generation).map(OperatedReply::Room)
            }
            DataOperation::RoomMade { generation } => op_modules
                .room_made(generation)
                .map(|()| OperatedReply::Unit),
            other => Err(anyhow::anyhow!("unexpected test data operation: {other:?}")),
        };
        reply.map_err(|e| MainProcessResponseError::non_fatal(format!("{e:#}")))
    });
    let cancel_modules = Arc::clone(&peer_modules);
    let close_modules = Arc::clone(&peer_modules);
    let hooks = PeerCancelHooks {
        on_cancel_prepare: Some(Arc::new(move |generation, reason| {
            cancel_modules.cancel(generation, reason);
        })),
        on_disconnect: Some(Arc::new(move |reason| {
            close_modules.close(reason);
        })),
    };
    let upstream_thread = std::thread::spawn(move || {
        let channel = register(&address, 1, 1, Duration::from_secs(5)).unwrap();
        let route = Arc::new(Route::new(Vec::new(), Vec::new(), Vec::new()).unwrap());
        Upstream::serve(
            channel,
            route,
            Liveness::new(Arc::new(|| {})),
            peer_operate,
            hooks,
        )
        .unwrap()
    });
    let (peer_rank, channel) = accept(&listener, 1, 1, Duration::from_secs(5))
        .unwrap()
        .pop()
        .unwrap();
    let remote = Remote::spawn(peer_rank, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let upstream = upstream_thread.join().unwrap();

    let config = testkit::serving::launch().engine_config;
    let leader_binding = WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![crate::executor::tests::GROUP], Arc::clone(&remote))],
    );
    let peer_binding =
        WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());
    let peer_never_makes_room =
        |_: BTreeMap<[u8; 16], u64>| -> anyhow::Result<()> { anyhow::bail!("a peer made room") };

    // Generation 2: the peer's GPU needs 6 MiB and its other GPU none; the scheduler node's GPU
    // needs 4 MiB. One room is made for both GPUs that need it, before the peer goes on.
    let raised = AtomicBool::new(false);
    let rooms = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let peer = scope.spawn(|| {
            let needed = BTreeMap::from([(peer_gpu, 6 * MIB), (idle_gpu, 0)]);
            let made = super::make_room(
                &peer_binding,
                Some(&peer_modules),
                2,
                needed,
                &peer_never_makes_room,
            );
            raised.store(true, Ordering::SeqCst);
            made
        });
        let room = |needed: BTreeMap<[u8; 16], u64>| -> anyhow::Result<()> {
            assert!(
                !raised.load(Ordering::SeqCst),
                "the peer must not raise its quota before its room is made"
            );
            lock(&rooms).push(needed);
            Ok(())
        };
        let needed = BTreeMap::from([(leader_gpu, 4 * MIB)]);
        super::make_room(&leader_binding, None, 2, needed, &room).unwrap();
        peer.join().unwrap().unwrap();
    });
    assert_eq!(
        *lock(&rooms),
        vec![BTreeMap::from([(leader_gpu, 4 * MIB), (peer_gpu, 6 * MIB)])]
    );

    // Generation 3: the epoch's KV cache cannot give the peer's GPU its room. The scheduler node
    // fails with the shortfall and gives the generation back, which cancels the peer with it.
    std::thread::scope(|scope| {
        let peer = scope.spawn(|| {
            let needed = BTreeMap::from([(peer_gpu, 6 * MIB)]);
            super::make_room(
                &peer_binding,
                Some(&peer_modules),
                3,
                needed,
                &peer_never_makes_room,
            )
        });
        let refuse = |_: BTreeMap<[u8; 16], u64>| -> anyhow::Result<()> {
            anyhow::bail!("device 02 still lacks {} bytes", 2 * MIB)
        };
        let refused = super::make_room(&leader_binding, None, 3, BTreeMap::new(), &refuse)
            .expect_err("a room that cannot be made fails the generation");
        let shortfall = format!("still lacks {} bytes", 2 * MIB);
        assert!(format!("{refused:#}").contains(&shortfall), "{refused:#}");
        leader_binding.cancel_peer_prepare(3, &format!("{refused:#}"));
        let cancelled = peer
            .join()
            .unwrap()
            .expect_err("the peer raises nothing once its room is refused");
        assert!(
            format!("{cancelled:#}").contains(&shortfall),
            "{cancelled:#}"
        );
    });

    // Generation 4: neither side needs room, so the peer goes on at once and no KV cache is
    // given back.
    let needed = BTreeMap::from([(peer_gpu, 0)]);
    super::make_room(
        &peer_binding,
        Some(&peer_modules),
        4,
        needed,
        &peer_never_makes_room,
    )
    .unwrap();
    let no_room = |needed: BTreeMap<[u8; 16], u64>| -> anyhow::Result<()> {
        panic!("no device needs room, yet {needed:?} was asked")
    };
    super::make_room(&leader_binding, None, 4, BTreeMap::new(), &no_room).unwrap();

    // Generation 5: the peer failed after loading its modules and before asking for room. The
    // scheduler node fails with the peer's reason and gives back none of the KV cache.
    peer_modules.finish_room_early(5, Err("loading the generation's model failed".to_owned()));
    let failed = super::make_room(
        &leader_binding,
        None,
        5,
        BTreeMap::from([(leader_gpu, 4 * MIB)]),
        &no_room,
    )
    .expect_err("a peer that failed fails the generation");
    assert!(
        format!("{failed:#}").contains("loading the generation's model failed"),
        "{failed:#}"
    );

    remote.close();
    upstream.close();
}

/// Reproduces `HANDOFF.md:210-217`: when the leader drops the peer link while a peer's prepare
/// thread is waiting in `PeerModules::stage_combined_and_wait` (or while `peer-operations` is
/// blocked in `await_staged`), BOTH must wake immediately instead of hanging forever or waiting
/// on an unrelated 600s build timeout.
#[test]
fn peer_disconnect_unblocks_peer_modules_prepare_and_operations_immediately() {
    use std::time::Duration;

    use crate::executor::Route;
    use crate::executor::messages::{DataOperation, OperatedReply};
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::executor::upstream::{Operate, PeerCancelHooks, Upstream};

    let peer_modules = Arc::new(super::PeerModules::default());
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();

    let op_modules = Arc::clone(&peer_modules);
    let peer_operate: Operate = std::sync::Arc::new(move |_, operation| match operation {
        DataOperation::AwaitModules { generation } => op_modules
            .await_staged(generation)
            .map(OperatedReply::Bool)
            .map_err(|e| {
                crate::executor::messages::MainProcessResponseError::non_fatal(format!("{e:#}"))
            }),
        other => Err(
            crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                "unexpected test op: {other:?}"
            )),
        ),
    });
    let cancel_modules = Arc::clone(&peer_modules);
    let close_modules = Arc::clone(&peer_modules);
    let hooks = PeerCancelHooks {
        on_cancel_prepare: Some(Arc::new(move |generation, reason| {
            cancel_modules.cancel(generation, reason);
        })),
        on_disconnect: Some(Arc::new(move |reason| {
            close_modules.close(reason);
        })),
    };

    let upstream_thread = std::thread::spawn(move || {
        let channel = register(&address, 1, 1, Duration::from_secs(5)).unwrap();
        let route = Arc::new(Route::new(Vec::new(), Vec::new(), Vec::new()).unwrap());
        let liveness = Liveness::new(Arc::new(|| {}));
        Upstream::serve(channel, route, liveness, peer_operate, hooks).unwrap()
    });
    let (peer_rank, channel) = accept(&listener, 1, 1, Duration::from_secs(5))
        .unwrap()
        .pop()
        .unwrap();
    let remote = Remote::spawn(peer_rank, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let upstream = upstream_thread.join().unwrap();

    // Park a peer preparation thread waiting on leader decision for generation 2.
    let (staged_tx, staged_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
    let prep_modules = Arc::clone(&peer_modules);
    let prep_thread = std::thread::spawn(move || {
        let res = prep_modules.stage_combined_and_wait(2, Box::new(|_| Ok(())));
        let _ = staged_tx.send(res);
    });
    // Also park `peer-operations` in `AwaitModules` for generation 3 (which never stages).
    let _pending_await = remote
        .operate(DataOperation::AwaitModules { generation: 3 })
        .unwrap();

    // Drop the leader's link (simulating leader crash/disconnect).
    drop(remote);

    let prep_result = staged_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("peer prepare waiter must wake immediately on leader disconnect");
    assert!(prep_result.is_err());
    prep_thread.join().unwrap();

    let (closed_tx, closed_rx) = crossbeam_channel::bounded::<()>(1);
    let close_thread = std::thread::spawn(move || {
        upstream.close();
        let _ = closed_tx.send(());
    });
    closed_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("Upstream::close must not hang on peer-operations awaiting modules");
    close_thread.join().unwrap();
}

/// Verifies out-of-band `CancelPrepare` delivery and multi-peer fail-fast cancellation across
/// real `WeightBinding` + `Remote` + `Upstream` TCP links:
/// 1. `WeightBinding::cancel_peer_prepare` unblocks both a peer's parked prepare thread AND its
///    blocked `peer-operations` thread carrying the leader's exact reason;
/// 2. In a 2-peer world where peer 1 fails `AwaitModules` while peer 2 has not staged yet,
///    `WeightBinding::await_peer_modules` fails fast on peer 1's error AND broadcasts
///    `CancelPrepare` so peer 2's blocked `await_staged` and subsequent `stage_combined_and_wait`
///    both wake immediately with the error.
#[test]
fn leader_prepare_cancel_broadcast_and_multi_peer_fail_fast() {
    use std::time::Duration;

    use crate::executor::Route;
    use crate::executor::messages::{DataOperation, OperatedReply};
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::executor::upstream::{Operate, PeerCancelHooks, Upstream};
    use crate::process::topology::binding::{Target, WeightBinding};

    let spawn_peer = |peer_rank: u32| {
        let peer_modules = Arc::new(super::PeerModules::default());
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();

        let op_modules = Arc::clone(&peer_modules);
        let peer_operate: Operate = std::sync::Arc::new(move |_, operation| match operation {
            DataOperation::AwaitModules { generation } => op_modules
                .await_staged(generation)
                .map(OperatedReply::Bool)
                .map_err(|e| {
                    crate::executor::messages::MainProcessResponseError::non_fatal(format!("{e:#}"))
                }),
            DataOperation::AwaitPrepare { generation } => op_modules
                .await_prepare(generation)
                .map(OperatedReply::Bool)
                .map_err(|e| {
                    crate::executor::messages::MainProcessResponseError::non_fatal(format!("{e:#}"))
                }),
            other => Err(
                crate::executor::messages::MainProcessResponseError::non_fatal(format!(
                    "unexpected test op: {other:?}"
                )),
            ),
        });
        let cancel_modules = Arc::clone(&peer_modules);
        let close_modules = Arc::clone(&peer_modules);
        let hooks = PeerCancelHooks {
            on_cancel_prepare: Some(Arc::new(move |generation, reason| {
                cancel_modules.cancel(generation, reason);
            })),
            on_disconnect: Some(Arc::new(move |reason| {
                close_modules.close(reason);
            })),
        };
        let upstream_thread = std::thread::spawn(move || {
            let channel = register(&address, peer_rank, 1, Duration::from_secs(5)).unwrap();
            let route = Arc::new(Route::new(Vec::new(), Vec::new(), Vec::new()).unwrap());
            let liveness = Liveness::new(Arc::new(|| {}));
            Upstream::serve(channel, route, liveness, peer_operate, hooks).unwrap()
        });
        let (accepted_rank, channel) = accept(&listener, 1, 1, Duration::from_secs(5))
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(accepted_rank, peer_rank);
        let remote = Remote::spawn(accepted_rank, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let upstream = upstream_thread.join().unwrap();
        (peer_modules, remote, upstream)
    };

    let (peer1_modules, remote1, upstream1) = spawn_peer(1);
    let (peer2_modules, remote2, upstream2) = spawn_peer(2);

    let config = testkit::serving::launch().engine_config;
    let leader_binding = Arc::new(WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![
            (vec![crate::executor::tests::GROUP], Arc::clone(&remote1)),
            (vec![crate::executor::tests::GROUP], Arc::clone(&remote2)),
        ],
    ));

    // 1. Out-of-band `cancel_peer_prepare`: park peer 1's prepare thread on gen 2 AND park
    //    peer 1's `peer-operations` thread in `AwaitModules` on gen 3.
    let (prep_tx, prep_rx) = crossbeam_channel::bounded::<anyhow::Result<()>>(1);
    let p1 = Arc::clone(&peer1_modules);
    let prep_thread = std::thread::spawn(move || {
        let _ = prep_tx.send(p1.stage_combined_and_wait(2, Box::new(|_| Ok(()))));
    });
    assert!(!peer1_modules.await_staged(2).unwrap());
    let pending_op = remote1
        .operate(DataOperation::AwaitModules { generation: 3 })
        .unwrap();

    leader_binding.cancel_peer_prepare(2, "leader rank 0 kernel compile failed");
    leader_binding.cancel_peer_prepare(3, "leader prepare aborted");

    let prep_err = prep_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("peer 1 prepare thread must wake on CancelPrepare")
        .expect_err("cancelled prepare must return Err");
    assert!(
        format!("{prep_err:#}").contains("leader rank 0 kernel compile failed"),
        "{prep_err:#}"
    );
    prep_thread.join().unwrap();

    let op_reply = pending_op
        .recv_timeout(Duration::from_secs(2))
        .expect("peer 1 blocked peer-operations must wake out-of-band on CancelPrepare");
    let op_err = op_reply.expect_err("cancelled AwaitModules must fail");
    assert!(
        op_err.message.contains("leader prepare aborted"),
        "expected leader cancel reason, got: {op_err}"
    );

    // 2. Multi-peer fail-fast: peer 1 fails generation 4 immediately while peer 2 has not staged
    //    generation 4 yet (so peer 2's `peer-operations` blocks inside `await_staged(4)`).
    peer1_modules.finish_early(4, Err("peer 1 CUDA compile error".to_owned()));
    let (fail_fast_tx, fail_fast_rx) = crossbeam_channel::bounded(1);
    let binding_bg = Arc::clone(&leader_binding);
    let await_thread = std::thread::spawn(move || {
        let _ = fail_fast_tx.send(binding_bg.await_peer_modules(4));
    });
    let err = fail_fast_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("await_peer_modules must fail fast without waiting on silent peer 2")
        .expect_err("peer 1 error must fail await_peer_modules");
    assert!(
        format!("{err:#}").contains("peer 1 CUDA compile error"),
        "{err:#}"
    );
    await_thread.join().unwrap();

    // Synchronize via a solicited round-trip on generation 7 so we know `CancelPrepare(4)` has
    // arrived on peer 2 AND peer 2's single-threaded `peer-operations` has already woken from
    // `await_staged(4)` before the late staging calls run.
    peer1_modules.finish_early(7, Ok(()));
    peer2_modules.finish_early(7, Ok(()));
    assert!(!leader_binding.await_peer_modules(7).unwrap());

    // Peer 2 must also have received the out-of-band `CancelPrepare(4)` so BOTH Phase 1
    // (`stage_and_wait`, even after `peer-operations` already woke from `await_staged(4)`) and
    // Phase 2 (`stage_combined_and_wait`) fail immediately with the propagated reason.
    let late_phase1 = peer2_modules
        .stage_and_wait(4, Box::new(|_| Ok(())))
        .expect_err("peer 2 Phase 1 must reject cancelled generation 4 after await_staged woke");
    assert!(
        format!("{late_phase1:#}").contains("peer 1 CUDA compile error"),
        "{late_phase1:#}"
    );
    let late_peer2 = peer2_modules
        .stage_combined_and_wait(4, Box::new(|_| Ok(())))
        .expect_err("peer 2 Phase 2 must reject cancelled generation 4");
    assert!(
        format!("{late_peer2:#}").contains("peer 1 CUDA compile error"),
        "{late_peer2:#}"
    );

    // 3. Symmetric Phase 2 fail-fast (`await_peer_prepare`): peer 1 fails Phase 2 on gen 5 while
    //    peer 2's `peer-operations` blocks inside `await_prepare(5)`; once `CancelPrepare(5)`
    //    wakes peer 2's `await_prepare(5)`, late `stage_combined_and_wait(5)` and
    //    `stage_prepare_and_wait(5)` must both fail immediately without blocking.
    peer1_modules.finish_prepare_early(5, Err("peer 1 graph prepare failed".to_owned()));
    let (prep_fail_tx, prep_fail_rx) = crossbeam_channel::bounded(1);
    let binding_bg2 = Arc::clone(&leader_binding);
    let await_prep_thread = std::thread::spawn(move || {
        let _ = prep_fail_tx.send(binding_bg2.await_peer_prepare(5));
    });
    let err5 = prep_fail_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("await_peer_prepare must fail fast without waiting on silent peer 2")
        .expect_err("peer 1 Phase 2 error must fail await_peer_prepare");
    assert!(
        format!("{err5:#}").contains("peer 1 graph prepare failed"),
        "{err5:#}"
    );
    await_prep_thread.join().unwrap();

    // Ensure `peer-operations` on peer 2 has already processed `CancelPrepare(5)` by running a
    // fast solicited check on another generation (`finish_early(6)` -> `await_peer_modules(6)`),
    // then confirm late Phase 2 staging on generation 5 still sees the retained tombstone.
    peer1_modules.finish_early(6, Ok(()));
    peer2_modules.finish_early(6, Ok(()));
    assert!(!leader_binding.await_peer_modules(6).unwrap());

    let late_combined = peer2_modules
        .stage_combined_and_wait(5, Box::new(|_| Ok(())))
        .expect_err("late stage_combined_and_wait(5) must observe retained Cancelled tombstone");
    assert!(
        format!("{late_combined:#}").contains("peer 1 graph prepare failed"),
        "{late_combined:#}"
    );
    let late_prepare = peer2_modules
        .stage_prepare_and_wait(5, Box::new(|_| Ok(())))
        .expect_err("late stage_prepare_and_wait(5) must observe retained Cancelled tombstone");
    assert!(
        format!("{late_prepare:#}").contains("peer 1 graph prepare failed"),
        "{late_prepare:#}"
    );

    remote1.close();
    remote2.close();
    upstream1.close();
    upstream2.close();
}

/// Regression test for `StageTable` `Cancelled` tombstone retention across both Phase 1 (`load`)
/// and Phase 2 (`prepare`): waking `await_staged` / `await_prepare` and calling `run_load` /
/// `run_prepare` must NOT erase `StagedPeer::Cancelled`, so a peer prepare thread arriving later
/// in `stage_and_wait`, `stage_combined_and_wait`, or `stage_prepare_and_wait` still observes the
/// cancellation immediately instead of blocking forever in `done_rx.recv()`.
#[test]
fn cancel_tombstone_persists_across_await_and_run_for_late_staging_threads() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::time::Duration;

        let modules = Arc::new(super::PeerModules::default());

        // Phase 1 (`self.load`): `await_staged` wakes on cancel first, `run_load` also fails, and
        // a subsequent `stage_and_wait` from a late prepare thread still fails immediately.
        let (await1_tx, await1_rx) = crossbeam_channel::bounded(1);
        let m1 = Arc::clone(&modules);
        let await1 = std::thread::spawn(move || {
            let _ = await1_tx.send(m1.await_staged(10));
        });
        modules.cancel(10, "phase 1 cancelled by leader");
        let err_await1 = await1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("await_staged must wake immediately on cancel")
            .expect_err("cancelled await_staged must return Err");
        assert!(
            format!("{err_await1:#}").contains("phase 1 cancelled by leader"),
            "{err_await1:#}"
        );
        await1.join().unwrap();

        let err_run1 = modules
            .run_load(background, 10)
            .expect_err("run_load must fail on retained Cancelled tombstone");
        assert!(
            format!("{err_run1:#}").contains("phase 1 cancelled by leader"),
            "{err_run1:#}"
        );

        let (late1_tx, late1_rx) = crossbeam_channel::bounded(1);
        let m1_late = Arc::clone(&modules);
        let late1 = std::thread::spawn(move || {
            let _ = late1_tx.send(m1_late.stage_and_wait(10, Box::new(|_| Ok(()))));
        });
        let err_late1 = late1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("late stage_and_wait must NOT deadlock after await_staged/run_load saw cancel")
            .expect_err("late stage_and_wait must fail with cancel reason");
        assert!(
            format!("{err_late1:#}").contains("phase 1 cancelled by leader"),
            "{err_late1:#}"
        );
        late1.join().unwrap();

        // Phase 2 (`self.prepare`): `await_prepare` wakes on cancel first, `run_prepare` also fails,
        // and subsequent `stage_combined_and_wait` / `stage_prepare_and_wait` both fail immediately.
        let (await2_tx, await2_rx) = crossbeam_channel::bounded(1);
        let m2 = Arc::clone(&modules);
        let await2 = std::thread::spawn(move || {
            let _ = await2_tx.send(m2.await_prepare(11));
        });
        modules.cancel(11, "phase 2 cancelled by leader");
        let err_await2 = await2_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("await_prepare must wake immediately on cancel")
            .expect_err("cancelled await_prepare must return Err");
        assert!(
            format!("{err_await2:#}").contains("phase 2 cancelled by leader"),
            "{err_await2:#}"
        );
        await2.join().unwrap();

        let err_run2 = modules
            .run_prepare(background, 11)
            .expect_err("run_prepare must fail on retained Cancelled tombstone");
        assert!(
            format!("{err_run2:#}").contains("phase 2 cancelled by leader"),
            "{err_run2:#}"
        );

        let (late2_tx, late2_rx) = crossbeam_channel::bounded(1);
        let m2_late = Arc::clone(&modules);
        let late2 = std::thread::spawn(move || {
            let combined = m2_late.stage_combined_and_wait(11, Box::new(|_| Ok(())));
            let prepare = m2_late.stage_prepare_and_wait(11, Box::new(|_| Ok(())));
            let _ = late2_tx.send((combined, prepare));
        });
        let (res_combined, res_prepare) = late2_rx.recv_timeout(Duration::from_secs(2)).expect(
            "late Phase 2 staging must NOT deadlock after await_prepare/run_prepare saw cancel",
        );
        let err_combined = res_combined.expect_err("late stage_combined_and_wait must fail");
        let err_prepare = res_prepare.expect_err("late stage_prepare_and_wait must fail");
        assert!(
            format!("{err_combined:#}").contains("phase 2 cancelled by leader"),
            "{err_combined:#}"
        );
        assert!(
            format!("{err_prepare:#}").contains("phase 2 cancelled by leader"),
            "{err_prepare:#}"
        );
        late2.join().unwrap();
    });
}

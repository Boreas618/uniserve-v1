//! Pure-CPU unit tests for the sanitizer worker's pacing, staggered module loading, drop-before-
//! forget candidate release, cuBLASLt warmup guard, and [`ops::SourceScope`] inheritance across
//! scoped rank threads.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use platform::DeviceId;

use super::super::progress::IntraStepPace;
use super::candidate::release_candidate_replacement;
use super::memory::CublasLtWarmupGuard;
use super::pacing::{
    COLOCATED_DUTY_MULTIPLIER, COLOCATED_INTRA_STEP_MAX_YIELD, COLOCATED_INTRA_STEP_MIN_YIELD,
    StaggeredModulePacer, effective_intra_step_pace_for, staggered_device_init,
    staggered_load_schedule,
};
use super::rank::{spawn_rank, spawn_scoped_with_scope};

#[test]
fn staggered_device_init_serializes_devices_in_order_with_pacing() {
    let devices = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    let pace = IntraStepPace {
        collective_min_launches: 1,
        launch_stride: 1,
        duty_multiplier: 4,
        min_yield: Duration::from_millis(5),
        max_yield: Duration::from_millis(20),
    };
    let mut order = Vec::new();
    let began = Instant::now();
    let results = staggered_device_init(&devices, pace, |device| -> Result<i32, ()> {
        order.push(device.0);
        Ok(device.0)
    });
    let elapsed = began.elapsed();

    assert_eq!(order, vec![0, 1, 2, 3]);
    assert_eq!(results.len(), 4);
    assert!(
        elapsed >= Duration::from_millis(12),
        "expected >= 3 inter-device yields of >= 5ms, got {elapsed:?}"
    );
}

#[test]
fn staggered_module_pacer_serializes_concurrent_ranks_and_enforces_cooldown() {
    let pacer = Arc::new(StaggeredModulePacer::new(
        2,
        Duration::from_millis(6),
        Duration::from_millis(30),
    ));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));

    let began = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let pacer = Arc::clone(&pacer);
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            let completed = Arc::clone(&completed);
            scope.spawn(move || {
                for _ in 0..2 {
                    pacer.run(|| {
                        let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                        peak.fetch_max(now, Ordering::AcqRel);
                        std::thread::sleep(Duration::from_millis(2));
                        active.fetch_sub(1, Ordering::AcqRel);
                        completed.fetch_add(1, Ordering::AcqRel);
                    });
                }
            });
        }
    });
    let elapsed = began.elapsed();

    assert_eq!(completed.load(Ordering::Acquire), 8);
    assert_eq!(
        peak.load(Ordering::Acquire),
        1,
        "staggered module pacer must allow at most one concurrent GPU module load"
    );
    // 8 serialized loads (2 ms each) with 7 inter-load cooldowns (>= 6 ms each) >= 58 ms.
    assert!(
        elapsed >= Duration::from_millis(45),
        "expected closed-loop cooldown across 8 staggered loads, got {elapsed:?}"
    );
}

#[test]
fn staggered_load_schedule_interleaves_ranks_round_robin_per_key() {
    let per_rank = vec![
        BTreeSet::from(["k0", "k1", "k_only_r0"]),
        BTreeSet::from(["k0", "k1"]),
        BTreeSet::from(["k0", "k1", "k_only_r2"]),
        BTreeSet::from(["k0", "k1"]),
    ];
    let schedule = staggered_load_schedule(&per_rank);
    assert_eq!(
        schedule,
        vec![
            (0, "k0"),
            (1, "k0"),
            (2, "k0"),
            (3, "k0"),
            (0, "k1"),
            (1, "k1"),
            (2, "k1"),
            (3, "k1"),
            (0, "k_only_r0"),
            (2, "k_only_r2"),
        ]
    );
    // Consecutive loads never hammer the same rank back-to-back while multiple ranks share keys.
    for pair in schedule.windows(2) {
        assert_ne!(pair[0].0, pair[1].0);
    }
}

#[test]
fn multi_host_intra_step_pace_uses_symmetric_yield_without_feedback_amplification() {
    let single_host = effective_intra_step_pace_for(Duration::ZERO, false);
    assert_eq!(single_host.duty_multiplier, COLOCATED_DUTY_MULTIPLIER);
    assert_eq!(
        single_host.yield_for(Duration::from_millis(25)),
        COLOCATED_INTRA_STEP_MAX_YIELD
    );

    // Multi-host pacing returns the exact same deterministic yield on both hosts regardless of
    // whether one host waited inside a cross-host collective, preventing anti-phase ping-pong.
    let multi_host = effective_intra_step_pace_for(Duration::ZERO, true);
    assert_eq!(multi_host.duty_multiplier, 0);
    assert_eq!(
        multi_host.yield_for(Duration::from_micros(500)),
        COLOCATED_INTRA_STEP_MIN_YIELD
    );
    assert_eq!(
        multi_host.yield_for(Duration::from_millis(180)),
        COLOCATED_INTRA_STEP_MIN_YIELD
    );

    // SanitizerPacer escalation still raises the symmetric multi-host yield cleanly up to cap.
    let escalated = effective_intra_step_pace_for(Duration::from_millis(64), true);
    assert_eq!(
        escalated.yield_for(Duration::from_millis(180)),
        Duration::from_millis(16)
    );
}

/// Candidate `(runner, model, region)` must be dropped strictly before `forget` executes so tensor
/// leases are gone before VMM flush/free.
#[test]
fn release_candidate_replacement_drops_before_forget() {
    use std::sync::Mutex as StdMutex;

    struct DropTag {
        name: &'static str,
        events: Arc<StdMutex<Vec<&'static str>>>,
    }
    impl Drop for DropTag {
        fn drop(&mut self) {
            self.events.lock().unwrap().push(self.name);
        }
    }

    let events = Arc::new(StdMutex::new(Vec::new()));
    let model = DropTag {
        name: "model",
        events: Arc::clone(&events),
    };
    let runner = DropTag {
        name: "runner",
        events: Arc::clone(&events),
    };
    let region = DropTag {
        name: "region",
        events: Arc::clone(&events),
    };
    let had_region =
        release_candidate_replacement(Some((model, runner, Some(region), Vec::new())), |_| {
            events.lock().unwrap().push("forget");
            Ok(())
        })
        .unwrap();
    assert!(had_region);
    let log = events.lock().unwrap().clone();
    assert_eq!(log, vec!["runner", "model", "region", "forget"]);
}

/// Dropping `CublasLtWarmupGuard` on an early error return joins its background thread instead of
/// detaching an orphan warmup thread.
#[test]
fn cublaslt_warmup_guard_joins_background_thread_on_early_drop() {
    let finished = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&finished);
    let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(0);
    let handle = std::thread::spawn(move || {
        let _ = release_rx.recv();
        flag.store(true, Ordering::SeqCst);
        None
    });
    let releaser = std::thread::spawn(move || {
        // Yield briefly so the main thread enters `CublasLtWarmupGuard::drop` -> `join()`.
        for _ in 0..32 {
            std::thread::yield_now();
        }
        let _ = release_tx.send(());
    });
    {
        let _guard = CublasLtWarmupGuard::from_handle(handle);
    }
    releaser.join().unwrap();
    assert!(
        finished.load(Ordering::SeqCst),
        "CublasLtWarmupGuard::drop must join its background thread before returning"
    );
}

/// Regression test for `#1256` Regression #4 / `#1258`: `spawn_rank` must capture and enter the
/// parent thread's [`ops::SourceScope`] inside every `sanitizer-rank-{index}` thread so
/// `remodel_rank` / `open_candidate` -> `crate::modules::kernels::generation` observe the epoch's
/// real non-`meta` `Build` and kernel `Sources` instead of `ops::current_scope() == None`.
#[test]
fn spawn_rank_inherits_parent_source_scope_and_non_meta_build() {
    let parent_build = Arc::new(builder::Build::new(
        "tc-sm100-sanitizer",
        "sm_100a",
        "NVIDIA GB200",
    ));
    let parent_sources = Arc::new(ops::compute::Sources::of([(
        "sanitizer-test-pkg",
        "kernel.cu",
        "// real sm100 kernel",
    )]));
    let parent_scope = ops::SourceScope::with_build_and_sources(
        Some(Arc::clone(&parent_build)),
        Some(Arc::clone(&parent_sources)),
    );
    let _parent_guard = parent_scope.enter();

    let observed = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|index| {
                let expected_build = Arc::clone(&parent_build);
                spawn_rank(scope, index, move || {
                    let child_scope = ops::current_scope()
                        .expect("spawn_rank child thread must enter parent ops::SourceScope");
                    let child_build = child_scope
                        .build()
                        .expect("inherited SourceScope must preserve parent Build");
                    assert!(
                        Arc::ptr_eq(&child_build, &expected_build),
                        "spawn_rank must inherit the exact parent Build, not a meta fallback"
                    );
                    assert_ne!(child_build.target, "meta");
                    assert_eq!(child_build.target, "sm_100a");
                    assert_eq!(child_build.device, "NVIDIA GB200");
                    assert_eq!(child_build.toolchain, "tc-sm100-sanitizer");

                    let sources = child_scope.sources();
                    let source = sources
                        .file("sanitizer-test-pkg", "kernel.cu")
                        .expect("inherited SourceScope must carry parent Sources");
                    assert_eq!(source.text.as_ref(), "// real sm100 kernel");

                    // Confirm `modules::kernels::generation` resolves through the inherited scope
                    // instead of constructing a detached `meta_build()` scope.
                    let generation = crate::modules::kernels::generation(7);
                    let gen_source = generation
                        .sources()
                        .file("sanitizer-test-pkg", "kernel.cu")
                        .expect("modules::kernels::generation must use inherited SourceScope");
                    assert_eq!(gen_source.text.as_ref(), "// real sm100 kernel");

                    child_scope
                })
                .expect("spawning sanitizer rank thread")
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread panicked"))
            .collect::<Vec<_>>()
    });

    // Mutating the parent scope's Build must be visible through every returned child SourceScope,
    // proving they share the exact same underlying `SourceScope` state.
    let updated_build = Arc::new(builder::Build::new(
        "tc-sm100-updated",
        "sm_100a",
        "NVIDIA GB200",
    ));
    parent_scope.set_build(Arc::clone(&updated_build));
    for child_scope in observed {
        let seen = child_scope.build().expect("updated build visible");
        assert!(Arc::ptr_eq(&seen, &updated_build));
    }
}

/// Verifies `spawn_scoped_with_scope` (used by `open_sanitizer_ranks` as well as `spawn_rank`)
/// inherits the active parent `ops::SourceScope` and cleanly leaves `current_scope()` as `None`
/// when the parent has no entered scope.
#[test]
fn spawn_scoped_with_scope_propagates_parent_scope_and_handles_absent_scope() {
    let parent_build = Arc::new(builder::Build::new(
        "tc-open-sm100",
        "sm_100a",
        "NVIDIA GB200",
    ));
    let parent_scope =
        ops::SourceScope::with_build_and_sources(Some(Arc::clone(&parent_build)), None);

    std::thread::scope(|scope| {
        let _parent_guard = parent_scope.enter();
        let build = spawn_scoped_with_scope(scope, "sanitizer-open-0".to_owned(), || {
            let child_scope = ops::current_scope()
                .expect("spawn_scoped_with_scope must enter parent ops::SourceScope");
            child_scope.build().expect("parent Build must be visible")
        })
        .expect("spawning sanitizer-open thread")
        .join()
        .expect("sanitizer-open thread panicked");
        assert!(Arc::ptr_eq(&build, &parent_build));
        assert_ne!(build.target, "meta");
    });

    // Run on a clean thread with no entered `SourceScope`: `spawn_rank` must not fabricate one.
    std::thread::spawn(|| {
        assert!(ops::current_scope().is_none());
        std::thread::scope(|scope| {
            let seen = spawn_rank(scope, 0, ops::current_scope)
                .expect("spawning unscoped rank thread")
                .join()
                .expect("unscoped rank thread panicked");
            assert!(seen.is_none());
        });
    })
    .join()
    .expect("clean thread panicked");
}

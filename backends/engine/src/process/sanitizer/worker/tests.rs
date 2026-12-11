//! Pure-CPU unit tests for the sanitizer worker's drop-before-forget candidate release and
//! [`ops::SourceScope`] inheritance across scoped rank threads.

use std::sync::Arc;

use super::candidate::release_candidate_replacement;
use super::rank::{spawn_rank, spawn_scoped_with_scope};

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

/// `spawn_rank` must capture and enter the parent thread's [`ops::SourceScope`] inside every
/// `sanitizer-rank-{index}` thread so candidate remodeling and kernel generation lookups observe
/// the epoch's real non-`meta` `Build` and kernel `Sources`.
#[test]
fn spawn_rank_inherits_parent_source_scope_and_non_meta_build() {
    let parent_build = Arc::new(builder::Build::new(
        "tc-sanitizer-test",
        "test-arch",
        "test-gpu",
    ));
    let parent_sources = Arc::new(ops::compute::Sources::of([(
        "sanitizer-test-pkg",
        "kernel.cu",
        "// test kernel",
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
                    assert_eq!(child_build.target, "test-arch");
                    assert_eq!(child_build.device, "test-gpu");
                    assert_eq!(child_build.toolchains.all, "tc-sanitizer-test");

                    let sources = child_scope.sources();
                    let source = sources
                        .file("sanitizer-test-pkg", "kernel.cu")
                        .expect("inherited SourceScope must carry parent Sources");
                    assert_eq!(source.text.as_ref(), "// test kernel");

                    let generation = crate::modules::kernels::generation(7);
                    let gen_source = generation
                        .sources()
                        .file("sanitizer-test-pkg", "kernel.cu")
                        .expect("modules::kernels::generation must use inherited SourceScope");
                    assert_eq!(gen_source.text.as_ref(), "// test kernel");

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
        "tc-sanitizer-updated",
        "test-arch",
        "test-gpu",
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
    let parent_build = Arc::new(builder::Build::new("tc-open-test", "test-arch", "test-gpu"));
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

#[test]
fn spawn_rank_inherits_isolated_private_scope_stream_scope_and_cancel() {
    use crate::process::control::host::{CancelSignal, EpochContext};

    let cancel = Arc::new(CancelSignal::default());
    let private_scope = platform::private::PrivateScope::new();
    let stream_scope = platform::StreamScope::new();
    let mut ctx = EpochContext::default();
    ctx.stream_scope = Some(stream_scope);
    ctx.private_scope = Some(private_scope);
    ctx.cancel = Some(Arc::clone(&cancel));
    let _guard = ctx.enter();

    let (has_private, has_stream, same_cancel) = std::thread::scope(|scope| {
        spawn_rank(scope, 0, || {
            let child = EpochContext::current();
            (
                platform::private::current_scope().is_some(),
                platform::current_stream_scope().is_some(),
                child
                    .cancel
                    .as_ref()
                    .is_some_and(|c| Arc::ptr_eq(c, &cancel)),
            )
        })
        .expect("spawn_rank")
        .join()
        .expect("rank panicked")
    });
    assert!(has_private);
    assert!(has_stream);
    assert!(same_cancel);
}

#[test]
fn step_sync_coordinates_multi_rank_rounds_and_aborts_immediately_on_cancel() {
    use std::time::{Duration, Instant};

    use platform::driver_gate::GroupMode;

    use crate::process::control::host::CancelSignal;

    use super::replay::StepSync;

    // 1. 4 ranks complete both GraphSubmit and Eager rounds cleanly without holding driver_gate
    // across step boundaries.
    let cancel = Arc::new(CancelSignal::default());
    let sync = StepSync::new(4, Arc::clone(&cancel));
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let sync = Arc::clone(&sync);
                scope.spawn(move || {
                    for mode in [
                        GroupMode::GraphSubmit,
                        GroupMode::Eager,
                        GroupMode::GraphSubmit,
                    ] {
                        let permit = sync.enter(mode).expect("all 4 ranks rendezvous cleanly");
                        drop(permit);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("rank round completed");
        }
    });

    // 2. When 3 of 4 ranks block waiting for rank 3, triggering `CancelSignal` wakes all 3 in
    // milliseconds with a cancellation error.
    let cancel = Arc::new(CancelSignal::default());
    let sync = StepSync::new(4, Arc::clone(&cancel));
    let arrived = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let started = Instant::now();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let sync = Arc::clone(&sync);
                let arrived = Arc::clone(&arrived);
                scope.spawn(move || {
                    arrived.fetch_add(1, std::sync::atomic::Ordering::Release);
                    let err = match sync.enter(GroupMode::Eager) {
                        Err(err) => err,
                        Ok(_) => panic!("cancelled StepSync must abort"),
                    };
                    assert!(
                        err.to_string().contains("cancelled"),
                        "unexpected error: {err:#}"
                    );
                })
            })
            .collect();

        // Trigger cancel once threads are spawned; `on_cancel` wakes all waiting threads even if
        // they entered before or after `trigger()`.
        cancel.trigger();
        for h in handles {
            h.join().expect("cancelled waiter exited cleanly");
        }
    });
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "StepSync cancellation took {:?}",
        started.elapsed()
    );
}

/// Verifies P0-2(a): multi-GPU `settle_sanitizer_devices` (`devices.len() > 1`) propagates the
/// caller's `EpochContext` (`PrivateScope`) to every scoped settle worker thread so every GPU
/// settles into its isolated `StorageTag::Sanitizer` backend and NEVER falls back to live
/// serving's default scope.
#[test]
fn multi_gpu_settle_sanitizer_devices_preserves_private_scope_without_polluting_serving() {
    use std::sync::Mutex;

    use platform::DeviceId;
    use platform::private::{PrivateScope, StorageAccounting, StorageTag};

    use crate::process::control::host::EpochContext;

    struct RecordingAccounting {
        windows: Mutex<Vec<(DeviceId, StorageTag)>>,
    }

    impl RecordingAccounting {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                windows: Mutex::new(Vec::new()),
            })
        }
    }

    impl StorageAccounting for RecordingAccounting {
        fn charge(&self, _device: DeviceId, _total_bytes: u64) -> platform::Result<()> {
            Ok(())
        }
        fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
            Ok(())
        }
        fn end_window(
            &self,
            device: DeviceId,
            tag: StorageTag,
            _bytes: u64,
        ) -> platform::Result<()> {
            self.windows.lock().unwrap().push((device, tag));
            Ok(())
        }
        fn reclaim(&self, _device: DeviceId, _bytes: u64) -> platform::Result<bool> {
            Ok(false)
        }
    }

    let dev0 = DeviceId(9_201);
    let dev1 = DeviceId(9_202);
    let serving_backend = RecordingAccounting::new();
    let sanitizer_backend = RecordingAccounting::new();

    // Register live serving on both GPUs in the process default scope.
    let _serving_g0 = platform::private::register(
        dev0,
        Arc::clone(&serving_backend) as Arc<dyn StorageAccounting>,
    )
    .unwrap();
    let _serving_g1 = platform::private::register(
        dev1,
        Arc::clone(&serving_backend) as Arc<dyn StorageAccounting>,
    )
    .unwrap();

    // Enter an isolated sanitizer `EpochContext` with its own `PrivateScope` and register both GPUs.
    let private_scope = PrivateScope::new();
    let mut ctx = EpochContext::default();
    ctx.private_scope = Some(private_scope);
    let _ctx_guard = ctx.enter();

    let _san_g0 = platform::private::register(
        dev0,
        Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
    )
    .unwrap();
    let _san_g1 = platform::private::register(
        dev1,
        Arc::clone(&sanitizer_backend) as Arc<dyn StorageAccounting>,
    )
    .unwrap();

    super::memory::settle_sanitizer_devices(&[dev0, dev1]);

    // Live serving backends must receive ZERO windows from multi-GPU sanitizer settlement.
    assert!(
        serving_backend.windows.lock().unwrap().is_empty(),
        "multi-GPU settle_sanitizer_devices leaked into serving default_scope: {:?}",
        serving_backend.windows.lock().unwrap()
    );
    // Isolated sanitizer backend must receive `StorageTag::Sanitizer` windows for BOTH GPUs.
    let mut settled = sanitizer_backend.windows.lock().unwrap().clone();
    settled.sort_by_key(|(dev, _)| dev.0);
    assert_eq!(
        settled,
        vec![(dev0, StorageTag::Sanitizer), (dev1, StorageTag::Sanitizer)]
    );
}

/// Verifies P0-5: `run_offline_step_sequence` coordinates all ranks across prefix steps and the
/// target diagnostic step even when some ranks have `comparison = None` (`shadow_peak == 0`, e.g.
/// asymmetric PP/EP stages) with zero `StepSync` deadlock, and immediately aborts sibling ranks if
/// any rank fails early.
#[test]
fn offline_diagnostic_step_sequence_completes_with_asymmetric_ranks_and_aborts_on_rank_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use platform::driver_gate::GroupMode;

    use crate::process::control::host::CancelSignal;

    use super::candidate::run_offline_step_sequence;
    use super::replay::StepSync;

    // 1. Asymmetric 4-rank run: ranks 0 & 2 compare operators (`Some`), ranks 1 & 3 have
    //    `shadow_peak == 0` (`None`) and still participate in all 2 prefix steps + target step.
    let cancel = Arc::new(CancelSignal::default());
    let sync = StepSync::new(4, Arc::clone(&cancel));
    let prefix_visits = Arc::new(AtomicUsize::new(0));
    let diagnostic_runs = Arc::new(AtomicUsize::new(0));
    let participate_runs = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();

    let outcomes: Vec<anyhow::Result<usize>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4_usize)
            .map(|rank| {
                let sync = Arc::clone(&sync);
                let cancel = Arc::clone(&cancel);
                let prefix_visits = Arc::clone(&prefix_visits);
                let diagnostic_runs = Arc::clone(&diagnostic_runs);
                let participate_runs = Arc::clone(&participate_runs);
                let comparison = (rank % 2 == 0).then_some(rank);
                scope.spawn(move || {
                    let mut unit = ();
                    run_offline_step_sequence(
                        &mut unit,
                        2,
                        comparison,
                        (&sync, &cancel),
                        |(), _step| {
                            let _permit = sync.enter(GroupMode::Eager)?;
                            prefix_visits.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        },
                        |(), _ctx| {
                            let _permit = sync.enter(GroupMode::Eager)?;
                            diagnostic_runs.fetch_add(1, Ordering::Relaxed);
                            Ok(3_usize)
                        },
                        |()| {
                            let _permit = sync.enter(GroupMode::Eager)?;
                            participate_runs.fetch_add(1, Ordering::Relaxed);
                            Ok(0_usize)
                        },
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "asymmetric offline diagnostic must not deadlock: {:?}",
        started.elapsed()
    );
    let counts: Vec<usize> = outcomes.into_iter().map(Result::unwrap).collect();
    assert_eq!(counts, vec![3, 0, 3, 0]);
    assert_eq!(prefix_visits.load(Ordering::Relaxed), 8);
    assert_eq!(diagnostic_runs.load(Ordering::Relaxed), 2);
    assert_eq!(participate_runs.load(Ordering::Relaxed), 2);

    // 2. If one rank errors on prefix step 0, `StepSyncGuard` aborts `StepSync` immediately so the
    //    other 3 ranks wake and return `Err` instead of hanging.
    let cancel = Arc::new(CancelSignal::default());
    let sync = StepSync::new(4, Arc::clone(&cancel));
    let err_started = Instant::now();
    let err_outcomes: Vec<anyhow::Result<usize>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4_usize)
            .map(|rank| {
                let sync = Arc::clone(&sync);
                let cancel = Arc::clone(&cancel);
                scope.spawn(move || {
                    let mut unit = ();
                    run_offline_step_sequence(
                        &mut unit,
                        1,
                        Some(()),
                        (&sync, &cancel),
                        |(), _| {
                            if rank == 1 {
                                anyhow::bail!("simulated diagnostic region OOM on rank 1");
                            }
                            let _permit = sync.enter(GroupMode::Eager)?;
                            Ok(())
                        },
                        |(), ()| {
                            let _permit = sync.enter(GroupMode::Eager)?;
                            Ok(1)
                        },
                        |()| Ok(0),
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(
        err_started.elapsed() < Duration::from_secs(2),
        "failed offline diagnostic rank must abort StepSync promptly: {:?}",
        err_started.elapsed()
    );
    assert!(err_outcomes.iter().all(Result::is_err));
}

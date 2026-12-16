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
    platform::background::run(platform::Admission::Immediate, |background| {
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
                    spawn_rank(background, scope, index, move |_| {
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
    });
}

/// Verifies `spawn_scoped_with_scope` (used by `open_sanitizer_ranks` as well as `spawn_rank`)
/// inherits the active parent `ops::SourceScope` and cleanly leaves `current_scope()` as `None`
/// when the parent has no entered scope.
#[test]
fn spawn_scoped_with_scope_propagates_parent_scope_and_handles_absent_scope() {
    let parent_build = Arc::new(builder::Build::new("tc-open-test", "test-arch", "test-gpu"));
    let parent_scope =
        ops::SourceScope::with_build_and_sources(Some(Arc::clone(&parent_build)), None);

    platform::background::run(platform::Admission::Immediate, |background| {
        std::thread::scope(|scope| {
            let _parent_guard = parent_scope.enter();
            let build =
                spawn_scoped_with_scope(background, scope, "sanitizer-open-0".to_owned(), |_| {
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
    });

    // Run on a clean thread with no entered `SourceScope`: `spawn_rank` must not fabricate one.
    platform::background::run(platform::Admission::Immediate, |background| {
        assert!(ops::current_scope().is_none());
        std::thread::scope(|scope| {
            let seen = spawn_rank(background, scope, 0, |_| ops::current_scope())
                .expect("spawning unscoped rank thread")
                .join()
                .expect("unscoped rank thread panicked");
            assert!(seen.is_none());
        });
    });
}

#[test]
fn spawn_rank_inherits_isolated_private_scope_stream_scope_and_cancel() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
            spawn_rank(background, scope, 0, |_| {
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
    });
}

#[test]
fn step_sync_coordinates_multi_rank_rounds_and_aborts_immediately_on_cancel() {
    use std::time::{Duration, Instant};

    use platform::DeviceId;
    use platform::driver_gate::GroupMode;

    use crate::process::control::host::CancelSignal;
    use crate::process::sanitizer::group::Peers;

    use super::replay::StepSync;

    // 1. 4 ranks complete both GraphSubmit and Eager rounds cleanly without holding driver_gate
    // across step boundaries.
    let cancel = Arc::new(CancelSignal::default());
    let peers = Arc::new(Peers::alone(Arc::clone(&cancel)));
    let sync = StepSync::new(4, Arc::clone(&cancel));
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4_i32)
            .map(|rank| {
                let sync = Arc::clone(&sync);
                let peers = Arc::clone(&peers);
                scope.spawn(move || {
                    for mode in [
                        GroupMode::GraphSubmit,
                        GroupMode::Eager,
                        GroupMode::GraphSubmit,
                    ] {
                        sync.dispatch_step(DeviceId(rank), None, mode, &peers, || Ok(()))
                            .expect("all 4 ranks rendezvous cleanly");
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
    let peers = Arc::new(Peers::alone(Arc::clone(&cancel)));
    let sync = StepSync::new(4, Arc::clone(&cancel));
    let arrived = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let started = Instant::now();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3_i32)
            .map(|rank| {
                let sync = Arc::clone(&sync);
                let peers = Arc::clone(&peers);
                let arrived = Arc::clone(&arrived);
                scope.spawn(move || {
                    arrived.fetch_add(1, std::sync::atomic::Ordering::Release);
                    let err = match sync.dispatch_step(
                        DeviceId(rank),
                        None,
                        GroupMode::Eager,
                        &peers,
                        || Ok(()),
                    ) {
                        Err(err) => err,
                        Ok(()) => panic!("cancelled StepSync must abort"),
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

static GPU_SETTLE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Verifies P0-2(a): multi-GPU `settle_sanitizer_devices` (`devices.len() > 1`) propagates the
/// caller's `EpochContext` (`PrivateScope`) to every scoped settle worker thread so every GPU
/// settles into its isolated `StorageTag::Sanitizer` backend and NEVER falls back to live
/// serving's default scope.
#[test]
fn multi_gpu_settle_sanitizer_devices_preserves_private_scope_without_polluting_serving() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
            fn apply_delta(
                &self,
                _device: DeviceId,
                _seq: u64,
                _delta_bytes: i64,
            ) -> platform::Result<()> {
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

        let _serial = GPU_SETTLE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (dev0, dev1) = if platform::DeviceId::count().unwrap_or(0) >= 2 {
            (DeviceId(0), DeviceId(1))
        } else {
            (DeviceId(9_201), DeviceId(9_202))
        };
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

        super::memory::settle_sanitizer_devices(background, &[dev0, dev1]).unwrap();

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
    });
}

/// Verifies `#2176` P0: `settle_sanitizer_device` and multi-GPU `settle_sanitizer_devices` never
/// swallow `OutsideExceeded` / `Error::Quota` or window failures returned by `end_window`.
#[test]
fn settle_sanitizer_device_propagates_quota_and_window_errors_without_swallowing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use platform::DeviceId;
        use platform::private::{PrivateScope, StorageAccounting, StorageTag};

        use crate::process::control::host::EpochContext;

        struct FailingWindowAccounting {
            fail_device: DeviceId,
        }

        impl StorageAccounting for FailingWindowAccounting {
            fn apply_delta(
                &self,
                _device: DeviceId,
                _seq: u64,
                _delta_bytes: i64,
            ) -> platform::Result<()> {
                Ok(())
            }
            fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
                Ok(())
            }
            fn end_window(
                &self,
                device: DeviceId,
                _tag: StorageTag,
                _bytes: u64,
            ) -> platform::Result<()> {
                if device == self.fail_device {
                    return Err(platform::Error::Quota(
                        "simulated OutsideExceeded on sanitizer window_end".into(),
                    ));
                }
                Ok(())
            }
            fn reclaim(&self, _device: DeviceId, _bytes: u64) -> platform::Result<bool> {
                Ok(false)
            }
        }

        let _serial = GPU_SETTLE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (ok_dev, fail_dev) = if platform::DeviceId::count().unwrap_or(0) >= 2 {
            (DeviceId(0), DeviceId(1))
        } else {
            (DeviceId(9_211), DeviceId(9_212))
        };
        let backend = Arc::new(FailingWindowAccounting {
            fail_device: fail_dev,
        });

        let mut ctx = EpochContext::default();
        ctx.private_scope = Some(PrivateScope::new());
        let _ctx_guard = ctx.enter();

        let _g0 =
            platform::private::register(ok_dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>)
                .unwrap();
        let _g1 = platform::private::register(
            fail_dev,
            Arc::clone(&backend) as Arc<dyn StorageAccounting>,
        )
        .unwrap();

        super::memory::settle_sanitizer_device(background, ok_dev)
            .expect("healthy device settles cleanly");
        let single_err = super::memory::settle_sanitizer_device(background, fail_dev)
            .expect_err("single-GPU settle_sanitizer_device must propagate Quota error");
        assert!(
            format!("{single_err:#}").contains("OutsideExceeded"),
            "expected Quota/OutsideExceeded error, got: {single_err:#}"
        );

        let multi_err = super::memory::settle_sanitizer_devices(background, &[ok_dev, fail_dev])
            .expect_err("multi-GPU settle_sanitizer_devices must propagate Quota error");
        assert!(
            format!("{multi_err:#}").contains("OutsideExceeded"),
            "expected Quota/OutsideExceeded error, got: {multi_err:#}"
        );
    });
}

/// Verifies `#2186` P0: single-host `Role::Alone` in `connect_leader_peers` returns a never-closing
/// `lost_rx` channel so `run_leader_loop` (`next_leader_event`) never fires a spurious
/// `"peer disconnected"` poisoned teardown after `GoldenRef` warmup and delivers
/// `PublishReference`, `Verify`, `Shutdown`, and `CancelSignal` cleanly.
#[test]
fn alone_role_leader_loop_delivers_publish_verify_shutdown_without_spurious_peer_disconnect() {
    use std::sync::Mutex;

    use crate::process::control::host::CancelSignal;
    use crate::process::sanitizer::worker::{
        LeaderLoopEvent, connect_leader_peers, next_leader_event,
    };
    use crate::process::sanitizer::{Role, SanitizerRequest, SanitizerRunConfig};

    let launch = testkit::serving::launch();
    let golden = launch.engine_config.graph_options();
    let tolerance = launch.engine_config.sanitizer.tolerance;
    let mut spec = SanitizerRunConfig {
        role: Role::Alone,
        launch,
        storage: crate::storage::client::StorageLaunch {
            socket: String::new(),
            deployment: String::new(),
            claim: [0; 16],
            tcp: None,
            peers: Vec::new(),
            epoch: 1,
            standby: false,
            standby_storage: proto::request::StandbyStorage::default(),
        },
        golden: golden.clone(),
        batches: Vec::new(),
        replay_tokens: 1,
        room: None,
        pre_resolved_env: None,
    };
    let peer_lost = Arc::new(Mutex::new(None));
    let leader_diag = Arc::new(Mutex::new(None));
    let cancel = Arc::new(CancelSignal::default());

    let (_peers, lost_rx) =
        connect_leader_peers(&mut spec, &peer_lost, &leader_diag, &cancel).unwrap();
    let cancel_rx = cancel.channel();
    let (req_tx, req_rx) = crossbeam_channel::unbounded();

    // `lost_rx` MUST remain permanently pending (never Disconnected) for `Role::Alone`.
    assert!(matches!(
        lost_rx.try_recv(),
        Err(crossbeam_channel::TryRecvError::Empty)
    ));

    // Deliver `PublishReference`, `Verify`, and `Shutdown` sequentially through `next_leader_event`.
    req_tx.send(SanitizerRequest::PublishReference).unwrap();
    assert!(matches!(
        next_leader_event(&req_rx, &cancel_rx, &lost_rx),
        LeaderLoopEvent::Request(SanitizerRequest::PublishReference)
    ));

    req_tx
        .send(SanitizerRequest::Verify {
            generation: 2,
            stated: Box::new(golden.clone()),
            golden: Box::new(golden),
            tolerance,
        })
        .unwrap();
    assert!(matches!(
        next_leader_event(&req_rx, &cancel_rx, &lost_rx),
        LeaderLoopEvent::Request(SanitizerRequest::Verify { generation: 2, .. })
    ));

    req_tx.send(SanitizerRequest::Shutdown).unwrap();
    assert!(matches!(
        next_leader_event(&req_rx, &cancel_rx, &lost_rx),
        LeaderLoopEvent::Request(SanitizerRequest::Shutdown)
    ));

    // Closing `req_tx` produces orderly `Closed` (not `PeerLost`).
    drop(req_tx);
    assert!(matches!(
        next_leader_event(&req_rx, &cancel_rx, &lost_rx),
        LeaderLoopEvent::Closed
    ));

    // Triggering `CancelSignal` wakes `next_leader_event` with `Cancelled`.
    let (_req_tx2, req_rx2) = crossbeam_channel::unbounded::<SanitizerRequest>();
    cancel.trigger();
    assert!(matches!(
        next_leader_event(&req_rx2, &cancel_rx, &lost_rx),
        LeaderLoopEvent::Cancelled
    ));
}

/// Verifies P0-5: `run_offline_step_sequence` coordinates all ranks through `StepSync::dispatch_step`
/// across prefix steps and the target diagnostic step even when some ranks have `comparison = None`
/// (`shadow_peak == 0`, e.g. asymmetric PP/EP stages) with zero `StepSync` deadlock, and
/// immediately aborts sibling ranks if any rank fails early.
#[test]
fn offline_diagnostic_step_sequence_completes_with_asymmetric_ranks_and_aborts_on_rank_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use platform::DeviceId;
    use platform::driver_gate::GroupMode;

    use crate::process::control::host::CancelSignal;
    use crate::process::sanitizer::group::Peers;

    use super::candidate::run_offline_step_sequence;
    use super::replay::StepSync;

    // 1. Asymmetric 4-rank run: ranks 0 & 2 compare operators (`Some`), ranks 1 & 3 have
    //    `shadow_peak == 0` (`None`) and still participate in all 2 prefix steps + target step.
    let cancel = Arc::new(CancelSignal::default());
    let sync = StepSync::new(4, Arc::clone(&cancel));
    let peers = Arc::new(Peers::alone(Arc::clone(&cancel)));
    let prefix_visits = Arc::new(AtomicUsize::new(0));
    let diagnostic_runs = Arc::new(AtomicUsize::new(0));
    let participate_runs = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();

    let outcomes: Vec<anyhow::Result<usize>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4_usize)
            .map(|rank| {
                let sync = Arc::clone(&sync);
                let cancel = Arc::clone(&cancel);
                let peers = Arc::clone(&peers);
                let prefix_visits = Arc::clone(&prefix_visits);
                let diagnostic_runs = Arc::clone(&diagnostic_runs);
                let participate_runs = Arc::clone(&participate_runs);
                let comparison = (rank % 2 == 0).then_some(rank);
                let dev = DeviceId(rank as i32);
                scope.spawn(move || {
                    let mut unit = ();
                    run_offline_step_sequence(
                        &mut unit,
                        2,
                        comparison,
                        (&sync, &cancel),
                        |(), _step| {
                            let visits = Arc::clone(&prefix_visits);
                            sync.dispatch_step(dev, None, GroupMode::Eager, &peers, move || {
                                visits.fetch_add(1, Ordering::Relaxed);
                                Ok(())
                            })
                        },
                        |(), _ctx| {
                            let runs = Arc::clone(&diagnostic_runs);
                            sync.dispatch_step(dev, None, GroupMode::Eager, &peers, move || {
                                runs.fetch_add(1, Ordering::Relaxed);
                                Ok(())
                            })?;
                            Ok(3_usize)
                        },
                        |()| {
                            let runs = Arc::clone(&participate_runs);
                            sync.dispatch_step(dev, None, GroupMode::Eager, &peers, move || {
                                runs.fetch_add(1, Ordering::Relaxed);
                                Ok(())
                            })?;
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
    let peers = Arc::new(Peers::alone(Arc::clone(&cancel)));
    let err_started = Instant::now();
    let err_outcomes: Vec<anyhow::Result<usize>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4_usize)
            .map(|rank| {
                let sync = Arc::clone(&sync);
                let cancel = Arc::clone(&cancel);
                let peers = Arc::clone(&peers);
                let dev = DeviceId(rank as i32);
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
                            sync.dispatch_step(dev, None, GroupMode::Eager, &peers, || Ok(()))
                        },
                        |(), ()| {
                            sync.dispatch_step(dev, None, GroupMode::Eager, &peers, || Ok(()))?;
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

/// A serving worker that runs no model: it takes its jobs in order, which is all a sanitizer
/// slot needs of it.
mod idle_serving {
    use std::sync::Arc;

    use platform::DeviceId;
    use storage::runtime::GroupId;

    use crate::runner::graphs::Graphs;
    use crate::runner::{Forward, HostForward, Runner};
    use crate::storage::pool::PageTable;
    use crate::worker::{Watermark, Worker};

    struct NoopRunner {
        functions: Vec<String>,
        graphs: Graphs,
    }
    impl Forward for NoopRunner {
        fn buckets(&self) -> Vec<crate::runner::buckets::Bucket> {
            Vec::new()
        }
        fn forward(
            &self,
            _: &crate::runner::buckets::Bucket,
        ) -> crate::worker::Result<Vec<tensor::Tensor>> {
            Err(crate::worker::Error::Unsupported("noop".into()))
        }
        fn idle_inputs(
            &self,
            _: &crate::runner::buckets::Bucket,
            _: &mut [u8],
        ) -> crate::worker::Result<()> {
            Ok(())
        }
        fn graphs(&self) -> &Graphs {
            &self.graphs
        }
        fn packages(&self) -> Arc<dyn ops::Packages> {
            crate::runner::graphs::tests::packages()
        }
    }
    impl Runner for NoopRunner {
        fn functions(&self) -> &[String] {
            &self.functions
        }
        fn capturer(&self, graphs: Graphs) -> crate::worker::Result<Box<dyn Forward>> {
            Ok(Box::new(HostForward::new(
                graphs,
                crate::runner::graphs::tests::packages(),
            )))
        }
        fn prepare_inputs(
            &mut self,
            batch: &crate::batch::ScheduleOutput,
            _: &PageTable,
        ) -> crate::worker::Result<crate::runner::buckets::Bucket> {
            Ok(crate::runner::buckets::Bucket::decode(
                batch.shape.rows,
                batch.shape.mode.is_greedy(),
            ))
        }
        fn start(
            &mut self,
            _: &Arc<crate::batch::ScheduleOutput>,
            _: &PageTable,
            _: crate::error::Waker,
        ) -> crate::worker::Result<bool> {
            Ok(false)
        }
        fn execute(
            &mut self,
            _: &crate::batch::ScheduleOutput,
            _: &PageTable,
        ) -> crate::worker::Result<platform::Event<platform::Completed, crate::batch::BatchOutput>>
        {
            Ok(platform::Event::pending(
                crate::batch::BatchOutput::default(),
                Vec::new(),
                Vec::new(),
            )
            .wait()?)
        }
    }

    pub(super) fn spawn_worker(
        background: &platform::Background,
        group: GroupId,
        wm: Arc<Watermark>,
        rank: usize,
        dev: DeviceId,
    ) -> Arc<Worker> {
        let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
        let runner = NoopRunner {
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(Arc::clone(&kernels), 0),
        };
        let worker = Arc::new(
            Worker::spawn(
                background,
                None,
                vec![Box::new(runner)],
                Arc::clone(&kernels),
                PageTable::new(group, &[(0, 8)], &[0]),
                wm,
                rank,
                crate::worker::WorkerTelemetry::default(),
            )
            .expect("spawn noop worker"),
        );
        worker.set_slot_device(dev);
        worker
    }
}

/// A sanitizer step is launched by the serving worker of every GPU it shares with a live serving
/// route, in that worker's job order, whatever the topology: the GPUs of a multi-rank sanitizer
/// that overlap a serving group, and the one GPU of a single-rank replica. Only a GPU no serving
/// route uses launches on the sanitizer's own thread.
#[test]
fn step_sync_dispatch_step_orders_every_shared_gpu_through_its_serving_worker() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;
        use storage::runtime::GroupId;

        use crate::executor::Route;
        use crate::process::control::host::{
            ActiveEpochs, CancelSignal, EpochContext, PrefixCompatibility,
        };
        use crate::process::control::sanitizer_slot::SanitizerSlotRegistry;
        use crate::process::sanitizer::group::Peers;
        use crate::worker::Watermark;

        use self::idle_serving::spawn_worker;
        use super::replay::StepSync;

        let active_epochs = Arc::new(ActiveEpochs::default());
        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.sanitizer_slots = Some(Arc::clone(&slots));

        // Serving route covers dev 10 and dev 11 (2 overlapping GPUs). Sanitizer spans dev 10, 11, 12
        // (partial overlap: dev 12 is idle -> RunDirect while dev 10 & 11 run on serving workers!).
        let group = GroupId(1);
        let wm = Watermark::new(group, 2, Vec::new());
        let w0 = spawn_worker(background, group, Arc::clone(&wm), 0, DeviceId(10));
        let w1 = spawn_worker(background, group, Arc::clone(&wm), 1, DeviceId(11));
        let route = Arc::new(Route::new(vec![wm], vec![w0, w1], Vec::new()).unwrap());

        let epoch_key = ("dep".to_owned(), 1_u64, 1_u64);
        active_epochs.register(
            epoch_key.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        active_epochs.publish_route(
            &epoch_key,
            &route,
            None,
            BTreeMap::from([(DeviceId(10), group), (DeviceId(11), group)]),
            BTreeSet::new(),
        );

        let cancel = Arc::new(CancelSignal::default());
        let peers = Arc::new(Peers::alone(Arc::clone(&cancel)));
        let sync = StepSync::new(3, Arc::clone(&cancel));
        let executed_on_worker = Arc::new(AtomicUsize::new(0));
        let executed_direct = Arc::new(AtomicUsize::new(0));

        let devices = [DeviceId(10), DeviceId(11), DeviceId(12)];
        let results: Vec<anyhow::Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = devices
                .into_iter()
                .map(|dev| {
                    let ctx = ctx.clone();
                    let sync = Arc::clone(&sync);
                    let peers = Arc::clone(&peers);
                    let on_worker = Arc::clone(&executed_on_worker);
                    let on_direct = Arc::clone(&executed_direct);
                    scope.spawn(move || {
                        let _entered = ctx.enter();
                        let rank_thread = std::thread::current().id();
                        sync.dispatch_step(dev, None, GroupMode::GraphSubmit, &peers, move || {
                            if std::thread::current().id() == rank_thread {
                                on_direct.fetch_add(1, Ordering::AcqRel);
                            } else {
                                on_worker.fetch_add(1, Ordering::AcqRel);
                            }
                            Ok(())
                        })
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in results {
            res.expect("partial-overlap dispatch_step must succeed");
        }
        assert_eq!(
            executed_on_worker.load(Ordering::Acquire),
            2,
            "2 overlapping GPUs must execute inside serving worker threads via SanitizerSlot"
        );
        assert_eq!(
            executed_direct.load(Ordering::Acquire),
            1,
            "idle non-overlapping GPU must take SlotWaitOutcome::RunDirect on its sanitizer thread"
        );

        // A single-rank replica on one GPU of its own (as each replica of a data-parallel or
        // prefill/decode deployment is): its sanitizer's step shares that one GPU with the replica's
        // serving worker, and takes its place in the worker's job order.
        let replica_group = GroupId(2);
        let replica_wm = Watermark::new(replica_group, 1, Vec::new());
        let replica_worker = spawn_worker(
            background,
            replica_group,
            Arc::clone(&replica_wm),
            0,
            DeviceId(20),
        );
        let replica_route = Arc::new(
            Route::new(
                vec![replica_wm],
                vec![Arc::clone(&replica_worker)],
                Vec::new(),
            )
            .unwrap(),
        );
        let replica_key = ("dep".to_owned(), 1_u64, 2_u64);
        active_epochs.register(
            replica_key.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        active_epochs.publish_route(
            &replica_key,
            &replica_route,
            None,
            BTreeMap::from([(DeviceId(20), replica_group)]),
            BTreeSet::new(),
        );

        // What the worker performs, in order. An earlier job holds the worker until it is released.
        let (performed_tx, performed_rx) = mpsc::channel::<&'static str>();
        let (earlier_began_tx, earlier_began_rx) = mpsc::channel::<()>();
        let (release_earlier_tx, release_earlier_rx) = mpsc::channel::<()>();
        let single_sync = StepSync::new(1, Arc::clone(&cancel));
        let launched_on_rank_thread = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            let earlier_worker = Arc::clone(&replica_worker);
            let earlier_performed = performed_tx.clone();
            let earlier = scope.spawn(move || {
                earlier_worker.call("an earlier serving job", move |_, _| {
                    earlier_began_tx.send(()).unwrap();
                    release_earlier_rx.recv().unwrap();
                    earlier_performed.send("earlier job").unwrap();
                    Ok(())
                })
            });
            earlier_began_rx.recv().unwrap();

            let step_ctx = ctx.clone();
            let step_peers = Arc::clone(&peers);
            let step_performed = performed_tx.clone();
            let on_rank_thread = Arc::clone(&launched_on_rank_thread);
            let step = scope.spawn(move || {
                let _entered = step_ctx.enter();
                let rank_thread = std::thread::current().id();
                single_sync.dispatch_step(
                    DeviceId(20),
                    None,
                    GroupMode::GraphSubmit,
                    &step_peers,
                    move || {
                        if std::thread::current().id() == rank_thread {
                            on_rank_thread.fetch_add(1, Ordering::AcqRel);
                        }
                        step_performed.send("sanitizer step").unwrap();
                        Ok(())
                    },
                )
            });

            // The step waits its turn behind the job the worker performs.
            assert!(
                performed_rx
                    .recv_timeout(std::time::Duration::from_millis(100))
                    .is_err(),
                "the sanitizer step launched while an earlier job of the serving worker ran"
            );
            release_earlier_tx.send(()).unwrap();
            earlier.join().unwrap().expect("the earlier job completes");
            step.join()
                .unwrap()
                .expect("a single-GPU replica's step completes through its serving worker");

            let later_performed = performed_tx.clone();
            replica_worker
                .call("a later serving job", move |_, _| {
                    later_performed.send("later job").unwrap();
                    Ok(())
                })
                .expect("the worker serves on after the step");
        });
        let order: Vec<&str> = performed_rx.try_iter().collect();
        assert_eq!(order, ["earlier job", "sanitizer step", "later job"]);
        assert_eq!(
            launched_on_rank_thread.load(Ordering::Acquire),
            0,
            "a step that shares its one GPU with serving must launch on the serving worker's thread"
        );

        // No serving route on the sanitizer's GPUs (after the routes closed): nothing to order the
        // step against, so every rank launches on its own thread.
        let closed_replica = active_epochs.clear_route(&replica_key).unwrap();
        slots.note_serving_route_closed(closed_replica);
        let closed_id = active_epochs.clear_route(&epoch_key).unwrap();

        slots.note_serving_route_closed(closed_id);
        let direct_only = Arc::new(AtomicUsize::new(0));
        let sync2 = StepSync::new(2, Arc::clone(&cancel));
        let direct_results: Vec<anyhow::Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = [DeviceId(10), DeviceId(11)]
                .into_iter()
                .map(|dev| {
                    let ctx = ctx.clone();
                    let sync2 = Arc::clone(&sync2);
                    let peers = Arc::clone(&peers);
                    let direct_only = Arc::clone(&direct_only);
                    scope.spawn(move || {
                        let _entered = ctx.enter();
                        let rank_thread = std::thread::current().id();
                        sync2.dispatch_step(dev, None, GroupMode::GraphSubmit, &peers, move || {
                            assert_eq!(std::thread::current().id(), rank_thread);
                            direct_only.fetch_add(1, Ordering::AcqRel);
                            Ok(())
                        })
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in direct_results {
            res.expect("0-overlap dispatch_step must run directly");
        }
        assert_eq!(direct_only.load(Ordering::Acquire), 2);
    });
}

/// A sanitizer that runs on one host of a serving group whose scheduler node is another host,
/// and whose session that node takes no part in (each replica of a target that splits a
/// two-host group runs its own): only the scheduler node orders a job among every rank of the
/// group, so the step asks it for its slot over the serving epoch's peer link. The step then
/// launches on the serving worker of its GPU, after every job the group's ranks took before it;
/// a step nobody can order is refused; and a cancelled sanitizer leaves the slot at once, with
/// every worker of the group serving on.
#[test]
fn a_step_on_a_peer_host_is_ordered_by_the_serving_epochs_scheduler_node() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        use platform::DeviceId;
        use platform::driver_gate::GroupMode;
        use service::{Endpoint, Listener};
        use storage::runtime::GroupId;

        use crate::executor::Route;
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::executor::upstream::Upstream;
        use crate::process::control::host::{
            ActiveEpochs, CancelSignal, EpochContext, PrefixCompatibility,
        };
        use crate::process::control::sanitizer_slot::SanitizerSlotRegistry;
        use crate::process::sanitizer::group::Peers;
        use crate::worker::Watermark;

        use self::idle_serving::spawn_worker;
        use super::replay::StepSync;

        const LONG: Duration = Duration::from_secs(20);
        let group = GroupId(7);
        let (scheduler_device, peer_device) = (DeviceId(40), DeviceId(41));

        // The peer host: one rank of the serving group, and the sanitizer.
        let peer_epochs = Arc::new(ActiveEpochs::default());
        let mut peer_ctx = EpochContext::default();
        peer_ctx.active_epochs = Some(Arc::clone(&peer_epochs));
        peer_ctx.sanitizer_slots = Some(Arc::new(SanitizerSlotRegistry::default()));

        let peer_wm = Watermark::new(group, 1, Vec::new());
        let peer_worker = spawn_worker(background, group, Arc::clone(&peer_wm), 0, peer_device);
        let peer_route = Arc::new(
            Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap(),
        );

        // The peer link of the serving epoch.
        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("the scheduler node listens");
        let address = listener.endpoint().to_string();
        let serving = {
            let peer_ctx = peer_ctx.clone();
            let peer_route = Arc::clone(&peer_route);
            std::thread::spawn(move || {
                let _entered = peer_ctx.enter();
                let channel = register(&address, 1, 77, LONG).expect("the peer registers");
                Upstream::serve_jobs(channel, peer_route, Liveness::new(Arc::new(|| {})))
                    .expect("the peer serves")
            })
        };
        let (_, channel) = accept(&listener, 1, 77, LONG)
            .expect("the scheduler node accepts the peer")
            .pop()
            .expect("one peer");
        let upstream = serving.join().expect("the peer's thread");
        let remote = Remote::spawn(1, channel, Liveness::new(Arc::new(|| {}))).expect("peer link");

        // The scheduler node's host: the group's other rank. No sanitizer session spans it.
        let mut scheduler_ctx = EpochContext::default();
        scheduler_ctx.sanitizer_slots = Some(Arc::new(SanitizerSlotRegistry::default()));
        let scheduler_entered = scheduler_ctx.enter();
        let scheduler_wm = Watermark::new(group, 2, Vec::new());
        let scheduler_worker = spawn_worker(
            background,
            group,
            Arc::clone(&scheduler_wm),
            0,
            scheduler_device,
        );
        let scheduler_route = Arc::new(
            Route::new(
                vec![scheduler_wm],
                vec![Arc::clone(&scheduler_worker)],
                vec![(vec![group], Arc::clone(&remote))],
            )
            .expect("the scheduler node's route"),
        );
        scheduler_route.serve_peer_slot_asks();
        drop(scheduler_entered);

        // The peer host sees the group serve on its GPU, driven by the other host.
        // Each host numbers its own process of the engine: 7 on the scheduler node, 8 here.
        let serving_epoch = ("dep".to_owned(), 4_u64, 8_u64);
        let serving_engine = ("dep".to_owned(), 4_u64, 7_u64);
        peer_epochs.register(
            serving_epoch.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        peer_epochs.publish_route(
            &serving_epoch,
            &peer_route,
            Some(serving_engine.2),
            BTreeMap::from([(peer_device, group)]),
            BTreeSet::new(),
        );

        // Both hosts name the serving engine alike, by its scheduler node's process, so a session
        // that spans both recognises that the scheduler node is one of its hosts and has that host
        // enqueue the slot, rather than also asking for it over the peer link: a second slot of the
        // same step would wait behind the first for ever.
        let scheduler_epochs = Arc::new(ActiveEpochs::default());
        scheduler_epochs.register(
            serving_engine.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        scheduler_epochs.publish_route(
            &serving_engine,
            &scheduler_route,
            None,
            BTreeMap::from([(scheduler_device, group)]),
            BTreeSet::from([group]),
        );
        let on_peer = peer_epochs.overlapping_routes(&[peer_device], &[]);
        assert_eq!(
            on_peer.peer_driven_groups,
            [(serving_engine.clone(), group)]
        );
        let on_scheduler = scheduler_epochs.overlapping_routes(&[], &on_peer.peer_driven_groups);
        assert_eq!(
            on_scheduler.scheduler_epochs,
            std::slice::from_ref(&serving_engine)
        );
        assert_eq!(
            on_scheduler
                .scheduler_routes
                .iter()
                .map(|(_, groups)| groups.clone())
                .collect::<Vec<_>>(),
            [vec![group]],
            "the scheduler node enqueues the slot across the group its peer host reported"
        );
        drop(on_scheduler);

        // One step of a single-rank sanitizer on the peer host's GPU. It reports, once it ended,
        // whether it launched on the sanitizer's own thread.
        let launches = Arc::new(AtomicUsize::new(0));
        let step = |cancel: &Arc<CancelSignal>, performed: mpsc::Sender<&'static str>| {
            let ctx = peer_ctx.clone();
            let cancel = Arc::clone(cancel);
            let launches = Arc::clone(&launches);
            let (ended_tx, ended_rx) = mpsc::channel::<(anyhow::Result<()>, bool)>();
            std::thread::spawn(move || {
                let _entered = ctx.enter();
                let peers = Peers::alone(Arc::clone(&cancel));
                let sync = StepSync::new(1, cancel);
                let rank_thread = std::thread::current().id();
                let on_rank_thread = Arc::new(AtomicUsize::new(0));
                let launched_here = Arc::clone(&on_rank_thread);
                let outcome = sync.dispatch_step(
                    peer_device,
                    None,
                    GroupMode::GraphSubmit,
                    &peers,
                    move || {
                        if std::thread::current().id() == rank_thread {
                            launched_here.fetch_add(1, Ordering::AcqRel);
                        }
                        launches.fetch_add(1, Ordering::AcqRel);
                        let _ = performed.send("sanitizer step");
                        Ok(())
                    },
                );
                let _ = ended_tx.send((outcome, on_rank_thread.load(Ordering::Acquire) > 0));
            });
            ended_rx
        };
        // An earlier job that holds the scheduler node's rank of the group until released.
        let hold_scheduler_rank = |performed: mpsc::Sender<&'static str>| {
            let worker = Arc::clone(&scheduler_worker);
            let (began_tx, began_rx) = mpsc::channel::<()>();
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let held = std::thread::spawn(move || {
                worker.call("an earlier serving job", move |_, _| {
                    began_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    let _ = performed.send("earlier job");
                    Ok(())
                })
            });
            began_rx.recv().unwrap();
            (held, release_tx)
        };
        let both_serve_on = || {
            for worker in [&scheduler_worker, &peer_worker] {
                worker
                    .call("a later serving job", |_, _| Ok(()))
                    .expect("every rank of the group serves on");
            }
        };

        // 1. Before the peer link serves the epoch, nobody can order the step among the group's
        //    batches: it is refused, where it would otherwise wait for a worker that never comes.
        let (performed_tx, performed_rx) = mpsc::channel::<&'static str>();
        let unordered = step(&Arc::new(CancelSignal::default()), performed_tx.clone());
        let (outcome, _) = unordered
            .recv_timeout(LONG)
            .expect("a step nobody can order must end");
        outcome.expect_err("a step nobody can order must be refused");
        assert_eq!(launches.load(Ordering::Acquire), 0);

        // 2. Over the peer link, the scheduler node orders the step after the job its own rank of
        //    the group still runs, and the peer's serving worker launches it.
        peer_epochs.publish_slot_asks(&serving_epoch, upstream.slot_asks());
        let (held, release) = hold_scheduler_rank(performed_tx.clone());
        let ordered = step(&Arc::new(CancelSignal::default()), performed_tx.clone());
        assert!(
            performed_rx
                .recv_timeout(Duration::from_millis(100))
                .is_err(),
            "the sanitizer step launched while a rank of the serving group ran an earlier job"
        );
        release.send(()).unwrap();
        held.join().unwrap().expect("the earlier job completes");
        let (outcome, on_rank_thread) = ordered.recv_timeout(LONG).expect("the ordered step ends");
        outcome.expect("the step completes through the peer's serving worker");
        assert!(
            !on_rank_thread,
            "a step that shares its GPU with serving must launch on the serving worker's thread"
        );
        let order: Vec<&str> = performed_rx.try_iter().collect();
        assert_eq!(order, ["earlier job", "sanitizer step"]);
        both_serve_on();

        // 3. A sanitizer cancelled while its slot waits for the group's ranks leaves it at once: its
        //    step ends unlaunched while the earlier job still runs, and no rank stays at the slot.
        let cancel = Arc::new(CancelSignal::default());
        let (held, release) = hold_scheduler_rank(performed_tx.clone());
        let cancelled = step(&cancel, performed_tx);
        assert!(
            cancelled.recv_timeout(Duration::from_millis(100)).is_err(),
            "the step ended before the serving group reached its slot"
        );
        cancel.trigger();
        let (outcome, _) = cancelled
            .recv_timeout(LONG)
            .expect("a cancelled step must end while the serving group is still busy");
        outcome.expect_err("a cancelled step does not complete");
        release.send(()).unwrap();
        held.join().unwrap().expect("the earlier job completes");
        both_serve_on();
        assert_eq!(launches.load(Ordering::Acquire), 1);

        peer_epochs.clear_route(&serving_epoch);
        remote.close();
        upstream.close();
    });
}

/// The hosts of a session agree on why a candidate was not built: the first failure stated,
/// a device fault before a clean failure, and every host's changes and opens when all built.
#[test]
fn hosts_agree_on_why_a_candidate_was_not_built() {
    use super::Built;

    let built = |failure: Option<(&str, bool)>| Built {
        failure: failure.map(|(reason, poisoned)| (reason.to_owned(), poisoned)),
        changed: true,
        opens: 1,
    };

    let unbuilt = Built::decide(vec![
        built(None),
        built(Some(("refused on the first host", false))),
        built(Some(("refused on the second host", false))),
    ])
    .expect_err("a host that failed to build fails the session's build");
    assert!(!unbuilt.poisoned);
    assert_eq!(unbuilt.reason, "refused on the first host");

    let faulted = Built::decide(vec![
        built(Some(("a module did not compile", false))),
        built(Some(("an illegal address", true))),
    ])
    .expect_err("a host that failed to build fails the session's build");
    assert!(faulted.poisoned);
    assert_eq!(faulted.reason, "an illegal address");

    let decided =
        Built::decide(vec![built(None), built(None)]).expect("every host built the candidate");
    assert!(decided.changed);
    assert_eq!(decided.opens, 2);
}

/// Session-layer behavioral test for `judge_in_predecessor_steps` (`succession::judge_in_steps`):
/// - derives replay `GraphOptions` from the target's `golden` package/builtins overlaid with the
///   predecessor's speculative options (normalizing synthetic rejection to `Standard`),
/// - builds a replay plan under the predecessor's draft count with empty `serving_buckets`,
/// - admits with exact zero divergence and merged calibration in both `0 -> 3` and `3 -> 0`
///   directions while annotating `reordered`, and
/// - unconditionally releases the remodeled candidate even when replay fails (and never publishes
///   on replay or release error).
#[test]
fn judge_in_predecessor_steps_builds_replays_releases_and_handles_errors() {
    use std::borrow::Cow;
    use std::time::Duration;

    use hlse::progress::{Drafting, Rule};
    use proto::config::Package;
    use proto::replay::{ReplayBatch, ReplayKind, ReplayRow};

    use super::super::Succession;
    use super::super::group::Peers;
    use super::super::numeric_gate::{CalibrationBaseline, Verdict};
    use super::super::published::Speculation;
    use super::super::replay::{
        CalibratedPlan, ReplayPlan, ReplayShape, RowPlace, StepOutputs, SuiteOutputs,
    };
    use super::succession::{judge_in_steps, predecessor_replay_options};
    use crate::process::control::host::CancelSignal;

    // Deterministic synthetic outputs matching a `ReplayPlan`'s scored steps so the session layer
    // can run without a GPU.
    let synthetic_outputs = |plan: &ReplayPlan, vocab: usize, shift: f32| -> SuiteOutputs {
        let mut steps = Vec::with_capacity(plan.steps.len());
        for (step_idx, step) in plan.steps.iter().enumerate() {
            let stride = plan.buckets[step.bucket].stride().max(1) as usize;
            let rows = step.columns.slots.len() * stride;
            let chosen: Vec<u32> = (0..rows).map(|i| ((i + step_idx) % vocab) as u32).collect();
            let logits = if step.scored {
                let mut buf = Vec::with_capacity(rows * vocab);
                for (i, &c) in chosen.iter().enumerate() {
                    for v in 0..vocab {
                        let base = if v as u32 == c {
                            6.0
                        } else {
                            0.25 * (v as f32)
                        };
                        buf.push(base + shift * ((i + 1) as f32));
                    }
                }
                buf
            } else {
                Vec::new()
            };
            let places: Vec<RowPlace> = if step.scored {
                let mut places = Vec::with_capacity(rows);
                for &slot_i32 in &step.columns.slots {
                    let slot = u32::try_from(slot_i32).unwrap_or(0);
                    for d in 0..stride {
                        let pos = (step_idx * stride + d) as u32;
                        places.push(RowPlace {
                            slot,
                            position: pos,
                            context: (u64::from(slot) << 32) | u64::from(pos),
                        });
                    }
                }
                places
            } else {
                Vec::new()
            };
            steps.push(StepOutputs {
                chosen,
                logits,
                rows,
                scored: step.scored,
                futures: Vec::new(),
                lengths: Vec::new(),
                places,
                inputs: Vec::new(),
            });
        }
        SuiteOutputs { steps }
    };

    let rows: Vec<ReplayRow> = (0..2_u32)
        .map(|row| ReplayRow {
            request_id: u64::from(row) + 1,
            prefix_tokens: (0..40).map(|k| (row * 7 + k) % 12 + 1).collect(),
            step_tokens: vec![1 + row, 2 + row, 3 + row, 4 + row],
            followup_tokens: vec![5 + row, 6 + row, 7 + row, 8 + row],
            seed: None,
            kind: ReplayKind::Decode,
            has_multimodal: false,
        })
        .collect();
    let batch = ReplayBatch { seq: 17, rows };
    let page = 16;
    let vocab = 16;
    let base_shape = |drafts: u32| ReplayShape {
        max_model_len: 512,
        prefill: Cow::Borrowed("prefill"),
        decode: Cow::Borrowed(if drafts > 0 { "verify" } else { "decode" }),
        decode_rows: 4,
        drafts,
        max_prefill_chunk: 64,
        vocabulary: vocab as u32,
        expert_union: false,
        serving_buckets: Vec::new(),
    };
    let target_pkg = Package {
        directory: "/tmp/target-pkg".to_owned(),
        digest: "pkg-digest".to_owned(),
        kernels: std::collections::BTreeMap::new(),
    };
    let target_builtins = Package {
        directory: "/tmp/target-builtins".to_owned(),
        digest: "builtins-digest".to_owned(),
        kernels: std::collections::BTreeMap::new(),
    };

    // 1. Both directions (`own=0, pred=3` and `own=3, pred=0`), including synthetic rule
    //    normalization and preserving the target's package/builtins.
    for (own_drafts, pred_drafts, pred_rule, pred_accept) in [
        (0_u32, 3_u32, Rule::Synthetic, Some(2.5_f32)),
        (3_u32, 0_u32, Rule::Standard, None),
    ] {
        let mut golden = testkit::serving::launch().engine_config.graph_options();
        golden.num_speculative_tokens = own_drafts;
        golden.package = Some(Arc::new(target_pkg.clone()));
        golden.builtins = Arc::new(target_builtins.clone());
        let speculation = Speculation {
            drafts: pred_drafts,
            rejection: pred_rule,
            drafting: Drafting::Argmax,
            acceptance_length: pred_accept,
            drafter: Some("/tmp/pred-drafter".to_owned()),
        };

        let derived = predecessor_replay_options(&golden, &speculation);
        assert_eq!(derived.num_speculative_tokens, pred_drafts);
        assert_eq!(derived.rejection_sample_method, Rule::Standard);
        assert_eq!(derived.synthetic_acceptance_length, None);
        assert_eq!(derived.drafter.as_deref(), Some("/tmp/pred-drafter"));
        assert_eq!(derived.package.as_deref(), Some(&target_pkg));
        assert_eq!(*derived.builtins, target_builtins);

        let pred_shape = base_shape(pred_drafts);
        let pred_plan = CalibratedPlan::build(&batch, &pred_shape, page).expect("pred plan");
        let reference = synthetic_outputs(&pred_plan.full, vocab, 0.0);
        let expected_rows: usize = reference.scored_steps().iter().map(|s| s.rows).sum();
        assert!(expected_rows > 0);
        let expected_decode_fn = if pred_drafts > 0 { "verify" } else { "decode" };

        let pred_cal = CalibrationBaseline {
            eps_nat_max: 0.02,
            eps_nat_mean: 0.004,
            batches: 1,
            bisections: 1,
            rows: expected_rows,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        };
        let own_cal = CalibrationBaseline {
            eps_nat_max: 0.03,
            eps_nat_mean: 0.002,
            batches: 1,
            bisections: 1,
            rows: expected_rows,
            non_finite_rows: 0,
            ..CalibrationBaseline::default()
        };

        let peers = Peers::alone(Arc::new(CancelSignal::default()));
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = judge_in_steps(
            &mut events,
            41,
            (&golden, &batch, &pred_shape, page, own_drafts),
            (
                &speculation,
                Some(&reference),
                Some(pred_cal),
                Some("narrowed".to_owned()),
            ),
            (2.0, 5),
            &peers,
            |log, plan, options| {
                log.push("build");
                assert_eq!(options.num_speculative_tokens, pred_drafts);
                assert_eq!(options.package.as_deref(), Some(&target_pkg));
                assert_eq!(plan.steps.len(), pred_plan.full.steps.len());
                for bucket in plan.buckets.iter().filter(|b| b.is_decode()) {
                    assert_eq!(bucket.function.as_ref(), expected_decode_fn);
                }
                for step in &plan.steps {
                    if plan.buckets[step.bucket].is_decode() {
                        for call in &step.columns.rows.calls {
                            assert_eq!(call.function.as_ref(), expected_decode_fn);
                        }
                    }
                }
                Ok(42_u64)
            },
            |log, token, plan| {
                log.push("replay");
                assert_eq!(*token, 42);
                Ok(vec![(
                    true,
                    Some(synthetic_outputs(plan, vocab, 0.0)),
                    None,
                )])
            },
            |log, token| {
                log.push("release");
                assert_eq!(token, 42);
                Ok(())
            },
            |log| {
                log.push("calibrate");
                Ok((Duration::from_millis(3), own_cal))
            },
            |log| {
                log.push("publish");
                Ok(())
            },
        )
        .expect("matching replay in predecessor steps succeeds");

        assert_eq!(
            events,
            ["build", "replay", "release", "calibrate", "publish"]
        );
        match outcome {
            Succession::Judged {
                metrics,
                verdict,
                reordered,
            } => {
                assert_eq!(verdict, Verdict::Admitted);
                assert_eq!(metrics.rows, expected_rows);
                assert_eq!(metrics.non_finite_rows, 0);
                assert_eq!(metrics.d_max, 0.0);
                assert_eq!(metrics.eps_nat_max, 0.03);
                assert_eq!(metrics.eps_nat_mean, 0.004);
                let note = reordered.expect("note states predecessor steps");
                assert!(note.contains(&format!(
                    "the target replayed epoch 41's speculative steps ({pred_drafts} drafts, \
                     against its own {own_drafts})"
                )));
                assert!(note.contains("narrowed"));
            }
            Succession::Uncompared(reason) => panic!("expected Judged, got Uncompared({reason})"),
        }
    }

    // 2. Replay error MUST still release the candidate before returning `Failure::poisoned`, and
    //    MUST NOT calibrate or publish.
    let golden = testkit::serving::launch().engine_config.graph_options();
    let speculation = Speculation {
        drafts: 3,
        rejection: Rule::Standard,
        drafting: Drafting::Argmax,
        acceptance_length: None,
        drafter: None,
    };
    let own_shape = base_shape(0);
    let peers = Peers::alone(Arc::new(CancelSignal::default()));
    let mut events: Vec<&'static str> = Vec::new();
    let failure = judge_in_steps(
        &mut events,
        42,
        (&golden, &batch, &own_shape, page, 0),
        (&speculation, None, None, None),
        (2.0, 1),
        &peers,
        |log, _, _| {
            log.push("build");
            Ok(99_u64)
        },
        |log, _, _| {
            log.push("replay");
            Err(anyhow::anyhow!("injected replay failure"))
        },
        |log, token| {
            log.push("release");
            assert_eq!(token, 99);
            Ok(())
        },
        |log| {
            log.push("calibrate");
            Ok((Duration::ZERO, CalibrationBaseline::default()))
        },
        |log| {
            log.push("publish");
            Ok(())
        },
    )
    .expect_err("replay failure must fail succession");
    assert!(failure.poisoned);
    assert!(failure.reason.contains("injected replay failure"));
    assert_eq!(
        events,
        ["build", "replay", "release"],
        "candidate must be released unconditionally on replay error without calibrating/publishing"
    );
}

#[test]
fn wider_predecessor_pages_trigger_pool_rebuilding_and_exact_extra_position_clearing() {
    use super::super::poison::{build_poison_layout, poison_tables};
    use super::candidate::{extra_block_positions, needs_wider_pages};
    use crate::storage::context::{ContextLayout, StateField};
    use crate::storage::pool::CacheLayout;

    assert!(!needs_wider_pages(&[8, 8], &[8, 8]));
    assert!(!needs_wider_pages(&[8, 8], &[9, 9]));
    assert!(needs_wider_pages(&[9, 9], &[8, 8]));
    assert!(needs_wider_pages(&[8, 9], &[8, 8]));
    assert!(needs_wider_pages(&[8, 8, 8], &[8, 8]));

    let fields = vec![
        StateField {
            name: "keys".to_owned(),
            dtype: tensor::DType::BF16,
            dims: vec![4, 128],
        },
        StateField {
            name: "values".to_owned(),
            dtype: tensor::DType::BF16,
            dims: vec![4, 128],
        },
    ];
    let ctx = ContextLayout::appended_planes("kv", (0, 0), 2, fields);
    let layout = CacheLayout::new(&[ctx], 64, tensor::DType::BF16).expect("valid cache layout");

    // Target with `drafts = 0` holds 8 blocks per slot (positions 0..512); predecessor with
    // `drafts = 3` advances step 17 into block 8 (position 512), requiring 9 blocks per slot.
    let held_pages = [8_u32, 8];
    let pred_pages = [9_u32, 9];
    let held_poison = build_poison_layout(&layout, &held_pages);
    let pred_poison = build_poison_layout(&layout, &pred_pages);
    let held_tables = poison_tables(&layout, &held_pages, &held_poison).expect("held tables");
    let pred_tables = poison_tables(&layout, &pred_pages, &pred_poison).expect("pred tables");

    assert!(held_tables.pages(1, 0, 8).is_empty());
    assert!(held_tables.pages(2, 0, 8).is_empty());
    assert!(!pred_tables.pages(1, 0, 8).is_empty());
    assert!(!pred_tables.pages(2, 0, 8).is_empty());

    let extra = extra_block_positions(&pred_poison, &held_poison);
    assert_eq!(extra, vec![(1, 0, 8), (2, 0, 8)]);
}

/// Regression for cancelled sanitizer startup (`E03` `materialize_pending` returning
/// `epoch shutting down`): `isolated_sanitizer_context` must own an accounting scope detached
/// from the serving epoch so sanitizer `AccountingGuard`s registered during `load_rank` are
/// never dropped unretired on early `?` unwind, are retired cleanly before failure exits, and
/// never interfere with the co-resident serving epoch's accounting scope.
#[test]
fn isolated_sanitizer_context_retires_kept_accounting_guards_on_startup_unwind_without_affecting_serving_epoch()
 {
    use platform::DeviceId;
    use platform::private::NvmlPresence;
    use storage::{Claimant, Client, Role, Scope};
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::process::control::host::{CancelSignal, EpochContext};
    use crate::storage::client::AccountingGuard;

    const MIB: u64 = 1024 * 1024;
    const GPU_TOTAL: u64 = 128 * MIB;

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 43,
                generation: 1,
                claim: None,
            },
        )
        .expect("head connects");

        let scopes: Vec<Scope> = (0..4)
            .map(|rank| Scope {
                deployment: DEPLOYMENT.into(),
                group: "model-0".into(),
                rank,
            })
            .collect();
        let claim = head
            .claim(Claimant::Head, 43, scopes.clone(), Vec::new())
            .expect("head claims");

        let connect_worker = |rank: usize| {
            Client::connect(
                &server.socket,
                Role::Worker {
                    scope: scopes[rank].clone(),
                    generation: 2,
                    claim,
                    epoch: 43,
                },
            )
            .expect("worker connects")
        };

        // Enclosing serving epoch owns its own accounting scope and private scope.
        let mut serving_ctx = EpochContext::default().with_checkpoint_scope();
        serving_ctx.private_scope = Some(platform::private::PrivateScope::serving());
        let _serving_entered = serving_ctx.enter();
        let _serving_retire = serving_ctx.retire_accounting_on_drop(background);

        let serving_dev = DeviceId(9_500);
        let serving_guard = Arc::new(AccountingGuard::register_sanitizer_for_test(
            serving_dev,
            [0xA0_u8; 16],
            GPU_TOTAL,
            connect_worker(0),
        ));
        assert!(EpochContext::keep_accounting(&serving_guard));

        // Build an isolated sanitizer context from the serving epoch's current context and
        // simulate 4 sanitizer ranks unwinding early during startup cancellation.
        let cancel = Arc::new(CancelSignal::default());
        let sanitizer_guards: Vec<(DeviceId, Arc<AccountingGuard>)> = {
            let sanitizer_ctx = super::isolated_sanitizer_context(EpochContext::current(), cancel);
            let _sanitizer_entered = sanitizer_ctx.enter();
            let _sanitizer_retire = sanitizer_ctx.retire_accounting_on_drop(background);

            let mut observed = Vec::with_capacity(4);
            let startup: anyhow::Result<()> = (|| {
                for rank in 0..4_usize {
                    let dev = DeviceId(9_510 + rank as i32);
                    let mut gpu = [0xC0_u8; 16];
                    gpu[15] = rank as u8;
                    let guard = Arc::new(AccountingGuard::register_sanitizer_for_test(
                        dev,
                        gpu,
                        GPU_TOTAL,
                        connect_worker(rank),
                    ));
                    assert!(
                        EpochContext::keep_accounting(&guard),
                        "isolated sanitizer context must keep rank accounting guard"
                    );
                    let reservation =
                        platform::private::reserve(dev, 4 * MIB, NvmlPresence::Counted)
                            .expect("sanitizer reservation books under isolated scope");
                    drop(reservation);
                    observed.push((dev, Arc::clone(&guard)));
                }
                anyhow::bail!("materializing fabric multicast arena: epoch shutting down");
            })();
            assert!(startup.is_err());

            // Local rank references dropped during `?` unwind without dropping the guards
            // unretired because the sanitizer scope still owns them until retirement runs.
            for (dev, guard) in &observed {
                assert!(!guard.is_retired());
                assert!(platform::private::is_registered(*dev));
            }

            // Explicit retirement on `Session::load` failure (matching `run_leader_loop` /
            // `run_member_loop`) clears all 4 guards before failure exits.
            EpochContext::current().retire_accounting(background);
            for (dev, guard) in &observed {
                assert!(
                    guard.is_retired(),
                    "sanitizer accounting guard must be retired after startup unwind"
                );
                assert!(!platform::private::is_registered(*dev));
            }
            observed
        };

        for (_, guard) in sanitizer_guards {
            assert!(guard.is_retired());
        }
        // Serving epoch's accounting guard must remain untouched by sanitizer retirement.
        assert!(
            !serving_guard.is_retired(),
            "retiring sanitizer accounting scope must not retire the serving epoch's guards"
        );
        assert!(platform::private::is_registered(serving_dev));
    });
}

/// Regression for cross-speculation succession (`drafts=3 -> own_drafts=0` and reverse):
/// `resolve_predecessor_step_shape` must re-plan the deployment's runner under the predecessor's
/// `drafts` so a plain target (`own_shape.decode == "decode"`) replays speculative predecessor
/// steps under `"verify"` (executing verification and commit rollback) and a speculative target
/// (`own_shape.decode == "verify"`) replays plain predecessor steps under `"decode"`.
#[test]
fn predecessor_step_shape_resolves_verify_for_speculative_and_decode_for_plain() {
    use std::borrow::Cow;

    use hlse::progress::{Drafting, Rule};

    use super::super::published::Speculation;
    use super::super::replay::{CalibratedPlan, ReplayBatch, ReplayKind, ReplayRow, ReplayShape};
    use super::succession::{predecessor_replay_options, resolve_predecessor_step_shape};

    let builtins = registry::tree_builtins().expect("built-in packages build");
    let mut config = testkit::serving::launch().engine_config;
    config.model.max_model_len = 512;
    let golden = config.graph_options();

    let batch = ReplayBatch {
        seq: 1,
        rows: vec![ReplayRow {
            request_id: 1,
            prefix_tokens: Vec::new(),
            step_tokens: vec![1, 2, 3, 4],
            followup_tokens: vec![5, 6, 7, 8],
            seed: None,
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        }],
    };

    for (own_drafts, own_decode, pred_drafts, expected_decode) in [
        (0_u32, "decode", 3_u32, "verify"),
        (3_u32, "verify", 0_u32, "decode"),
    ] {
        let own_shape = ReplayShape {
            max_model_len: 512,
            prefill: Cow::Borrowed("prefill"),
            decode: Cow::Borrowed(own_decode),
            decode_rows: 4,
            drafts: own_drafts,
            max_prefill_chunk: 64,
            vocabulary: 16,
            expert_union: false,
            serving_buckets: Vec::new(),
        };
        let speculation = Speculation {
            drafts: pred_drafts,
            rejection: Rule::Standard,
            drafting: Drafting::Argmax,
            acceptance_length: None,
            drafter: None,
        };
        let replay_options = predecessor_replay_options(&golden, &speculation);
        let step_shape = resolve_predecessor_step_shape(
            &own_shape,
            &config,
            &replay_options,
            &speculation,
            Some((builtins, None)),
        )
        .expect("resolve predecessor step shape");

        assert_eq!(step_shape.drafts, pred_drafts);
        assert_eq!(step_shape.prefill.as_ref(), "prefill");
        assert_eq!(step_shape.decode.as_ref(), expected_decode);

        let plan = CalibratedPlan::build(&batch, &step_shape, 16).expect("calibrated plan");
        let decode_buckets: Vec<_> = plan
            .full
            .buckets
            .iter()
            .filter(|bucket| bucket.is_decode())
            .collect();
        assert!(!decode_buckets.is_empty());
        for bucket in decode_buckets {
            assert_eq!(bucket.function.as_ref(), expected_decode);
            assert_eq!(bucket.stride(), pred_drafts + 1);
        }
        for step in &plan.full.steps {
            if plan.full.buckets[step.bucket].is_decode() {
                for call in &step.columns.rows.calls {
                    assert_eq!(call.function.as_ref(), expected_decode);
                }
            }
        }
    }
}

/// Regression for `#1088` (`h7`/`h5`): `with_quiescent_serving_devices` must wait for every
/// prior job on overlapping serving workers, execute host-driven CUDA driver work (`cuLibraryLoadData`
/// / `hlse_plan`) on the calling sanitizer thread while keeping all overlapping serving workers
/// parked with zero `driver_gate` Side-A hold, and unconditionally wake parked serving workers on
/// both `Ok` and `Err` returns so later serving batches resume promptly.
#[test]
fn quiescent_serving_window_parks_overlapping_workers_and_resumes_on_ok_and_error() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::mpsc;
        use std::time::Duration;

        use platform::DeviceId;
        use storage::runtime::GroupId;

        use crate::executor::Route;
        use crate::process::control::host::{
            ActiveEpochs, CancelSignal, EpochContext, PrefixCompatibility,
        };
        use crate::process::control::sanitizer_slot::SanitizerSlotRegistry;
        use crate::process::sanitizer::group::Peers;
        use crate::worker::Watermark;

        use self::idle_serving::spawn_worker;
        use super::replay::with_quiescent_serving_devices;

        let active_epochs = Arc::new(ActiveEpochs::default());
        let slots = Arc::new(SanitizerSlotRegistry::default());
        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.sanitizer_slots = Some(Arc::clone(&slots));

        let group = GroupId(3);
        let wm = Watermark::new(group, 2, Vec::new());
        let w0 = spawn_worker(background, group, Arc::clone(&wm), 0, DeviceId(30));
        let w1 = spawn_worker(background, group, Arc::clone(&wm), 1, DeviceId(31));
        let route = Arc::new(
            Route::new(vec![wm], vec![Arc::clone(&w0), Arc::clone(&w1)], Vec::new()).unwrap(),
        );

        let epoch_key = ("dep".to_owned(), 1_u64, 1_u64);
        active_epochs.register(
            epoch_key.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        active_epochs.publish_route(
            &epoch_key,
            &route,
            None,
            BTreeMap::from([(DeviceId(30), group), (DeviceId(31), group)]),
            BTreeSet::new(),
        );

        let cancel = Arc::new(CancelSignal::default());
        let peers = Peers::alone(Arc::clone(&cancel));
        let devices = [DeviceId(30), DeviceId(31), DeviceId(32)];

        // 1. Hold `w0` with an earlier serving job, launch the quiescent window, enqueue a later
        //    serving job, and prove: (a) `work()` waits for the earlier job, (b) `work()` runs on
        //    the sanitizer thread and can acquire `driver_gate::enter_driver_op`, (c) the later
        //    serving job stays parked until `work()` exits, and (d) it runs immediately after.
        let (earlier_began_tx, earlier_began_rx) = mpsc::channel::<()>();
        let (release_earlier_tx, release_earlier_rx) = mpsc::channel::<()>();
        let (work_began_tx, work_began_rx) = mpsc::channel::<()>();
        let (release_work_tx, release_work_rx) = mpsc::channel::<()>();
        let (later_ran_tx, later_ran_rx) = mpsc::channel::<()>();

        let w0_earlier = Arc::clone(&w0);
        let earlier_handle = std::thread::spawn(move || {
            w0_earlier
                .call("earlier serving step", move |_, _| {
                    let _ = earlier_began_tx.send(());
                    let _ = release_earlier_rx.recv();
                    Ok(())
                })
                .expect("earlier serving job completes");
        });
        earlier_began_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("earlier job started");

        let sanitizer_ctx = ctx.clone();
        let sanitizer_peers = Peers::alone(Arc::clone(&cancel));
        let sanitizer_handle = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, |bg| {
                let _entered = sanitizer_ctx.enter();
                let calling_thread = std::thread::current().id();
                with_quiescent_serving_devices(&devices, &sanitizer_peers, move || {
                    assert_eq!(
                        std::thread::current().id(),
                        calling_thread,
                        "quiescent host op must run on the calling sanitizer thread"
                    );
                    // Acquiring Side B of `driver_gate` (as `cuLibraryLoadData` does) must succeed
                    // cleanly because the quiescent slot holds zero `StepHold` / Side-A locks.
                    let _gate = platform::driver_gate::enter_driver_op(bg, "test_quiescent_load");
                    let _ = work_began_tx.send(());
                    let _ = release_work_rx.recv();
                    Ok(123_u64)
                })
            })
        });

        // While the earlier serving job is still running, the quiescent window cannot start.
        assert!(
            work_began_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "quiescent window must wait for overlapping serving workers to finish prior work"
        );
        release_earlier_tx.send(()).unwrap();
        earlier_handle.join().unwrap();

        work_began_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("quiescent window must start once overlapping workers reach the slot");

        // Enqueue a later serving job on `w0`: it must remain parked while `work()` is active.
        let w0_later = Arc::clone(&w0);
        let later_handle = std::thread::spawn(move || {
            w0_later
                .call("later serving step", move |_, _| {
                    let _ = later_ran_tx.send(());
                    Ok(())
                })
                .expect("later serving job completes after quiesce");
        });
        assert!(
            later_ran_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "overlapping serving worker must stay parked until quiescent work completes"
        );

        release_work_tx.send(()).unwrap();
        assert_eq!(
            sanitizer_handle
                .join()
                .unwrap()
                .expect("quiescent window succeeds"),
            123
        );
        later_ran_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("serving worker must resume promptly after quiescent window ends");
        later_handle.join().unwrap();

        // 2. When `work()` returns `Err`, parked workers must still wake and resume serving.
        let _entered = ctx.enter();
        let err = with_quiescent_serving_devices(&devices, &peers, || -> anyhow::Result<()> {
            anyhow::bail!("injected module load failure");
        })
        .expect_err("work error must propagate");
        assert!(err.to_string().contains("injected module load failure"));

        let (post_err_tx, post_err_rx) = mpsc::channel::<()>();
        w1.call("post-error serving step", move |_, _| {
            let _ = post_err_tx.send(());
            Ok(())
        })
        .expect("worker must remain usable after quiescent window error");
        post_err_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("post-error serving step ran promptly");

        active_epochs.clear_route(&epoch_key);
    });
}

/// Regression for `#1088` (`h7`/`h5` dual-host): across a scheduler host and a peer host spanning
/// one multi-host serving group (`Route` + `Remote` + `Upstream`) and one multi-host sanitizer
/// (`Peers::leader` + `Peers::member`), `with_quiescent_serving_devices` must park BOTH hosts'
/// overlapping serving workers before EITHER host executes `work()` and must hold BOTH hosts'
/// serving workers parked until BOTH hosts finish `work()`.
#[test]
fn quiescent_serving_window_coordinates_cross_host_scheduler_and_peer_serving_workers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        use platform::DeviceId;
        use service::{Endpoint, Listener};
        use storage::runtime::GroupId;

        use crate::executor::Route;
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::executor::upstream::Upstream;
        use crate::process::control::host::{
            ActiveEpochs, CancelSignal, EpochContext, PrefixCompatibility,
        };
        use crate::process::control::sanitizer_slot::SanitizerSlotRegistry;
        use crate::process::sanitizer::group::{Leader, Lost, Member, Peers};
        use crate::process::sanitizer::progress::Progress;
        use crate::worker::Watermark;

        use self::idle_serving::spawn_worker;
        use super::replay::with_quiescent_serving_devices;

        const LONG: Duration = Duration::from_secs(20);
        let group = GroupId(9);
        let (sched_dev, peer_dev) = (DeviceId(50), DeviceId(51));

        // Peer host context + serving worker driven by scheduler host's Route.
        let peer_epochs = Arc::new(ActiveEpochs::default());
        let mut peer_ctx = EpochContext::default();
        peer_ctx.active_epochs = Some(Arc::clone(&peer_epochs));
        peer_ctx.sanitizer_slots = Some(Arc::new(SanitizerSlotRegistry::default()));

        let peer_wm = Watermark::new(group, 1, Vec::new());
        let peer_worker = spawn_worker(background, group, Arc::clone(&peer_wm), 0, peer_dev);
        let peer_route = Arc::new(
            Route::new(vec![peer_wm], vec![Arc::clone(&peer_worker)], Vec::new()).unwrap(),
        );

        let listener = Listener::bind(&Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        })
        .expect("scheduler listens");
        let address = listener.endpoint().to_string();
        let peer_serve_handle = {
            let peer_ctx = peer_ctx.clone();
            let peer_route = Arc::clone(&peer_route);
            std::thread::spawn(move || {
                let _entered = peer_ctx.enter();
                let channel = register(&address, 1, 88, LONG).expect("peer registers");
                Upstream::serve_jobs(channel, peer_route, Liveness::new(Arc::new(|| {})))
                    .expect("peer serves")
            })
        };
        let (_, channel) = accept(&listener, 1, 88, LONG)
            .expect("scheduler accepts")
            .pop()
            .expect("one peer");
        let upstream = peer_serve_handle.join().expect("peer serve thread");
        let remote = Remote::spawn(1, channel, Liveness::new(Arc::new(|| {}))).expect("remote");

        // Scheduler host context + serving route spanning both hosts.
        let sched_epochs = Arc::new(ActiveEpochs::default());
        let mut sched_ctx = EpochContext::default();
        sched_ctx.active_epochs = Some(Arc::clone(&sched_epochs));
        sched_ctx.sanitizer_slots = Some(Arc::new(SanitizerSlotRegistry::default()));
        let sched_entered = sched_ctx.enter();
        let sched_wm = Watermark::new(group, 2, Vec::new());
        let sched_worker = spawn_worker(background, group, Arc::clone(&sched_wm), 0, sched_dev);
        let sched_route = Arc::new(
            Route::new(
                vec![sched_wm],
                vec![Arc::clone(&sched_worker)],
                vec![(vec![group], Arc::clone(&remote))],
            )
            .expect("scheduler route"),
        );
        sched_route.serve_peer_slot_asks();
        drop(sched_entered);

        let sched_epoch = ("dep".to_owned(), 1_u64, 10_u64);
        let peer_epoch = ("dep".to_owned(), 1_u64, 11_u64);
        sched_epochs.register(
            sched_epoch.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        sched_epochs.publish_route(
            &sched_epoch,
            &sched_route,
            None,
            BTreeMap::from([(sched_dev, group)]),
            BTreeSet::from([group]),
        );
        peer_epochs.register(
            peer_epoch.clone(),
            PrefixCompatibility::of(&testkit::serving::launch().engine_config),
        );
        peer_epochs.publish_route(
            &peer_epoch,
            &peer_route,
            Some(sched_epoch.2),
            BTreeMap::from([(peer_dev, group)]),
            BTreeSet::new(),
        );

        // Multi-host sanitizer Peers (leader on scheduler host, member on peer host).
        let san_listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("sanitizer leader listens");
        let san_endpoint = san_listener
            .local_addr()
            .expect("sanitizer leader local_addr")
            .to_string();
        let deadline = Instant::now() + LONG;
        let cancel_leader = Arc::new(CancelSignal::default());
        let cancel_member = Arc::new(CancelSignal::default());
        let lost_leader: Lost = Arc::new(|_| {});
        let lost_member: Lost = Arc::new(|_| {});
        let progress = Arc::new(Progress::default());

        let accept_thread = {
            let lost = Arc::clone(&lost_leader);
            let cancel = Arc::clone(&cancel_leader);
            std::thread::spawn(move || {
                Leader::accept(&san_listener, (1, 99), deadline, &lost, &cancel)
                    .expect("sanitizer leader accepts")
            })
        };
        let (member, _requests) = Member::connect(
            &san_endpoint,
            (99, 1, "peer-host"),
            deadline,
            &progress,
            &lost_member,
            &cancel_member,
        )
        .expect("sanitizer member connects");
        let leader = Arc::new(accept_thread.join().unwrap());
        let leader_peers = Peers::leader(Arc::clone(&leader), Arc::clone(&cancel_leader));
        let member_peers = Peers::member(member, Arc::clone(&cancel_member));

        // Hold the peer host's serving worker with an earlier job: NEITHER host's quiescent work
        // may begin until the peer host's serving worker finishes its prior work and parks.
        let (peer_busy_tx, peer_busy_rx) = mpsc::channel::<()>();
        let (release_peer_busy_tx, release_peer_busy_rx) = mpsc::channel::<()>();
        let peer_worker_busy = Arc::clone(&peer_worker);
        let peer_busy_handle = std::thread::spawn(move || {
            peer_worker_busy
                .call("peer earlier collective", move |_, _| {
                    let _ = peer_busy_tx.send(());
                    let _ = release_peer_busy_rx.recv();
                    Ok(())
                })
                .expect("peer earlier job completes");
        });
        peer_busy_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("peer serving worker became busy");

        let (leader_work_began_tx, leader_work_began_rx) = mpsc::channel::<()>();
        let (member_work_began_tx, member_work_began_rx) = mpsc::channel::<()>();
        let (release_member_work_tx, release_member_work_rx) = mpsc::channel::<()>();
        let (sched_later_ran_tx, sched_later_ran_rx) = mpsc::channel::<()>();

        let leader_thread = {
            let ctx = sched_ctx.clone();
            std::thread::spawn(move || {
                let _entered = ctx.enter();
                with_quiescent_serving_devices(&[sched_dev], &leader_peers, move || {
                    let _ = leader_work_began_tx.send(());
                    Ok("leader-ok")
                })
            })
        };
        let member_thread = {
            let ctx = peer_ctx.clone();
            std::thread::spawn(move || {
                let _entered = ctx.enter();
                with_quiescent_serving_devices(&[peer_dev], &member_peers, move || {
                    let _ = member_work_began_tx.send(());
                    let _ = release_member_work_rx.recv();
                    Ok("member-ok")
                })
            })
        };

        assert!(
            leader_work_began_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "leader host must not start cuLibraryLoadData/hlse_plan while peer host serving is active"
        );
        release_peer_busy_tx.send(()).unwrap();
        peer_busy_handle.join().unwrap();

        leader_work_began_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("leader entered quiescent work once both hosts parked");
        member_work_began_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("member entered quiescent work once both hosts parked");

        // Leader finishes `work()` immediately while member is still inside `work()`: scheduler
        // host's serving worker must remain parked until member finishes `work()` too!
        let sched_worker_later = Arc::clone(&sched_worker);
        let sched_later_handle = std::thread::spawn(move || {
            sched_worker_later
                .call("scheduler later collective", move |_, _| {
                    let _ = sched_later_ran_tx.send(());
                    Ok(())
                })
                .expect("scheduler later job completes");
        });
        assert!(
            sched_later_ran_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "scheduler host must not resume serving while peer host is still in quiescent work"
        );

        release_member_work_tx.send(()).unwrap();
        assert_eq!(leader_thread.join().unwrap().unwrap(), "leader-ok");
        assert_eq!(member_thread.join().unwrap().unwrap(), "member-ok");
        sched_later_ran_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("scheduler serving worker resumed once both hosts completed quiescent work");
        sched_later_handle.join().unwrap();

        sched_epochs.clear_route(&sched_epoch);
        peer_epochs.clear_route(&peer_epoch);
        remote.close();
        upstream.close();
    });
}

#[test]
fn teardown_mode_aborts_communicators_on_unagreed_multihost_exit_while_reclaiming_healthy_gpu() {
    use super::rank::{TeardownMode, teardown_mode_for_exit};

    // Single-host healthy exits always run orderly collective destroy across local threads.
    assert_eq!(
        teardown_mode_for_exit(false, true, false),
        TeardownMode::Orderly
    );
    assert_eq!(
        teardown_mode_for_exit(false, false, false),
        TeardownMode::Orderly
    );

    // Multi-host agreed orderly shutdown (`SanitizerRequest::Shutdown`) runs collective destroy.
    assert_eq!(
        teardown_mode_for_exit(true, true, false),
        TeardownMode::Orderly
    );

    // Multi-host unagreed exit (cancellation, peer loss, broken channel, failed Shutdown relay,
    // or early unwind) MUST abort communicators non-collectively while still reclaiming healthy
    // local GPU memory (`reclaims_local_gpu() == true`).
    let unagreed_multi = teardown_mode_for_exit(true, false, false);
    assert_eq!(unagreed_multi, TeardownMode::AbortCollective);
    assert!(unagreed_multi.aborts_communicators());
    assert!(unagreed_multi.reclaims_local_gpu());

    // Any sticky local GPU fault selects `Faulted` regardless of host count or agreement.
    for spans_hosts in [false, true] {
        for orderly_agreed in [false, true] {
            let faulted = teardown_mode_for_exit(spans_hosts, orderly_agreed, true);
            assert_eq!(faulted, TeardownMode::Faulted);
            assert!(faulted.aborts_communicators());
            assert!(!faulted.reclaims_local_gpu());
        }
    }
}

#[test]
fn multihost_shared_root_selection_preload_runs_only_on_leader_and_broadcasts_to_members() {
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use crate::process::control::host::CancelSignal;

    use super::super::group::{Leader, Lost, Member, Peers};
    use super::super::progress::Progress;
    use super::replay::preload_selections_with;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let endpoint = listener.local_addr().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(5);
    let cancel_leader = Arc::new(CancelSignal::default());
    let cancel_member = Arc::new(CancelSignal::default());
    let lost: Lost = Arc::new(|_| {});
    let progress = Arc::new(Progress::default());

    let accept_cancel = Arc::clone(&cancel_leader);
    let accept_lost = Arc::clone(&lost);
    let accept_thread = std::thread::spawn(move || {
        Leader::accept(&listener, (1, 77), deadline, &accept_lost, &accept_cancel).unwrap()
    });
    let (member, _req_rx) = Member::connect(
        &endpoint,
        (77, 4, "peer-host"),
        deadline,
        &progress,
        &lost,
        &cancel_member,
    )
    .unwrap();
    let leader = Arc::new(accept_thread.join().unwrap());
    let leader_peers = Peers::leader(leader, cancel_leader);
    let member_peers = Peers::member(member, cancel_member);

    // Case 1: Shared Lustre/NFS selection roots -> ONLY leader touches disk for the union of all
    // hosts' bound modules, and member imports the leader's snapshot in memory with ZERO disk I/O.
    let shared_roots = Some((vec!["/shared/ro".to_owned()], "/shared/rw".to_owned()));
    let leader_disk_calls = Arc::new(AtomicUsize::new(0));
    let member_disk_calls = Arc::new(AtomicUsize::new(0));
    let leader_seen_modules = Arc::new(Mutex::new(Vec::<String>::new()));
    let member_imported = Arc::new(Mutex::new(Vec::<(String, String, Vec<u8>)>::new()));

    let leader_peers_ref = &leader_peers;
    let member_peers_ref = &member_peers;
    let (l_res, m_res) = std::thread::scope(|scope| {
        let l_roots = shared_roots.clone();
        let l_disk = Arc::clone(&leader_disk_calls);
        let l_mods = Arc::clone(&leader_seen_modules);
        let leader_handle = scope.spawn(move || {
            preload_selections_with(
                leader_peers_ref,
                true,
                l_roots,
                vec!["mod_a".to_owned()],
                |mods| {
                    l_disk.fetch_add(1, Ordering::SeqCst);
                    *l_mods.lock().unwrap() = mods.to_vec();
                    Ok(2)
                },
                |mods| {
                    assert_eq!(mods, &["mod_a".to_owned(), "mod_b".to_owned()]);
                    vec![
                        ("mod_a".to_owned(), "p1".to_owned(), b"algo1".to_vec()),
                        ("mod_b".to_owned(), "p2".to_owned(), b"algo2".to_vec()),
                    ]
                },
                |_| unreachable!("leader must not import its own broadcast"),
            )
        });
        let m_roots = shared_roots.clone();
        let m_disk = Arc::clone(&member_disk_calls);
        let m_imp = Arc::clone(&member_imported);
        let member_handle = scope.spawn(move || {
            preload_selections_with(
                member_peers_ref,
                true,
                m_roots,
                vec!["mod_b".to_owned()],
                |_| {
                    m_disk.fetch_add(1, Ordering::SeqCst);
                    panic!("member must never perform disk preload when sharing roots with leader")
                },
                |_| unreachable!("member must not snapshot for broadcast"),
                |entries| {
                    let count = entries.len();
                    *m_imp.lock().unwrap() = entries;
                    count
                },
            )
        });
        (
            leader_handle.join().unwrap().unwrap(),
            member_handle.join().unwrap().unwrap(),
        )
    });
    assert!(l_res && m_res);
    assert_eq!(leader_disk_calls.load(Ordering::SeqCst), 1);
    assert_eq!(member_disk_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        *leader_seen_modules.lock().unwrap(),
        vec!["mod_a".to_owned(), "mod_b".to_owned()]
    );
    assert_eq!(
        *member_imported.lock().unwrap(),
        vec![
            ("mod_a".to_owned(), "p1".to_owned(), b"algo1".to_vec()),
            ("mod_b".to_owned(), "p2".to_owned(), b"algo2".to_vec()),
        ]
    );

    // Case 2: Disjoint local roots -> each host with pending buckets preloads locally.
    let l_local_calls = Arc::new(AtomicUsize::new(0));
    let m_local_calls = Arc::new(AtomicUsize::new(0));
    let (l_disjoint, m_disjoint) = std::thread::scope(|scope| {
        let l_c = Arc::clone(&l_local_calls);
        let lh = scope.spawn(move || {
            preload_selections_with(
                leader_peers_ref,
                true,
                Some((vec![], "/local-leader/rw".to_owned())),
                vec!["mod_a".to_owned()],
                |_| {
                    l_c.fetch_add(1, Ordering::SeqCst);
                    Ok(1)
                },
                |_| unreachable!("disjoint roots must not broadcast"),
                |_| unreachable!("disjoint roots must not import"),
            )
        });
        let m_c = Arc::clone(&m_local_calls);
        let mh = scope.spawn(move || {
            preload_selections_with(
                member_peers_ref,
                true,
                Some((vec![], "/local-member/rw".to_owned())),
                vec!["mod_b".to_owned()],
                |_| {
                    m_c.fetch_add(1, Ordering::SeqCst);
                    Ok(1)
                },
                |_| unreachable!("disjoint roots must not broadcast"),
                |_| unreachable!("disjoint roots must not import"),
            )
        });
        (lh.join().unwrap().unwrap(), mh.join().unwrap().unwrap())
    });
    assert!(l_disjoint && m_disjoint);
    assert_eq!(l_local_calls.load(Ordering::SeqCst), 1);
    assert_eq!(m_local_calls.load(Ordering::SeqCst), 1);

    // Case 3: Neither host needs planning -> zero disk reads and returns `false`.
    let (l_none, m_none) = std::thread::scope(|scope| {
        let l_roots = shared_roots.clone();
        let lh = scope.spawn(move || {
            preload_selections_with(
                leader_peers_ref,
                false,
                l_roots,
                vec!["mod_a".to_owned()],
                |_| panic!("no disk read when no host needs plan"),
                |_| panic!("no snapshot when no host needs plan"),
                |_| panic!("no import when no host needs plan"),
            )
        });
        let m_roots = shared_roots;
        let mh = scope.spawn(move || {
            preload_selections_with(
                member_peers_ref,
                false,
                m_roots,
                vec!["mod_b".to_owned()],
                |_| panic!("no disk read when no host needs plan"),
                |_| panic!("no snapshot when no host needs plan"),
                |_| panic!("no import when no host needs plan"),
            )
        });
        (lh.join().unwrap().unwrap(), mh.join().unwrap().unwrap())
    });
    assert!(!l_none && !m_none);
}

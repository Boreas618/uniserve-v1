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

    super::memory::settle_sanitizer_devices(&[dev0, dev1]).unwrap();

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

/// Verifies `#2176` P0: `settle_sanitizer_device` and multi-GPU `settle_sanitizer_devices` never
/// swallow `OutsideExceeded` / `Error::Quota` or window failures returned by `end_window`.
#[test]
fn settle_sanitizer_device_propagates_quota_and_window_errors_without_swallowing() {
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
    let _g1 =
        platform::private::register(fail_dev, Arc::clone(&backend) as Arc<dyn StorageAccounting>)
            .unwrap();

    super::memory::settle_sanitizer_device(ok_dev).expect("healthy device settles cleanly");
    let single_err = super::memory::settle_sanitizer_device(fail_dev)
        .expect_err("single-GPU settle_sanitizer_device must propagate Quota error");
    assert!(
        format!("{single_err:#}").contains("OutsideExceeded"),
        "expected Quota/OutsideExceeded error, got: {single_err:#}"
    );

    let multi_err = super::memory::settle_sanitizer_devices(&[ok_dev, fail_dev])
        .expect_err("multi-GPU settle_sanitizer_devices must propagate Quota error");
    assert!(
        format!("{multi_err:#}").contains("OutsideExceeded"),
        "expected Quota/OutsideExceeded error, got: {multi_err:#}"
    );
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
    use crate::process::sanitizer::{Role, SanitizerRequest, SanitizerSpec};

    let launch = testkit::serving::launch();
    let golden = launch.engine_config.graph_options();
    let tolerance = launch.engine_config.sanitizer.tolerance;
    let mut spec = SanitizerSpec {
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
        memory_limit: 0,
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

#[test]
fn sanitizer_attention_workspace_bytes_enforces_one_wave_split_kv_floor_for_small_slots() {
    use crate::storage::context::{ContextLayout, StateField};
    use crate::storage::pool::CacheLayout;
    use tensor::DType;

    const MIB: u64 = 1024 * 1024;
    const GRANULARITY: u64 = 2 * MIB;
    const SERVING_WORKSPACE: u64 = 512 * MIB;
    const GB200_SMS: u32 = 148;

    // 1. `max_attention_head_dim` extracts 2-D KV `[heads, head_dim]` dimensions and ignores
    //    1-D non-attention appended fields (`image` features [4096], `index_keys` [128]).
    let kv_ctx = ContextLayout::appended_planes(
        "kv",
        (0, 0),
        4,
        vec![
            StateField {
                name: "keys".to_owned(),
                dtype: DType::BF16,
                dims: vec![1, 256],
            },
            StateField {
                name: "values".to_owned(),
                dtype: DType::BF16,
                dims: vec![1, 256],
            },
            StateField {
                name: "index_keys".to_owned(),
                dtype: DType::BF16,
                dims: vec![128],
            },
        ],
    );
    let image_ctx = ContextLayout::appended_planes(
        "image",
        (0, 0),
        1,
        vec![StateField {
            name: "features".to_owned(),
            dtype: DType::BF16,
            dims: vec![4096],
        }],
    );
    let layout = CacheLayout::new(&[kv_ctx, image_ctx], 64, DType::BF16).unwrap();
    assert_eq!(super::memory::max_attention_head_dim(&layout), 256);

    // 2. Regression for `#2261` Defect 1 (`rows = 1, slots = 2`, `serving_slots = 128`):
    //    proportional scaling alone gave 8 MiB, under-allocating GB200 1-wave trtllm-gen
    //    GmemReduction scratch (64 KiB + 148 * 128 * (8 + 256 * 2) = 9,916,416 B).
    let qwen36_small = super::memory::sanitizer_attention_workspace_bytes(
        SERVING_WORKSPACE,
        128,
        2,
        GRANULARITY,
        GB200_SMS,
        256,
    );
    assert_eq!(qwen36_small, 10 * MIB);
    assert!(qwen36_small >= (64 << 10) + 148 * 128 * (8 + 256 * 2));

    // 3. Larger head_dim (512, MLA) raises the 1-wave floor proportionally (20 MiB aligned).
    let mla_small = super::memory::sanitizer_attention_workspace_bytes(
        SERVING_WORKSPACE,
        128,
        2,
        GRANULARITY,
        GB200_SMS,
        512,
    );
    assert_eq!(mla_small, 20 * MIB);
    assert!(mla_small >= (64 << 10) + 148 * 128 * (8 + 512 * 2));

    // 4. Standard head_dim = 128 keeps proportional 8 MiB when serving_slots = 128 (> 6 MiB floor),
    //    and enforces the exact 6 MiB 1-wave floor when proportional scaling drops below it (4 MiB).
    let d128_prop = super::memory::sanitizer_attention_workspace_bytes(
        SERVING_WORKSPACE,
        128,
        2,
        GRANULARITY,
        GB200_SMS,
        128,
    );
    assert_eq!(d128_prop, 8 * MIB);
    let d128_floor = super::memory::sanitizer_attention_workspace_bytes(
        SERVING_WORKSPACE,
        256,
        2,
        GRANULARITY,
        GB200_SMS,
        128,
    );
    assert_eq!(d128_floor, 6 * MIB);
    assert!(d128_floor >= (64 << 10) + 148 * 128 * (8 + 128 * 2));

    // 5. Large replay slots still scale proportionally above the floor and cap at serving's limit.
    let qwen36_wide = super::memory::sanitizer_attention_workspace_bytes(
        SERVING_WORKSPACE,
        128,
        32,
        GRANULARITY,
        GB200_SMS,
        256,
    );
    assert_eq!(qwen36_wide, 128 * MIB);
    assert_eq!(
        super::memory::sanitizer_attention_workspace_bytes(
            SERVING_WORKSPACE,
            128,
            256,
            GRANULARITY,
            GB200_SMS,
            256,
        ),
        SERVING_WORKSPACE
    );
    assert_eq!(
        super::memory::sanitizer_attention_workspace_bytes(0, 128, 2, GRANULARITY, GB200_SMS, 256),
        0
    );
}

#[test]
fn step_sync_dispatch_step_partial_overlap_and_single_gpu_direct_bypass() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use platform::DeviceId;
    use platform::driver_gate::GroupMode;
    use storage::runtime::GroupId;

    use crate::executor::Route;
    use crate::process::control::host::{
        ActiveEpochs, CancelSignal, EpochContext, PrefixCompatibility,
    };
    use crate::process::control::sanitizer_slot::SanitizerSlotRegistry;
    use crate::process::sanitizer::group::Peers;
    use crate::runner::graphs::Graphs;
    use crate::runner::{Forward, HostForward, Runner};
    use crate::storage::pool::PageTable;
    use crate::worker::{Watermark, Worker};

    use super::replay::StepSync;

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
            _: &mut Option<platform::Event<platform::Pending>>,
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

    fn spawn_worker(group: GroupId, wm: Arc<Watermark>, rank: usize, dev: DeviceId) -> Arc<Worker> {
        let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
        let runner = NoopRunner {
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(Arc::clone(&kernels), 0),
        };
        let worker = Arc::new(
            Worker::spawn(
                None,
                vec![Box::new(runner)],
                Arc::clone(&kernels),
                PageTable::new(group, &[(0, 8)], &[0]),
                wm,
                rank,
            )
            .expect("spawn noop worker"),
        );
        worker.set_slot_device(dev);
        worker
    }

    let active_epochs = Arc::new(ActiveEpochs::default());
    let slots = Arc::new(SanitizerSlotRegistry::default());
    let mut ctx = EpochContext::default();
    ctx.active_epochs = Some(Arc::clone(&active_epochs));
    ctx.sanitizer_slots = Some(Arc::clone(&slots));

    // Serving route covers dev 10 and dev 11 (2 overlapping GPUs). Sanitizer spans dev 10, 11, 12
    // (partial overlap: dev 12 is idle -> RunDirect while dev 10 & 11 run on serving workers!).
    let group = GroupId(1);
    let wm = Watermark::new(group, 2, Vec::new());
    let w0 = spawn_worker(group, Arc::clone(&wm), 0, DeviceId(10));
    let w1 = spawn_worker(group, Arc::clone(&wm), 1, DeviceId(11));
    let route = Arc::new(Route::new(vec![wm], vec![w0, w1], Vec::new()).unwrap());

    let epoch_key = ("dep".to_owned(), 1_u64, 1_u64);
    active_epochs.register(
        epoch_key.clone(),
        PrefixCompatibility::of(&testkit::serving::launch().engine_config),
    );
    active_epochs.publish_route(
        &epoch_key,
        &route,
        true,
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

    // Overlap <= 1 GPU (after clearing serving route): bypasses SanitizerSlot and executes direct.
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
}

use super::state::GroupClaim;
use super::watch::{execute_local_copy_with, run_local_copy_pipeline};
use super::*;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A scheduler's answer to `Message::TailPages` when no page past the bound holds a published
/// block (the pages are running requests' own, or none lie there).
fn no_tail_blocks(region: u8) -> storage::protocol::TailPages {
    storage::protocol::TailPages {
        arena: u32::from(region),
        groups: Vec::new(),
        offsets: Vec::new(),
    }
}

/// The cache of the switch-time host tests' sessions: `classes` attention contexts, each of one
/// layer of 16 positions of one head of 64 keys and as many values, stored in `stored`. A block of
/// a BF16 context takes 4096 bytes on a rank, the pages the tests' sessions state.
fn switch_cache(stored: tensor::DType, classes: usize) -> crate::storage::pool::CacheLayout {
    use crate::storage::context::{ContextLayout, StateField};

    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: tensor::DType::BF16,
        dims: vec![1, 64],
    };
    let contexts: Vec<ContextLayout> = (0..classes)
        .map(|class| {
            ContextLayout::appended_planes(
                format!("kv{class}"),
                (0, 0),
                1,
                vec![field("keys"), field("values")],
            )
        })
        .collect();
    crate::storage::pool::CacheLayout::new(&contexts, 16, stored).unwrap()
}

#[test]
fn credit_freed_skips_residual_reclaim_arrived_during_release_and_reports_cleared_peers() {
    let gpu_a = [1u8; 16];
    let gpu_b = [2u8; 16];
    let gpu_c = [3u8; 16];
    let mut state = ReclaimState::default();

    // Both GPU A and GPU C have pre-release queued demands; GPU B has none yet.
    assert!(state.enqueue_reclaim(gpu_a, 2_300_000_000));
    assert!(state.enqueue_reclaim(gpu_c, 2_000_000_000));
    assert_eq!(state.take_queued(gpu_a), Some((2_300_000_000, 0)));

    // Snapshot generations before `release_segments` starts across all touched GPUs.
    let pre_gens = state.snapshot_gens(&[gpu_a, gpu_b, gpu_c]);

    // While `release_segments` is in flight, Storage Server already accounts for our 2.3 GiB
    // release on GPU B and emits a fresh 26.7 MiB residual shortfall for GPU B.
    assert!(state.enqueue_reclaim(gpu_b, 26_700_000));

    // Crediting 2.3 GiB MUST clear pre-release GPU C (returning it so the caller still reports
    // `head.reclaimed(gpu_c, false)`), and MUST NOT wipe out GPU B's post-release residual.
    let cleared = state.credit_freed(&pre_gens, 2_300_000_000);
    assert_eq!(cleared, vec![gpu_c]);
    assert_eq!(state.take_queued(gpu_c), None);
    assert_eq!(state.take_queued(gpu_b), Some((26_700_000, 0)));
}

#[test]
fn enqueue_reclaim_supersedes_stale_larger_demand_with_latest_residual_shortfall() {
    let gpu_b = [2u8; 16];
    let mut state = ReclaimState::default();

    assert!(state.enqueue_reclaim(gpu_b, 2_300_000_000));
    let pre_gens = state.snapshot_gens(&[gpu_b]);

    // Server already accounted for a peer release and sends the smaller residual shortfall.
    assert!(!state.enqueue_reclaim(gpu_b, 26_700_000));
    // Generation advanced, so `credit_freed` must not double-credit and wipe it out.
    let cleared = state.credit_freed(&pre_gens, 2_300_000_000);
    assert!(cleared.is_empty());
    assert_eq!(state.take_queued(gpu_b), Some((26_700_000, 0)));
}

#[test]
fn reclaimable_tail_order_prefers_retained_immutable_cache_before_local_mutable_arena() {
    use hlse_core::buffer_pool::{TailReclaimEntry, reclaimable_tail_order};

    let gib = 1024 * 1024 * 1024u64;
    let make = |region,
                retained,
                reach_bytes,
                running_reach_bytes,
                immediately_free_bytes,
                unpinned_tail_bytes| TailReclaimEntry {
        region,
        retained,
        target_bytes: 16 * gib,
        reach_bytes,
        running_reach_bytes,
        immediately_free_bytes,
        unpinned_tail_bytes,
        releasable_bytes: gib,
    };

    // Even when local MutableArena (`retained = false`) has an empty tail and more immediately
    // free bytes than retained ImmutableArena (`retained = true`) holding published prefix
    // blocks, unpinned ImmutableArena must be reclaimed first.
    let mutable_empty = make(0, false, 16 * gib, 16 * gib, 17 * gib, 17 * gib);
    let immutable_cached = make(1, true, 24 * gib, 16 * gib, 7 * gib, 17 * gib);
    let ordered = reclaimable_tail_order(&vec![mutable_empty, immutable_cached]);
    assert_eq!(ordered[0].region, 1);
    assert_eq!(ordered[1].region, 0);

    // A retained ImmutableArena with running requests past `target` AND an unpinned cached tail
    // above `running_reach` also takes priority over squeezing local MutableArena.
    let immutable_partial = make(1, true, 32 * gib, 20 * gib, 0, 9 * gib);
    let ordered = reclaimable_tail_order(&vec![mutable_empty, immutable_partial]);
    assert_eq!(ordered[0].region, 1);

    // Even when a retained ImmutableArena has live blocks near its tail (`unpinned_tail = 0`),
    // it still holds releasable segments and must strictly precede draining local MutableArena
    // (`NoReclaimRwBeforeRoReleasable`) so active decode never starves.
    let immutable_pinned = make(1, true, 32 * gib, 32 * gib, 0, 0);
    let ordered = reclaimable_tail_order(&vec![immutable_pinned, mutable_empty]);
    assert_eq!(ordered[0].region, 1);
    assert_eq!(ordered[1].region, 0);
}

#[test]
fn execute_local_copy_with_submits_critical_p2p_ops_and_falls_back_cleanly() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};
        use platform::DeviceId;
        use platform::runtime::{CopyPriority, DeviceKind, MockRuntime, RuntimeConfig};
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        let rt = MockRuntime::open(
            background,
            DeviceKind::Cpu,
            &RuntimeConfig {
                devices: vec![DeviceId(0), DeviceId(1)],
                slab_bytes: None,
                preallocate_bytes: Vec::new(),
            },
        )
        .expect("open MockRuntime");

        let registry = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x11u8; 16];
        let gpu1 = [0x22u8; 16];
        let k_src = Key([0xAAu8; 32]);
        let k_dst = Key([0xBBu8; 32]);

        let _src_reg = registry.register(
            k_src,
            LiveDeviceBuffer::new(DeviceId(0), gpu0, 0x1000_0000, None, 4096, Arc::new(())),
        );
        // Destination is DualReadOnly with a distinct base-private write alias.
        let _dst_reg = registry.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                4096,
                Arc::new(()),
            ),
        );

        let span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 256,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 512,
            bytes: 1024,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };

        // 1. Live buffers + runtime -> executes at Critical priority onto dst write alias.
        assert_eq!(
            execute_local_copy_with(Some(&rt), &registry, std::slice::from_ref(&span)),
            (true, false)
        );
        assert_eq!(
            rt.recorded_copies(),
            vec![(
                CopyPriority::Critical,
                DeviceId(0),
                0x1000_0100,
                DeviceId(1),
                0x3000_0200,
                1024,
                1,
                1024,
                1024,
            )]
        );

        // 2. Missing runtime -> clean fallback.
        assert_eq!(
            execute_local_copy_with(None, &registry, &[span]),
            (false, true)
        );

        // 3. Unregistered destination key -> clean fallback with zero additional ops.
        let missing_span = Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: Key([0xCCu8; 32]),
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: 0,
            bytes: 128,
            rows: 0,
            source_pitch: 0,
            destination_pitch: 0,
        };
        assert_eq!(
            execute_local_copy_with(Some(&rt), &registry, &[missing_span]),
            (false, true)
        );
        assert_eq!(rt.recorded_copies().len(), 1);
    })
}

#[test]
fn local_copy_pipeline_overlaps_submissions_without_blocking_on_prior_completion() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};
        use platform::DeviceId;
        use platform::runtime::{DeviceKind, DeviceRuntime, MockRuntime, RuntimeConfig};
        use storage::protocol::{Region, Span};
        use storage::{Key, Location};

        let rt = Arc::new(
            MockRuntime::open(
                background,
                DeviceKind::Cpu,
                &RuntimeConfig {
                    devices: vec![DeviceId(0), DeviceId(1)],
                    slab_bytes: None,
                    preallocate_bytes: Vec::new(),
                },
            )
            .expect("open MockRuntime"),
        );
        let rt_dyn: Arc<dyn DeviceRuntime> = Arc::clone(&rt) as Arc<dyn DeviceRuntime>;

        let registry = Arc::new(DeviceBufferRegistry::new());
        let gpu0 = [0x11u8; 16];
        let gpu1 = [0x22u8; 16];
        let k_src = Key([0x10u8; 32]);
        let k_dst = Key([0x20u8; 32]);
        let _s = registry.register(
            k_src,
            LiveDeviceBuffer::new(DeviceId(0), gpu0, 0x1000_0000, None, 16384, Arc::new(())),
        );
        let _d = registry.register(
            k_dst,
            LiveDeviceBuffer::new(
                DeviceId(1),
                gpu1,
                0x2000_0000,
                Some(0x3000_0000),
                16384,
                Arc::new(()),
            ),
        );

        let make_span = |idx: u64| Span {
            source: Region::Tensor {
                key: k_src,
                at: Some(Location::Device { gpu: gpu0 }),
            },
            source_offset: idx * 512,
            destination: Region::Tensor {
                key: k_dst,
                at: Some(Location::Device { gpu: gpu1 }),
            },
            destination_offset: idx * 512,
            bytes: 128,
            rows: 2,
            source_pitch: 256,
            destination_pitch: 256,
        };

        let (tx, rx) = crossbeam_channel::unbounded();
        // Send item #1 first so burst #1 reaches the waiter thread, then feed items #2..#7 from
        // inside `on_done(1)`: a serial submit-then-wait loop would deadlock here, while the
        // pipelined submitter advances through follow-up bursts even when ready items coalesce.
        tx.send((1, vec![make_span(1)])).expect("send local copy 1");
        let follow_ups: Vec<(u64, Vec<Span>)> = (2..=6u64)
            .map(|n| (n, vec![make_span(n)]))
            .chain(std::iter::once((
                7,
                vec![Span {
                    source: Region::Tensor {
                        key: Key([0xFFu8; 32]),
                        at: Some(Location::Device { gpu: gpu0 }),
                    },
                    source_offset: 0,
                    destination: Region::Tensor {
                        key: k_dst,
                        at: Some(Location::Device { gpu: gpu1 }),
                    },
                    destination_offset: 0,
                    bytes: 64,
                    rows: 0,
                    source_pitch: 0,
                    destination_pitch: 0,
                }],
            )))
            .collect();
        let tx_cell = Mutex::new(Some((tx, follow_ups)));

        // Hold completion #1 in `on_done` until the submitter has already submitted follow-up
        // work (`submitted >= 2`, regardless of how items #2..#7 coalesce into bursts).
        let submitted = Arc::new((Mutex::new(0usize), Condvar::new()));
        let submitted_for_rt = Arc::clone(&submitted);
        let submitted_for_done = Arc::clone(&submitted);
        let seen_done = Arc::new(Mutex::new(Vec::new()));
        let seen_done_for_cb = Arc::clone(&seen_done);
        let first_blocked = Arc::new(AtomicUsize::new(0));
        let first_blocked_for_cb = Arc::clone(&first_blocked);

        run_local_copy_pipeline(
            rx,
            move || {
                let (lock_cnt, cv) = &*submitted_for_rt;
                let mut count = lock_cnt.lock().expect("lock");
                *count += 1;
                cv.notify_all();
                Some(Arc::clone(&rt_dyn))
            },
            &registry,
            move |number, ok, fallback| {
                if number == 1 {
                    if let Some((tx, items)) = tx_cell.lock().expect("lock").take() {
                        for item in items {
                            tx.send(item).expect("send follow-up local copy");
                        }
                        drop(tx);
                    }
                    let (lock_cnt, cv) = &*submitted_for_done;
                    let count = lock_cnt.lock().expect("lock");
                    let (guard, timed_out) = cv
                        .wait_timeout_while(count, Duration::from_secs(2), |c| *c < 2)
                        .expect("wait");
                    assert!(
                        !timed_out.timed_out(),
                        "submitter stalled behind completion #1 (submitted={})",
                        *guard
                    );
                    first_blocked_for_cb.store(*guard, Ordering::Release);
                    drop(guard);
                }
                seen_done_for_cb
                    .lock()
                    .expect("lock")
                    .push((number, ok, fallback));
            },
        );

        assert!(first_blocked.load(Ordering::Acquire) >= 2);
        let mut results = seen_done.lock().expect("lock").clone();
        results.sort_by_key(|&(n, _, _)| n);
        assert_eq!(
            results,
            vec![
                (1, true, false),
                (2, true, false),
                (3, true, false),
                (4, true, false),
                (5, true, false),
                (6, true, false),
                (7, false, true),
            ]
        );
        // Every 2D strided span stayed a single native 2D `Pitched` copy (6 ops, not 12 unrolled rows).
        assert_eq!(rt.copy_engine().stats().ops_submitted, 6);
        assert_eq!(rt.copy_engine().stats().strided_ops_submitted, 6);
    })
}

#[test]
fn clear_all_pending_aborts_in_flight_reclaim_and_cancels_queued() {
    let gpu_a = [0x11_u8; 16];
    let gpu_b = [0x22_u8; 16];
    let switch_host = Mutex::new(ReclaimState::default());

    assert!(lock(&switch_host).enqueue_reclaim(gpu_a, 4 << 30));
    assert!(lock(&switch_host).enqueue_reclaim(gpu_b, 8 << 30));
    let (bytes_a, epoch_a) = lock(&switch_host)
        .take_queued(gpu_a)
        .expect("queued reclaim for gpu_a");
    assert_eq!(bytes_a, 4 << 30);
    assert!(!lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a));

    // A follow-up residual `Event::Reclaim` on gpu_a without a lift must NOT cancel the active run.
    assert!(lock(&switch_host).enqueue_reclaim(gpu_a, 2 << 30));
    assert!(!lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a));

    // Rolling back the failed target (`Command::Grow` -> `clear_all_pending`) cancels both the
    // in-flight reclaim on gpu_a and the queued reclaim on gpu_b.
    assert!(lock(&switch_host).clear_all_pending());
    assert!(lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a));
    assert!(lock(&switch_host).take_queued(gpu_b).is_none());
    assert!(!lock(&switch_host).has_active_reclaim());

    // Even if a brand-new `Event::Reclaim` arrives later for gpu_a, the older in-flight run
    // (`epoch_a`) stays permanently cancelled and must not hijack the new reclaim's state.
    assert!(lock(&switch_host).enqueue_reclaim(gpu_a, 1 << 30));
    assert!(lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a));
    let (_, epoch_a2) = lock(&switch_host)
        .take_queued(gpu_a)
        .expect("fresh reclaim after rollback");
    assert!(!lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a2));
    assert!(lock(&switch_host).clear_all_pending());
}

#[test]
fn ask_bound_unblocks_and_sends_lift_bound_when_cancelled_mid_wait() {
    use std::sync::Arc;

    use super::ReclaimState;
    use crate::scheduler::{Bounded, Message};

    let gpu = [0x33_u8; 16];
    let switch_host = Arc::new(Mutex::new(ReclaimState::default()));
    let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
    let (tx, rx) = crossbeam_channel::unbounded();

    // Simulate a scheduler that receives a reclaim `Message::Bound`, which carries no deadline,
    // and never replies until `Message::LiftBound` arrives (reproducing the
    // `LiftBound`-before-`Bound` race): the cancellation is the only event that ends the wait.
    let switch_host_cancel = Arc::clone(&switch_host);
    let watcher = std::thread::spawn(move || {
        let first = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected Message::Bound");
        assert!(matches!(
            first,
            Message::Bound(1, 200, None, BoundMode::Reclaim { yields: false, .. }, _)
        ));
        // Target epoch fails and rolls back while `ask_bound` is blocked waiting on the reply.
        assert!(lock(&switch_host_cancel).clear_all_pending());
        // The cancellation alone ends the wait: `ask_bound` lifts the bound.
        let second = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected follow-up Message::LiftBound");
        assert!(matches!(second, Message::LiftBound(Some(1))));
    });

    let outcome =
        super::ask_bound_with_state(&tx, (0, 1, 200), &switch_host, (gpu, start_lift_epoch))
            .expect("ask_bound should return Cancelled without error");
    watcher.join().expect("watcher thread panicked");

    assert!(matches!(outcome, Some(Bounded::Ended(0))));
}

#[test]
fn shared_region_group_coalesces_tp_gpus_and_isolates_disjoint_lifts() {
    let gpu_0 = [0x01_u8; 16];
    let gpu_1 = [0x02_u8; 16];
    let gpu_2 = [0x03_u8; 16];
    let gpu_3 = [0x04_u8; 16];
    let gpu_disjoint = [0x05_u8; 16];
    let mut state = ReclaimState::default();

    // All four TP GPUs receive `Event::Reclaim`, plus one disjoint GPU on region 2.
    assert!(state.enqueue_reclaim(gpu_0, 2 << 30));
    assert!(state.enqueue_reclaim(gpu_1, 4 << 30));
    assert!(state.enqueue_reclaim(gpu_2, 3 << 30));
    assert!(state.enqueue_reclaim(gpu_disjoint, 1 << 30));

    // GPU 0 claims shared TP region 1 and eagerly sweeps queued siblings GPU 1 and GPU 2,
    // taking the maximum demand (`4 GiB`).
    let (bytes_0, epoch_0) = state.take_queued(gpu_0).expect("gpu_0 queued");
    let GroupClaim::Owner {
        gid: tp_gid,
        demand_bytes,
    } = state.claim_or_coalesce_group(gpu_0, bytes_0, epoch_0, &[1], &[gpu_0, gpu_1, gpu_2, gpu_3])
    else {
        panic!("expected gpu_0 to own shared TP region group");
    };
    assert_eq!(demand_bytes, 4 << 30);
    // Already swept siblings return `None` from `take_queued` so their spawned threads exit fast.
    assert_eq!(state.take_queued(gpu_1), None);
    assert_eq!(state.take_queued(gpu_2), None);

    // Late-arriving sibling GPU 3 on the same shared region 1 coalesces into `tp_gid` and raises
    // its demand to `6 GiB` instead of launching a competing `Message::Bound` on region 1.
    assert!(state.enqueue_reclaim(gpu_3, 6 << 30));
    let (bytes_3, epoch_3) = state.take_queued(gpu_3).expect("gpu_3 queued");
    assert!(matches!(
        state
            .claim_or_coalesce_group(gpu_3, bytes_3, epoch_3, &[1], &[gpu_0, gpu_1, gpu_2, gpu_3],),
        GroupClaim::Coalesced
    ));
    assert_eq!(state.group_demand_bytes(tp_gid), 6 << 30);

    // Disjoint GPU on region 2 claims its own group concurrently without waiting on region 1.
    let (bytes_d, epoch_d) = state.take_queued(gpu_disjoint).expect("disjoint queued");
    let GroupClaim::Owner { gid: dis_gid, .. } =
        state.claim_or_coalesce_group(gpu_disjoint, bytes_d, epoch_d, &[2], &[gpu_disjoint])
    else {
        panic!("expected disjoint GPU on region 2 to run concurrently");
    };
    assert_ne!(tp_gid, dis_gid);

    // Lifting the disjoint GPU cancels ONLY region 2 and leaves `tp_gid` untouched (`all_clear = false`).
    let (_, cancelled_regions, all_clear) = state.clear_pending_with_regions(gpu_disjoint);
    assert_eq!(cancelled_regions, vec![2]);
    assert!(!all_clear);
    assert!(state.is_group_cancelled(dis_gid));
    assert!(!state.is_group_cancelled(tp_gid));
    assert!(state.finish_group(dis_gid).0.is_empty());

    // Lifting GPU 0 alone must NOT cancel `tp_gid` while GPUs 1, 2, 3 remain active.
    let (_, cancelled_regions, all_clear) = state.clear_pending_with_regions(gpu_0);
    assert!(cancelled_regions.is_empty());
    assert!(!all_clear);
    assert!(!state.is_group_cancelled(tp_gid));

    // Finishing `tp_gid` returns all remaining non-cancelled sibling GPUs (`gpu_1`, `gpu_2`, `gpu_3`).
    let (mut reported, interrupted) = state.finish_group(tp_gid);
    assert!(!interrupted);
    reported.sort();
    assert_eq!(reported, vec![gpu_1, gpu_2, gpu_3]);
}

#[test]
fn ended_bound_leaves_a_waiting_reservation_serviceable() {
    interrupted_reservation(false);
}

#[test]
fn demand_after_lift_survives_an_interrupted_reclaim() {
    interrupted_reservation(true);
}

fn interrupted_reservation(lift: bool) {
    use super::super::tests::{head, two_region_dual_open};
    use crate::process::topology::binding::Target;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    let server = StorageServer::start();
    let head = head(&server, 1);
    let _pairs = head.open(two_region_dual_open(1)).unwrap();
    let config = testkit::serving::launch().engine_config;
    let binding = WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());
    let worker = |epoch| {
        storage::Client::connect(
            &server.socket,
            storage::Role::Worker {
                scope: storage::Scope {
                    deployment: DEPLOYMENT.to_owned(),
                    group: "default".to_owned(),
                    rank: 0,
                },
                generation: epoch,
                claim: storage::Claim(server.claim(epoch)),
                epoch,
            },
        )
        .unwrap()
    };
    let mut owner = worker(1);
    let mut requester = worker(2);
    let gpu = [0x42; 16];
    let limit = 96 << 20;
    let reservation = vec![(storage::StorageTag::Process, 64 << 20)];
    owner
        .reserve(gpu, limit, Some(limit), reservation.clone())
        .unwrap();

    let (tx, rx) = crossbeam_channel::unbounded();
    let _watch = ReclaimWatch::start(&head, move |_, signal| {
        let _ = tx.send(signal);
    })
    .unwrap();
    let waiting =
        std::thread::spawn(move || requester.reserve(gpu, limit, Some(limit), reservation));
    let ReclaimSignal::Reclaim { bytes, .. } = rx.recv_timeout(testkit::LONG).unwrap() else {
        panic!("the second reservation should require reclaim");
    };
    let mut state = ReclaimState::default();
    state.enqueue_reclaim(gpu, bytes);
    let (_, epoch) = state.take_queued(gpu).unwrap();
    let GroupClaim::Owner { gid, .. } =
        state.claim_or_coalesce_group(gpu, bytes, epoch, &[1], &[gpu])
    else {
        unreachable!()
    };
    if lift {
        // A storage lift interrupts the old bound. Its worker still owns the region
        // while the replacement demand arrives, before it can publish its result.
        state.clear_pending(gpu);
        state.enqueue_reclaim(gpu, bytes);
        let (_, next) = state.take_queued(gpu).unwrap();
        state.claim_or_coalesce_group(gpu, bytes, next, &[1], &[gpu]);
    }
    // A concurrent resize can also end a bound without any lift. In either case
    // the reservation still has a deficit and must receive a fresh opportunity.
    finish_pass(
        &head,
        &binding,
        &Mutex::new(state),
        (gpu, bytes, epoch, Some(gid)),
        Ok(None),
    )
    .unwrap();
    let event = rx.recv_timeout(testkit::LONG);
    report_reclaimed(&head, &binding, gpu, true).unwrap();
    let result = waiting.join().unwrap();
    assert!(
        matches!(event, Ok(ReclaimSignal::Reclaim {gpu: device, bytes: missing}) if device == gpu && missing == bytes)
    );
    assert!(result.is_err());
}

/// End-to-end behavioral regression (Task 2): once retained `kv_ro` is drained to its minimum
/// floor (`from = 1`, zero releasable segments) and writable `kv_rw` has active decode requests
/// covering its entire tail (`NoStarveWriteArena` forbids bounding `kv_rw` below `running_reach`),
/// `reclaim_gpu` MUST:
/// 1. harvest any empty tail strictly above `running_reach` first (`freed_bytes > 0`, `exhausted = false`),
/// 2. on the follow-up reclaim with zero empty tail left above `running_reach`, issue zero
///    `Message::Bound` to `kv_rw` and immediately report `ReportReclaimed { gpu, exhausted: true }`
///    (without spinning `exhausted = false`), while
/// 3. still reporting `exhausted = false` when retained `kv_ro` holds a releasable pinned segment
///    (`table.len() > 1`), and running Stage 2 yielding bounds for `reclaim_own`.
#[test]
fn reclaim_reports_exhausted_when_ro_at_floor_and_rw_pinned_but_not_when_ro_releasable() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

        use storage::runtime::{self, Class, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::executor::tests::GROUP;
        use crate::process::topology::binding::{Room, Target, WeightBinding};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::{CacheSegment, CacheTable};

        const SEG_UNITS: u32 = 16;
        const UNIT_BYTES: u64 = 4096;

        let open_dual = |rw_segs: u32, ro_segs: u32| -> Open {
            let make_segs = |n: u32| {
                (0..n)
                    .map(|ord| {
                        (
                            storage::Segment {
                                epoch: 1,
                                ordinal: ord,
                            },
                            ord * SEG_UNITS,
                            SEG_UNITS,
                        )
                    })
                    .collect()
            };
            let rw_units = rw_segs * SEG_UNITS;
            let ro_units = ro_segs * SEG_UNITS;
            let class = |units| Class {
                units,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            };
            Open {
                oldest: runtime::VERSIONS.oldest(),
                newest: Some(runtime::VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    Region {
                        name: "kv rw 1".to_owned(),
                        tier: Medium::Device,
                        space: "kv rw 1".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: rw_units - 1,
                        limit: rw_units,
                        segments: make_segs(rw_segs),
                        memory: String::new(),
                    },
                    Region {
                        name: "kv ro".to_owned(),
                        tier: Medium::Device,
                        space: "kv ro".to_owned(),
                        unit_bytes: UNIT_BYTES,
                        part_bytes: UNIT_BYTES,
                        reserved: 1,
                        units: ro_units - 1,
                        limit: ro_units,
                        segments: make_segs(ro_segs),
                        memory: String::new(),
                    },
                    Region {
                        name: "slots 1".to_owned(),
                        tier: Medium::Device,
                        space: "slots 1".to_owned(),
                        unit_bytes: 256,
                        part_bytes: 256,
                        reserved: 1,
                        units: 4,
                        limit: 5,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![class(1), class(0)],
                trajectory: 1,
                groups: vec![runtime::Group {
                    id: GROUP,
                    memory: "memory".to_owned(),
                    slots: 1,
                    regions: vec![vec![0, 1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![GROUP]],
            }
        };

        // What the epoch's own pass (`reclaim_own`, a case run with `own`) returned.
        let own_result = Mutex::new(None);

        // Helper that runs one reclaim pass against a mock peer + scheduler and returns
        // `(reported_exhausted_flags, rw_bound_kepts, ro_bound_calls, final_rw_segs)`. The mock
        // scheduler answers every reclaim bound as the scheduler does when no release the bound
        // issued can move its region: at once, held, with the running requests that keep it.
        let run_case = |rw_segs: u32,
                        ro_segs: u32,
                        rw_running_reach: u32,
                        rw_reach: u32,
                        ro_running_reach: u32,
                        ro_held_requests: usize,
                        request_segs: u32,
                        own: bool| {
            let server = StorageServer::start();
            let head = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("connect head");
            let _pairs = head.open(open_dual(rw_segs, ro_segs)).expect("open dual");
            let (_, opened) = head.session().expect("session");
            let rw_num = opened.regions[0].0;
            let _ro_num = opened.regions[1].0;
            let config = testkit::serving::launch().engine_config;
            let gpu = [0xA7_u8; 16];

            let rw_owned = Arc::new(AtomicU32::new(rw_segs));
            let ro_owned = Arc::new(AtomicU32::new(ro_segs));
            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let reported = Arc::new(Mutex::new(Vec::<bool>::new()));
            let reported_bg = Arc::clone(&reported);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let reply = match &operation {
                                DataOperation::DeviceRooms { .. } => {
                                    OperatedReply::DeviceRooms(vec![(
                                        gpu,
                                        Room {
                                            quota: 1 << 30,
                                            free: 1 << 30,
                                            elsewhere: 0,
                                            quota_deficit: 0,
                                        },
                                        UNIT_BYTES,
                                    )])
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let count = if *region == rw_num {
                                        rw_owned_bg.load(Ordering::Acquire)
                                    } else {
                                        ro_owned_bg.load(Ordering::Acquire)
                                    };
                                    let segments = (0..count)
                                        .map(|ord| CacheSegment {
                                            epoch: 1,
                                            ordinal: ord,
                                            units: SEG_UNITS,
                                        })
                                        .collect();
                                    OperatedReply::Tables(vec![Some(CacheTable {
                                        segments,
                                        held: count,
                                        mapped: count,
                                    })])
                                }
                                DataOperation::ReleaseSegments { region, from, .. } => {
                                    if *region == rw_num {
                                        rw_owned_bg.fetch_min(*from, Ordering::AcqRel);
                                    } else {
                                        ro_owned_bg.fetch_min(*from, Ordering::AcqRel);
                                    }
                                    OperatedReply::Devices(Vec::new())
                                }
                                DataOperation::DualLayout { .. } => OperatedReply::DualLayout(None),
                                DataOperation::ReclaimGpuInfo { .. } => {
                                    OperatedReply::ReclaimGpuInfo(
                                        crate::storage::client::ReclaimGpuInfo::default(),
                                    )
                                }
                                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                                DataOperation::ReportReclaimed { exhausted, .. } => {
                                    lock(&reported_bg).push(*exhausted);
                                    OperatedReply::Unit
                                }
                                other => panic!("unexpected peer operation: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer {
                                    id,
                                    response: MainProcessResponse::Operated { reply },
                                })
                                .expect("deliver peer reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer request: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![GROUP], Arc::clone(&remote))],
            );

            let rw_bound_kepts = Arc::new(Mutex::new(Vec::<u32>::new()));
            let ro_bounds = Arc::new(AtomicUsize::new(0));
            let rw_bound_kepts_bg = Arc::clone(&rw_bound_kepts);
            let ro_bounds_bg = Arc::clone(&ro_bounds);
            let (tx, rx) = crossbeam_channel::unbounded::<Message>();
            let sched_thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::InspectTail(region, kept, reply) => {
                            let (reach, running_reach) = if region == rw_num {
                                (rw_reach, rw_running_reach)
                            } else {
                                let ro_reach = ro_running_reach
                                    .max(ro_segs.saturating_mul(SEG_UNITS).saturating_sub(1));
                                (ro_reach, ro_running_reach)
                            };
                            let past_running = usize::from(running_reach > kept);
                            let _ = reply.send(crate::scheduler::TailState {
                                reach,
                                running_reach,
                                past_unowned: 0,
                                past_running,
                                pending_demand: 0,
                            });
                        }
                        // Every page past the bound is a running request's own unpublished page:
                        // the pool resolves no published block there.
                        Message::TailPages(region, _, reply) => {
                            let _ = reply.send(no_tail_blocks(region));
                        }
                        Message::Bound(region, kept, deadline, _, reply) => {
                            assert_eq!(deadline, None, "a reclaim bound carries no deadline");
                            if region == rw_num {
                                lock(&rw_bound_kepts_bg).push(kept);
                                // Empty/unpinned-tail bound strictly above `running_reach` succeeds
                                // immediately.
                                if kept > rw_running_reach {
                                    let _ = reply.send(crate::scheduler::Bounded::Reached(kept));
                                } else {
                                    let _ = reply.send(crate::scheduler::Bounded::Held {
                                        units: rw_running_reach,
                                        reach: rw_running_reach,
                                        requests: 2,
                                        lends: 0,
                                    });
                                }
                            } else {
                                ro_bounds_bg.fetch_add(1, Ordering::AcqRel);
                                let ro_reach = ro_running_reach
                                    .max(ro_segs.saturating_mul(SEG_UNITS).saturating_sub(1));
                                let _ = reply.send(crate::scheduler::Bounded::Held {
                                    units: ro_reach,
                                    reach: ro_reach,
                                    requests: ro_held_requests,
                                    lends: 0,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            });

            let switch_host = Mutex::new(ReclaimState::default());
            let bytes = u64::from(request_segs * SEG_UNITS) * UNIT_BYTES;
            if own {
                let reclaimed = reclaim_own(
                    background,
                    std::slice::from_ref(&tx),
                    &head,
                    &binding,
                    (&switch_host, &config),
                    (gpu, bytes),
                )
                .expect("the epoch's own pass succeeds");
                *lock(&own_result) = Some(reclaimed);
            } else {
                reclaim_gpu(
                    background,
                    std::slice::from_ref(&tx),
                    &head,
                    &binding,
                    &switch_host,
                    &config,
                    (gpu, bytes),
                )
                .expect("reclaim succeeds");
            }

            drop(tx);
            sched_thread.join().expect("scheduler thread joined");
            drop(binding);
            remote.close();
            peer_thread.join().expect("peer thread joined");

            let flags = lock(&reported).clone();
            let rw_kepts = lock(&rw_bound_kepts).clone();
            (
                flags,
                rw_kepts,
                ro_bounds.load(Ordering::Acquire),
                rw_owned.load(Ordering::Acquire),
            )
        };

        // Case 1: `kv_ro` already at `from = 1` (0 releasable segments), writable `kv_rw` has 4
        // segments with active decode pinning up to the top segment (`running_reach = 63`, 0 empty
        // tail above `running_reach`). MUST issue 0 `Message::Bound` to `kv_rw` and immediately
        // report `exhausted = true` without any Pass 2 bound.
        let (flags1, rw_k1, ro_b1, rw_rem1) =
            run_case(4, 1, 4 * SEG_UNITS - 1, 4 * SEG_UNITS - 1, 0, 2, 2, false);
        assert_eq!(flags1, vec![true], "must report exhausted=true immediately");
        assert!(
            rw_k1.is_empty(),
            "must never bound writable kv_rw below running_reach"
        );
        assert_eq!(ro_b1, 0, "kv_ro at floor has no releasable tail");
        assert_eq!(rw_rem1, 4);

        // Case 2a: `kv_ro` at `from = 1`, writable `kv_rw` has 4 segments with `running_reach = 30`
        // (strictly below segment 2's addressable start `31 = 2 * SEG_UNITS - reserved`), leaving 2
        // empty tail segments above `running_reach`. Fast harvest releases both (`rw_rem == 2`) and
        // reports `exhausted = false`.
        let (flags2a, rw_k2a, ro_b2a, rw_rem2a) =
            run_case(4, 1, 2 * SEG_UNITS - 2, 2 * SEG_UNITS - 2, 0, 2, 2, false);
        assert_eq!(
            flags2a,
            vec![false],
            "empty tail release strictly above running_reach must report exhausted=false"
        );
        assert_eq!(
            rw_k2a.len(),
            1,
            "bound strictly above running_reach on kv_rw is allowed"
        );
        assert_eq!(ro_b2a, 0);
        assert_eq!(
            rw_rem2a, 2,
            "2 empty tail segments must be released from kv_rw"
        );

        // Case 2b: `kv_ro` at `from = 1`, writable `kv_rw` has 4 segments and `running_reach = 31`
        // (landing right on segment 2's addressable start `kept = 31`), leaving segment 3 (addressable
        // `[47..63)`) empty strictly above `running_reach`. Step 1a (`empty_tail`) must still harvest
        // segment 3 (`rw_rem == 3`) and report `exhausted = false`.
        let (flags2b, rw_k2b, ro_b2b, rw_rem2b) =
            run_case(4, 1, 2 * SEG_UNITS - 1, 2 * SEG_UNITS - 1, 0, 2, 2, false);
        assert_eq!(
            flags2b,
            vec![false],
            "boundary-aligned running_reach with an empty segment above must report exhausted=false"
        );
        assert_eq!(
            rw_k2b.len(),
            1,
            "Step 1a empty_tail bound strictly above boundary running_reach is allowed"
        );
        assert_eq!(ro_b2b, 0);
        assert_eq!(
            rw_rem2b, 3,
            "segment 3 strictly above boundary running_reach must be released from kv_rw"
        );

        // Case 3: `kv_ro` STILL has 2 segments (`from = 2`, 1 releasable segment) pinned by running
        // requests (`ro_running_reach = 31`), and `kv_rw` is also pinned. `Event::Reclaim`
        // (`own = false`) leaves running requests untouched (never bounding `kv_rw` or preempting
        // `kv_ro`) and MUST report `exhausted = true` because zero bytes were freed and nothing in
        // this engine can release more without yielding running requests; reporting `exhausted =
        // false` would cause `StorageServer`'s `ReclaimCoordinator` to re-issue `Event::Reclaim`
        // in an infinite tight spin loop. Case 6 verifies `reclaim_own` Stage 2 yielding bounds.
        let (flags3, rw_k3, ro_b3, _) = run_case(
            4,
            2,
            4 * SEG_UNITS - 1,
            4 * SEG_UNITS - 1,
            2 * SEG_UNITS - 1,
            2,
            2,
            false,
        );
        assert_eq!(
            flags3,
            vec![true],
            "Event::Reclaim with kv_ro pinned by running requests and zero progress must report exhausted=true"
        );
        assert!(
            rw_k3.is_empty(),
            "must never bound kv_rw while kv_ro still has releasable segments"
        );
        assert_eq!(
            ro_b3, 0,
            "Event::Reclaim leaves pinned kv_ro requests untouched; Case 6 tests reclaim_own Stage 2"
        );

        // Case 4 (W3/W5/W8 DEP4 regression): retained `kv_ro` still has pinned segments (`ro_segs = 2`,
        // `ro_running_reach = 31` — zero unpinned tail left in `kv_ro`), while writable `kv_rw` holds
        // a large idle tail strictly above `rw_running_reach` (`rw_segs = 10`, `rw_running_reach = 30`,
        // leaving 8 empty segments above `running_reach`). Stage 1 MUST immediately harvest the
        // requested 2 idle `kv_rw` segments strictly above `running_reach` (`rw_rem == 8`,
        // `flags == [false]`) without starving `kv_rw` and without stalling 30s on pinned `kv_ro`.
        let (flags4, rw_k4, ro_b4, rw_rem4) = run_case(
            10,
            2,
            2 * SEG_UNITS - 2,
            2 * SEG_UNITS - 2,
            2 * SEG_UNITS - 1,
            2,
            2,
            false,
        );
        assert_eq!(
            flags4,
            vec![false],
            "idle kv_rw tail harvest must report progress (exhausted=false)"
        );
        assert_eq!(
            rw_k4.len(),
            1,
            "Stage 1 must bound idle kv_rw tail strictly above running_reach once kv_ro has no unpinned tail"
        );
        assert_eq!(
            ro_b4, 0,
            "Stage 2 must not stall waiting on pinned kv_ro once Stage 1 kv_rw harvest met the target"
        );
        assert_eq!(
            rw_rem4, 8,
            "exactly the 2 requested idle kv_rw tail segments must be released without touching active decode"
        );

        // Case 5 (`!candidate.retained && past_running > 0` `unpinned_tail` + boundary headroom):
        // retained `kv_ro` is pinned (`ro_segs = 2, ro_running_reach = 31`), while `kv_rw` has 6
        // segments with `rw_running_reach = 31` (exact segment-2 boundary) and unheld tail pages up to
        // `rw_reach = 95` (so Step 1a `empty_tail` finds nothing). Asking for 5 segments forces
        // `kept = 15 < 31` (`past_running > 0`), so Step 1b `unpinned_tail` must harvest `[3..6)`
        // with `unpinned_kept = 47 > 31` while preserving segment 2 as boundary headroom
        // (`NoStarveWriteArena`: `rw_rem == 3`, NOT `2`).
        let (flags5, rw_k5, _ro_b5, rw_rem5) = run_case(
            6,
            2,
            2 * SEG_UNITS - 1,
            6 * SEG_UNITS - 1,
            2 * SEG_UNITS - 1,
            2,
            5,
            false,
        );
        assert_eq!(
            flags5,
            vec![false],
            "unpinned kv_rw tail harvest above boundary running_reach must report progress"
        );
        assert_eq!(
            rw_k5,
            vec![3 * SEG_UNITS - 1],
            "unpinned_tail bound must preserve one headroom segment strictly above boundary running_reach"
        );
        assert_eq!(
            rw_rem5, 3,
            "segments [3..6) must be harvested via past_running > 0 unpinned_tail while segment 2 stays intact"
        );

        // Case 6: case 3's tails, given back for the epoch's own generation (`reclaim_own`). Running
        // requests pin the only releasable `kv_ro` segment, so the pass makes them give way as a
        // Storage Server demand's pass does (a yielding bound on `kv_ro`, never on `kv_rw`), reports
        // nothing to the Storage Server, which asked for nothing, and, as these requests never let
        // the tail go, ends exhausted, which the generation refuses with as its shortfall.
        let (flags6, rw_k6, ro_b6, rw_rem6) = run_case(
            4,
            2,
            4 * SEG_UNITS - 1,
            4 * SEG_UNITS - 1,
            2 * SEG_UNITS - 1,
            2,
            2,
            true,
        );
        assert_eq!(*lock(&own_result), Some(Reclaimed::Exhausted));
        assert!(
            flags6.is_empty(),
            "the own pass reports nothing to the Storage Server"
        );
        assert!(
            rw_k6.is_empty(),
            "no kv_rw bound below its running requests"
        );
        assert!(
            ro_b6 >= 1,
            "the running requests of kv_ro are asked to give way"
        );
        assert_eq!(rw_rem6, 4);

        // Case 7 (regression for `#749` under M2's `reclaim_own` / `Event::Reclaim` split):
        // (7a) For `reclaim_own` (`own = true`, which has Stage 2), retained `kv_ro` held with
        // `requests == 0` (not waitable in Stage 2) MUST decrement `retained_releasable`, probe
        // `kv_ro` once without spinning Stage 2, leave `kv_rw` unbound, and end `Exhausted`.
        let (flags7a, rw_k7a, ro_b7a, rw_rem7a) =
            run_case(4, 2, 4 * SEG_UNITS - 1, 4 * SEG_UNITS - 1, 0, 0, 2, true);
        assert_eq!(
            *lock(&own_result),
            Some(Reclaimed::Exhausted),
            "un-waitable retained kv_ro with pinned kv_rw must end Exhausted in reclaim_own"
        );
        assert!(flags7a.is_empty());
        assert!(
            rw_k7a.is_empty(),
            "must never bound writable kv_rw below running_reach"
        );
        assert_eq!(
            ro_b7a, 1,
            "Stage 1 probes kv_ro once and does not spin Stage 2"
        );
        assert_eq!(rw_rem7a, 4);

        // (7b) For `Event::Reclaim` (`own = false`), retained `kv_ro` held past the bound with
        // `requests == 0` and `lends == 0` (non-waitable external pin, e.g. cross-epoch drain lend
        // or remote borrow while `running = 0, waiting = 0`) MUST report `exhausted = true` so
        // `StorageServer` does not spin `Event::Reclaim` at 100% CPU and can advance to Transfer
        // Server context release (`arm_transfer_context_release_if_overrun_unreclaimable`).
        // Active same-epoch P/D standing lends (`lends > 0`) are awaited event-driven in Stage 2.
        let (flags7b, rw_k7b, ro_b7b, rw_rem7b) =
            run_case(4, 2, 4 * SEG_UNITS - 1, 4 * SEG_UNITS - 1, 0, 0, 2, false);
        assert_eq!(
            flags7b,
            vec![true],
            "Event::Reclaim with non-waitable external pin (requests == 0, lends == 0, reach > kept) must report exhausted=true"
        );
        assert!(rw_k7b.is_empty());
        assert_eq!(ro_b7b, 1);
        assert_eq!(rw_rem7b, 4);

        // (7c) For `Event::Reclaim` (`own = false`), if `kv_ro` passes `InspectTail` with
        // `running_reach == 0` but `Bound` reports running holders (`requests > 0`), Stage 1 MUST
        // decrement `retained_releasable` (since `!allows_wait`) so `kv_rw` does not keep
        // `releasable_later = true` and spin `exhausted = false`.
        let (flags7c, rw_k7c, ro_b7c, rw_rem7c) =
            run_case(4, 2, 4 * SEG_UNITS - 1, 4 * SEG_UNITS - 1, 0, 2, 2, false);
        assert_eq!(
            flags7c,
            vec![true],
            "Event::Reclaim with kv_ro held by running requests at Bound must report exhausted=true"
        );
        assert!(rw_k7c.is_empty());
        assert_eq!(ro_b7c, 1);
        assert_eq!(rw_rem7c, 4);
    });
}

/// Regression: if one Stage-2 candidate's scheduler disconnects mid-`Select` (`None =>` error),
/// RAII guards MUST unregister the `ReclaimState::cancel_waiters` entry AND send
/// `Message::LiftBound` to every remaining bound sibling candidate so no scheduler is left pinned
/// and no cancel waiter leaks.
#[test]
fn stage2_select_error_lifts_remaining_bound_siblings_and_unregisters_cancel_waiter() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Room, Target, WeightBinding};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::{CacheSegment, CacheTable};

        const SEG_UNITS: u32 = 16;
        const UNIT_BYTES: u64 = 4096;
        const G0: GroupId = GroupId(0);
        const G1: GroupId = GroupId(1);
        let gpu = [0x6B_u8; 16];
        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("connect head");

        let make_region = |name: &str| Region {
            name: name.to_owned(),
            tier: Medium::Device,
            space: name.to_owned(),
            unit_bytes: UNIT_BYTES,
            part_bytes: UNIT_BYTES,
            reserved: 1,
            units: 2 * SEG_UNITS - 1,
            limit: 2 * SEG_UNITS,
            segments: (0..2)
                .map(|ord| {
                    (
                        storage::Segment {
                            epoch: 1,
                            ordinal: ord,
                        },
                        ord * SEG_UNITS,
                        SEG_UNITS,
                    )
                })
                .collect(),
            memory: String::new(),
        };
        let class = |units| Class {
            units,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        };
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                make_region("kv-sched-0"),
                make_region("kv-sched-1"),
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![class(1), class(0)],
            trajectory: 1,
            groups: vec![
                runtime::Group {
                    id: G0,
                    memory: "memory-0".to_owned(),
                    slots: 2,
                    regions: vec![vec![0], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                },
                runtime::Group {
                    id: G1,
                    memory: "memory-1".to_owned(),
                    slots: 2,
                    regions: vec![vec![1], Vec::new()],
                    receives: Vec::new(),
                    parts: Vec::new(),
                },
            ],
            schedulers: vec![vec![G0], vec![G1]],
        };
        let _pairs = head.open(open).expect("open 2-scheduler session");
        let (_, opened) = head.session().expect("session");
        let reg0 = opened.regions[0].0;

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = match &operation {
                            DataOperation::DeviceRooms { .. } => {
                                OperatedReply::DeviceRooms(vec![(
                                    gpu,
                                    Room {
                                        quota: 1 << 30,
                                        free: 1 << 30,
                                        elsewhere: 0,
                                        quota_deficit: 0,
                                    },
                                    UNIT_BYTES,
                                )])
                            }
                            DataOperation::SegmentTables { .. } => {
                                let segments = (0..2)
                                    .map(|ord| CacheSegment {
                                        epoch: 1,
                                        ordinal: ord,
                                        units: SEG_UNITS,
                                    })
                                    .collect();
                                OperatedReply::Tables(vec![Some(CacheTable {
                                    segments,
                                    held: 2,
                                    mapped: 2,
                                })])
                            }
                            DataOperation::DualLayout { .. } => OperatedReply::DualLayout(None),
                            DataOperation::ReclaimGpuInfo { .. } => OperatedReply::ReclaimGpuInfo(
                                crate::storage::client::ReclaimGpuInfo::default(),
                            ),
                            DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                            DataOperation::ReportReclaimed { .. } => OperatedReply::Unit,
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .expect("deliver peer reply");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = testkit::serving::launch().engine_config;
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0, G1], Arc::clone(&remote))],
        );

        let (tx0, rx0) = crossbeam_channel::unbounded::<Message>();
        let (tx1, rx1) = crossbeam_channel::unbounded::<Message>();
        let (s0_bound_tx, s0_bound_rx) = crossbeam_channel::bounded(1);

        // Scheduler 0 reports its tail pinned in Stage 1 (`past_running > 0`, so Stage 1 issues zero
        // `Message::Bound`), holds its Stage-2 `Message::Bound` reply open, and waits for RAII
        // `Message::LiftBound(Some(reg0))` once Scheduler 1 disconnects mid-`Select`.
        let s0 = std::thread::spawn(move || {
            let mut held_reply = None;
            let mut saw_lift = false;
            while let Ok(msg) = rx0.recv() {
                match msg {
                    Message::InspectTail(_, kept, reply) => {
                        let reach = 2 * SEG_UNITS - 1;
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach: reach,
                            past_unowned: 0,
                            past_running: usize::from(reach > kept),
                            pending_demand: 0,
                        });
                    }
                    Message::TailPages(region, _, reply) => {
                        let _ = reply.send(no_tail_blocks(region));
                    }
                    Message::Bound(_, _, _, _, reply) => {
                        held_reply = Some(reply);
                        let _ = s0_bound_tx.send(());
                    }
                    Message::LiftBound(Some(region)) if region == reg0 => {
                        saw_lift = true;
                        break;
                    }
                    _ => {}
                }
            }
            drop(held_reply);
            saw_lift
        });

        // Scheduler 1 also enters Stage 2 directly, waits until Scheduler 0 has received its Stage-2
        // `Message::Bound`, and drops its reply channel to force `Select`'s `None => Err(stopped(1))`.
        let s1 = std::thread::spawn(move || {
            while let Ok(msg) = rx1.recv() {
                match msg {
                    Message::InspectTail(_, kept, reply) => {
                        let reach = 2 * SEG_UNITS - 1;
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach: reach,
                            past_unowned: 0,
                            past_running: usize::from(reach > kept),
                            pending_demand: 0,
                        });
                    }
                    Message::TailPages(region, _, reply) => {
                        let _ = reply.send(no_tail_blocks(region));
                    }
                    Message::Bound(_, _, _, _, reply) => {
                        let _ = s0_bound_rx.recv();
                        drop(reply);
                        break;
                    }
                    _ => {}
                }
            }
        });

        let switch_host = Mutex::new(ReclaimState::default());
        let result = reclaim_own(
            background,
            &[tx0.clone(), tx1.clone()],
            &head,
            &binding,
            (&switch_host, &config),
            // Both regions are required. Each has one releasable segment above its floor.
            (gpu, u64::from(2 * SEG_UNITS) * UNIT_BYTES),
        );
        let err = result.expect_err("disconnected Stage-2 scheduler must error");
        assert!(
            format!("{err:#}").contains("scheduler 1"),
            "expected Stage-2 scheduler 1 disconnect error, got: {err:#}"
        );

        drop(tx0);
        drop(tx1);
        assert!(
            s0.join().unwrap(),
            "RAII BoundWaiters must send Message::LiftBound to surviving sibling"
        );
        s1.join().unwrap();
        assert_eq!(
            lock(&switch_host).cancel_waiter_count(),
            0,
            "RAII CancelRegistration must unregister cancel_waiter on Stage-2 error"
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
    });
}
/// `unshared_tail_start` and `tail_plan` operate strictly on the contiguous unshared suffix
/// past the last shared segment so reclaim never tries to bound/evict shared prefix segments
/// when `needed_bytes` exceeds the unshared suffix, and accurately reports no releasable tail
/// when the trailing segment is shared.
#[test]
fn unshared_tail_start_and_tail_plan_bound_contiguous_unshared_suffix() {
    let seg = |ordinal: u32| storage::Segment { epoch: 1, ordinal };
    let seg_units = 16u32;
    let reserved = 1u32;
    let unit_bytes = 1u64 << 20;
    let seg_bytes = u64::from(seg_units) * unit_bytes;
    let table: Vec<(storage::Segment, u32, u32)> = (0..12u32)
        .map(|ord| (seg(ord), ord * seg_units, seg_units))
        .collect();

    // Shared prefix `[0..4]`, unshared tail `[4..12]` (8 segments).
    let shared: BTreeSet<storage::Segment> = (0..4).map(seg).collect();
    assert_eq!(unshared_tail_start(&table, &shared), 4);

    // Asking for 3 segments plans from segment 9 (`9..12`).
    assert_eq!(
        tail_plan(&table, &shared, reserved, unit_bytes, 3 * seg_bytes),
        Some((9, 9 * seg_units - reserved))
    );

    // Asking for MORE than the 8 unshared tail segments MUST clamp at `first = 4` (the unshared
    // suffix boundary), never falling back to segment 1 inside the shared prefix `[0..4]`.
    assert_eq!(
        tail_plan(&table, &shared, reserved, unit_bytes, 20 * seg_bytes),
        Some((4, 4 * seg_units - reserved))
    );

    // When the tail segment (`11`) itself is shared, no contiguous unshared suffix exists.
    let tail_shared = BTreeSet::from([seg(11)]);
    assert_eq!(unshared_tail_start(&table, &tail_shared), table.len());
    assert_eq!(
        tail_plan(&table, &tail_shared, reserved, unit_bytes, seg_bytes),
        None
    );
}

/// When `kv_rw` is at its 1-segment floor and `kv_ro` holds a shared prefix `[0..3]` followed by
/// an unshared tail `[3..6]` with running requests pinned ONLY inside the shared prefix `[0..3]`,
/// `reclaim_gpu` harvests the unshared `kv_ro` tail immediately without stalling on
/// the shared prefix and reports `exhausted = false`.
#[test]
fn reclaim_harvests_unshared_ro_tail_when_rw_at_floor_and_prefix_pinned() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeMap;

        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Room, Target, WeightBinding};
        use crate::storage::pool::info::{CacheSegment, CacheTable};

        const SEG_UNITS: u32 = 16;
        const UNIT_BYTES: u64 = 4096;
        const SEG_BYTES: u64 = SEG_UNITS as u64 * UNIT_BYTES;
        const G0: GroupId = GroupId(0);

        let server = StorageServer::start();
        let gpu = [0x61; 16];
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();

        let ro_segments: Vec<(storage::Segment, u32, u32)> = (0..6u32)
            .map(|ordinal| {
                (
                    storage::Segment { epoch: 1, ordinal },
                    ordinal * SEG_UNITS,
                    SEG_UNITS,
                )
            })
            .collect();
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv-rw".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 1,
                    units: 6 * SEG_UNITS - 1,
                    limit: 6 * SEG_UNITS,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv-ro".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 1,
                    units: 6 * SEG_UNITS - 1,
                    limit: 6 * SEG_UNITS,
                    segments: ro_segments,
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G0,
                memory: "memory-0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let mut pairs = head.open(open).unwrap();
        let mut pair = pairs.remove(0);
        let (_, opened) = head.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;

        // Peer owns `gpu`, reports `kv_rw` at its 1-segment floor, reports `kv_ro` segments `0..3` as
        // shared and `3..6` as unshared, and records both `ReleaseSegments` and `ReportReclaimed`.
        let shared_prefix: BTreeSet<storage::Segment> = (0..3u32)
            .map(|ordinal| storage::Segment { epoch: 1, ordinal })
            .collect();
        let reported = Arc::new(Mutex::new(Vec::<([u8; 16], bool)>::new()));
        let released_from = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));
        let reported_bg = Arc::clone(&reported);
        let released_bg = Arc::clone(&released_from);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = match &operation {
                            DataOperation::DeviceRooms { .. } => {
                                OperatedReply::DeviceRooms(vec![(
                                    gpu,
                                    Room {
                                        quota: 0,
                                        quota_deficit: 0,
                                        free: 0,
                                        elsewhere: 0,
                                    },
                                    UNIT_BYTES,
                                )])
                            }
                            DataOperation::ReclaimGpuInfo { .. } => {
                                OperatedReply::ReclaimGpuInfo(ReclaimGpuInfo {
                                    host_link_bytes_per_second: None,
                                    shared_cache_segments: shared_prefix.clone(),
                                    has_other_epoch: true,
                                })
                            }
                            DataOperation::DualLayout { .. } => OperatedReply::DualLayout(None),
                            DataOperation::SegmentTables { region, .. } if *region == rw_num => {
                                OperatedReply::Tables(vec![Some(CacheTable {
                                    segments: vec![CacheSegment {
                                        epoch: 1,
                                        ordinal: 0,
                                        units: SEG_UNITS,
                                    }],
                                    held: 1,
                                    mapped: 1,
                                })])
                            }
                            DataOperation::SegmentTables { .. } => {
                                let segments = (0..6u32)
                                    .map(|ordinal| CacheSegment {
                                        epoch: 1,
                                        ordinal,
                                        units: SEG_UNITS,
                                    })
                                    .collect();
                                OperatedReply::Tables(vec![Some(CacheTable {
                                    segments,
                                    held: 6,
                                    mapped: 6,
                                })])
                            }
                            DataOperation::ReleaseSegments { region, from, .. } => {
                                released_bg.lock().unwrap().push((*region, *from));
                                OperatedReply::Devices(vec![0])
                            }
                            DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                            DataOperation::ReportReclaimed { gpu: g, exhausted } => {
                                reported_bg.lock().unwrap().push((*g, *exhausted));
                                OperatedReply::Unit
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .expect("deliver peer reply");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = testkit::serving::launch().engine_config;
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&remote))],
        );
        binding.record_peer_gpu(1, gpu);

        // Running requests sit strictly inside shared prefix `[0..3)` (`running_reach = 2 * SEG_UNITS`).
        // Because `tail_plan` clamps at `first = 3` (`kept = 3 * SEG_UNITS - 1`), `past_running == 0`
        // and the unshared `kv_ro` tail `[3..6)` harvests immediately.
        let (sched_tx, sched_rx) = crossbeam_channel::unbounded();
        let sched_thread = std::thread::spawn(move || {
            use storage::Interest;
            use storage::runtime::{Completion, Request, RequestId};

            let mut seq = 0_u64;
            while let Ok(msg) = sched_rx.recv() {
                match msg {
                    Message::InspectTail(region, kept, reply) => {
                        assert_eq!(region, ro_num);
                        let reach = 2 * SEG_UNITS;
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach: reach,
                            past_unowned: 0,
                            past_running: usize::from(reach > kept),
                            pending_demand: 0,
                        });
                    }
                    Message::Bound(region, kept, _, _, reply) => {
                        assert_eq!(region, ro_num);
                        seq += 1;
                        let id = RequestId(seq);
                        let mut buf = Vec::new();
                        Request::SetTarget {
                            arena: u32::from(region),
                            bytes: u64::from(kept) * UNIT_BYTES,
                        }
                        .encode(id, &mut buf);
                        assert!(pair.submit(&buf).unwrap());
                        let deadline = Instant::now() + LONG;
                        let mut record = Vec::new();
                        loop {
                            let seen = pair.signals();
                            if pair.next_completion(&mut record).unwrap() {
                                let (got_id, completion) = Completion::decode(&record).unwrap();
                                if got_id == id {
                                    assert_eq!(
                                        completion,
                                        Completion::Resized {
                                            bytes: u64::from(kept) * UNIT_BYTES,
                                        }
                                    );
                                    break;
                                }
                                continue;
                            }
                            let remaining = deadline.saturating_duration_since(Instant::now());
                            assert!(pair.wait(Interest::RECORDS, seen, Some(remaining)).unwrap());
                        }
                        let _ = reply.send(Bounded::Reached(kept));
                    }
                    _ => {}
                }
            }
        });

        let switch_host = Mutex::new(ReclaimState::default());
        // Request 10 segments (> all 3 unshared tail segments): must reclaim `[3..6)` without
        // stalling on the pinned shared prefix `[0..3)` or falsely reporting `exhausted = true`.
        reclaim_gpu(
            background,
            std::slice::from_ref(&sched_tx),
            &head,
            &binding,
            &switch_host,
            &testkit::serving::launch().engine_config,
            (gpu, 10 * SEG_BYTES),
        )
        .unwrap();

        drop(sched_tx);
        sched_thread.join().unwrap();
        assert_eq!(*released_from.lock().unwrap(), vec![(ro_num, 3)]);
        assert_eq!(*reported.lock().unwrap(), vec![(gpu, false)]);
        assert_eq!(
            head.server_segments("kv-ro")
                .unwrap()
                .into_iter()
                .map(|(seg, _, _)| seg)
                .collect::<Vec<_>>(),
            (0..3u32)
                .map(|ordinal| storage::Segment { epoch: 1, ordinal })
                .collect::<Vec<_>>(),
            "shared prefix [0..3) must remain intact on StorageServer after harvesting unshared tail"
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
    })
}

/// `build_switch_host_plans` skips planning when `host_tier = true`, when `prefix_caching = false`,
/// or when `tail == 0`; otherwise plans, in canonical `host kv <class> <short>` regions whose
/// address range is the whole host budget it is given, a reservation of exactly the tail's units,
/// across successive reclaim waves; `budget_limit` bounds every region's growth by what the budget
/// leaves past the other regions.
#[test]
fn build_switch_host_plans_sizes_exact_unheld_tail_and_respects_budget_and_host_tier() {
    use storage::runtime::{Class, Group, GroupId, Open};

    use super::host::{budget_limit, build_switch_host_plans};
    use super::state::AttachedHost;

    let open = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: Vec::new(),
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [1; 32],
            encoding: [2; 32],
            context: Some(storage::runtime::Context::Appended { positions: 16 }),
            pages: vec![(4096, 4096)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "host0/0,host0/1".to_owned(),
            slots: 0,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    // Permanent `host_tier = true` never attaches temporary switch host regions.
    let mut cfg = testkit::serving::launch().engine_config;
    cfg.parallel.worker_groups.clear();
    cfg.kv_cache.host_tier = true;
    cfg.kv_cache.prefix_caching = true;
    assert!(
        build_switch_host_plans(
            &cfg,
            &switch_cache(tensor::DType::BF16, 1),
            &open,
            &[4],
            &[],
            1 << 30
        )
        .is_empty()
    );

    // `prefix_caching = false` never attaches temporary switch host regions.
    cfg.kv_cache.host_tier = false;
    cfg.kv_cache.prefix_caching = false;
    assert!(
        build_switch_host_plans(
            &cfg,
            &switch_cache(tensor::DType::BF16, 1),
            &open,
            &[4],
            &[],
            1 << 30
        )
        .is_empty()
    );

    // `tail == 0` attaches nothing.
    cfg.kv_cache.prefix_caching = true;
    assert!(
        build_switch_host_plans(
            &cfg,
            &switch_cache(tensor::DType::BF16, 1),
            &open,
            &[0],
            &[],
            1 << 30
        )
        .is_empty()
    );

    // A region's address range is the whole budget in its units, reserved when it is first
    // attached, whatever the first tail; the attachment grows nothing, and the plan states the
    // units the tail reserves. Tensor parallel width = 2 ranks (`unit_bytes = 2 * 4096 = 8192`),
    // budget 1 GiB.
    let first = build_switch_host_plans(
        &cfg,
        &switch_cache(tensor::DType::BF16, 1),
        &open,
        &[3],
        &[],
        1 << 30,
    );
    assert_eq!(first[0].attachment.region.units, 0);
    assert_eq!(first[0].units, 3);
    assert_eq!(first[0].attachment.region.limit, (1 << 30) / 8192);

    // Budget = 5 units (40960 bytes); tail = 3 -> a reservation of 3 units in a region whose
    // address range is the 5 units the budget holds, canonical name `host kv 0 <16-hex>`.
    let plans = build_switch_host_plans(
        &cfg,
        &switch_cache(tensor::DType::BF16, 1),
        &open,
        &[3],
        &[],
        5 * 8192,
    );
    assert_eq!(plans.len(), 1);
    let plan = &plans[0];
    assert_eq!(plan.class, 0);
    assert!(plan.is_new);
    assert!(plan.attachment.region.name.starts_with("host kv 0 "));
    assert_eq!(plan.attachment.region.name.len(), "host kv 0 ".len() + 16);
    assert_eq!(plan.attachment.region.part_bytes, 4096);
    assert_eq!(plan.attachment.region.unit_bytes, 8192);
    assert_eq!(plan.units, 3);
    assert_eq!(plan.attachment.region.limit, 5);

    // A later wave of the attached region reserves its own tail in the same address range.
    let existing = vec![AttachedHost {
        class: 0,
        name: plan.attachment.region.name.clone(),
        region_number: 7,
        active_units: 3,
        limit_units: 5,
        unit_bytes: 8192,
    }];
    let wave2 = build_switch_host_plans(
        &cfg,
        &switch_cache(tensor::DType::BF16, 1),
        &open,
        &[2],
        &existing,
        5 * 8192,
    );
    assert_eq!(wave2.len(), 1);
    assert!(!wave2[0].is_new);
    assert_eq!(wave2[0].units, 2);
    assert_eq!(wave2[0].attachment.region.limit, 5);
    assert_eq!(wave2[0].attachment.region.name, plan.attachment.region.name);

    // The budget bounds every switch-time region together: a region may grow to what the budget
    // leaves past the other classes' active units, its own active units counted in its limit.
    assert_eq!(budget_limit(5 * 8192, &existing, 0, 8192), 5);
    assert_eq!(budget_limit(5 * 8192, &existing, 1, 8192), 2);
    assert_eq!(budget_limit(0, &existing, 1, 8192), 0);
}

/// Multi-host regression for P0-2 (sub-defects 1 & 2):
/// 1. `build_switch_host_plans` MUST order each group's `(host, part)` host-part descriptors by
///    `ranks::member_order(wg)` (matching `ranks::layout::text_layout`), NOT raw `wg.ranks` order,
///    when `blocks["model"].ranks` is a non-identity permutation.
/// 2. `compute_temporary_host_table_parts` MUST resolve each rank's copy bit using its real host
///    name (`rank.host`, e.g., `"node-b"`) rather than splitting the group-wide `placement.memory`
///    string (`"node-a/0,...,node-b/0,..."`), so every rank on BOTH `"node-a"` and `"node-b"`
///    receives a distinct `Some(bit)` and admits D2H `Store` copies in `PageTable::map` instead of
///    silently skipping all copies on peer nodes.
#[test]
fn multi_host_switch_host_plan_uses_member_order_and_peer_ranks_resolve_real_host_copy_bits() {
    use proto::config::{
        BlockConfig, RankDevice, WorkerGroupConfig, WorkerGroupId, WorkerGroupRole, WorkerRank,
    };
    use storage::runtime::{
        Class, Completion, Group, GroupId, Medium, Open, Page, Request, RequestId,
    };

    use super::host::build_switch_host_plans;
    use crate::process::topology::binding::compute_temporary_host_table_parts;
    use crate::storage::pool::tables::PageTable;

    const G0: GroupId = GroupId(0);
    const ARENA: u8 = 1;
    const TEMP_HOST: u8 = 5;

    // 2-host TP4 group with a non-identity `blocks["model"].ranks` permutation `[2, 0, 3, 1]`:
    //   member_order position 0 (part 0) -> wg.ranks[2] ("node-b", dev 0)
    //   member_order position 1 (part 1) -> wg.ranks[0] ("node-a", dev 0)
    //   member_order position 2 (part 2) -> wg.ranks[3] ("node-b", dev 1)
    //   member_order position 3 (part 3) -> wg.ranks[1] ("node-a", dev 1)
    let mut blocks = BTreeMap::new();
    let mut model_block = BlockConfig::parallel(vec![2, 0, 3, 1]);
    model_block.tensor_parallel_size = 4;
    blocks.insert("model".to_owned(), model_block);
    let mut cfg = testkit::serving::launch().engine_config;
    cfg.kv_cache.host_tier = false;
    cfg.kv_cache.prefix_caching = true;
    cfg.parallel.data_parallel_size = std::num::NonZeroUsize::new(1).unwrap();
    cfg.parallel.worker_groups = vec![WorkerGroupConfig {
        id: WorkerGroupId("g0".to_owned()),
        role: WorkerGroupRole::Model,
        copies: 1,
        ranks: vec![
            WorkerRank {
                host: "node-a".to_owned(),
                device: RankDevice::cuda(0),
            },
            WorkerRank {
                host: "node-a".to_owned(),
                device: RankDevice::cuda(1),
            },
            WorkerRank {
                host: "node-b".to_owned(),
                device: RankDevice::cuda(0),
            },
            WorkerRank {
                host: "node-b".to_owned(),
                device: RankDevice::cuda(1),
            },
        ],
        blocks,
        queue_depth: 2,
        mem_fraction_static: None,
    }];

    let open = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: Vec::new(),
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [1; 32],
            encoding: [2; 32],
            context: Some(storage::runtime::Context::Appended { positions: 16 }),
            pages: vec![(4096, 4096)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: G0,
            memory: "node-a/0,node-a/1,node-b/0,node-b/1".to_owned(),
            slots: 0,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![G0]],
    };

    let plans = build_switch_host_plans(
        &cfg,
        &switch_cache(tensor::DType::BF16, 1),
        &open,
        &[2],
        &[],
        1 << 30,
    );
    assert_eq!(plans.len(), 1);
    let attach = &plans[0].attachment;
    assert_eq!(attach.region.part_bytes, 4096);
    assert_eq!(attach.region.unit_bytes, 4 * 4096);
    assert_eq!(
        attach.parts,
        vec![(
            G0,
            vec![(
                0,
                vec![
                    ("node-b".to_owned(), 0),
                    ("node-a".to_owned(), 1),
                    ("node-b".to_owned(), 2),
                    ("node-a".to_owned(), 3),
                ],
            )],
        )],
        "group_host_parts must follow ranks::member_order(wg)"
    );

    // Sorted unique `(host, part)` order for copy part bits is:
    //   bit 0: ("node-a", 1)
    //   bit 1: ("node-a", 3)
    //   bit 2: ("node-b", 0)
    //   bit 3: ("node-b", 2)
    let entries = vec![(0u8, attach.region.name.clone(), 4096u64, TEMP_HOST)];
    let expected = [
        ("node-a", 1u32, 0u32),
        ("node-a", 3u32, 1u32),
        ("node-b", 0u32, 2u32),
        ("node-b", 2u32, 3u32),
    ];
    let store = Request::Store {
        group: G0,
        keys: vec![storage::Key([0x55; 32])],
        tier: Medium::Host,
        reservation: None,
    };
    let page = |arena, offset, bytes| Page {
        arena,
        offset,
        bytes,
    };

    for (host, part, expected_bit) in expected {
        let (table_regions, table_parts) = compute_temporary_host_table_parts(
            G0,
            host,
            part,
            std::slice::from_ref(attach),
            &entries,
        );
        assert_eq!(table_regions, vec![(TEMP_HOST, 4096)]);
        assert_eq!(
            table_parts,
            vec![(TEMP_HOST, Some(expected_bit))],
            "rank ({host}, part {part}) must resolve its exact host copy bit"
        );

        let mut tables = PageTable::new(G0, &[(ARENA, 4096)], &[1]);
        tables.attach_host_regions(&table_regions, &table_parts);
        let stored = Completion::Copy {
            group: G0,
            keys: vec![storage::Key([0x55; 32])],
            from: vec![page(u32::from(ARENA), 0, 4096)],
            to: vec![page(u32::from(TEMP_HOST), 4096, 4096)],
            encodings: None,
            parts: vec![1u64 << expected_bit],
        };
        tables
            .map(u32::MAX, RequestId(1), Some(&store), &stored)
            .unwrap();
        let (queued, bytes) = tables
            .queued_copies(u64::MAX)
            .next()
            .expect("queued D2H store");
        assert_eq!(
            bytes, 4096,
            "peer rank ({host}, part {part}) must NOT silently skip D2H copy"
        );
        assert_eq!(queued.pages.len(), 1);
    }
}

/// Multi-host regression for P0-2 (sub-defects 3 & 4):
/// 1. When head's `BufferPool` retains a larger `pool_limit` (32 units) from a previously retired
///    epoch while the current switch plan only requests `limit = 8`, `reserve_switch_host`
///    MUST write back the authoritative `effective_limit` (32) and `actual_units` into
///    `spec.region.{limit, units}` before sending `DataOperation::AttachHost` to peers so peers
///    never map an undersized memfd.
/// 2. Peer `OperatedReply::Places` returned by `DataOperation::AttachHost` MUST be registered at
///    `head` via `head.place_remote(...)` (verified both on success with a real peer endpoint and
///    by verifying an invalid empty peer endpoint is rejected by `StorageServer::place_remote`
///    and triggers clean rollback).
#[test]
fn reserve_switch_host_propagates_effective_limit_and_places_remote_peer_parts() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, Ordering};

        use storage::runtime::{self, Class, GroupId, HostAttachment, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use super::host::{build_switch_host_plans, reserve_switch_host};
        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, Place,
            ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Target, WeightBinding};

        const UNIT_BYTES: u64 = 4096;
        const G0: GroupId = GroupId(0);

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();

        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: 32,
                    limit: 32,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        32,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [1; 32],
                encoding: [2; 32],
                context: Some(storage::runtime::Context::Appended { positions: 16 }),
                pages: vec![(UNIT_BYTES, UNIT_BYTES)],
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G0,
                memory: "node-a/0,node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let _pairs = head.open(open.clone()).unwrap();

        let mut config = testkit::serving::launch().engine_config;
        config.parallel.worker_groups.clear();
        config.kv_cache.host_tier = false;
        config.kv_cache.prefix_caching = true;
        // The deployment's host KV budget, one GiB, bounds the switch-time host regions together.
        config.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);

        // Seed head's `BufferPool` with an address range larger than the one the plan asks for (the
        // budget's units) for the canonical class-0 host region, then detach it so the pool
        // preserves that larger `pool_limit` while the next switch-host plan asks for less.
        let seed_plans = build_switch_host_plans(
            &config,
            &switch_cache(tensor::DType::BF16, 1),
            &open,
            &[4],
            &[],
            1 << 30,
        );
        assert_eq!(seed_plans.len(), 1);
        let canonical_name = seed_plans[0].attachment.region.name.clone();
        let requested_limit = seed_plans[0].attachment.region.limit;
        let mut seed = seed_plans[0].attachment.clone();
        seed.region.limit = requested_limit + 7;
        let (_, _, seed_limit) = head.attach_host_with_limit(seed).unwrap();
        assert_eq!(seed_limit, requested_limit + 7);
        head.detach_host(canonical_name.clone()).unwrap();

        let seen_specs: Arc<Mutex<Vec<HostAttachment>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_specs_bg = Arc::clone(&seen_specs);
        let return_bad_endpoint = Arc::new(AtomicBool::new(false));
        let return_bad_endpoint_bg = Arc::clone(&return_bad_endpoint);
        let peer_detached = Arc::new(Mutex::new(Vec::<String>::new()));
        let peer_detached_bg = Arc::clone(&peer_detached);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = match operation {
                            DataOperation::AttachHost {
                                attachments,
                                entries,
                                rollback_names: _,
                            } => {
                                lock(&seen_specs_bg).extend(attachments);
                                let endpoint = if return_bad_endpoint_bg.load(Ordering::Acquire) {
                                    String::new()
                                } else {
                                    "127.0.0.1:19999".to_owned()
                                };
                                let places = entries
                                    .into_iter()
                                    .map(|(_, name, _, _)| {
                                        (
                                            endpoint.clone(),
                                            Place {
                                                region: name,
                                                memory: "node-b".to_owned(),
                                                part: 1,
                                                runs: Vec::new(),
                                                layout: None,
                                            },
                                        )
                                    })
                                    .collect();
                                OperatedReply::Places(places)
                            }
                            DataOperation::DetachHost { names } => {
                                lock(&peer_detached_bg).extend(names);
                                OperatedReply::Unit
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&remote))],
        );
        let (sched_tx, sched_rx) = crossbeam_channel::unbounded();
        let sched_thread = std::thread::spawn(move || {
            while let Ok(msg) = sched_rx.recv() {
                match msg {
                    Message::AttachHost(_, _, reply) | Message::DetachHost(_, reply) => {
                        let _ = reply.send(());
                    }
                    // The scheduler holds no host copy it may give up: it frees nothing.
                    Message::EvictHost(_, _, reply) => {
                        let _ = reply.send(0);
                    }
                    _ => {}
                }
            }
        });

        let gpu = [0x42; 16];
        let switch_host = Mutex::new(ReclaimState::default());
        let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
        let shared_segments = BTreeSet::new();
        let empty_shared = BTreeSet::new();
        let ctx = ReleaseContext {
            schedulers: std::slice::from_ref(&sched_tx),
            head: &head,
            binding: &binding,
            cache: Some(Arc::new(switch_cache(tensor::DType::BF16, 1))),
            switch_host: &switch_host,
            config: &config,
            gpu,
            start_lift_epoch,
            active_group: None,
            host_link_bps: Some(32 << 30),
            shared_segments: &shared_segments,
            empty_shared: &empty_shared,
        };
        // 0. The switch-time host regions take no more than the deployment's host KV budget: a
        //    deployment that states no `host_gib` keeps nothing on the host and lacks every byte of
        //    the tail (4 blocks of a 4096-byte part on each of the group's two ranks), and one whose
        //    `host_gib` is short of the tail lacks the rest. Neither attaches a region.
        let mut unbudgeted = config.clone();
        unbudgeted.kv_cache.host_gib = None;
        let unbudgeted_ctx = ReleaseContext {
            config: &unbudgeted,
            cache: ctx.cache.clone(),
            ..ctx
        };
        assert_eq!(
            reserve_switch_host(background, &unbudgeted_ctx, &[4])
                .unwrap()
                .err(),
            Some(4 * 2 * UNIT_BYTES)
        );
        let beyond = 200_000;
        assert_eq!(
            reserve_switch_host(background, &ctx, &[beyond])
                .unwrap()
                .err(),
            Some(u64::from(beyond) * 2 * UNIT_BYTES - (1 << 30))
        );
        assert!(!lock(&switch_host).has_attached_hosts());
        assert!(lock(&seen_specs).is_empty());

        // 1. First verify an invalid empty peer endpoint is genuinely submitted to
        //    `head.place_remote(...)`, rejected by real `StorageServer`, and cleanly rolled back.
        return_bad_endpoint.store(true, Ordering::Release);
        let err = reserve_switch_host(background, &ctx, &[4]).unwrap_err();
        assert!(
            err.to_string().contains("temporary host part"),
            "expected head.place_remote failure on invalid empty peer endpoint, got: {err:#}"
        );
        assert!(!lock(&switch_host).has_attached_hosts());
        assert_eq!(*lock(&peer_detached), vec![canonical_name.clone()]);

        // 2. Now return a valid peer endpoint: `spec.region.limit` sent to peer MUST be the
        //    authoritative `effective_limit` the pool preserved (not the plan's smaller one),
        //    `spec.region.units` MUST match `actual_units` (4), and `head.place_remote` MUST succeed.
        lock(&seen_specs).clear();
        return_bad_endpoint.store(false, Ordering::Release);
        let reserved = reserve_switch_host(background, &ctx, &[4])
            .expect("multi-host switch attach succeeds")
            .expect("the reservation stands");
        assert_eq!(reserved.classes(), vec![0]);
        drop(reserved);

        let specs = lock(&seen_specs).clone();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].region.name, canonical_name);
        assert_eq!(
            specs[0].region.limit, seed_limit,
            "peer AttachHost must receive the pool's authoritative limit, never the plan's"
        );
        assert_eq!(specs[0].region.units, 4);
        assert_eq!(lock(&switch_host).attached_hosts().len(), 1);
        assert_eq!(
            lock(&switch_host).attached_hosts()[0].limit_units,
            seed_limit
        );

        drop(sched_tx);
        sched_thread.join().unwrap();
        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
    })
}

/// Regression for P0-3 (`reserve_switch_host` two-class partial-failure rollback):
/// After class 0 is attached and actively serving host copies, a subsequent `reserve_switch_host`
/// attempt for class 1 that fails on peer MUST roll back ONLY class 1 (`Message::DetachHost([1])`
/// and `DataOperation::DetachHost { names: [class_1_name] }` and `head.detach_host(class_1_name)`),
/// keeping class 0 intact in `ReclaimState`, on `StorageServer`, on scheduler, and on peers.
#[test]
fn reserve_switch_host_partial_failure_rollback_preserves_earlier_live_class() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, Ordering};

        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use super::host::reserve_switch_host;
        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Target, WeightBinding};

        const UNIT_BYTES: u64 = 4096;
        const G0: GroupId = GroupId(0);

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();

        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: 32,
                    limit: 32,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        32,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [1; 32],
                    encoding: [2; 32],
                    context: Some(storage::runtime::Context::Appended { positions: 16 }),
                    pages: vec![(UNIT_BYTES, UNIT_BYTES)],
                },
                Class {
                    units: 1,
                    host: None,
                    tensors: [3; 32],
                    encoding: [4; 32],
                    context: Some(storage::runtime::Context::Appended { positions: 16 }),
                    pages: vec![(UNIT_BYTES, UNIT_BYTES)],
                },
            ],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G0,
                memory: "node-a/0,node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0], vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let _pairs = head.open(open).unwrap();

        let mut config = testkit::serving::launch().engine_config;
        config.parallel.worker_groups.clear();
        config.kv_cache.host_tier = false;
        config.kv_cache.prefix_caching = true;
        // The deployment's host KV budget, one GiB, bounds the switch-time host regions together.
        config.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);

        let fail_attach = Arc::new(AtomicBool::new(false));
        let fail_attach_bg = Arc::clone(&fail_attach);
        let return_bad_endpoint = Arc::new(AtomicBool::new(false));
        let return_bad_endpoint_bg = Arc::clone(&return_bad_endpoint);
        let peer_attached = Arc::new(Mutex::new(Vec::<String>::new()));
        let peer_detached = Arc::new(Mutex::new(Vec::<String>::new()));
        let peer_attached_bg = Arc::clone(&peer_attached);
        let peer_detached_bg = Arc::clone(&peer_detached);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::AttachHost { entries, .. } => {
                                if fail_attach_bg.load(Ordering::Acquire) {
                                    MainProcessResponse::Error {
                                    error:
                                        crate::executor::messages::MainProcessResponseError::non_fatal(
                                            "injected peer host-part attach failure",
                                        ),
                                    requests: Vec::new(),
                                    ended: 0,
                                }
                                } else {
                                    let mut places = Vec::new();
                                    for (_, name, _, _) in entries {
                                        lock(&peer_attached_bg).push(name.clone());
                                        if return_bad_endpoint_bg.load(Ordering::Acquire) {
                                            places.push((
                                                String::new(),
                                                crate::executor::messages::Place {
                                                    region: name,
                                                    memory: "node-b".to_owned(),
                                                    part: 1,
                                                    layout: None,
                                                    runs: Vec::new(),
                                                },
                                            ));
                                        }
                                    }
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Places(places),
                                    }
                                }
                            }
                            DataOperation::DetachHost { names } => {
                                lock(&peer_detached_bg).extend(names);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Unit,
                                }
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&remote))],
        );

        let sched_attached = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let sched_detached = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let sched_attached_bg = Arc::clone(&sched_attached);
        let sched_detached_bg = Arc::clone(&sched_detached);
        let (sched_tx, sched_rx) = crossbeam_channel::unbounded();
        let sched_thread = std::thread::spawn(move || {
            while let Ok(msg) = sched_rx.recv() {
                match msg {
                    Message::AttachHost(classes, _, reply) => {
                        lock(&sched_attached_bg).push(classes);
                        let _ = reply.send(());
                    }
                    Message::DetachHost(classes, reply) => {
                        lock(&sched_detached_bg).push(classes);
                        let _ = reply.send(());
                    }
                    _ => {}
                }
            }
        });

        let gpu = [0x99; 16];
        let switch_host = Mutex::new(ReclaimState::default());
        let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
        let shared_segments = BTreeSet::new();
        let empty_shared = BTreeSet::new();
        let ctx = ReleaseContext {
            schedulers: std::slice::from_ref(&sched_tx),
            head: &head,
            binding: &binding,
            cache: Some(Arc::new(switch_cache(tensor::DType::BF16, 2))),
            switch_host: &switch_host,
            config: &config,
            gpu,
            start_lift_epoch,
            active_group: None,
            host_link_bps: Some(32 << 30),
            shared_segments: &shared_segments,
            empty_shared: &empty_shared,
        };

        // Wave 1: class 0 attaches cleanly and begins serving live copies.
        reserve_switch_host(background, &ctx, &[4, 0])
            .expect("wave 1 class 0 attach succeeds")
            .expect("wave 1 class 0 reservation stands");
        let attached_after_wave1 = lock(&switch_host).attached_hosts();
        assert_eq!(attached_after_wave1.len(), 1);
        assert_eq!(attached_after_wave1[0].class, 0);
        let class0_name = attached_after_wave1[0].name.clone();
        assert!(class0_name.starts_with("host kv 0 "));

        // Wave 2a: class 1 arrives while class 0 is live, and peer fails AttachHost before
        // attaching class 1 (no redundant peer/scheduler DetachHost RPCs, class 1 detached from
        // StorageServer, class 0 stays intact).
        fail_attach.store(true, Ordering::Release);
        let err = reserve_switch_host(background, &ctx, &[0, 3]).unwrap_err();
        assert!(
            err.to_string()
                .contains("injected peer host-part attach failure")
        );
        assert_eq!(*lock(&sched_attached), vec![vec![0]]);
        assert!(lock(&sched_detached).is_empty());
        assert!(lock(&peer_detached).is_empty());

        // Wave 2b: peer attaches class 1 (while class 0 stays live) but returns an invalid empty
        // endpoint so `place_remote` fails: peer rollback MUST send `DetachHost` strictly once for
        // class 1 alone, never touching live class 0.
        fail_attach.store(false, Ordering::Release);
        return_bad_endpoint.store(true, Ordering::Release);
        let err = reserve_switch_host(background, &ctx, &[0, 3]).unwrap_err();
        assert!(err.to_string().contains("temporary host part"));
        assert_eq!(*lock(&sched_attached), vec![vec![0]]);
        assert!(lock(&sched_detached).is_empty());
        let detached_names = lock(&peer_detached).clone();
        assert_eq!(detached_names.len(), 1);
        assert!(detached_names[0].starts_with("host kv 1 "));
        assert_ne!(detached_names[0], class0_name);

        // Class 0 stays recorded in `ReclaimState` and remains mapped on head `StorageServer`, while
        // rolled-back class 1 is cleanly detached from `StorageServer`.
        let remaining = lock(&switch_host).attached_hosts();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].class, 0);
        assert_eq!(remaining[0].name, class0_name);
        let rank_client = StorageClient::connect_rank(
            &crate::storage::client::StorageLaunch {
                socket: server.socket.to_string_lossy().into_owned(),
                deployment: DEPLOYMENT.to_owned(),
                claim: server.claim(1),
                tcp: None,
                peers: Vec::new(),
                epoch: 1,
                standby: false,
                standby_storage: proto::request::StandbyStorage::default(),
            },
            "g0",
            0,
            1,
            crate::storage::client::StorageContext::default(),
        )
        .expect("connect rank client");
        let (units, _fd) = rank_client
            .host_part(&class0_name, 0, UNIT_BYTES, None)
            .expect("class 0 host region must remain live on StorageServer after class 1 rollback");
        assert!(units >= 4);
        assert!(
            rank_client
                .host_part(&detached_names[0], 0, UNIT_BYTES, None)
                .is_err(),
            "rolled-back class 1 host region must be detached from StorageServer"
        );

        drop(sched_tx);
        sched_thread.join().unwrap();
        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
    })
}

/// A reclaim keeps nothing of a tail on the host before the host holds the units it needs: when
/// the reservation of a tail's host units is short (here a deployment that states no host KV
/// budget), the reclaim asks the scheduler to give up the class's host copies no request holds
/// and no device keeps, exactly the units lacking; with none given up, no block of the tail is
/// demoted, no running request past the bound is asked to give way, and the pass records the
/// exact host bytes the tail lacks. A refused update so leaves every request it would have
/// preempted running.
#[test]
fn a_tail_whose_reservation_is_refused_demotes_and_preempts_nothing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::process::topology::binding::{Target, WeightBinding};

        const UNIT_BYTES: u64 = 4096;
        const G0: GroupId = GroupId(0);
        const TAIL_BLOCKS: u32 = 4;

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let segment = |ordinal| storage::Segment { epoch: 1, ordinal };
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: 32,
                    limit: 32,
                    segments: vec![(segment(0), 0, 32)],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [1; 32],
                encoding: [2; 32],
                context: Some(storage::runtime::Context::Appended { positions: 16 }),
                pages: vec![(UNIT_BYTES, UNIT_BYTES)],
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G0,
                memory: "localhost/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let _pairs = head.open(open).unwrap();
        let (_, opened) = head.session().unwrap();
        let number = opened.regions[0].0;

        let mut config = testkit::serving::launch().engine_config;
        config.parallel.worker_groups.clear();
        config.kv_cache.host_tier = false;
        config.kv_cache.prefix_caching = true;
        config.kv_cache.host_gib = None;
        let binding =
            WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());

        // The scheduler: the tail's pages resolve to blocks that need four host copies, two running
        // requests hold pages past the bound, and every demotion or bound it is sent is recorded.
        let (sched_tx, sched_rx) = crossbeam_channel::unbounded::<Message>();
        let sent: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sent_bg = Arc::clone(&sent);
        let sched_thread = std::thread::spawn(move || {
            while let Ok(message) = sched_rx.recv() {
                match message {
                    Message::TailPages(region, _, reply) => {
                        let _ = reply.send(storage::protocol::TailPages {
                            arena: u32::from(region),
                            groups: vec![G0],
                            offsets: vec![16 * UNIT_BYTES],
                        });
                    }
                    Message::TailDemand(_, _, reply) => {
                        let _ = reply.send(vec![TAIL_BLOCKS]);
                    }
                    Message::DemoteUnheld(_, _, _, _) => lock(&sent_bg).push("demote".to_owned()),
                    Message::Bound(..) => lock(&sent_bg).push("bound".to_owned()),
                    // The scheduler holds no host copy it may give up: it frees nothing.
                    Message::EvictHost(class, units, reply) => {
                        lock(&sent_bg).push(format!("evict host class {class} units {units}"));
                        let _ = reply.send(0);
                    }
                    Message::AttachHost(_, _, reply) | Message::DetachHost(_, reply) => {
                        let _ = reply.send(());
                    }
                    _ => {}
                }
            }
        });

        let gpu = [0x5a; 16];
        let switch_host = Mutex::new(ReclaimState::default());
        let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
        let shared_segments = BTreeSet::new();
        let empty_shared = BTreeSet::new();
        let ctx = ReleaseContext {
            schedulers: std::slice::from_ref(&sched_tx),
            head: &head,
            binding: &binding,
            cache: Some(Arc::new(switch_cache(tensor::DType::BF16, 1))),
            switch_host: &switch_host,
            config: &config,
            gpu,
            start_lift_epoch,
            active_group: None,
            host_link_bps: None,
            shared_segments: &shared_segments,
            empty_shared: &empty_shared,
        };
        let candidate = ReclaimCandidate {
            index: 0,
            name: "kv".to_owned(),
            number,
            retained: false,
            unsegmented: false,
            scheduler: 0,
            reserved: 0,
            min_segments: 1,
            part_bytes: UNIT_BYTES,
            table: vec![(segment(0), 0, 16), (segment(1), 16, 16)],
            groups: vec![G0],
            unit_bytes: UNIT_BYTES,
            touched_gpus: vec![gpu],
            target_bytes: 0,
            reach_bytes: 0,
            running_reach_bytes: 0,
            immediately_free_bytes: 0,
            unpinned_tail_bytes: 0,
            releasable_bytes: 0,
            has_standing_lends: false,
        };
        let tail = crate::scheduler::TailState {
            reach: 32,
            running_reach: 32,
            past_unowned: 4,
            past_running: 2,
            pending_demand: 0,
        };
        let mut tally = ReleaseTally::default();
        let saved = offload_tail_unheld(
            background,
            &ctx,
            &sched_tx,
            &candidate,
            (1, 16),
            Some(&tail),
            &mut tally,
        )
        .unwrap();
        let released = saved.is_some();
        drop(saved);

        assert!(!released, "a tail the host cannot hold is not released");
        assert_eq!(
            tally.host_shortfall,
            Some(u64::from(TAIL_BLOCKS) * UNIT_BYTES),
            "the pass records the host bytes of the four blocks the tail lacks"
        );
        drop(sched_tx);
        sched_thread.join().unwrap();
        assert_eq!(
            *lock(&sent),
            vec![format!("evict host class 0 units {TAIL_BLOCKS}")],
            "the reclaim first asks the scheduler to give up the host copies it may, then demotes \
             nothing and has no request give way, as the reservation does not stand"
        );
        assert!(!lock(&switch_host).has_attached_hosts());
    });
}

/// A yielding bound that found the tail's reservations short of the units its stores need
/// ([`crate::scheduler::Bounded::Short`]) is bound again under a fresh reservation of exactly
/// those units, which replaces its class's; the replaced reservation ends with the others, so
/// once they ended every unit they held serves the next reclaim without growing the region.
#[test]
fn a_short_yield_renews_its_class_reservation_with_the_units_its_stores_need() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::process::topology::binding::{Target, WeightBinding};

        const UNIT_BYTES: u64 = 4096;
        const G0: GroupId = GroupId(0);

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let segment = |ordinal| storage::Segment { epoch: 1, ordinal };
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: 32,
                    limit: 32,
                    segments: vec![(segment(0), 0, 32)],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [1; 32],
                encoding: [2; 32],
                context: Some(storage::runtime::Context::Appended { positions: 16 }),
                pages: vec![(UNIT_BYTES, UNIT_BYTES)],
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G0,
                memory: "localhost/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let _pairs = head.open(open).unwrap();

        let mut config = testkit::serving::launch().engine_config;
        config.parallel.worker_groups.clear();
        config.kv_cache.host_tier = false;
        config.kv_cache.prefix_caching = true;
        config.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);
        let binding =
            WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());

        // The scheduler takes the regions' classes to stores and holds no host copy to give up.
        let (sched_tx, sched_rx) = crossbeam_channel::unbounded::<Message>();
        let sched_thread = std::thread::spawn(move || {
            while let Ok(message) = sched_rx.recv() {
                match message {
                    Message::AttachHost(_, _, reply) | Message::DetachHost(_, reply) => {
                        let _ = reply.send(());
                    }
                    Message::EvictHost(_, _, reply) => {
                        let _ = reply.send(0);
                    }
                    _ => {}
                }
            }
        });

        let gpu = [0x5a; 16];
        let switch_host = Mutex::new(ReclaimState::default());
        let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
        let shared_segments = BTreeSet::new();
        let empty_shared = BTreeSet::new();
        let ctx = ReleaseContext {
            schedulers: std::slice::from_ref(&sched_tx),
            head: &head,
            binding: &binding,
            cache: Some(Arc::new(switch_cache(tensor::DType::BF16, 1))),
            switch_host: &switch_host,
            config: &config,
            gpu,
            start_lift_epoch,
            active_group: None,
            host_link_bps: None,
            shared_segments: &shared_segments,
            empty_shared: &empty_shared,
        };
        let mut reservations = super::host::reserve_switch_host(background, &ctx, &[2])
            .unwrap()
            .expect("two units of the budget are reservable");
        let first = reservations.held();
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].0, first[0].2), (0, 2));

        super::host::renew_switch_host(background, &ctx, &mut reservations, &[(0, 5)])
            .unwrap()
            .expect("five units of the budget are reservable");
        let renewed = reservations.held();
        assert_eq!(renewed.len(), 1);
        assert_eq!((renewed[0].0, renewed[0].2), (0, 5));
        assert_ne!(
            renewed[0].1, first[0].1,
            "the renewal is a reservation of its own"
        );
        assert_eq!(lock(&switch_host).attached_hosts()[0].active_units, 7);

        drop(reservations);
        let again = super::host::reserve_switch_host(background, &ctx, &[7])
            .unwrap()
            .expect("the seven units both reservations held are free again");
        assert_eq!(
            lock(&switch_host).attached_hosts()[0].active_units,
            7,
            "the units of the ended reservations serve the next without growth"
        );
        drop(again);
        drop(sched_tx);
        sched_thread.join().unwrap();
    });
}

/// A switch-time host region of a class that stores its keys and values in E4M3 holds each block
/// whole: a unit's part on a rank is the block's page of 2048 bytes (16 positions of one head of 64
/// E4M3 keys and as many values), then the scales of its one layer's keys and values, two F32s
/// padded to 256 bytes. The plan reserves the tail's units in the class's region, whose address
/// range is the budget in those units.
#[test]
fn build_switch_host_plans_holds_the_scales_of_an_e4m3_class_after_its_pages() {
    use storage::runtime::{Class, Group, GroupId, Open};

    use super::host::build_switch_host_plans;

    let cache = switch_cache(tensor::DType::F8E4M3, 1);
    let (tensors, encoding) = cache.class_digests(0, 2);
    let open = Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: Vec::new(),
        classes: vec![Class {
            units: 1,
            host: None,
            tensors,
            encoding,
            context: Some(storage::runtime::Context::Appended { positions: 16 }),
            pages: cache.classes[0].pages(),
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "host0/0,host0/1".to_owned(),
            slots: 0,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let mut cfg = testkit::serving::launch().engine_config;
    cfg.parallel.worker_groups.clear();
    cfg.kv_cache.host_tier = false;
    cfg.kv_cache.prefix_caching = true;

    assert_eq!(cache.classes[0].pages(), vec![(2048, 2048)]);
    let part = 2048 + 256;
    let plans = build_switch_host_plans(&cfg, &cache, &open, &[3], &[], 1 << 30);
    let [plan] = plans.as_slice() else {
        panic!("the E4M3 class's tail is planned: {plans:?}");
    };
    assert_eq!(plan.attachment.region.part_bytes, part);
    assert_eq!(plan.attachment.region.unit_bytes, 2 * part);
    assert_eq!(plan.units, 3);
    assert_eq!(
        u64::from(plan.attachment.region.limit),
        (1 << 30) / (2 * part)
    );
}

/// Regression for `#879`/`#884` (`dp4tp2-2p2d` Prefill premature `exhausted=true`):
/// when Stage 1 (`yields: false`) on retained `kv_ro` receives
/// `Bounded::Held { requests: 0, lends: 1, .. }` because an active same-epoch P/D handoff lend
/// pins the tail segment while `running == 0`:
/// 1. `reclaim_gpu` MUST NOT declare `exhausted = true` prematurely; it MUST defer `kv_ro` to
///    Stage 2 with `yields == true` and release the tail segment once Stage 2 reaches `Reached`.
/// 2. If Stage 2's one-shot yielding wait STILL returns `Bounded::Held { requests: 0, lends: 0 }`
///    (external non-waitable pin), `reclaim_gpu` MUST report `exhausted = true` without spinning.
#[test]
fn stage1_standing_handoff_lends_defer_to_stage2_yielding_bound_and_reclaim_tail() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeMap;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Room, Target, WeightBinding};
        use crate::scheduler::{BoundMode, Bounded, Message, TailState};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::{CacheSegment, CacheTable};

        const SEG_UNITS: u32 = 16;
        const UNIT_BYTES: u64 = 4096;
        const GROUP: GroupId = GroupId(0);
        let gpu = [0xA8_u8; 16];

        let run_scenario = |stage2_reaches: bool, stage2_held_requests: usize, gpu_free: u64| {
            let server = StorageServer::start();
            let head = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                crate::storage::client::StorageContext::default(),
            )
            .expect("connect head");

            let region = |name: &str, segs: u32| Region {
                name: name.to_owned(),
                tier: Medium::Device,
                space: name.to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 1,
                units: segs * SEG_UNITS - 1,
                limit: segs * SEG_UNITS,
                segments: (0..segs)
                    .map(|ord| {
                        (
                            storage::Segment {
                                epoch: 1,
                                ordinal: ord,
                            },
                            ord * SEG_UNITS,
                            SEG_UNITS,
                        )
                    })
                    .collect(),
                memory: String::new(),
            };
            let class = Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: vec![(UNIT_BYTES, UNIT_BYTES)],
            };
            let mut pairs = head
                .open(Open {
                    oldest: runtime::VERSIONS.oldest(),
                    newest: Some(runtime::VERSIONS.newest()),
                    epoch: 1,
                    trial: false,
                    regions: vec![region("kv_rw", 2), region("kv_ro", 2)],
                    classes: vec![class],
                    trajectory: 0,
                    groups: vec![runtime::Group {
                        id: GROUP,
                        memory: "g0".to_owned(),
                        slots: 1,
                        regions: vec![vec![0, 1]],
                        receives: Vec::new(),
                        parts: Vec::new(),
                    }],
                    schedulers: vec![vec![GROUP]],
                })
                .expect("open dual");
            let mut pair = pairs.remove(0);
            let (_, opened) = head.session().expect("session");
            let rw_num = opened.regions[0].0;
            let ro_num = opened.regions[1].0;
            let config = testkit::serving::launch().engine_config;

            let rw_owned = Arc::new(AtomicU32::new(2));
            let ro_owned = Arc::new(AtomicU32::new(2));
            let rw_owned_bg = Arc::clone(&rw_owned);
            let ro_owned_bg = Arc::clone(&ro_owned);
            let reported = Arc::new(Mutex::new(Vec::<bool>::new()));
            let reported_bg = Arc::clone(&reported);

            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let peer_thread = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 1, LONG).expect("register peer");
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let reply = match &operation {
                                DataOperation::DeviceRooms { .. } => {
                                    OperatedReply::DeviceRooms(vec![(
                                        gpu,
                                        Room {
                                            quota: 0,
                                            free: gpu_free,
                                            elsewhere: 0,
                                            quota_deficit: 0,
                                        },
                                        UNIT_BYTES,
                                    )])
                                }
                                DataOperation::SegmentTables { region, .. } => {
                                    let count = if *region == rw_num {
                                        rw_owned_bg.load(Ordering::Acquire)
                                    } else {
                                        ro_owned_bg.load(Ordering::Acquire)
                                    };
                                    let segments = (0..count)
                                        .map(|ord| CacheSegment {
                                            epoch: 1,
                                            ordinal: ord,
                                            units: SEG_UNITS,
                                        })
                                        .collect();
                                    OperatedReply::Tables(vec![Some(CacheTable {
                                        segments,
                                        held: count,
                                        mapped: count,
                                    })])
                                }
                                DataOperation::ReleaseSegments { region, from, .. } => {
                                    if *region == rw_num {
                                        rw_owned_bg.fetch_min(*from, Ordering::AcqRel);
                                    } else {
                                        ro_owned_bg.fetch_min(*from, Ordering::AcqRel);
                                    }
                                    OperatedReply::Devices(Vec::new())
                                }
                                DataOperation::DualLayout { .. } => OperatedReply::DualLayout(None),
                                DataOperation::ReclaimGpuInfo { .. } => {
                                    OperatedReply::ReclaimGpuInfo(
                                        crate::storage::client::ReclaimGpuInfo::default(),
                                    )
                                }
                                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                                DataOperation::ReportReclaimed { exhausted, .. } => {
                                    lock(&reported_bg).push(*exhausted);
                                    OperatedReply::Unit
                                }
                                other => panic!("unexpected peer operation: {other:?}"),
                            };
                            channel
                                .deliver(&FromPeer {
                                    id,
                                    response: MainProcessResponse::Operated { reply },
                                })
                                .expect("deliver peer reply");
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer request: {other:?}"),
                    }
                }
            });

            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            let binding = WeightBinding::new(
                Vec::new(),
                Target::of(&config, BTreeMap::new()),
                vec![(vec![GROUP], Arc::clone(&remote))],
            );

            let ro_modes_log = Arc::new(Mutex::new(Vec::<(bool, bool)>::new()));
            let ro_modes_bg = Arc::clone(&ro_modes_log);
            let ro_calls = Arc::new(AtomicUsize::new(0));
            let ro_calls_bg = Arc::clone(&ro_calls);
            let (tx, rx) = crossbeam_channel::unbounded::<Message>();
            let sched_thread = std::thread::spawn(move || {
                let mut record = Vec::new();
                let mut next_id = 1u64;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Message::InspectTail(region, _kept, reply) => {
                            let (reach, running_reach, past_running) = if region == rw_num {
                                // `kv_rw` is pinned by active decode so only `kv_ro` can satisfy
                                // the reclaim request.
                                (2 * SEG_UNITS - 1, 2 * SEG_UNITS - 1, 1)
                            } else {
                                // `kv_ro` has zero running requests (`running_reach == 0`).
                                (2 * SEG_UNITS - 1, 0, 0)
                            };
                            let _ = reply.send(TailState {
                                reach,
                                running_reach,
                                past_unowned: 0,
                                past_running,
                                pending_demand: 0,
                            });
                        }
                        Message::TailPages(region, _, reply) => {
                            let _ = reply.send(no_tail_blocks(region));
                        }
                        Message::Bound(region, kept, deadline, mode, reply) => {
                            assert_eq!(deadline, None);
                            let (yields, await_lends) = match mode {
                                BoundMode::Reclaim {
                                    yields,
                                    await_lends,
                                    ..
                                } => (yields, await_lends),
                                other => panic!("unexpected BoundMode: {other:?}"),
                            };
                            if region == ro_num {
                                lock(&ro_modes_bg).push((yields, await_lends));
                                let call = ro_calls_bg.fetch_add(1, Ordering::AcqRel);
                                if call == 0 {
                                    // Stage 1: zero running requests, 1 active P/D handoff lend.
                                    let _ = reply.send(Bounded::Held {
                                        units: 2 * SEG_UNITS - 1,
                                        reach: 2 * SEG_UNITS - 1,
                                        requests: 0,
                                        lends: 1,
                                    });
                                } else if stage2_reaches {
                                    // Stage 2: one-shot standing lend returned -> shrink region in
                                    // the real StorageServer so `withdraw_from_reclaim` releases
                                    // the tail segment cleanly.
                                    record.clear();
                                    runtime::Request::SetTarget {
                                        arena: u32::from(region),
                                        bytes: u64::from(kept) * UNIT_BYTES,
                                    }
                                    .encode(runtime::RequestId(next_id), &mut record);
                                    next_id += 1;
                                    assert!(pair.submit(&record).unwrap());
                                    let reached = loop {
                                        let seen = pair.signals();
                                        record.clear();
                                        if pair.next_completion(&mut record).unwrap() {
                                            let (_, completion) =
                                                runtime::Completion::decode(&record).unwrap();
                                            if let runtime::Completion::Resized { bytes } =
                                                completion
                                            {
                                                break u32::try_from(bytes / UNIT_BYTES).unwrap();
                                            }
                                        } else {
                                            assert!(
                                                pair.wait(
                                                    storage::Interest::RECORDS,
                                                    seen,
                                                    Some(LONG),
                                                )
                                                .unwrap()
                                            );
                                        }
                                    };
                                    let _ = reply.send(Bounded::Reached(reached));
                                } else {
                                    // Stage 2: external or newly-arrived running pin still held
                                    // after one-shot wait (`lends == 0`).
                                    let _ = reply.send(Bounded::Held {
                                        units: 2 * SEG_UNITS - 1,
                                        reach: 2 * SEG_UNITS - 1,
                                        requests: stage2_held_requests,
                                        lends: 0,
                                    });
                                }
                            } else {
                                let _ = reply.send(Bounded::Held {
                                    units: 2 * SEG_UNITS - 1,
                                    reach: 2 * SEG_UNITS - 1,
                                    requests: 1,
                                    lends: 0,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            });

            let switch_host = Mutex::new(ReclaimState::default());
            let bytes = u64::from(SEG_UNITS) * UNIT_BYTES;
            reclaim_gpu(
                background,
                std::slice::from_ref(&tx),
                &head,
                &binding,
                &switch_host,
                &config,
                (gpu, bytes),
            )
            .expect("reclaim succeeds");

            drop(tx);
            sched_thread.join().expect("scheduler thread joined");
            drop(binding);
            remote.close();
            peer_thread.join().expect("peer thread joined");

            let reports = lock(&reported).clone();
            let modes = lock(&ro_modes_log).clone();
            (reports, modes, ro_owned.load(Ordering::Acquire))
        };

        let seg_bytes = u64::from(SEG_UNITS) * UNIT_BYTES;

        // Scenario 1: GPU has physical VRAM headroom (`free >= seg_bytes`, even when deployment
        // `quota == 0` because a successor filled the quota): Stage 1 reports `requests: 0,
        // lends: 1`, Stage 2 passes `(yields: false, await_lends: true)` and reaches `kept`,
        // releasing 1 segment of `kv_ro` without premature exhaustion.
        let (reports1, modes1, ro_rem1) = run_scenario(true, 0, seg_bytes);
        assert_eq!(
            modes1,
            vec![(false, false), (false, true)],
            "Stage 1 with standing lends and GPU headroom must defer to Stage 2 (await_lends=true)"
        );
        assert_eq!(
            ro_rem1, 1,
            "kv_ro must release its tail segment after Stage 2 reaches target"
        );
        assert_eq!(
            reports1,
            vec![false],
            "reclaim must report exhausted=false after Stage 2 releases kv_ro tail"
        );

        // Scenario 2: Stage 2's one-shot wait still sees an external pin (`requests: 0, lends: 0`):
        // must report `exhausted = true` cleanly with zero spin.
        let (reports2, modes2, ro_rem2) = run_scenario(false, 0, seg_bytes);
        assert_eq!(modes2, vec![(false, false), (false, true)]);
        assert_eq!(ro_rem2, 2);
        assert_eq!(
            reports2,
            vec![true],
            "post-wait still-held external pin must report exhausted=true without spinning"
        );

        // Scenario 3 (99.9%-full GPU boundary): `free < seg_bytes` and `freed_bytes == 0`:
        // Stage 2 must NOT await standing lends (`await_lends == false` -> skipped with zero
        // Stage-2 bound on `kv_ro`) to prevent AB-BA deadlock with `TransferServer::Staging`
        // physical-VRAM shortfall, reporting `exhausted = true` immediately.
        let (reports3, modes3, ro_rem3) = run_scenario(true, 0, seg_bytes - 1);
        assert_eq!(
            modes3,
            vec![(false, false)],
            "99.9%-full GPU with freed_bytes == 0 must never issue Stage-2 await_lends bound"
        );
        assert_eq!(ro_rem3, 2);
        assert_eq!(
            reports3,
            vec![true],
            "99.9%-full GPU boundary must report exhausted=true immediately without deadlock"
        );

        // Scenario 4: Stage 2's one-shot `await_lends` finishes with a running request now pinning
        // `kv_ro` (`requests: 1, lends: 0`): `!own` does not preempt running requests, so it MUST
        // still report `exhausted = true` cleanly with zero spin.
        let (reports4, modes4, ro_rem4) = run_scenario(false, 1, seg_bytes);
        assert_eq!(modes4, vec![(false, false), (false, true)]);
        assert_eq!(ro_rem4, 2);
        assert_eq!(
            reports4,
            vec![true],
            "post-wait running pin on Event::Reclaim must report exhausted=true without spinning"
        );
    });
}

/// Regression for the `start.max(reserved) >= end` interval defect and production `reserved == 0`
/// base-VA `kv_ro` live-segment floor in reclaim accounting and partial tail release: when
/// `reserved == 1` OR `min_segments == 1` (production `layout.rs:250` `kv_ro` at
/// `VA_ARENA_BASE + 0`) and `reach == 0` / `running_reach == 0`, segment 0 (`[0, seg_units)`) must
/// NEVER be counted as free/unpinned reclaimable memory or returned as a partial release start.
#[test]
fn reclaim_interval_bounds_preserve_reserved_segment_zero_when_reach_is_zero() {
    let seg = |ordinal: u32| storage::Segment { epoch: 1, ordinal };
    let seg_units = 16_u32;
    let table: Vec<(storage::Segment, u32, u32)> = (0..3_u32)
        .map(|ord| (seg(ord), ord * seg_units, seg_units))
        .collect();

    // Only segment 0 mapped (`table[..1]`) with `reserved = 1` OR production `reserved = 0,
    // min_segments = 1` (`kv_ro` at `VA_ARENA_BASE + 0`), `reach = 0`: `free_from == 1`.
    let single = &table[..1];
    assert_eq!(epoch::segments_covering(single, 1, 0, 1), 1);
    assert_eq!(epoch::bounded_mapped_segments(single, 1, 0, 1), 1);
    assert_eq!(epoch::segments_covering(single, 0, 0, 1), 1);
    assert_eq!(epoch::bounded_mapped_segments(single, 0, 0, 1), 1);

    // 3 segments mapped with production `kv_ro` (`reserved = 0`, `min_segments = 1`), `reach = 0`:
    // segment 0 is preserved, so only segments 1 and 2 (`2 * seg_units`) are free.
    let free_from = epoch::segments_covering(&table, 0, 0, 1);
    assert_eq!(free_from, 1);
    let free_units: u64 = table[free_from..]
        .iter()
        .map(|&(_, _, u)| u64::from(u))
        .sum();
    assert_eq!(
        free_units,
        2 * u64::from(seg_units),
        "only segments 1 and 2 are free; segment 0 holds VA_ARENA_BASE + 0"
    );

    // Contrast with epoch-private `kv_rw` (`reserved = 0`, `min_segments = 0`): `reach = 0`
    // covers 0 segments so all 3 segments are free.
    let unreserved_from = epoch::segments_covering(&table, 0, 0, 0);
    assert_eq!(unreserved_from, 0);
    let unreserved_units: u64 = table[unreserved_from..]
        .iter()
        .map(|&(_, _, u)| u64::from(u))
        .sum();
    assert_eq!(unreserved_units, 3 * u64::from(seg_units));
}

/// Regression for switch-time GPU reclaim when `kv_cache.host_tier = true` and the permanent host
/// region is already 100% full: `reserve_switch_host` must NOT return an empty
/// `HostReservations::none` (which caused unreserved `DemoteUnheld` stores to fail with
/// `Shortage`). Instead it must reserve directly against the permanent `Medium::Host` region,
/// call `Message::EvictHost` via `release_host_cache` when `HostShort` is returned, retry until
/// reserved (leaving `switch_host.attached_hosts()` untouched), and return `Ok(Err(missing))`
/// cleanly if no host units can be evicted.
#[test]
fn reserve_switch_host_evicts_and_reserves_on_full_permanent_host_tier() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::{AtomicBool, Ordering};

        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use super::host::reserve_switch_host;
        use crate::process::topology::binding::{Target, WeightBinding};

        const UNIT_BYTES: u64 = 4096;
        const G0: GroupId = GroupId(0);

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();

        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: 32,
                    limit: 32,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        32,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-host".to_owned(),
                    tier: Medium::Host,
                    space: "kv-host".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: Some((2, 1)),
                tensors: [1; 32],
                encoding: [2; 32],
                context: Some(storage::runtime::Context::Appended { positions: 16 }),
                pages: vec![(UNIT_BYTES, UNIT_BYTES)],
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G0,
                memory: "node-a/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let _pairs = head.open(open).unwrap();

        let mut config = testkit::serving::launch().engine_config;
        config.parallel.worker_groups.clear();
        config.kv_cache.host_tier = true;
        config.kv_cache.prefix_caching = true;
        config.kv_cache.host_gib = None;

        // Fill all 4 units of the permanent `kv-host` region so `reserve_host("kv-host", (4, 0))`
        // initially hits `HostShort`.
        let (blocker_id, _) = head
            .reserve_host("kv-host".to_owned(), (4, 0))
            .unwrap()
            .expect("initial fill reservation succeeds");
        let blocker = Arc::new(Mutex::new(Some(blocker_id)));
        let allow_evict = Arc::new(AtomicBool::new(true));
        let evict_calls = Arc::new(Mutex::new(Vec::<(u8, u32)>::new()));

        let (sched_tx, sched_rx) = crossbeam_channel::unbounded();
        let binding =
            WeightBinding::new(Vec::new(), Target::of(&config, BTreeMap::new()), Vec::new());
        let gpu = [0x55; 16];
        let switch_host = Mutex::new(ReclaimState::default());
        let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
        let shared_segments = BTreeSet::new();
        let empty_shared = BTreeSet::new();

        std::thread::scope(|scope| {
            let head_ref = &head;
            let blocker_bg = Arc::clone(&blocker);
            let allow_evict_bg = Arc::clone(&allow_evict);
            let evict_calls_bg = Arc::clone(&evict_calls);
            scope.spawn(move || {
                while let Ok(msg) = sched_rx.recv() {
                    if let Message::EvictHost(class, units, reply) = msg {
                        lock(&evict_calls_bg).push((class, units));
                        if allow_evict_bg.load(Ordering::Acquire)
                            && let Some(reservation) = lock(&blocker_bg).take()
                        {
                            head_ref
                                .end_reservation(reservation)
                                .expect("end blocking reservation on StorageServer");
                            let _ = reply.send(4);
                        } else {
                            let _ = reply.send(0);
                        }
                    }
                }
            });

            {
                let ctx = ReleaseContext {
                    schedulers: std::slice::from_ref(&sched_tx),
                    head: &head,
                    binding: &binding,
                    cache: Some(Arc::new(switch_cache(tensor::DType::BF16, 1))),
                    switch_host: &switch_host,
                    config: &config,
                    gpu,
                    start_lift_epoch,
                    active_group: None,
                    host_link_bps: Some(32 << 30),
                    shared_segments: &shared_segments,
                    empty_shared: &empty_shared,
                };

                // 1. Full permanent host tier with evictable cache: `reserve_switch_host` must
                //    trigger `Message::EvictHost(0, 4, _)`, retry `reserve_host`, succeed with
                //    class 0 reserved, and NEVER register the permanent region in
                //    `switch_host.attached_hosts()`.
                let reserved = reserve_switch_host(background, &ctx, &[4])
                    .expect("permanent host reserve must not error")
                    .expect("permanent host reserve must succeed after eviction");
                assert_eq!(reserved.classes(), vec![0]);
                assert_eq!(*lock(&evict_calls), vec![(0, 4)]);
                assert!(
                    !lock(&switch_host).has_attached_hosts(),
                    "permanent host regions must never be tracked as temporary switch_host attachments"
                );
                drop(reserved);

                // 2. Full permanent host tier when all host blocks are pinned (`EvictHost` frees
                //    0): must return `Ok(Err(4 * UNIT_BYTES))` cleanly instead of an empty
                //    reservation.
                lock(&evict_calls).clear();
                allow_evict.store(false, Ordering::Release);
                let (pinned_id, _) = head
                    .reserve_host("kv-host".to_owned(), (4, 0))
                    .unwrap()
                    .expect("re-fill permanent host region after previous reservation dropped");
                let shortfall = reserve_switch_host(background, &ctx, &[4])
                    .expect("unrecoverable permanent host shortage must return Ok(Err(missing))")
                    .err();
                assert_eq!(shortfall, Some(4 * UNIT_BYTES));
                assert_eq!(*lock(&evict_calls), vec![(0, 4)]);
                assert!(!lock(&switch_host).has_attached_hosts());
                head.end_reservation(pinned_id).unwrap();
            }

            drop(sched_tx);
        });
    });
}

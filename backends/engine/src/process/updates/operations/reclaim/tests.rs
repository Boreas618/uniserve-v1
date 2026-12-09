use super::host::{apply_switch_host_plans, shared_host_needed_by_class, take_attached_for_detach};
use super::peer_return::{MAX_RECLAIM_RELEASE_CHUNK, reclaim_release_steps};
use super::state::{GroupClaim, TemporaryHost};
use super::watch::{execute_local_copy_with, run_local_copy_pipeline};
use super::*;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn credit_freed_skips_residual_reclaim_arrived_during_release_and_reports_cleared_peers() {
    let gpu_a = [1u8; 16];
    let gpu_b = [2u8; 16];
    let gpu_c = [3u8; 16];
    let mut state = SwitchHostState::default();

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
    let mut state = SwitchHostState::default();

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
fn wait_slice_shares_one_bounded_budget_across_remaining_pinned_regions() {
    // Pass 2 wait budget must stay strictly well below Storage Server's 30 s pending reclaim
    // deadline so partial tail releases land in waves before pending admission expires.
    assert!(
        super::RECLAIM_WAIT_BUDGET <= Duration::from_secs(10),
        "RECLAIM_WAIT_BUDGET {:?} must be well below Storage Server's 30 s deadline",
        super::RECLAIM_WAIT_BUDGET
    );
    let start = Instant::now();
    let budget_end = start + super::RECLAIM_WAIT_BUDGET;

    // Two pinned regions share the Pass 2 wait budget evenly without overshooting.
    let first = wait_slice(start, budget_end, 2).expect("budget available");
    assert_eq!(first.duration_since(start), super::RECLAIM_WAIT_BUDGET / 2);

    // Second region after half elapsed gets the remaining half, ending at `budget_end`.
    let second = wait_slice(first, budget_end, 1).expect("remaining budget available");
    assert_eq!(second, budget_end);

    // Exhausted budget returns None immediately without overshooting.
    assert_eq!(wait_slice(budget_end, budget_end, 1), None);
    assert_eq!(
        wait_slice(budget_end + Duration::from_millis(1), budget_end, 1),
        None
    );
}

#[test]
fn reclaim_release_steps_chunks_large_tails_to_bounded_descending_targets() {
    assert!(reclaim_release_steps(100, 100, MAX_RECLAIM_RELEASE_CHUNK).is_empty());
    assert!(reclaim_release_steps(100, 120, MAX_RECLAIM_RELEASE_CHUNK).is_empty());
    assert_eq!(
        reclaim_release_steps(6956, 6951, MAX_RECLAIM_RELEASE_CHUNK),
        vec![6951]
    );
    assert_eq!(
        reclaim_release_steps(150, 50, MAX_RECLAIM_RELEASE_CHUNK),
        vec![118, 86, 54, 50]
    );
}

#[test]
fn execute_local_copy_with_submits_critical_p2p_ops_and_falls_back_cleanly() {
    use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};
    use platform::DeviceId;
    use platform::runtime::{CopyOp, CopyPriority, DeviceKind, MockRuntime, RuntimeConfig};
    use storage::protocol::{Region, Span};
    use storage::{Key, Location};

    let rt = MockRuntime::open(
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
        rt.recorded_copy_ops(),
        vec![(
            CopyPriority::Critical,
            CopyOp::linear(DeviceId(0), 0x1000_0100, DeviceId(1), 0x3000_0200, 1024)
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
    assert_eq!(rt.recorded_copy_ops().len(), 1);
}

#[test]
fn local_copy_pipeline_overlaps_submissions_without_blocking_on_prior_completion() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    use crate::storage::pool::local_copy::{DeviceBufferRegistry, LiveDeviceBuffer};
    use platform::DeviceId;
    use platform::runtime::{DeviceKind, DeviceRuntime, MockRuntime, RuntimeConfig};
    use storage::protocol::{Region, Span};
    use storage::{Key, Location};

    let rt = Arc::new(
        MockRuntime::open(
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
    for n in 1..=6u64 {
        tx.send((n, vec![make_span(n)])).expect("send local copy");
    }
    // Include a non-local fallback item interleaved in the stream.
    tx.send((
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
    ))
    .expect("send fallback item");
    drop(tx);

    // Hold completion #1 in `on_done` until the submitter has already submitted all 6 GPU items.
    // A serial submit-then-wait loop would deadlock here; the pipelined submitter advances
    // through #2..#6 immediately and notifies the condvar.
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
                let (lock_cnt, cv) = &*submitted_for_done;
                let count = lock_cnt.lock().expect("lock");
                let (guard, timed_out) = cv
                    .wait_timeout_while(count, Duration::from_secs(2), |c| *c < 6)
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

    assert!(first_blocked.load(Ordering::Acquire) >= 6);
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
    // Every 2D strided span stayed a single native 2D CopyOp (6 ops, not 12 unrolled rows).
    assert_eq!(rt.copy_engine().stats().ops_submitted, 6);
    assert_eq!(rt.copy_engine().stats().strided_ops_submitted, 6);
}

#[test]
fn switch_host_growth_registers_workers_before_expanding_storage_server() {
    use crate::process::topology::ranks::SwitchHostAttachment;

    let make_plan =
        |class: u8, name: &str, units: u32, limit: u32, is_growth: bool| SwitchHostAttachment {
            class,
            attachment: storage::runtime::HostAttachment {
                region: storage::runtime::Region {
                    name: name.to_owned(),
                    tier: storage::runtime::Medium::Host,
                    space: name.to_owned(),
                    unit_bytes: 4 * 655360,
                    part_bytes: 655360,
                    reserved: 0,
                    units,
                    limit,
                    memory: String::new(),
                    segments: Vec::new(),
                },
                bindings: vec![(class, 1)],
                parts: Vec::new(),
            },
            limit_bytes: if is_growth {
                0
            } else {
                u64::from(limit) * 4 * 655360
            },
            is_growth,
        };

    // Case 1: Mixed batch — class 0 grows in place (already attached as region 3) while class
    // 2 is brand-new (assigned region 7 by Storage Server). Growth MUST register on workers
    // strictly BEFORE Storage Server opens the expanded units, and brand-new class 2 MUST
    // register on workers strictly BEFORE schedulers open it.
    let switch_host = Mutex::new({
        let mut state = SwitchHostState::default();
        state.attached = vec![TemporaryHost {
            class: 0,
            name: "host kv 0 abc".to_owned(),
            region_number: 3,
            limit_units: 9388,
            active_units: 368,
            owned_units: 368,
            limit_bytes: 9388 * 4 * 655360,
        }];
        state
    });
    let attached_regions = lock(&switch_host).attached_region_numbers();
    let empty_server = BTreeMap::new();
    let events: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    apply_switch_host_plans(
        vec![
            make_plan(0, "host kv 0 abc", 647, 9388, true),
            make_plan(2, "host kv 2 def", 992, 14154, false),
        ],
        &attached_regions,
        &empty_server,
        &switch_host,
        (
            |attach| {
                let name = attach.region.name.clone();
                let units = attach.region.units;
                events
                    .borrow_mut()
                    .push(format!("server_attach:{name}:{units}"));
                let num = if name.contains("kv 0") { 3 } else { 7 };
                Ok((num, units, attach.region.limit))
            },
            |names| events.borrow_mut().push(format!("server_detach:{names:?}")),
        ),
        (
            |attachments, entries| {
                for (attach, (class, name, _, num)) in attachments.iter().zip(entries) {
                    events.borrow_mut().push(format!(
                        "worker_reg:c{class}:{name}:r{num}:u{}",
                        attach.region.units
                    ));
                }
                Ok(())
            },
            |names| events.borrow_mut().push(format!("worker_detach:{names:?}")),
        ),
        |classes| {
            events.borrow_mut().push(format!("sched_open:{classes:?}"));
            Ok(())
        },
    )
    .expect("mixed growth + new attach succeeds");

    assert_eq!(
        events.into_inner(),
        vec![
            "worker_reg:c0:host kv 0 abc:r3:u647",
            "server_attach:host kv 0 abc:647",
            "server_attach:host kv 2 def:992",
            "worker_reg:c2:host kv 2 def:r7:u992",
            "sched_open:[2]",
        ]
    );
    let state = lock(&switch_host);
    assert_eq!(state.attached_units().get(&0), Some(&(647, 9388)));
    assert_eq!(state.attached_units().get(&2), Some(&(992, 14154)));
    assert_eq!(state.attached_region_numbers().get(&2), Some(&7));
    drop(state);

    // Case 2: If worker pre-registration fails during growth, Storage Server MUST NOT be
    // called at all (zero unmapped units exposed).
    let mut server_called = false;
    let attached_regions = lock(&switch_host).attached_region_numbers();
    let failed = apply_switch_host_plans(
        vec![make_plan(0, "host kv 0 abc", 700, 9388, true)],
        &attached_regions,
        &empty_server,
        &switch_host,
        (
            |_| {
                server_called = true;
                Ok((3, 700, 9388))
            },
            |_| {},
        ),
        (
            |_, _| Err(anyhow::anyhow!("cuMemHostRegister failed")),
            |_| {},
        ),
        |_| Ok(()),
    );
    assert!(failed.is_err());
    assert!(
        !server_called,
        "Storage Server must not expand host region when worker pre-registration fails"
    );
    assert_eq!(
        lock(&switch_host).attached_units().get(&0),
        Some(&(647, 9388))
    );

    // Case 3: If another epoch concurrently grew the shared canonical region further on
    // Storage Server (`actual_units = 768 > target = 700`), a follow-up worker registration
    // covers the extra suffix `768`.
    let mut reg_units = Vec::new();
    apply_switch_host_plans(
        vec![make_plan(0, "host kv 0 abc", 700, 9388, true)],
        &attached_regions,
        &empty_server,
        &switch_host,
        (|_| Ok((3, 768, 9388)), |_| {}),
        (
            |attachments, _| {
                reg_units.extend(attachments.iter().map(|a| a.region.units));
                Ok(())
            },
            |_| {},
        ),
        |_| Ok(()),
    )
    .expect("external concurrent growth follows up registration");
    assert_eq!(reg_units, vec![700, 768]);
    assert_eq!(
        lock(&switch_host).attached_units().get(&0),
        Some(&(768, 9388))
    );

    // Case 4 (S1-021): If Phase 4 (`open_schedulers`) fails after server+worker registration,
    // newly attached classes MUST be rolled back on both workers and Storage Server without
    // leaking into `switch_host.attached`.
    let rollback_events: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    let attached_regions = lock(&switch_host).attached_region_numbers();
    let phase4_err = apply_switch_host_plans(
        vec![make_plan(3, "host kv 3 ghi", 512, 4096, false)],
        &attached_regions,
        &empty_server,
        &switch_host,
        (
            |attach| Ok((9, attach.region.units, attach.region.limit)),
            |names| {
                rollback_events
                    .borrow_mut()
                    .push(format!("server_detach:{names:?}"));
            },
        ),
        (
            |_, _| Ok(()),
            |names| {
                rollback_events
                    .borrow_mut()
                    .push(format!("worker_detach:{names:?}"));
            },
        ),
        |_| Err(anyhow::anyhow!("scheduler stopped")),
    );
    assert!(phase4_err.is_err());
    assert_eq!(
        rollback_events.into_inner(),
        vec![
            "worker_detach:[\"host kv 3 ghi\"]",
            "server_detach:[\"host kv 3 ghi\"]",
        ]
    );
    assert!(
        !lock(&switch_host).attached_units().contains_key(&3),
        "rolled-back class must not be recorded in SwitchHostState"
    );
}

#[test]
fn take_attached_for_detach_preserves_concurrent_active_gpus_unless_forced() {
    let gpu_a = [9u8; 16];
    let switch_host = Mutex::new({
        let mut state = SwitchHostState::default();
        state.attached = vec![TemporaryHost {
            class: 0,
            name: "host kv 0 keep".to_owned(),
            region_number: 4,
            limit_units: 1024,
            active_units: 256,
            owned_units: 256,
            limit_bytes: 1024 * 65536,
        }];
        state.active_gpus = BTreeSet::from([gpu_a]);
        state
    });

    // Non-forced detach must keep both `attached` and `active_gpus` intact when another GPU
    // concurrently entered reclaim.
    assert!(take_attached_for_detach(&switch_host, false).is_empty());
    {
        let state = lock(&switch_host);
        assert!(state.active_gpus.contains(&gpu_a));
        assert_eq!(state.attached.len(), 1);
    }

    // Forced shutdown detach clears `active_gpus` and returns every attached region.
    let taken = take_attached_for_detach(&switch_host, true);
    assert_eq!(taken.len(), 1);
    assert!(lock(&switch_host).active_gpus.is_empty());
}

#[test]
fn clear_all_pending_aborts_in_flight_reclaim_and_enables_host_detach() {
    let gpu_a = [0x11_u8; 16];
    let gpu_b = [0x22_u8; 16];
    let switch_host = Mutex::new({
        let mut state = SwitchHostState::default();
        state.attached = vec![TemporaryHost {
            class: 0,
            name: "host kv 0 rollback".to_owned(),
            region_number: 3,
            limit_units: 1024,
            active_units: 256,
            owned_units: 256,
            limit_bytes: 1024 * 65536,
        }];
        state
    });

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
    // in-flight reclaim on gpu_a and the queued reclaim on gpu_b, and unblocks temporary host
    // detachment immediately.
    assert!(lock(&switch_host).clear_all_pending());
    assert!(lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a));
    assert!(lock(&switch_host).take_queued(gpu_b).is_none());
    assert!(!lock(&switch_host).has_active_reclaim());
    assert!(lock(&switch_host).ready_to_detach());

    // Even if a brand-new `Event::Reclaim` arrives later for gpu_a, the older in-flight run
    // (`epoch_a`) stays permanently cancelled and must not hijack the new reclaim's state.
    assert!(lock(&switch_host).enqueue_reclaim(gpu_a, 1 << 30));
    assert!(lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a));
    let (_, epoch_a2) = lock(&switch_host)
        .take_queued(gpu_a)
        .expect("fresh reclaim after rollback");
    assert!(!lock(&switch_host).is_reclaim_cancelled(gpu_a, epoch_a2));

    // Clearing again makes `take_attached_for_detach(false)` return the temporary host region.
    assert!(lock(&switch_host).clear_all_pending());
    let detached = take_attached_for_detach(&switch_host, false);
    assert_eq!(detached.len(), 1);
    assert_eq!(detached[0].name, "host kv 0 rollback");
}

#[test]
fn ask_bound_unblocks_and_sends_lift_bound_when_cancelled_mid_wait() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::SwitchHostState;
    use crate::scheduler::{Bounded, Message};

    let gpu = [0x33_u8; 16];
    let switch_host = Arc::new(Mutex::new(SwitchHostState::default()));
    let start_lift_epoch = lock(&switch_host).enter_direct_reclaim(gpu);
    let (tx, rx) = crossbeam_channel::unbounded();

    // Simulate a scheduler that receives `Message::Bound` with a 30 s deadline and never replies
    // until `Message::LiftBound` arrives (reproducing the `LiftBound`-before-`Bound` race).
    let switch_host_cancel = Arc::clone(&switch_host);
    let watcher = std::thread::spawn(move || {
        let first = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected Message::Bound");
        assert!(matches!(first, Message::Bound(1, 200, _, false, _)));
        // Target epoch fails and rolls back while `ask_bound` is blocked waiting on the reply.
        assert!(lock(&switch_host_cancel).clear_all_pending());
        // `ask_bound` must promptly send `Message::LiftBound(Some(1))` instead of waiting 30 s.
        let second = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected follow-up Message::LiftBound");
        assert!(matches!(second, Message::LiftBound(Some(1))));
    });

    let started = Instant::now();
    let outcome = super::ask_bound_with_state(
        &tx,
        (0, 1, 200, Instant::now() + Duration::from_secs(30)),
        &switch_host,
        (gpu, start_lift_epoch),
    )
    .expect("ask_bound should return Cancelled without error");
    watcher.join().expect("watcher thread panicked");

    assert!(matches!(outcome, Some(Bounded::Ended(0))));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "ask_bound must abort promptly on cancellation, took {:?}",
        started.elapsed()
    );
}

#[test]
fn shared_region_group_coalesces_tp_gpus_and_isolates_disjoint_lifts() {
    let gpu_0 = [0x01_u8; 16];
    let gpu_1 = [0x02_u8; 16];
    let gpu_2 = [0x03_u8; 16];
    let gpu_3 = [0x04_u8; 16];
    let gpu_disjoint = [0x05_u8; 16];
    let mut state = SwitchHostState::default();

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
    assert!(state.finish_group(dis_gid).is_empty());

    // Lifting GPU 0 alone must NOT cancel `tp_gid` while GPUs 1, 2, 3 remain active.
    let (_, cancelled_regions, all_clear) = state.clear_pending_with_regions(gpu_0);
    assert!(cancelled_regions.is_empty());
    assert!(!all_clear);
    assert!(!state.is_group_cancelled(tp_gid));

    // Finishing `tp_gid` returns all remaining non-cancelled sibling GPUs (`gpu_1`, `gpu_2`, `gpu_3`).
    let mut reported = state.finish_group(tp_gid);
    reported.sort();
    assert_eq!(reported, vec![gpu_1, gpu_2, gpu_3]);
}

#[test]
fn shared_host_needed_by_class_accounts_for_sibling_session_units_and_local_slack() {
    // Sibling DP session 1 already created 665 units on Storage Server (`server_units = 665`).
    // Session 2 arrives with zero owned units and needs 665 tail blocks -> MUST request 1330
    // units so Storage Server grows by +665 instead of attaching with `missing = 0`.
    let server_units = BTreeMap::from([(0u8, 665u32)]);
    let empty_attached = BTreeMap::new();
    let empty_owned = BTreeMap::new();
    assert_eq!(
        shared_host_needed_by_class(
            &[665, 0],
            &[0, 0],
            &empty_attached,
            &empty_owned,
            &server_units
        ),
        vec![1330, 0]
    );

    // Session 1 previously added 672 units and filled 660 of them (local_slack = 12). Meanwhile
    // session 2 grew the canonical region to 1344 units. When session 1 now needs 200 more blocks,
    // it only needs 188 new units past 1344 (`target = 1532`).
    let server_after_s2 = BTreeMap::from([(0u8, 1344u32)]);
    let s1_attached = BTreeMap::from([(0u8, (672u32, 4096u32))]);
    let s1_owned = BTreeMap::from([(0u8, 672u32)]);
    assert_eq!(
        shared_host_needed_by_class(&[200], &[660], &s1_attached, &s1_owned, &server_after_s2),
        vec![1532]
    );

    // If session 1 only used 200 of its 672 owned units (local_slack = 472 >= tail 200),
    // `extra_needed = 0` so `target = 1344` (registers session 2's prefix without extra growth).
    assert_eq!(
        shared_host_needed_by_class(&[200], &[200], &s1_attached, &s1_owned, &server_after_s2),
        vec![1344]
    );

    // Regression (DP4 shared host region overrun): session 1 attached class 0 at 5,326 units and
    // class 2 at 21,788 units; sibling sessions 2..4 grew Storage Server to 17,832 / 52,690 units.
    // Even when session 1 currently has `tail == 0` (or an empty `tail_by_class`), it MUST emit
    // `server_units` so local workers proactively pre-register up to the live BufferPool extent
    // before `DemoteUnheld` issues copies into `[5326..17832)`.
    let dp4_attached =
        BTreeMap::from([(0u8, (5_326u32, 27_442u32)), (2u8, (21_788u32, 77_867u32))]);
    let dp4_owned = BTreeMap::from([(0u8, 5_326u32), (2u8, 21_788u32)]);
    let dp4_server = BTreeMap::from([(0u8, 17_832u32), (2u8, 52_690u32)]);
    assert_eq!(
        shared_host_needed_by_class(
            &[0, 0, 0],
            &[0, 0, 0],
            &dp4_attached,
            &dp4_owned,
            &dp4_server
        ),
        vec![17_832, 0, 52_690]
    );
    assert_eq!(
        shared_host_needed_by_class(&[], &[], &dp4_attached, &dp4_owned, &dp4_server),
        vec![17_832, 0, 52_690]
    );

    // Once session 1 has caught up (`cur_active == server_units`) and `tail == 0`, returns zeros
    // so no redundant attach/registration RPC is issued.
    let dp4_synced = BTreeMap::from([(0u8, (17_832u32, 27_442u32)), (2u8, (52_690u32, 77_867u32))]);
    assert_eq!(
        shared_host_needed_by_class(&[0, 0, 0], &[0, 0, 0], &dp4_synced, &dp4_owned, &dp4_server),
        vec![0, 0, 0]
    );
}

#[test]
fn running_block_keeps_non_exhausted_only_when_bound_allowed_or_retained_remains() {
    // Retained `kv_ro` pinned by running requests (`allows_bound = true`) stays non-exhausted so
    // Pass 2 can compact and reclaim it.
    assert!(running_block_keeps_non_exhausted(true, true));
    assert!(running_block_keeps_non_exhausted(true, false));

    // Writable `kv_rw` skipped only because sibling `kv_ro` still holds releasable segments
    // (`has_retained_releasable = true`) stays non-exhausted.
    assert!(running_block_keeps_non_exhausted(false, true));

    // Once every retained `kv_ro` is at `from = 1` (`has_retained_releasable = false`) and
    // `NoStarveWriteArena` forbids bounding writable `kv_rw` below `running_reach`
    // (`allows_bound = false`), reclaim MUST NOT stay non-exhausted and spin.
    assert!(!running_block_keeps_non_exhausted(false, false));
}

/// End-to-end behavioral regression (Task 2): once retained `kv_ro` is drained to its minimum
/// floor (`from = 1`, zero releasable segments) and writable `kv_rw` has active decode requests
/// covering its entire tail (`NoStarveWriteArena` forbids bounding `kv_rw` below `running_reach`),
/// `reclaim_gpu_with_budgets` MUST:
/// 1. harvest any empty tail strictly above `running_reach` first (`freed_bytes > 0`, `exhausted = false`),
/// 2. on the follow-up reclaim with zero empty tail left above `running_reach`, issue zero
///    `Message::Bound` to `kv_rw` and immediately report `ReportReclaimed { gpu, exhausted: true }`
///    (without spinning `exhausted = false`), while
/// 3. still reporting `exhausted = false` and running Pass 2 when retained `kv_ro` holds a
///    releasable pinned segment (`table.len() > 1`).
#[test]
fn reclaim_reports_exhausted_when_ro_at_floor_and_rw_pinned_but_not_when_ro_releasable() {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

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

    // Helper that runs one reclaim pass against a mock peer + scheduler and returns
    // `(reported_exhausted_flags, rw_bound_calls, ro_bound_calls, final_rw_segs)`.
    let run_case = |rw_segs: u32,
                    ro_segs: u32,
                    rw_running_reach: u32,
                    ro_running_reach: u32,
                    wait_budget: Duration| {
        let server = StorageServer::start();
        let head = StorageClient::connect_head(&server.socket, DEPLOYMENT, 1, 1, server.claim(1))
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
                            DataOperation::DualReclaimInfo { .. } => {
                                OperatedReply::DualReclaim(None)
                            }
                            DataOperation::ReclaimGpuInfo { .. } => OperatedReply::ReclaimGpuInfo(
                                crate::storage::client::ReclaimGpuInfo::default(),
                            ),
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

        let rw_bounds = Arc::new(AtomicUsize::new(0));
        let ro_bounds = Arc::new(AtomicUsize::new(0));
        let rw_bounds_bg = Arc::clone(&rw_bounds);
        let ro_bounds_bg = Arc::clone(&ro_bounds);
        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let sched_thread = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::InspectTail(region, kept, _, reply) => {
                        let reach = if region == rw_num {
                            rw_running_reach
                        } else {
                            ro_running_reach
                        };
                        let past_running = usize::from(reach > kept);
                        let _ = reply.send(crate::scheduler::TailState {
                            reach,
                            running_reach: reach,
                            past_unowned: 0,
                            past_running,
                            tail_by_class: Vec::new(),
                            hosted_by_class: Vec::new(),
                            resident_by_class: Vec::new(),
                            pending_demand: 0,
                        });
                    }
                    Message::Bound(region, kept, deadline, _, reply) => {
                        if region == rw_num {
                            rw_bounds_bg.fetch_add(1, Ordering::AcqRel);
                            // Empty-tail bound strictly above `running_reach` succeeds immediately.
                            if kept > rw_running_reach {
                                let _ = reply.send(crate::scheduler::Bounded::Reached(kept));
                            } else {
                                let _ = reply.send(crate::scheduler::Bounded::Held {
                                    units: rw_running_reach,
                                    reach: rw_running_reach,
                                    requests: 2,
                                });
                            }
                        } else {
                            ro_bounds_bg.fetch_add(1, Ordering::AcqRel);
                            let wait = deadline.saturating_duration_since(Instant::now());
                            if !wait.is_zero() {
                                let _ = rx.recv_timeout(wait);
                            }
                            let _ = reply.send(crate::scheduler::Bounded::Held {
                                units: ro_running_reach,
                                reach: ro_running_reach,
                                requests: 2,
                            });
                        }
                    }
                    _ => {}
                }
            }
        });

        let switch_host = Mutex::new(SwitchHostState::default());
        let started = Instant::now();
        reclaim_gpu_with_budgets(
            std::slice::from_ref(&tx),
            &head,
            &binding,
            &switch_host,
            &config,
            gpu,
            u64::from(2 * SEG_UNITS) * UNIT_BYTES,
            Duration::from_millis(50),
            wait_budget,
        )
        .expect("reclaim succeeds");
        let elapsed = started.elapsed();

        drop(tx);
        sched_thread.join().expect("scheduler thread joined");
        drop(binding);
        remote.close();
        peer_thread.join().expect("peer thread joined");

        let flags = lock(&reported).clone();
        (
            flags,
            rw_bounds.load(Ordering::Acquire),
            ro_bounds.load(Ordering::Acquire),
            rw_owned.load(Ordering::Acquire),
            elapsed,
        )
    };

    // Case 1: `kv_ro` already at `from = 1` (0 releasable segments), writable `kv_rw` has 4
    // segments with active decode pinning up to the top segment (`running_reach = 63`, 0 empty
    // tail above `running_reach`). MUST issue 0 `Message::Bound` to `kv_rw` and immediately
    // report `exhausted = true` (zero 50 ms pace sleep / zero Pass 2 wait).
    let (flags1, rw_b1, ro_b1, rw_rem1, elapsed1) =
        run_case(4, 1, 4 * SEG_UNITS - 1, 0, Duration::from_millis(400));
    assert_eq!(flags1, vec![true], "must report exhausted=true immediately");
    assert_eq!(
        rw_b1, 0,
        "must never bound writable kv_rw below running_reach"
    );
    assert_eq!(ro_b1, 0, "kv_ro at floor has no releasable tail");
    assert_eq!(rw_rem1, 4);
    assert!(
        elapsed1 < Duration::from_millis(200),
        "exhausted reclaim must return promptly without waiting Pass 2 budget (took {elapsed1:?})"
    );

    // Case 2a: `kv_ro` at `from = 1`, writable `kv_rw` has 4 segments with `running_reach = 30`
    // (strictly below segment 2's addressable start `31 = 2 * SEG_UNITS - reserved`), leaving 2
    // empty tail segments above `running_reach`. Fast harvest releases both (`rw_rem == 2`) and
    // reports `exhausted = false`.
    let (flags2a, rw_b2a, ro_b2a, rw_rem2a, _) =
        run_case(4, 1, 2 * SEG_UNITS - 2, 0, Duration::from_millis(400));
    assert_eq!(
        flags2a,
        vec![false],
        "empty tail release strictly above running_reach must report exhausted=false"
    );
    assert_eq!(
        rw_b2a, 1,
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
    let (flags2b, rw_b2b, ro_b2b, rw_rem2b, _) =
        run_case(4, 1, 2 * SEG_UNITS - 1, 0, Duration::from_millis(400));
    assert_eq!(
        flags2b,
        vec![false],
        "boundary-aligned running_reach with an empty segment above must report exhausted=false"
    );
    assert_eq!(
        rw_b2b, 1,
        "Step 1a empty_tail bound strictly above boundary running_reach is allowed"
    );
    assert_eq!(ro_b2b, 0);
    assert_eq!(
        rw_rem2b, 3,
        "segment 3 strictly above boundary running_reach must be released from kv_rw"
    );

    // Case 3: `kv_ro` STILL has 2 segments (`from = 2`, 1 releasable segment) pinned by running
    // requests (`ro_running_reach = 31`). Pass 2 MUST run on `kv_ro` (never `kv_rw`) and report
    // `exhausted = false` so Storage Server keeps waiting for Pass 2 compaction.
    let (flags3, rw_b3, ro_b3, _, elapsed3) = run_case(
        4,
        2,
        4 * SEG_UNITS - 1,
        2 * SEG_UNITS - 1,
        Duration::from_millis(200),
    );
    assert_eq!(
        flags3,
        vec![false],
        "pinned retained kv_ro with releasable segment must stay non-exhausted"
    );
    assert_eq!(
        rw_b3, 0,
        "must never bound kv_rw while kv_ro still has releasable segments"
    );
    assert!(
        ro_b3 >= 1,
        "Pass 2 must issue Message::Bound on retained kv_ro"
    );
    assert!(
        elapsed3 >= Duration::from_millis(150),
        "Pass 2 must actually wait its budget on retained kv_ro (took {elapsed3:?})"
    );
}

#[test]
fn apply_switch_host_plans_records_only_self_added_units_as_owned() {
    use crate::process::topology::ranks::SwitchHostAttachment;

    let switch_host = Mutex::new(SwitchHostState::default());
    let plan = SwitchHostAttachment {
        class: 0,
        attachment: storage::runtime::HostAttachment {
            region: storage::runtime::Region {
                name: "host kv 0 dp4".to_owned(),
                tier: storage::runtime::Medium::Host,
                space: "host kv 0 dp4".to_owned(),
                unit_bytes: 655360,
                part_bytes: 655360,
                reserved: 0,
                units: 1344,
                limit: 4096,
                memory: String::new(),
                segments: Vec::new(),
            },
            bindings: vec![(0, 1)],
            parts: Vec::new(),
        },
        limit_bytes: 4096 * 655360,
        is_growth: false,
    };

    // Session 1 already had 672 units on the Storage Server before Session 2 attached and grew
    // to 1344. Session 2 must record `active_units = 1344` and `owned_units = 672`.
    let pre_server = BTreeMap::from([(0u8, 672u32)]);
    apply_switch_host_plans(
        vec![plan],
        &BTreeMap::new(),
        &pre_server,
        &switch_host,
        (
            |attach| Ok((5, attach.region.units, attach.region.limit)),
            |_| {},
        ),
        (|_, _| Ok(()), |_| {}),
        |_| Ok(()),
    )
    .expect("session 2 attach succeeds");

    let state = lock(&switch_host);
    assert_eq!(state.attached_units().get(&0), Some(&(1344, 4096)));
    assert_eq!(state.owned_units().get(&0), Some(&672));
}

#[test]
fn apply_switch_host_plans_propagates_authoritative_server_limit_to_workers_and_state() {
    use crate::process::topology::ranks::SwitchHostAttachment;

    let unit_bytes = 32_194_560u64;
    let part_bytes = 16_097_280u64;
    let make_plan =
        |class: u8, name: &str, units: u32, limit: u32, is_growth: bool| SwitchHostAttachment {
            class,
            attachment: storage::runtime::HostAttachment {
                region: storage::runtime::Region {
                    name: name.to_owned(),
                    tier: storage::runtime::Medium::Host,
                    space: name.to_owned(),
                    unit_bytes,
                    part_bytes,
                    reserved: 0,
                    units,
                    limit,
                    memory: String::new(),
                    segments: Vec::new(),
                },
                bindings: vec![(class, 1)],
                parts: Vec::new(),
            },
            limit_bytes: if is_growth {
                0
            } else {
                u64::from(limit).saturating_mul(unit_bytes)
            },
            is_growth,
        };

    let switch_host = Mutex::new(SwitchHostState::default());
    let empty_regions = BTreeMap::new();
    let empty_server = BTreeMap::new();

    // Case 1 (retire+reopen with smaller local limit) & Case 2 (sibling with larger local limit):
    // - class 1 proposes (units=1084, limit=1100), server returns authoritative limit=1246;
    // - class 2 proposes (units=1246, limit=1803), server returns authoritative limit=1246.
    // Both worker/peer attachments AND `SwitchHostState` MUST adopt 1246.
    let mut seen_worker_limits = Vec::new();
    apply_switch_host_plans(
        vec![
            make_plan(1, "host kv 1 reopen", 1084, 1100, false),
            make_plan(2, "host kv 2 sibling", 1246, 1803, false),
        ],
        &empty_regions,
        &empty_server,
        &switch_host,
        (
            |attach| {
                let reg = if attach.region.name.contains("kv 1") {
                    7
                } else {
                    8
                };
                Ok((reg, attach.region.units, 1246))
            },
            |_| {},
        ),
        (
            |attachments, _| {
                seen_worker_limits.extend(
                    attachments
                        .iter()
                        .map(|a| (a.region.name.clone(), a.region.units, a.region.limit)),
                );
                Ok(())
            },
            |_| {},
        ),
        |_| Ok(()),
    )
    .expect("authoritative server limits propagate cleanly");

    assert_eq!(
        seen_worker_limits,
        vec![
            ("host kv 1 reopen".to_owned(), 1084, 1246),
            ("host kv 2 sibling".to_owned(), 1246, 1246),
        ]
    );
    {
        let state = lock(&switch_host);
        assert_eq!(state.attached_units().get(&1), Some(&(1084, 1246)));
        assert_eq!(state.attached_units().get(&2), Some(&(1246, 1246)));
        assert_eq!(state.attached_bytes(), 2 * 1246 * unit_bytes);
    }

    // Case 3: During growth on class 1, if Storage Server reports an even higher authoritative
    // limit (`1600 > 1246`), Phase 3 follow-up worker registration must propagate `1600` to peers
    // and update `SwitchHostState`.
    let attached_regions = lock(&switch_host).attached_region_numbers();
    let mut growth_worker_calls = Vec::new();
    apply_switch_host_plans(
        vec![make_plan(1, "host kv 1 reopen", 1200, 1246, true)],
        &attached_regions,
        &empty_server,
        &switch_host,
        (|_| Ok((7, 1200, 1600)), |_| {}),
        (
            |attachments, _| {
                growth_worker_calls
                    .extend(attachments.iter().map(|a| (a.region.units, a.region.limit)));
                Ok(())
            },
            |_| {},
        ),
        |_| Ok(()),
    )
    .expect("growth propagates raised authoritative limit");

    assert_eq!(growth_worker_calls, vec![(1200, 1246), (1200, 1600)]);
    let state = lock(&switch_host);
    assert_eq!(state.attached_units().get(&1), Some(&(1200, 1600)));
    assert_eq!(state.attached_bytes(), (1600 + 1246) * unit_bytes);
}

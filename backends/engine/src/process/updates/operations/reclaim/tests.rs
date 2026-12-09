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
                Ok((num, units))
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
                Ok((3, 700))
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
        (|_| Ok((3, 768)), |_| {}),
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
            |attach| Ok((9, attach.region.units)),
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
    let empty_owned = BTreeMap::new();
    assert_eq!(
        shared_host_needed_by_class(&[665, 0], &[0, 0], &empty_owned, &server_units),
        vec![1330, 0]
    );

    // Session 1 previously added 672 units and filled 660 of them (local_slack = 12). Meanwhile
    // session 2 grew the canonical region to 1344 units. When session 1 now needs 200 more blocks,
    // it only needs 188 new units past 1344 (`target = 1532`).
    let server_after_s2 = BTreeMap::from([(0u8, 1344u32)]);
    let s1_owned = BTreeMap::from([(0u8, 672u32)]);
    assert_eq!(
        shared_host_needed_by_class(&[200], &[660], &s1_owned, &server_after_s2),
        vec![1532]
    );

    // If session 1 only used 200 of its 672 owned units (local_slack = 472 >= tail 200),
    // `extra_needed = 0` so `target = 1344` (registers session 2's prefix without extra growth).
    assert_eq!(
        shared_host_needed_by_class(&[200], &[200], &s1_owned, &server_after_s2),
        vec![1344]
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
        (|attach| Ok((5, attach.region.units)), |_| {}),
        (|_, _| Ok(()), |_| {}),
        |_| Ok(()),
    )
    .expect("session 2 attach succeeds");

    let state = lock(&switch_host);
    assert_eq!(state.attached_units().get(&0), Some(&(1344, 4096)));
    assert_eq!(state.owned_units().get(&0), Some(&672));
}

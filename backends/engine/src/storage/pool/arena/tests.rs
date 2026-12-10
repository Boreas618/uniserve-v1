use std::sync::{Arc, Barrier};
use std::time::Duration;

use super::dual::{DetachSnapshot, DualShell};
use super::{Arena, ArenaProtection, Extent};

/// A give-back waits for the launches whose lease reaches its units, and only for those: a
/// launch issued after the extent shrank leases no unit given back. A lease returned on
/// another thread ends the wait.
#[test]
fn a_give_back_waits_for_the_launches_that_lease_its_units() {
    let short = Duration::from_millis(20);
    let extent = Extent::new(64, None);
    let before = extent.lease().unwrap();

    // The arena gives back the units from byte 48: the launch issued before still leases
    // them, one issued after does not.
    extent.set(48);
    let after = extent.lease().unwrap();
    assert!(extent.wait_returned(48, short).is_err());

    let ready = Arc::new(Barrier::new(2));
    let ready_bg = Arc::clone(&ready);
    let returned = std::thread::spawn(move || {
        ready_bg.wait();
        drop(before);
    });
    ready.wait();
    extent.wait_returned(48, Duration::from_secs(10)).unwrap();
    returned.join().unwrap();

    // The later launch's lease ends at the extent: it holds no unit past it.
    extent.wait_returned(48, short).unwrap();
    assert!(extent.wait_returned(40, short).is_err());
    drop(after);
    extent.wait_returned(0, short).unwrap();
}

/// `Arena::classify_range` (the exact bounds check behind `Arena::range`) admits ranges wholly
/// inside mapped sub-arenas or step pages, and refuses `GuardPage` holes, out-of-bounds
/// offsets, and overflowing spans in both single-arena and dual-arena modes.
#[test]
fn arena_classify_range_enforces_single_and_dual_bounds() {
    use proto::config::WriteProtection;

    // Single-arena mode: 4 units of 16 bytes (`region = 64`), 32 bytes of step pages `[64, 96)`.
    let single = Arena::meta(
        4,
        16,
        32,
        ArenaProtection {
            mode: WriteProtection::Off,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
        },
    )
    .unwrap();
    assert_eq!(single.classify_range(0, 64), Some(true));
    assert_eq!(single.classify_range(64, 32), Some(false));
    assert_eq!(single.classify_range(56, 16), None, "straddles region/step");
    assert_eq!(single.classify_range(64, 40), None, "past step pages");
    assert_eq!(single.classify_range(u64::MAX, 2), None, "overflowing span");

    // Dual-arena mode: `[0, region) | GuardPage(guard) | [mut_start, mut_start + region) | step`.
    let dual = Arena::meta(
        4,
        super::super::layout::MAX_ALIGN,
        4096,
        ArenaProtection {
            mode: WriteProtection::Always,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
        },
    )
    .unwrap();
    let region = dual.region_bytes();
    let guard = dual.guard_bytes();
    let mut_start = dual.mut_va_start();
    let step_start = dual.step_va_start();
    assert_eq!(dual.classify_range(0, region), Some(true));
    assert_eq!(dual.classify_range(mut_start, region), Some(true));
    assert_eq!(dual.classify_range(step_start, 4096), Some(false));
    assert_eq!(dual.classify_range(region, guard), None, "inside GuardPage");
    assert_eq!(
        dual.classify_range(region - 16, 32),
        None,
        "straddles ImmutableArena into GuardPage"
    );
    assert_eq!(
        dual.classify_range(mut_start - 16, 32),
        None,
        "straddles GuardPage into MutableArena"
    );
    assert_eq!(dual.classify_range(step_start, 4097), None, "past step end");
    assert_eq!(dual.classify_range(u64::MAX, 1), None, "overflowing span");
}

/// `Extent::wait_ro_returned` drains only launches issued before `ImmutableArena` shrank.
#[test]
fn ro_extent_drains_only_pre_shrink_launches() {
    let short = Duration::from_millis(20);
    let extent = Extent::new(128, None);
    extent.set_ro(64);
    let before = extent.lease().unwrap();

    extent.set_ro(48);
    let after = extent.lease().unwrap();
    assert!(extent.wait_ro_returned(48, short).is_err());

    drop(before);
    extent.wait_ro_returned(48, short).unwrap();
    assert!(extent.wait_ro_returned(32, short).is_err());
    drop(after);
    extent.wait_ro_returned(0, short).unwrap();
}

/// Regression test for `#711` (`RoToRw` -> `rw_held > rw_owned`) and `#726` (`RwToRo` ->
/// `ro_held > ro_owned`): across repeated `Grow` rounds that park restored segments into
/// `free_slots`, `DualShell::plan_restore_parts` skips every `part_index` already retained in
/// `ro_slots`, `rw_slots`, or `free_slots` so Storage Server `put` never triggers
/// `ExclusivePutExists`, while keeping direct mapping (`park == None`) when unmigrated.
#[test]
fn dual_plan_restore_parts_skips_retained_parked_and_foreign_slots() {
    use std::collections::{HashMap, HashSet};

    use crate::storage::exclusive::CacheSegment;
    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, MigrateDir, RetireKind, Subregion};

    let make_shell = |capacity: usize, ro_seed: usize, rw_seed: usize| {
        let mut shell = DualShell {
            pool: DualPool::new(capacity),
            mut_va_start: 1024,
            meta: HashMap::new(),
            next_handle_id: 1,
            ro_runs: Vec::new(),
            rw_runs: Vec::new(),
            ro_table_segments: Vec::new(),
            rw_table_segments: Vec::new(),
            rw_warm_segments: super::split::balanced_dual_rw(capacity as u32),
            rw_demand_segments: 0,
            last_detach: None,
            vmm_in_flight: false,
        };
        let rw_start = shell.pool.rw_start_index();
        for i in 0..ro_seed {
            let seg = CacheSegment {
                epoch: 2,
                ordinal: i as u32,
                units: 1,
            };
            let h = shell.alloc_handle(Subregion::Immutable, seg, i, None);
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: h,
            });
            let _ = shell.pool.next();
        }
        for i in 0..rw_seed {
            let seg = CacheSegment {
                epoch: 2,
                ordinal: i as u32,
                units: 1,
            };
            let h = shell.alloc_handle(Subregion::Mutable, seg, rw_start + i, None);
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: h,
            });
            let _ = shell.pool.next();
        }
        shell
    };

    let park_planned = |shell: &mut DualShell, sub: Subregion, add: u32| -> Vec<usize> {
        let (indices, park) = shell.plan_restore_parts(sub, add);
        let front = park.expect("migrated or parked restore must park into free_slots");
        assert_eq!(front, sub == Subregion::Immutable);
        let rw_start = shell.pool.rw_start_index();
        for &part_index in &indices {
            let slot = match sub {
                Subregion::Immutable => part_index,
                Subregion::Mutable => part_index - rw_start,
            };
            let seg = CacheSegment {
                epoch: 2,
                ordinal: slot as u32,
                units: 1,
            };
            let h = shell.alloc_handle(sub, seg, part_index, None);
            shell
                .pool
                .take(DualPoolInput::AllocateParked { handle: h, front });
            let _ = shell.pool.next();
        }
        indices
    };

    // Case 1 (`#711`): `RoToRw` moves RO segment 0 into `rw_slots` (`ro_held=0, rw_held=4`,
    // `ro_owned=1, rw_owned=3`). Repeated `Mutable` and `Immutable` restores must never reuse
    // an already-retained `part_index`.
    let mut shell = make_shell(8, 1, 3);
    let rw_start = shell.pool.rw_start_index();
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 1,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    assert_eq!((shell.pool.ro_held(), shell.pool.rw_held()), (0, 4));

    assert_eq!(
        park_planned(&mut shell, Subregion::Mutable, 1),
        vec![rw_start + 4]
    );
    assert_eq!(
        park_planned(&mut shell, Subregion::Mutable, 2),
        vec![rw_start + 5, rw_start + 6]
    );
    // `part_index = 0` is still retained inside `rw_slots`, so `Immutable` starts at `1`.
    assert_eq!(park_planned(&mut shell, Subregion::Immutable, 1), vec![1]);
    let unique: HashSet<usize> = shell.meta.values().map(|m| m.1).collect();
    assert_eq!(
        unique.len(),
        shell.meta.len(),
        "every live handle must retain a distinct Storage Server part_index"
    );

    // Case 2 (`#726`): `RwToRo` moves 3 RW segments into `ro_slots` (`ro_held=4, ro_owned=1`).
    // Consecutive `Immutable` grow rounds must advance `part_index` past parked handles.
    let mut shell = make_shell(8, 1, 4);
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RwToRo),
        count: 3,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    assert_eq!((shell.pool.ro_held(), shell.pool.rw_held()), (4, 1));

    assert_eq!(park_planned(&mut shell, Subregion::Immutable, 1), vec![4]);
    assert_eq!(
        park_planned(&mut shell, Subregion::Immutable, 2),
        vec![5, 6]
    );
    let unique: HashSet<usize> = shell.meta.values().map(|m| m.1).collect();
    assert_eq!(unique.len(), shell.meta.len());

    // Case 3: Unmigrated `DualPool` (`!has_foreign && mapped == owned`) keeps the direct
    // mapping fast path (`park == None`).
    let shell = make_shell(8, 2, 2);
    let rw_start = shell.pool.rw_start_index();
    assert_eq!(
        shell.plan_restore_parts(Subregion::Immutable, 2),
        (vec![2, 3], None)
    );
    assert_eq!(
        shell.plan_restore_parts(Subregion::Mutable, 2),
        (vec![rw_start + 2, rw_start + 3], None)
    );

    // Case 4 (`#746` Stage 5): after `RoToRw` migrates an `Immutable`-owned segment into
    // `rw_slots`, parked `Mutable`-owned handles in `free_slots` must never be counted as
    // `Immutable`-owned for `premap_initial_buffers`, while `Immutable`-owned handles pushed
    // to the front ARE counted.
    let mut shell = make_shell(8, 1, 2);
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 1,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    let _ = park_planned(&mut shell, Subregion::Mutable, 2);
    let ro_front_mutable_only = shell
        .pool
        .free_slots()
        .iter()
        .take_while(|h| h.owner == Subregion::Immutable)
        .count();
    assert_eq!(ro_front_mutable_only, 0);
    let _ = park_planned(&mut shell, Subregion::Immutable, 2);
    let ro_front_with_ro = shell
        .pool
        .free_slots()
        .iter()
        .take_while(|h| h.owner == Subregion::Immutable)
        .count();
    assert_eq!(ro_front_with_ro, 2);

    // Case 5 (`#794` wrap-around + `Rehome` + live `rw_demand_segments`):
    // After `RoToRw` migrates high `part_index`es `[4, 5]` into `rw_slots` and `Rehome`
    // transfers their ownership to `Mutable`, `plan_restore_parts(Immutable, add)` wraps
    // around `[0..mapped)` when needed, `ro_table_segments` matches actual `ro_slots`
    // `meta.segment` entries, and `rw_demand_segments` expands `rw_table_segments` while
    // conserving `ro_table_segments.len() + rw_table_segments.len() == capacity`.
    let all_ro: Vec<CacheSegment> = (0..8u32)
        .map(|ordinal| CacheSegment {
            epoch: 2,
            ordinal,
            units: 1,
        })
        .collect();
    let mut shell = make_shell(8, 6, 1);
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 2,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::Rehome {
        target: Subregion::Mutable,
    });
    let _ = shell.pool.next();
    assert_eq!(shell.pool.borrowed_by_peer(Subregion::Immutable), 0);
    assert_eq!(shell.pool.owned_count(Subregion::Immutable), 4);
    assert_eq!(shell.pool.owned_count(Subregion::Mutable), 3);

    // Detach `ro_slots[2..4]` (`part_index`es `2, 3`) and restore 2 new `Immutable` parts:
    // `[4, 5]` are retained by rehomed `Mutable` handles, so `plan_restore_parts` skips them
    // and picks `[2, 3]` (never colliding with `[4, 5]`).
    shell.pool.take(DualPoolInput::Detach {
        subregion: Subregion::Immutable,
        keep_owned: 2,
        bounded_mapped: 2,
        lease_drained: true,
        publish_drained: true,
    });
    let _ = shell.pool.next();
    let live_ids: HashSet<u64> = shell
        .pool
        .ro_slots()
        .iter()
        .chain(shell.pool.rw_slots())
        .chain(shell.pool.free_slots())
        .map(|h| h.handle_id)
        .collect();
    shell.meta.retain(|id, _| live_ids.contains(id));
    let (planned, park) = shell.plan_restore_parts(Subregion::Immutable, 3);
    assert_eq!(planned.len(), 3, "must find all 3 unused RO part_indices");
    assert!(park.is_some());
    assert!(!planned.contains(&4) && !planned.contains(&5));

    // Raising `rw_demand_segments` past the 1-segment writable floor funds `rw_table_segments`
    // directly up to `capacity - ro_owned == 6` while conserving `ro + rw == 8`.
    shell.rw_demand_segments = 5;
    shell.sync_views(&all_ro, 2);
    assert_eq!(shell.rw_table_segments.len(), 5);
    assert_eq!(shell.ro_table_segments.len(), 3);
    assert_eq!(
        shell.ro_table_segments.len() + shell.rw_table_segments.len(),
        8
    );
    assert_eq!(shell.ro_table_segments[0].ordinal, 0);
    assert_eq!(shell.ro_table_segments[1].ordinal, 1);

    // Case 6 (Defect B regression): `sync_views` MUST retain borrowed `Immutable` handles
    // residing in `rw_slots` AND preserve strict append-only creation order across multiple
    // `AllocateParked { front: true }` grow rounds so `grant_held` never shifts or duplicates
    // previously granted Storage Server segment ordinals.
    let all_ro10: Vec<CacheSegment> = (0..10u32)
        .map(|ordinal| CacheSegment {
            epoch: 3,
            ordinal,
            units: 1,
        })
        .collect();
    let mut shell = make_shell(10, 4, 1);
    shell.sync_views(&all_ro10, 3);
    let initial_ordinals: Vec<u32> = shell
        .ro_table_segments
        .iter()
        .take(4)
        .map(|s| s.ordinal)
        .collect();
    assert_eq!(initial_ordinals, vec![0, 1, 2, 3]);

    // Migrate 2 Immutable segments (`[3, 2]`) into `rw_slots` without rehoming: `ro_owned` is
    // still 4, and `ro_table_segments[0..4]` MUST remain `[0, 1, 2, 3]` (not omit `2, 3`).
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 2,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    shell.sync_views(&all_ro10, 3);
    let after_borrow: Vec<u32> = shell
        .ro_table_segments
        .iter()
        .take(shell.pool.owned_count(Subregion::Immutable))
        .map(|s| s.ordinal)
        .collect();
    assert_eq!(after_borrow, vec![0, 1, 2, 3]);

    // Two successive `AllocateParked { front: true }` grow rounds (segments `4..6`, then
    // `6..8`) MUST strictly append `[4, 5]` and `[6, 7]` at indices `4..8` without shifting or
    // reversing `[0, 1, 2, 3]`.
    for batch in [&[4usize, 5][..], &[6usize, 7][..]] {
        let handles: Vec<_> = batch
            .iter()
            .map(|&idx| shell.alloc_handle(Subregion::Immutable, all_ro10[idx], idx, None))
            .collect();
        for handle in handles.into_iter().rev() {
            shell.pool.take(DualPoolInput::AllocateParked {
                handle,
                front: true,
            });
            let _ = shell.pool.next();
        }
        shell.sync_views(&all_ro10, 3);
    }
    let after_grows: Vec<u32> = shell
        .ro_table_segments
        .iter()
        .take(shell.pool.owned_count(Subregion::Immutable))
        .map(|s| s.ordinal)
        .collect();
    assert_eq!(after_grows, vec![0, 1, 2, 3, 4, 5, 6, 7]);
}

/// Partial `SplitRelease::run` failures at Step 0 (before parked release), Step 1 (after
/// parked release), and Step 2/3 (after parking borrowed peer tail + partial chunk unmap)
/// reconcile `DualShell` without losing `free_slots`, `part_index`, or `runs_rw` even after
/// `RoToRw` migrations.
#[test]
fn dual_reconcile_preserves_free_slots_and_metadata_across_partial_release_failures() {
    use std::collections::HashMap;

    use crate::storage::exclusive::{CachePlaneRun, CacheSegment};
    use hlse_core::Machine;
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, Subregion,
    };

    let all_ro: Vec<CacheSegment> = (0..6)
        .map(|ordinal| CacheSegment {
            epoch: 1,
            ordinal,
            units: 32,
        })
        .collect();
    let make_run = |id: u8| CachePlaneRun {
        field: "arena".to_owned(),
        key: storage::Key([id; 32]),
        gpu: [id; 16],
        first: 0,
        count: 32,
        offset: 0,
        bytes: 32 * 65536,
    };

    // Build a shell with:
    // - 3 Immutable handles in `ro_slots` (part_index 0..3, runs 10..13)
    // - 2 Mutable handles in `rw_slots` (part_index 7..9, runs 20..22)
    // - 1 Immutable handle migrated `RoToRw` onto the tail of `rw_slots` (borrowed peer tail!)
    // - 1 Mutable handle parked in `free_slots` (part_index 11, run 30)
    let build_pre_detach = || {
        let mut shell = DualShell {
            pool: DualPool::new(6),
            mut_va_start: 1 << 30,
            meta: HashMap::new(),
            next_handle_id: 1,
            ro_runs: Vec::new(),
            rw_runs: Vec::new(),
            ro_table_segments: Vec::new(),
            rw_table_segments: Vec::new(),
            rw_warm_segments: super::split::balanced_dual_rw(6),
            rw_demand_segments: 0,
            last_detach: None,
            vmm_in_flight: false,
        };
        let rw_start = shell.pool.rw_start_index();
        for (i, &seg) in all_ro.iter().take(4).enumerate() {
            let h = shell.alloc_handle(Subregion::Immutable, seg, i, Some(make_run(10 + i as u8)));
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: h,
            });
            let _ = shell.pool.next();
        }
        let rw_seg = CacheSegment {
            epoch: 2,
            ordinal: 0,
            units: 32,
        };
        let h = shell.alloc_handle(Subregion::Mutable, rw_seg, rw_start, Some(make_run(20)));
        shell.pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: h,
        });
        let _ = shell.pool.next();
        // Add one parked Mutable handle at part_index = rw_start + 3.
        let parked_seg = CacheSegment {
            epoch: 2,
            ordinal: 3,
            units: 32,
        };
        let h_parked = shell.alloc_handle(
            Subregion::Mutable,
            parked_seg,
            rw_start + 3,
            Some(make_run(30)),
        );
        shell.pool.take(DualPoolInput::AllocateParked {
            handle: h_parked,
            front: false,
        });
        let _ = shell.pool.next();

        // Migrate 1 Immutable handle RoToRw so `rw_slots` ends with a borrowed Immutable tail!
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        let _ = shell.pool.next();
        shell.pool.take(DualPoolInput::CompleteRetire);
        let _ = shell.pool.next();
        shell.sync_views(&all_ro, 2);

        // Detach Mutable down to 0 owned: Step 1 releases parked Mutable, Step 2 parks
        // borrowed Immutable tail from `rw_slots`, Step 3 unmaps Mutable slot 0.
        let pre_ro = shell.pool.ro_slots().to_vec();
        let pre_rw = shell.pool.rw_slots().to_vec();
        let pre_free = shell.pool.free_slots().to_vec();
        let pre_meta = shell.meta.clone();
        shell.pool.take(DualPoolInput::Detach {
            subregion: Subregion::Mutable,
            keep_owned: 0,
            bounded_mapped: 0,
            lease_drained: true,
            publish_drained: true,
        });
        let (release_parked_indices, park_tail_count) = match shell.pool.next() {
            Some(DualPoolOutput::Detached {
                release_parked_indices,
                park_tail_count,
                ..
            }) => (release_parked_indices, park_tail_count),
            other => panic!("expected Detached, got {other:?}"),
        };
        assert_eq!(release_parked_indices.len(), 1);
        assert_eq!(park_tail_count, 1);
        shell.last_detach = Some(DetachSnapshot {
            subregion: Subregion::Mutable,
            pre_ro: pre_ro.clone(),
            pre_rw: pre_rw.clone(),
            pre_free: pre_free.clone(),
            post_step2_free: shell.pool.free_slots().to_vec(),
            pre_meta: pre_meta.clone(),
            release_parked_indices,
            park_tail_count,
        });
        (shell, pre_ro, pre_rw, pre_free)
    };

    // Case 1: failure BEFORE Step 1 (e.g. `wait_returned` timeout): all 3 ro, 2 rw, 1 free intact.
    let (mut shell, pre_ro, pre_rw, pre_free) = build_pre_detach();
    shell.reconcile_from_observed(3, 2, 1, &all_ro, 2);
    assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), pre_rw.as_slice());
    assert_eq!(shell.pool.free_slots(), pre_free.as_slice());
    assert_eq!(shell.rw_runs.len(), 2, "runs_rw must be preserved intact");

    // Case 2: failure AFTER Step 1 (parked Mutable released, Step 2 park_tail not yet run).
    let (mut shell, pre_ro, pre_rw, _) = build_pre_detach();
    shell.reconcile_from_observed(3, 2, 0, &all_ro, 2);
    assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), pre_rw.as_slice());
    assert!(shell.pool.free_slots().is_empty());

    // Case 3: failure AFTER Step 2 (borrowed Immutable tail parked in `free_slots`, Step 3
    // failed before unmapping Mutable slot 0).
    let (mut shell, pre_ro, pre_rw, _) = build_pre_detach();
    shell.reconcile_from_observed(3, 1, 1, &all_ro, 2);
    assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), &pre_rw[..1]);
    assert_eq!(shell.pool.free_slots().len(), 1);
    assert_eq!(
        shell.pool.free_slots()[0].owner,
        Subregion::Immutable,
        "borrowed Immutable handle must survive in free_slots with exact metadata"
    );
    assert_eq!(shell.meta[&shell.pool.free_slots()[0].handle_id].1, 3);
    assert_eq!(
        shell.meta[&shell.pool.rw_slots()[0].handle_id]
            .2
            .as_ref()
            .unwrap()
            .key,
        make_run(20).key
    );
}

/// Chunked VMM step pages advance `Extent::step_end` and `Arena::classify_range` strictly with the
/// mapped leading prefix, rejecting accesses into unmapped trailing chunks until mapped.
#[test]
fn chunked_step_pages_bounds_and_extent_advance_monotonically() {
    use proto::config::WriteProtection;

    use super::StepLayout;

    let chunk = super::super::layout::MAX_ALIGN;
    let step_layout = StepLayout {
        total_bytes: 4 * chunk,
        chunk_lengths: vec![chunk; 4],
        initial_chunks: Some(1),
    };
    let arena = Arena::meta_with_step_layout(
        4,
        chunk,
        &step_layout,
        ArenaProtection {
            mode: WriteProtection::Always,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
        },
    )
    .unwrap();

    let step_start = arena.step_va_start();
    let extent = arena.extent();
    assert_eq!(extent.step_end(), step_start + chunk);
    assert_eq!(arena.classify_range(step_start, chunk), Some(false));
    assert_eq!(
        arena.classify_range(step_start + chunk, chunk),
        None,
        "unmapped chunk 1 must be rejected"
    );

    // Demand-map up to 3 chunks: chunks 0..3 accessible, chunk 3 still refused.
    assert!(arena.ensure_step_chunks(3, None).unwrap().is_none());
    assert_eq!(extent.step_end(), step_start + 3 * chunk);
    assert_eq!(arena.classify_range(step_start, 3 * chunk), Some(false));
    assert_eq!(
        arena.classify_range(step_start + 3 * chunk, chunk),
        None,
        "unmapped chunk 3 must remain rejected"
    );

    // Off-worker background handle maps remaining chunk 3 cleanly.
    let handle = arena.step_grow_handle().unwrap();
    let (mapped_now, _) = handle.map_to(4, None, true).unwrap();
    assert_eq!(mapped_now, 1);
    assert_eq!(handle.mapped_chunks(), 4);
    assert_eq!(extent.step_end(), step_start + 4 * chunk);
    assert_eq!(arena.classify_range(step_start, 4 * chunk), Some(false));
    assert_eq!(arena.classify_range(step_start + 4 * chunk, 1), None);

    // Releasing idle step pages (`Drain` idle) must wait for any live `Extent::lease()` (even when
    // KV extent is `0`) to drop before unmapping, then reset `mapped_chunks` to `0` and
    // `Extent::step_end` to `step_start`, while preserving the VA span for transparent re-mapping.
    let zero_extent = Extent::new(0, None);
    let zero_lease = zero_extent.lease().unwrap();
    assert!(
        zero_extent
            .wait_all_returned(Duration::from_millis(5))
            .is_err(),
        "wait_all_returned must also track leases acquired at KV extent 0"
    );
    drop(zero_lease);
    zero_extent
        .wait_all_returned(Duration::from_millis(5))
        .unwrap();

    let active_lease = extent.lease().unwrap();
    let started = Arc::new(Barrier::new(2));
    let (done_tx, done_rx) = crossbeam_channel::bounded(1);
    let release_handle = handle.clone();
    let started_bg = Arc::clone(&started);
    let releaser = std::thread::spawn(move || {
        started_bg.wait();
        let res = release_handle.release_all();
        let _ = done_tx.send(res);
    });
    started.wait();
    assert!(
        matches!(
            done_rx.recv_timeout(Duration::from_millis(20)),
            Err(crossbeam_channel::RecvTimeoutError::Timeout)
        ),
        "release_all must wait for live Extent::lease() before completing"
    );
    drop(active_lease);
    let (released_chunks, released_bytes) = done_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    releaser.join().unwrap();
    assert_eq!(released_chunks, 4);
    assert_eq!(released_bytes, 4 * chunk);
    assert_eq!(handle.mapped_chunks(), 0);
    assert_eq!(handle.mapped_bytes(), 0);
    assert_eq!(extent.step_end(), step_start);
    assert_eq!(
        arena.classify_range(step_start, chunk),
        None,
        "released chunk 0 must be rejected until demand-mapped again"
    );
    // Repeat release is an idempotent no-op.
    assert_eq!(handle.release_all().unwrap(), (0, 0));

    // Re-mapping on demand after rollback restores access monotonically.
    assert!(arena.ensure_step_chunks(2, None).unwrap().is_none());
    assert_eq!(handle.mapped_chunks(), 2);
    assert_eq!(extent.step_end(), step_start + 2 * chunk);
    assert_eq!(arena.classify_range(step_start, 2 * chunk), Some(false));
    assert_eq!(arena.classify_range(step_start + 2 * chunk, chunk), None);

    // Non-prefix residual recovery (Defect 4b): if chunk 0 unmapped while chunks 1 and 3
    // remained mapped after a partial release failure, the published prefix stays `0` (never
    // exposing unmapped chunk 0) while a retry `release_all` scan with `current == 0` still finds
    // and releases residual chunks `[1, 3]`.
    let residual = [false, true, false, true];
    assert_eq!(
        super::split::contiguous_mapped_prefix(4, |i| residual[i]),
        0,
        "hole at chunk 0 must keep published prefix at 0"
    );
    assert_eq!(
        super::split::collect_step_release_chunks(0, 4, |i| residual[i]),
        vec![1, 3],
        "retry release_all with current == 0 must still harvest non-prefix residual chunks"
    );
    assert_eq!(super::split::contiguous_mapped_prefix(4, |i| i < 2), 2);
}

/// `DualShell::sync_views` budgets `rw_table_segments` to its layout-derived `rw_warm_segments`
/// (and live `rw_demand_segments`) instead of statically hoarding 50% of large GPUs in
/// non-shareable `kv_rw`, directing all remaining capacity into zero-copy shareable `kv_ro` while
/// conserving `rw + ro == capacity`.
#[test]
fn dual_shell_sync_views_budgets_working_set_rw_and_expands_on_live_demand() {
    use std::collections::HashMap;

    use crate::storage::exclusive::CacheSegment;
    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, Subregion};

    let capacity = 511usize;
    let mut shell = DualShell {
        pool: DualPool::new(capacity),
        mut_va_start: 1024,
        meta: HashMap::new(),
        next_handle_id: 1,
        ro_runs: Vec::new(),
        rw_runs: Vec::new(),
        ro_table_segments: Vec::new(),
        rw_table_segments: Vec::new(),
        rw_warm_segments: 17,
        rw_demand_segments: 0,
        last_detach: None,
        vmm_in_flight: false,
    };
    let all_ro: Vec<CacheSegment> = (0..capacity as u32)
        .map(|ordinal| CacheSegment {
            epoch: 1,
            ordinal,
            units: 1,
        })
        .collect();
    let rw_start = shell.pool.rw_start_index();
    let h_ro = shell.alloc_handle(Subregion::Immutable, all_ro[0], 0, None);
    shell.pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Immutable,
        handle: h_ro,
    });
    let _ = shell.pool.next();
    for i in 0..5u32 {
        let seg = CacheSegment {
            epoch: 1,
            ordinal: i,
            units: 1,
        };
        let h_rw = shell.alloc_handle(Subregion::Mutable, seg, rw_start + i as usize, None);
        shell.pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: h_rw,
        });
        let _ = shell.pool.next();
    }

    shell.sync_views(&all_ro, 1);
    assert_eq!(shell.rw_table_segments.len(), 17);
    assert_eq!(shell.ro_table_segments.len(), capacity - 17);
    assert_eq!(
        shell.rw_table_segments.len() + shell.ro_table_segments.len(),
        capacity
    );

    // Raising live `rw_demand_segments` expands `rw_table_segments` immediately while conserving
    // total physical segments.
    shell.rw_demand_segments = 40;
    shell.sync_views(&all_ro, 1);
    assert_eq!(shell.rw_table_segments.len(), 40);
    assert_eq!(shell.ro_table_segments.len(), capacity - 40);
}

/// `pre_reclaim_created_bytes` counts newly created `column == 0` segments plus ONLY `create: true`
/// `local: true` `column == 1` step-page chunks, omitting existing shared KV segments and unmapped
/// deferred step-page tail chunks.
#[test]
fn pre_reclaim_counts_only_initially_mapped_local_step_chunks() {
    use platform::SegmentKind;

    use super::split::pre_reclaim_created_bytes;
    use crate::storage::exclusive::{CacheSegment, SegmentPart};
    use crate::storage::pool::segments::PlaneSegment;

    let kv_len = 64u64 << 20;
    let step_len = 1474u64 << 20;
    let parts = vec![
        PlaneSegment {
            segment: CacheSegment {
                epoch: 1,
                ordinal: 0,
                units: 1,
            },
            create: true,
            existing: true,
        },
        PlaneSegment {
            segment: CacheSegment {
                epoch: 2,
                ordinal: 1,
                units: 1,
            },
            create: true,
            existing: false,
        },
    ];
    let mut segment_parts = vec![
        SegmentPart {
            length: kv_len as usize,
            column: 0,
            segment: parts[0].segment,
            create: true,
            kind: SegmentKind::DualReadOnly,
            local: false,
        },
        SegmentPart {
            length: kv_len as usize,
            column: 0,
            segment: parts[1].segment,
            create: true,
            kind: SegmentKind::DualReadOnly,
            local: false,
        },
    ];
    for c in 0..16u32 {
        segment_parts.push(SegmentPart {
            length: step_len as usize,
            column: 1,
            segment: CacheSegment {
                epoch: 2,
                ordinal: c,
                units: 1,
            },
            create: c == 0,
            kind: SegmentKind::ReadWrite,
            local: true,
        });
    }

    assert_eq!(
        pre_reclaim_created_bytes(&parts, &segment_parts),
        kv_len + step_len
    );
}

/// Two-phase `DualShell` VMM preparation (`plan_map_free`, `plan_complete_retire`) keeps live
/// `ro_held`, `rw_held`, `free_held`, and `pending()` strictly unchanged while out-of-lock VMM
/// remapping runs, refuses overlapping VMM mutations while `vmm_in_flight` is set, and advances
/// `DualPool` and derived views atomically only on commit (or restores cleanly on cancel).
#[test]
fn dual_prepare_and_commit_keep_pool_live_prefix_unchanged_until_commit() {
    use std::collections::HashMap;

    use hlse_core::Machine;
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, Subregion,
    };

    use crate::storage::exclusive::CacheSegment;

    let all_ro: Vec<CacheSegment> = (0..6u32)
        .map(|ordinal| CacheSegment {
            epoch: 2,
            ordinal,
            units: 1,
        })
        .collect();
    let mut shell = DualShell {
        pool: DualPool::new(6),
        mut_va_start: 1 << 30,
        meta: HashMap::new(),
        next_handle_id: 1,
        ro_runs: Vec::new(),
        rw_runs: Vec::new(),
        ro_table_segments: Vec::new(),
        rw_table_segments: Vec::new(),
        rw_warm_segments: super::split::balanced_dual_rw(6),
        rw_demand_segments: 0,
        last_detach: None,
        vmm_in_flight: false,
    };
    let rw_start = shell.pool.rw_start_index();
    for (i, &seg) in all_ro.iter().take(2).enumerate() {
        let h = shell.alloc_handle(Subregion::Immutable, seg, i, None);
        shell.pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: h,
        });
        let _ = shell.pool.next();
    }
    let rw_seg = CacheSegment {
        epoch: 2,
        ordinal: 0,
        units: 1,
    };
    let rw_h = shell.alloc_handle(Subregion::Mutable, rw_seg, rw_start, None);
    shell.pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Mutable,
        handle: rw_h,
    });
    let _ = shell.pool.next();
    // Park two handles (one Immutable, one Mutable) into `free_slots`.
    let free_ro = shell.alloc_handle(Subregion::Immutable, all_ro[2], 2, None);
    shell.pool.take(DualPoolInput::AllocateParked {
        handle: free_ro,
        front: true,
    });
    let _ = shell.pool.next();
    let free_rw = shell.alloc_handle(
        Subregion::Mutable,
        CacheSegment {
            epoch: 2,
            ordinal: 1,
            units: 1,
        },
        rw_start + 1,
        None,
    );
    shell.pool.take(DualPoolInput::AllocateParked {
        handle: free_rw,
        front: false,
    });
    let _ = shell.pool.next();
    shell.sync_views(&all_ro, 2);

    // 1. `plan_map_free` leaves live `ro_held`/`rw_held`/`free_held` untouched while in flight.
    let (requested, plan) = shell
        .plan_map_free(Subregion::Mutable, 1)
        .unwrap()
        .expect("free pool has a Mutable handle");
    assert_eq!(requested, 1);
    assert!(matches!(
        plan,
        DualPoolOutput::MapFree {
            ref parked_indices,
            ..
        } if parked_indices.len() == 1
    ));
    assert!(shell.vmm_in_flight);
    assert_eq!(
        (
            shell.pool.ro_held(),
            shell.pool.rw_held(),
            shell.pool.free_held()
        ),
        (2, 1, 2),
        "live mapped extents must not advance before out-of-lock VMM map_parked_indices finishes"
    );
    assert!(
        shell.plan_map_free(Subregion::Immutable, 1).is_err(),
        "overlapping VMM operation must be refused while vmm_in_flight"
    );

    // Commit advances `rw_held` 1 -> 2 and clears `vmm_in_flight`.
    let committed = shell
        .commit_map_free(Subregion::Mutable, requested, &plan, &all_ro, 2)
        .unwrap();
    assert_eq!(committed, 1);
    assert!(!shell.vmm_in_flight);
    assert_eq!(
        (
            shell.pool.ro_held(),
            shell.pool.rw_held(),
            shell.pool.free_held()
        ),
        (2, 2, 1)
    );

    // 2. `BeginRetire(Migrate(RoToRw))` -> drained -> `plan_complete_retire` keeps `pending()`
    //    and pre-remap extents intact until `commit_complete_retire`.
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 1,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();

    let op = shell.plan_complete_retire().unwrap();
    assert!(matches!(op, DualPoolOutput::MoveRange { count: 1, .. }));
    assert!(shell.vmm_in_flight);
    assert!(
        shell.pool.pending().is_some(),
        "pending retire must stay active while out-of-lock move_segments_range executes"
    );
    assert_eq!((shell.pool.ro_held(), shell.pool.rw_held()), (2, 2));

    let (ro, rw) = shell.commit_complete_retire(&all_ro, 2).unwrap();
    assert_eq!((ro, rw), (1, 3));
    assert!(!shell.vmm_in_flight);
    assert!(shell.pool.pending().is_none());
}

/// Regression for MNNVL `E02`/`E04`/`E06` 60s `split.rs:498` self-deadlock:
/// `StepGrowHandle::release_all_within` MUST NOT hold `StepChunkState::gate` while awaiting
/// `Extent::wait_all_returned`, so a concurrent foreground `map_to(..., wait = false)` completes
/// immediately instead of deadlocking behind an in-flight lease, and once the lease drops
/// `release_all_within` unmaps every mapped chunk cleanly.
#[test]
fn step_release_all_drops_gate_while_waiting_for_in_flight_leases() {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Barrier};

    use super::StepLayout;

    let chunk = super::super::layout::MAX_ALIGN;
    let step_layout = StepLayout {
        total_bytes: 4 * chunk,
        chunk_lengths: vec![chunk; 4],
        initial_chunks: Some(1),
    };
    let arena =
        Arena::meta_with_step_layout(4, chunk, &step_layout, ArenaProtection::default()).unwrap();
    let handle = arena.step_grow_handle().expect("chunked step handle");
    let extent = arena.extent();

    // Hold a live forward lease on `extent` so `release_all_within` must wait outside `gate`
    // without ever transiently zeroing `extent.step_end()` or `handle.mapped_chunks()`.
    let lease = extent.lease().expect("live forward lease");
    let step_base = arena.step_va_start();
    assert_eq!(extent.step_end(), step_base + chunk);
    assert_eq!(handle.mapped_chunks(), 1);

    let stop_probe = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_zero_dip = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_probe_bg = Arc::clone(&stop_probe);
    let saw_zero_dip_bg = Arc::clone(&saw_zero_dip);
    let probe_extent = extent.clone();
    let probe_handle = handle.clone();
    let probe = std::thread::spawn(move || {
        while !stop_probe_bg.load(Ordering::Acquire) {
            if probe_extent.step_end() <= step_base || probe_handle.mapped_chunks() == 0 {
                saw_zero_dip_bg.store(true, Ordering::Release);
            }
            std::hint::spin_loop();
        }
    });

    let started = Arc::new(Barrier::new(2));
    let started_bg = Arc::clone(&started);
    let handle_bg = handle.clone();
    let releaser = std::thread::spawn(move || {
        started_bg.wait();
        handle_bg.release_all_within(Duration::from_secs(5))
    });
    started.wait();

    // Wait deterministically until `release_all_within` has dropped `gate` and parked in
    // `Extent::wait_all_returned` before testing concurrent foreground and background `map_to`.
    let wait_enter = std::time::Instant::now();
    while !handle.is_waiting_for_leases() {
        assert!(
            wait_enter.elapsed() < Duration::from_secs(2),
            "release_all_within never entered wait_all_returned"
        );
        std::hint::spin_loop();
    }
    assert_eq!(handle.mapped_chunks(), 1);
    assert_eq!(extent.step_end(), step_base + chunk);

    // Background growth (`wait = true`) must yield cleanly rather than fighting `release_all`.
    assert!(matches!(
        handle.map_to(4, None, true).expect("background yield"),
        (0, None)
    ));

    // Foreground `map_to` acquires `gate` immediately without deadlocking behind `release_all`.
    let map_started = std::time::Instant::now();
    let (mapped_now, _) = handle
        .map_to(3, None, false)
        .expect("foreground map_to must acquire gate immediately without deadlocking");
    assert_eq!(mapped_now, 2);
    assert_eq!(handle.mapped_chunks(), 3);
    assert_eq!(extent.step_end(), step_base + 3 * chunk);
    assert!(
        map_started.elapsed() < Duration::from_millis(500),
        "foreground map_to stalled behind release_all: {:?}",
        map_started.elapsed()
    );

    stop_probe.store(true, Ordering::Release);
    probe.join().expect("probe thread joined");
    assert!(
        !saw_zero_dip.load(Ordering::Acquire),
        "step_end() and mapped_chunks() must never dip to zero while a forward lease is live"
    );

    // Dropping the live forward lease wakes `release_all_within` immediately and unmaps all 3
    // chunks cleanly.
    drop(lease);
    let (released_chunks, released_bytes) = releaser
        .join()
        .expect("releaser thread joined")
        .expect("release_all succeeds once lease returns");
    assert_eq!(released_chunks, 3);
    assert_eq!(released_bytes, 3 * chunk);
    assert_eq!(handle.mapped_chunks(), 0);
    assert_eq!(extent.step_end(), step_base);
}

/// First-principles dual-arena working-set sizing (`dual_rw_working_segments`): derives `kv_rw`
/// directly from `CacheLayout` page sizes, active `slots`, `queue_depth`, and `seg_bytes` without
/// hoarding 50% of large GPUs in idle epoch-private `kv_rw` while covering active hybrid GDN+KV
/// working sets and never starving `kv_ro` on small pools.
#[test]
fn dual_rw_working_segments_sizes_hybrid_and_transformer_without_50_percent_hoarding() {
    use super::split::{balanced_dual_rw, dual_rw_working_segments};
    use crate::storage::context::{ContextLayout, StateField};
    use crate::storage::pool::{CacheLayout, Stored};
    use tensor::DType;

    const SEG_256M: u64 = 256 << 20;

    // Hybrid recurrent + paged-KV layout with two appended classes and one overwritten state class:
    // - 10 full-attention layers of 64-token KV blocks (~640 KiB block)
    // - 1 small auxiliary appended context (~64 KiB block)
    // - 30 recurrent state layers (~15.35 MiB overwritten state block)
    let kv_field = |name: &str, dims: Vec<usize>| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims,
    };
    let gdn_layer = vec![
        StateField {
            name: "conv".to_owned(),
            dtype: DType::BF16,
            dims: vec![3, 2048],
        },
        StateField {
            name: "recurrent".to_owned(),
            dtype: DType::F32,
            dims: vec![8, 128, 128],
        },
    ];
    let hybrid = CacheLayout::new(
        &[
            ContextLayout::appended_planes(
                "kv",
                (0, 0),
                10,
                vec![kv_field("k", vec![2, 128]), kv_field("v", vec![2, 128])],
            ),
            ContextLayout::appended_planes("aux", (0, 0), 1, vec![kv_field("k", vec![2, 256])]),
            ContextLayout::overwritten("gdn", 0, vec![gdn_layer; 30]),
        ],
        64,
        Stored::from(DType::BF16),
    )
    .expect("hybrid layout");

    // 64 active slots on a 533-segment GPU: 17 segments (~4.56 GiB) vs old 266 segments (71.4 GiB).
    assert_eq!(dual_rw_working_segments(&hybrid, 64, 2, SEG_256M, 533), 17);
    // 16 active slots per DP rank (DEP4): 8 segments (~2.15 GiB) vs old 254 segments (68.19 GiB).
    assert_eq!(dual_rw_working_segments(&hybrid, 16, 2, SEG_256M, 508), 8);
    // 128 active slots: 29 segments (~7.78 GiB), still < 6% of a 533-segment GPU.
    assert_eq!(dual_rw_working_segments(&hybrid, 128, 2, SEG_256M, 533), 29);
    // Small pool never starves `kv_ro`: clamped by `balanced_dual_rw(10) == 5`.
    assert_eq!(
        dual_rw_working_segments(&hybrid, 64, 2, SEG_256M, 10),
        balanced_dual_rw(10)
    );
    assert_eq!(dual_rw_working_segments(&hybrid, 64, 2, SEG_256M, 1), 1);
    assert_eq!(dual_rw_working_segments(&hybrid, 64, 2, SEG_256M, 0), 0);

    // Pure appended transformer layout (zero recurrent state): stays minimal (~2 segments) so
    // >99% of HBM feeds shareable `kv_ro`.
    let transformer = CacheLayout::new(
        &[ContextLayout::appended_planes(
            "kv",
            (0, 0),
            8,
            vec![kv_field("k", vec![2, 128]), kv_field("v", vec![2, 128])],
        )],
        64,
        Stored::from(DType::BF16),
    )
    .expect("transformer layout");
    assert_eq!(
        dual_rw_working_segments(&transformer, 128, 2, SEG_256M, 533),
        2
    );
}

/// Regression: when `initial_rw_segments = Some(rw_n)` is supplied (including same-epoch rollback
/// where `defer_shared_prefix = None` and `ro_table` holds `525` of `533` segments), `split` must
/// cap initial `ImmutableArena` mappings at `count - rw_n` (`516`) so `MutableArena` never has
/// its pre-reclaimed working set (`17`) silently truncated.
#[test]
fn dual_ro_create_cap_reserves_initial_rw_budget_on_same_epoch_rollback() {
    use super::split::dual_ro_create_cap;
    use proto::config::WriteProtection;

    let rollback = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: Some(17),
        rw_warm_segments: Some(17),
        defer_shared_prefix: None,
    };
    assert_eq!(dual_ro_create_cap(rollback, 533, 525), 516);

    let standby = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: Some(0),
        rw_warm_segments: Some(17),
        defer_shared_prefix: None,
    };
    assert_eq!(dual_ro_create_cap(standby, 533, 525), 533);

    let tiny = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: Some(1),
        rw_warm_segments: Some(1),
        defer_shared_prefix: None,
    };
    assert_eq!(dual_ro_create_cap(tiny, 1, 1), 0);

    let implicit_warm = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: None,
        rw_warm_segments: Some(17),
        defer_shared_prefix: None,
    };
    assert_eq!(dual_ro_create_cap(implicit_warm, 533, 63), 46);

    let linear = ArenaProtection {
        mode: WriteProtection::Off,
        initial_rw_segments: None,
        rw_warm_segments: None,
        defer_shared_prefix: None,
    };
    assert_eq!(dual_ro_create_cap(linear, 533, 525), 533);
}

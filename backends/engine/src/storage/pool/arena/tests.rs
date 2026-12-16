use std::sync::Arc;
use std::time::Duration;

use super::dual::DualShell;
use super::{Arena, ArenaProtection, Extent};

/// A give-back waits for the launches whose lease reaches its units, and only for those: a
/// launch issued after the extent shrank leases no unit given back. A lease returned on
/// another thread ends the wait, and an epoch `CancelSignal` aborts the wait immediately without
/// any hardcoded timeout.
#[test]
fn a_give_back_waits_for_the_launches_that_lease_its_units() {
    let cancel = std::sync::Arc::new(crate::process::control::host::CancelSignal::default());
    let extent = Extent::new(64, None, Some(std::sync::Arc::clone(&cancel)));
    let before = extent.lease().unwrap();

    // The arena gives back the units from byte 48: the launch issued before still leases
    // them, one issued after does not.
    extent.set(48);
    let after = extent.lease().unwrap();

    // While `before` is live, `wait_returned(48)` blocks until `before` drops.
    let (done_tx, done_rx) = crossbeam_channel::bounded(1);
    let extent_bg = extent.clone();
    let waiter = std::thread::spawn(move || {
        let _ = done_tx.send(extent_bg.wait_returned(48));
    });
    assert!(matches!(
        done_rx.recv_timeout(Duration::from_millis(20)),
        Err(crossbeam_channel::RecvTimeoutError::Timeout)
    ));
    drop(before);
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("wait_returned must wake when pre-shrink lease drops")
        .unwrap();
    waiter.join().unwrap();

    // The later launch's lease ends at the extent (48): it holds no unit past 48.
    extent.wait_returned(48).unwrap();

    // While `after` (end = 48) is live, waiting from 40 aborts immediately on epoch cancellation,
    // even on a thread that never entered any `EpochContext` TLS.
    let extent_cancel = extent.clone();
    let (cancel_tx, cancel_rx) = crossbeam_channel::bounded(1);
    let cancel_waiter = std::thread::spawn(move || {
        let _ = cancel_tx.send(extent_cancel.wait_returned(40));
    });
    assert!(matches!(
        cancel_rx.recv_timeout(Duration::from_millis(20)),
        Err(crossbeam_channel::RecvTimeoutError::Timeout)
    ));
    cancel.trigger();
    let cancelled = cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("wait_returned must wake immediately on epoch cancellation");
    assert!(
        cancelled.is_err(),
        "cancelled wait_returned must return Err"
    );
    cancel_waiter.join().unwrap();

    drop(after);
    extent.wait_returned(0).unwrap();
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
            max_scaled_align: 0,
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
            max_scaled_align: 0,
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

/// `Extent::wait_ro_returned` drains only launches issued before `ImmutableArena` shrank and wakes
/// immediately on epoch cancellation when a pre-shrink launch still holds the tail.
#[test]
fn ro_extent_drains_only_pre_shrink_launches() {
    let cancel = std::sync::Arc::new(crate::process::control::host::CancelSignal::default());
    let extent = Extent::new(128, None, Some(std::sync::Arc::clone(&cancel)));
    extent.set_ro(64);
    let before = extent.lease().unwrap();

    extent.set_ro(48);
    let after = extent.lease().unwrap();

    let (done_tx, done_rx) = crossbeam_channel::bounded(1);
    let extent_bg = extent.clone();
    let waiter = std::thread::spawn(move || {
        let _ = done_tx.send(extent_bg.wait_ro_returned(48));
    });
    assert!(matches!(
        done_rx.recv_timeout(Duration::from_millis(20)),
        Err(crossbeam_channel::RecvTimeoutError::Timeout)
    ));
    drop(before);
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("wait_ro_returned must wake when pre-shrink lease drops")
        .unwrap();
    waiter.join().unwrap();

    extent.wait_ro_returned(48).unwrap();

    let extent_cancel = extent.clone();
    let (cancel_tx, cancel_rx) = crossbeam_channel::bounded(1);
    let cancel_waiter = std::thread::spawn(move || {
        let _ = cancel_tx.send(extent_cancel.wait_ro_returned(32));
    });
    assert!(matches!(
        cancel_rx.recv_timeout(Duration::from_millis(20)),
        Err(crossbeam_channel::RecvTimeoutError::Timeout)
    ));
    cancel.trigger();
    assert!(
        cancel_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("wait_ro_returned must wake immediately on epoch cancellation")
            .is_err()
    );
    cancel_waiter.join().unwrap();

    drop(after);
    extent.wait_ro_returned(0).unwrap();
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
            rw_warm_segments: super::split::max_dual_rw_segments(capacity as u32),
            rw_demand_segments: 0,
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
    // around `[0..mapped)` when needed, `table_segments_for(Immutable)` matches actual `ro_slots`
    // `meta.segment` entries, and `rw_demand_segments` expands `table_segments_for(Mutable)` while
    // conserving `ro_segments.len() + rw_segments.len() == capacity`.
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

    // Raising `rw_demand_segments` past the 1-segment writable floor funds `rw` table segments
    // directly up to `capacity - ro_owned == 6` while conserving `ro + rw == 8`.
    shell.rw_warm_segments = 1;
    shell.rw_demand_segments = 5;
    let rw_table = shell.table_segments_for(Subregion::Mutable, &all_ro, 2);
    let ro_table = shell.table_segments_for(Subregion::Immutable, &all_ro, 2);
    assert_eq!(rw_table.len(), 5);
    assert_eq!(ro_table.len(), 3);
    assert_eq!(ro_table.len() + rw_table.len(), 8);
    assert_eq!(ro_table[0].ordinal, 0);
    assert_eq!(ro_table[1].ordinal, 1);

    // Case 6 (Defect B regression): `table_segments_for` MUST retain borrowed `Immutable` handles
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
    let initial_ordinals: Vec<u32> = shell
        .table_segments_for(Subregion::Immutable, &all_ro10, 3)
        .into_iter()
        .take(4)
        .map(|s| s.ordinal)
        .collect();
    assert_eq!(initial_ordinals, vec![0, 1, 2, 3]);

    // Migrate 2 Immutable segments (`[3, 2]`) into `rw_slots` without rehoming: `ro_owned` is
    // still 4, and `Immutable` table `[0..4]` MUST remain `[0, 1, 2, 3]` (not omit `2, 3`).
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
    let after_borrow: Vec<u32> = shell
        .table_segments_for(Subregion::Immutable, &all_ro10, 3)
        .into_iter()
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
    }
    let after_grows: Vec<u32> = shell
        .table_segments_for(Subregion::Immutable, &all_ro10, 3)
        .into_iter()
        .take(shell.pool.owned_count(Subregion::Immutable))
        .map(|s| s.ordinal)
        .collect();
    assert_eq!(after_grows, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(
        shell.mapped_immutable_count(),
        2,
        "only the 2 ro_slots handles are mapped; rw-borrowed [2, 3] and parked [4..8] must stay past mapped"
    );

    // Case 7 (rank-3 #380 regression): after `RoToRw` migrates segment `2` into `rw_slots` and
    // rehomes it to `Mutable`, Round 1 parks `3` into `free_slots` and `MapFree(Mutable, 1)`
    // routes `3` to `rw_slots`; Round 2 parks `4` into `free_slots` and `MapFree(Immutable, 1)`
    // routes `4` to `ro_slots[2]`. `table_segments_for(Immutable)` MUST expose exact `ro_slots`
    // VA order `[0, 1, 4]` within `[0..mapped]` (never `[0, 1, 3]` or `[0, 1, 2]`), so
    // `grant_held` never poisons `BufferPool::segments` with parked or `rw_slots`-routed segments
    // that later get detached from the Storage Server.
    let mut shell = make_shell(10, 3, 1);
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
    shell.pool.take(DualPoolInput::Rehome {
        target: Subregion::Mutable,
    });
    let _ = shell.pool.next();
    assert_eq!(shell.mapped_immutable_count(), 2);

    // Round 1: park `3` in `free_slots`, verify `mapped` stays 2, then map `3` into `rw_slots`.
    let (parts1, park1) = shell.plan_restore_parts(Subregion::Immutable, 1);
    assert_eq!(parts1, vec![3]);
    assert_eq!(park1, Some(true));
    let h3 = shell.alloc_handle(Subregion::Immutable, all_ro10[3], 3, None);
    shell.pool.take(DualPoolInput::AllocateParked {
        handle: h3,
        front: true,
    });
    let _ = shell.pool.next();
    assert_eq!(shell.mapped_immutable_count(), 2);
    let parked_table = shell.table_segments_for(Subregion::Immutable, &all_ro10, 3);
    assert_eq!(
        parked_table[..shell.mapped_immutable_count() as usize]
            .iter()
            .map(|s| s.ordinal)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );

    shell.pool.take(DualPoolInput::MapFree {
        target: Subregion::Mutable,
        count: 1,
    });
    let _ = shell.pool.next();
    assert_eq!(
        shell.mapped_immutable_count(),
        2,
        "segment 3 routed to rw_slots must not advance mapped_immutable_count"
    );

    // Round 2: park `4` in `free_slots` and pre-map `4` into `ro_slots[2]`.
    let (parts2, park2) = shell.plan_restore_parts(Subregion::Immutable, 1);
    assert_eq!(parts2, vec![4]);
    assert_eq!(park2, Some(true));
    let h4 = shell.alloc_handle(Subregion::Immutable, all_ro10[4], 4, None);
    shell.pool.take(DualPoolInput::AllocateParked {
        handle: h4,
        front: true,
    });
    let _ = shell.pool.next();
    assert_eq!(shell.mapped_immutable_count(), 2);

    shell.pool.take(DualPoolInput::MapFree {
        target: Subregion::Immutable,
        count: 1,
    });
    let _ = shell.pool.next();

    assert_eq!(shell.mapped_immutable_count(), 3);
    let post_map_table = shell.table_segments_for(Subregion::Immutable, &all_ro10, 3);
    assert_eq!(
        post_map_table[..shell.mapped_immutable_count() as usize]
            .iter()
            .map(|s| s.ordinal)
            .collect::<Vec<_>>(),
        vec![0, 1, 4],
        "mapped ro_slots prefix must be [0, 1, 4] in exact VA slot order, excluding rw-borrowed 3"
    );
    // `3` remains in `[mapped..owned]` until rehomed to `Mutable`.
    assert_eq!(shell.pool.owned_count(Subregion::Immutable), 4);
    assert_eq!(post_map_table[3].ordinal, 3);
    assert_eq!(
        post_map_table.len()
            + shell
                .table_segments_for(Subregion::Mutable, &all_ro10, 3)
                .len(),
        10
    );
}

/// Step-page chunks map and release on their own, in any order: `Arena::classify_range` accepts
/// exactly the bytes of mapped chunks, `Extent::step_end` follows the highest mapped chunk, and a
/// released chunk maps again at the same addresses.
#[test]
fn step_chunks_map_and_release_independently_in_any_order() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
                max_scaled_align: 0,
            },
        )
        .unwrap();
        let step_start = arena.step_va_start();
        let extent = arena.extent();
        let handle = arena.step_grow_handle().unwrap();
        let at = |index: u64| step_start + index * chunk;

        assert_eq!(handle.mapped(), vec![0]);
        assert_eq!(extent.step_end(), at(1));

        // Chunk 2 maps without chunk 1: its bytes are reachable, chunk 1's are not.
        assert_eq!(handle.map(background, &[2], None).unwrap(), 1);
        assert_eq!(handle.mapped(), vec![0, 2]);
        assert_eq!(extent.step_end(), at(3));
        assert_eq!(arena.classify_range(at(2), chunk), Some(false));
        assert_eq!(
            arena.classify_range(at(1), chunk),
            None,
            "unmapped chunk 1 is refused"
        );
        assert_eq!(
            arena.classify_range(at(1), 2 * chunk),
            None,
            "a range across an unmapped chunk is refused"
        );

        // Chunk 0 releases while chunk 2 stays: the bound stays at chunk 2's end.
        assert_eq!(handle.release(background, &[0]).unwrap(), (1, chunk));
        assert_eq!(handle.mapped(), vec![2]);
        assert_eq!(handle.mapped_bytes(), chunk);
        assert_eq!(extent.step_end(), at(3));
        assert_eq!(arena.classify_range(at(0), chunk), None);
        assert_eq!(arena.classify_range(at(2), chunk), Some(false));

        // Releasing it again releases nothing; it maps again at the same addresses.
        assert_eq!(handle.release(background, &[0]).unwrap(), (0, 0));
        assert_eq!(handle.map(background, &[0, 3], None).unwrap(), 2);
        assert_eq!(handle.mapped(), vec![0, 2, 3]);
        assert_eq!(extent.step_end(), at(4));

        // Releasing the highest chunk lowers the bound to the next mapped one.
        assert_eq!(handle.release(background, &[3, 2]).unwrap(), (2, 2 * chunk));
        assert_eq!(handle.mapped(), vec![0]);
        assert_eq!(extent.step_end(), at(1));
    });
}

/// A step-chunk release waits for the launches leased before it, and for them alone: a launch
/// leased after the release began does not hold it back, so a worker that keeps launching steps
/// of other rows never delays the release.
#[test]
fn a_step_chunk_release_waits_for_the_launches_before_it_alone() {
    use proto::config::WriteProtection;

    use super::StepLayout;

    let chunk = super::super::layout::MAX_ALIGN;
    let step_layout = StepLayout {
        total_bytes: 2 * chunk,
        chunk_lengths: vec![chunk; 2],
        initial_chunks: None,
    };
    let arena = Arena::meta_with_step_layout(
        2,
        chunk,
        &step_layout,
        ArenaProtection {
            mode: WriteProtection::Off,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
            max_scaled_align: 0,
        },
    )
    .unwrap();
    let extent = arena.extent();
    let handle = arena.step_grow_handle().unwrap();

    let before = extent.lease().unwrap();
    let (done_tx, done_rx) = crossbeam_channel::bounded(1);
    let releasing = handle.clone();
    let releaser = platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let _ = done_tx.send(releasing.release(background, &[1]));
        },
    )
    .expect("the operating system starts a thread");
    assert!(
        matches!(
            done_rx.recv_timeout(Duration::from_millis(50)),
            Err(crossbeam_channel::RecvTimeoutError::Timeout)
        ),
        "the release waits for the launch leased before it"
    );
    // The flag drops before the wait, so a row of the chunk staged from now on is refused.
    assert!(!handle.is_mapped(1));
    let after = extent.lease().unwrap();
    drop(before);
    let released = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("a launch leased after the release began does not hold it back")
        .unwrap();
    releaser.join().unwrap();
    assert_eq!(released, (1, chunk));
    assert_eq!(handle.mapped(), vec![0]);
    drop(after);
}

/// `DualShell::table_segments_for` budgets `Mutable` table segments to its layout-derived
/// `rw_warm_segments` (and live `rw_demand_segments`) instead of statically hoarding 50% of large
/// GPUs in non-shareable `kv_rw`, directing all remaining capacity into zero-copy shareable
/// `kv_ro` while conserving `rw + ro == capacity`.
#[test]
fn dual_shell_table_segments_budgets_working_set_rw_and_expands_on_live_demand() {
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
        rw_warm_segments: 17,
        rw_demand_segments: 0,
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

    let rw_table = shell.table_segments_for(Subregion::Mutable, &all_ro, 1);
    let ro_table = shell.table_segments_for(Subregion::Immutable, &all_ro, 1);
    assert_eq!(rw_table.len(), 17);
    assert_eq!(ro_table.len(), capacity - 17);
    assert_eq!(rw_table.len() + ro_table.len(), capacity);

    // Raising live `rw_demand_segments` expands `Mutable` table segments immediately while
    // conserving total physical segments.
    shell.rw_demand_segments = 40;
    let rw_table = shell.table_segments_for(Subregion::Mutable, &all_ro, 1);
    let ro_table = shell.table_segments_for(Subregion::Immutable, &all_ro, 1);
    assert_eq!(rw_table.len(), 40);
    assert_eq!(ro_table.len(), capacity - 40);
}

/// Regression for deferred same-layout `kv_ro` import when `rw_warm_segments` approaches
/// `capacity` (e.g. 3 GiB explicit arena: `capacity = 12, rw_warm_segments = 11, existing_ro = 5`,
/// opened with `defer_shared_prefix = Some(1)` and `initial_rw = 7`):
/// - before import (`ro_owned = 1, rw_owned = 7, room = 4`), `plan_restore_parts(Immutable, 4)`
///   selects direct slots `[1, 2, 3, 4]` even though `table_segments_for(Immutable)` is capped to
///   length `1` by `rw_warm_segments = 11`;
/// - once `import_shared_segments` commits `[1, 2, 3, 4]`, `ro_owned = 5, rw_owned = 7` causes
///   `table_segments_for` to stabilize at `(ro = 5, rw = 7)` with zero `create_fitting` theft.
#[test]
fn dual_shell_deferred_ro_import_restores_all_predecessor_segments_before_table_targets_settle() {
    use std::collections::HashMap;

    use crate::storage::exclusive::CacheSegment;
    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, Subregion};

    let capacity = 12usize;
    let mut shell = DualShell {
        pool: DualPool::new(capacity),
        mut_va_start: 1024,
        meta: HashMap::new(),
        next_handle_id: 1,
        rw_warm_segments: 11,
        rw_demand_segments: 0,
    };
    let all_ro: Vec<CacheSegment> = (0..capacity as u32)
        .map(|ordinal| CacheSegment {
            epoch: if ordinal < 5 { 1 } else { 2 },
            ordinal,
            units: 1,
        })
        .collect();
    let rw_start = shell.pool.rw_start_index();

    let h_ro0 = shell.alloc_handle(Subregion::Immutable, all_ro[0], 0, None);
    shell.pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Immutable,
        handle: h_ro0,
    });
    let _ = shell.pool.next();
    for i in 0..7u32 {
        let seg = CacheSegment {
            epoch: 2,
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

    // Before deferred import, `table_targets()` caps `ro_target` at `12 - 11 = 1` while `room == 4`.
    assert_eq!(shell.pool.capacity() - shell.pool.total_held(), 4);
    assert_eq!(
        shell
            .table_segments_for(Subregion::Immutable, &all_ro, 2)
            .len(),
        1
    );
    assert_eq!(
        shell.plan_restore_parts(Subregion::Immutable, 4),
        (vec![1, 2, 3, 4], None)
    );

    // Zero-copy importing segments `1..5` commits them directly into `ro_slots` without touching
    // the 7 private `kv_rw` segments.
    let imported: Vec<_> = (1..5usize)
        .map(|slot| shell.alloc_handle(Subregion::Immutable, all_ro[slot], slot, None))
        .collect();
    shell.pool.take(DualPoolInput::Restore {
        subregion: Subregion::Immutable,
        handles: imported,
    });
    let _ = shell.pool.next();

    let ro_table = shell.table_segments_for(Subregion::Immutable, &all_ro, 2);
    let rw_table = shell.table_segments_for(Subregion::Mutable, &all_ro, 2);
    assert_eq!(shell.mapped_immutable_count(), 5);
    assert_eq!(ro_table.len(), 5);
    assert_eq!(rw_table.len(), 7);
    assert_eq!(ro_table[..5], all_ro[..5]);
    assert_eq!(shell.pool.total_held(), capacity);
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
/// remapping runs under `Arena::vmm_gate`, relies solely on `DualPool::pending()` as the retire
/// state flag, and advances `DualPool` and derived views atomically only on commit.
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
        rw_warm_segments: super::split::max_dual_rw_segments(6),
        rw_demand_segments: 0,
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

    // 1. `plan_map_free` leaves live `ro_held`/`rw_held`/`free_held` untouched until commit.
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
    assert_eq!(
        (
            shell.pool.ro_held(),
            shell.pool.rw_held(),
            shell.pool.free_held()
        ),
        (2, 1, 2),
        "live mapped extents must not advance before out-of-lock VMM map_parked_indices finishes"
    );

    // Commit advances `rw_held` 1 -> 2.
    let committed = shell
        .commit_map_free(Subregion::Mutable, requested, &plan)
        .unwrap();
    assert_eq!(committed, 1);
    assert_eq!(
        (
            shell.pool.ro_held(),
            shell.pool.rw_held(),
            shell.pool.free_held()
        ),
        (2, 2, 1)
    );

    // 2. `BeginRetire(Migrate(RoToRw))` -> drained -> `plan_complete_retire` keeps `pending()`
    //    and pre-remap extents intact until `commit_complete_retire`, while `DualPool::pending()`
    //    alone rejects any overlapping `BeginRetire`.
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
    assert!(
        shell.pool.pending().is_some(),
        "pending retire must stay active while out-of-lock move_segments_range executes"
    );
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Park(Subregion::Mutable),
        count: 1,
    });
    assert!(
        matches!(shell.pool.next(), Some(DualPoolOutput::Refused { .. })),
        "DualPool::pending() alone must block overlapping BeginRetire"
    );
    assert_eq!((shell.pool.ro_held(), shell.pool.rw_held()), (2, 2));

    let (ro, rw) = shell.commit_complete_retire().unwrap();
    assert_eq!((ro, rw), (1, 3));
    assert!(shell.pool.pending().is_none());

    // 3. `Arena::vmm_gate()` returns a shared per-rank mutex that serializes concurrent VMM ops
    //    outside `Mutex<KvStorage>`.
    let arena = Arena::meta(4, 1 << 20, 0, ArenaProtection::default()).unwrap();
    let gate_a = arena.vmm_gate();
    let gate_b = arena.vmm_gate();
    let guard = gate_a.lock().unwrap();
    assert!(gate_b.try_lock().is_err());
    drop(guard);
    assert!(gate_b.try_lock().is_ok());
}

/// Regression: releasing chunk 0 waits for any in-flight `Extent::lease()` acquired before the
/// release, yet holds only chunk 0's lock so concurrent off-hotpath `map` of another chunk
/// completes immediately without deadlocking.
#[test]
fn step_release_waits_for_prior_leases_without_blocking_other_chunks() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::{Arc, Barrier};

        use super::StepLayout;

        let chunk = super::super::layout::MAX_ALIGN;
        let step_layout = StepLayout {
            total_bytes: 4 * chunk,
            chunk_lengths: vec![chunk; 4],
            initial_chunks: Some(1),
        };
        let arena =
            Arena::meta_with_step_layout(4, chunk, &step_layout, ArenaProtection::default())
                .unwrap();
        let handle = arena.step_grow_handle().expect("chunked step handle");
        let extent = arena.extent();

        let lease = extent.lease().expect("live forward lease");
        let step_base = arena.step_va_start();
        assert_eq!(extent.step_end(), step_base + chunk);
        assert_eq!(handle.mapped(), vec![0]);

        let started = Arc::new(Barrier::new(2));
        let started_bg = Arc::clone(&started);
        let handle_bg = handle.clone();
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        let releaser = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                started_bg.wait();
                let res = handle_bg.release(background, &[0]);
                let _ = done_tx.send(res);
            },
        )
        .expect("the operating system starts a thread");
        started.wait();

        // Wait until chunk 0's flag is hidden and release is waiting for the prior lease.
        let wait_enter = std::time::Instant::now();
        while handle.is_mapped(0) {
            assert!(
                wait_enter.elapsed() < Duration::from_secs(2),
                "release never hid chunk 0"
            );
            std::hint::spin_loop();
        }
        assert!(
            matches!(
                done_rx.recv_timeout(Duration::from_millis(20)),
                Err(crossbeam_channel::RecvTimeoutError::Timeout)
            ),
            "release must wait for live prior Extent::lease() before completing"
        );

        // Concurrent off-hotpath map of chunk 2 must NOT stall behind chunk 0's release.
        let map_started = std::time::Instant::now();
        assert_eq!(
            handle
                .map(background, &[2], None)
                .expect("mapping another chunk must not block behind chunk 0 release"),
            1
        );
        assert!(
            map_started.elapsed() < Duration::from_millis(500),
            "map stalled behind chunk 0 release: {:?}",
            map_started.elapsed()
        );
        assert_eq!(handle.mapped(), vec![2]);
        assert_eq!(extent.step_end(), step_base + 3 * chunk);

        // Dropping the prior lease unblocks chunk 0's release immediately.
        drop(lease);
        let (released_chunks, released_bytes) = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("release completes once prior lease drops")
            .expect("release succeeds");
        releaser.join().expect("releaser thread joined");
        assert_eq!(released_chunks, 1);
        assert_eq!(released_bytes, chunk);
        assert_eq!(handle.mapped(), vec![2]);
        assert_eq!(extent.step_end(), step_base + 3 * chunk);
    });
}

/// First-principles dual-arena working-set sizing (`dual_rw_working_segments`): derives `kv_rw`
/// directly from `CacheLayout` page sizes, active `slots`, `queue_depth`, and `seg_bytes` without
/// hoarding 50% of large GPUs in idle epoch-private `kv_rw` while covering active hybrid GDN+KV
/// working sets and never starving `kv_ro` on small pools.
#[test]
fn dual_rw_working_segments_sizes_hybrid_and_transformer_without_50_percent_hoarding() {
    use super::split::{dual_rw_working_segments, max_dual_rw_segments};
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
    // Small pool reserves only segment 0 for `ImmutableArena`'s padding unit (`max_dual_rw_segments(10) == 9`),
    // allowing demand to occupy up to 9 writable segments without an artificial 50% cap.
    assert_eq!(
        dual_rw_working_segments(&hybrid, 64, 2, SEG_256M, 10),
        max_dual_rw_segments(10)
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

/// Verifies `dual_ro_create_cap` and the single authoritative `dual_segment_budget` law across
/// explicit `initial_rw_segments` (`open_rank`) and implicit `None` (`KvStorage::open`) paths:
/// - explicit `Some(rw_n)` reserves `count - rw_n` for `ImmutableArena`;
/// - implicit `None` preserves all `existing_ro` shared predecessor segments that fit beside
///   `min_rw = 1` instead of letting `rw_warm_segments` crush `existing_ro`.
#[test]
fn dual_ro_create_cap_reserves_initial_rw_budget_on_same_epoch_rollback() {
    use super::split::{dual_ro_create_cap, dual_segment_budget};
    use proto::config::WriteProtection;

    let rollback = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: Some(8),
        rw_warm_segments: Some(17),
        defer_shared_prefix: None,
        max_scaled_align: 0,
    };
    assert_eq!(dual_ro_create_cap(rollback, 533, 525, 525), 525);

    let standby = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: Some(0),
        rw_warm_segments: Some(17),
        defer_shared_prefix: None,
        max_scaled_align: 0,
    };
    assert_eq!(dual_ro_create_cap(standby, 533, 525, 525), 533);

    let tiny = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: Some(1),
        rw_warm_segments: Some(1),
        defer_shared_prefix: None,
        max_scaled_align: 0,
    };
    assert_eq!(dual_ro_create_cap(tiny, 1, 1, 0), 0);

    let implicit_warm = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: None,
        rw_warm_segments: Some(17),
        defer_shared_prefix: None,
        max_scaled_align: 0,
    };
    assert_eq!(dual_ro_create_cap(implicit_warm, 533, 63, 0), 46);

    // Implicit `KvStorage::open` (`initial_rw_segments = None`) over a tight 3 GiB arena
    // (`count = 12, rw_warm_segments = 11`) with `existing_ro = 5` preserves all 5 shared
    // predecessor segments (`ro_create_cap = 5`, leaving 7 segments for `MutableArena`),
    // matching `open_rank::initial_dual_targets` and `DualShell::table_targets`.
    let implicit_tight_shared = ArenaProtection {
        mode: WriteProtection::Always,
        initial_rw_segments: None,
        rw_warm_segments: Some(11),
        defer_shared_prefix: None,
        max_scaled_align: 0,
    };
    assert_eq!(dual_ro_create_cap(implicit_tight_shared, 12, 12, 5), 5);
    assert_eq!(dual_ro_create_cap(implicit_tight_shared, 12, 12, 12), 11);

    let linear = ArenaProtection {
        mode: WriteProtection::Off,
        initial_rw_segments: None,
        rw_warm_segments: None,
        defer_shared_prefix: None,
        max_scaled_align: 0,
    };
    assert_eq!(dual_ro_create_cap(linear, 533, 525, 525), 533);

    // Exhaustive invariants of the single authoritative `dual_segment_budget` law.
    assert_eq!(dual_segment_budget(0, 0, 0, 10), (0, 0));
    assert_eq!(dual_segment_budget(1, 0, 1, 1), (0, 1));
    assert_eq!(dual_segment_budget(1, 1, 0, 1), (1, 0));
    assert_eq!(dual_segment_budget(12, 5, 1, 11), (5, 7));
    assert_eq!(dual_segment_budget(12, 12, 1, 11), (11, 1));
    assert_eq!(dual_segment_budget(12, 12, 0, 11), (12, 0));
    assert_eq!(dual_segment_budget(12, 10, 4, 11), (8, 4));
    assert_eq!(dual_segment_budget(10, 0, 10, 1), (0, 10));
    assert_eq!(dual_segment_budget(511, 1, 5, 17), (494, 17));
    assert_eq!(dual_segment_budget(511, 1, 5, 40), (471, 40));
}

/// Verifies `#2115` (`max_dual_rw_segments`): dual-arena RW capacity reserves only the 1 padding
/// segment for `ImmutableArena` unit 0 instead of an artificial 50% split cap.
#[test]
fn max_dual_rw_segments_reserves_only_single_immutable_padding_segment() {
    use super::split::max_dual_rw_segments;

    assert_eq!(max_dual_rw_segments(0), 0);
    assert_eq!(max_dual_rw_segments(1), 1);
    assert_eq!(max_dual_rw_segments(2), 1);
    assert_eq!(max_dual_rw_segments(10), 9);
    assert_eq!(max_dual_rw_segments(533), 532);
}

/// Verifies uncommitted `SplitRelease::drop` triggers RAII `cancel_prepared_release` rollback on
/// the owning `KvStorage`, and skips rollback once settled.
#[test]
fn split_release_uncommitted_drop_triggers_raii_rollback_once() {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    use proto::config::WriteProtection;
    use tensor::DType;

    use crate::storage::context::{ContextLayout, StateField};
    use crate::storage::pool::{CacheLayout, KvCacheConfig, KvStorage, StepCounts};

    let kv = ContextLayout::appended_planes(
        "kv",
        (0, 0),
        2,
        vec![
            StateField {
                name: "k".into(),
                dtype: DType::BF16,
                dims: vec![1, 16],
            },
            StateField {
                name: "v".into(),
                dtype: DType::BF16,
                dims: vec![1, 16],
            },
        ],
    );
    let layout = Arc::new(CacheLayout::new(&[kv], 16, DType::BF16).expect("layout"));
    let config = KvCacheConfig {
        layout,
        units: 4,
        unit_bytes: super::super::layout::MAX_ALIGN,
        slots: 2,
        width: 4,
        segments: None,
        step: StepCounts { pages: 0 },
        queue_depth: 1,
        write_protection: WriteProtection::Off,
    };
    let cache = Arc::new(Mutex::new(KvStorage::meta(config).expect("meta cache")));

    // Shrink the arena extent artificially to simulate an uncommitted prepared release, then drop
    // `SplitRelease` without running it and confirm `cancel_prepared_release` restores the extent.
    let full_bytes = service::lock(&cache).arena.extent().bytes();
    assert!(full_bytes > 0);
    service::lock(&cache).arena.extent().set(0);
    assert_eq!(service::lock(&cache).arena.extent().bytes(), 0);
    {
        let mut rel = super::split::SplitRelease {
            planned: Vec::new(),
            pending_work: Mutex::new(Vec::new()),
            in_flight_work: super::InFlightWork::default(),
            cancel: None,
            rollback_cache: None,
            settled: AtomicBool::new(false),
        };
        rel.attach_rollback(&cache);
    }
    assert_eq!(
        service::lock(&cache).arena.extent().bytes(),
        full_bytes,
        "dropping an uncommitted SplitRelease must restore the live extent via RAII rollback"
    );

    // When `settled` is already true, Drop must NOT touch the extent.
    service::lock(&cache).arena.extent().set(0);
    {
        let mut rel = super::split::SplitRelease {
            planned: Vec::new(),
            pending_work: Mutex::new(Vec::new()),
            in_flight_work: super::InFlightWork::default(),
            cancel: None,
            rollback_cache: None,
            settled: AtomicBool::new(true),
        };
        rel.attach_rollback(&cache);
    }
    assert_eq!(
        service::lock(&cache).arena.extent().bytes(),
        0,
        "dropping a settled SplitRelease must not roll back"
    );
}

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
    // - 1 Mutable handle in `rw_slots` (part_index 7, run 20)
    // - 1 Immutable handle migrated `RoToRw` onto the tail of `rw_slots` (borrowed peer tail!)
    // - 1 Mutable handle parked in `free_slots` (part_index 10, run 30)
    let build_pre_detach = || {
        let mut shell = DualShell {
            pool: DualPool::new(6),
            mut_va_start: 1 << 30,
            meta: HashMap::new(),
            next_handle_id: 1,
            rw_warm_segments: super::split::max_dual_rw_segments(6),
            rw_demand_segments: 0,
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

        // Stage BeginDetach(Mutable, keep_owned = 0) on live `shell.pool` while keeping slots
        // uncommitted (matching the staged preview-execute-commit order in `SplitRelease::run`).
        let pre_ro = shell.pool.ro_slots().to_vec();
        let pre_rw = shell.pool.rw_slots().to_vec();
        let pre_free = shell.pool.free_slots().to_vec();
        shell.pool.take(DualPoolInput::BeginDetach {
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
        (shell, pre_ro, pre_rw, pre_free)
    };

    // Case 1: failure BEFORE Step 1 (nothing unmapped or freed): all 3 ro, 2 rw, 1 free intact.
    let (mut shell, pre_ro, pre_rw, pre_free) = build_pre_detach();
    shell.reconcile_from_observed(3, 2, 1);
    assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), pre_rw.as_slice());
    assert_eq!(shell.pool.free_slots(), pre_free.as_slice());
    assert_eq!(
        shell.runs_for(Subregion::Mutable).len(),
        2,
        "runs_rw must be preserved intact"
    );

    // Case 2: failure AFTER Step 1 (parked Mutable released, Step 2 park_tail not yet run).
    let (mut shell, pre_ro, pre_rw, _) = build_pre_detach();
    shell.reconcile_from_observed(3, 2, 0);
    assert_eq!(shell.pool.ro_slots(), pre_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), pre_rw.as_slice());
    assert!(shell.pool.free_slots().is_empty());

    // Case 3: failure AFTER Step 2 (borrowed Immutable tail parked in `free_slots`, Step 3
    // failed before unmapping Mutable slot 0).
    let (mut shell, pre_ro, pre_rw, _) = build_pre_detach();
    shell.reconcile_from_observed(3, 1, 1);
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

/// Verifies `#2212` P0-3 Mechanism B: `plan_unpark` + `commit_unpark` is the exact bit-for-bit
/// inverse of `ParkRange` for both `Mutable` and `Immutable` under mixed ownership (`[M0, I1]`
/// with `free_slots = [M2]` and multi-segment `count = 2`), restoring the exact just-parked
/// handles rather than owner-first `MapFree` reselection.
#[test]
fn plan_unpark_restores_exact_borrowed_handles_bit_for_bit() {
    use std::collections::HashMap;

    use crate::storage::exclusive::CacheSegment;
    use hlse_core::Machine;
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, Subregion,
    };

    let make_seg = |epoch: u64, ordinal: u32| CacheSegment {
        epoch,
        ordinal,
        units: 16,
    };

    // Setup: ro_slots = [I0, I1], rw_slots = [M0, I2, I3] (2 borrowed Immutable handles on rw
    // tail), free_slots = [M2] (1 Mutable handle already parked).
    let mut shell = DualShell {
        pool: DualPool::new(6),
        mut_va_start: 1 << 30,
        meta: HashMap::new(),
        next_handle_id: 1,
        rw_warm_segments: 5,
        rw_demand_segments: 0,
    };
    let rw_start = shell.pool.rw_start_index();
    for i in 0..4 {
        let h = shell.alloc_handle(Subregion::Immutable, make_seg(1, i as u32), i, None);
        shell.pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: h,
        });
        let _ = shell.pool.next();
    }
    let m0 = shell.alloc_handle(Subregion::Mutable, make_seg(2, 0), rw_start, None);
    shell.pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Mutable,
        handle: m0,
    });
    let _ = shell.pool.next();
    let m2 = shell.alloc_handle(Subregion::Mutable, make_seg(2, 2), rw_start + 2, None);
    shell.pool.take(DualPoolInput::AllocateParked {
        handle: m2,
        front: false,
    });
    let _ = shell.pool.next();

    // Migrate 2 Immutable handles onto rw tail so rw_slots = [M0, I3, I2] (borrowed).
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

    // 1. Mutable park(1) -> unpark(1) must restore exact borrowed tail handle (NOT M2).
    let before_ro = shell.pool.ro_slots().to_vec();
    let before_rw = shell.pool.rw_slots().to_vec();
    let before_free = shell.pool.free_slots().to_vec();
    let before_borrowed = shell.pool.borrowed_by_peer(Subregion::Immutable);
    assert_eq!(before_borrowed, 2);

    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Park(Subregion::Mutable),
        count: 1,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    assert_eq!(shell.pool.borrowed_by_peer(Subregion::Immutable), 1);

    let (indices, output) = shell
        .plan_unpark(Subregion::Mutable, 1)
        .unwrap()
        .expect("unpark plan");
    assert_eq!(indices, vec![1], "just-parked Mutable tail sits at back");
    assert!(matches!(
        output,
        DualPoolOutput::MapFree {
            target: Subregion::Mutable,
            count: 1,
            ..
        }
    ));
    assert_eq!(
        shell.commit_unpark(Subregion::Mutable, &indices).unwrap(),
        1
    );
    assert_eq!(shell.pool.ro_slots(), before_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), before_rw.as_slice());
    assert_eq!(shell.pool.free_slots(), before_free.as_slice());
    assert_eq!(
        shell.pool.borrowed_by_peer(Subregion::Immutable),
        before_borrowed
    );

    // 2. Mutable park(2) -> unpark(2) restores both borrowed handles in exact original order.
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Park(Subregion::Mutable),
        count: 2,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    let (indices, _) = shell
        .plan_unpark(Subregion::Mutable, 2)
        .unwrap()
        .expect("unpark 2 plan");
    assert_eq!(indices, vec![2, 1]);
    assert_eq!(
        shell.commit_unpark(Subregion::Mutable, &indices).unwrap(),
        2
    );
    assert_eq!(shell.pool.rw_slots(), before_rw.as_slice());
    assert_eq!(shell.pool.free_slots(), before_free.as_slice());

    // 3. Immutable park(2) -> unpark(2) restores both Immutable tail handles in exact order.
    shell.pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Park(Subregion::Immutable),
        count: 2,
    });
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::ObservePublishDrain);
    let _ = shell.pool.next();
    shell.pool.take(DualPoolInput::CompleteRetire);
    let _ = shell.pool.next();
    let (indices, _) = shell
        .plan_unpark(Subregion::Immutable, 2)
        .unwrap()
        .expect("unpark ro 2 plan");
    assert_eq!(indices, vec![0, 1]);
    assert_eq!(
        shell.commit_unpark(Subregion::Immutable, &indices).unwrap(),
        2
    );
    assert_eq!(shell.pool.ro_slots(), before_ro.as_slice());
    assert_eq!(shell.pool.rw_slots(), before_rw.as_slice());
    assert_eq!(shell.pool.free_slots(), before_free.as_slice());
}

/// Regression: in dual-arena mode (`write_protection = "always"`), `Arena::unit_offset` must
/// align `MutableArena` offsets relative to `mut_va_start` (past the non-unit-multiple
/// `GuardPage`) so `DeviceModel` table-entry `unit` addresses match `DualMapping` segment base
/// addresses rather than landing inside `GuardPage` or shifted by `guard_bytes`.
#[test]
fn dual_arena_unit_offset_aligns_mutable_pages_past_guard_page() {
    use proto::config::WriteProtection;

    let unit_bytes = 256 * 1024 * 1024u64; // 256 MiB per unit
    let units = 4u32;
    let dual = Arena::meta(
        units,
        unit_bytes,
        0,
        ArenaProtection {
            mode: WriteProtection::Always,
            initial_rw_segments: None,
            rw_warm_segments: None,
            defer_shared_prefix: None,
            max_scaled_align: 0,
        },
    )
    .expect("dual meta arena");

    let guard = dual.guard_bytes();
    assert!(guard > 0 && !guard.is_multiple_of(unit_bytes));
    let mut_start = dual.mut_va_start();
    assert_eq!(mut_start, u64::from(units) * unit_bytes + guard);

    // ImmutableArena pages align to multiples of `unit_bytes` from byte 0.
    assert_eq!(dual.unit_offset(0), 0);
    assert_eq!(dual.unit_offset(4096), 0);
    assert_eq!(dual.unit_offset(unit_bytes + 8192), unit_bytes);

    // MutableArena pages align relative to `mut_va_start`, never landing on `GuardPage`.
    assert_eq!(dual.unit_offset(mut_start), mut_start);
    assert_eq!(dual.unit_offset(mut_start + 4096), mut_start);
    assert_eq!(
        dual.unit_offset(mut_start + unit_bytes + 8192),
        mut_start + unit_bytes
    );

    // Meta arenas carry no device base address.
    assert_eq!(dual.unit_address(mut_start + 4096), 0);

    // Single-arena mode aligns directly to multiples of `unit_bytes`.
    let linear =
        Arena::meta(units, unit_bytes, 0, ArenaProtection::default()).expect("linear arena");
    assert_eq!(linear.unit_offset(unit_bytes + 4096), unit_bytes);
}

/// Verifies that [`Extent`] waits consult only the [`CancelSignal`] explicitly bound at
/// construction and ignore whatever [`EpochContext`] cancellation signal happens to be entered in
/// thread-local storage on the waiting thread.
#[test]
fn extent_cancellation_uses_explicit_signal_and_ignores_unrelated_tls_context() {
    use crate::process::control::host::{CancelSignal, EpochContext};

    // Case 1: explicit cancel signal aborts `wait_returned` even while an unrelated non-cancelled
    // `EpochContext` is active in TLS on the waiting thread.
    let explicit_cancel = Arc::new(CancelSignal::default());
    let extent = Extent::new(64, None, Some(Arc::clone(&explicit_cancel)));
    let held = extent.lease().unwrap();
    let extent_bg = extent.clone();
    let (tx1, rx1) = crossbeam_channel::bounded(1);
    let t1 = std::thread::spawn(move || {
        let mut tls = EpochContext::default();
        tls.cancel = Some(Arc::new(CancelSignal::default()));
        let _guard = tls.enter();
        let _ = tx1.send(extent_bg.wait_returned(0));
    });
    assert!(matches!(
        rx1.recv_timeout(Duration::from_millis(20)),
        Err(crossbeam_channel::RecvTimeoutError::Timeout)
    ));
    explicit_cancel.trigger();
    let res = rx1
        .recv_timeout(Duration::from_secs(2))
        .expect("explicit cancel must wake waiter regardless of TLS");
    assert!(res.is_err(), "explicit cancellation must return Err");
    t1.join().unwrap();
    drop(held);

    // Case 2: an `Extent` constructed with `cancel = None` must NOT spuriously abort when the
    // waiting thread has an unrelated already-triggered `CancelSignal` in TLS; it waits cleanly
    // until the lease drops and returns `Ok(())`.
    let uncancellable = Extent::new(64, None, None);
    let held2 = uncancellable.lease().unwrap();
    let uncancellable_bg = uncancellable.clone();
    let (tx2, rx2) = crossbeam_channel::bounded(1);
    let t2 = std::thread::spawn(move || {
        let tls_cancel = Arc::new(CancelSignal::default());
        tls_cancel.trigger();
        let mut tls = EpochContext::default();
        tls.cancel = Some(tls_cancel);
        let _guard = tls.enter();
        let _ = tx2.send(uncancellable_bg.wait_returned(0));
    });
    assert!(matches!(
        rx2.recv_timeout(Duration::from_millis(30)),
        Err(crossbeam_channel::RecvTimeoutError::Timeout)
    ));
    drop(held2);
    rx2.recv_timeout(Duration::from_secs(2))
        .expect("lease drop must wake waiter")
        .expect("unrelated TLS cancel must not fail an uncancellable extent");
    t2.join().unwrap();
}

/// Verifies `DualShell`'s three-phase page relocation on `[o0, o1, B2, o3, B4, o5]`:
/// - `dual_layout` reports exact `peer_borrowed_slots = [2, 4]` and `relocation_aliases = [(5, 2)]`.
/// - Phase 1 (`plan_relocate` + `commit_relocate`) parks borrowed slots 2 and 4, aliases mover 5
///   into hole 2, and keeps `mapped_slots_including_aliases(Mutable) == 6` during Phase 2 so
///   pre-repoint launches can still read old alias sources.
/// - Phase 3 (`plan_complete_retire` + `commit_complete_retire`) emits `Unaliased` for slot 5,
///   clears `pending`, and drops `mapped_slots_including_aliases(Mutable)` to 4 with
///   `peer_borrowed == 0`.
#[test]
fn dual_shell_relocate_plans_aliases_keeps_extent_during_phase_2_and_unaliases_in_phase_3() {
    use std::collections::HashMap;

    use crate::storage::exclusive::CacheSegment;
    use hlse_core::Machine;
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, Subregion,
    };

    let make_seg = |epoch: u64, ordinal: u32| CacheSegment {
        epoch,
        ordinal,
        units: 16,
    };

    let mut shell = DualShell {
        pool: DualPool::new(12),
        mut_va_start: 1 << 30,
        meta: HashMap::new(),
        next_handle_id: 1,
        rw_warm_segments: 6,
        rw_demand_segments: 0,
    };
    let rw_start = shell.pool.rw_start_index();

    // Seed 4 Immutable handles and 2 Mutable handles (`o0`, `o1`).
    for i in 0..4u32 {
        let h = shell.alloc_handle(Subregion::Immutable, make_seg(1, i), i as usize, None);
        shell.pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: h,
        });
        let _ = shell.pool.next();
    }
    for i in 0..2u32 {
        let h = shell.alloc_handle(
            Subregion::Mutable,
            make_seg(2, i),
            rw_start + i as usize,
            None,
        );
        shell.pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: h,
        });
        let _ = shell.pool.next();
    }

    // Build `[o0, o1, B2, o3, B4, o5]` on `rw_slots`:
    // borrow 1 (`B2`), seed `o3`, borrow 1 (`B4`), seed `o5`.
    let borrow_one = |shell: &mut DualShell| {
        shell.pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        while shell.pool.next().is_some() {}
        shell.pool.take(DualPoolInput::ObserveLeaseDrain);
        shell.pool.take(DualPoolInput::ObservePublishDrain);
        shell.pool.take(DualPoolInput::CompleteRetire);
        while shell.pool.next().is_some() {}
    };
    borrow_one(&mut shell);
    let o3 = shell.alloc_handle(Subregion::Mutable, make_seg(2, 2), rw_start + 3, None);
    shell.pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Mutable,
        handle: o3,
    });
    while shell.pool.next().is_some() {}
    borrow_one(&mut shell);
    let o5 = shell.alloc_handle(Subregion::Mutable, make_seg(2, 3), rw_start + 5, None);
    shell.pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Mutable,
        handle: o5,
    });
    while shell.pool.next().is_some() {}

    // Inspect layout from `Immutable` perspective: `rw` has 6 slots with borrowed holes at [2, 4].
    let (borrowed_slots, aliases) = shell.pool.relocation_plan(Subregion::Mutable);
    let layout = crate::storage::pool::info::DualLayout {
        peer_region: 0,
        mapped: shell.pool.ro_held() as u32,
        peer_mapped: shell.pool.rw_held() as u32,
        peer_borrowed: shell.pool.borrowed_by_peer(Subregion::Immutable) as u32,
        peer_borrowed_floor: shell.pool.peer_borrowed_floor(Subregion::Immutable) as u32,
        peer_borrowed_slots: borrowed_slots.into_iter().map(|s| s as u32).collect(),
        peer_relocation_aliases: aliases
            .into_iter()
            .map(|(s, d)| (s as u32, d as u32))
            .collect(),
        parked_owned: shell.pool.parked_owned(Subregion::Immutable) as u32,
        peer_parked_owned: shell.pool.parked_owned(Subregion::Mutable) as u32,
        borrowed_tail: shell.pool.borrowed_tail_count(Subregion::Immutable) as u32,
        owned: shell.pool.owned_count(Subregion::Immutable) as u32,
        seg_units: 16,
    };
    assert_eq!(layout.peer_mapped, 6);
    assert_eq!(layout.peer_borrowed, 2);
    assert_eq!(layout.peer_borrowed_floor, 2);
    assert_eq!(layout.peer_borrowed_slots, vec![2, 4]);
    assert_eq!(layout.peer_relocated_slots(), 4);
    assert_eq!(layout.relocation_aliases(), &[(5, 2)]);

    // Phase 1: plan & commit relocate on `Mutable`.
    let planned = shell.plan_relocate(Subregion::Mutable).unwrap();
    assert_eq!(
        planned,
        DualPoolOutput::Relocated {
            subregion: Subregion::Mutable,
            parked: vec![rw_start + 2, rw_start + 4],
            aliases: vec![(rw_start + 5, rw_start + 2)],
        }
    );
    shell.commit_relocate(Subregion::Mutable, &planned).unwrap();

    // During Phase 2: `rw_held()` is 4, `peer_borrowed` is 0, `pending` is `Relocate(Mutable)`,
    // and `mapped_slots_including_aliases(Mutable)` stays 6 so pre-repoint launches stay valid!
    assert_eq!(shell.pool.rw_held(), 4);
    assert_eq!(shell.pool.borrowed_by_peer(Subregion::Immutable), 0);
    assert_eq!(shell.mapped_slots_including_aliases(Subregion::Mutable), 6);
    assert_eq!(shell.pool.aliases(), &[(5, 2)]);

    // Phase 3: observe lease drain and complete retire -> `Unaliased { slots: [rw_start + 5] }`.
    shell.pool.take(DualPoolInput::ObserveLeaseDrain);
    while shell.pool.next().is_some() {}
    let unaliased = shell
        .plan_complete_retire()
        .expect("complete retire must emit Unaliased");
    assert_eq!(
        unaliased,
        DualPoolOutput::Unaliased {
            subregion: Subregion::Mutable,
            slots: vec![rw_start + 5],
        }
    );
    shell.commit_complete_retire().unwrap();
    assert_eq!(shell.mapped_slots_including_aliases(Subregion::Mutable), 4);
    assert!(shell.pool.aliases().is_empty());
    assert!(shell.pool.pending().is_none());
    assert!(
        shell
            .pool
            .rw_slots()
            .iter()
            .all(|h| h.owner == Subregion::Mutable)
    );
}

/// Verifies that [`Extent::write_lease_at`] enforces the live `ImmutableArena` `ro_bytes` bound
/// and refuses writes once the retiring tail has been shrunk (closing the `Arena::write_lease_at`
/// Extent bypass).
#[test]
fn extent_write_lease_at_enforces_live_ro_extent_bound() {
    let extent = Extent::new(128, None, None);
    // Without backing device storage, `write_lease_at` refuses cleanly before minting a lease.
    let no_storage = extent
        .write_lease_at(0, 64)
        .expect_err("meta extent without storage must refuse write_lease_at");
    assert!(
        matches!(no_storage, crate::error::Error::State(_)),
        "{no_storage:?}"
    );

    // Shrinking `ro_bytes` rejects ranges past the new bound and still tracks live RO leases
    // acquired prior to the shrink until dropped.
    let prior_lease = extent.lease().expect("pre-shrink lease");
    extent.set_ro(64);
    assert!(
        !extent.is_ro_returned(64),
        "prior lease reaching 128 must keep ro_live past 64 non-empty"
    );
    drop(prior_lease);
    assert!(
        extent.is_ro_returned(64),
        "dropping prior lease must mark ImmutableArena drained past 64"
    );
}

/// Regression test for `#867`/`#868` (`ExclusivePutExists` when a successor epoch creates fresh
/// `kv_ro` segments over indices that carried a predecessor's epoch at `Arena::open`, after the
/// predecessor reclaimed them from `BufferPool` while still retaining its own exclusive tensors):
///
/// 1. `RestoreKind::Import` preserves each planned part's predecessor epoch on both `SplitRestore`
///    and committed `Arena` metadata (`dual.meta`, `segments.parts`, `segments.segments`), and is
///    rejected by `SplitRestore::run`.
/// 2. `RestoreKind::Create` re-tags the planned indices to `own_epoch` on `SplitRestore.target`
///    while leaving `Arena` untouched until `commit_restore_subregion` succeeds, is rejected by
///    `SplitRestore::run_import`, and on commit updates `dual.meta`, `segments.parts`, and
///    `segments.segments` for the created indices to `own_epoch` while leaving imported
///    predecessor segments at their predecessor epoch.
/// 3. Single-arena mode follows the same `Import` vs `Create` epoch contract.
#[test]
fn shared_ro_restore_retags_created_segments_to_own_epoch_while_imports_preserve_predecessor_epoch()
{
    use std::collections::HashMap;
    use std::os::fd::OwnedFd;
    use std::sync::Mutex;

    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, SegmentRange, Subregion};
    use platform::{DeviceId, SegmentKind};
    use proto::config::WriteProtection;

    use super::{DeviceArena, RestoreKind, Segments};
    use crate::error::Error;
    use crate::storage::allocation::Storage;
    use crate::storage::exclusive::{CacheSegment, LocalStorage, SegmentPart};

    const PRED_EPOCH: u64 = 11;
    const OWN_EPOCH: u64 = 13;
    const UNIT_BYTES: u64 = 4096;

    platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let make_cpu_storage = || -> Arc<Storage> {
                let file = tempfile::tempfile().expect("create backing tempfile");
                file.set_len(UNIT_BYTES).expect("size backing tempfile");
                let fd: OwnedFd = file.into();
                // `active_units = 0` with `writable = true` mmaps the backing file without touching
                // any CUDA driver API.
                Storage::map_host_units(
                    background,
                    fd,
                    (1, 0, UNIT_BYTES),
                    UNIT_BYTES,
                    DeviceId(0),
                    true,
                )
                .expect("pure-CPU host unit storage")
            };

            // --- Case 1: Dual-arena (`write_protection = "always"`) ---
            // Predecessor epoch 11 left 4 RO segments; successor epoch 13 opened with deferred
            // prefix `0..1` mapped and `1..4` unmapped, plus 4 RW parts at `4..8`.
            let ro_segments: Vec<CacheSegment> = (0..4u32)
                .map(|ordinal| CacheSegment {
                    epoch: PRED_EPOCH,
                    ordinal,
                    units: 1,
                })
                .collect();
            let mut parts: Vec<SegmentPart> = ro_segments
                .iter()
                .copied()
                .map(|segment| SegmentPart {
                    length: UNIT_BYTES as usize,
                    column: 0,
                    segment,
                    create: true,
                    kind: SegmentKind::DualReadOnly,
                    local: false,
                })
                .collect();
            for ordinal in 0..4u32 {
                parts.push(SegmentPart {
                    length: UNIT_BYTES as usize,
                    column: 3,
                    segment: CacheSegment {
                        epoch: OWN_EPOCH,
                        ordinal,
                        units: 1,
                    },
                    create: true,
                    kind: SegmentKind::ReadWrite,
                    local: true,
                });
            }

            let mut shell = DualShell {
                pool: DualPool::new(4),
                mut_va_start: 4 * UNIT_BYTES + 4096,
                meta: HashMap::new(),
                next_handle_id: 1,
                rw_warm_segments: 0,
                rw_demand_segments: 0,
            };
            let seg0 = shell.alloc_handle(Subregion::Immutable, ro_segments[0], 0, None);
            shell.pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: seg0,
            });
            let _ = shell.pool.next();

            let mut dual_arena = Arena {
                units: 4,
                unit_bytes: UNIT_BYTES,
                step_bytes: 0,
                step_grow: None,
                protection: ArenaProtection {
                    mode: WriteProtection::Always,
                    initial_rw_segments: Some(0),
                    rw_warm_segments: Some(0),
                    defer_shared_prefix: Some(1),
                    max_scaled_align: 0,
                },
                guard_bytes: 4096,
                device: Some(DeviceArena {
                    device: DeviceId(0),
                    peers: Vec::new(),
                    storage: make_cpu_storage(),
                    segments: Some(Segments {
                        segments: ro_segments.clone(),
                        own_epoch: OWN_EPOCH,
                        range: SegmentRange::new(4, 1),
                        parts,
                        spares: Vec::new(),
                        dual: Some(shell),
                    }),
                    spares: None,
                    runs: Vec::new(),
                    runs_rw: Vec::new(),
                }),
                extent: Extent::new(UNIT_BYTES, None, None),
                vmm_gate: Arc::new(Mutex::new(())),
            };

            // 1a. Import predecessor segment 1 (predecessor reclaimed 2..4 before settle_warm):
            //     must preserve predecessor epoch 11 and carry `RestoreKind::Import`.
            let import_work = dual_arena
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(2), RestoreKind::Import)
                .expect("prepare import")
                .expect("import work for segment 1");
            assert_eq!(import_work.indices, vec![1]);
            assert_eq!(import_work.kind, RestoreKind::Import);
            assert_eq!(import_work.target.parts[1].segment.epoch, PRED_EPOCH);

            dual_arena
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    import_work.count,
                    import_work.parked(),
                    Some(&import_work.indices),
                    None,
                    RestoreKind::Import,
                )
                .expect("commit import");
            let (table_after_import, held_after_import, mapped_after_import) = dual_arena
                .subregion_segments(Some(Subregion::Immutable))
                .expect("dual immutable table");
            assert_eq!((held_after_import, mapped_after_import), (2, 2));
            assert_eq!(table_after_import[0].epoch, PRED_EPOCH);
            assert_eq!(table_after_import[1].epoch, PRED_EPOCH);

            // 1b. Create fresh segments 2..4: `SplitRestore` must re-tag planned parts 2..4 to
            //     `OWN_EPOCH` while leaving `Arena` untouched before commit (rollback safety), and
            //     `SplitRestore::run_import` must refuse `RestoreKind::Create`.
            let create_work = dual_arena
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(4), RestoreKind::Create)
                .expect("prepare create")
                .expect("create work for segments 2..4");
            assert_eq!(create_work.indices, vec![2, 3]);
            assert_eq!(create_work.kind, RestoreKind::Create);
            assert_eq!(create_work.target.parts[0].segment.epoch, PRED_EPOCH);
            assert_eq!(create_work.target.parts[1].segment.epoch, PRED_EPOCH);
            assert_eq!(create_work.target.parts[2].segment.epoch, OWN_EPOCH);
            assert_eq!(create_work.target.parts[3].segment.epoch, OWN_EPOCH);
            let wrong_import = create_work
                .run_import(background, &LocalStorage::default())
                .expect_err("SplitRestore::run_import must reject RestoreKind::Create");
            assert!(
                matches!(wrong_import, Error::Invariant(_)),
                "{wrong_import:?}"
            );

            // Before commit, `Arena` still holds the pre-commit predecessor epochs (no mutation on
            // failed/rolled-back `SplitRestore::run`).
            {
                let segs = dual_arena
                    .device
                    .as_ref()
                    .unwrap()
                    .segments
                    .as_ref()
                    .unwrap();
                assert_eq!(segs.parts[2].segment.epoch, PRED_EPOCH);
                assert_eq!(segs.parts[3].segment.epoch, PRED_EPOCH);
                assert_eq!(segs.segments[2].epoch, PRED_EPOCH);
                assert_eq!(segs.segments[3].epoch, PRED_EPOCH);
            }

            // After commit, created segments 2..4 carry `OWN_EPOCH` across `dual.meta`,
            // `segments.parts`, and `segments.segments`, while imported 0..2 retain `PRED_EPOCH`.
            dual_arena
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    create_work.count,
                    create_work.parked(),
                    Some(&create_work.indices),
                    None,
                    RestoreKind::Create,
                )
                .expect("commit create");
            let (table_after_create, held_after_create, mapped_after_create) = dual_arena
                .subregion_segments(Some(Subregion::Immutable))
                .expect("dual immutable table after create");
            assert_eq!((held_after_create, mapped_after_create), (4, 4));
            let table_epochs: Vec<u64> = table_after_create.iter().map(|s| s.epoch).collect();
            assert_eq!(
                table_epochs,
                vec![PRED_EPOCH, PRED_EPOCH, OWN_EPOCH, OWN_EPOCH]
            );
            {
                let segs = dual_arena
                    .device
                    .as_ref()
                    .unwrap()
                    .segments
                    .as_ref()
                    .unwrap();
                let part_epochs: Vec<u64> =
                    segs.parts[..4].iter().map(|p| p.segment.epoch).collect();
                let seg_epochs: Vec<u64> = segs.segments.iter().map(|s| s.epoch).collect();
                assert_eq!(
                    part_epochs,
                    vec![PRED_EPOCH, PRED_EPOCH, OWN_EPOCH, OWN_EPOCH]
                );
                assert_eq!(
                    seg_epochs,
                    vec![PRED_EPOCH, PRED_EPOCH, OWN_EPOCH, OWN_EPOCH]
                );
            }

            // --- Case 2: Single-arena (`write_protection = "off"`) ---
            let single_segs: Vec<CacheSegment> = (0..3u32)
                .map(|ordinal| CacheSegment {
                    epoch: PRED_EPOCH,
                    ordinal,
                    units: 1,
                })
                .collect();
            let single_parts: Vec<SegmentPart> = single_segs
                .iter()
                .copied()
                .map(|segment| SegmentPart {
                    length: UNIT_BYTES as usize,
                    column: 0,
                    segment,
                    create: true,
                    kind: SegmentKind::ReadWrite,
                    local: false,
                })
                .collect();
            let mut single_arena = Arena {
                units: 3,
                unit_bytes: UNIT_BYTES,
                step_bytes: 0,
                step_grow: None,
                protection: ArenaProtection {
                    mode: WriteProtection::Off,
                    initial_rw_segments: None,
                    rw_warm_segments: None,
                    defer_shared_prefix: None,
                    max_scaled_align: 0,
                },
                guard_bytes: 0,
                device: Some(DeviceArena {
                    device: DeviceId(0),
                    peers: Vec::new(),
                    storage: make_cpu_storage(),
                    segments: Some(Segments {
                        segments: single_segs,
                        own_epoch: OWN_EPOCH,
                        range: SegmentRange::new(3, 1),
                        parts: single_parts,
                        spares: Vec::new(),
                        dual: None,
                    }),
                    spares: None,
                    runs: Vec::new(),
                    runs_rw: Vec::new(),
                }),
                extent: Extent::new(UNIT_BYTES, None, None),
                vmm_gate: Arc::new(Mutex::new(())),
            };

            let single_import = single_arena
                .prepare_restore_subregion(None, Some(2), RestoreKind::Import)
                .expect("single import prepare")
                .expect("single import work");
            assert_eq!(single_import.kind, RestoreKind::Import);
            assert_eq!(single_import.target.parts[1].segment.epoch, PRED_EPOCH);
            single_arena
                .commit_restore_subregion(None, 2, None, None, None, RestoreKind::Import)
                .expect("single import commit");

            let single_create = single_arena
                .prepare_restore_subregion(None, Some(3), RestoreKind::Create)
                .expect("single create prepare")
                .expect("single create work");
            assert_eq!(single_create.kind, RestoreKind::Create);
            assert_eq!(single_create.target.parts[1].segment.epoch, PRED_EPOCH);
            assert_eq!(single_create.target.parts[2].segment.epoch, OWN_EPOCH);
            single_arena
                .commit_restore_subregion(None, 3, None, None, None, RestoreKind::Create)
                .expect("single create commit");
            let segs = single_arena
                .device
                .as_ref()
                .unwrap()
                .segments
                .as_ref()
                .unwrap();
            assert_eq!(
                segs.parts
                    .iter()
                    .map(|p| p.segment.epoch)
                    .collect::<Vec<_>>(),
                vec![PRED_EPOCH, PRED_EPOCH, OWN_EPOCH]
            );
            assert_eq!(
                segs.segments.iter().map(|s| s.epoch).collect::<Vec<_>>(),
                vec![PRED_EPOCH, PRED_EPOCH, OWN_EPOCH]
            );
        },
    )
    .expect("spawn background thread")
    .join()
    .expect("shared RO restore test thread");
}

/// Regression test for `#989` (`ExclusivePutExists` on `fastvideo-dev-r2` `pid=477173` `epoch=34`
/// when `RestoreKind::Create` crossed `covered` after `b08b895840` re-tagged `epoch` without
/// ensuring collision-free `own_epoch` ordinals):
///
/// 1. Predecessor `ro_table` with a non-monotonic high ordinal (`ro_table[2] = (32, 5)` from
///    `DualPool` `MapFree`, `covered = 4`) followed by `segments::own(34, 6)` at slots `4..6`:
///    growing Round 1 `[2]` then Round 2 `[3, 4, 5]` (crossing `covered = 4`) must assign
///    collision-free own-epoch ordinals `[2, 3, 4, 5]` (never reusing stale ordinal `5` at slot 2
///    and colliding with slot 5) AND update `device.runs` / `Arena::runs_of` keys to the new
///    own-epoch keys.
/// 2. Cross-epoch duplicate ordinals in `ro_table` (`(28, 7)` at slot 1 and `(32, 7)` at slot 2):
///    growing both under `own_epoch = 34` must assign distinct ordinals `[1, 2]` (never two
///    `(34, 7)` segments).
/// 3. Same-epoch rollback/relaunch + `RoToRw` + `Rehome(Mutable)`: imported `(34, 4)` at slot 2
///    migrated and rehomed to `rw_slots` still holds `column == 0` tensor `(34, 4)` in
///    `dual.meta`; growing `part_idx = 4` must skip live ordinal `4` and allocate overflow
///    ordinal `6` (`capacity`).
/// 4. Single-arena same-epoch non-monotonic table (`[(34, 0), (34, 2)]`, `count = 3`): growing
///    slot `2` must allocate overflow ordinal `3` and refresh `runs_of(None)[2].key`.
#[test]
fn shared_ro_create_assigns_unique_own_ordinals_and_refreshes_run_keys() {
    use std::collections::{HashMap, HashSet};
    use std::os::fd::OwnedFd;
    use std::sync::Mutex;

    use hlse_core::Machine;
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, MigrateDir, RetireKind, SegmentRange, Subregion,
    };
    use platform::{DeviceId, SegmentKind};
    use proto::config::WriteProtection;
    use storage::{Key, Scope};

    use super::{ARENA, DeviceArena, RestoreKind, Segments};
    use crate::storage::allocation::Storage;
    use crate::storage::exclusive::{CachePlaneRun, CacheSegment, SegmentPart};

    const OWN_EPOCH: u64 = 34;
    const PRED_EPOCH: u64 = 32;
    const OLDER_EPOCH: u64 = 28;
    const UNIT_BYTES: u64 = 4096;
    const GPU: [u8; 16] = [0x42; 16];

    platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let scope = Scope {
                deployment: "test-deploy".into(),
                group: "model-0".into(),
                rank: 0,
            };
            let key_for = |seg: CacheSegment| -> Key {
                storage::key::exclusive(
                    &scope,
                    &format!("{ARENA}#0/{}", seg.ordinal),
                    UNIT_BYTES,
                    &GPU,
                    seg.epoch,
                )
            };
            let run_for = |first: u32, seg: CacheSegment| -> CachePlaneRun {
                CachePlaneRun {
                    field: format!("{ARENA}/0"),
                    key: key_for(seg),
                    gpu: GPU,
                    first,
                    count: seg.units,
                    offset: 0,
                    bytes: UNIT_BYTES,
                }
            };
            let make_cpu_storage = || -> Arc<Storage> {
                let file = tempfile::tempfile().expect("create backing tempfile");
                file.set_len(UNIT_BYTES).expect("size backing tempfile");
                let fd: OwnedFd = file.into();
                Storage::map_host_units(
                    background,
                    fd,
                    (1, 0, UNIT_BYTES),
                    UNIT_BYTES,
                    DeviceId(0),
                    true,
                )
                .expect("pure-CPU host unit storage")
            };

            let make_dual_arena = |ro_segments: Vec<CacheSegment>, seeded: usize| -> Arena {
                let count = ro_segments.len();
                let mut parts: Vec<SegmentPart> = ro_segments
                    .iter()
                    .copied()
                    .map(|segment| SegmentPart {
                        length: UNIT_BYTES as usize,
                        column: 0,
                        segment,
                        create: true,
                        kind: SegmentKind::DualReadOnly,
                        local: false,
                    })
                    .collect();
                parts.push(SegmentPart {
                    length: 4096,
                    column: 2,
                    segment: CacheSegment {
                        epoch: OWN_EPOCH,
                        ordinal: 0,
                        units: 0,
                    },
                    create: false,
                    kind: SegmentKind::Guard,
                    local: true,
                });
                for ordinal in 0..count as u32 {
                    parts.push(SegmentPart {
                        length: UNIT_BYTES as usize,
                        column: 3,
                        segment: CacheSegment {
                            epoch: OWN_EPOCH,
                            ordinal,
                            units: 1,
                        },
                        create: false,
                        kind: SegmentKind::ReadWrite,
                        local: false,
                    });
                }
                let runs: Vec<CachePlaneRun> = ro_segments
                    .iter()
                    .enumerate()
                    .map(|(i, &seg)| run_for(i as u32, seg))
                    .collect();

                let mut shell = DualShell {
                    pool: DualPool::new(count),
                    mut_va_start: (count as u64) * UNIT_BYTES + 4096,
                    meta: HashMap::new(),
                    next_handle_id: 1,
                    rw_warm_segments: 0,
                    rw_demand_segments: 0,
                };
                for (i, &seg) in ro_segments.iter().enumerate().take(seeded) {
                    let h = shell.alloc_handle(Subregion::Immutable, seg, i, runs.get(i).cloned());
                    shell.pool.take(DualPoolInput::SeedMapped {
                        subregion: Subregion::Immutable,
                        handle: h,
                    });
                    let _ = shell.pool.next();
                }

                Arena {
                    units: count as u32,
                    unit_bytes: UNIT_BYTES,
                    step_bytes: 0,
                    step_grow: None,
                    protection: ArenaProtection {
                        mode: WriteProtection::Always,
                        initial_rw_segments: Some(0),
                        rw_warm_segments: Some(0),
                        defer_shared_prefix: Some(1),
                        max_scaled_align: 0,
                    },
                    guard_bytes: 4096,
                    device: Some(DeviceArena {
                        device: DeviceId(0),
                        peers: Vec::new(),
                        storage: make_cpu_storage(),
                        segments: Some(Segments {
                            segments: ro_segments,
                            own_epoch: OWN_EPOCH,
                            range: SegmentRange::new(count as u32, seeded as u32),
                            parts,
                            spares: Vec::new(),
                            dual: Some(shell),
                        }),
                        spares: None,
                        runs,
                        runs_rw: Vec::new(),
                    }),
                    extent: Extent::new((seeded as u64) * UNIT_BYTES, None, None),
                    vmm_gate: Arc::new(Mutex::new(())),
                }
            };

            // --- Case 1: Exact #989 scenario (`ro_table[2]` holds predecessor ordinal 5 >= covered 4) ---
            let ro_case1 = vec![
                CacheSegment { epoch: PRED_EPOCH, ordinal: 0, units: 1 },
                CacheSegment { epoch: PRED_EPOCH, ordinal: 1, units: 1 },
                CacheSegment { epoch: PRED_EPOCH, ordinal: 5, units: 1 }, // non-monotonic from DualPool MapFree
                CacheSegment { epoch: PRED_EPOCH, ordinal: 3, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 4, units: 1 },  // from segments::own
                CacheSegment { epoch: OWN_EPOCH, ordinal: 5, units: 1 },  // from segments::own
            ];
            let mut arena1 = make_dual_arena(ro_case1, 2);

            // Round 1: create slot 2 (was `(32, 5)`). Must re-tag to `(34, 2)` — NOT `(34, 5)`!
            let r1 = arena1
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(3), RestoreKind::Create)
                .expect("prepare round 1")
                .expect("round 1 work");
            assert_eq!(r1.indices, vec![2]);
            assert_eq!(
                r1.target.parts[2].segment,
                CacheSegment { epoch: OWN_EPOCH, ordinal: 2, units: 1 }
            );
            let r1_keys: Vec<Option<(Key, [u8; 16])>> = r1
                .indices
                .iter()
                .map(|&idx| Some((key_for(r1.target.parts[idx].segment), GPU)))
                .collect();
            arena1
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    r1.count,
                    r1.parked(),
                    Some(&r1.indices),
                    Some(&r1_keys),
                    RestoreKind::Create,
                )
                .expect("commit round 1");

            // Round 2: create slots 3..6 (crossing `covered = 4` into `segments::own` slots 4, 5).
            let r2 = arena1
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(6), RestoreKind::Create)
                .expect("prepare round 2")
                .expect("round 2 work");
            assert_eq!(r2.indices, vec![3, 4, 5]);
            assert_eq!(
                r2.indices
                    .iter()
                    .map(|&idx| (r2.target.parts[idx].segment.epoch, r2.target.parts[idx].segment.ordinal))
                    .collect::<Vec<_>>(),
                vec![(OWN_EPOCH, 3), (OWN_EPOCH, 4), (OWN_EPOCH, 5)]
            );
            let r2_keys: Vec<Option<(Key, [u8; 16])>> = r2
                .indices
                .iter()
                .map(|&idx| Some((key_for(r2.target.parts[idx].segment), GPU)))
                .collect();
            arena1
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    r2.count,
                    r2.parked(),
                    Some(&r2.indices),
                    Some(&r2_keys),
                    RestoreKind::Create,
                )
                .expect("commit round 2");

            let (table1, held1, mapped1) = arena1
                .subregion_segments(Some(Subregion::Immutable))
                .expect("table1");
            assert_eq!((held1, mapped1), (6, 6));
            let pairs1: Vec<(u64, u32)> = table1.iter().map(|s| (s.epoch, s.ordinal)).collect();
            assert_eq!(
                pairs1,
                vec![
                    (PRED_EPOCH, 0),
                    (PRED_EPOCH, 1),
                    (OWN_EPOCH, 2),
                    (OWN_EPOCH, 3),
                    (OWN_EPOCH, 4),
                    (OWN_EPOCH, 5),
                ]
            );
            // Verify `runs_of` reflects the refreshed own-epoch keys (never stale predecessor key).
            let runs1 = arena1.runs_of(Some(Subregion::Immutable));
            assert_eq!(runs1.len(), 6);
            for (slot, (run, &seg)) in runs1.iter().zip(table1.iter()).enumerate() {
                assert_eq!(
                    run.key,
                    key_for(seg),
                    "slot {slot} run key must match committed segment {seg:?}"
                );
            }

            // --- Case 2: Cross-epoch duplicate ordinals in `ro_table` (`(28, 7)` and `(32, 7)`) ---
            let ro_case2 = vec![
                CacheSegment { epoch: OLDER_EPOCH, ordinal: 0, units: 1 },
                CacheSegment { epoch: OLDER_EPOCH, ordinal: 7, units: 1 },
                CacheSegment { epoch: PRED_EPOCH, ordinal: 7, units: 1 },
                CacheSegment { epoch: PRED_EPOCH, ordinal: 3, units: 1 },
            ];
            let mut arena2 = make_dual_arena(ro_case2, 1);
            let w2a = arena2
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(2), RestoreKind::Create)
                .unwrap()
                .unwrap();
            arena2
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    w2a.count,
                    w2a.parked(),
                    Some(&w2a.indices),
                    None,
                    RestoreKind::Create,
                )
                .unwrap();
            let w2b = arena2
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(4), RestoreKind::Create)
                .unwrap()
                .unwrap();
            arena2
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    w2b.count,
                    w2b.parked(),
                    Some(&w2b.indices),
                    None,
                    RestoreKind::Create,
                )
                .unwrap();
            let (table2, _, _) = arena2
                .subregion_segments(Some(Subregion::Immutable))
                .unwrap();
            let own_ords2: Vec<u32> = table2
                .iter()
                .filter(|s| s.epoch == OWN_EPOCH)
                .map(|s| s.ordinal)
                .collect();
            assert_eq!(own_ords2, vec![1, 2, 3]);

            // --- Case 3: Same-epoch relaunch + `RoToRw` + `Rehome(Mutable)` ---
            // Slot 2 holds `(OWN_EPOCH, 4)` on `column == 0`; migrate slot 2 to `rw_slots` and
            // `Rehome` it to `Mutable`, then grow `Immutable` across `part_idx = 4`: must NOT
            // reuse live ordinal `4` (still retained on `column == 0` in `dual.meta`), allocating
            // overflow ordinal `6` (`capacity`) instead.
            let ro_case3 = vec![
                CacheSegment { epoch: OWN_EPOCH, ordinal: 0, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 1, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 4, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 3, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 6, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 5, units: 1 },
            ];
            let mut arena3 = make_dual_arena(ro_case3, 3);
            {
                let dual = arena3
                    .device
                    .as_mut()
                    .unwrap()
                    .segments
                    .as_mut()
                    .unwrap()
                    .dual
                    .as_mut()
                    .unwrap();
                dual.pool.take(DualPoolInput::BeginRetire {
                    kind: RetireKind::Migrate(MigrateDir::RoToRw),
                    count: 1,
                });
                let _ = dual.pool.next();
                dual.pool.take(DualPoolInput::ObserveLeaseDrain);
                let _ = dual.pool.next();
                dual.pool.take(DualPoolInput::ObservePublishDrain);
                let _ = dual.pool.next();
                dual.pool.take(DualPoolInput::CompleteRetire);
                let _ = dual.pool.next();
                dual.pool.take(DualPoolInput::Rehome {
                    target: Subregion::Mutable,
                });
                let _ = dual.pool.next();
            }
            // Now `ro_held == 2` (`part_idx 0, 1`), `rw_held == 1` (`part_idx 2` = `(34, 4)`).
            // Grow `Immutable` by 3 (`part_indices = [3, 4, 5]`, parked into `free_slots`).
            let w3 = arena3
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(5), RestoreKind::Create)
                .unwrap()
                .unwrap();
            assert_eq!(w3.indices, vec![3, 4, 5]);
            assert_eq!(w3.target.parts[3].segment.ordinal, 3);
            assert_eq!(
                w3.target.parts[4].segment.ordinal, 6,
                "part_idx 4 must skip ordinal 4 still live in rehomed rw_slots handle"
            );
            assert_eq!(w3.target.parts[5].segment.ordinal, 5);
            arena3
                .commit_restore_subregion(
                    Some(Subregion::Immutable),
                    w3.count,
                    w3.parked(),
                    Some(&w3.indices),
                    None,
                    RestoreKind::Create,
                )
                .unwrap();
            let live_ro_ords: Vec<u32> = {
                let segs = arena3
                    .device
                    .as_ref()
                    .unwrap()
                    .segments
                    .as_ref()
                    .unwrap();
                segs.dual
                    .as_ref()
                    .unwrap()
                    .meta
                    .values()
                    .filter(|(_, p, _)| segs.parts[*p].column == 0)
                    .map(|(s, _, _)| s.ordinal)
                    .collect()
            };
            let unique_ro: HashSet<u32> = live_ro_ords.iter().copied().collect();
            assert_eq!(
                unique_ro.len(),
                live_ro_ords.len(),
                "all live column-0 handles (including rehomed) must have unique ordinals: {live_ro_ords:?}"
            );

            // --- Case 4: Single-arena same-epoch non-monotonic table + `runs_of` refresh ---
            let single_segs = vec![
                CacheSegment { epoch: OWN_EPOCH, ordinal: 0, units: 1 },
                CacheSegment { epoch: OWN_EPOCH, ordinal: 2, units: 1 },
                CacheSegment { epoch: PRED_EPOCH, ordinal: 2, units: 1 },
            ];
            let single_parts: Vec<SegmentPart> = single_segs
                .iter()
                .copied()
                .map(|segment| SegmentPart {
                    length: UNIT_BYTES as usize,
                    column: 0,
                    segment,
                    create: true,
                    kind: SegmentKind::ReadWrite,
                    local: false,
                })
                .collect();
            let single_runs: Vec<CachePlaneRun> = single_segs
                .iter()
                .enumerate()
                .map(|(i, &seg)| run_for(i as u32, seg))
                .collect();
            let mut single = Arena {
                units: 3,
                unit_bytes: UNIT_BYTES,
                step_bytes: 0,
                step_grow: None,
                protection: ArenaProtection {
                    mode: WriteProtection::Off,
                    initial_rw_segments: None,
                    rw_warm_segments: None,
                    defer_shared_prefix: None,
                    max_scaled_align: 0,
                },
                guard_bytes: 0,
                device: Some(DeviceArena {
                    device: DeviceId(0),
                    peers: Vec::new(),
                    storage: make_cpu_storage(),
                    segments: Some(Segments {
                        segments: single_segs,
                        own_epoch: OWN_EPOCH,
                        range: SegmentRange::new(3, 2),
                        parts: single_parts,
                        spares: Vec::new(),
                        dual: None,
                    }),
                    spares: None,
                    runs: single_runs,
                    runs_rw: Vec::new(),
                }),
                extent: Extent::new(2 * UNIT_BYTES, None, None),
                vmm_gate: Arc::new(Mutex::new(())),
            };
            let sw = single
                .prepare_restore_subregion(None, Some(3), RestoreKind::Create)
                .unwrap()
                .unwrap();
            assert_eq!(
                sw.target.parts[2].segment,
                CacheSegment { epoch: OWN_EPOCH, ordinal: 3, units: 1 },
                "single-arena create must avoid ordinal 2 already live at slot 1"
            );
            let sw_keys = vec![Some((key_for(sw.target.parts[2].segment), GPU))];
            single
                .commit_restore_subregion(None, 3, None, None, Some(&sw_keys), RestoreKind::Create)
                .unwrap();
            let sruns = single.runs_of(None);
            assert_eq!(sruns.len(), 3);
            assert_eq!(
                sruns[2].key,
                key_for(CacheSegment { epoch: OWN_EPOCH, ordinal: 3, units: 1 })
            );
        },
    )
    .expect("spawn background thread")
    .join()
    .expect("shared RO ordinal uniqueness test thread");
}

/// `InFlightWork::wait_empty` returns immediately when empty, wakes as soon as the last
/// `InFlightWorkGuard` drops on a background completion thread (modeling `cuda-reclaim-pa`),
/// and aborts promptly when `CancelSignal` fires.
#[test]
fn in_flight_work_wait_empty_wakes_on_async_guard_drop_and_on_cancel() {
    use std::sync::{Arc, Barrier};

    use crate::process::control::host::CancelSignal;

    use super::InFlightWork;

    let work = InFlightWork::default();
    assert!(work.is_empty());
    work.wait_empty(None)
        .expect("empty tracker returns immediately");

    // 1. Blocks while a guard is held and wakes as soon as a background thread drops it.
    let guard = work.enter();
    assert!(!work.is_empty());

    let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
    let started = Arc::new(Barrier::new(2));
    let started_bg = Arc::clone(&started);
    let work_bg = work.clone();
    let cancel_bg = Arc::clone(&cancel);
    let (done_tx, done_rx) = crossbeam_channel::bounded(1);
    let waiter = std::thread::spawn(move || {
        started_bg.wait();
        let res = work_bg.wait_empty(Some(&cancel_bg));
        let _ = done_tx.send(res);
    });
    started.wait();

    assert!(
        matches!(
            done_rx.recv_timeout(Duration::from_millis(20)),
            Err(crossbeam_channel::RecvTimeoutError::Timeout)
        ),
        "wait_empty must block while an InFlightWorkGuard is live"
    );

    drop(guard);
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("wait_empty wakes once background guard drops")
        .expect("wait_empty succeeds");
    waiter.join().expect("waiter thread joined");
    assert!(work.is_empty());

    // 2. Aborts promptly when `CancelSignal` fires while a guard is still held.
    let _stuck_guard = work.enter();
    let started = Arc::new(Barrier::new(2));
    let started_bg = Arc::clone(&started);
    let work_bg = work.clone();
    let cancel_bg = Arc::clone(&cancel);
    let (cancel_tx, cancel_rx) = crossbeam_channel::bounded(1);
    let waiter = std::thread::spawn(move || {
        started_bg.wait();
        let res = work_bg.wait_empty(Some(&cancel_bg));
        let _ = cancel_tx.send(res);
    });
    started.wait();

    cancel.trigger();
    let cancelled = cancel_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("wait_empty wakes on cancel");
    assert!(cancelled.is_err(), "cancelled wait_empty must return Err");
    waiter.join().expect("cancelled waiter thread joined");
}

/// Regression: `StepGrowHandle::release` completes without worker polling once async completion
/// drops the `Extent` `Launched` lease and `InFlightWorkGuard` (modeling `KvStorage::retain_work`
/// parking recorded events on `cuda-reclaim-pa` while all workers are idle after `Drain`).
#[test]
fn step_grow_handle_release_completes_when_async_work_drops_extent_lease_without_worker_polling() {
    platform::background::run(platform::Admission::Immediate, |_background| {
        use std::sync::{Arc, Barrier};

        use super::{InFlightWork, StepLayout};

        let chunk = super::super::layout::MAX_ALIGN;
        let step_layout = StepLayout {
            total_bytes: 2 * chunk,
            chunk_lengths: vec![chunk; 2],
            initial_chunks: Some(1),
        };
        let arena =
            Arena::meta_with_step_layout(4, chunk, &step_layout, ArenaProtection::default())
                .unwrap();
        let handle = arena.step_grow_handle().expect("chunked step handle");
        let extent = arena.extent();
        let in_flight = InFlightWork::default();

        // Simulate `retain_work`: an async GPU operation holds both an `Extent` `Launched` lease
        // and an `InFlightWorkGuard` inside a parked event; no worker thread polls it after Drain.
        let async_work = (extent.lease().expect("launched lease"), in_flight.enter());
        assert!(!in_flight.is_empty());

        let started = Arc::new(Barrier::new(2));
        let started_bg = Arc::clone(&started);
        let handle_bg = handle.clone();
        let (done_tx, done_rx) = crossbeam_channel::bounded(1);
        let releaser = platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                started_bg.wait();
                let res = handle_bg.release(background, &[0]);
                let _ = done_tx.send(res);
            },
        )
        .expect("spawn step releaser");
        started.wait();

        // Wait until chunk 0 is hidden and release is parked inside `wait_launched_before(mark)`.
        let wait_enter = std::time::Instant::now();
        while handle.is_mapped(0) {
            assert!(
                wait_enter.elapsed() < Duration::from_secs(2),
                "release never hid chunk 0"
            );
            std::hint::spin_loop();
        }
        assert!(
            matches!(
                done_rx.recv_timeout(Duration::from_millis(20)),
                Err(crossbeam_channel::RecvTimeoutError::Timeout)
            ),
            "release must block until the prior async work completes"
        );

        // Background completion thread (modeling `cuda-reclaim-pa`) drops the parked leases
        // with zero worker-thread polling.
        std::thread::spawn(move || drop(async_work))
            .join()
            .expect("completion thread joined");

        let (released_chunks, released_bytes) = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("release unblocks as soon as async completion drops the leases")
            .expect("release succeeds");
        releaser.join().expect("releaser thread joined");
        assert_eq!((released_chunks, released_bytes), (1, chunk));
        assert!(in_flight.is_empty());
        in_flight
            .wait_empty(extent.cancel())
            .expect("in-flight tracker drained");
    });
}

/// Regression for `#1282` (`L80934` `invalid argument: segment 154 is mapped already`):
/// when `DualShell::plan_restore_parts` wraps around into `[0..mapped)` to pick an unused lower
/// `part_index` for a parked restore (because upper `part_index`es `[mapped..capacity)` are still
/// retained by live rehomed handles in `dual.meta`), `SplitRestore::vmm_slots` must stay strictly
/// inside the unmapped `DualVmm` suffix `[base_idx + mapped..base_idx + capacity)` rather than
/// mapping onto an already-mapped virtual slot `< base_idx + mapped`.
#[test]
fn split_restore_parked_wrap_around_uses_unmapped_vmm_slots() {
    use std::collections::HashMap;
    use std::os::fd::OwnedFd;
    use std::sync::Mutex;

    use hlse_core::Machine;
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, MigrateDir, RetireKind, SegmentRange, Subregion,
    };
    use platform::{DeviceId, SegmentKind};
    use proto::config::WriteProtection;
    use storage::{Key, Scope};

    use super::{ARENA, DeviceArena, RestoreKind, Segments};
    use crate::storage::allocation::Storage;
    use crate::storage::exclusive::{CachePlaneRun, CacheSegment, SegmentPart};

    const OWN_EPOCH: u64 = 34;
    const UNIT_BYTES: u64 = 4096;
    const GPU: [u8; 16] = [0x42; 16];
    const CAPACITY: usize = 6;

    platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let scope = Scope {
                deployment: "test-deploy".into(),
                group: "model-0".into(),
                rank: 0,
            };
            let key_for = |seg: CacheSegment| -> Key {
                storage::key::exclusive(
                    &scope,
                    &format!("{ARENA}#0/{}", seg.ordinal),
                    UNIT_BYTES,
                    &GPU,
                    seg.epoch,
                )
            };
            let run_for = |first: u32, seg: CacheSegment| -> CachePlaneRun {
                CachePlaneRun {
                    field: format!("{ARENA}/0"),
                    key: key_for(seg),
                    gpu: GPU,
                    first,
                    count: seg.units,
                    offset: 0,
                    bytes: UNIT_BYTES,
                }
            };
            let file = tempfile::tempfile().expect("create backing tempfile");
            file.set_len(UNIT_BYTES).expect("size backing tempfile");
            let fd: OwnedFd = file.into();
            let cpu_storage = Storage::map_host_units(
                background,
                fd,
                (1, 0, UNIT_BYTES),
                UNIT_BYTES,
                DeviceId(0),
                true,
            )
            .expect("pure-CPU host unit storage");

            let ro_segments: Vec<CacheSegment> = (0..CAPACITY as u32)
                .map(|ordinal| CacheSegment {
                    epoch: OWN_EPOCH,
                    ordinal,
                    units: 1,
                })
                .collect();
            let mut parts: Vec<SegmentPart> = ro_segments
                .iter()
                .copied()
                .map(|segment| SegmentPart {
                    length: UNIT_BYTES as usize,
                    column: 0,
                    segment,
                    create: true,
                    kind: SegmentKind::DualReadOnly,
                    local: false,
                })
                .collect();
            parts.push(SegmentPart {
                length: 4096,
                column: 2,
                segment: CacheSegment {
                    epoch: OWN_EPOCH,
                    ordinal: 0,
                    units: 0,
                },
                create: false,
                kind: SegmentKind::Guard,
                local: true,
            });
            for ordinal in 0..CAPACITY as u32 {
                parts.push(SegmentPart {
                    length: UNIT_BYTES as usize,
                    column: 3,
                    segment: CacheSegment {
                        epoch: OWN_EPOCH,
                        ordinal,
                        units: 1,
                    },
                    create: false,
                    kind: SegmentKind::ReadWrite,
                    local: false,
                });
            }
            let runs: Vec<CachePlaneRun> = ro_segments
                .iter()
                .enumerate()
                .map(|(i, &seg)| run_for(i as u32, seg))
                .collect();

            let mut shell = DualShell {
                pool: DualPool::new(CAPACITY),
                mut_va_start: (CAPACITY as u64) * UNIT_BYTES + 4096,
                meta: HashMap::new(),
                next_handle_id: 1,
                rw_warm_segments: 0,
                rw_demand_segments: 0,
            };
            for (i, &seg) in ro_segments.iter().enumerate().take(5) {
                let h = shell.alloc_handle(Subregion::Immutable, seg, i, runs.get(i).cloned());
                shell.pool.take(DualPoolInput::SeedMapped {
                    subregion: Subregion::Immutable,
                    handle: h,
                });
                let _ = shell.pool.next();
            }

            // Migrate `ro_slots[4]` (`part_idx = 4`) to `rw_slots` and `Rehome` it to `Mutable`,
            // leaving `ro_slots` with `mapped = 4` (`part_idx = 0, 1, 2, 3`) and `rw_slots` with
            // `part_idx = 4`.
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
            shell.pool.take(DualPoolInput::Rehome {
                target: Subregion::Mutable,
            });
            let _ = shell.pool.next();

            // Re-tag `ro_slots[2]` to hold `part_idx = 5` (simulating a parked/rehomed upper part
            // mapped into lower VMM slot 2), so upper parts `[4, 5]` are both in `used_parts`
            // while `part_idx = 2` is free and strictly `< mapped = 4`.
            let slot2_id = shell.pool.ro_slots()[2].handle_id;
            shell.meta.get_mut(&slot2_id).unwrap().1 = 5;
            assert_eq!(shell.pool.ro_held(), 4);

            let arena = Arena {
                units: CAPACITY as u32,
                unit_bytes: UNIT_BYTES,
                step_bytes: 0,
                step_grow: None,
                protection: ArenaProtection {
                    mode: WriteProtection::Always,
                    initial_rw_segments: Some(0),
                    rw_warm_segments: Some(0),
                    defer_shared_prefix: Some(1),
                    max_scaled_align: 0,
                },
                guard_bytes: 4096,
                device: Some(DeviceArena {
                    device: DeviceId(0),
                    peers: Vec::new(),
                    storage: cpu_storage,
                    segments: Some(Segments {
                        segments: ro_segments,
                        own_epoch: OWN_EPOCH,
                        range: SegmentRange::new(CAPACITY as u32, 4),
                        parts,
                        spares: Vec::new(),
                        dual: Some(shell),
                    }),
                    spares: None,
                    runs,
                    runs_rw: Vec::new(),
                }),
                extent: Extent::new(4 * UNIT_BYTES, None, None),
                vmm_gate: Arc::new(Mutex::new(())),
            };

            let restore = arena
                .prepare_restore_subregion(Some(Subregion::Immutable), Some(5), RestoreKind::Create)
                .unwrap()
                .expect("wrap-around restore must plan 1 segment");
            assert_eq!(
                restore.parked(),
                Some(true),
                "wrap-around restore must park into free_slots"
            );
            assert_eq!(
                restore.indices,
                vec![2],
                "free Storage Server part_index wraps around to unused lower part 2"
            );
            assert_eq!(
                restore.vmm_slots,
                vec![4],
                "DualVmm staging slot must stay strictly in unmapped [mapped=4..capacity=6), never mapped slot 2"
            );
        },
    )
    .expect("background join");
}

/// Opportunistic `StepGrowHandle::map_try_skip` (used by background `grow_step_pages`) skips any
/// chunk whose per-chunk mutex is already held by an in-flight `map_step_chunks` job instead of
/// blocking `Lane::Serial` behind a Storage Server reclaim wait, while still mapping uncontended
/// chunks.
#[test]
fn step_grow_handle_map_try_skip_skips_contended_chunk_without_blocking() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use super::StepLayout;

        let chunk = super::super::layout::MAX_ALIGN;
        let step_layout = StepLayout {
            total_bytes: 4 * chunk,
            chunk_lengths: vec![chunk; 4],
            initial_chunks: Some(1),
        };
        let arena =
            Arena::meta_with_step_layout(8, chunk, &step_layout, ArenaProtection::default())
                .unwrap();
        let handle = arena.step_grow_handle().expect("chunked step handle");
        assert!(handle.is_mapped(0));
        assert!(!handle.is_mapped(1));
        assert!(!handle.is_mapped(2));

        // Simulate an in-flight `map_step_chunks` holding chunk 1's mutex across a slow reclaim.
        let _held_chunk_1 = handle.lock_chunk_for_test(1);
        let mapped = handle
            .map_try_skip(background, &[1, 2], None)
            .expect("map_try_skip must not block on contended chunk 1");
        assert_eq!(mapped, 1, "must skip contended chunk 1 and map chunk 2");
        assert!(!handle.is_mapped(1));
        assert!(handle.is_mapped(2));

        // Once chunk 1's mutex is released, a subsequent call maps chunk 1 cleanly.
        drop(_held_chunk_1);
        let mapped_after = handle
            .map_try_skip(background, &[1], None)
            .expect("uncontended chunk 1 maps cleanly");
        assert_eq!(mapped_after, 1);
        assert!(handle.is_mapped(1));
    });
}

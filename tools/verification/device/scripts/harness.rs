//! Standalone Rust safety harness for `hlse_core::device::DeviceModel`.
//!
//! Driven by `tools/verification/device/scripts/rust_hazards.py` against both the unmutated
//! shipped `core/src/device.rs` (every check must pass, exiting 0) and single-guard mutations
//! (the targeted guard's violation prints `VIOLATED:<PropertyName>` and exits non-zero).

use hlse_core::buffer_pool::expand::{DualExpandPolicy, ExpandInput, ExpandOutput, ExpandRule};
use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Rule};
use hlse_core::dual_pool::{
    DualPool, DualPoolInput, DualPoolOutput, DualPoolRule, MigrateDir, RetireKind, SlotHandle,
    Subregion,
};
use hlse_core::machine::Machine;
use hlse_core::replay::violate;

fn drain_outputs(model: &mut DeviceModel) -> Vec<DeviceOutput> {
    let mut out = Vec::new();
    while let Some(item) = model.next() {
        out.push(item);
    }
    out
}

fn expect_refused(
    model: &mut DeviceModel,
    input: DeviceInput,
    expected: Rule,
    property: &str,
    context: &str,
) {
    model.take(input);
    let outputs = drain_outputs(model);
    match outputs.as_slice() {
        [DeviceOutput::Refused { rule }] if *rule == expected => {}
        other => violate(
            property,
            format_args!("{context}: expected Refused({expected:?}), got {other:?}"),
        ),
    }
}

fn expect_ok(model: &mut DeviceModel, input: DeviceInput, context: &str) {
    model.take(input);
    let outputs = drain_outputs(model);
    if !outputs.is_empty() {
        eprintln!("UNEXPECTED_REFUSAL ({context}: expected ok, got {outputs:?})");
        std::process::exit(2);
    }
}

/// Completion rule (`ReportCovers`): an unawaited batched use (move or compute) must prevent
/// `Report` from advancing past that batch until a point covering the use is observed.
fn check_completion() {
    let mut m = DeviceModel::new(1, 1, &vec![false], 0, &vec![]);
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: Some(0),
            batch: 1,
            range: 0,
            write: true,
            fill: true,
            moved: true,
            lease: None,
            tables: false,
        },
        "completion: issue move",
    );
    expect_refused(
        &mut m,
        DeviceInput::Report { rank: 0, batch: 1 },
        Rule::Completion,
        "ReportCovers",
        "report before observing move",
    );
    expect_ok(
        &mut m,
        DeviceInput::Record { stream: 0 },
        "completion: record",
    );
    expect_ok(
        &mut m,
        DeviceInput::Pass { stream: 0 },
        "completion: pass use",
    );
    expect_ok(
        &mut m,
        DeviceInput::Pass { stream: 0 },
        "completion: pass record",
    );
    expect_ok(
        &mut m,
        DeviceInput::Observe { point: 0 },
        "completion: observe",
    );
    expect_ok(
        &mut m,
        DeviceInput::Report { rank: 0, batch: 1 },
        "completion: report after observe",
    );
}

/// Order rule (`NoRace`): a conflicting cross-stream use without a wait or observed/reported
/// predecessor must be refused with `Rule::Order`.
fn check_order() {
    let mut m = DeviceModel::new(2, 1, &vec![false], 0, &vec![]);
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: true,
            fill: true,
            moved: false,
            lease: None,
            tables: false,
        },
        "order: write on stream 0",
    );
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 1,
            rank: None,
            batch: 0,
            range: 0,
            write: false,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        Rule::Order,
        "NoRace",
        "unordered cross-stream read",
    );
    expect_ok(
        &mut m,
        DeviceInput::Record { stream: 0 },
        "order: record s0",
    );
    expect_ok(
        &mut m,
        DeviceInput::Wait {
            stream: 1,
            point: 0,
        },
        "order: s1 waits p0",
    );
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 1,
            rank: None,
            batch: 0,
            range: 0,
            write: false,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        "order: ordered read after wait",
    );
}

/// Lease, address and remap rules (`NoUnmappedUse`): direct ranges require a live lease, leases
/// cannot return before uses end, retiring ranges cannot unmap while leased, mapped ranges cannot
/// be double-mapped, and a backing is replaced in place only once every use of the range ended
/// (live leases may remain).
fn check_leases_and_address() {
    let mut m = DeviceModel::new(1, 1, &vec![true], 0, &vec![]);
    expect_ok(&mut m, DeviceInput::Map { range: 0 }, "lease: map");
    expect_refused(
        &mut m,
        DeviceInput::Map { range: 0 },
        Rule::Address,
        "NoUnmappedUse",
        "remap live owned range",
    );
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: true,
            fill: true,
            moved: false,
            lease: None,
            tables: false,
        },
        Rule::Lease,
        "NoUnmappedUse",
        "direct use without lease",
    );
    expect_ok(&mut m, DeviceInput::Grant { range: 0 }, "lease: grant 0");
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: true,
            fill: true,
            moved: false,
            lease: Some(0),
            tables: false,
        },
        "lease: issue under lease 0",
    );
    expect_refused(
        &mut m,
        DeviceInput::Return { lease: 0 },
        Rule::Return,
        "NoUnmappedUse",
        "return lease before use observed",
    );
    expect_refused(
        &mut m,
        DeviceInput::Remap { range: 0 },
        Rule::Unended,
        "NoUnmappedUse",
        "remap while a use is not observed ended",
    );
    expect_ok(&mut m, DeviceInput::Release { range: 0 }, "lease: release");
    expect_refused(
        &mut m,
        DeviceInput::Unmap { range: 0 },
        Rule::Leased,
        "NoUnmappedUse",
        "unmap while lease live",
    );
    expect_ok(&mut m, DeviceInput::Record { stream: 0 }, "lease: record");
    expect_ok(&mut m, DeviceInput::Pass { stream: 0 }, "lease: pass use");
    expect_ok(
        &mut m,
        DeviceInput::Pass { stream: 0 },
        "lease: pass record",
    );
    expect_ok(&mut m, DeviceInput::Observe { point: 0 }, "lease: observe");
    expect_ok(
        &mut m,
        DeviceInput::Return { lease: 0 },
        "lease: return after observe",
    );
    expect_ok(
        &mut m,
        DeviceInput::Unmap { range: 0 },
        "lease: unmap after return",
    );
    expect_ok(
        &mut m,
        DeviceInput::Map { range: 0 },
        "lease: remap after unmap",
    );
    expect_ok(&mut m, DeviceInput::Grant { range: 0 }, "remap: grant 1");
    expect_ok(
        &mut m,
        DeviceInput::Remap { range: 0 },
        "remap: replace the backing under a live lease with no use in flight",
    );
}

/// Contents rule (`NoUninitRead`): fresh or newly placed pages cannot be read before a filling
/// write (`fill = true`); a partial write (`fill = false`) does not initialize the range.
fn check_contents() {
    let mut m = DeviceModel::new(1, 1, &vec![false], 0, &vec![]);
    // 1. Fresh unwritten page.
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: false,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        Rule::Unwritten,
        "NoUninitRead",
        "read fresh unwritten page",
    );
    // 2. Partial write does not make the page readable.
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: true,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        "contents: partial write",
    );
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: false,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        Rule::Unwritten,
        "NoUninitRead",
        "read after partial write only",
    );
    // 3. Full fill enables reads; subsequent Place clears written and refuses stale read.
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: true,
            fill: true,
            moved: false,
            lease: None,
            tables: false,
        },
        "contents: full fill",
    );
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: false,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        "contents: read after fill",
    );
    expect_ok(
        &mut m,
        DeviceInput::Place { range: 0 },
        "contents: place for new holder",
    );
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: false,
            fill: false,
            moved: false,
            lease: None,
            tables: false,
        },
        Rule::Unwritten,
        "NoUninitRead",
        "read stale contents after place",
    );
}

/// Tables rule (`NoStaleEntry`): a unit cannot be given back while named by a host table entry
/// (`Rule::Table`) or while an earlier table-reading step is unobserved (`Rule::Stamp`), and
/// cannot be regrown while a device table entry still names it (`Rule::Table`).
fn check_tables() {
    let mut m = DeviceModel::new(1, 1, &vec![true], 1, &vec![0]);
    expect_ok(&mut m, DeviceInput::Map { range: 0 }, "tables: map region");
    expect_ok(
        &mut m,
        DeviceInput::Grant { range: 0 },
        "tables: grant lease",
    );
    expect_ok(
        &mut m,
        DeviceInput::SetEntry {
            entry: 0,
            unit: Some(0),
        },
        "tables: point entry 0 -> unit 0",
    );
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: 0,
            write: true,
            fill: false,
            moved: false,
            lease: Some(0),
            tables: true,
        },
        "tables: issue table-reading step",
    );
    expect_refused(
        &mut m,
        DeviceInput::GiveBack { unit: 0 },
        Rule::Table,
        "NoStaleEntry",
        "give back unit while host entry names it",
    );
    expect_ok(
        &mut m,
        DeviceInput::SetEntry {
            entry: 0,
            unit: None,
        },
        "tables: clear entry 0",
    );
    expect_refused(
        &mut m,
        DeviceInput::GiveBack { unit: 0 },
        Rule::Stamp,
        "NoStaleEntry",
        "give back unit before table-reading step observed",
    );
    expect_ok(&mut m, DeviceInput::Record { stream: 0 }, "tables: record");
    // Pass set(Some(0)), step, set(None), record.
    for _ in 0..4 {
        expect_ok(&mut m, DeviceInput::Pass { stream: 0 }, "tables: pass item");
    }
    expect_ok(&mut m, DeviceInput::Observe { point: 0 }, "tables: observe");
    expect_ok(
        &mut m,
        DeviceInput::GiveBack { unit: 0 },
        "tables: give back after clear+observe",
    );
    expect_ok(&mut m, DeviceInput::Grow { unit: 0 }, "tables: grow unit 0");

    // Device-table ref guard on Grow: set(Some(0)) passes to device, set(None) is queued on host
    // (not yet passed on device), GiveBack succeeds (no table-reading step ran), then Grow while
    // device table still names unit 0 must refuse with Rule::Table.
    expect_ok(
        &mut m,
        DeviceInput::SetEntry {
            entry: 0,
            unit: Some(0),
        },
        "tables: repoint entry 0 -> unit 0",
    );
    expect_ok(
        &mut m,
        DeviceInput::Pass { stream: 0 },
        "tables: pass set(Some(0))",
    );
    expect_ok(
        &mut m,
        DeviceInput::SetEntry {
            entry: 0,
            unit: None,
        },
        "tables: clear entry 0 (unpassed)",
    );
    expect_ok(
        &mut m,
        DeviceInput::GiveBack { unit: 0 },
        "tables: give back with no step",
    );
    expect_refused(
        &mut m,
        DeviceInput::Grow { unit: 0 },
        Rule::Table,
        "NoStaleEntry",
        "grow unit while device table still names it",
    );
    expect_ok(
        &mut m,
        DeviceInput::Pass { stream: 0 },
        "tables: pass clear",
    );
    expect_ok(
        &mut m,
        DeviceInput::Grow { unit: 0 },
        "tables: grow after device clear",
    );
}

/// Dual-arena device rules (`NoWriteToReadOnlyAlias`, `GuardPageIsolation`,
/// `NoTableOverwriteWhileLeased`).
fn check_dual_arena_device() {
    let mut m = DeviceModel::new(1, 0, &vec![], 0, &vec![]);
    let ro = m.add_read_only_range(false).expect("ro range");
    let guard = m.add_guard_range().expect("guard range");
    let tslot = m.add_table_slot_range().expect("table slot range");

    // 1. Hardware read-only alias write refusal (`NoWriteToReadOnlyAlias`).
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: ro,
            write: true,
            fill: true,
            moved: false,
            lease: None,
            tables: false,
        },
        Rule::ReadOnly,
        "NoWriteToReadOnlyAlias",
        "write to read-only alias range",
    );

    // 2. GuardPage mapping refusal (`GuardPageIsolation`).
    expect_refused(
        &mut m,
        DeviceInput::Map { range: guard },
        Rule::Guard,
        "GuardPageIsolation",
        "map guard page range",
    );

    // 3. TableRing slot overwrite while another lease is live (`NoTableOverwriteWhileLeased`).
    expect_ok(&mut m, DeviceInput::Map { range: tslot }, "dual: map tslot");
    expect_ok(
        &mut m,
        DeviceInput::Grant { range: tslot },
        "dual: grant writer lease 0",
    );
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: tslot,
            write: true,
            fill: true,
            moved: false,
            lease: Some(0),
            tables: false,
        },
        "dual: initial fill write under lease 0",
    );
    expect_ok(
        &mut m,
        DeviceInput::Grant { range: tslot },
        "dual: grant reader lease 1",
    );
    expect_ok(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: tslot,
            write: false,
            fill: false,
            moved: false,
            lease: Some(1),
            tables: false,
        },
        "dual: read under lease 1",
    );
    expect_refused(
        &mut m,
        DeviceInput::Issue {
            stream: 0,
            rank: None,
            batch: 0,
            range: tslot,
            write: true,
            fill: true,
            moved: false,
            lease: Some(0),
            tables: false,
        },
        Rule::TableLease,
        "NoTableOverwriteWhileLeased",
        "overwrite table slot while reader lease 1 is live",
    );
}

fn drain_dual_pool(pool: &mut DualPool) -> Vec<DualPoolOutput> {
    let mut out = Vec::new();
    while let Some(item) = pool.next() {
        out.push(item);
    }
    out
}

/// DualPool rules (`SlideGuardAfterObserved`, `OwnerExactDetach`).
fn check_dual_pool() {
    // 1. Two-phase retire must refuse completion before lease & publish drains are observed.
    let mut pool = DualPool::new(4);
    pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Immutable,
        handle: SlotHandle {
            handle_id: 1,
            owner: Subregion::Immutable,
            column: 0,
        },
    });
    let _ = drain_dual_pool(&mut pool);
    pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 1,
    });
    let _ = drain_dual_pool(&mut pool);
    pool.take(DualPoolInput::CompleteRetire);
    let out = drain_dual_pool(&mut pool);
    if out
        != vec![DualPoolOutput::Refused {
            rule: DualPoolRule::UnobservedDrain,
        }]
    {
        violate(
            "SlideGuardAfterObserved",
            format_args!("CompleteRetire before drain observed got {out:?}"),
        );
    }
    pool.take(DualPoolInput::ObserveLeaseDrain);
    let _ = drain_dual_pool(&mut pool);
    pool.take(DualPoolInput::ObservePublishDrain);
    let _ = drain_dual_pool(&mut pool);
    pool.take(DualPoolInput::CompleteRetire);
    let out = drain_dual_pool(&mut pool);
    assert!(matches!(out.as_slice(), [DualPoolOutput::MoveRange { .. }]));

    // 2. Owner-exact symmetrical detach must NEVER drop a peer-owned handle.
    let mut dpool = DualPool::new(4);
    for (id, owner, col) in [
        (10u64, Subregion::Immutable, 0u8),
        (11u64, Subregion::Mutable, 3u8),
        (12u64, Subregion::Immutable, 0u8),
    ] {
        dpool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: SlotHandle {
                handle_id: id,
                owner,
                column: col,
            },
        });
        let _ = drain_dual_pool(&mut dpool);
    }
    dpool.take(DualPoolInput::Detach {
        subregion: Subregion::Immutable,
        keep_owned: 0,
        bounded_mapped: 0,
        lease_drained: true,
        publish_drained: true,
    });
    let _ = drain_dual_pool(&mut dpool);
    if dpool.owned_count(Subregion::Mutable) != 1 {
        violate(
            "OwnerExactDetach",
            format_args!(
                "Detach(Immutable) dropped peer Mutable handle: owned_count(Mutable)={}",
                dpool.owned_count(Subregion::Mutable)
            ),
        );
    }

    // 3. NoBorrowedPeerDetach: detaching Immutable while Mutable borrows an Immutable handle
    //    must be refused with BorrowedByPeer rather than punching an ordinal hole.
    let mut bpool = DualPool::new(4);
    for id in [20u64, 21u64] {
        bpool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: SlotHandle {
                handle_id: id,
                owner: Subregion::Immutable,
                column: 0,
            },
        });
        let _ = drain_dual_pool(&mut bpool);
    }
    bpool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RoToRw),
        count: 1,
    });
    let _ = drain_dual_pool(&mut bpool);
    bpool.take(DualPoolInput::ObserveLeaseDrain);
    bpool.take(DualPoolInput::ObservePublishDrain);
    bpool.take(DualPoolInput::CompleteRetire);
    let _ = drain_dual_pool(&mut bpool);
    bpool.take(DualPoolInput::Detach {
        subregion: Subregion::Immutable,
        keep_owned: 1,
        bounded_mapped: 0,
        lease_drained: true,
        publish_drained: true,
    });
    let out = drain_dual_pool(&mut bpool);
    if out
        != vec![DualPoolOutput::Refused {
            rule: DualPoolRule::BorrowedByPeer,
        }]
    {
        violate(
            "NoBorrowedPeerDetach",
            format_args!("Detach(Immutable) while peer borrows got {out:?}"),
        );
    }
    // 3b. Rehome transfers borrowed Immutable handles in Mutable to Mutable (peer_borrowed == 0)
    //     while conserving total handles and unblocking Immutable detach.
    bpool.take(DualPoolInput::Rehome {
        target: Subregion::Mutable,
    });
    let out = drain_dual_pool(&mut bpool);
    if out
        != vec![DualPoolOutput::Rehomed {
            target: Subregion::Mutable,
            count: 1,
        }]
        || bpool.borrowed_by_peer(Subregion::Immutable) != 0
        || bpool.owned_count(Subregion::Immutable) + bpool.owned_count(Subregion::Mutable) != 2
    {
        violate(
            "DualPoolConservation",
            format_args!("Rehome(Mutable) got {out:?}"),
        );
    }

    // 4. NoUnboundedDetach: detaching below bounded_mapped must be refused with
    //    UnboundedMappedSlot rather than unmapping live pages.
    let mut upool = DualPool::new(4);
    for id in [30u64, 31u64] {
        upool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: SlotHandle {
                handle_id: id,
                owner: Subregion::Immutable,
                column: 0,
            },
        });
        let _ = drain_dual_pool(&mut upool);
    }
    upool.take(DualPoolInput::Detach {
        subregion: Subregion::Immutable,
        keep_owned: 1,
        bounded_mapped: 2,
        lease_drained: true,
        publish_drained: true,
    });
    let out = drain_dual_pool(&mut upool);
    if out
        != vec![DualPoolOutput::Refused {
            rule: DualPoolRule::UnboundedMappedSlot,
        }]
    {
        violate(
            "NoUnboundedDetach",
            format_args!("Detach(Immutable) below bounded_mapped got {out:?}"),
        );
    }
}

fn drain_policy(policy: &mut DualExpandPolicy) -> Vec<ExpandOutput> {
    let mut out = Vec::new();
    while let Some(item) = policy.next() {
        out.push(item);
    }
    out
}

/// DualExpandPolicy rules (`ExpandSingleSession`, `NoExpandDuringDrain`,
/// `NoRwToRoStealWhileRoReclaimable`, `NoPinnedDonorSpin`).
fn check_dual_expand_policy() {
    let mut policy = DualExpandPolicy::new();
    policy.take(ExpandInput::RegisterPair {
        rw_arena: 1,
        ro_arena: 2,
        rw_mapped: 128,
        ro_mapped: 128,
        pool_units: 256,
    });
    assert!(drain_policy(&mut policy).is_empty());

    // 1. ExpandDuringDrain -> NoExpandDuringDrain.
    policy.take(ExpandInput::SetDraining { draining: true });
    let _ = drain_policy(&mut policy);
    policy.take(ExpandInput::RequestExpand {
        target_arena: 1,
        missing_units: 16,
        ro_has_reclaimable: false,
        rw_held_units: 0,
        rw_reserve_units: 0,
    });
    let out = drain_policy(&mut policy);
    if out
        != vec![ExpandOutput::Refused {
            rule: ExpandRule::Draining,
        }]
    {
        violate(
            "NoExpandDuringDrain",
            format_args!("RequestExpand while draining got {out:?}"),
        );
    }
    policy.take(ExpandInput::SetDraining { draining: false });
    let _ = drain_policy(&mut policy);

    // 2. ExpandWhileShared -> ExpandSingleSession.
    policy.take(ExpandInput::SetSessions {
        arena: 2,
        sessions: 2,
    });
    let _ = drain_policy(&mut policy);
    policy.take(ExpandInput::RequestExpand {
        target_arena: 1,
        missing_units: 16,
        ro_has_reclaimable: false,
        rw_held_units: 0,
        rw_reserve_units: 0,
    });
    let out = drain_policy(&mut policy);
    if out
        != vec![ExpandOutput::Refused {
            rule: ExpandRule::SharedSession,
        }]
    {
        violate(
            "ExpandSingleSession",
            format_args!("cross-frontier RequestExpand while shared got {out:?}"),
        );
    }
    policy.take(ExpandInput::SetSessions {
        arena: 2,
        sessions: 1,
    });
    let _ = drain_policy(&mut policy);

    // 3. RwToRoStealWhileRoReclaimable -> NoRwToRoStealWhileRoReclaimable.
    policy.take(ExpandInput::RequestExpand {
        target_arena: 2,
        missing_units: 16,
        ro_has_reclaimable: true,
        rw_held_units: 0,
        rw_reserve_units: 0,
    });
    let out = drain_policy(&mut policy);
    if out
        != vec![ExpandOutput::Refused {
            rule: ExpandRule::RoReclaimable,
        }]
    {
        violate(
            "NoRwToRoStealWhileRoReclaimable",
            format_args!("RwToRo RequestExpand while RO reclaimable got {out:?}"),
        );
    }

    // 4. SpinOnPinnedDonor -> NoPinnedDonorSpin.
    policy.take(ExpandInput::RequestExpand {
        target_arena: 1,
        missing_units: 16,
        ro_has_reclaimable: false,
        rw_held_units: 0,
        rw_reserve_units: 0,
    });
    let out = drain_policy(&mut policy);
    assert!(matches!(out.as_slice(), [ExpandOutput::Expand { .. }]));
    // Unchanged Resized pins donor arena 2 (ro).
    policy.take(ExpandInput::Resized {
        arena: 1,
        units: 128,
        given_units: 128,
    });
    let _ = drain_policy(&mut policy);
    policy.take(ExpandInput::RequestExpand {
        target_arena: 1,
        missing_units: 16,
        ro_has_reclaimable: false,
        rw_held_units: 0,
        rw_reserve_units: 0,
    });
    let out = drain_policy(&mut policy);
    if out
        != vec![ExpandOutput::Refused {
            rule: ExpandRule::DonorPinned,
        }]
    {
        violate(
            "NoPinnedDonorSpin",
            format_args!("RequestExpand on pinned donor got {out:?}"),
        );
    }

    // 5. RwToRoBelowHysteresis + RwToRoBelowKeepFloor -> PreserveRwKeepFloor.
    // `pool_units = 256` => `steady_rw_headroom_units(256) == 4`, `batch == 10`.
    let mut keep_pol = DualExpandPolicy::new();
    keep_pol.take(ExpandInput::RegisterPair {
        rw_arena: 10,
        ro_arena: 11,
        rw_mapped: 16,
        ro_mapped: 240,
        pool_units: 256,
    });
    let _ = drain_policy(&mut keep_pol);
    // Below `rw_high` (`rw_held=7 + rw_reserve=2 + 2*4 = 17 > 16`) must refuse.
    keep_pol.take(ExpandInput::RequestExpand {
        target_arena: 11,
        missing_units: 16,
        ro_has_reclaimable: false,
        rw_held_units: 7,
        rw_reserve_units: 2,
    });
    let out = drain_policy(&mut keep_pol);
    if out
        != vec![ExpandOutput::Refused {
            rule: ExpandRule::InsufficientRwHeadroom,
        }]
    {
        violate(
            "PreserveRwKeepFloor",
            format_args!("RwToRo below rw_high got {out:?}"),
        );
    }
    // At `rw_high` (`rw_held=6 + rw_reserve=2 + 4 = 12`, `rw_high = 16`), a large `missing_units`
    // must clamp the shift to `rw_mapped - rw_keep = 4` so `kv_rw` never drops below `rw_keep`.
    keep_pol.take(ExpandInput::RequestExpand {
        target_arena: 11,
        missing_units: 16,
        ro_has_reclaimable: false,
        rw_held_units: 6,
        rw_reserve_units: 2,
    });
    let out = drain_policy(&mut keep_pol);
    if out
        != vec![ExpandOutput::Expand {
            target_arena: 11,
            donor_arena: 10,
            units: 4,
            from_free: false,
        }]
    {
        violate(
            "PreserveRwKeepFloor",
            format_args!("RwToRo shift violated rw_keep clamp: got {out:?}"),
        );
    }
}

fn main() {
    check_completion();
    check_order();
    check_leases_and_address();
    check_contents();
    check_tables();
    check_dual_arena_device();
    check_dual_pool();
    check_dual_expand_policy();
}

use super::{DeviceInput, DeviceModel, DeviceOutput, Rule};
use crate::machine::Machine;

fn step(model: &mut DeviceModel, input: DeviceInput) -> Option<Rule> {
    model.take(input);
    let mut refused = None;
    while let Some(DeviceOutput::Refused { rule }) = model.next() {
        refused = Some(rule);
    }
    refused
}

#[test]
fn dynamic_growth_preserves_ordering_init_lease_and_table_rules() {
    let mut model = DeviceModel::new(0, 0, &Vec::new(), 0, &Vec::new());

    // Out-of-bounds stream cannot own a new table entry.
    assert_eq!(model.add_entry(0), None);

    let s0 = model.add_stream().expect("first stream");
    let r0 = model.add_rank().expect("first rank");
    let page = model.add_range(false).expect("page range");
    let direct = model.add_range(true).expect("direct range");
    let u0 = model.add_unit().expect("first unit");
    let e0 = model.add_entry(s0).expect("entry on stream 0");
    assert_eq!((s0, r0, page, direct, u0, e0), (0, 0, 0, 1, 0, 0));

    // Uninitialized page after Place refuses read even after a partial write.
    assert_eq!(step(&mut model, DeviceInput::Place { range: page }), None);
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s0,
                rank: Some(r0),
                batch: 1,
                range: page,
                write: true,
                fill: false,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        None
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s0,
                rank: Some(r0),
                batch: 1,
                range: page,
                write: false,
                fill: false,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        Some(Rule::Unwritten)
    );
    // Filling write initializes the page so a subsequent read succeeds.
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s0,
                rank: Some(r0),
                batch: 1,
                range: page,
                write: true,
                fill: true,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        None
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s0,
                rank: Some(r0),
                batch: 1,
                range: page,
                write: false,
                fill: false,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        None
    );

    // Record a point on s0 BEFORE dynamically adding s1; s0's live point must have its cover
    // extended so cross-stream synchronization and conflict detection remain exact.
    let p0 = model.counts().1;
    assert_eq!(step(&mut model, DeviceInput::Record { stream: s0 }), None);

    let s1 = model.add_stream().expect("second stream");
    assert_eq!(s1, 1);

    // Unordered cross-stream write on s1 conflicts with s0's read/write.
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s1,
                rank: None,
                batch: 0,
                range: page,
                write: true,
                fill: true,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        Some(Rule::Order)
    );

    // Waiting s1 on p0 orders the cross-stream write cleanly.
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Wait {
                stream: s1,
                point: p0
            }
        ),
        None
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s1,
                rank: None,
                batch: 0,
                range: page,
                write: true,
                fill: true,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        None
    );

    // Dynamically added unit + table entry on s1 enforce Table and Stamp rules.
    let u1 = model.add_unit().expect("second unit");
    let e1 = model.add_entry(s1).expect("entry on stream 1");
    assert_eq!(step(&mut model, DeviceInput::Map { range: direct }), None);
    let l0 = model.counts().3;
    assert_eq!(step(&mut model, DeviceInput::Grant { range: direct }), None);
    assert_eq!(
        step(
            &mut model,
            DeviceInput::SetEntry {
                entry: e1,
                unit: Some(u1),
            },
        ),
        None
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: s1,
                rank: Some(r0),
                batch: 2,
                range: direct,
                write: true,
                fill: false,
                moved: false,
                lease: Some(l0),
                tables: true,
            },
        ),
        None
    );
    assert_eq!(
        step(&mut model, DeviceInput::GiveBack { unit: u1 }),
        Some(Rule::Table)
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::SetEntry {
                entry: e1,
                unit: None,
            },
        ),
        None
    );
    assert_eq!(
        step(&mut model, DeviceInput::GiveBack { unit: u1 }),
        Some(Rule::Stamp)
    );

    // Advance s0 through p0, then s1 through Wait + Issue + SetEntry + p1, and observe p1.
    let p1 = model.counts().1;
    assert_eq!(step(&mut model, DeviceInput::Record { stream: s1 }), None);
    while model.point(p0).is_some_and(|(_, passed)| !passed) {
        assert_eq!(step(&mut model, DeviceInput::Pass { stream: s0 }), None);
    }
    while model.point(p1).is_some_and(|(_, passed)| !passed) {
        assert_eq!(step(&mut model, DeviceInput::Pass { stream: s1 }), None);
    }
    assert_eq!(step(&mut model, DeviceInput::Observe { point: p1 }), None);
    model.forget_point(p0);
    model.forget_point(p1);

    // Observing p1 ended the table-reading step on s1, the leased use, and batch 2 of r0.
    assert_eq!(step(&mut model, DeviceInput::GiveBack { unit: u1 }), None);
    assert_eq!(step(&mut model, DeviceInput::Grow { unit: u1 }), None);
    assert_eq!(step(&mut model, DeviceInput::Return { lease: l0 }), None);
    assert_eq!(
        step(&mut model, DeviceInput::Report { rank: r0, batch: 2 }),
        None
    );
}

#[test]
fn read_only_guard_and_table_slot_rules_enforce_dual_arena_invariants() {
    let mut model = DeviceModel::new(1, 0, &Vec::new(), 0, &Vec::new());
    let ro_page = model.add_read_only_range(false).expect("ro page");
    let guard = model.add_guard_range().expect("guard range");
    let slot = model.add_table_slot_range().expect("table slot");

    // GuardPage permanently refuses mapping and any access.
    assert_eq!(
        step(&mut model, DeviceInput::Map { range: guard }),
        Some(Rule::Guard)
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: 0,
                rank: None,
                batch: 0,
                range: guard,
                write: false,
                fill: false,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        Some(Rule::Guard)
    );

    // ReadOnly alias refuses any write.
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: 0,
                rank: None,
                batch: 0,
                range: ro_page,
                write: true,
                fill: true,
                moved: false,
                lease: None,
                tables: false,
            },
        ),
        Some(Rule::ReadOnly)
    );

    // TableRing slot refuses overwrite while another read lease is live.
    assert_eq!(step(&mut model, DeviceInput::Map { range: slot }), None);
    let l_write = model.counts().3;
    assert_eq!(step(&mut model, DeviceInput::Grant { range: slot }), None);
    // Initial fill write succeeds when sole live lease.
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: 0,
                rank: None,
                batch: 0,
                range: slot,
                write: true,
                fill: true,
                moved: false,
                lease: Some(l_write),
                tables: false,
            },
        ),
        None
    );
    // Grant a read lease for an in-flight batch.
    let l_read = model.counts().3;
    assert_eq!(step(&mut model, DeviceInput::Grant { range: slot }), None);
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: 0,
                rank: None,
                batch: 0,
                range: slot,
                write: false,
                fill: false,
                moved: false,
                lease: Some(l_read),
                tables: false,
            },
        ),
        None
    );
    // Overwriting the slot while `l_read` is live MUST be refused with `Rule::TableLease`.
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: 0,
                rank: None,
                batch: 0,
                range: slot,
                write: true,
                fill: true,
                moved: false,
                lease: Some(l_write),
                tables: false,
            },
        ),
        Some(Rule::TableLease)
    );
    // Once the read finishes and `l_read` returns, overwrite succeeds cleanly.
    let p = model.counts().1;
    assert_eq!(step(&mut model, DeviceInput::Record { stream: 0 }), None);
    while model.point(p).is_some_and(|(_, passed)| !passed) {
        assert_eq!(step(&mut model, DeviceInput::Pass { stream: 0 }), None);
    }
    assert_eq!(step(&mut model, DeviceInput::Observe { point: p }), None);
    assert_eq!(
        step(&mut model, DeviceInput::Return { lease: l_read }),
        None
    );
    assert_eq!(
        step(
            &mut model,
            DeviceInput::Issue {
                stream: 0,
                rank: None,
                batch: 0,
                range: slot,
                write: true,
                fill: true,
                moved: false,
                lease: Some(l_write),
                tables: false,
            },
        ),
        None
    );
}

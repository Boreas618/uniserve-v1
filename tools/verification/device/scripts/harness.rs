//! Standalone Rust safety harness for `hlse_core::device::DeviceModel`.
//!
//! Driven by `tools/verification/device/scripts/rust_hazards.py` against both the unmutated
//! shipped `core/src/device.rs` (every check must pass, exiting 0) and single-guard mutations
//! (the targeted guard's violation prints `VIOLATED:<PropertyName>` and exits non-zero).

use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Rule};
use hlse_core::machine::Machine;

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
        other => {
            eprintln!(
                "VIOLATED:{property} ({context}: expected Refused({expected:?}), got {other:?})"
            );
            std::process::exit(1);
        }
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

fn main() {
    check_completion();
    check_order();
    check_leases_and_address();
    check_contents();
    check_tables();
}

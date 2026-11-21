//! Defects of the EvoServe audit (`specs/core-audit.md` §4) whose act reaches a ledger of the
//! core as an input, each written as the code that commits it: the ledger refuses the act and
//! nothing else changes. Test names start with the defect's number in the audit.

mod support;

use support::{context_state, contexts, landed, step};
use evoserve_core::Fault;
use evoserve_core::contexts::{Input, Output};
use evoserve_core::handles::{Access, Handles};

/// Audit finding 3: a model's code derives, from a tensor lent to it for reading, a view it then
/// writes, keeps after the call returns, or hands to another module instance. A view has no more
/// access than its source and the same term, and an instance names only its own handles: each
/// use is refused, and a refused check changes no handle.
#[test]
fn u03_a_view_has_no_more_access_or_term_than_its_source_and_belongs_to_one_instance() {
    const BUILT_IN: u32 = 1;
    const DEPLOYMENT: u32 = 2;
    let mut handles: Handles<&'static str> = Handles::new();
    handles.enter(BUILT_IN);
    let weight = handles.lend("Tensor", "past keys", Access::Read);
    let view = match handles.derive(weight, "past keys viewed as bytes") {
        Ok(view) => view,
        Err(fault) => panic!("{fault}"),
    };
    let held = handles.len();

    // Writing through the view is writing the source.
    assert_eq!(
        handles.check_mut(view, "Tensor", Access::Write).err(),
        Some(Fault::ReadOnly(view))
    );
    assert_eq!(
        handles.borrow("Tensor", &[(view, Access::Write)]),
        Err(Fault::ReadOnly(view))
    );

    // Another module instance of the store names nothing by these numbers.
    handles.enter(DEPLOYMENT);
    assert_eq!(
        handles.check(view, "Tensor", Access::Read).err(),
        Some(Fault::NoHandle(view))
    );
    assert_eq!(
        handles.check(weight, "Tensor", Access::Read).err(),
        Some(Fault::NoHandle(weight))
    );
    handles.enter(BUILT_IN);
    assert_eq!(handles.len(), held);
    assert!(handles.check(view, "Tensor", Access::Read).is_ok());

    // The call that lent the source returned: the view ended with it.
    handles.end_call();
    assert_eq!(
        handles.check(view, "Tensor", Access::Read).err(),
        Some(Fault::NoHandle(view))
    );
    assert_eq!(
        handles.check(weight, "Tensor", Access::Read).err(),
        Some(Fault::NoHandle(weight))
    );

    // A number reused by a later lend is of a new generation: the stale one still names nothing.
    let later = handles.lend("Tensor", "next call's tensor", Access::Write);
    assert_ne!(later, view);
    assert_ne!(later, weight);
    assert_eq!(
        handles.check(view, "Tensor", Access::Write).err(),
        Some(Fault::NoHandle(view))
    );
    assert_eq!(
        handles.check(weight, "Tensor", Access::Write).err(),
        Some(Fault::NoHandle(weight))
    );
}

/// Audit finding 2: blocks written by a kernel version that was rolled back stay readable,
/// because their name omits the version. The context machine names a block by the version of
/// the package that wrote it, and a rollback is a replacement that advances the version: a
/// request admitted after it maps none of the earlier version's blocks.
#[test]
fn u02_a_replaced_version_s_blocks_are_never_mapped_again() {
    let mut machine = contexts();
    landed(&mut machine, vec![1, 2, 3, 4]);

    // Under the version that wrote them, the blocks are a prefix a request maps.
    step(
        &mut machine,
        Input::AddRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
        },
    );
    let admitted = step(&mut machine, Input::Admit { request: 1 });
    assert!(
        matches!(admitted.as_slice(), [Output::Admitted { prefix: 4, .. }]),
        "{admitted:?}"
    );

    let version = machine.version();
    let replaced = step(&mut machine, Input::Replace { decls: None });
    assert!(
        matches!(replaced.as_slice(), [Output::Replaced { ver, .. }] if *ver == version + 1),
        "{replaced:?}"
    );

    step(
        &mut machine,
        Input::AddRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
        },
    );
    let admitted = step(&mut machine, Input::Admit { request: 2 });
    assert!(
        matches!(admitted.as_slice(), [Output::Admitted { prefix: 0, .. }]),
        "{admitted:?}"
    );
    let readmitted = step(&mut machine, Input::Admit { request: 1 });
    assert!(
        matches!(readmitted.as_slice(), [Output::Admitted { prefix: 0, .. }]),
        "{readmitted:?}"
    );
}

/// Audit finding 7: a request's positions are published as a shared prefix although the step
/// that was to write them did not complete. The context machine publishes a step's positions only
/// when the step lands after the device's forward: a commit of a step not forwarded, or of a
/// request already ended, is refused and changes nothing.
#[test]
fn u07_positions_no_completed_step_wrote_are_never_published() {
    let mut machine = contexts();
    step(
        &mut machine,
        Input::AddRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4],
        },
    );
    step(&mut machine, Input::Admit { request: 0 });
    let picked = step(
        &mut machine,
        Input::Pick {
            request: 0,
            bound: 4,
        },
    );
    assert!(
        matches!(picked.as_slice(), [Output::Picked { .. }]),
        "{picked:?}"
    );
    let before = context_state(&machine);

    let early = step(
        &mut machine,
        Input::Commit {
            request: 0,
            snapshots: Vec::new(),
        },
    );
    assert!(
        matches!(early.as_slice(), [Output::Rejected { .. }]),
        "{early:?}"
    );
    assert_eq!(context_state(&machine), before);

    // The request ends with its step in flight: nothing of the step is published.
    let discarded = step(&mut machine, Input::Discard { request: 0 });
    assert!(
        matches!(discarded.as_slice(), [Output::Discarded { .. }]),
        "{discarded:?}"
    );
    let after_end = context_state(&machine);
    let late = step(
        &mut machine,
        Input::Commit {
            request: 0,
            snapshots: Vec::new(),
        },
    );
    assert!(
        matches!(late.as_slice(), [Output::Rejected { .. }]),
        "{late:?}"
    );
    assert_eq!(context_state(&machine), after_end);

    // No request maps a prefix of the unwritten positions.
    step(
        &mut machine,
        Input::AddRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
        },
    );
    let admitted = step(&mut machine, Input::Admit { request: 1 });
    assert!(
        matches!(admitted.as_slice(), [Output::Admitted { prefix: 0, .. }]),
        "{admitted:?}"
    );
}

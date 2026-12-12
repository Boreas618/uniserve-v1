//! Defects of the HLSE core audit whose act reaches a ledger of the core as an input, each
//! written as the code that commits it: the ledger refuses the act and nothing else changes. Test
//! names start with the defect's number in the audit.

mod support;

use hlse_core::Fault;
use hlse_core::contexts::{Input, NewRequest, Output};
use hlse_core::fault::RequestId;
use hlse_core::handles::{Access, Extent, Handles};
use hlse_core::key::Key;
use hlse_core::ledger::Term;
use hlse_core::serving::{Output as ServingOutput, RequestView};
use support::{
    answer_next, arrive, context_state, contexts, decide, landed, launches, place, serving, step,
};

/// Audit finding 1: the engine advanced each request's progress for a step and launched it
/// before the core's scheduler refused the step. In the serving machine a request's progress is
/// the core's record, which only a launch advances, and a launch exists only once the scheduler
/// accepted the step and the pool placed it: an answer the scheduler refuses leaves its fault
/// and nothing else, and the request is lent again with the positions the model stated.
#[test]
fn u01_a_step_the_core_refuses_launches_nothing_and_advances_no_progress() {
    let mut machine = serving();
    let arrived = arrive(&mut machine, RequestId(1), &[1, 2, 3]);
    let _ = answer_next(&mut machine, arrived, 3);
    let fresh = RequestView {
        prompt: 3,
        computed: 0,
        in_flight: 0,
        generated: 0,
    };
    assert_eq!(machine.view(RequestId(1)), Some(fresh));
    let candidates = machine.candidates();

    // The schedule computes one token more than the model stated: the step is refused.
    let refused = decide(&mut machine, &[(RequestId(1), 4)]);
    assert!(
        matches!(
            refused.as_slice(),
            [ServingOutput::Fault(Fault::BeyondPending {
                request: RequestId(1),
                ..
            })]
        ),
        "{refused:?}"
    );
    assert!(!machine.deciding());
    assert_eq!(machine.view(RequestId(1)), Some(fresh));
    assert_eq!(machine.stated(RequestId(1)), Some(3));
    assert_eq!(machine.candidates(), candidates);

    // The step the model stated is accepted, placed and launched, and only then in flight.
    let accepted = decide(&mut machine, &[(RequestId(1), 3)]);
    let mut placed = place(&mut machine, accepted);
    assert_eq!(launches(&mut placed).len(), 1);
    let in_flight = machine
        .view(RequestId(1))
        .map(|view| (view.computed, view.in_flight));
    assert_eq!(in_flight, Some((0, 3)));
}

/// Audit finding 3: a model's code derives, from a tensor lent to it for reading, a view it then
/// writes, keeps after the call returns, makes reach past its source, or hands to another module
/// instance. A view lies within its source's bytes, has no more access than its source and the
/// same term, and an instance names only the handles of its own table: each use is refused, and
/// a refused check changes no handle.
#[test]
fn u03_a_view_has_no_more_access_or_term_than_its_source_and_belongs_to_one_instance() {
    let mut built_in: Handles<&'static str> = Handles::new();
    let deployment: Handles<&'static str> = Handles::new();
    let bytes = Extent {
        offset: 0,
        length: 64,
    };
    let weight = match built_in.lend("Tensor", "past keys", bytes, Access::Read, Term::Call) {
        Ok(weight) => weight,
        Err(fault) => panic!("{fault}"),
    };

    // A view that writes what was lent to read, or reaches past it, is refused.
    assert_eq!(
        built_in.derive(weight, "past keys written", bytes, Access::Write),
        Err(Fault::ReadOnly(weight))
    );
    let beyond = Extent {
        offset: 32,
        length: 64,
    };
    assert_eq!(
        built_in.derive(weight, "past keys and more", beyond, Access::Read),
        Err(Fault::OutOfRange(weight))
    );
    let view = match built_in.derive(weight, "past keys viewed as bytes", bytes, Access::Read) {
        Ok(view) => view,
        Err(fault) => panic!("{fault}"),
    };
    let held = built_in.len();

    // Writing through the view is writing the source.
    assert_eq!(
        built_in.check_mut(view, "Tensor", Access::Write).err(),
        Some(Fault::ReadOnly(view))
    );
    assert_eq!(
        built_in.borrow("Tensor", &[(view, Access::Write)]),
        Err(Fault::ReadOnly(view))
    );

    // Another module instance names nothing by these numbers: its table holds none of them.
    assert_eq!(
        deployment.check(view, "Tensor", Access::Read).err(),
        Some(Fault::NoHandle(view))
    );
    assert_eq!(
        deployment.check(weight, "Tensor", Access::Read).err(),
        Some(Fault::NoHandle(weight))
    );
    assert_eq!(built_in.len(), held);
    assert!(built_in.check(view, "Tensor", Access::Read).is_ok());

    // The call that lent the source returned: the view ended with it, and both are recognised
    // as stale.
    built_in.end_call();
    assert_eq!(
        built_in.check(view, "Tensor", Access::Read).err(),
        Some(Fault::Stale(view))
    );
    assert_eq!(
        built_in.check(weight, "Tensor", Access::Read).err(),
        Some(Fault::Stale(weight))
    );

    // A number given again by a later lend is of a new generation: the stale one still names
    // nothing.
    let later = match built_in.lend(
        "Tensor",
        "next call's tensor",
        bytes,
        Access::Write,
        Term::Call,
    ) {
        Ok(later) => later,
        Err(fault) => panic!("{fault}"),
    };
    assert_ne!(later, view);
    assert_ne!(later, weight);
    assert_eq!(
        built_in.check(view, "Tensor", Access::Write).err(),
        Some(Fault::Stale(view))
    );
    assert_eq!(
        built_in.check(weight, "Tensor", Access::Write).err(),
        Some(Fault::Stale(weight))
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
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        }),
    );
    let admitted = step(&mut machine, Input::Admit { request: 1 });
    assert!(
        matches!(admitted.as_slice(), [Output::Admitted { prefix: 4, .. }]),
        "{admitted:?}"
    );

    let next_computation = Key([2; 32]);
    let replaced = step(
        &mut machine,
        Input::Replace {
            computation: next_computation,
            decls: None,
        },
    );
    assert!(
        matches!(
            replaced.as_slice(),
            [Output::Replaced { computation, .. }] if *computation == next_computation
        ),
        "{replaced:?}"
    );

    step(
        &mut machine,
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        }),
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
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        }),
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
            adopted: Vec::new(),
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
            adopted: Vec::new(),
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
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        }),
    );
    let admitted = step(&mut machine, Input::Admit { request: 1 });
    assert!(
        matches!(admitted.as_slice(), [Output::Admitted { prefix: 0, .. }]),
        "{admitted:?}"
    );
}

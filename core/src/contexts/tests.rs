use crate::harness;
use crate::machine::{drain, Machine};
use super::*;

#[test]
fn sliding_window_multi_context_and_fault_keep_hold_c1_to_c12() {
    let decls = vec![
        ContextDecl::new("full_kv", Kind::Append, 0, false),
        ContextDecl::new("window_kv", Kind::Append, 2, false),
        ContextDecl::new("recurrent", Kind::Overwrite, 0, false),
    ];
    let mut ctx = Contexts::new(2, 8, 4, 2, decls, vec![12, 12], 24);
    ctx.take(Input::AddRequest {
        home: 0,
        prompt: vec![1, 2, 3, 4],
    });
    assert_eq!(drain(&mut ctx), vec![Output::Added { request: 0 }]);

    // Admit, prefill 4 tokens (crosses block boundary 4), snapshot recurrent state.
    ctx.take(Input::Admit { request: 0 });
    let _ = drain(&mut ctx);
    ctx.take(Input::Pick {
        request: 0,
        bound: 4,
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Forward {
        request: 0,
        tokens: vec![5],
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Commit {
        request: 0,
        snapshots: vec![2],
    });
    let commit_out = drain(&mut ctx);
    assert!(ctx.check().is_ok());
    // Window of size 2 at pos 4 must drop block 0 (positions 0..2) from window_kv, keep it in full_kv.
    assert!(ctx.requests()[0].tab[0][0].is_some());
    assert!(ctx.requests()[0].tab[1][0].is_none());
    assert!(ctx.requests()[0].tab[1][1].is_some());
    // Snapshot taken at boundary 4 (index 1).
    assert!(ctx.requests()[0].tab[2][1].is_some());
    assert!(matches!(
        commit_out.as_slice(),
        [Output::Committed {
            committed_pos: 4,
            done: false,
            ..
        }]
    ));

    // Second request sharing prefix [1, 2, 3, 4, 9] admits directly at depth 4 across all contexts.
    ctx.take(Input::AddRequest {
        home: 0,
        prompt: vec![1, 2, 3, 4, 9],
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Admit { request: 1 });
    let admit_out = drain(&mut ctx);
    assert!(matches!(
        admit_out.as_slice(),
        [Output::Admitted {
            request: 1,
            prefix: 4,
            ..
        }]
    ));
    assert!(ctx.check().is_ok());

    // Move request 1 to group 1, then fault before forward keeps committed position 4.
    ctx.take(Input::MoveGroup {
        request: 1,
        group: 1,
    });
    let _ = drain(&mut ctx);
    assert_eq!(ctx.requests()[1].group, 1);
    ctx.take(Input::Pick {
        request: 1,
        bound: 1,
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Fault);
    let fault_out = drain(&mut ctx);
    assert!(matches!(
        fault_out.as_slice(),
        [Output::FaultRecovered { kept, reset, .. }] if kept == &[1] && reset.is_empty()
    ));
    assert_eq!(ctx.requests()[1].n, 4);
    assert!(ctx.check().is_ok());
}

#[test]
fn multi_in_flight_pipelining_behind_step_and_discard() {
    let decls = vec![
        ContextDecl::new("full_kv", Kind::Append, 0, false),
        ContextDecl::new("recurrent", Kind::Overwrite, 0, false),
    ];
    let mut ctx = Contexts::new(2, 10, 3, 2, decls, vec![16], 16);
    ctx.take(Input::AddRequest {
        home: 0,
        prompt: vec![1, 2],
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Admit { request: 0 });
    let _ = drain(&mut ctx);

    // Pick two steps back-to-back: step 0 bound=3 (covers 0..3), step 1 bound=2 (covers 3..5).
    ctx.take(Input::Pick {
        request: 0,
        bound: 3,
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Pick {
        request: 0,
        bound: 2,
    });
    let _ = drain(&mut ctx);
    assert_eq!(ctx.in_flight(0), 2);
    assert_eq!(ctx.in_flight_positions(0), 5);
    assert_eq!(ctx.upper(0), 5);
    assert!(ctx.check().is_ok());

    // Forward step 0 with only 1 token (accepted 0 draft positions -> committed_pos = 2 < top 3).
    ctx.take(Input::Forward {
        request: 0,
        tokens: vec![3],
    });
    let _ = drain(&mut ctx);
    assert_eq!(ctx.dev_n(0), 2);
    assert_eq!(ctx.dev_rec(0), Some(&[1, 2, 3][..]));
    assert!(ctx.check().is_ok());

    // Forward step 1 behind step 0: starts at dev_n=2, bound=2 -> top=4, emits 2 tokens -> committed_pos=4.
    ctx.take(Input::Forward {
        request: 0,
        tokens: vec![4, 5],
    });
    let _ = drain(&mut ctx);
    assert_eq!(ctx.dev_n(0), 4);
    assert_eq!(ctx.dev_rec(0), Some(&[1, 2, 3, 4, 5][..]));
    assert!(ctx.check().is_ok());

    // Commit step 0: lands pos 2, publishes block 0, keeps step 1's reserved blocks through 2 + 2 = 4,
    // and drops block 2 (pos 4..6 >= reserved=4).
    ctx.take(Input::Commit {
        request: 0,
        snapshots: vec![1],
    });
    let c0 = drain(&mut ctx);
    assert!(matches!(
        c0.as_slice(),
        [Output::Committed {
            committed_pos: 2,
            done: false,
            ..
        }]
    ));
    assert_eq!(ctx.in_flight(0), 1);
    assert_eq!(ctx.upper(0), 4);
    assert_eq!(ctx.dev_n(0), 4);
    assert!(ctx.check().is_ok());

    // Discard while step 1 is still in flight frees remaining private blocks and marks Done (C12).
    ctx.take(Input::Discard { request: 0 });
    let disc = drain(&mut ctx);
    assert!(matches!(
        disc.as_slice(),
        [Output::Discarded { request: 0, freed }] if !freed.is_empty()
    ));
    assert_eq!(ctx.requests()[0].state, RequestState::Done);
    assert_eq!(ctx.in_flight(0), 0);
    assert!(ctx.check().is_ok());
}

#[test]
fn shared_harness_enumerates_contexts_preserving_c1_to_c12() {
    let decls = vec![
        ContextDecl::new("kv", Kind::Append, 2, false),
        ContextDecl::new("state", Kind::Overwrite, 0, false),
    ];
    let mut start = Contexts::new(2, 6, 2, 2, decls, vec![8, 8], 16);
    start.take(Input::AddRequest {
        home: 0,
        prompt: vec![1, 2, 3],
    });
    let _ = drain(&mut start);

    let alphabet = vec![
        Input::Admit { request: 0 },
        Input::Pick {
            request: 0,
            bound: 2,
        },
        Input::Pick {
            request: 0,
            bound: 1,
        },
        Input::Forward {
            request: 0,
            tokens: Vec::new(),
        },
        Input::Forward {
            request: 0,
            tokens: vec![4],
        },
        Input::Commit {
            request: 0,
            snapshots: vec![1],
        },
        Input::Discard { request: 0 },
        Input::Preempt { request: 0 },
        Input::Fault,
        Input::MoveGroup {
            request: 0,
            group: 1,
        },
        Input::Replace { decls: None },
    ];

    let report = harness::enumerate(
        start,
        5,
        Clone::clone,
        |s, _| s.clone(),
        |s| {
            let r = &s.reqs[0];
            let st: Vec<(usize, bool, usize)> = r
                .steps
                .iter()
                .map(|st| (st.bound, st.forwarded, st.committed_pos))
                .collect();
            format!(
                "{:?}|{}|{}|{}|{:?}|{}",
                r.state,
                r.n,
                r.rec.len(),
                r.group,
                st,
                s.ver
            )
        },
        |_| alphabet.clone(),
        Contexts::check,
        |_| {},
    );
    assert!(report.is_ok());
    if let Ok(report) = report {
        assert!(report.states > 10 && report.transitions > 50);
    }
}

use crate::machine::Machine;
use super::*;
use crate::harness;
use crate::machine::drain;

#[test]
fn sliding_window_multi_context_and_fault_keep_hold_c1_to_c8() {
    let decls = vec![
        ContextDecl::new("full_kv", Kind::Append, 0, false),
        ContextDecl::new("window_kv", Kind::Append, 2, false),
        ContextDecl::new("recurrent", Kind::Overwrite, 0, false),
    ];
    let mut ctx = Contexts::new(2, 8, decls, vec![12, 12], 24);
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
        tokens: 4,
        drafts: Vec::new(),
    });
    let _ = drain(&mut ctx);
    ctx.take(Input::Forward { request: 0 });
    let _ = drain(&mut ctx);
    ctx.take(Input::Commit {
        request: 0,
        accepted: 0,
        sampled: Some(5),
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

    // Second request sharing prefix [1, 2, 3, 4, 9] admits directly at depth 4 across all contexts!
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
        tokens: 1,
        drafts: Vec::new(),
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
fn shared_harness_enumerates_contexts_preserving_c1_to_c6() {
    let decls = vec![
        ContextDecl::new("kv", Kind::Append, 2, false),
        ContextDecl::new("state", Kind::Overwrite, 0, false),
    ];
    let mut start = Contexts::new(2, 6, decls, vec![8, 8], 16);
    start.take(Input::AddRequest {
        home: 0,
        prompt: vec![1, 2, 3],
    });
    let _ = drain(&mut start);

    let alphabet = vec![
        Input::Admit { request: 0 },
        Input::Pick {
            request: 0,
            tokens: 2,
            drafts: Vec::new(),
        },
        Input::Pick {
            request: 0,
            tokens: 1,
            drafts: Vec::new(),
        },
        Input::Forward { request: 0 },
        Input::Commit {
            request: 0,
            accepted: 0,
            sampled: Some(4),
            snapshots: vec![1],
        },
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
            format!(
                "{:?}|{}|{}|{}|{}|{}",
                r.state,
                r.n,
                r.rec.len(),
                r.group,
                r.step
                    .as_ref()
                    .map(|st| (st.base, st.top, st.forwarded))
                    .is_some(),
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

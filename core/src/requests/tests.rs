use super::*;
use crate::harness;
use crate::machine::drain;

/// Stop facts that end nothing within a test: no end-of-sequence token, no length bound.
fn open() -> Stop {
    Stop {
        max_tokens: u32::MAX,
        min_tokens: 0,
        eos: Vec::new(),
        ignore_eos: false,
    }
}

/// Admits `request` with `prompt` and mounts it, then launches, finishes on both ranks and
/// commits in its context one step of `bound` positions.
fn committed_step(reqs: &mut Requests, request: RequestId, bound: usize) {
    reqs.take(Input::Launch { request, bound });
    reqs.take(Input::RankFinish { request, rank: 0 });
    reqs.take(Input::RankFinish { request, rank: 1 });
    reqs.take(Input::ContextCommit {
        request,
        committed: bound,
    });
}

/// A preempted record keeps its tokens and reaches no position; mounted again, it reaches
/// the prefix its contexts map, and a step that ends before the record commits no token.
#[test]
fn a_preempted_record_is_mounted_again_at_its_mapped_prefix() {
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![10, 20, 30, 40, 50],
        seed: 7,
        stop: open(),
    });
    reqs.take(Input::Mount { request: 1 });
    committed_step(&mut reqs, 1, 5);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![60],
        named_outputs: BTreeMap::new(),
    });
    let _ = drain(&mut reqs);

    // A step in flight: the record cannot be preempted.
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    reqs.take(Input::Preempt { request: 1 });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [_, Output::Rejected { .. }]
    ));
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(Input::ContextCommit {
        request: 1,
        committed: 1,
    });
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![70],
        named_outputs: BTreeMap::new(),
    });
    let _ = drain(&mut reqs);

    reqs.take(Input::Preempt { request: 1 });
    assert_eq!(
        drain(&mut reqs),
        vec![Output::Preempted { request: 1, pos: 6 }]
    );
    let record = reqs.get(1).expect("the record stays");
    assert_eq!(
        (record.rec_pos, record.mounted, record.generated.clone()),
        (0, false, vec![60, 70])
    );
    reqs.check().expect("invariant holds");

    // Unmounted: nothing launches until it is mounted again at the mapped prefix.
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::Rejected { .. }]
    ));
    reqs.take(Input::Mount { request: 1 });
    reqs.take(Input::Mapped {
        request: 1,
        prefix: 4,
    });
    let _ = drain(&mut reqs);

    // Recomputing [4, 6) commits no token; the step through the last token commits one.
    committed_step(&mut reqs, 1, 2);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: Vec::new(),
        named_outputs: BTreeMap::new(),
    });
    committed_step(&mut reqs, 1, 1);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![80],
        named_outputs: BTreeMap::new(),
    });
    let _ = drain(&mut reqs);
    let record = reqs.get(1).expect("the record stays");
    assert_eq!(
        (record.rec_pos, record.generated.clone()),
        (7, vec![60, 70, 80])
    );
    reqs.check().expect("invariant holds");
}

#[test]
fn engine_loss_preserves_running_record_and_resumes_cleanly() {
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![10, 20, 30],
        seed: 42,
        stop: open(),
    });
    reqs.take(Input::Mount { request: 1 });
    reqs.take(Input::Launch {
        request: 1,
        bound: 3,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 0,
    });
    // Attempting context commit before rank 1 finishes is refused (Q1/Q3).
    let _ = drain(&mut reqs);
    reqs.take(Input::ContextCommit {
        request: 1,
        committed: 3,
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::Rejected { .. }]
    ));

    reqs.take(Input::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(Input::ContextCommit {
        request: 1,
        committed: 3,
    });
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![99],
        named_outputs: BTreeMap::from([("logprob".to_owned(), vec![1, 2, 3, 4])]),
    });
    let _ = drain(&mut reqs);
    assert!(reqs.check().is_ok());

    // Start a decode step, then lose engine mid-step before commit!
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(Input::LoseEngine);
    let lost_out = drain(&mut reqs);
    assert!(matches!(
        lost_out.last(),
        Some(Output::EngineLost { resumable }) if resumable == &[1]
    ));
    assert!(reqs.check().is_ok());

    // Restart engine, remount at committed pos 3, finish token 99 and end.
    reqs.take(Input::RestartEngine);
    reqs.take(Input::Mount { request: 1 });
    let out = drain(&mut reqs);
    assert!(matches!(
        out.last(),
        Some(Output::Mounted {
            request: 1,
            resume_pos: 3,
            after_loss: true,
        })
    ));
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(Input::ContextCommit {
        request: 1,
        committed: 1,
    });
    reqs.take(Input::RecordFinish {
        request: 1,
        named_outputs: BTreeMap::new(),
    });
    let end_out = drain(&mut reqs);
    assert!(matches!(
        end_out.last(),
        Some(Output::Finished {
            request: 1,
            pos: 4,
            after_loss: true,
        })
    ));
    assert!(reqs.check().is_ok());
}

#[test]
fn multi_in_flight_speculative_and_discard() {
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![1, 2, 3],
        seed: 7,
        stop: open(),
    });
    reqs.take(Input::Mount { request: 1 });
    // Pipeline two steps: prefill chunk (bound 2) + speculative tail/verify (bound 3).
    reqs.take(Input::Launch {
        request: 1,
        bound: 2,
    });
    reqs.take(Input::Launch {
        request: 1,
        bound: 3,
    });
    assert_eq!(reqs.get(1).unwrap().computed(), 0);
    assert_eq!(reqs.get(1).unwrap().in_flight(), 5);
    // Third launch exceeds max_in_flight = 2.
    let _ = drain(&mut reqs);
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::Rejected { .. }]
    ));

    // Ranks finish step 0 and rank 0 finishes step 1 before rank 1 finishes step 0.
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(Input::ContextCommit {
        request: 1,
        committed: 2,
    });
    reqs.take(Input::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(Input::ContextCommit {
        request: 1,
        committed: 3,
    });
    assert_eq!(reqs.get(1).unwrap().ctx_committed, 5);
    assert!(reqs.check().is_ok());

    // Commit step 0 (prefill chunk 0..2 < total_len 3 -> 0 tokens).
    let _ = drain(&mut reqs);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![],
        named_outputs: BTreeMap::new(),
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::PosCommitted { request: 1, pos: 2 }]
    ));
    assert_eq!(reqs.get(1).unwrap().computed(), 2);
    assert_eq!(reqs.get(1).unwrap().in_flight(), 3);

    // Commit step 1 (new_rec_pos = 5 >= total_len 3 -> 3 new tokens!).
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![100, 101, 102],
        named_outputs: BTreeMap::new(),
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::TokensCommitted {
            request: 1,
            tokens,
            pos: 5,
            after_loss: false,
        }] if tokens == &[100, 101, 102]
    ));
    assert_eq!(reqs.get(1).unwrap().computed(), 5);
    assert_eq!(reqs.get(1).unwrap().in_flight(), 0);
    assert_eq!(reqs.get(1).unwrap().generated, vec![100, 101, 102]);
    assert!(reqs.check().is_ok());

    // Launch another step and discard mid-flight.
    reqs.take(Input::Launch {
        request: 1,
        bound: 2,
    });
    let _ = drain(&mut reqs);
    reqs.take(Input::Discard { request: 1 });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::Discarded { request: 1, pos: 5 }]
    ));
    assert_eq!(reqs.get(1).unwrap().state, RecordState::Done);
    assert_eq!(reqs.get(1).unwrap().in_flight(), 0);
    assert!(reqs.check().is_ok());
}

#[test]
fn shared_harness_enumerates_requests_preserving_q1_to_q5() {
    let mut start = Requests::new([0, 1], 2);
    start.take(Input::Admit {
        request: 1,
        prompt: vec![7, 8],
        seed: 9,
        stop: Stop {
            max_tokens: 3,
            min_tokens: 1,
            eos: vec![12],
            ignore_eos: false,
        },
    });
    let _ = drain(&mut start);

    let alphabet = vec![
        Input::Mount { request: 1 },
        Input::Launch {
            request: 1,
            bound: 1,
        },
        Input::Launch {
            request: 1,
            bound: 2,
        },
        Input::RankFinish {
            request: 1,
            rank: 0,
        },
        Input::RankFinish {
            request: 1,
            rank: 1,
        },
        Input::ContextCommit {
            request: 1,
            committed: 1,
        },
        Input::ContextCommit {
            request: 1,
            committed: 2,
        },
        Input::RecordCommitTokens {
            request: 1,
            tokens: vec![],
            named_outputs: BTreeMap::new(),
        },
        Input::RecordCommitTokens {
            request: 1,
            tokens: vec![11],
            named_outputs: BTreeMap::new(),
        },
        Input::RecordCommitTokens {
            request: 1,
            tokens: vec![11, 12],
            named_outputs: BTreeMap::new(),
        },
        Input::RecordFinish {
            request: 1,
            named_outputs: BTreeMap::new(),
        },
        Input::RecordCommitTokens {
            request: 1,
            tokens: vec![12],
            named_outputs: BTreeMap::new(),
        },
        Input::Mapped {
            request: 1,
            prefix: 1,
        },
        Input::Discard { request: 1 },
        Input::Forget { request: 1 },
        Input::LoseEngine,
        Input::RestartEngine,
    ];

    let report = harness::enumerate(
        start,
        6,
        Clone::clone,
        |s, _| s.clone(),
        |s| {
            let Some(r) = s.get(1) else {
                return format!("forgotten|{}", s.engine_alive);
            };
            let steps_sig: Vec<(usize, usize, bool, usize)> = r
                .steps
                .iter()
                .map(|st| {
                    (
                        st.bound,
                        st.ranks_done.len(),
                        st.context_committed,
                        st.committed,
                    )
                })
                .collect();
            format!(
                "{:?}|{:?}|{}|{}|{}|{}|{}|{:?}",
                r.state,
                r.generated,
                r.rec_pos,
                r.durable_pos,
                r.mounted,
                r.ctx_committed,
                s.engine_alive,
                steps_sig,
            )
        },
        |_| alphabet.clone(),
        Requests::check,
        |_| {},
    );
    assert!(report.is_ok());
    if let Ok(report) = report {
        assert!(
            report.states > 15 && report.transitions > 150,
            "unexpected report: {report:?}"
        );
    }
}

#[test]
fn a_committed_token_that_meets_a_stop_fact_ends_the_record_there() {
    let stop = Stop {
        max_tokens: 8,
        min_tokens: 2,
        eos: vec![0],
        ignore_eos: false,
    };
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![5, 6],
        seed: 3,
        stop,
    });
    reqs.take(Input::Mount { request: 1 });

    // The prompt and a first token: an end-of-sequence token before `min_tokens` ends nothing.
    committed_step(&mut reqs, 1, 2);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![0],
        named_outputs: BTreeMap::new(),
    });
    assert_eq!(reqs.get(1).unwrap().state, RecordState::Running);

    // A step of four positions commits four tokens; the second is the end-of-sequence token
    // that now ends the record, and the two after it are dropped with the steps in flight.
    committed_step(&mut reqs, 1, 4);
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    let _ = drain(&mut reqs);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![7, 0, 9, 9],
        named_outputs: BTreeMap::new(),
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [
            Output::TokensCommitted { request: 1, tokens, pos: 4, after_loss: false },
            Output::Stopped { request: 1, pos: 4, after_loss: false },
        ] if tokens == &[7, 0]
    ));
    let record = reqs.get(1).unwrap();
    assert_eq!(record.generated, vec![0, 7, 0]);
    assert_eq!(record.state, RecordState::Done);
    assert_eq!(record.in_flight(), 0);
    assert!(!record.mounted);
    assert!(reqs.check().is_ok());

    // The record ended once: nothing makes it run again.
    reqs.take(Input::Mount { request: 1 });
    reqs.take(Input::Discard { request: 1 });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::Rejected { .. }, Output::Rejected { .. }]
    ));
}

#[test]
fn the_length_bound_ends_the_record_and_ignore_eos_lets_eos_pass() {
    let stop = Stop {
        max_tokens: 2,
        min_tokens: 0,
        eos: vec![0],
        ignore_eos: true,
    };
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![5],
        seed: 3,
        stop,
    });
    reqs.take(Input::Mount { request: 1 });
    committed_step(&mut reqs, 1, 1);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![0],
        named_outputs: BTreeMap::new(),
    });
    assert_eq!(reqs.get(1).unwrap().state, RecordState::Running);

    committed_step(&mut reqs, 1, 1);
    let _ = drain(&mut reqs);
    reqs.take(Input::RecordCommitTokens {
        request: 1,
        tokens: vec![4],
        named_outputs: BTreeMap::new(),
    });
    assert!(matches!(
        drain(&mut reqs).last(),
        Some(Output::Stopped {
            request: 1,
            pos: 2,
            after_loss: false
        })
    ));
    assert_eq!(reqs.get(1).unwrap().generated, vec![0, 4]);
    assert!(reqs.check().is_ok());
}

#[test]
fn a_cached_prefix_is_committed_with_no_step() {
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![1, 2, 3, 4],
        seed: 3,
        stop: open(),
    });
    reqs.take(Input::Mount { request: 1 });
    let _ = drain(&mut reqs);

    // The whole prompt is never mapped: its last position is computed to sample a token.
    reqs.take(Input::Mapped {
        request: 1,
        prefix: 4,
    });
    reqs.take(Input::Mapped {
        request: 1,
        prefix: 3,
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [
            Output::Rejected { .. },
            Output::Mapped { request: 1, pos: 3 }
        ]
    ));
    let record = reqs.get(1).unwrap();
    assert_eq!(
        (record.computed(), record.in_flight(), record.durable_pos),
        (3, 0, 3)
    );

    // Nothing is mapped behind a step in flight, nor behind the record's position.
    reqs.take(Input::Launch {
        request: 1,
        bound: 1,
    });
    reqs.take(Input::Mapped {
        request: 1,
        prefix: 3,
    });
    assert!(matches!(
        drain(&mut reqs).last(),
        Some(Output::Rejected { .. })
    ));
    assert!(reqs.check().is_ok());
}

#[test]
fn only_an_ended_record_is_forgotten_and_its_id_admitted_again() {
    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![1, 2],
        seed: 3,
        stop: open(),
    });
    reqs.take(Input::Forget { request: 1 });
    assert!(matches!(
        drain(&mut reqs).last(),
        Some(Output::Rejected { .. })
    ));

    reqs.take(Input::Discard { request: 1 });
    reqs.take(Input::Forget { request: 1 });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [
            Output::Discarded { request: 1, pos: 0 },
            Output::Forgotten { request: 1 }
        ]
    ));
    assert!(reqs.get(1).is_none());

    reqs.take(Input::Admit {
        request: 1,
        prompt: vec![9],
        seed: 4,
        stop: open(),
    });
    assert!(matches!(
        drain(&mut reqs).as_slice(),
        [Output::Admitted {
            request: 1,
            pending: 1
        }]
    ));
    assert!(reqs.check().is_ok());
}

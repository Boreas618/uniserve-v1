use std::collections::BTreeMap;
use evoserve_core::machine::{Machine, drain};
use evoserve_core::requests::{Input, Output, RecordState, Requests, Stop, Token};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

/// What Q2 and Q5_EndsOnce compare across one input: each record's tokens and state.
struct Snapshot {
    records: Vec<(u64, Vec<Token>, RecordState)>,
}

fn snapshot(m: &Requests) -> Snapshot {
    Snapshot {
        records: m
            .records()
            .iter()
            .map(|(q, r)| (*q, r.generated.clone(), r.state))
            .collect(),
    }
}

/// Whether the `count`-th generated token (1-based) meets a stop fact (`spec_stop_fact`).
fn meets_stop(stop: &Stop, count: usize, token: Token) -> bool {
    count >= stop.max_tokens as usize
        || (!stop.ignore_eos && stop.eos.contains(&token) && count >= stop.min_tokens as usize)
}

/// Checks Q1-Q5 on the state after one input, Q2 and Q5_EndsOnce against the state before it.
fn check(m: &Requests, before: &Snapshot, ranks: &[u32], seeds: &[(u64, u64)]) {
    for (q, rec) in m.records().iter() {
        if rec.generated.len() != rec.origins.len() {
            fail("Q1_TokenFromCompletedStep", "generated/origins length mismatch");
        }
        for orig in &rec.origins {
            if orig.request != *q {
                fail("Q1_TokenFromCompletedStep", "token origin attributed to another request");
            }
            let rks: Vec<u32> = orig.ranks.iter().copied().collect();
            if rks != ranks {
                fail("Q1_TokenFromCompletedStep", "token committed without every rank finishing its step");
            }
        }
    }
    for (q, generated, _) in &before.records {
        if let Some(rec) = m.get(*q) {
            if rec.generated.len() < generated.len() || rec.generated[..generated.len()] != generated[..] {
                fail("Q2_TokensAppendOnly", "committed tokens were truncated or overwritten");
            }
        }
    }
    for (_, rec) in m.records().iter() {
        if rec.rec_pos > rec.durable_pos || rec.rec_pos > rec.total_len() {
            fail("Q3_PositionCommitted", "rec_pos exceeds durable_pos or the record's length");
        }
        if rec.mounted {
            if rec.rec_pos > rec.ctx_committed || rec.ctx_committed > rec.durable_pos {
                fail("Q3_PositionCommitted", "ctx_committed outside [rec_pos, durable_pos]");
            }
            let head_pending = rec.steps.first().map_or(true, |s| !s.context_committed);
            if head_pending && rec.rec_pos != rec.ctx_committed {
                fail("Q3_PositionCommitted", "context ahead of the record with no committed oldest step");
            }
        }
    }
    for (q, exp_seed) in seeds {
        if let Some(rec) = m.get(*q) {
            if rec.state == RecordState::Running {
                if rec.seed != *exp_seed {
                    fail("Q4_ResumableAfterLoss", "running request lost its RNG seed");
                }
                if !m.engine_alive() && (rec.mounted || !rec.steps.is_empty()) {
                    fail("Q4_ResumableAfterLoss", "volatile mount or step survived LoseEngine");
                }
            }
        }
    }
    for (_, rec) in m.records().iter() {
        if rec.state == RecordState::Running
            && rec.generated.iter().enumerate().any(|(i, &t)| meets_stop(&rec.stop, i + 1, t))
        {
            fail("Q5_RunningMeetsNoStop", "running record holds a token that meets a stop fact");
        }
    }
    for (q, _, state) in &before.records {
        match m.get(*q) {
            Some(rec) if *state == RecordState::Done && rec.state != RecordState::Done => {
                fail("Q5_EndsOnce", "an ended record runs again")
            }
            None if *state != RecordState::Done => fail("Q5_EndsOnce", "a running record was forgotten"),
            _ => {}
        }
    }
    if let Err(err) = m.check() {
        for prop in ["Q1_TokenFromCompletedStep", "Q2_TokensAppendOnly", "Q3_PositionCommitted", "Q5_RunningMeetsNoStop"] {
            // `check` names the properties a violation breaks, e.g. "(Q1/Q3)".
            if err.contains(&prop[..2]) {
                fail(prop, &err);
            }
        }
        fail("Q4_ResumableAfterLoss", &err);
    }
}

struct Run {
    m: Requests,
    ranks: Vec<u32>,
    seeds: Vec<(u64, u64)>,
}

impl Run {
    /// Takes one input, checks Q1-Q5 and returns whether it was refused.
    fn take(&mut self, input: Input) -> bool {
        let before = snapshot(&self.m);
        self.m.take(input);
        let outs = drain(&mut self.m);
        check(&self.m, &before, &self.ranks, &self.seeds);
        matches!(outs.as_slice(), [Output::Rejected { .. }])
    }

    /// Takes an input the design refuses; a hazard that accepts it is caught by the checks.
    fn refused(&mut self, input: Input) {
        let _ = self.take(input);
    }

    fn accepted(&mut self, input: Input) {
        if self.take(input) {
            println!("BASELINE: an input the design accepts was refused");
            std::process::exit(2);
        }
    }

    fn finish(&mut self, request: u64) {
        for rank in self.ranks.clone() {
            self.accepted(Input::RankFinish { request, rank });
        }
    }

    fn record(&mut self, request: u64, tokens: Vec<Token>) {
        self.accepted(Input::RecordCommitTokens { request, tokens, named_outputs: BTreeMap::new() });
    }
}

fn open() -> Stop {
    Stop { max_tokens: 64, min_tokens: 0, eos: Vec::new(), ignore_eos: false }
}

fn main() {
    let ranks = vec![0u32, 1u32];
    let mut run = Run { m: Requests::new(ranks.clone(), 2), ranks, seeds: vec![(1, 77), (2, 88)] };
    let eos = Stop { max_tokens: 8, min_tokens: 0, eos: vec![99], ignore_eos: false };

    run.accepted(Input::Admit { request: 1, prompt: vec![10, 11], seed: 77, stop: eos });
    run.accepted(Input::Admit { request: 2, prompt: vec![20], seed: 88, stop: open() });
    run.accepted(Input::Mount { request: 1 });
    run.accepted(Input::Mount { request: 2 });

    // UnlaunchedToken: a token for request 2, which has no step in flight.
    run.refused(Input::RecordCommitTokens { request: 2, tokens: vec![5], named_outputs: BTreeMap::new() });

    // PartialRankCommit: rank 1 has not finished request 1's step.
    run.accepted(Input::Launch { request: 1, bound: 2 });
    run.accepted(Input::RankFinish { request: 1, rank: 0 });
    run.refused(Input::ContextCommit { request: 1, committed: 2 });
    run.refused(Input::RecordCommitTokens { request: 1, tokens: vec![7], named_outputs: BTreeMap::new() });
    run.accepted(Input::RankFinish { request: 1, rank: 1 });

    // CommitOutOfOrder: two finished steps in flight; the oldest commits first.
    run.accepted(Input::Launch { request: 1, bound: 1 });
    run.finish(1);
    run.accepted(Input::ContextCommit { request: 1, committed: 1 });
    run.accepted(Input::ContextCommit { request: 1, committed: 1 });
    run.record(1, vec![]);
    run.record(1, vec![7]);

    // WrongRequestToken, OverwriteToken: two sampled tokens in one commit.
    run.accepted(Input::Launch { request: 1, bound: 2 });
    run.finish(1);
    run.accepted(Input::ContextCommit { request: 1, committed: 2 });
    run.record(1, vec![8, 9]);

    // IgnoreStop: the first of two sampled tokens is an end-of-sequence token.
    run.accepted(Input::Launch { request: 1, bound: 2 });
    run.finish(1);
    run.accepted(Input::ContextCommit { request: 1, committed: 2 });
    run.record(1, vec![99, 12]);

    // ForgetRunning: request 2 runs.
    run.refused(Input::Forget { request: 2 });

    // PreemptKeepsPos: request 2 reached position 1 before its preemption.
    run.accepted(Input::Launch { request: 2, bound: 1 });
    run.finish(2);
    run.accepted(Input::ContextCommit { request: 2, committed: 1 });
    run.record(2, vec![21]);
    run.accepted(Input::Preempt { request: 2 });
    run.accepted(Input::Mount { request: 2 });

    // LoseDropsBlocks: request 2 committed positions 0 and 1 before its steps are lost.
    run.accepted(Input::Launch { request: 2, bound: 2 });
    run.finish(2);
    run.accepted(Input::ContextCommit { request: 2, committed: 2 });
    run.record(2, vec![22]);
    run.accepted(Input::Lose { request: 2 });
    run.accepted(Input::Mount { request: 2 });

    // DropSeedOnLoss, DropBlocksOnLoss, KeepStepOnLoss, TruncateTokensOnLoss: the engine is lost
    // with a step of request 2 in flight.
    run.accepted(Input::Launch { request: 2, bound: 1 });
    run.accepted(Input::RankFinish { request: 2, rank: 0 });
    run.accepted(Input::LoseEngine);
    run.accepted(Input::RestartEngine);
    run.accepted(Input::Mount { request: 2 });
    run.accepted(Input::Launch { request: 2, bound: 1 });
    run.finish(2);
    run.accepted(Input::ContextCommit { request: 2, committed: 1 });
    run.accepted(Input::RecordFinish { request: 2, named_outputs: BTreeMap::new() });
    run.accepted(Input::Forget { request: 2 });
    run.accepted(Input::Forget { request: 1 });
}

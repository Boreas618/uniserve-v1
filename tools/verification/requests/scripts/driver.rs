use std::collections::BTreeMap;
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::{
    JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep, numbered_ids,
};
use hlse_core::fault::RequestId;
use hlse_core::requests::{Input, Output, RankId, RecordState, Requests, Stop, Token};

/// The model's symbols (requests, ranks, tokens, seeds) and the ids the machine knows them by.
struct Ids {
    reqs: BTreeMap<String, RequestId>,
    ranks: BTreeMap<String, RankId>,
    toks: BTreeMap<String, Token>,
    seeds: BTreeMap<String, u64>,
}

impl Ids {
    fn tokens(&self, v: &JsonValue) -> Vec<Token> {
        v.as_arr().iter().map(|t| self.toks[t.as_str()]).collect()
    }

    /// The machine's `Stop` for a `StopRecs` record; its end-of-sequence tokens in id order.
    fn stop(&self, v: &JsonValue) -> Stop {
        let mut eos: Vec<Token> = v.get("eos").as_tla_set().iter().map(|t| self.toks[t.as_str()]).collect();
        eos.sort();
        Stop {
            max_tokens: v.get("max").as_u64() as u32,
            min_tokens: v.get("min").as_u64() as u32,
            eos,
            ignore_eos: v.get("ignore").as_bool(),
        }
    }

    fn ranks(&self, v: &JsonValue) -> Vec<RankId> {
        let mut out: Vec<RankId> = v.as_tla_set().iter().map(|r| self.ranks[r.as_str()]).collect();
        out.sort();
        out
    }
}

fn assert_state_matches_tla(m: &Requests, st: &JsonValue, ids: &Ids, ctx: &str) {
    m.check().unwrap_or_else(|e| panic!("{ctx}: Requests::check failed: {e}"));

    for (q_str, &q_id) in &ids.reqs {
        let rstate = st.get("rstate").tla_fn_get(q_str).as_str();
        if rstate == "new" {
            assert!(m.get(q_id).is_none(), "{ctx}: new request {q_str} should be absent in Rust");
            continue;
        }
        let rec = m.get(q_id).unwrap_or_else(|| panic!("{ctx}: missing request {q_str}"));
        let exp_state = match rstate {
            "running" => RecordState::Running,
            "done" => RecordState::Done,
            other => panic!("{ctx}: unknown rstate {other}"),
        };
        assert_eq!(rec.state, exp_state, "{ctx}: rstate[{q_str}]");
        assert_eq!(rec.prompt, ids.tokens(st.get("prompt").tla_fn_get(q_str)), "{ctx}: prompt[{q_str}]");
        assert_eq!(rec.seed, ids.seeds[st.get("seed").tla_fn_get(q_str).as_str()], "{ctx}: seed[{q_str}]");
        assert_eq!(rec.stop, ids.stop(st.get("stopOf").tla_fn_get(q_str)), "{ctx}: stopOf[{q_str}]");
        assert_eq!(rec.generated, ids.tokens(st.get("recTokens").tla_fn_get(q_str)), "{ctx}: recTokens[{q_str}]");
        assert_eq!(rec.rec_pos, st.get("recPos").tla_fn_get(q_str).as_usize(), "{ctx}: recPos[{q_str}]");
        assert_eq!(rec.durable_pos, st.get("durablePos").tla_fn_get(q_str).as_usize(), "{ctx}: durablePos[{q_str}]");
        assert_eq!(rec.mounted, st.get("mounted").tla_fn_get(q_str).as_bool(), "{ctx}: mounted[{q_str}]");
        assert_eq!(rec.ctx_committed, st.get("ctxCommitted").tla_fn_get(q_str).as_usize(), "{ctx}: ctxCommitted[{q_str}]");

        let origins = st.get("tokenOrigin").tla_fn_get(q_str).as_arr();
        assert_eq!(rec.origins.len(), origins.len(), "{ctx}: tokenOrigin[{q_str}] length");
        for (k, (got, exp)) in rec.origins.iter().zip(origins).enumerate() {
            assert!(exp.get("fromLaunch").as_bool(), "{ctx}: tokenOrigin[{q_str}][{k}] not launched");
            assert_eq!(got.request, ids.reqs[exp.get("req").as_str()], "{ctx}: tokenOrigin[{q_str}][{k}].req");
            let got_ranks: Vec<RankId> = got.ranks.iter().copied().collect();
            assert_eq!(got_ranks, ids.ranks(exp.get("ranks")), "{ctx}: tokenOrigin[{q_str}][{k}].ranks");
        }

        let steps = st.get("steps").tla_fn_get(q_str).as_arr();
        assert_eq!(rec.steps.len(), steps.len(), "{ctx}: steps[{q_str}] length");
        for (k, (got, exp)) in rec.steps.iter().zip(steps).enumerate() {
            assert_eq!(got.bound, exp.get("bound").as_usize(), "{ctx}: steps[{q_str}][{k}].bound");
            assert_eq!(got.context_committed, exp.get("ctxDone").as_bool(), "{ctx}: steps[{q_str}][{k}].ctxDone");
            assert_eq!(got.committed, exp.get("committed").as_usize(), "{ctx}: steps[{q_str}][{k}].committed");
            let got_ranks: Vec<RankId> = got.ranks_done.iter().copied().collect();
            assert_eq!(got_ranks, ids.ranks(exp.get("ranks")), "{ctx}: steps[{q_str}][{k}].ranks");
        }
    }
}

struct RequestsReplay {
    ids: Ids,
    max_in_flight: usize,
}

impl TraceReplay for RequestsReplay {
    type State = Requests;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        init_ctx: &str,
    ) -> Self::State {
        let m = Requests::new(self.ids.ranks.values().copied(), self.max_in_flight);
        assert_state_matches_tla(&m, steps[0].get("state"), &self.ids, init_ctx);
        m
    }

    fn step(&mut self, m: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let pre_st = step.prev_state();
        let post_st = step.post_state();
        let act = step.action;
        let args = step.args();
        let ctx = step.context();
        let ids = &self.ids;

            let q_str = args.first().map(|a| a.as_str().to_owned()).unwrap_or_default();
            let q = ids.reqs.get(&q_str).copied().unwrap_or(RequestId(0));
            let post = |var: &str| post_st.get(var).tla_fn_get(&q_str);

            let expected_out: Vec<Output> = match act {
                "Admit" => {
                    let prompt = ids.tokens(&args[1]);
                    let pending = prompt.len();
                    let seed = ids.seeds[args[2].as_str()];
                    let stop = ids.stop(&args[3]);
                    m.take(Input::Admit { request: q, prompt, seed, stop });
                    vec![Output::Admitted { request: q, pending }]
                }
                "Mount" => {
                    m.take(Input::Mount { request: q });
                    vec![Output::Mounted { request: q, resume_pos: post("recPos").as_usize() }]
                }
                "Mapped" => {
                    let prefix = args[1].as_usize();
                    m.take(Input::Mapped { request: q, prefix });
                    vec![Output::Mapped { request: q, pos: prefix }]
                }
                "Launch" => {
                    let bound = args[1].as_usize();
                    m.take(Input::Launch { request: q, bound });
                    vec![Output::Launched { request: q, bound }]
                }
                "RankFinish" => {
                    let rank = ids.ranks[args[1].as_str()];
                    m.take(Input::RankFinish { request: q, rank });
                    vec![]
                }
                "ContextCommit" => {
                    let committed = args[1].as_usize();
                    m.take(Input::ContextCommit { request: q, committed });
                    vec![Output::ContextCommitted { request: q, pos: post("ctxCommitted").as_usize() }]
                }
                "RecordCommitTokens" => {
                    let tokens = ids.tokens(&args[1]);
                    let pos = post("recPos").as_usize();
                    m.take(Input::RecordCommitTokens {
                        request: q,
                        tokens: tokens.clone(),
                        named_outputs: BTreeMap::new(),
                    });
                    if tokens.is_empty() {
                        vec![Output::PosCommitted { request: q, pos }]
                    } else {
                        vec![Output::TokensCommitted { request: q, tokens, pos }]
                    }
                }
                "RecordStop" => {
                    // The record keeps the tokens up to the j-th, the first that meets a stop fact.
                    let tokens = ids.tokens(&args[1]);
                    let kept = tokens[..args[2].as_usize()].to_vec();
                    let pos = post("recPos").as_usize();
                    m.take(Input::RecordCommitTokens { request: q, tokens, named_outputs: BTreeMap::new() });
                    vec![
                        Output::TokensCommitted { request: q, tokens: kept, pos },
                        Output::Stopped { request: q, pos },
                    ]
                }
                "RecordFinish" => {
                    m.take(Input::RecordFinish { request: q, named_outputs: BTreeMap::new() });
                    vec![Output::Finished { request: q, pos: post("recPos").as_usize() }]
                }
                "Discard" => {
                    m.take(Input::Discard { request: q });
                    vec![Output::Discarded { request: q, pos: post("recPos").as_usize() }]
                }
                "Forget" => {
                    m.take(Input::Forget { request: q });
                    vec![Output::Forgotten { request: q }]
                }
                "Preempt" => {
                    // The position the record held when the engine released its contexts.
                    let pos = pre_st.get("recPos").tla_fn_get(&q_str).as_usize();
                    m.take(Input::Preempt { request: q });
                    vec![Output::Preempted { request: q, pos }]
                }
                "Lose" => {
                    m.take(Input::Lose { request: q });
                    vec![Output::Lost { request: q, pos: post("recPos").as_usize() }]
                }
                other => panic!("{ctx}: unhandled Requests action {other:?}"),
            };

            let got_out = drain(m);
            assert_eq!(got_out, expected_out, "{ctx}: item-for-item Output mismatch");
            assert_state_matches_tla(m, post_st, ids, &ctx);
            StepAction::Continue
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JsonValue::parse(&raw).expect("parse JSON");
    let constants = root.get("constants");
    let ids = Ids {
        reqs: numbered_ids(constants.get("MCRequests").tla_str_set(), 1)
            .into_iter()
            .map(|(k, v)| (k, RequestId(v)))
            .collect(),
        ranks: numbered_ids(constants.get("MCRanks").tla_str_set(), 0),
        toks: numbered_ids(constants.get("MCTokens").tla_str_set(), 1),
        seeds: numbered_ids(constants.get("MCSeeds").tla_str_set(), 1),
    };
    let max_in_flight = constants.get("MCMaxInFlight").as_usize();
    let report = ReplayDriver::new(RequestsReplay { ids, max_in_flight }).run(&root);
    println!("{}", report.summary_line("requests"));
}

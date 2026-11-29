use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::machine::{Machine, drain};
use evoserve_core::requests::{Input, Output, RankId, RecordState, Requests, Stop, Token};

/// The model's symbols (requests, ranks, tokens, seeds) and the ids the machine knows them by.
struct Ids {
    reqs: BTreeMap<String, u64>,
    ranks: BTreeMap<String, RankId>,
    toks: BTreeMap<String, Token>,
    seeds: BTreeMap<String, u64>,
}

impl Ids {
    fn tokens(&self, v: &JVal) -> Vec<Token> {
        v.as_arr().iter().map(|t| self.toks[t.as_str()]).collect()
    }

    /// The machine's `Stop` for a `StopRecs` record; its end-of-sequence tokens in id order.
    fn stop(&self, v: &JVal) -> Stop {
        let mut eos: Vec<Token> = v.get("eos").as_tla_set().iter().map(|t| self.toks[t.as_str()]).collect();
        eos.sort();
        Stop {
            max_tokens: v.get("max").as_u64() as u32,
            min_tokens: v.get("min").as_u64() as u32,
            eos,
            ignore_eos: v.get("ignore").as_bool(),
        }
    }

    fn ranks(&self, v: &JVal) -> Vec<RankId> {
        let mut out: Vec<RankId> = v.as_tla_set().iter().map(|r| self.ranks[r.as_str()]).collect();
        out.sort();
        out
    }
}

fn numbered<T: TryFrom<usize>>(names: &BTreeSet<String>, first: usize) -> BTreeMap<String, T>
where
    T::Error: std::fmt::Debug,
{
    names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), T::try_from(i + first).unwrap()))
        .collect()
}

fn assert_state_matches_tla(m: &Requests, st: &JVal, ids: &Ids, ctx: &str) {
    assert_eq!(m.engine_alive(), st.get("engineAlive").as_bool(), "{ctx}: engine_alive");
    assert_eq!(m.engine_gen(), st.get("engineGen").as_u64(), "{ctx}: engine_gen");
    assert_eq!(m.loss_count(), st.get("lossCount").as_u64(), "{ctx}: loss_count");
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
            assert_eq!(got.engine_gen, exp.get("gen").as_u64(), "{ctx}: steps[{q_str}][{k}].gen");
            assert_eq!(got.bound, exp.get("bound").as_usize(), "{ctx}: steps[{q_str}][{k}].bound");
            assert_eq!(got.context_committed, exp.get("ctxDone").as_bool(), "{ctx}: steps[{q_str}][{k}].ctxDone");
            assert_eq!(got.committed, exp.get("committed").as_usize(), "{ctx}: steps[{q_str}][{k}].committed");
            let got_ranks: Vec<RankId> = got.ranks_done.iter().copied().collect();
            assert_eq!(got_ranks, ids.ranks(exp.get("ranks")), "{ctx}: steps[{q_str}][{k}].ranks");
        }
    }
}

/// The running requests of a state, in id order (`EngineLost`, `EngineRestarted`).
fn running(st: &JVal, ids: &Ids) -> Vec<u64> {
    ids.reqs
        .iter()
        .filter(|(q, _)| st.get("rstate").tla_fn_get(q).as_str() == "running")
        .map(|(_, &id)| id)
        .collect()
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();
    let constants = root.get("constants");

    // The configuration's constants name every rank, token, seed and request.
    let set = |name: &str| -> BTreeSet<String> {
        constants.get(name).as_tla_set().iter().map(|v| v.as_str().to_owned()).collect()
    };
    let ids = Ids {
        reqs: numbered(&set("MCRequests"), 1),
        ranks: numbered(&set("MCRanks"), 0),
        toks: numbered(&set("MCTokens"), 1),
        seeds: numbered(&set("MCSeeds"), 1),
    };
    let max_in_flight = constants.get("MCMaxInFlight").as_usize();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let mut m = Requests::new(ids.ranks.values().copied(), max_in_flight);
        assert_state_matches_tla(&m, steps[0].get("state"), &ids, &format!("{cfg_name} trace#{ti} Init"));

        for si in 1..steps.len() {
            let pre_st = steps[si - 1].get("state");
            let post_st = steps[si].get("state");
            let act = steps[si].get("action").as_str();
            let args = steps[si].get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            let q_str = args.first().map(|a| a.as_str().to_owned()).unwrap_or_default();
            let q = ids.reqs.get(&q_str).copied().unwrap_or(0);
            let post = |var: &str| post_st.get(var).tla_fn_get(&q_str);
            let after_loss = post_st.get("lossCount").as_u64() > 0;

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
                    vec![Output::Mounted { request: q, resume_pos: post("recPos").as_usize(), after_loss }]
                }
                "Mapped" => {
                    let prefix = args[1].as_usize();
                    m.take(Input::Mapped { request: q, prefix });
                    vec![Output::Mapped { request: q, pos: prefix }]
                }
                "Launch" => {
                    let bound = args[1].as_usize();
                    m.take(Input::Launch { request: q, bound });
                    vec![Output::Launched { request: q, engine_gen: post_st.get("engineGen").as_u64(), bound }]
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
                        vec![Output::TokensCommitted { request: q, tokens, pos, after_loss }]
                    }
                }
                "RecordStop" => {
                    // The record keeps the tokens up to the j-th, the first that meets a stop fact.
                    let tokens = ids.tokens(&args[1]);
                    let kept = tokens[..args[2].as_usize()].to_vec();
                    let pos = post("recPos").as_usize();
                    m.take(Input::RecordCommitTokens { request: q, tokens, named_outputs: BTreeMap::new() });
                    vec![
                        Output::TokensCommitted { request: q, tokens: kept, pos, after_loss },
                        Output::Stopped { request: q, pos, after_loss },
                    ]
                }
                "RecordFinish" => {
                    m.take(Input::RecordFinish { request: q, named_outputs: BTreeMap::new() });
                    vec![Output::Finished { request: q, pos: post("recPos").as_usize(), after_loss }]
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
                "LoseEngine" => {
                    m.take(Input::LoseEngine);
                    vec![Output::EngineLost { resumable: running(post_st, &ids) }]
                }
                "RestartEngine" => {
                    m.take(Input::RestartEngine);
                    vec![Output::EngineRestarted {
                        engine_gen: post_st.get("engineGen").as_u64(),
                        resumable: running(post_st, &ids),
                    }]
                }
                other => panic!("{ctx}: unhandled Requests action {other:?}"),
            };

            let got_out = drain(&mut m);
            assert_eq!(got_out, expected_out, "{ctx}: item-for-item Output mismatch");
            assert_state_matches_tla(&m, post_st, &ids, &ctx);
        }
    }

    println!(
        "ok    tlc->rust requests {cfg_name}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

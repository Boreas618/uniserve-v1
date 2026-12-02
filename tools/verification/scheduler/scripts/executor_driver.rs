use std::collections::{BTreeMap, BTreeSet};
use evoserve_core::machine::{Machine, drain};
use evoserve_core::scheduler::{
    BatchSeq, Executor, ExecutorInput, ExecutorOutput, Position, StampId, Unit,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RankSnap {
    at: usize,
    table: Vec<(Position, Unit)>,
    launched: BatchSeq,
    running: Vec<(BatchSeq, Vec<(Position, Unit)>)>,
    done: BatchSeq,
    ended: BatchSeq,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StampSnap {
    id: StampId,
    position: Position,
    unit: Unit,
    rank_stamps: Vec<Option<BatchSeq>>,
    collected: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExecDebugSnap {
    jobs_len: usize,
    nbatch: BatchSeq,
    ranks: Vec<RankSnap>,
    stamps: Vec<StampSnap>,
    word: BatchSeq,
}

/// Minimal recursive parser for `format!("{exec:?}")` so we verify every rank table,
/// running stream queue (including read snapshots), pending stamp table, and word
/// against `KvExecutor.tla` without altering `core/src/scheduler/executor.rs`.
struct Dbg<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Dbg<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.i).copied()
    }
    fn eat(&mut self, lit: &str) {
        self.ws();
        assert!(
            self.b[self.i..].starts_with(lit.as_bytes()),
            "expected {lit:?} at {:?}",
            std::str::from_utf8(&self.b[self.i..self.b.len().min(self.i + 40)]).unwrap()
        );
        self.i += lit.len();
    }
    fn try_eat(&mut self, lit: &str) -> bool {
        self.ws();
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn u64(&mut self) -> u64 {
        self.ws();
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i]).unwrap().parse().unwrap()
    }
    fn skip_balanced(&mut self, open: u8, close: u8) {
        self.ws();
        assert_eq!(self.b[self.i], open);
        let mut depth = 0usize;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == open {
                depth += 1;
            } else if c == close {
                depth -= 1;
                if depth == 0 {
                    return;
                }
            }
        }
        panic!("unterminated balanced block");
    }
    fn parse_table(&mut self) -> Vec<(Position, Unit)> {
        self.eat("[");
        let mut out = Vec::new();
        if self.try_eat("]") {
            return out;
        }
        loop {
            self.eat("(");
            let p = self.u64() as Position;
            self.eat(",");
            let u = self.u64() as Unit;
            self.eat(")");
            out.push((p, u));
            if self.try_eat(",") {
                continue;
            }
            self.eat("]");
            return out;
        }
    }
    fn parse_running_queue(&mut self) -> Vec<(BatchSeq, Vec<(Position, Unit)>)> {
        self.eat("RunningQueue { slots: [");
        let mut slots: Vec<Option<(BatchSeq, Vec<(Position, Unit)>)>> = Vec::new();
        if !self.try_eat("]") {
            loop {
                if self.try_eat("None") {
                    slots.push(None);
                } else {
                    self.eat("Some((");
                    let seq = self.u64();
                    self.eat(",");
                    let tbl = self.parse_table();
                    self.eat("))");
                    slots.push(Some((seq, tbl)));
                }
                if self.try_eat(",") {
                    continue;
                }
                self.eat("]");
                break;
            }
        }
        self.eat(", head: ");
        let head = self.u64() as usize;
        self.eat("}");
        slots[head..]
            .iter()
            .map(|opt| opt.clone().expect("active slot must be Some"))
            .collect()
    }
    fn parse_rank(&mut self) -> RankSnap {
        self.eat("RankState { at: ");
        let at = self.u64() as usize;
        self.eat(", table: ");
        let table = self.parse_table();
        self.eat(", launched: ");
        let launched = self.u64();
        self.eat(", running: ");
        let running = self.parse_running_queue();
        self.eat(", done: ");
        let done = self.u64();
        self.eat(", ended: ");
        let ended = self.u64();
        self.eat("}");
        RankSnap { at, table, launched, running, done, ended }
    }
    fn parse_stamp(&mut self) -> StampSnap {
        self.eat("StampEntry { id: ");
        let id = self.u64();
        self.eat(", position: ");
        let position = self.u64() as Position;
        self.eat(", unit: ");
        let unit = self.u64() as Unit;
        self.eat(", rank_stamps: [");
        let mut rank_stamps = Vec::new();
        if !self.try_eat("]") {
            loop {
                if self.try_eat("None") {
                    rank_stamps.push(None);
                } else {
                    self.eat("Some(");
                    let v = self.u64();
                    self.eat(")");
                    rank_stamps.push(Some(v));
                }
                if self.try_eat(",") {
                    continue;
                }
                self.eat("]");
                break;
            }
        }
        self.eat(", collected: ");
        let collected = self.u64() as usize;
        self.eat("}");
        StampSnap { id, position, unit, rank_stamps, collected }
    }
    fn count_jobs_list(&mut self) -> usize {
        self.eat("[");
        if self.try_eat("]") {
            return 0;
        }
        let mut count = 0usize;
        loop {
            // Each job is `Map { ... }`, `Stamp { ... }`, or `Batch { ... }`.
            while let Some(c) = self.peek() {
                if c == b'{' {
                    self.skip_balanced(b'{', b'}');
                    break;
                }
                self.i += 1;
            }
            count += 1;
            if self.try_eat(",") {
                continue;
            }
            self.eat("]");
            return count;
        }
    }
}

fn parse_exec_debug(exec: &Executor) -> ExecDebugSnap {
    let raw = format!("{exec:?}");
    let mut d = Dbg::new(&raw);
    d.eat("Executor { jobs: ");
    let jobs_len = d.count_jobs_list();
    d.eat(", nbatch: ");
    let nbatch = d.u64();
    d.eat(", next_stamp_id: ");
    let _next_stamp_id = d.u64();
    d.eat(", ranks: [");
    let mut ranks = Vec::new();
    if !d.try_eat("]") {
        loop {
            ranks.push(d.parse_rank());
            if d.try_eat(",") {
                continue;
            }
            d.eat("]");
            break;
        }
    }
    d.eat(", stamps: [");
    let mut stamps = Vec::new();
    if !d.try_eat("]") {
        loop {
            stamps.push(d.parse_stamp());
            if d.try_eat(",") {
                continue;
            }
            d.eat("]");
            break;
        }
    }
    d.eat(", word: ");
    let word = d.u64();
    ExecDebugSnap { jobs_len, nbatch, ranks, stamps, word }
}

fn assert_executor_matches_tla(
    exec: &Executor,
    st: &JVal,
    rank_names: &[String],
    pos_names: &[String],
    pos_ids: &BTreeMap<String, Position>,
    unit_ids: &BTreeMap<String, Unit>,
    submitted: &BTreeMap<StampId, (Position, Unit, BatchSeq)>,
    ctx: &str,
) {
    exec.check()
        .unwrap_or_else(|e| panic!("{ctx}: Executor::check failed: {e}"));
    assert_eq!(exec.rank_count(), rank_names.len() as u32, "{ctx}: rank_count");
    assert_eq!(exec.completed_word(), st.get("word").as_u64(), "{ctx}: word");
    assert_eq!(exec.last_batch(), st.get("nbatch").as_u64(), "{ctx}: nbatch");

    let snap = parse_exec_debug(exec);
    assert_eq!(snap.jobs_len, st.get("jobs").as_arr().len(), "{ctx}: jobs len");
    assert_eq!(snap.nbatch, st.get("nbatch").as_u64(), "{ctx}: snap nbatch");
    assert_eq!(snap.word, st.get("word").as_u64(), "{ctx}: snap word");
    assert_eq!(snap.ranks.len(), rank_names.len(), "{ctx}: ranks len");

    for (ri, r_name) in rank_names.iter().enumerate() {
        let rk = &snap.ranks[ri];
        assert_eq!(rk.at, st.get("at").tla_fn_get(r_name).as_usize(), "{ctx}: at[{r_name}]");
        assert_eq!(rk.launched, st.get("launched").tla_fn_get(r_name).as_u64(), "{ctx}: launched[{r_name}]");
        assert_eq!(rk.done, st.get("done").tla_fn_get(r_name).as_u64(), "{ctx}: done[{r_name}]");
        assert_eq!(rk.ended, st.get("ended").tla_fn_get(r_name).as_u64(), "{ctx}: ended[{r_name}]");

        // Compare rank's device block table (`tbl[r]`).
        let tla_tbl = st.get("tbl").tla_fn_get(r_name);
        let mut exp_tbl: Vec<(Position, Unit)> = Vec::new();
        for p_name in pos_names {
            let u_str = tla_tbl.tla_fn_get(p_name).as_str();
            if u_str != "none" {
                exp_tbl.push((pos_ids[p_name], unit_ids[u_str]));
            }
        }
        exp_tbl.sort();
        assert_eq!(rk.table, exp_tbl, "{ctx}: tbl[{r_name}]");

        // Compare rank's running stream queue (`running[r]`) including every read entry.
        let mut exp_running: Vec<(BatchSeq, Vec<(Position, Unit)>)> = Vec::new();
        for b in st.get("running").tla_fn_get(r_name).as_tla_set() {
            let n = b.get("n").as_u64();
            let mut reads: Vec<(Position, Unit)> = b
                .get("reads")
                .as_tla_set()
                .iter()
                .map(|pair| {
                    let arr = pair.as_arr();
                    (pos_ids[arr[0].as_str()], unit_ids[arr[1].as_str()])
                })
                .collect();
            reads.sort();
            exp_running.push((n, reads));
        }
        exp_running.sort_by_key(|(n, _)| *n);
        assert_eq!(rk.running, exp_running, "{ctx}: running[{r_name}]");
    }

    // Compare pending stamp collection (`stamps`) and completed stamps (`submitted`).
    let tla_stamps = st.get("stamps").as_arr();
    let tla_jobs = st.get("jobs").as_arr();
    let mut job_by_stamp_id: BTreeMap<StampId, (Position, Unit)> = BTreeMap::new();
    for j in tla_jobs {
        if j.get("k").as_str() == "stamp" {
            job_by_stamp_id.insert(
                j.get("id").as_u64(),
                (pos_ids[j.get("p").as_str()], unit_ids[j.get("u").as_str()]),
            );
        }
    }

    let mut snap_stamps_by_id: BTreeMap<StampId, &StampSnap> = BTreeMap::new();
    for s in &snap.stamps {
        snap_stamps_by_id.insert(s.id, s);
    }

    let mut expected_pending_ids: BTreeSet<StampId> = BTreeSet::new();
    for (idx, st_fn) in tla_stamps.iter().enumerate() {
        let id = (idx + 1) as StampId;
        let (exp_p, exp_u) = job_by_stamp_id[&id];
        let mut exp_rs: Vec<Option<BatchSeq>> = Vec::new();
        let mut collected = 0usize;
        let mut max_s: BatchSeq = 0;
        for r_name in rank_names {
            let v = st_fn.tla_fn_get(r_name).as_i64();
            if v < 0 {
                exp_rs.push(None);
            } else {
                let u = v as BatchSeq;
                exp_rs.push(Some(u));
                collected += 1;
                if u > max_s {
                    max_s = u;
                }
            }
        }
        if collected < rank_names.len() {
            expected_pending_ids.insert(id);
            let got_s = snap_stamps_by_id
                .get(&id)
                .unwrap_or_else(|| panic!("{ctx}: missing pending stamp id={id}"));
            assert_eq!(got_s.position, exp_p, "{ctx}: stamp[{id}].position");
            assert_eq!(got_s.unit, exp_u, "{ctx}: stamp[{id}].unit");
            assert_eq!(got_s.rank_stamps, exp_rs, "{ctx}: stamp[{id}].rank_stamps");
            assert_eq!(got_s.collected, collected, "{ctx}: stamp[{id}].collected");
        } else {
            assert!(
                !snap_stamps_by_id.contains_key(&id),
                "{ctx}: fully stamped id={id} should have been submitted & removed"
            );
            assert_eq!(
                submitted.get(&id),
                Some(&(exp_p, exp_u, max_s)),
                "{ctx}: submitted stamp[{id}] mismatch"
            );
        }
    }
    assert_eq!(
        snap_stamps_by_id.keys().copied().collect::<BTreeSet<_>>(),
        expected_pending_ids,
        "{ctx}: pending stamp id set mismatch"
    );
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JParser::new(&raw).parse();
    let cfg_name = root.get("config").as_str();
    let traces = root.get("traces").as_arr();

    let mut total_steps = 0usize;
    let mut actions_seen: BTreeSet<String> = BTreeSet::new();
    let mut stamped_outs = 0usize;
    let mut word_outs = 0usize;

    for (ti, tr) in traces.iter().enumerate() {
        let steps = tr.as_arr();
        let init_st = steps[0].get("state");

        let mut rank_names: Vec<String> = init_st
            .get("at")
            .as_tla_fn()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        rank_names.sort();
        let rank_ids: BTreeMap<String, u32> = rank_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();

        let mut pos_names: Vec<String> = init_st
            .get("owner")
            .as_tla_fn()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        pos_names.sort();
        let pos_ids: BTreeMap<String, Position> = pos_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as Position))
            .collect();

        let mut unit_names: Vec<String> = init_st
            .get("free")
            .as_tla_set()
            .iter()
            .map(|v| v.as_str().to_owned())
            .collect();
        unit_names.sort();
        let unit_ids: BTreeMap<String, Unit> = unit_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), (i + 1) as Unit))
            .collect();

        let mut exec = Executor::new(rank_names.len() as u32);
        let mut submitted: BTreeMap<StampId, (Position, Unit, BatchSeq)> = BTreeMap::new();

        assert_executor_matches_tla(
            &exec,
            init_st,
            &rank_names,
            &pos_names,
            &pos_ids,
            &unit_ids,
            &submitted,
            &format!("{cfg_name} trace#{ti} Init"),
        );

        for si in 1..steps.len() {
            let prev_st = steps[si - 1].get("state");
            let post_st = steps[si].get("state");
            let act = steps[si].get("action").as_str();
            let args = steps[si].get("args").as_arr();
            let ctx = format!("{cfg_name} trace#{ti} step#{si} {act}");
            actions_seen.insert(act.to_owned());
            total_steps += 1;

            match act {
                "Allocate" => {
                    let p = pos_ids[args[0].as_str()];
                    let u = unit_ids[args[1].as_str()];
                    exec.take(ExecutorInput::Map { position: p, unit: u });
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: Allocate output");
                }
                "Release" => {
                    let p_name = args[0].as_str();
                    let u_name = prev_st.get("owner").tla_fn_get(p_name).as_str();
                    let p = pos_ids[p_name];
                    let u = unit_ids[u_name];
                    exec.take(ExecutorInput::Release { position: p, unit: u });
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: Release output");
                }
                "Batch" => {
                    exec.take(ExecutorInput::HandBatch);
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: Batch output");
                }
                "Step" => {
                    let r_name = args[0].as_str();
                    let r = rank_ids[r_name];
                    let prev_at = prev_st.get("at").tla_fn_get(r_name).as_usize();
                    let job = &prev_st.get("jobs").as_arr()[prev_at];
                    exec.take(ExecutorInput::RankStep { rank: r });
                    let got = drain(&mut exec);

                    if job.get("k").as_str() == "stamp" {
                        let id = job.get("id").as_u64();
                        let st_fn = &post_st.get("stamps").as_arr()[(id - 1) as usize];
                        let mut all_done = true;
                        let mut max_s: BatchSeq = 0;
                        for rn in &rank_names {
                            let v = st_fn.tla_fn_get(rn).as_i64();
                            if v < 0 {
                                all_done = false;
                            } else if (v as BatchSeq) > max_s {
                                max_s = v as BatchSeq;
                            }
                        }
                        if all_done {
                            let p = pos_ids[job.get("p").as_str()];
                            let u = unit_ids[job.get("u").as_str()];
                            assert_eq!(
                                got,
                                vec![ExecutorOutput::SubmitStamped {
                                    id,
                                    position: p,
                                    unit: u,
                                    stamp: max_s,
                                }],
                                "{ctx}: final rank stamp must emit SubmitStamped"
                            );
                            assert!(submitted.insert(id, (p, u, max_s)).is_none());
                            stamped_outs += 1;
                        } else {
                            assert_eq!(got, vec![], "{ctx}: partial rank stamp output");
                        }
                    } else {
                        assert_eq!(got, vec![], "{ctx}: map/batch Step output");
                    }
                }
                "Submit" => {
                    // TLA+ separates `Submit(i)` from the last rank's `Step(r)`; Rust emits
                    // `SubmitStamped` atomically on the final rank step. Cross-check the exact tuple!
                    let job_idx = args[0].as_usize() - 1;
                    let job = &post_st.get("jobs").as_arr()[job_idx];
                    let id = job.get("id").as_u64();
                    let p = pos_ids[job.get("p").as_str()];
                    let u = unit_ids[job.get("u").as_str()];
                    let st_fn = &post_st.get("stamps").as_arr()[(id - 1) as usize];
                    let exp_s = rank_names
                        .iter()
                        .map(|rn| st_fn.tla_fn_get(rn).as_u64())
                        .max()
                        .unwrap();
                    assert_eq!(
                        submitted.get(&id),
                        Some(&(p, u, exp_s)),
                        "{ctx}: Submit(i) does not match Rust SubmitStamped"
                    );
                }
                "Take" => {
                    // Pool R3 take: verify `completed_word >= q.s` and no running batch accesses `(p, u)`.
                    let q = &args[0];
                    let q_p = pos_ids[q.get("p").as_str()];
                    let q_u = unit_ids[q.get("u").as_str()];
                    let q_s = q.get("s").as_u64();
                    assert!(
                        exec.completed_word() >= q_s,
                        "{ctx}: Take with word {} < stamp {q_s}",
                        exec.completed_word()
                    );
                    let snap = parse_exec_debug(&exec);
                    for rk in &snap.ranks {
                        for (b_seq, reads) in &rk.running {
                            assert!(
                                !reads.contains(&(q_p, q_u)),
                                "{ctx}: running batch {b_seq} still reads freed ({q_p},{q_u})!"
                            );
                        }
                    }
                }
                "Next" => {
                    // TLC labels state-dependent existential disjuncts (`Submit(i)` over `1..Len(jobs)`
                    // and `Take(q)` over `pending`) as `Next` with empty args; decode from state diff.
                    let prev_sent: BTreeSet<u64> = prev_st
                        .get("sent")
                        .as_tla_set()
                        .iter()
                        .map(|v| v.as_u64())
                        .collect();
                    let post_sent: BTreeSet<u64> = post_st
                        .get("sent")
                        .as_tla_set()
                        .iter()
                        .map(|v| v.as_u64())
                        .collect();
                    let prev_pend: BTreeSet<(Position, Unit, BatchSeq)> = prev_st
                        .get("pending")
                        .as_tla_set()
                        .iter()
                        .map(|q| {
                            (
                                pos_ids[q.get("p").as_str()],
                                unit_ids[q.get("u").as_str()],
                                q.get("s").as_u64(),
                            )
                        })
                        .collect();
                    let post_pend: BTreeSet<(Position, Unit, BatchSeq)> = post_st
                        .get("pending")
                        .as_tla_set()
                        .iter()
                        .map(|q| {
                            (
                                pos_ids[q.get("p").as_str()],
                                unit_ids[q.get("u").as_str()],
                                q.get("s").as_u64(),
                            )
                        })
                        .collect();

                    if post_sent.len() == prev_sent.len() + 1 {
                        // `Submit(i)` added one stamp id to `sent` and its `(p, u, s)` to `pending`.
                        actions_seen.remove("Next");
                        actions_seen.insert("Submit".to_owned());
                        let id = *post_sent.difference(&prev_sent).next().unwrap();
                        let added: Vec<_> = post_pend.difference(&prev_pend).copied().collect();
                        assert_eq!(added.len(), 1, "{ctx}: Submit expected 1 new pending item");
                        assert_eq!(
                            submitted.get(&id),
                            Some(&added[0]),
                            "{ctx}: Submit({id}) tuple {:?} does not match Rust SubmitStamped {:?}",
                            added[0],
                            submitted.get(&id)
                        );
                    } else if prev_pend.len() == post_pend.len() + 1 {
                        // `Take(q)` removed one pending release `(p, u, s)` once `word >= s`.
                        actions_seen.remove("Next");
                        actions_seen.insert("Take".to_owned());
                        let (q_p, q_u, q_s) = *prev_pend.difference(&post_pend).next().unwrap();
                        assert!(
                            exec.completed_word() >= q_s,
                            "{ctx}: Take with word {} < stamp {q_s}",
                            exec.completed_word()
                        );
                        let snap = parse_exec_debug(&exec);
                        for rk in &snap.ranks {
                            for (b_seq, reads) in &rk.running {
                                assert!(
                                    !reads.contains(&(q_p, q_u)),
                                    "{ctx}: running batch {b_seq} still reads freed ({q_p},{q_u})!"
                                );
                            }
                        }
                    } else {
                        panic!(
                            "{ctx}: unrecognized Next step (prev_sent={prev_sent:?} post_sent={post_sent:?} prev_pend={prev_pend:?} post_pend={post_pend:?})"
                        );
                    }
                }
                "DeviceEnd" => {
                    let r = rank_ids[args[0].as_str()];
                    exec.take(ExecutorInput::DeviceEnd { rank: r });
                    assert_eq!(drain(&mut exec), vec![], "{ctx}: DeviceEnd output");
                }
                "Report" => {
                    let r = rank_ids[args[0].as_str()];
                    let prev_word = prev_st.get("word").as_u64();
                    let post_word = post_st.get("word").as_u64();
                    exec.take(ExecutorInput::ReportEnded { rank: r });
                    let got = drain(&mut exec);
                    if post_word > prev_word {
                        assert_eq!(
                            got,
                            vec![ExecutorOutput::WordAdvanced { word: post_word }],
                            "{ctx}: WordAdvanced output mismatch"
                        );
                        word_outs += 1;
                    } else {
                        assert_eq!(got, vec![], "{ctx}: non-advancing Report output");
                    }
                }
                other => panic!("{ctx}: unhandled KvExecutor action {other:?}"),
            }

            assert_executor_matches_tla(
                &exec,
                post_st,
                &rank_names,
                &pos_names,
                &pos_ids,
                &unit_ids,
                &submitted,
                &ctx,
            );
        }
    }

    println!(
        "ok    tlc->rust executor {cfg_name}: {} traces, {} steps, {} SubmitStamped, {} WordAdvanced, {} actions ({}), 0 mismatches",
        traces.len(),
        total_steps,
        stamped_outs,
        word_outs,
        actions_seen.len(),
        actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

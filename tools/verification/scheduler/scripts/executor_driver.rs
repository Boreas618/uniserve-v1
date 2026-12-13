// TLC -> Rust: behaviours of `KvExecutor.tla` (`MC_Executor`) drive the executor's parties
// (`hlse_core::executor::{Sequencer, Rank, merge, Watermark}`) the way the engine runs them: the
// route draws a batch's number from the `Sequencer`, each rank's worker thread launches its
// batches in the order of their numbers and ends them on its `Rank`, applies the table jobs in
// their order and stamps a release with the rank's last launched batch, a release's stamps over
// the ranks fold through `merge`, and each rank's ended number is reported to the `Watermark`. A rank
// launches a batch once it applied the table jobs the batch reads the tables behind, and applies
// a release once it launched the last batch handed before the release (`worker::queue`, "Two
// lanes"); the driver checks both of the steps the model takes.
//
// The parties keep only their own facts, so what exists only in the model (the table jobs, the
// table jobs each batch reads the tables behind, how far each rank applied them, each rank's
// device table, the entries each running batch reads, the stamps of each release per rank) is
// kept here, in the driver, exactly as `KvExecutor.tla` states it. After every step the parties'
// values are compared with the model's state: the sequencer's last number with `nbatch`, each
// rank's last launched with `launched`, each rank's ended number with the largest `done` the
// model allows (and `done` at or below it), each release's merged stamp with the stamp `Submit`
// puts in `pending`, and the word with `word`.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};
use hlse_core::executor::{BatchSeq, Position, Rank, Sequencer, Unit, Watermark, merge};

/// A stamp job's index in the model's `stamps` sequence (from 1).
type StampId = u64;

/// One of the group's table jobs: every rank applies them in this order. A release names the
/// last batch handed before it (`after`).
#[derive(Clone, Copy, Debug)]
enum TableJob {
    Map { position: Position, unit: Unit },
    Stamp { id: StampId, position: Position, unit: Unit, after: BatchSeq },
}

/// The entries one batch reads, ascending by position.
type Reads = Vec<(Position, Unit)>;

/// The executor of one group: its parties, and what the model holds beside them.
struct Group {
    sequencer: Sequencer,
    ranks: Vec<Rank>,
    word: Watermark,
    /// The table jobs handed, in order (`tables` of the model).
    log: Vec<TableJob>,
    /// Per batch handed, by its number from 1, the table jobs it reads the tables behind
    /// (`needs`).
    needs: Vec<usize>,
    /// Per rank, how many table jobs it applied (`applied`).
    applied: Vec<usize>,
    /// Per rank, its device block table (`tbl`).
    tables: Vec<BTreeMap<Position, Unit>>,
    /// Per rank, its batches still open with the entries each read at its launch (`running`).
    running: Vec<BTreeMap<BatchSeq, Reads>>,
    /// Per release, the stamp each rank gave it, `None` before the rank applied it (`stamps`).
    stamps: BTreeMap<StampId, Vec<Option<BatchSeq>>>,
    /// Per release every rank stamped, its position, unit and merged stamp.
    merged: BTreeMap<StampId, (Position, Unit, BatchSeq)>,
    /// Per rank, the number it last reported to the word (`ended`).
    reported: Vec<BatchSeq>,
}

impl Group {
    fn new(ranks: usize) -> Self {
        Self {
            sequencer: Sequencer::new(),
            ranks: (0..ranks).map(|_| Rank::new()).collect(),
            word: Watermark::new(ranks),
            log: Vec::new(),
            needs: Vec::new(),
            applied: vec![0; ranks],
            tables: vec![BTreeMap::new(); ranks],
            running: vec![BTreeMap::new(); ranks],
            stamps: BTreeMap::new(),
            merged: BTreeMap::new(),
            reported: vec![0; ranks],
        }
    }

    /// Rank `r` launches its next batch (`Launch(r)`), once it applied the table jobs the batch
    /// reads the tables behind; the batch reads the rank's table.
    fn launch(&mut self, r: usize, ctx: &str) {
        let seq = self.ranks[r].launched() + 1;
        let need = self.needs[usize::try_from(seq).unwrap() - 1];
        assert!(
            self.applied[r] >= need,
            "{ctx}: rank {r} launched batch {seq} having applied {} of the {need} table jobs it reads behind",
            self.applied[r]
        );
        assert!(self.ranks[r].launch(seq), "{ctx}: rank {r} refused the launch of {seq}");
        let reads: Reads = self.tables[r].iter().map(|(&p, &u)| (p, u)).collect();
        self.running[r].insert(seq, reads);
    }

    /// Rank `r` applies its next table job (`Apply(r)`); returns the release it completed, if its
    /// stamp was the last one missing.
    fn apply(&mut self, r: usize, ctx: &str) -> Option<StampId> {
        let job = self.log[self.applied[r]];
        self.applied[r] += 1;

        match job {
            TableJob::Map { position, unit } => {
                self.tables[r].insert(position, unit);
                None
            }
            TableJob::Stamp { id, position, unit, after } => {
                // The worker thread applies a release once it launched the last batch handed
                // before it, and stamps it with the last batch its rank launched.
                let launched = self.ranks[r].launched();
                assert!(launched >= after, "{ctx}: rank {r} stamped release {id} at {launched}, before batch {after}");
                self.tables[r].remove(&position);
                let rank_stamps = self.stamps.get_mut(&id).expect("stamp job without its slot");
                rank_stamps[r] = Some(launched);

                if rank_stamps.iter().any(Option::is_none) {
                    return None;
                }
                // Every rank applied it: its stamps fold through `merge`, as the engine's
                // completion adds each rank's stamp to the request.
                let stamp = rank_stamps.iter().map(|s| s.unwrap()).reduce(merge).unwrap();
                self.merged.insert(id, (position, unit, stamp));
                Some(id)
            }
        }
    }
}

/// The largest number the model lets rank `r` state ended in state `st`: one below its smallest
/// batch still running, or its last launched when none runs.
fn largest_done(st: &JsonValue, r_name: &str) -> BatchSeq {
    let running = st.get("running").tla_fn_get(r_name).as_tla_set();
    match running.iter().map(|b| b.get("n").as_u64()).min() {
        Some(n) => n - 1,
        None => st.get("launched").tla_fn_get(r_name).as_u64(),
    }
}

/// The model's names of the ranks, positions and units, and the driver's numbers for them.
struct Names {
    ranks: Vec<String>,
    positions: Vec<String>,
    position_ids: BTreeMap<String, Position>,
    unit_ids: BTreeMap<String, Unit>,
}

impl Names {
    fn of(init: &JsonValue) -> Self {
        let mut ranks: Vec<String> = init.get("applied").as_tla_fn().into_iter().map(|(k, _)| k).collect();
        ranks.sort();
        let mut positions: Vec<String> = init.get("owner").as_tla_fn().into_iter().map(|(k, _)| k).collect();
        positions.sort();
        let mut units: Vec<String> = init.get("free").as_tla_set().iter().map(|v| v.as_str().to_owned()).collect();
        units.sort();

        let position_ids = positions.iter().enumerate().map(|(i, s)| (s.clone(), i as Position)).collect();
        let unit_ids = units.iter().enumerate().map(|(i, s)| (s.clone(), (i + 1) as Unit)).collect();
        Self { ranks, positions, position_ids, unit_ids }
    }

    fn rank(&self, name: &str) -> usize {
        self.ranks.iter().position(|r| r == name).unwrap_or_else(|| panic!("unknown rank {name}"))
    }

    fn entry(&self, pair: &JsonValue) -> (Position, Unit) {
        let arr = pair.as_arr();
        (self.position_ids[arr[0].as_str()], self.unit_ids[arr[1].as_str()])
    }

    fn release(&self, q: &JsonValue) -> (Position, Unit, BatchSeq) {
        (self.position_ids[q.get("p").as_str()], self.unit_ids[q.get("u").as_str()], q.get("s").as_u64())
    }
}

/// The group's parties and the driver's bookkeeping agree with the model's state `st`.
fn assert_matches(g: &Group, st: &JsonValue, names: &Names, ctx: &str) {
    assert_eq!(g.sequencer.last(), st.get("nbatch").as_u64(), "{ctx}: Sequencer::last vs nbatch");
    assert_eq!(g.word.word(), st.get("word").as_u64(), "{ctx}: Watermark::word vs word");
    assert_eq!(g.word.reporters(), names.ranks.len(), "{ctx}: Watermark::reporters");
    assert_eq!(g.log.len(), st.get("tables").as_arr().len(), "{ctx}: tables");
    let needs: Vec<usize> = st.get("needs").as_arr().iter().map(JsonValue::as_usize).collect();
    assert_eq!(g.needs, needs, "{ctx}: needs");

    for (r, r_name) in names.ranks.iter().enumerate() {
        let rank = &g.ranks[r];
        let done = st.get("done").tla_fn_get(r_name).as_u64();
        assert_eq!(g.applied[r], st.get("applied").tla_fn_get(r_name).as_usize(), "{ctx}: applied[{r_name}]");
        assert_eq!(rank.launched(), st.get("launched").tla_fn_get(r_name).as_u64(), "{ctx}: Rank::launched vs launched[{r_name}]");

        // `Rank::end` states the largest number the model allows, so the model's `done` lies at
        // or below the rank's, and what the model reports is a report the word may take.
        assert_eq!(rank.ended(), largest_done(st, r_name), "{ctx}: Rank::ended vs the largest done[{r_name}] allowed");
        assert!(done <= rank.ended(), "{ctx}: done[{r_name}] = {done} above Rank::ended {}", rank.ended());
        assert_eq!(g.reported[r], st.get("ended").tla_fn_get(r_name).as_u64(), "{ctx}: ended[{r_name}]");

        let tla_tbl = st.get("tbl").tla_fn_get(r_name);
        let expected_table: BTreeMap<Position, Unit> = names
            .positions
            .iter()
            .filter(|p| tla_tbl.tla_fn_get(p).as_str() != "none")
            .map(|p| (names.position_ids[p], names.unit_ids[tla_tbl.tla_fn_get(p).as_str()]))
            .collect();
        assert_eq!(g.tables[r], expected_table, "{ctx}: tbl[{r_name}]");

        let mut expected_running: BTreeMap<BatchSeq, Reads> = BTreeMap::new();
        for b in st.get("running").tla_fn_get(r_name).as_tla_set() {
            let mut reads: Reads = b.get("reads").as_tla_set().iter().map(|e| names.entry(e)).collect();
            reads.sort();
            expected_running.insert(b.get("n").as_u64(), reads);
        }
        assert_eq!(g.running[r], expected_running, "{ctx}: running[{r_name}]");
    }

    // Each release's stamp per rank, and the merged stamp of every release all ranks applied.
    let tla_stamps = st.get("stamps").as_arr();
    assert_eq!(g.stamps.len(), tla_stamps.len(), "{ctx}: stamps");
    for (i, per_rank) in tla_stamps.iter().enumerate() {
        let id = (i + 1) as StampId;
        let expected: Vec<Option<BatchSeq>> = names
            .ranks
            .iter()
            .map(|r_name| {
                let s = per_rank.tla_fn_get(r_name).as_i64();
                (s >= 0).then_some(s as BatchSeq)
            })
            .collect();
        assert_eq!(g.stamps[&id], expected, "{ctx}: stamps[{id}]");

        if expected.iter().all(Option::is_some) {
            let largest = expected.iter().map(|s| s.unwrap()).max().unwrap();
            assert_eq!(g.merged[&id].2, largest, "{ctx}: merged stamp of release {id} vs the largest over the ranks");
        }
    }
}

/// The step from `pre` to `post` of a behaviour labelled by its action name, or `Next` for an
/// action under a quantifier over the state (TLC names those by the definition that holds
/// them), told apart by what it changed.
fn classify(act: &str, pre: &JsonValue, post: &JsonValue, names: &Names) -> &'static str {
    match act {
        "Allocate" => return "Allocate",
        "Release" => return "Release",
        "Batch" => return "Batch",
        "Apply" => return "Apply",
        "Launch" => return "Launch",
        "Report" => return "Report",
        _ => {}
    }
    let changed = |var: &str| names.ranks.iter().any(|r| pre.get(var).tla_fn_get(r) != post.get(var).tla_fn_get(r));
    if post.get("nbatch").as_u64() > pre.get("nbatch").as_u64() {
        // `Batch(need)` lies under a quantifier over the table jobs handed.
        "Batch"
    } else if changed("running") && changed("launched") {
        "Launch"
    } else if changed("running") {
        "DeviceEnd"
    } else if pre.get("sent").as_tla_set().len() < post.get("sent").as_tla_set().len() {
        "Submit"
    } else if pre.get("pending").as_tla_set().len() > post.get("pending").as_tla_set().len() {
        "Take"
    } else {
        panic!("unrecognised step {act}")
    }
}

struct ExecutorTraceState {
    names: Names,
    group: Group,
}

#[derive(Default)]
struct ExecutorReplay {
    actions_seen: BTreeSet<&'static str>,
    merged_releases: usize,
    words_raised: usize,
    // Ends of a batch while an earlier batch of its rank was still open, and ends at which the
    // model stated less ended than the rank did.
    out_of_order: usize,
    smaller_done: usize,
}

impl TraceReplay for ExecutorReplay {
    type State = ExecutorTraceState;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        init_ctx: &str,
    ) -> Self::State {
        let init = steps[0].get("state");
        let names = Names::of(init);
        let group = Group::new(names.ranks.len());
        assert_matches(&group, init, &names, init_ctx);
        ExecutorTraceState { names, group }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let pre = step.prev_state();
        let post = step.post_state();
        let names = &state.names;
        let g = &mut state.group;
        let act = classify(step.action, pre, post, names);
        let args = step.args();
        let ctx = format!(
            "{} trace#{} step#{} {act}",
            step.config, step.trace_index, step.step_index
        );
        self.actions_seen.insert(act);

        match act {
            "Allocate" => {
                let position = names.position_ids[args[0].as_str()];
                let unit = names.unit_ids[args[1].as_str()];
                g.log.push(TableJob::Map { position, unit });
            }
            "Release" => {
                let p_name = args[0].as_str();
                let position = names.position_ids[p_name];
                let unit = names.unit_ids[pre.get("owner").tla_fn_get(p_name).as_str()];
                let id = (g.stamps.len() + 1) as StampId;
                let after = g.sequencer.last();
                g.log.push(TableJob::Stamp { id, position, unit, after });
                g.stamps.insert(id, vec![None; names.ranks.len()]);
            }
            "Batch" => {
                // The batch reads the tables behind the table jobs the model states for it.
                g.sequencer.hand().unwrap_or_else(|| panic!("{ctx}: the sequencer's numbers are spent"));
                let needs = post.get("needs").as_arr();
                g.needs.push(needs[needs.len() - 1].as_usize());
            }
            "Launch" => {
                let r = names.rank(args[0].as_str());
                g.launch(r, &ctx);
            }
            "Apply" => {
                let r = names.rank(args[0].as_str());
                if g.apply(r, &ctx).is_some() {
                    self.merged_releases += 1;
                }
            }
            "Submit" => {
                // The release `Submit` puts in `pending` carries the stamp the ranks' stamps
                // merged to.
                let pre_sent: BTreeSet<u64> = pre.get("sent").as_tla_set().iter().map(JsonValue::as_u64).collect();
                let id = post
                    .get("sent")
                    .as_tla_set()
                    .iter()
                    .map(JsonValue::as_u64)
                    .find(|id| !pre_sent.contains(id))
                    .unwrap();
                let pre_pending: BTreeSet<_> = pre.get("pending").as_tla_set().iter().map(|q| names.release(q)).collect();
                let added: Vec<_> = post
                    .get("pending")
                    .as_tla_set()
                    .iter()
                    .map(|q| names.release(q))
                    .filter(|q| !pre_pending.contains(q))
                    .collect();
                assert_eq!(added.len(), 1, "{ctx}: Submit adds one release");
                assert_eq!(g.merged.get(&id), Some(&added[0]), "{ctx}: Submit({id}) vs the merged stamp");
            }
            "Take" => {
                // The pool frees a release only once the word reached its stamp, and no
                // batch still running on any rank reads its entry.
                let post_pending: BTreeSet<_> = post.get("pending").as_tla_set().iter().map(|q| names.release(q)).collect();
                let (p, u, s) = pre
                    .get("pending")
                    .as_tla_set()
                    .iter()
                    .map(|q| names.release(q))
                    .find(|q| !post_pending.contains(q))
                    .unwrap();
                assert!(g.word.word() >= s, "{ctx}: Take with word {} below stamp {s}", g.word.word());
                for running in &g.running {
                    for (seq, reads) in running {
                        assert!(!reads.contains(&(p, u)), "{ctx}: running batch {seq} still reads freed ({p},{u})");
                    }
                }
            }
            "DeviceEnd" => {
                // The rank whose running batches changed ended the one that left; the model's
                // `done` is one of the numbers it may state, the rank's is the largest.
                let r_name = names
                    .ranks
                    .iter()
                    .find(|r| pre.get("running").tla_fn_get(r) != post.get("running").tla_fn_get(r))
                    .unwrap()
                    .clone();
                let r = names.rank(&r_name);
                let post_n: BTreeSet<BatchSeq> = post
                    .get("running")
                    .tla_fn_get(&r_name)
                    .as_tla_set()
                    .iter()
                    .map(|b| b.get("n").as_u64())
                    .collect();
                let ended: Vec<BatchSeq> = g.running[r].keys().copied().filter(|n| !post_n.contains(n)).collect();
                assert_eq!(ended.len(), 1, "{ctx}: one batch of rank {r_name} ends");
                let seq = ended[0];
                if g.running[r].keys().next() != Some(&seq) {
                    self.out_of_order += 1;
                }

                let through = g.ranks[r]
                    .end(seq)
                    .unwrap_or_else(|| panic!("{ctx}: rank {r_name} did not count batch {seq} open"));
                g.running[r].remove(&seq);
                assert_eq!(through, g.ranks[r].ended(), "{ctx}: Rank::end's number vs Rank::ended");
                if post.get("done").tla_fn_get(&r_name).as_u64() < through {
                    self.smaller_done += 1;
                }
            }
            "Report" => {
                // The rank reports what the model stated ended, at or below the rank's
                // number (a report that arrives late states less), and the word takes it.
                let r_name = args[0].as_str();
                let r = names.rank(r_name);
                let done = pre.get("done").tla_fn_get(r_name).as_u64();
                assert!(done <= g.ranks[r].ended(), "{ctx}: report {done} above Rank::ended");

                let (rose, raised) = g.word.report(r, done);
                assert!(rose, "{ctx}: Report raised no reporter's number");
                g.reported[r] = done;

                let pre_word = pre.get("word").as_u64();
                let post_word = post.get("word").as_u64();
                let expected = (post_word > pre_word).then_some(post_word);
                assert_eq!(raised, expected, "{ctx}: Watermark::report's raised word");
                if raised.is_some() {
                    self.words_raised += 1;
                }
            }
            other => panic!("{ctx}: unhandled KvExecutor action {other}"),
        }

        assert_matches(g, post, names, &ctx);
        StepAction::Continue
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let mut driver = ReplayDriver::new(ExecutorReplay::default());
    let report = driver.run_str(&raw).expect("parse JSON");
    let stats = driver.into_inner();
    println!(
        "ok    tlc->rust executor {}: {} traces, {} steps, {} merged stamps, {} words raised, \
         {} out-of-order ends, {} ends with a smaller done, {} actions ({}), 0 mismatches",
        report.config,
        report.traces,
        report.steps,
        stats.merged_releases,
        stats.words_raised,
        stats.out_of_order,
        stats.smaller_done,
        stats.actions_seen.len(),
        stats.actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

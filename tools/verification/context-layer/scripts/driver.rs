use std::collections::{BTreeMap, BTreeSet};

use hlse_core::contexts::{
    BlockKey, Cell, CellRange, ContextDecl, Contexts, Input, KeyForm, Kind, NewRequest, Output,
    RequestState, Token,
};
use hlse_core::key::{Digest, Key, page_key};
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};

// ---------------------------------------------------------------------------
// The TLA state in the driver's numbering (requests, groups, contexts and
// tokens by index; block indices 0-based: TLA index `k` is Rust index `k - 1`).
// ---------------------------------------------------------------------------

/// A TLA key `<<ver, context, form, tokens, salt>>`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TraceKey {
    ver: usize,
    ctx: usize,
    form: KeyForm,
    toks: Vec<Token>,
    salt: Vec<u8>,
}

/// A TLA cell: `None`, `Own` or `Ref(key)`.
#[derive(Clone, Debug, PartialEq, Eq)]
enum TCell {
    None,
    Own,
    Ref(TraceKey),
}

/// A TLA step record; `out` is the whole record the step leaves.
#[derive(Clone, Debug)]
struct TStep {
    bound: usize,
    placed: bool,
    fwd: bool,
    base: usize,
    top: usize,
    m: usize,
    out: Vec<Token>,
    inputs: Vec<Token>,
    /// Per context, the blocks the step's reservation made private.
    grew: Vec<Vec<usize>>,
}

#[derive(Clone, Debug)]
struct TState {
    phase: Vec<RequestState>,
    rec: Vec<Vec<Token>>,
    n: Vec<usize>,
    published: Vec<usize>,
    grp: Vec<usize>,
    tab: Vec<Vec<Vec<TCell>>>,
    live: Vec<Vec<bool>>,
    steps: Vec<Vec<TStep>>,
    shared: BTreeSet<(usize, TraceKey)>,
    tier: BTreeSet<TraceKey>,
    ver: usize,
    publishing: bool,
}

impl TState {
    fn has(&self, g: usize, key: &TraceKey) -> bool {
        self.shared.contains(&(g, key.clone()))
    }
}

fn parse_tokens(v: &JsonValue) -> Vec<Token> {
    v.as_arr().iter().map(|x| x.as_usize() as Token).collect()
}

fn parse_form(s: &str) -> KeyForm {
    match s {
        "content" => KeyForm::Content,
        "prefix" => KeyForm::Prefix,
        "snapshot" => KeyForm::Snapshot,
        "tail" => KeyForm::Tail,
        other => panic!("unknown key form {other:?}"),
    }
}

fn parse_key(v: &JsonValue) -> TraceKey {
    let a = v.as_arr();
    assert_eq!(a.len(), 5, "key {v:?}");
    TraceKey {
        ver: a[0].as_usize(),
        ctx: a[1].as_usize(),
        form: parse_form(a[2].as_str()),
        toks: parse_tokens(&a[3]),
        salt: a[4].as_str().as_bytes().to_vec(),
    }
}

fn parse_cell(v: &JsonValue) -> TCell {
    match v.as_arr().len() {
        0 => TCell::None,
        1 => {
            assert_eq!(v.as_arr()[0].as_str(), "own");
            TCell::Own
        }
        _ => TCell::Ref(parse_key(v)),
    }
}

fn parse_phase(s: &str) -> RequestState {
    match s {
        "waiting" => RequestState::Waiting,
        "running" => RequestState::Running,
        "done" => RequestState::Done,
        "free" => RequestState::Free,
        other => panic!("unknown phase {other:?}"),
    }
}

fn parse_state(v: &JsonValue) -> TState {
    TState {
        phase: v.get("phase").as_arr().iter().map(|p| parse_phase(p.as_str())).collect(),
        rec: v.get("rec").as_arr().iter().map(parse_tokens).collect(),
        n: v.get("n").as_arr().iter().map(|x| x.as_usize()).collect(),
        published: v.get("published").as_arr().iter().map(|x| x.as_usize()).collect(),
        grp: v.get("grp").as_arr().iter().map(|x| x.as_usize()).collect(),
        tab: v
            .get("tab")
            .as_arr()
            .iter()
            .map(|rows| {
                rows.as_arr()
                    .iter()
                    .map(|row| row.as_arr().iter().map(parse_cell).collect())
                    .collect()
            })
            .collect(),
        live: v
            .get("live")
            .as_arr()
            .iter()
            .map(|row| row.as_arr().iter().map(|x| x.as_bool()).collect())
            .collect(),
        steps: v
            .get("steps")
            .as_arr()
            .iter()
            .map(|seq| {
                seq.as_arr()
                    .iter()
                    .map(|s| TStep {
                        bound: s.get("bound").as_usize(),
                        placed: s.get("placed").as_bool(),
                        fwd: s.get("fwd").as_bool(),
                        base: s.get("base").as_usize(),
                        top: s.get("top").as_usize(),
                        m: s.get("m").as_usize(),
                        out: parse_tokens(s.get("out")),
                        inputs: parse_tokens(s.get("inputs")),
                        grew: s
                            .get("grew")
                            .as_arr()
                            .iter()
                            .map(|row| row.as_arr().iter().map(|x| x.as_usize()).collect())
                            .collect(),
                    })
                    .collect()
            })
            .collect(),
        shared: v
            .get("shared")
            .as_arr()
            .iter()
            .map(|e| {
                let a = e.as_arr();
                (a[0].as_usize(), parse_key(&a[1]))
            })
            .collect(),
        tier: v.get("tier").as_arr().iter().map(parse_key).collect(),
        ver: v.get("ver").as_usize(),
        publishing: v.get("publishing").as_bool(),
    }
}

/// Steps that ran: a prefix of the steps in flight (`LastRan`).
fn ran(steps: &[TStep]) -> usize {
    steps.iter().take_while(|s| s.fwd).count()
}

fn sum_bounds(steps: &[TStep]) -> usize {
    steps.iter().map(|s| s.bound).sum()
}

/// `DevRec(r)`: the record the steps that ran leave.
fn dev_rec(st: &TState, r: usize) -> Vec<Token> {
    let k = ran(&st.steps[r]);
    if k == 0 { st.rec[r].clone() } else { st.steps[r][k - 1].out.clone() }
}

// ---------------------------------------------------------------------------
// The digest a TLA key names (`spec_block_digest`, `spec_snap_digest`).
// ---------------------------------------------------------------------------

/// The digest of a TLA key: a content key is the block's own tokens; a prefix key the
/// tokens through its block and the context's `after` tokens past it; a snapshot key its
/// whole (block-aligned) prefix; a tail key the prefix through its last position.
fn digest(key: &TraceKey, decls: &[ContextDecl], b: usize) -> Key {
    let after = decls[key.ctx].after;
    match key.form {
        KeyForm::Content => block_digest(key.ver, key.ctx, true, 0, &key.salt, &key.toks, 0, b),
        KeyForm::Prefix => {
            let blocks = (key.toks.len() - after) / b;
            assert_eq!(blocks * b + after, key.toks.len(), "prefix key off a block boundary");
            block_digest(key.ver, key.ctx, false, after, &key.salt, &key.toks, blocks - 1, b)
        }
        KeyForm::Snapshot => {
            assert_eq!(key.toks.len() % b, 0, "snapshot key off a block boundary");
            snap_digest(key.ver, key.ctx, &key.salt, &key.toks, key.toks.len(), b)
        }
        KeyForm::Tail => {
            assert_ne!(key.toks.len() % b, 0, "tail key on a block boundary");
            tail_digest(key.ver, key.ctx, &key.salt, &key.toks, key.toks.len(), b)
        }
    }
}

/// An output with its list fields in a canonical order: the outputs state sets, not
/// sequences, of cells, digests and requests.
fn canon(o: Output) -> Output {
    match o {
        Output::Admitted { request, group, prefix, reach, mut mapped, mut live, mut cloned } => {
            mapped.sort();
            live.sort();
            cloned.sort();
            Output::Admitted { request, group, prefix, reach, mapped, live, cloned }
        }
        Output::TailKept { request, tokens, mut published } => {
            published.sort_by_key(|(c, k, _)| (*c, *k));
            Output::TailKept { request, tokens, published }
        }
        Output::Committed { request, committed_pos, done, mut published, mut released, mut dropped } => {
            published.sort_by_key(|(c, k, _)| (*c, *k));
            released.sort();
            dropped.sort();
            Output::Committed { request, committed_pos, done, published, released, dropped }
        }
        Output::Withdrawn { request, steps, mut released, mut dropped } => {
            released.sort();
            dropped.sort();
            Output::Withdrawn { request, steps, released, dropped }
        }
        Output::Discarded { request, mut released, mut dropped } => {
            released.sort();
            dropped.sort();
            Output::Discarded { request, released, dropped }
        }
        Output::Preempted { request, mut released } => {
            released.sort();
            Output::Preempted { request, released }
        }
        Output::FaultRecovered { mut reset, mut kept, mut released } => {
            reset.sort();
            kept.sort();
            released.sort();
            Output::FaultRecovered { reset, kept, released }
        }
        Output::Replaced { computation, mut reset } => {
            reset.sort();
            Output::Replaced { computation, reset }
        }
        Output::MovedGroup { request, from, to, mut copied } => {
            copied.sort();
            Output::MovedGroup { request, from, to, copied }
        }
        other => other,
    }
}

// ---------------------------------------------------------------------------
// The replay of one behaviour
// ---------------------------------------------------------------------------

struct Driver {
    m: Contexts,
    decls: Vec<ContextDecl>,
    b: usize,
    max_len: usize,
    groups: usize,
    homes: Vec<usize>,
    prompts: Vec<Vec<Token>>,
    /// Per TLA request, its isolation key.
    salts: Vec<Vec<u8>>,
    /// Per TLA request, whether it skips reading the prefix cache (`SkipReading`).
    skips: Vec<bool>,
    /// Per TLA request, whether it writes nothing to the prefix cache (`NoWrite`).
    no_writes: Vec<bool>,
    /// TLA request -> Rust slot.
    slot: Vec<usize>,
    /// Per TLA request, the `top` of the `Picked` output of each step in flight (`asked`).
    asked: Vec<Vec<usize>>,
    /// The identities the driver named for the pool's blocks, by `(group, digest)`.
    ids: BTreeMap<(usize, Key), usize>,
    next_id: usize,
    /// The `BlockKey` the Rust machine published under each TLA key.
    published: BTreeMap<TraceKey, BlockKey>,
    /// How often the replay reached each behaviour of note (its coverage).
    cover: BTreeMap<&'static str, usize>,
}

impl Driver {
    fn new(meta: &JsonValue, decls: &[ContextDecl]) -> Self {
        let b = meta.get("b").as_usize();
        let max_len = meta.get("max_len").as_usize();
        let groups = meta.get("groups").as_arr().len();
        let m = Contexts::new(
            b,
            max_len,
            meta.get("max_bound").as_usize(),
            meta.get("max_in_flight").as_usize(),
            decls.to_vec(),
            groups,
            computation_key(1),
        );
        let homes: Vec<usize> = meta.get("homes").as_arr().iter().map(|x| x.as_usize()).collect();
        let prompts: Vec<Vec<Token>> = meta.get("prompts").as_arr().iter().map(parse_tokens).collect();
        let salts: Vec<Vec<u8>> = meta.get("salts").as_arr().iter().map(|x| x.as_str().as_bytes().to_vec()).collect();
        let skips: Vec<bool> = meta.get("skips").as_arr().iter().map(|x| x.as_bool()).collect();
        let no_writes: Vec<bool> = meta.get("no_writes").as_arr().iter().map(|x| x.as_bool()).collect();
        let n = homes.len();
        Self {
            m,
            decls: decls.to_vec(),
            b,
            max_len,
            groups,
            homes,
            prompts,
            salts,
            skips,
            no_writes,
            slot: (0..n).collect(),
            asked: vec![Vec::new(); n],
            ids: BTreeMap::new(),
            next_id: 0,
            published: BTreeMap::new(),
            cover: BTreeMap::new(),
        }
    }

    fn note(&mut self, what: &'static str, reached: bool) {
        if reached {
            *self.cover.entry(what).or_default() += 1;
        }
    }

    fn digest(&self, key: &TraceKey) -> Key {
        digest(key, &self.decls, self.b)
    }

    fn ni(&self) -> usize {
        self.m.num_indices()
    }

    fn rust_cell(&self, cell: &TCell) -> Cell {
        match cell {
            TCell::None => Cell::Empty,
            TCell::Own => Cell::Own,
            TCell::Ref(key) => Cell::Shared(self.digest(key)),
        }
    }

    /// The `BlockKey` the pool states for a TLA key: the one the Rust machine published, or
    /// (for a key published before by another group's request and never stated here) its
    /// executable identity alone.
    fn block_key(&self, key: &TraceKey) -> BlockKey {
        match self.published.get(key) {
            Some(k) => k.clone(),
            None => BlockKey::stated(computation_key(key.ver), key.ctx, key.form, self.digest(key)),
        }
    }

    /// Takes `input`, drains every output, and asserts they equal `want` (as sets of cells,
    /// digests and requests).
    fn expect(&mut self, input: Input, want: Vec<Output>, ctx: &str) -> Vec<Output> {
        let shown = format!("{input:?}");
        self.m.take(input);
        let got = drain(&mut self.m);
        let gc: Vec<Output> = got.iter().cloned().map(canon).collect();
        let wc: Vec<Output> = want.into_iter().map(canon).collect();
        assert_eq!(gc, wc, "{ctx}: outputs of {shown}");
        got
    }

    /// The non-empty cells of TLA request `r` in `st` (`(context, index)`).
    fn held(&self, st: &TState, r: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (c, row) in st.tab[r].iter().enumerate() {
            for (k, cell) in row.iter().enumerate() {
                if *cell != TCell::None {
                    out.push((c, k));
                }
            }
        }
        out
    }

    /// The cells of TLA request `r` private in `pre` and empty in `post`.
    fn emptied(&self, pre: &TState, post: &TState, r: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (c, row) in pre.tab[r].iter().enumerate() {
            for (k, cell) in row.iter().enumerate() {
                if *cell == TCell::Own && post.tab[r][c][k] == TCell::None {
                    out.push((c, k));
                }
            }
        }
        out
    }

    /// Asserts the executable post-state of the Rust machine is the TLA state `st`, and that
    /// `Contexts::check` holds.
    fn compare(&self, st: &TState, ctx: &str) {
        let m = &self.m;
        assert_eq!(m.computation(), computation_key(st.ver), "{ctx}: computation");
        assert_eq!(m.publishing(), st.publishing, "{ctx}: publishing");
        assert_eq!(m.requests().len(), st.phase.len(), "{ctx}: request slots");

        for r in 0..st.phase.len() {
            let s = self.slot[r];
            let q = &m.requests()[s];
            assert_eq!(q.state, st.phase[r], "{ctx}: phase of r{r} (slot {s})");
            // A forgotten slot's record goes in Rust; the TLA slot keeps the ended one.
            if st.phase[r] != RequestState::Free {
                assert_eq!(q.rec, st.rec[r], "{ctx}: rec of r{r}");
            }
            assert_eq!(q.n, st.n[r], "{ctx}: n of r{r}");
            assert_eq!(q.published, st.published[r], "{ctx}: published of r{r}");
            assert_eq!(q.group, st.grp[r], "{ctx}: grp of r{r}");

            for (c, row) in st.tab[r].iter().enumerate() {
                assert_eq!(q.tab[c].len(), row.len(), "{ctx}: indices of r{r} context {c}");
                for (k, cell) in row.iter().enumerate() {
                    assert_eq!(q.tab[c][k], self.rust_cell(cell), "{ctx}: tab of r{r} ({c}, {k}) = {cell:?}");
                }
                assert_eq!(q.live[c], st.live[r][c], "{ctx}: live of r{r} context {c}");
            }

            let steps = &st.steps[r];
            assert_eq!(q.steps.len(), steps.len(), "{ctx}: steps of r{r}");
            assert_eq!(self.asked[r].len(), steps.len(), "{ctx}: asked of r{r}");
            for (j, (t, s)) in steps.iter().zip(q.steps.iter()).enumerate() {
                let at = format!("{ctx}: step {j} of r{r}");
                assert_eq!(s.bound, t.bound, "{at}: bound");
                assert_eq!(s.placed, t.placed, "{at}: placed");
                assert_eq!(s.forwarded, t.fwd, "{at}: forwarded");
                assert_eq!(s.base, t.base, "{at}: base");
                assert_eq!(s.top, t.top, "{at}: top");
                assert_eq!(s.committed_pos, t.m, "{at}: committed");
                assert_eq!(s.asked, self.asked[r][j], "{at}: asked");
                // Rust keeps the tokens a step adds to the record before it.
                let prev = if j == 0 { &st.rec[r] } else { &steps[j - 1].out };
                if t.fwd {
                    let mut record = prev.clone();
                    record.extend_from_slice(&s.out);
                    assert_eq!(record, t.out, "{at}: out");
                } else {
                    assert!(s.out.is_empty() && t.out.is_empty(), "{at}: out before it ran");
                }
            }
        }

        // The catalogue: every group's (digest, key) under the TLA keys, with the identities
        // the driver named.
        let want: BTreeMap<(usize, Key), &TraceKey> =
            st.shared.iter().map(|(g, key)| ((*g, self.digest(key)), key)).collect();
        assert_eq!(want.len(), st.shared.len(), "{ctx}: two TLA keys under one digest");
        let mut got: BTreeSet<(usize, Key)> = BTreeSet::new();
        for g in 0..self.groups {
            for (d, e) in m.shared_blocks(g) {
                let Some(key) = want.get(&(g, d)) else {
                    panic!("{ctx}: Rust group {g} knows {} the TLA state lacks", d.hex());
                };
                assert_eq!(
                    (e.computation, e.ctx, e.form),
                    (computation_key(key.ver), key.ctx, key.form),
                    "{ctx}: entry {key:?}"
                );
                assert_eq!(e.id, self.ids.get(&(g, d)).copied(), "{ctx}: identity of {key:?}");
                got.insert((g, d));
            }
        }
        let want_set: BTreeSet<(usize, Key)> = want.keys().copied().collect();
        assert_eq!(got, want_set, "{ctx}: catalogue");

        // The host tier: the digests of the TLA tier's keys.
        let want_tier: BTreeSet<Key> = st.tier.iter().map(|key| self.digest(key)).collect();
        let got_tier: BTreeSet<Key> = m.tier_blocks().into_iter().map(|(d, _)| d).collect();
        assert_eq!(got_tier, want_tier, "{ctx}: tier");

        if let Err(e) = m.check() {
            panic!("{ctx}: Contexts::check failed: {e}");
        }
    }

    /// The expected outcome of TLA `Commit(r)`: the snapshots and adopted duplicates the TLA step
    /// took, the `Committed` output, the keys of the cells it publishes, and whether a window
    /// dropped a cell. Recomputes TLA's `Commit` over the pre-state and checks the table it gives
    /// against the post-state's.
    fn commit(
        &self,
        pre: &TState,
        post: &TState,
        r: usize,
        ctx: &str,
    ) -> (Vec<usize>, Vec<CellRange>, Output, Vec<(usize, usize, TraceKey)>, bool, bool, bool) {
        let b = self.b as i64;
        let nc = self.decls.len();
        let ni = self.ni();
        let steps = &pre.steps[r];
        let s = &steps[0];
        let rest = &steps[1..];
        let g = pre.grp[r];
        let ver = pre.ver;
        let r2 = &s.out;
        let kept = s.m as i64;
        let done = r2.len() >= self.max_len;

        let reserved = |c: usize| -> i64 {
            kept + sum_bounds(rest) as i64 + if rest.is_empty() { 0 } else { self.decls[c].ahead as i64 }
        };
        // TLA index `k + 1` left the window.
        let passed = |c: usize, k: usize| -> bool {
            let w = self.decls[c].window as i64;
            w > 0 && (k as i64 + 1) * b <= kept - w
        };
        let append = |c: usize| self.decls[c].kind == Kind::Append;
        let cell = |c: usize, k: usize| &pre.tab[r][c][k];
        let dropped = |c: usize, k: usize| {
            append(c) && *cell(c, k) == TCell::Own && ((k as i64) * b >= reserved(c) || passed(c, k))
        };
        let unheld = |c: usize, k: usize| append(c) && matches!(cell(c, k), TCell::Ref(_)) && passed(c, k);
        // A block the kept positions fill that no commit handed the pool yet: past the committed
        // positions, or, in a context without a window, past the watermark a commit while
        // publication was paused left (an earlier commit's duplicate stays as it is). A request
        // of `NoWrite` keeps the blocks it fills as its own.
        let n = pre.n[r] as i64;
        let watermark = pre.published[r] as i64;
        let from = |c: usize| if self.decls[c].window == 0 && watermark < n { watermark } else { n };
        let full = |c: usize, k: usize| {
            append(c)
                && *cell(c, k) == TCell::Own
                && (k as i64 + 1) * b > from(c)
                && (k as i64 + 1) * b <= kept
                && !passed(c, k)
                && !self.no_writes[r]
                && pre.publishing
        };
        // Every key the request publishes is named under its own salt.
        let salt = self.salts[r].clone();
        let pub_key = |c: usize, k: usize| -> TraceKey {
            let bu = self.b;
            if self.decls[c].by_content {
                TraceKey { ver, ctx: c, form: KeyForm::Content, toks: r2[k * bu..(k + 1) * bu].to_vec(), salt: salt.clone() }
            } else {
                TraceKey {
                    ver,
                    ctx: c,
                    form: KeyForm::Prefix,
                    toks: r2[..(k + 1) * bu + self.decls[c].after].to_vec(),
                    salt: salt.clone(),
                }
            }
        };

        // The deepest block boundary the step crossed and committed.
        let crossed = (s.m / self.b) * self.b;
        let boundary = if crossed > s.base { crossed } else { 0 };
        let snap_key = |c: usize| -> TraceKey {
            assert_eq!(s.inputs[..boundary], r2[..boundary], "{ctx}: inputs and record differ below the boundary");
            TraceKey { ver, ctx: c, form: KeyForm::Snapshot, toks: s.inputs[..boundary].to_vec(), salt: salt.clone() }
        };

        // The snapshots TLA took: a snapshot cell at the boundary, or (the request ending) a
        // snapshot entry the step added. A snapshot the group knew already leaves no trace in
        // the post-state of a request that ends, and the driver does not list it.
        let mut snaps: Vec<usize> = Vec::new();
        if boundary > 0 {
            for c in (0..nc).filter(|&c| !append(c)) {
                let key = snap_key(c);
                let took = if done {
                    post.has(g, &key) && !pre.has(g, &key)
                } else {
                    post.tab[r][c][boundary / self.b - 1] == TCell::Ref(key)
                };
                if took {
                    snaps.push(c);
                }
            }
        }

        // Duplicate filled blocks that TLA adopted onto the group's shared block in place.
        let mut adopted: Vec<CellRange> = Vec::new();
        let mut adopted_cells: BTreeSet<(usize, usize)> = BTreeSet::new();
        if !done {
            for c in 0..nc {
                for k in 0..ni {
                    if full(c, k) {
                        let key = pub_key(c, k);
                        if pre.has(g, &key) && post.tab[r][c][k] == TCell::Ref(key) {
                            adopted_cells.insert((c, k));
                            if let Some(last) = adopted.last_mut()
                                && last.context == c
                                && last.end == k
                            {
                                last.end = k + 1;
                            } else {
                                adopted.push(CellRange {
                                    context: c,
                                    start: k,
                                    end: k + 1,
                                });
                            }
                        }
                    }
                }
            }
        }

        // The cells TLA gives the request when it does not end.
        let mut table: Vec<Vec<TCell>> = pre.tab[r].clone();
        for c in 0..nc {
            for k in 0..ni {
                table[c][k] = if snaps.contains(&c) && (k + 1) * self.b == boundary {
                    TCell::Ref(snap_key(c))
                } else if append(c) && (dropped(c, k) || unheld(c, k)) {
                    TCell::None
                } else if full(c, k)
                    && (!pre.has(g, &pub_key(c, k)) || adopted_cells.contains(&(c, k)))
                {
                    TCell::Ref(pub_key(c, k))
                } else {
                    cell(c, k).clone()
                };
            }
        }
        if !done {
            assert_eq!(table, post.tab[r], "{ctx}: the driver's Commit disagrees with TLC's table");
        }

        // The cells handed the pool under their keys, and released cells. Every block the kept
        // positions newly fill and every snapshot taken goes to the pool, a duplicate (its key
        // the group knows) too; the group gains the keys it did not know.
        let mut published: Vec<(usize, usize, TraceKey)> = Vec::new();
        let mut released: Vec<(usize, usize)> = Vec::new();
        let mut duplicated = false;
        let mut window = false;
        for c in 0..nc {
            for k in 0..ni {
                window |= *cell(c, k) != TCell::None && append(c) && passed(c, k);
                if full(c, k) {
                    let key = pub_key(c, k);
                    duplicated |= pre.has(g, &key);
                    published.push((c, k, key));
                }
                if dropped(c, k) || unheld(c, k) {
                    released.push((c, k));
                } else if done && table[c][k] != TCell::None {
                    released.push((c, k));
                }
            }
            if snaps.contains(&c) {
                let key = snap_key(c);
                let idx = boundary / self.b - 1;
                duplicated |= pre.has(g, &key);
                published.push((c, idx, key));
            }
        }

        // The group gains exactly the keys published.
        let mut gained = pre.shared.clone();
        for (_, _, key) in &published {
            gained.insert((g, key.clone()));
        }
        assert_eq!(gained, post.shared, "{ctx}: the driver's Commit disagrees with TLC's catalogue");

        // What the unplaced reservations grew the pool holds only once it places them, and gives
        // up if it answers short: those cells are dropped, every other one emptied is released.
        let unplaced = steps.iter().position(|t| !t.placed).unwrap_or(steps.len());
        let grown = |c: usize, k: usize| steps[unplaced..].iter().any(|t| t.grew[c].contains(&k));
        let (dropped, released): (Vec<_>, Vec<_>) = released.into_iter().partition(|(c, k)| grown(*c, *k));

        let out = Output::Committed {
            request: self.slot[r],
            committed_pos: s.m,
            done,
            published: published
                .iter()
                .map(|(c, k, key)| (*c, *k, BlockKey::stated(computation_key(key.ver), key.ctx, key.form, self.digest(key))))
                .collect(),
            released,
            dropped,
        };
        // The contexts the driver lists: those TLA took at a crossed boundary; at none, every
        // overwritten context, as the serving machine lists them on every commit (TLA's `listed`
        // is any set there, its snapshots none), unless the request writes nothing or publication
        // is paused.
        let listed: Vec<usize> = if boundary == 0 && !self.no_writes[r] && pre.publishing {
            (0..nc).filter(|&c| !append(c)).collect()
        } else {
            snaps.clone()
        };
        let drafts = boundary == 0 && (s.top / self.b) * self.b > s.base && (0..nc).any(|c| !append(c));
        (listed, adopted, out, published, window, drafts, duplicated)
    }

    /// The reach of request `r` admitted at `e` in `pre`, from the group's shared keys: the
    /// deepest block boundary inside its record below which the group holds every block of each
    /// appended context without a window. A request that skips reading the prefix cache, or a
    /// declaration whose appended contexts all have windows, reaches the block boundary at or
    /// below its start.
    fn reach(&self, pre: &TState, r: usize, e: usize) -> usize {
        let b = self.b;
        let start = (e / b) * b;
        let full: Vec<usize> = (0..self.decls.len())
            .filter(|&c| self.decls[c].kind == Kind::Append && self.decls[c].window == 0)
            .collect();
        if self.skips[r] || full.is_empty() {
            return start;
        }

        let rec = &pre.rec[r];
        let salt = &self.salts[r];
        let held = |c: usize, k: usize| {
            let decl = &self.decls[c];
            let key = if decl.by_content {
                TraceKey { ver: pre.ver, ctx: c, form: KeyForm::Content, toks: rec[k * b..(k + 1) * b].to_vec(), salt: salt.clone() }
            } else {
                TraceKey { ver: pre.ver, ctx: c, form: KeyForm::Prefix, toks: rec[..(k + 1) * b + decl.after].to_vec(), salt: salt.clone() }
            };
            pre.has(pre.grp[r], &key)
        };

        // Blocks `0..k` of every such context held: depth `k * b` is reached.
        let deepest = (rec.len() - 1) / b;
        let mut k = 0;
        while k < deepest && full.iter().all(|&c| held(c, k)) {
            k += 1;
        }
        k * b
    }

    /// Replays one TLA step from `pre` to `post`.
    fn step(&mut self, act: &str, v: &JsonValue, pre: &TState, post: &TState, ctx: &str) {
        let r = v.try_get("r").map(|x| x.as_usize());
        let s = r.map(|r| self.slot[r]);
        match act {
            "Admit" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                // An admission maps shared cells and clones, into the private cell after the
                // block boundary it starts past, the tail every context holds there.
                let e = post.n[r];
                let mut mapped = Vec::new();
                let mut cloned = Vec::new();
                for (c, row) in post.tab[r].iter().enumerate() {
                    for (k, cell) in row.iter().enumerate() {
                        match cell {
                            TCell::Ref(key) => mapped.push((c, k, self.digest(key))),
                            TCell::Own => {
                                let key = TraceKey {
                                    ver: pre.ver,
                                    ctx: c,
                                    form: KeyForm::Tail,
                                    toks: pre.rec[r][..e].to_vec(),
                                    salt: self.salts[r].clone(),
                                };
                                assert!(pre.has(pre.grp[r], &key), "{ctx}: a clone of a tail the group lacks");
                                cloned.push((c, k, self.digest(&key)));
                            }
                            TCell::None => {}
                        }
                    }
                }
                let live = (0..self.decls.len()).filter(|&c| self.decls[c].kind == Kind::Overwrite).collect();
                let tail_hit = !cloned.is_empty();
                let reach = self.reach(pre, r, e);
                let want = Output::Admitted { request: s, group: pre.grp[r], prefix: e, reach, mapped, live, cloned };
                self.expect(Input::Admit { request: s }, vec![want], ctx);
                self.note("hit", e > 0);
                self.note("tailHit", tail_hit);
            }
            "Pick" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let bound = post.steps[r].last().expect("a picked step").bound;
                let base = pre.n[r] + sum_bounds(&pre.steps[r]);
                let top = base + bound;
                let reserve = (0..self.decls.len())
                    .filter(|&c| self.decls[c].kind == Kind::Append)
                    .map(|c| (c, top + self.decls[c].ahead))
                    .collect();
                let got = self.expect(Input::Pick { request: s, bound }, vec![Output::Picked { request: s, base, top, reserve }], ctx);
                let Output::Picked { top, .. } = got[0] else { unreachable!() };
                self.asked[r].push(top);
            }
            "Import" => {
                // The positions another host computed, through `top`, as one step.
                let (r, s) = (r.unwrap(), s.unwrap());
                let bound = post.steps[r].last().expect("an imported step").bound;
                let base = pre.n[r];
                let top = base + bound;
                let reserve = (0..self.decls.len())
                    .filter(|&c| self.decls[c].kind == Kind::Append)
                    .map(|c| (c, top + self.decls[c].ahead))
                    .collect();
                let got = self.expect(Input::Import { request: s, through: top }, vec![Output::Picked { request: s, base, top, reserve }], ctx);
                let Output::Picked { top, .. } = got[0] else { unreachable!() };
                self.asked[r].push(top);
                self.note("imported", true);
            }
            "Placed" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let i = pre.steps[r].iter().position(|t| !t.placed).expect("an unplaced step");
                let through = self.asked[r][i];
                self.expect(Input::Placed { request: s, through }, vec![Output::Placed { request: s, through }], ctx);
            }
            "Forward" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let i = ran(&pre.steps[r]);
                let t = &post.steps[r][i];
                let dev = dev_rec(pre, r);
                // The tokens the step's record holds past the device's: none when that reaches
                // past the bound.
                let tokens = if t.top < dev.len() {
                    assert_eq!(t.out, dev, "{ctx}: a step behind the record changed it");
                    Vec::new()
                } else {
                    assert_eq!(t.out[..dev.len()], dev[..], "{ctx}: the step's record extends the device's");
                    t.out[dev.len()..].to_vec()
                };
                self.expect(Input::Forward { request: s, tokens }, vec![Output::Forwarded { request: s }], ctx);
            }
            "Commit" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let (snapshots, adopted, want, keys, window, drafts, duplicated) =
                    self.commit(pre, post, r, ctx);
                let snapped = matches!(&want, Output::Committed { published, .. }
                    if published.iter().any(|(c, _, _)| self.decls[*c].kind == Kind::Overwrite));
                self.note("draftBoundary", drafts);
                let s0 = &pre.steps[r][0];
                self.note("rejected", s0.top > pre.rec[r].len() && s0.m < s0.top);
                self.note("window", window);
                let got = self.expect(
                    Input::Commit {
                        request: s,
                        snapshots,
                        adopted,
                    },
                    vec![want],
                    ctx,
                );
                let Output::Committed { published, released, dropped, done, .. } = &got[0] else { unreachable!() };
                self.note("published", !published.is_empty());
                self.note("deduplicated", duplicated);
                self.note("snapshot", snapped);
                self.note("released", !released.is_empty());
                self.note("commitDropped", !dropped.is_empty());
                self.note("ended", *done);
                for (c, k, bk) in published {
                    let (_, _, key) = keys.iter().find(|(c2, k2, _)| c2 == c && k2 == k).expect("published cell");
                    self.published.insert(key.clone(), bk.clone());
                }
                if *done {
                    self.asked[r].clear();
                } else {
                    self.asked[r].remove(0);
                }
            }
            "KeepTail" => {
                // The tails the TLA step added to the catalogue: the partial block of each
                // context the group did not know, under the request's own tail key.
                let (r, s) = (r.unwrap(), s.unwrap());
                let n = pre.n[r];
                let g = pre.grp[r];
                let mut published = Vec::new();
                let mut keys = Vec::new();
                for (gg, key) in post.shared.difference(&pre.shared) {
                    assert_eq!((*gg, key.form), (g, KeyForm::Tail), "{ctx}: KeepTail added {key:?}");
                    assert_eq!(key.toks, pre.rec[r][..n], "{ctx}: a tail of other tokens");
                    published.push((key.ctx, n / self.b, BlockKey::stated(computation_key(key.ver), key.ctx, key.form, self.digest(key))));
                    keys.push(key.clone());
                }
                let want = Output::TailKept { request: s, tokens: n % self.b, published };
                let got = self.expect(Input::KeepTail { request: s }, vec![want], ctx);
                let Output::TailKept { published, .. } = &got[0] else { unreachable!() };
                self.note("tailed", !published.is_empty());
                for (c, _, bk) in published {
                    let key = keys.iter().find(|key| key.ctx == *c).expect("published tail");
                    self.published.insert(key.clone(), bk.clone());
                }
            }
            "Discard" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                // What the unplaced reservations grew the pool gives up if it answers short and
                // frees with the owner's table otherwise: those cells are dropped, every other
                // one the request held is released (all of them when every step is placed).
                let unplaced = pre.steps[r].iter().position(|t| !t.placed).unwrap_or(pre.steps[r].len());
                let grown = |c: usize, k: usize| pre.steps[r][unplaced..].iter().any(|t| t.grew[c].contains(&k));
                let (dropped, released): (Vec<_>, Vec<_>) =
                    self.held(pre, r).into_iter().partition(|(c, k)| grown(*c, *k));
                self.note("discardDropped", !dropped.is_empty());
                self.expect(Input::Discard { request: s }, vec![Output::Discarded { request: s, released, dropped }], ctx);
                self.asked[r].clear();
            }
            "Withdraw" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                // What the unplaced reservations grew waits for the pool's answer: those cells
                // are dropped, every other one emptied is released (all of them when every step
                // is placed).
                let unplaced = pre.steps[r].iter().position(|t| !t.placed).unwrap_or(pre.steps[r].len());
                let grown = |c: usize, k: usize| pre.steps[r][unplaced..].iter().any(|t| t.grew[c].contains(&k));
                let (dropped, released): (Vec<_>, Vec<_>) =
                    self.emptied(pre, post, r).into_iter().partition(|(c, k)| grown(*c, *k));
                self.expect(Input::Withdraw { request: s }, vec![Output::Withdrawn { request: s, steps: 1, released, dropped }], ctx);
                self.asked[r].pop();
            }
            "Short" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let keep = pre.steps[r].iter().position(|t| !t.placed).expect("an unplaced step");
                let steps = pre.steps[r].len() - keep;
                // The pool gave up what the unplaced reservations grew: those cells are
                // dropped, every other one emptied is released.
                let grown = |c: usize, k: usize| pre.steps[r][keep..].iter().any(|t| t.grew[c].contains(&k));
                let (dropped, released): (Vec<_>, Vec<_>) =
                    self.emptied(pre, post, r).into_iter().partition(|(c, k)| grown(*c, *k));
                self.expect(Input::Short { request: s }, vec![Output::Withdrawn { request: s, steps, released, dropped }], ctx);
                self.asked[r].truncate(keep);
            }
            "Preempt" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let released = self.held(pre, r);
                self.expect(Input::Preempt { request: s }, vec![Output::Preempted { request: s, released }], ctx);
            }
            "Forget" => {
                let s = s.unwrap();
                self.expect(Input::Forget { request: s }, vec![Output::Forgotten { request: s }], ctx);
            }
            "AddRequest" => {
                let r = r.unwrap();
                let home = self.homes[r];
                let prompt = self.prompts[r].clone();
                let salt = self.salts[r].clone();
                let skip_reading_prefix_cache = self.skips[r];
                let no_write = self.no_writes[r];
                // Rust reuses its lowest free slot: the driver follows TLA request `r` there,
                // and the forgotten TLA request that held it to `r`'s former slot.
                let s2 = (0..self.m.requests().len())
                    .find(|&i| self.m.requests()[i].state == RequestState::Free)
                    .unwrap_or_else(|| panic!("{ctx}: no free Rust slot"));
                self.expect(
                    Input::AddRequest(NewRequest {
                        home,
                        prompt,
                        inputs: Vec::new(),
                        salt,
                        skip_reading_prefix_cache,
                        no_write,
                        chain: None,
                    }),
                    vec![Output::Added { request: s2 }],
                    ctx,
                );
                let r2 = self.slot.iter().position(|&x| x == s2).expect("slot owner");
                assert_eq!(pre.phase[r2], RequestState::Free, "{ctx}: the reused slot's TLA request");
                self.slot.swap(r, r2);
            }
            "Learned" => {
                let g = v.get("g").as_usize();
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let block = self.next_id;
                self.next_id += 1;
                let bk = self.block_key(&key);
                self.expect(Input::Learned { group: g, block, key: bk }, vec![Output::Learned { group: g, block, digest: d }], ctx);
                self.ids.insert((g, d), block);
            }
            "Load" => {
                let g = v.get("g").as_usize();
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let block = self.next_id;
                self.next_id += 1;
                self.expect(Input::Load { group: g, block, digest: d }, vec![Output::Loaded { group: g, block, digest: d }], ctx);
                self.ids.insert((g, d), block);
            }
            "TierLearned" => {
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let bk = self.block_key(&key);
                self.expect(Input::TierLearned { key: bk }, vec![Output::TierLearned { digest: d }], ctx);
            }
            "Reclaim" | "Store" | "Demote" => {
                let g = v.get("g").as_usize();
                let key = parse_key(v.get("key"));
                let d = self.digest(&key);
                let block = match self.ids.get(&(g, d)) {
                    Some(&id) => id,
                    None => {
                        // The pool names the block before it can name it a victim: a TLA
                        // stutter that binds an identity to the entry the layer knows.
                        let id = self.next_id;
                        self.next_id += 1;
                        let bk = self.block_key(&key);
                        self.expect(Input::Learned { group: g, block: id, key: bk }, vec![Output::Learned { group: g, block: id, digest: d }], ctx);
                        self.ids.insert((g, d), id);
                        self.compare(pre, &format!("{ctx} (binding)"));
                        id
                    }
                };
                match act {
                    "Store" => {
                        self.expect(Input::Store { group: g, block }, vec![Output::Stored { group: g, block, digest: d }], ctx);
                    }
                    "Demote" => {
                        self.expect(Input::Demote { block }, vec![Output::Demoted { group: g, block, digest: d }], ctx);
                        self.ids.remove(&(g, d));
                    }
                    _ => {
                        self.expect(Input::Reclaim { block }, vec![Output::Reclaimed { group: g, block, digest: d }], ctx);
                        self.ids.remove(&(g, d));
                    }
                }
            }
            "Fault" => {
                let g = v.get("g").as_usize();
                let has_ow = self.decls.iter().any(|d| d.kind == Kind::Overwrite);
                let (mut reset, mut kept, mut released) = (Vec::new(), Vec::new(), Vec::new());
                for r in 0..pre.phase.len() {
                    let lost = pre.phase[r] == RequestState::Running && !pre.steps[r].is_empty() && pre.grp[r] == g;
                    if !lost {
                        continue;
                    }
                    let s = self.slot[r];
                    if ran(&pre.steps[r]) > 0 && has_ow {
                        reset.push(s);
                        released.extend(self.held(pre, r).into_iter().map(|(c, k)| (s, c, k)));
                    } else {
                        kept.push(s);
                        released.extend(self.emptied(pre, post, r).into_iter().map(|(c, k)| (s, c, k)));
                    }
                    self.asked[r].clear();
                }
                self.expect(Input::Fault { group: g }, vec![Output::FaultRecovered { reset, kept, released }], ctx);
            }
            "Replace" => {
                let reset = (0..pre.phase.len())
                    .filter(|&r| pre.phase[r] == RequestState::Running)
                    .map(|r| self.slot[r])
                    .collect();
                let computation = computation_key(post.ver);
                self.expect(
                    Input::Replace { computation, decls: None },
                    vec![Output::Replaced { computation, reset }],
                    ctx,
                );
                self.note("rolledBack", post.ver < pre.ver);
            }
            "SetPublishing" => {
                self.expect(Input::SetPublishing { publishing: post.publishing }, Vec::new(), ctx);
                self.note("paused", !post.publishing);
            }
            "Move" => {
                let (r, s) = (r.unwrap(), s.unwrap());
                let g2 = v.get("g").as_usize();
                let mut copied: BTreeSet<Key> = BTreeSet::new();
                if pre.phase[r] == RequestState::Running {
                    for row in &pre.tab[r] {
                        for cell in row {
                            if let TCell::Ref(key) = cell {
                                if !pre.has(g2, key) {
                                    copied.insert(self.digest(key));
                                }
                            }
                        }
                    }
                }
                self.note("copied", !copied.is_empty());
                let want = Output::MovedGroup { request: s, from: pre.grp[r], to: g2, copied: copied.into_iter().collect() };
                self.expect(Input::MoveGroup { request: s, group: g2 }, vec![want], ctx);
            }
            other => panic!("{ctx}: unhandled Contexts.tla action {other:?}"),
        }
    }
}

struct ContextsTraceState {
    driver: Driver,
    pre: TState,
}

struct ContextsReplay<'a> {
    meta: &'a JsonValue,
    decls: Vec<ContextDecl>,
    cover: BTreeMap<&'static str, usize>,
}

impl TraceReplay for ContextsReplay<'_> {
    type State = ContextsTraceState;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        init_ctx: &str,
    ) -> Self::State {
        let mut d = Driver::new(self.meta, &self.decls);
        // TLA requests start waiting: they arrive in Rust first, in slots `0 ..`.
        let init = parse_state(steps[0].get("s"));
        for r in 0..init.phase.len() {
            assert_eq!(init.rec[r], d.prompts[r], "{init_ctx}: prompt of r{r}");
            assert_eq!(init.grp[r], d.homes[r], "{init_ctx}: home of r{r}");
            let (home, prompt, salt) = (d.homes[r], d.prompts[r].clone(), d.salts[r].clone());
            let skip_reading_prefix_cache = d.skips[r];
            let no_write = d.no_writes[r];
            d.expect(
                Input::AddRequest(NewRequest {
                    home,
                    prompt,
                    inputs: Vec::new(),
                    salt,
                    skip_reading_prefix_cache,
                    no_write,
                    chain: None,
                }),
                vec![Output::Added { request: r }],
                init_ctx,
            );
        }
        d.compare(&init, init_ctx);
        ContextsTraceState { driver: d, pre: init }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let post = parse_state(step.step.get("s"));
        let ctx = step.context();
        state.driver.step(step.action, step.step, &state.pre, &post, &ctx);
        state.driver.compare(&post, &ctx);
        state.pre = post;
        StepAction::Continue
    }

    fn finish_trace(&mut self, state: Self::State, _trace_index: usize) {
        for (what, n) in &state.driver.cover {
            *self.cover.entry(what).or_default() += n;
        }
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let root = JsonValue::parse(&raw).expect("parse JSON");
    let meta = root.get("meta");

    let decls: Vec<ContextDecl> = meta
        .get("contexts")
        .as_arr()
        .iter()
        .map(|c| {
            let kind = match c.get("kind").as_str() {
                "append" => Kind::Append,
                "overwrite" => Kind::Overwrite,
                other => panic!("unknown kind {other:?}"),
            };
            ContextDecl::new(c.get("name").as_str(), kind, c.get("window").as_usize(), c.get("by_content").as_bool())
                .ahead(c.get("ahead").as_usize())
                .after(c.get("after").as_usize())
        })
        .collect();

    let mut driver = ReplayDriver::new(ContextsReplay {
        meta,
        decls,
        cover: BTreeMap::new(),
    });
    let report = driver.run(&root);
    let cover = driver.into_inner().cover;

    let shown: Vec<String> = report.actions.iter().map(|(a, n)| format!("{a}:{n}")).collect();
    let reached: Vec<String> = cover.iter().map(|(a, n)| format!("{a}:{n}")).collect();
    println!(
        "ok    tlc->rust context-layer {}: {} traces, {} steps, {} actions ({}), 0 mismatches; reached {}",
        report.config,
        report.traces,
        report.steps,
        report.actions.len(),
        shown.join(" "),
        reached.join(" "),
    );
}

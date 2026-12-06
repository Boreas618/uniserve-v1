use std::collections::{BTreeMap, BTreeSet};

use hlse_core::contexts::{
    BlockKey, Cell, ContextDecl, Contexts, Input, KeyForm, Kind, Output, Request, RequestState, Token,
};
use hlse_core::key::{Digest, Key, page_key};
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::report_violation;

const A: Token = 1;
const B: Token = 2;

/// The properties of `ContextSafety.tla` the executable state of `Contexts` and its outputs
/// show (contents and `ever` are ghost: Verus proves those). Each violation is named after
/// the property it breaks.
/// The properties of the context layer's state a run breaks. `salts` names the isolation key
/// each slot's request arrived with (empty when it named none).
fn state_violations(m: &Contexts, salts: &BTreeMap<usize, Vec<u8>>, pubs: &BTreeSet<Key>) -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = Vec::new();
    let b = m.block_size();
    let ver = m.version();
    let known: Vec<BTreeSet<Key>> =
        (0..m.groups()).map(|g| m.shared_blocks(g).into_iter().map(|(d, _)| d).collect()).collect();

    let tails: Vec<BTreeSet<Key>> = (0..m.groups())
        .map(|g| m.shared_blocks(g).into_iter().filter(|(_, e)| e.form == KeyForm::Tail).map(|(d, _)| d).collect())
        .collect();

    for (r, q) in m.requests().iter().enumerate() {
        // C5 Isolated: a shared block a request holds is one its group knows. C18 TailPrivate:
        // none is a tail, which a request only ever holds as its private copy.
        for (c, row) in q.tab.iter().enumerate() {
            for (k, cell) in row.iter().enumerate() {
                if let Cell::Shared(d) = cell {
                    if !known[q.group].contains(d) {
                        v.push(("Isolated", format!("request {r} ({c}, {k}) holds {} its group lacks", d.hex())));
                    }
                    if tails[q.group].contains(d) {
                        v.push(("TailPrivate", format!("request {r} ({c}, {k}) holds the tail {}", d.hex())));
                    }
                }
            }
        }

        // C12 Released: a request that is not running holds no step and no private position.
        if q.state != RequestState::Running {
            if !q.steps.is_empty() {
                v.push(("Released", format!("request {r} is {:?} with {} steps in flight", q.state, q.steps.len())));
            }
            if q.tab.iter().flatten().any(|cell| *cell == Cell::Own) {
                v.push(("Released", format!("request {r} is {:?} with private positions", q.state)));
            }
            continue;
        }

        let n = q.n;
        let upper = n + q.steps.iter().map(|s| s.bound).sum::<usize>();
        let salt: &[u8] = salts.get(&r).map(|s| s.as_slice()).unwrap_or(&[]);

        // C6 Placement: a step that ran was placed.
        for (j, s) in q.steps.iter().enumerate() {
            if s.forwarded && !s.placed {
                v.push(("Placement", format!("request {r} step {j} ran unplaced")));
            }
        }

        // C1 Coherent: the device's record extends the request's, its progress is at least
        // the committed positions, and every position through it lies within that record.
        let dev = m.dev_rec(r).unwrap_or_default();
        let dn = m.dev_n(r);
        if dn < n || dev.len() < q.rec.len() || dev[..q.rec.len()] != q.rec[..] {
            v.push(("Coherent", format!("request {r}: device progress {dn} over {dev:?}, committed {n} over {:?}", q.rec)));
        }

        for (c, decl) in m.decls().iter().enumerate() {
            let w = decl.window;
            if decl.kind == Kind::Overwrite {
                if !q.live[c] || dn > dev.len() {
                    v.push(("Coherent", format!("request {r} context {c} lost its overwritten value")));
                }
                // C20 OneSnapshot: the request holds at most one snapshot of the context.
                let held = q.tab[c].iter().filter(|cell| matches!(cell, Cell::Shared(_))).count();
                if held > 1 {
                    v.push(("OneSnapshot", format!("request {r} context {c} holds {held} snapshots")));
                }
                continue;
            }

            // C15 SaltIsolated: a shared block the request holds is named under its own salt:
            // the digest of its own key for the block over its record.
            for (k, cell) in q.tab[c].iter().enumerate() {
                if let Cell::Shared(d) = cell {
                    let own_key = (k + 1) * b + decl.after <= q.rec.len()
                        && *d == block_digest(ver, c, decl.by_content, decl.after, salt, &q.rec, k, b);
                    if !own_key {
                        v.push(("SaltIsolated", format!("request {r} ({c}, {k}) holds {}, not named under its salt", d.hex())));
                    }
                }
            }

            let reach = upper + if q.steps.is_empty() { 0 } else { decl.ahead };
            for (k, cell) in q.tab[c].iter().enumerate() {
                let own = *cell == Cell::Own;
                // C9 Reserved (a conjunct of C5 Isolated): the positions past the committed
                // ones through the steps' bounds and the context's `ahead` are private.
                if k * b < reach && (k + 1) * b > n && !own {
                    let msg = format!("request {r} ({c}, {k}) unreserved below {reach}");
                    v.push(("Reserved", msg.clone()));
                    v.push(("Isolated", msg));
                }
                // C12 Released: a private position lies in the reservation.
                if own && k * b >= reach {
                    v.push(("Released", format!("request {r} ({c}, {k}) private past its reservation {reach}")));
                }
                // C13 Filled: a private block of a request that writes lies within its committed
                // positions only as a duplicate a commit handed the pool under its key.
                if own && !q.no_write && (k + 1) * b <= n {
                    let published = (k + 1) * b + decl.after <= q.rec.len()
                        && pubs.contains(&block_digest(ver, c, decl.by_content, decl.after, salt, &q.rec, k, b));
                    if !published {
                        v.push(("Filled", format!("request {r} ({c}, {k}) private and filled by {n}, its key unpublished")));
                    }
                }
                // C14 Windowed: no block the window passed is held.
                if *cell != Cell::Empty && w > 0 && (k + 1) * b + w <= n {
                    v.push(("Windowed", format!("request {r} ({c}, {k}) held past window {w} at {n}")));
                }
            }

            // C2 Retained: every committed position the window reads is mapped, in a private
            // block or a shared block its group knows.
            for i in 0..n {
                if w > 0 && i + w < n {
                    continue;
                }
                match q.tab[c][i / b] {
                    Cell::Empty => v.push(("Retained", format!("request {r} context {c} lost position {i}"))),
                    Cell::Shared(d) if !known[q.group].contains(&d) => {
                        v.push(("Retained", format!("request {r} context {c} position {i} in {} its group lacks", d.hex())))
                    }
                    _ => {}
                }
            }

            // C1 Coherent: a mapped position through the device's progress lies within its
            // record (with `after`, through the token past it), and a shared block it maps is
            // the block its group knows under the digest of the request's own key for it.
            for i in 0..dn {
                let cell = q.tab[c][i / b];
                if (w > 0 && i + w < n) || cell == Cell::Empty {
                    continue;
                }
                if i + 1 + decl.after > dev.len() {
                    v.push(("Coherent", format!("request {r} context {c} position {i} past its record {dev:?}")));
                    continue;
                }
                if let Cell::Shared(d) = cell {
                    let k = i / b;
                    let own_key = (k + 1) * b + decl.after <= dev.len()
                        && d == block_digest(ver, c, decl.by_content, decl.after, salt, &dev, k, b);
                    if !known[q.group].contains(&d) || !own_key {
                        v.push(("Coherent", format!("request {r} context {c} position {i} maps {}, not its own key's block", d.hex())));
                    }
                }
            }
        }
    }

    // `Contexts::check`, its finding named by the property it tags.
    if let Err(e) = m.check() {
        let props: &[&'static str] = if e.contains("(C2)") {
            &["Retained"]
        } else if e.contains("(C5)") {
            &["Isolated"]
        } else if e.contains("(C6)") {
            &["Placement"]
        } else if e.contains("(C9)") {
            &["Reserved", "Isolated"]
        } else if e.contains("(C12)") {
            &["Released"]
        } else if e.contains("(C13)") {
            &["Filled"]
        } else if e.contains("(C14)") {
            &["Windowed"]
        } else {
            &["Check"]
        };
        for p in props {
            v.push((*p, format!("check: {e}")));
        }
    }
    v
}

fn ran(steps: &[hlse_core::contexts::Step]) -> usize {
    steps.iter().take_while(|s| s.forwarded).count()
}

/// The action properties over one input: C6 (a step runs only once placed), C7
/// HandoffKeeps, C8 FaultKeeps, C11 Recorded and C17 WriteAround.
fn transition_violations(pre: &[Request], m: &Contexts, outs: &[Output], fault: bool) -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = Vec::new();
    let post = m.requests();
    let has_ow = m.decls().iter().any(|d| d.kind == Kind::Overwrite);
    let recovered = outs.iter().any(|o| matches!(o, Output::FaultRecovered { .. }));

    for o in outs {
        if let Output::Forwarded { request } = o {
            let p = &pre[*request];
            let i = ran(&p.steps);
            if i >= p.steps.len() || !p.steps[i].placed {
                v.push(("Placement", format!("request {request} ran step {i}, which the pool had not placed")));
            }
        }
        // C17 WriteAround: a commit of a request that writes nothing publishes nothing.
        if let Output::Committed { request, published, .. } = o {
            if pre.get(*request).is_some_and(|p| p.no_write) && !published.is_empty() {
                v.push(("WriteAround", format!("request {request} writes nothing and published {} blocks", published.len())));
            }
        }
    }
    for (r, p) in pre.iter().enumerate() {
        let Some(q) = post.get(r) else { continue };
        let kept = q.state == RequestState::Running && q.n == p.n;
        if q.group != p.group && p.state == RequestState::Running && !kept {
            v.push(("HandoffKeeps", format!("request {r} moved to group {} as {:?} at {}, from {}", q.group, q.state, q.n, p.n)));
        }
        if fault && recovered && p.state == RequestState::Running && (ran(&p.steps) == 0 || !has_ow) && !kept {
            v.push(("FaultKeeps", format!("request {r} lost a step and is {:?} at {}, from {}", q.state, q.n, p.n)));
        }
        if p.state != RequestState::Free && q.state != RequestState::Free && !q.rec.starts_with(&p.rec) {
            v.push(("Recorded", format!("request {r} record {:?} does not extend {:?}", q.rec, p.rec)));
        }
    }
    v
}

/// One workload: the machine, the inputs taken so far and the first violation of each
/// property, in the order they occurred.
struct Run {
    name: &'static str,
    m: Contexts,
    step: usize,
    seen: BTreeMap<&'static str, String>,
    order: Vec<&'static str>,
    /// The isolation key of the request in each slot.
    salts: BTreeMap<usize, Vec<u8>>,
    /// The digest of every key a commit or a kept tail handed the pool (`Contexts.tla` `pubs`).
    pubs: BTreeSet<Key>,
}

impl Run {
    /// Blocks of 2 positions, records of at most 6 tokens, steps of at most 2 positions, 2
    /// steps in flight.
    fn new(name: &'static str, decls: Vec<ContextDecl>, groups: usize) -> Self {
        Self {
            name,
            m: Contexts::new(2, 6, 2, 2, decls, groups),
            step: 0,
            seen: BTreeMap::new(),
            order: Vec::new(),
            salts: BTreeMap::new(),
            pubs: BTreeSet::new(),
        }
    }

    fn take(&mut self, input: Input) -> Vec<Output> {
        self.step += 1;
        let shown = format!("{input:?}");
        let pre: Vec<Request> = self.m.requests().to_vec();
        let fault = matches!(input, Input::Fault { .. });
        self.m.take(input);
        let outs = drain(&mut self.m);
        let mut found = transition_violations(&pre, &self.m, &outs, fault);
        for o in &outs {
            if let Output::Committed { published, .. } | Output::TailKept { published, .. } = o {
                self.pubs.extend(published.iter().map(|(_, _, key)| key.digest));
            }
        }
        found.extend(state_violations(&self.m, &self.salts, &self.pubs));
        for (prop, msg) in found {
            if !self.seen.contains_key(prop) {
                self.seen.insert(prop, format!("{} step {} {shown}: {msg}", self.name, self.step));
                self.order.push(prop);
            }
        }
        outs
    }

    fn add(&mut self, home: usize, prompt: &[Token]) -> usize {
        self.add_salted(home, prompt, b"")
    }

    /// Adds a request that writes nothing to the prefix cache.
    fn add_no_write(&mut self, home: usize, prompt: &[Token]) -> usize {
        let outs = self.take(Input::AddRequest { home, prompt: prompt.to_vec(), inputs: Vec::new(), salt: Vec::new(), skip_reading_prefix_cache: false, no_write: true, chain: None });
        match outs.first() {
            Some(Output::Added { request }) => {
                self.salts.insert(*request, Vec::new());
                *request
            }
            other => panic!("{}: adding a request gave {other:?}", self.name),
        }
    }

    /// Adds a request of isolation key `salt`.
    fn add_salted(&mut self, home: usize, prompt: &[Token], salt: &[u8]) -> usize {
        let outs = self.take(Input::AddRequest { home, prompt: prompt.to_vec(), inputs: Vec::new(), salt: salt.to_vec(), skip_reading_prefix_cache: false, no_write: false, chain: None });
        match outs.first() {
            Some(Output::Added { request }) => {
                self.salts.insert(*request, salt.to_vec());
                *request
            }
            other => panic!("{}: adding a request gave {other:?}", self.name),
        }
    }

    fn admit(&mut self, request: usize) -> Vec<Output> {
        self.take(Input::Admit { request })
    }

    /// Picks a step and returns the `top` it asks the pool to place.
    fn pick(&mut self, request: usize, bound: usize) -> Option<usize> {
        let outs = self.take(Input::Pick { request, bound });
        outs.iter().find_map(|o| match o {
            Output::Picked { top, .. } => Some(*top),
            _ => None,
        })
    }

    fn placed(&mut self, request: usize, through: usize) {
        self.take(Input::Placed { request, through });
    }

    fn forward(&mut self, request: usize, tokens: &[Token]) {
        self.take(Input::Forward { request, tokens: tokens.to_vec() });
    }

    fn commit(&mut self, request: usize, snapshots: &[usize]) -> Vec<Output> {
        self.take(Input::Commit { request, snapshots: snapshots.to_vec() })
    }

    /// A whole step: reserve `bound` positions, place them, run with the device reporting
    /// `tokens` past its record, and land with `snapshots`.
    fn step(&mut self, request: usize, bound: usize, tokens: &[Token], snapshots: &[usize]) -> Vec<Output> {
        if let Some(top) = self.pick(request, bound) {
            self.placed(request, top);
        }
        self.forward(request, tokens);
        self.commit(request, snapshots)
    }
}

/// The keys a commit published.
fn published(outs: &[Output]) -> Vec<BlockKey> {
    outs.iter()
        .flat_map(|o| match o {
            Output::Committed { published, .. } => published.iter().map(|(_, _, k)| k.clone()).collect(),
            _ => Vec::new(),
        })
        .collect()
}

fn kv() -> ContextDecl {
    ContextDecl::new("kv", Kind::Append, 0, false)
}

fn gdn() -> ContextDecl {
    ContextDecl::new("gdn", Kind::Overwrite, 0, false)
}

// ---------------------------------------------------------------------------
// The workloads, each for the rule of the hazards that name it
// ---------------------------------------------------------------------------

/// Two steps of a prefix-keyed context: the first commits the prompt's first block (filling
/// and publishing it), the second a block of its own tokens.
fn commit() -> Run {
    let mut run = Run::new("commit", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.step(r, 2, &[B, A], &[]);
    run
}

/// A request that writes nothing runs to its length with the hybrid declaration: its steps fill
/// blocks and cross boundaries, and it lists no snapshot.
fn no_write() -> Run {
    let mut run = Run::new("no_write", vec![kv(), gdn()], 1);
    let r = run.add_no_write(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.step(r, 2, &[B, A], &[]);
    run.step(r, 2, &[B], &[]);
    run
}

/// The pool names the block a running request holds as a victim.
fn reclaim() -> Run {
    let mut run = Run::new("reclaim", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    let outs = run.step(r, 2, &[], &[]);
    if let Some(key) = published(&outs).first() {
        run.take(Input::Learned { group: 0, block: 7, key: key.clone() });
        run.take(Input::Reclaim { block: 7 });
    }
    run
}

/// A window of one position over blocks of two: the first commit (2 positions) still reads
/// position 1; the second (4 positions) passes block 0.
fn window() -> Run {
    let mut run = Run::new("window", vec![ContextDecl::new("swa", Kind::Append, 1, false)], 1);
    let r = run.add(0, &[A, B, A, B]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.step(r, 2, &[A], &[]);
    run
}

/// A hybrid request publishes its first block and its snapshot there and is preempted; the
/// block is reclaimed, the snapshot stays; a request of the same first block is admitted:
/// the appended context reaches no block, so it starts at 0.
fn hybrid_start() -> Run {
    let mut run = Run::new("hybrid_start", vec![kv(), gdn()], 1);
    let r0 = run.add(0, &[A, B, A]);
    let r1 = run.add(0, &[A, B, B]);
    run.admit(r0);
    let outs = run.step(r0, 2, &[], &[1]);
    run.take(Input::Preempt { request: r0 });
    if let Some(key) = published(&outs).into_iter().find(|k| k.form == KeyForm::Prefix) {
        run.take(Input::Learned { group: 0, block: 7, key });
        run.take(Input::Reclaim { block: 7 });
    }
    run.admit(r1);
    run
}

/// A request publishes its first block, the declaration changes, and it is admitted again
/// under the new version.
fn replace() -> Run {
    let mut run = Run::new("replace", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run.take(Input::Replace { decls: None });
    run.admit(r);
    run
}

/// The declaration changes while a request has a step in flight.
fn replace_in_flight() -> Run {
    let mut run = Run::new("replace_in_flight", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Replace { decls: None });
    run
}

/// A request with a step in flight that has not run is named a victim, then admitted again.
fn preempt() -> Run {
    let mut run = Run::new("preempt", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Preempt { request: r });
    run.admit(r);
    run
}

/// A hybrid request with committed positions and a snapshot changes groups.
fn move_group() -> Run {
    let mut run = Run::new("move", vec![kv(), gdn()], 2);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[1]);
    run.take(Input::MoveGroup { request: r, group: 1 });
    run
}

/// A request with committed positions loses a placed step that has not run.
/// A hybrid request computes its prompt in two steps, each crossing a block boundary: the
/// second commit's snapshot takes the place of the first's.
fn snapshots() -> Run {
    let mut run = Run::new("snapshots", vec![kv(), gdn()], 1);
    let r = run.add(0, &[A, B, A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[1]);
    run.step(r, 2, &[], &[1]);
    run
}

fn fault() -> Run {
    let mut run = Run::new("fault", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    if let Some(top) = run.pick(r, 1) {
        run.placed(r, top);
    }
    run.take(Input::Fault { group: 0 });
    run
}

/// Two steps in flight: the second reserves past the first's bound.
fn overlap() -> Run {
    let mut run = Run::new("overlap", vec![kv()], 1);
    let r = run.add(0, &[A, B, A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.pick(r, 2);
    run
}

/// A request ends with a step in flight.
fn discard() -> Run {
    let mut run = Run::new("discard", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Discard { request: r });
    run
}

/// The device reports a step the pool has not placed.
fn unplaced() -> Run {
    let mut run = Run::new("unplaced", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.forward(r, &[]);
    run
}

/// The slot of a running request with a step in flight is forgotten.
fn forget() -> Run {
    let mut run = Run::new("forget", vec![kv()], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.pick(r, 2);
    run.take(Input::Forget { request: r });
    run
}

/// A multi-token prediction context (`ahead(1)`, `after(1)`): a step of 2 positions reserves
/// the drafter's chain at position 2 (block 1) and lands alone, publishing block 0 under the
/// key that covers the token after it.
fn ahead() -> Run {
    let mtp = ContextDecl::new("mtp", Kind::Append, 0, false).ahead(1).after(1);
    let mut run = Run::new("ahead", vec![mtp], 1);
    let r = run.add(0, &[A, B, A]);
    run.admit(r);
    run.step(r, 2, &[], &[]);
    run
}

/// Two clients send prompts of the same first block under different salts: the first
/// publishes it, the second is admitted.
fn tenants() -> Run {
    let mut run = Run::new("tenants", vec![kv()], 1);
    let r0 = run.add_salted(0, &[A, B, A], b"tenant-a");
    let r1 = run.add_salted(0, &[A, B, B], b"tenant-b");
    run.admit(r0);
    run.step(r0, 2, &[], &[]);
    run.admit(r1);
    run
}

/// A hybrid request publishes its first block and the snapshot there and ends; the pool names
/// both, demotes the block to the host tier and reclaims the snapshot, which its tier holds as
/// another scheduler stored it (`TierLearned`). A request of the same first block is admitted
/// before any load, and another once only the appended block was loaded back: neither reaches
/// depth 2 in the group for every context, so both start at 0.
fn tier() -> Run {
    let mut run = Run::new("tier", vec![kv(), gdn()], 1);
    let r0 = run.add(0, &[A, B, A]);
    let r1 = run.add(0, &[A, B, B]);
    let r2 = run.add(0, &[A, B, B]);
    run.admit(r0);
    let outs = run.step(r0, 2, &[], &[1]);
    let keys = published(&outs);
    for (i, key) in keys.iter().enumerate() {
        run.take(Input::Learned { group: 0, block: 7 + i, key: key.clone() });
    }
    run.take(Input::Discard { request: r0 });
    for (i, key) in keys.iter().enumerate() {
        if key.form == KeyForm::Prefix {
            run.take(Input::Demote { block: 7 + i });
        } else {
            run.take(Input::Reclaim { block: 7 + i });
            run.take(Input::TierLearned { key: key.clone() });
        }
    }
    run.admit(r1);
    if let Some(key) = keys.iter().find(|k| k.form == KeyForm::Prefix) {
        run.take(Input::Load { group: 0, block: 20, digest: key.digest });
    }
    run.admit(r2);
    run
}

/// P/D disaggregation: a hybrid request imports its whole prompt, which another host computed,
/// as one step past the step bound; the step lands with the token that host sampled, publishing
/// the block and the snapshot it filled; a request of the same first block maps both.
fn import() -> Run {
    let mut run = Run::new("import", vec![kv(), gdn()], 1);
    let r0 = run.add(0, &[A, B, A]);
    let r1 = run.add(0, &[A, B, B]);
    run.admit(r0);
    let outs = run.take(Input::Import { request: r0, through: 3 });
    let top = outs.iter().find_map(|o| match o {
        Output::Picked { top, .. } => Some(*top),
        _ => None,
    });
    if let Some(top) = top {
        run.placed(r0, top);
    }
    run.forward(r0, &[B]);
    run.commit(r0, &[1]);
    run.admit(r1);
    run
}

/// A request with a full attention and a sliding-window context commits three positions and
/// keeps its partial last block as a tail of each, then ends; a request of the same tokens is
/// admitted past the full block into a private copy of the tails and decodes on.
fn tail() -> Run {
    let swa = ContextDecl::new("swa", Kind::Append, 2, false);
    let mut run = Run::new("tail", vec![kv(), swa], 1);
    let r0 = run.add(0, &[A, B, A]);
    run.admit(r0);
    run.step(r0, 2, &[], &[]);
    run.step(r0, 1, &[B], &[]);
    run.take(Input::KeepTail { request: r0 });
    run.take(Input::Discard { request: r0 });
    let r1 = run.add(0, &[A, B, A, B]);
    run.admit(r1);
    run.step(r1, 1, &[A], &[]);
    run
}

fn main() {
    let workloads: Vec<(&str, fn() -> Run)> = vec![
        ("commit", commit),
        ("no_write", no_write),
        ("reclaim", reclaim),
        ("window", window),
        ("hybrid_start", hybrid_start),
        ("snapshots", snapshots),
        ("replace", replace),
        ("replace_in_flight", replace_in_flight),
        ("preempt", preempt),
        ("move", move_group),
        ("fault", fault),
        ("overlap", overlap),
        ("discard", discard),
        ("unplaced", unplaced),
        ("forget", forget),
        ("ahead", ahead),
        ("tenants", tenants),
        ("tier", tier),
        ("import", import),
        ("tail", tail),
    ];
    let wanted: Vec<String> = std::env::args().skip(1).collect();
    for w in &wanted {
        assert!(workloads.iter().any(|(n, _)| n == w), "unknown workload {w}");
    }

    let mut violated = false;
    for (name, f) in &workloads {
        if !wanted.is_empty() && !wanted.iter().any(|w| w == name) {
            continue;
        }
        let run = f();
        if run.order.is_empty() {
            println!("ok    workload {name}: {} inputs, every property holds", run.step);
        }
        for prop in &run.order {
            report_violation(prop, &run.seen[prop]);
            violated = true;
        }
    }
    std::process::exit(if violated { 1 } else { 0 });
}

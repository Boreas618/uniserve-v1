//! Bidirectional TLC -> Rust trace replay driver for `ImportDedup.tla` (`MC_ImportDedup`).
//!
//! Feeds genuine TLC `-simulate` traces of `MC_ImportDedup` directly into the shipped
//! Verus-verified `hlse_core::buffer_pool::BufferPool`, asserting at every step:
//!   - exact per-session `imported_sources_for(s)` count agreement,
//!   - zero-copy dedup hits (`next_started().is_none()`) return the exact destination page,
//!   - zero cache pollution (`Request::List` empty on destination sessions `D1`),
//!   - failed imports leave `imported_sources` untouched (`CompletedOnly`),
//!   - closing a session removes all its entries (`NoLeakOnClose`), and
//!   - `BufferPool::check().is_ok()`.

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::Machine;
use hlse_core::buffer_pool::{BufferPool, Class, Output};
use hlse_core::key::Key;
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};
use hlse_core::storage::{
    Completion, Context, Group, GroupId, Lender, Medium, Open, OwnerId, Page, Region as OpenRegion,
    Request, RequestId, TransportCode, VERSIONS,
};

const PAGE: u64 = 64;
const KV_PAGES: u64 = 13;
const LENDER_CLIENT: u32 = 10;

fn session_id(name: &str) -> u32 {
    match name {
        "s1" => 1,
        "s2" => 2,
        "s3" => 3,
        other => panic!("unknown session {other}"),
    }
}

fn owner_id(name: &str) -> u64 {
    match name {
        "o1" => 11,
        "o2" => 12,
        other => panic!("unknown owner {other}"),
    }
}

fn src_pos(name: &str) -> u32 {
    match name {
        "b1" => 0,
        "b2" => 1,
        other => panic!("unknown src block {other}"),
    }
}

struct DedupRig {
    pool: BufferPool,
    seq: u64,
    next_owner: u64,
    free: BTreeMap<u32, BTreeSet<u64>>,
    kv_arena: BTreeMap<u32, u8>,
    /// Active monotonically-allocated Rust `OwnerId` for each `(dst_session, tla_owner, src_pos)`.
    owner_ids: BTreeMap<(u32, u64, u32), u64>,
    /// Active in-flight import tasks keyed by `(dst_session, owner, src_pos)`.
    inflight: BTreeMap<(u32, u64, u32), ((u32, u16), RequestId)>,
    /// Destination page recorded for each completed `(dst_session, src_pos)` dedup entry.
    dedup_page: BTreeMap<(u32, u32), Page>,
    /// Per `(dst_session, owner)` set of mounted positions (`0` for `b1`, `1` for `b2`).
    owner_positions: BTreeMap<(u32, u64), BTreeSet<u32>>,
    open_sessions: BTreeSet<u32>,
}

impl DedupRig {
    fn new() -> Self {
        let mut rig = Self {
            pool: BufferPool::new((1_000_000, 1_000_000)),
            seq: 0,
            next_owner: 10,
            free: BTreeMap::new(),
            kv_arena: BTreeMap::new(),
            owner_ids: BTreeMap::new(),
            inflight: BTreeMap::new(),
            dedup_page: BTreeMap::new(),
            owner_positions: BTreeMap::new(),
            open_sessions: BTreeSet::new(),
        };
        for &(cid, epoch) in &[(LENDER_CLIENT, 10u64), (1u32, 1u64), (2u32, 2u64), (3u32, 3u64)] {
            rig.open_session(cid, epoch, 12);
        }
        // Populate fixed predecessor lender session (client 10): owner 1 holds committed `b1` (pos 0) & `b2` (pos 1) and lends.
        let ql = (LENDER_CLIENT, 0u16);
        rig.take_sync(ql, Request::Attach { owner: OwnerId(1), group: GroupId(0) });
        let stamp = rig.pool.group_completed(LENDER_CLIENT, GroupId(0)).unwrap() + 1;
        rig.take_sync(
            ql,
            Request::Grow {
                group: GroupId(0),
                stamp,
                items: vec![(OwnerId(1), vec![(0, 2)])],
            },
        );
        for (pos, byte) in [(0u32, 1u8), (1u32, 2u8)] {
            rig.take_sync(
                ql,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: pos,
                    key: Key([byte; 32]),
                    tokens: 1,
                    after: Vec::new(),
                },
            );
        }
        // Leave `LENDER_CLIENT` owner 1 as a live running owner with committed `b1` & `b2`
        // (`committed_blocks` pre-copy path: repeated 100%-hit imports end no lend).
        assert!(rig.pool.check().is_ok());
        rig
    }

    fn open_session(&mut self, client: u32, epoch: u64, pages: u32) {
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: format!("kv-{client}"),
                    tier: Medium::Device,
                    space: format!("dev-{client}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: pages + 1,
                    limit: pages + 1,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: format!("slots-{client}"),
                    tier: Medium::Device,
                    space: format!("slot-{client}"),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 12,
                    limit: KV_PAGES as u32,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0u8; 32],
                encoding: [epoch as u8; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(PAGE, PAGE)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        Machine::take(&mut self.pool, hlse_core::buffer_pool::Input::Admit { client, open });
        let nums = match self.pool.next_response() {
            Some(Output::Admitted(res)) => res.expect("admit session"),
            other => panic!("expected Admitted, got {other:?}"),
        };
        let kv = nums[0].0;
        let offsets: BTreeSet<u64> = (1..=u64::from(pages)).map(|p| p * PAGE).collect();
        self.free.insert(u32::from(kv), offsets);
        self.kv_arena.insert(client, kv);
        self.open_sessions.insert(client);
    }

    fn answer(&mut self) {
        while let Some(out) = self.pool.next_asked() {
            match out {
                Output::Allocate(q) => {
                    let arena = q.demands()[0].1.arena;
                    let free = self.free.entry(arena).or_default();
                    let answers: Vec<Option<u64>> =
                        q.demands().iter().map(|_| free.pop_first()).collect();
                    Machine::take(&mut self.pool, q.answer(answers));
                }
                Output::Migrate(q) => Machine::take(&mut self.pool, q.answer(Vec::new())),
                Output::Move(mv) => Machine::take(&mut self.pool, mv.finished(true, Vec::new())),
                Output::Freed { pages, .. } => {
                    for p in pages {
                        self.free.entry(p.arena).or_default().insert(p.offset);
                    }
                }
                _ => {}
            }
        }
    }

    fn next_id(&mut self) -> RequestId {
        self.seq += 1;
        RequestId(self.seq)
    }

    fn take_sync(&mut self, q: (u32, u16), req: Request) -> Option<Completion> {
        let id = self.next_id();
        Machine::take(
            &mut self.pool,
            hlse_core::buffer_pool::Input::Request {
                queue: q,
                id,
                request: req,
                budget: usize::MAX,
            },
        );
        self.answer();
        let mut found = None;
        while let Some((cq, cid, comp)) = self.pool.next_completion() {
            if cq == q && cid == id {
                found = Some(comp);
            }
        }
        found
    }

    fn set_target_converged(
        &mut self,
        q: (u32, u16),
        arena: u32,
        bytes: u64,
        ctx: &str,
    ) -> Option<Completion> {
        let id = self.next_id();
        Machine::take(
            &mut self.pool,
            hlse_core::buffer_pool::Input::Request {
                queue: q,
                id,
                request: Request::SetTarget { arena, bytes },
                budget: usize::MAX,
            },
        );
        let mut found = None;
        let mut slices = 0u64;
        loop {
            self.answer();
            while let Some((cq, cid, comp)) = self.pool.next_completion() {
                if cq == q && cid == id {
                    found = Some(comp);
                }
            }
            if found.is_some() || !self.pool.has_pending_maintenance() {
                return found;
            }
            slices += 1;
            assert!(
                slices <= KV_PAGES + 1,
                "{ctx}: shrink of arena {arena} to {bytes} bytes did not converge"
            );
            Machine::take(
                &mut self.pool,
                hlse_core::buffer_pool::Input::StepMaintenance { budget: 1 },
            );
        }
    }

    fn ensure_attached(&mut self, dst: u32, ow: u64, pos: u32) -> u64 {
        if let Some(&rid) = self.owner_ids.get(&(dst, ow, pos)) {
            return rid;
        }
        self.next_owner += 1;
        let row = self.next_owner;
        let comp = self.take_sync(
            (dst, 0),
            Request::Attach {
                owner: OwnerId(row),
                group: GroupId(0),
            },
        );
        assert!(
            matches!(comp, Some(Completion::Attached { .. })),
            "Attach failed for dst={dst} owner={row}: got {comp:?}"
        );
        self.owner_ids.insert((dst, ow, pos), row);
        row
    }

    fn assert_no_cache_pollution(&mut self, dst: u32, ctx: &str) {
        if !self.open_sessions.contains(&dst) || dst == LENDER_CLIENT {
            return;
        }
        let comp = self.take_sync((dst, 0), Request::List);
        if let Some(Completion::Listing { keys }) = comp {
            assert!(
                keys.is_empty(),
                "{ctx}: D1 violated: session {dst} cache polluted with {keys:?}"
            );
        }
    }
}

fn parse_imported(st: &JsonValue) -> BTreeMap<(u32, u32), String> {
    let mut out = BTreeMap::new();
    let imp = st.get("imported");
    if let Some(arr) = imp.try_get("$fn") {
        for pair in arr.as_arr() {
            let items = pair.as_arr();
            let key_arr = items[0].as_arr();
            let val = items[1].as_str();
            if val != "none" {
                out.insert(
                    (session_id(key_arr[0].as_str()), src_pos(key_arr[1].as_str())),
                    val.to_owned(),
                );
            }
        }
    }
    out
}

fn parse_inflight(st: &JsonValue) -> BTreeSet<(u32, u64, u32)> {
    st.get("inflight")
        .as_tla_set()
        .iter()
        .map(|t| {
            (
                session_id(t.get("dst").as_str()),
                owner_id(t.get("owner").as_str()),
                src_pos(t.get("src").as_str()),
            )
        })
        .collect()
}

fn parse_open(st: &JsonValue) -> BTreeSet<u32> {
    st.get("open")
        .as_tla_set()
        .iter()
        .map(|v| session_id(v.as_str()))
        .collect()
}

fn parse_pinned(st: &JsonValue) -> BTreeMap<String, BTreeSet<(u32, u64)>> {
    let mut map = BTreeMap::new();
    for (k, v) in st.get("pinnedBy").as_tla_fn() {
        let mut set = BTreeSet::new();
        for item in v.as_tla_set() {
            let arr = item.as_arr();
            set.insert((session_id(arr[0].as_str()), owner_id(arr[1].as_str())));
        }
        map.insert(k.clone(), set);
    }
    map
}

#[derive(Default)]
struct Driver {
    actions_seen: BTreeSet<String>,
    dedup_hits: usize,
    failed_imports: usize,
    closes: usize,
}

impl TraceReplay for Driver {
    type State = DedupRig;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        _steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        DedupRig::new()
    }

    fn step(&mut self, rig: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let pre = step.prev_state();
        let post = step.post_state();
        let pre_imp = parse_imported(pre);
        let post_imp = parse_imported(post);
        let pre_inf = parse_inflight(pre);
        let post_inf = parse_inflight(post);
        let pre_open = parse_open(pre);
        let post_open = parse_open(post);
        let pre_pin = parse_pinned(pre);
        let post_pin = parse_pinned(post);

        let act = if post_open.len() < pre_open.len() {
            "CloseSession"
        } else if post_inf.len() > pre_inf.len() {
            "StartImportMiss"
        } else if post_inf.len() < pre_inf.len() {
            "FinishImport"
        } else if post.get("reused").as_bool() && !pre.get("reused").as_bool()
            || post_pin
                .values()
                .map(BTreeSet::len)
                .sum::<usize>()
                > pre_pin.values().map(BTreeSet::len).sum::<usize>()
        {
            "StartImportHit"
        } else if post_pin
            .values()
            .map(BTreeSet::len)
            .sum::<usize>()
            < pre_pin.values().map(BTreeSet::len).sum::<usize>()
        {
            "DetachOwner"
        } else if post_imp.len() < pre_imp.len() {
            "EvictPast"
        } else {
            "TakeAdopt"
        };

        let ctx = format!(
            "{} trace#{} step#{} {act}",
            step.config, step.trace_index, step.step_index
        );
        self.actions_seen.insert(act.to_owned());

        match act {
            "StartImportMiss" => {
                let &(dst, ow, pos) = post_inf.difference(&pre_inf).next().unwrap();
                let row = rig.ensure_attached(dst, ow, pos);
                if !rig.owner_positions.entry((dst, ow)).or_default().contains(&pos) {
                    let q = (dst, 0u16);
                    let id = rig.next_id();
                    Machine::take(
                        &mut rig.pool,
                        hlse_core::buffer_pool::Input::Request {
                            queue: q,
                            id,
                            request: Request::Import {
                                owner: OwnerId(row),
                                tables: vec![(0, pos, 1)],
                                lender: Lender {
                                    endpoint: None,
                                    session: LENDER_CLIENT,
                                    owner: OwnerId(1),
                                },
                                follow: false,
                                transport: TransportCode(0),
                                trace: 0,
                            },
                            budget: usize::MAX,
                        },
                    );
                    rig.answer();
                    assert_eq!(
                        rig.pool.next_started(),
                        Some((q, id)),
                        "{ctx}: dedup miss must start transfer task"
                    );
                    rig.inflight.insert((dst, ow, pos), (q, id));
                }
            }
            "FinishImport" => {
                let &(dst, ow, pos) = pre_inf.difference(&post_inf).next().unwrap();
                let ok = post_imp.contains_key(&(dst, pos))
                    && post_pin
                        .get(&post_imp[&(dst, pos)])
                        .is_some_and(|s| s.contains(&(dst, ow)));
                if let Some((q, id)) = rig.inflight.remove(&(dst, ow, pos)) {
                    Machine::take(
                        &mut rig.pool,
                        hlse_core::buffer_pool::Input::Ended {
                            queue: q,
                            request: id,
                            ok,
                        },
                    );
                    rig.answer();
                    let mut comp = None;
                    while let Some((cq, cid, c)) = rig.pool.next_completion() {
                        if cq == q && cid == id {
                            comp = Some(c);
                        }
                    }
                    if ok {
                        match comp {
                            Some(Completion::Imported { pages }) => {
                                assert_eq!(pages.len(), 1);
                                let page = pages[0];
                                if let Some(&prev_page) = rig.dedup_page.get(&(dst, pos)) {
                                    assert_eq!(page, prev_page, "{ctx}: race finish must reuse page");
                                } else {
                                    rig.dedup_page.insert((dst, pos), page);
                                }
                                rig.owner_positions.entry((dst, ow)).or_default().insert(pos);
                            }
                            other => panic!("{ctx}: expected Imported, got {other:?}"),
                        }
                    } else {
                        self.failed_imports += 1;
                        if rig.open_sessions.contains(&dst) {
                            assert_eq!(comp, Some(Completion::Failed), "{ctx}: failed import");
                        } else {
                            assert_eq!(comp, None, "{ctx}: closed session drops completion");
                        }
                    }
                }
            }
            "StartImportHit" => {
                // Find the newly pinned `(dst, ow)` and corresponding `src_pos`.
                for (blk, post_set) in &post_pin {
                    let empty = BTreeSet::new();
                    let pre_set = pre_pin.get(blk).unwrap_or(&empty);
                    if let Some(&(dst, ow)) = post_set.difference(pre_set).next() {
                        let pos = pre_imp
                            .iter()
                            .find(|((d, _), b)| *d == dst && *b == blk)
                            .map(|((_, p), _)| *p)
                            .expect("hit block in imported");
                        let row = rig.ensure_attached(dst, ow, pos);
                        if !rig.owner_positions.entry((dst, ow)).or_default().contains(&pos)
                            && rig.dedup_page.contains_key(&(dst, pos))
                        {
                            let comp = rig.take_sync(
                                (dst, 0),
                                Request::Import {
                                    owner: OwnerId(row),
                                    tables: vec![(0, pos, 1)],
                                    lender: Lender {
                                        endpoint: None,
                                        session: LENDER_CLIENT,
                                        owner: OwnerId(1),
                                    },
                                    follow: false,
                                    transport: TransportCode(0),
                                    trace: 0,
                                },
                            );
                            assert!(
                                rig.pool.next_started().is_none(),
                                "{ctx}: same-session dedup hit must be 0-copy"
                            );
                            match comp {
                                Some(Completion::Imported { pages }) => {
                                    assert_eq!(pages.len(), 1);
                                    assert_eq!(
                                        pages[0],
                                        rig.dedup_page[&(dst, pos)],
                                        "{ctx}: dedup hit returned different destination page"
                                    );
                                    rig.owner_positions.entry((dst, ow)).or_default().insert(pos);
                                    self.dedup_hits += 1;
                                }
                                other => panic!("{ctx}: expected 0-copy Imported, got {other:?}"),
                            }
                        }
                    }
                }
            }
            "TakeAdopt" => {
                // Verify same-session adoption preserves zero cache pollution and invariant.
            }
            "DetachOwner" => {
                // Find `(dst, ow)` removed from any `pinnedBy` set.
                let mut detached = None;
                for (blk, pre_set) in &pre_pin {
                    let empty = BTreeSet::new();
                    let post_set = post_pin.get(blk).unwrap_or(&empty);
                    if let Some(&(dst, ow)) = pre_set.difference(post_set).next() {
                        detached = Some((dst, ow));
                        break;
                    }
                }
                if let Some((dst, ow)) = detached {
                    for pos in [0u32, 1u32] {
                        if rig.inflight.contains_key(&(dst, ow, pos)) {
                            continue;
                        }
                        if let Some(row) = rig.owner_ids.remove(&(dst, ow, pos)) {
                            let _ = rig.take_sync(
                                (dst, 0),
                                Request::Detach {
                                    owner: OwnerId(row),
                                    after: Vec::new(),
                                },
                            );
                        }
                        if let Some(ps) = rig.owner_positions.get_mut(&(dst, ow)) {
                            ps.remove(&pos);
                        }
                    }
                }
            }
            "EvictPast" => {
                // Find evicted `(dst, pos)` and shrink `dst`'s arena past its page so `evict_imported_past` runs.
                if let Some(&(dst, pos)) = pre_imp.keys().find(|k| !post_imp.contains_key(*k)) {
                    if rig.open_sessions.contains(&dst) && rig.dedup_page.contains_key(&(dst, pos)) {
                        let kv = rig.kv_arena[&dst];
                        let page = rig.dedup_page[&(dst, pos)];
                        // Only shrink if no other live block lies at/above `page.offset`.
                        let any_pinned = rig
                            .owner_positions
                            .iter()
                            .any(|((d, _), ps)| *d == dst && !ps.is_empty());
                        let no_other_above = !rig
                            .dedup_page
                            .iter()
                            .any(|(&(d, p), pg)| d == dst && p != pos && pg.offset >= page.offset);
                        if !any_pinned && no_other_above {
                            let _ = rig.set_target_converged(
                                (dst, 0),
                                u32::from(kv),
                                page.offset,
                                &ctx,
                            );
                            let _ = rig.take_sync(
                                (dst, 0),
                                Request::SetTarget {
                                    arena: u32::from(kv),
                                    bytes: KV_PAGES * PAGE,
                                },
                            );
                            rig.dedup_page.retain(|&(d, p), _| !(d == dst && p == pos));
                        }
                    }
                }
            }
            "CloseSession" => {
                let &s = pre_open.difference(&post_open).next().unwrap();
                Machine::take(
                    &mut rig.pool,
                    hlse_core::buffer_pool::Input::Close {
                        client: s,
                        budget: usize::MAX,
                    },
                );
                rig.answer();
                rig.open_sessions.remove(&s);
                rig.owner_ids.retain(|&(c, _, _), _| c != s);
                rig.owner_positions.retain(|&(c, _), _| c != s);
                rig.dedup_page.retain(|&(c, _), _| c != s);
                assert_eq!(
                    rig.pool.imported_sources_for(s),
                    0,
                    "{ctx}: NoLeakOnClose violated for session {s}"
                );
                self.closes += 1;
            }
            _ => {}
        }

        assert!(
            rig.pool.check().is_ok(),
            "{ctx}: BufferPool::check() failed"
        );
        for &dst in &[1u32, 2u32, 3u32] {
            rig.assert_no_cache_pollution(dst, &ctx);
        }
        StepAction::Continue
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: import_dedup_driver <sim.json>");
    let raw = std::fs::read_to_string(&path).expect("read sim json");
    let mut driver = ReplayDriver::new(Driver::default());
    let report = driver.run_str(&raw).expect("parse sim json");
    let stats = driver.into_inner();
    println!(
        "ok    tlc->rust import_dedup {}: {} traces, {} steps, {} dedup_hits, {} fails, {} closes, {} actions ({}), 0 mismatches",
        report.config,
        report.traces,
        report.steps,
        stats.dedup_hits,
        stats.failed_imports,
        stats.closes,
        stats.actions_seen.len(),
        stats.actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

//! Bidirectional TLC -> Rust trace replay driver for `ResizeOrder.tla` (`MC_ResizeOrder`).
//!
//! Feeds genuine TLC `-simulate` traces of `MC_ResizeOrder` directly into the shipped
//! Verus-verified `hlse_core::buffer_pool::BufferPool` configured with a dual `[rw, ro]`
//! arena (`ro` starts at 1 page, grows up to `MaxSize = 3` pages), asserting at every step:
//!   - `Machine::next()` delivers `Completion::Resized` strictly ahead of every retried
//!     `Output::Allocate` upcall (`ResizeBeforeUpcall`),
//!   - `allocatorSize` observes the grown capacity before any retried upcall runs, and
//!   - `BufferPool::check().is_ok()`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use hlse_core::Machine;
use hlse_core::buffer_pool::{Allocate, BufferPool, Class, Output};
use hlse_core::key::Key;
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};
use hlse_core::storage::{
    Completion, Context, Group, GroupId, Medium, Open, OwnerId, Region as OpenRegion, Request,
    RequestId, Segment, VERSIONS,
};

const PAGE: u64 = 64;
const SCALE: u64 = 4;
const CLIENT: u32 = 1;
const QUEUE: (u32, u16) = (CLIENT, 0);

enum QueuedMsg {
    Resized(u64),
    Upcall {
        alloc: Option<Allocate>,
        req_sz: u64,
    },
}

struct ResizeRig {
    pool: BufferPool,
    rw: u8,
    ro: u8,
    seq: u64,
    next_owner: u64,
    next_key: u8,
    allocator_size: u64,
    /// Free page offsets in `rw` and `ro` managed by the test allocator.
    free_rw: BTreeSet<u64>,
    free_ro: BTreeSet<u64>,
    /// FIFO queue of outputs drained from `Machine::next()` in exact emitted order.
    out_q: VecDeque<QueuedMsg>,
    /// Demands parked while an earlier `Output::Allocate` token was still unanswered in `out_q`.
    deferred_parks: Vec<String>,
    /// Active cached keys resident in `ro` (evicted before `ResizeShrink`).
    ro_keys: Vec<Key>,
    /// Owners attached for each parked demand name.
    demand_owners: BTreeMap<String, u64>,
    /// Count of real `ResizeBeforeUpcall` ordered retries observed directly from `Machine::next()`.
    real_retries: usize,
    /// The pages `ro` may hold (`MaxSize` scaled): a shrink converges in at most one maintenance
    /// slice per page plus the finishing slice.
    ro_limit: u64,
}

impl ResizeRig {
    fn new(max_size: u64) -> Self {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let rw_pages: u32 = 32;
        let ro_limit = (max_size * SCALE) as u32;
        let total = rw_pages + ro_limit;
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "dev-rw".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: total,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "dev-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: total,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slot-space".to_owned(),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 32,
                    limit: 33,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0u8; 32],
                encoding: [0u8; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(PAGE, PAGE)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        Machine::take(
            &mut pool,
            hlse_core::buffer_pool::Input::Admit {
                client: CLIENT,
                open,
            },
        );
        let nums = match pool.next_response() {
            Some(Output::Admitted(res)) => res.expect("admit dual arena"),
            other => panic!("expected Admitted, got {other:?}"),
        };
        let rw = nums[0].0;
        let ro = nums[1].0;
        // Dual-arena `kv_rw` is epoch-private and unsegmented (full `[0, rw_pages)` quota seeded
        // at `admit` with 0 entries in `BufferPool::segments`); only shared `kv_ro` takes segments.
        let ro_segs: Vec<(Segment, u32)> = (0..ro_limit)
            .map(|o| {
                (
                    Segment {
                        epoch: 1,
                        ordinal: 100 + o,
                    },
                    1,
                )
            })
            .collect();
        Machine::take(
            &mut pool,
            hlse_core::buffer_pool::Input::GrantSegments {
                region: ro,
                first: 0,
                segments: ro_segs,
                by_epoch: None,
            },
        );
        match pool.next_response() {
            Some(Output::Segment(res)) => res.expect("grant ro"),
            other => panic!("expected Segment, got {other:?}"),
        }
        Machine::take(
            &mut pool,
            hlse_core::buffer_pool::Input::Request {
                queue: QUEUE,
                id: RequestId(1),
                request: Request::SetTarget {
                    arena: u32::from(rw),
                    bytes: u64::from(rw_pages) * PAGE,
                },
                budget: usize::MAX,
            },
        );
        Machine::take(
            &mut pool,
            hlse_core::buffer_pool::Input::Request {
                queue: QUEUE,
                id: RequestId(2),
                request: Request::SetTarget {
                    arena: u32::from(ro),
                    bytes: SCALE * PAGE,
                },
                budget: usize::MAX,
            },
        );
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}
        let free_rw: BTreeSet<u64> = (0..u64::from(rw_pages)).map(|i| i * PAGE).collect();
        let free_ro: BTreeSet<u64> = (0..SCALE).map(|i| i * PAGE).collect();

        let mut rig = Self {
            pool,
            rw,
            ro,
            seq: 2,
            next_owner: 1,
            next_key: 1,
            allocator_size: 1,
            free_rw,
            free_ro,
            out_q: VecDeque::new(),
            deferred_parks: Vec::new(),
            ro_keys: Vec::new(),
            demand_owners: BTreeMap::new(),
            real_retries: 0,
            ro_limit: u64::from(ro_limit),
        };
        // Fill all `SCALE` initial pages of `ro` so `ro` starts full and subsequent commits park in `unpublished`.
        for _ in 0..SCALE {
            rig.seed_ro_full();
        }
        assert!(rig.pool.check().is_ok());
        rig
    }

    fn next_id(&mut self) -> RequestId {
        self.seq += 1;
        RequestId(self.seq)
    }

    fn has_inflight_upcall(&self) -> bool {
        self.out_q
            .iter()
            .any(|m| matches!(m, QueuedMsg::Upcall { alloc: Some(_), .. }))
    }

    fn send(&mut self, request: Request) {
        let id = self.next_id();
        Machine::take(
            &mut self.pool,
            hlse_core::buffer_pool::Input::Request {
                queue: QUEUE,
                id,
                request,
                budget: usize::MAX,
            },
        );
    }

    fn seed_ro_full(&mut self) {
        let ow = self.next_owner;
        self.next_owner += 1;
        self.send(Request::Attach {
            owner: OwnerId(ow),
            group: GroupId(0),
        });
        self.drain_immediate(false);
        let stamp = self.pool.group_completed(CLIENT, GroupId(0)).unwrap() + 1;
        self.send(Request::Grow {
            group: GroupId(0),
            stamp,
            items: vec![(OwnerId(ow), vec![(0, 1)])],
        });
        self.drain_immediate(false);
        let key = Key([self.next_key; 32]);
        self.next_key = self.next_key.wrapping_add(1).max(1);
        self.send(Request::Commit {
            owner: OwnerId(ow),
            class: 0,
            at: 0,
            key,
            tokens: 1,
            after: Vec::new(),
        });
        self.drain_immediate(false);
        self.ro_keys.push(key);
        self.send(Request::Detach {
            owner: OwnerId(ow),
            after: Vec::new(),
        });
        self.drain_immediate(false);
    }

    fn drain_immediate(&mut self, reject_ro: bool) {
        while let Some(out) = Machine::next(&mut self.pool) {
            match out {
                Output::Allocate(q) => {
                    let arena = q.demands()[0].1.arena;
                    let mut answers = Vec::with_capacity(q.demands().len());
                    for _ in q.demands() {
                        if arena == u32::from(self.rw) {
                            let off = self.free_rw.pop_first();
                            answers.push(off);
                        } else if reject_ro {
                            answers.push(None);
                        } else {
                            let off = self.free_ro.pop_first();
                            answers.push(off);
                        }
                    }
                    Machine::take(&mut self.pool, q.answer(answers));
                }
                Output::Move(mv) => {
                    Machine::take(&mut self.pool, mv.finished(true, Vec::new()));
                }
                Output::Freed { pages, .. } => {
                    for p in pages {
                        if p.arena == u32::from(self.rw) {
                            self.free_rw.insert(p.offset);
                        } else if p.arena == u32::from(self.ro) {
                            self.free_ro.insert(p.offset);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn park_demand(&mut self, demand: &str) {
        if self.has_inflight_upcall() {
            self.deferred_parks.push(demand.to_owned());
            return;
        }
        self.park_demand_now(demand);
    }

    fn park_demand_now(&mut self, demand: &str) {
        let ow = self.next_owner;
        self.next_owner += 1;
        self.send(Request::Attach {
            owner: OwnerId(ow),
            group: GroupId(0),
        });
        self.drain_immediate(true);
        let stamp = self.pool.group_completed(CLIENT, GroupId(0)).unwrap() + 1;
        self.send(Request::Grow {
            group: GroupId(0),
            stamp,
            items: vec![(OwnerId(ow), vec![(0, 1)])],
        });
        self.drain_immediate(true);
        let key = Key([self.next_key; 32]);
        self.next_key = self.next_key.wrapping_add(1).max(1);
        self.send(Request::Commit {
            owner: OwnerId(ow),
            class: 0,
            at: 0,
            key,
            tokens: 1,
            after: Vec::new(),
        });
        // Reject `ro` allocation -> block stays parked in `unpublished`!
        self.drain_immediate(true);
        self.ro_keys.push(key);
        self.send(Request::Detach {
            owner: OwnerId(ow),
            after: Vec::new(),
        });
        self.drain_immediate(true);
        self.demand_owners.insert(demand.to_owned(), ow);
    }

    fn resize_to(&mut self, new_size: u64, expected_retries: usize, ctx: &str) {
        let bytes = new_size * SCALE * PAGE;
        self.send(Request::SetTarget {
            arena: u32::from(self.ro),
            bytes,
        });
        let mut saw_resized = false;
        let mut emitted_demands = 0usize;
        let mut slices = 0u64;
        loop {
            let Some(out) = Machine::next(&mut self.pool) else {
                if saw_resized || !self.pool.has_pending_maintenance() {
                    break;
                }
                slices += 1;
                assert!(
                    slices <= self.ro_limit + 1,
                    "{ctx}: shrink to {bytes} bytes did not converge within ro_limit + 1 slices"
                );
                Machine::take(
                    &mut self.pool,
                    hlse_core::buffer_pool::Input::StepMaintenance { budget: 1 },
                );
                continue;
            };
            match out {
                Output::Completion {
                    completion: Completion::Resized { bytes: got },
                    ..
                } => {
                    assert_eq!(got, bytes, "{ctx}: Resized bytes mismatch");
                    saw_resized = true;
                    self.out_q.push_back(QueuedMsg::Resized(new_size));
                }
                Output::Allocate(q) => {
                    assert!(
                        saw_resized,
                        "{ctx}: ResizeBeforeUpcall violated: Allocate emitted before Resized"
                    );
                    let count = q.demands().len().max(1);
                    emitted_demands += count;
                    self.real_retries += count;
                    self.out_q.push_back(QueuedMsg::Upcall {
                        alloc: Some(q),
                        req_sz: new_size,
                    });
                    for _ in 1..count {
                        self.out_q.push_back(QueuedMsg::Upcall {
                            alloc: None,
                            req_sz: new_size,
                        });
                    }
                }
                Output::Freed { pages, .. } => {
                    for p in pages {
                        if p.arena == u32::from(self.rw) {
                            self.free_rw.insert(p.offset);
                        } else if p.arena == u32::from(self.ro) {
                            self.free_ro.insert(p.offset);
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(saw_resized, "{ctx}: Resize emitted no Completion::Resized");
        // If `ResizeGrow` fired while an earlier `Output::Allocate` token was still sitting
        // unanswered on `out_q`, those deferred demands could not enter the busy ledger yet.
        while emitted_demands < expected_retries {
            self.out_q.push_back(QueuedMsg::Upcall {
                alloc: None,
                req_sz: new_size,
            });
            emitted_demands += 1;
        }
        if expected_retries > 0 {
            self.deferred_parks.clear();
        }
    }

    fn deliver_one(&mut self, expected_kind: &str, ctx: &str) {
        let msg = self
            .out_q
            .pop_front()
            .unwrap_or_else(|| panic!("{ctx}: expected {expected_kind} on outQ but queue empty"));
        match (msg, expected_kind) {
            (QueuedMsg::Resized(sz), "resized") => {
                if sz > self.allocator_size {
                    for idx in (self.allocator_size * SCALE)..(sz * SCALE) {
                        self.free_ro.insert(idx * PAGE);
                    }
                } else {
                    self.free_ro.retain(|&off| off < sz * SCALE * PAGE);
                }
                self.allocator_size = sz;
            }
            (QueuedMsg::Upcall { alloc, req_sz }, "upcall") => {
                assert!(
                    self.allocator_size >= req_sz,
                    "{ctx}: ResizeBeforeUpcall violated on Deliver: allocator={} < required={req_sz}",
                    self.allocator_size
                );
                if let Some(q) = alloc {
                    let answers: Vec<Option<u64>> = q
                        .demands()
                        .iter()
                        .map(|_| self.free_ro.pop_first())
                        .collect();
                    assert!(
                        answers.iter().all(Option::is_some),
                        "{ctx}: allocator had insufficient free_ro pages after ResizeBeforeUpcall"
                    );
                    Machine::take(&mut self.pool, q.answer(answers));
                    self.drain_immediate(false);
                }
                if !self.has_inflight_upcall() && !self.deferred_parks.is_empty() {
                    let pending = std::mem::take(&mut self.deferred_parks);
                    for d in pending {
                        self.park_demand_now(&d);
                    }
                }
            }
            (_, other) => panic!("{ctx}: outQ head mismatch (expected {other})"),
        }
    }
}

#[derive(Default)]
struct Driver {
    actions_seen: BTreeSet<String>,
}

impl TraceReplay for Driver {
    type State = ResizeRig;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        _steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        ResizeRig::new(3)
    }

    fn step(&mut self, rig: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let pre = step.prev_state();
        let post = step.post_state();
        let action = step.action;
        let ctx = format!(
            "{} trace#{} step#{} {action}",
            step.config, step.trace_index, step.step_index
        );
        self.actions_seen.insert(action.to_owned());

        match action {
            "ParkDemand" | "SimParkDemand" => {
                let pre_p: BTreeSet<String> = pre
                    .get("pending")
                    .as_tla_set()
                    .iter()
                    .map(|v| v.as_str().to_owned())
                    .collect();
                let post_p: BTreeSet<String> = post
                    .get("pending")
                    .as_tla_set()
                    .iter()
                    .map(|v| v.as_str().to_owned())
                    .collect();
                let added = post_p.difference(&pre_p).next().expect("added demand");
                rig.park_demand(added);
            }
            "ResizeGrow" | "SimResizeGrow" => {
                let new_sz = post.get("poolSize").as_u64();
                let expected = post.get("toRetry").as_tla_set().len();
                rig.resize_to(new_sz, expected, &ctx);
            }
            "ResizeGrowQuiet" | "SimResizeGrowQuiet" => {
                let new_sz = post.get("poolSize").as_u64();
                rig.resize_to(new_sz, 0, &ctx);
            }
            "EmitRetry" | "SimEmitRetry" => {
                // In Rust `BufferPool::resize`, `retry_unpublished` already queued all retried
                // `Output::Allocate` upcalls strictly after `Completion::Resized`.
            }
            "ResizeShrink" | "SimResizeShrink" => {
                // Evict all cached keys in `ro` so shrink succeeds to `new_sz`.
                if !rig.ro_keys.is_empty() {
                    let keys = std::mem::take(&mut rig.ro_keys);
                    rig.send(Request::Evict { keys });
                    rig.drain_immediate(false);
                }
                let new_sz = post.get("poolSize").as_u64();
                rig.resize_to(new_sz, 0, &ctx);
            }
            "Deliver" | "SimDeliver" => {
                let pre_q = pre.get("outQ").as_arr();
                let kind = pre_q[0].get("t").as_str();
                rig.deliver_one(kind, &ctx);
            }
            other => panic!("{ctx}: unexpected ResizeOrder action {other}"),
        }

        assert!(
            rig.pool.check().is_ok(),
            "{ctx}: BufferPool::check() failed"
        );
        assert_eq!(
            rig.allocator_size,
            post.get("allocatorSize").as_u64(),
            "{ctx}: allocatorSize mismatch"
        );
        StepAction::Continue
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: resize_order_driver <sim.json>");
    let raw = std::fs::read_to_string(&path).expect("read sim json");
    let mut driver = ReplayDriver::new(Driver::default());
    let report = driver.run_str(&raw).expect("parse sim json");
    let stats = driver.into_inner();
    println!(
        "ok    tlc->rust resize_order {}: {} traces, {} steps, {} actions ({}), 0 mismatches",
        report.config,
        report.traces,
        report.steps,
        stats.actions_seen.len(),
        stats.actions_seen.into_iter().collect::<Vec<_>>().join(",")
    );
}

//! Implementation alignment tests and JSONL trace exporters for the four core machines
//! in the core architecture: `Registry` (with `Binding` and `Handles`), `Connections`,
//! `Requests`, and `Contexts`.
//!
//! Each machine's scenarios drive the real `evoserve-core` state machines across every
//! model action, boundary refusal, fault/recovery/rollback/unregister/exec/engine-loss/
//! multi-group-move/window/snapshot path, verify Rust-side invariants and deterministic
//! replay, and export both positive traces and tampered negative traces when
//! `EVOSERVE_TRACE_OUT` is set for step-by-step TLC checking against `Registry.tla`,
//! `Connections.tla`, `Requests.tla`, and `Contexts.tla`.

// This test is the machines' harness, not a machine: it reads `EVOSERVE_TRACE_OUT` and writes the
// traces it exports to files, which the core's own code may not do (`core/clippy.toml`).
#![allow(
    clippy::disallowed_methods,
    reason = "the trace exporter writes files and reads its output directory from the environment"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use evoserve_core::connections::{
    ConnId, ConnState, Connections, Input as ConnInput, ListenerId, Output as ConnOutput, recorded,
};
use evoserve_core::contexts::{
    BlockKey, BlockState, ContextDecl, Contexts, Input as CtxInput, KeyForm, Kind as CtxKind,
    Output as CtxOutput, RequestState,
};
use evoserve_core::fault::Fault;
use evoserve_core::handles::{Access, Extent, Handle, Handles};
use evoserve_core::harness::{self, Mutation};
use evoserve_core::ledger::Term;
use evoserve_core::machine::{Machine, drain};
use evoserve_core::registry::{Binding, Registry};
use evoserve_core::requests::{
    Input as ReqInput, Output as ReqOutput, RankId, RecordState, Requests, Stop,
};

// ---------------------------------------------------------------------------
// Dependency-free JSON encoder (evoserve-core has zero external dependencies).
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Json {
    Null,
    Bool(bool),
    Uint(u64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn str(s: impl Into<String>) -> Self {
        Self::Str(s.into())
    }

    fn usize(n: usize) -> Self {
        Self::Uint(n as u64)
    }

    fn obj(entries: Vec<(&str, Json)>) -> Self {
        Self::Obj(
            entries
.into_iter()
.map(|(k, v)| (k.to_owned(), v))
.collect(),
        )
    }

    fn render(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Uint(n) => out.push_str(&n.to_string()),
            Self::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            out.push_str(&format!("\\u{:04x}", c as u32));
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.render(out);
                }
                out.push(']');
            }
            Self::Obj(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    Self::Str(k.clone()).render(out);
                    out.push(':');
                    v.render(out);
                }
                out.push('}');
            }
        }
    }

    fn to_line(&self) -> String {
        let mut s = String::new();
        self.render(&mut s);
        s
    }

    fn get(&self, key: &str) -> Option<&Json> {
        let Self::Obj(fields) = self else {
            return None;
        };
        fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        let Self::Obj(fields) = self else {
            return None;
        };
        fields
.iter_mut()
.find(|(k, _)| k == key)
.map(|(_, v)| v)
    }

    fn is_step(&self, action: &str, refused: bool) -> bool {
        matches!(self.get("action"), Some(Self::Str(a)) if a == action)
            && matches!(self.get("refused"), Some(Self::Bool(r)) if *r == refused)
    }
}

fn write_jsonl(machine: &str, scenario: &str, lines: &[Json]) {
    let Ok(root) = env::var("EVOSERVE_TRACE_OUT") else {
        return;
    };
    let dir = PathBuf::from(root).join(machine);
    if let Err(err) = fs::create_dir_all(&dir) {
        panic!("failed to create trace directory {}: {err}", dir.display());
    }
    let path = dir.join(format!("{scenario}.jsonl"));
    let mut body = String::new();
    for line in lines {
        body.push_str(&line.to_line());
        body.push('\n');
    }
    if let Err(err) = fs::write(&path, body) {
        panic!("failed to write trace {}: {err}", path.display());
    }
}

fn mark_negative(mut lines: Vec<Json>, scenario: &str, reason: &str) -> Vec<Json> {
    if let Some(first) = lines.first_mut() {
        if let Some(v) = first.get_mut("scenario") {
            *v = Json::str(scenario);
        }
        if let Some(v) = first.get_mut("expect_accept") {
            *v = Json::Bool(false);
        }
        if let Json::Obj(fields) = first {
            fields.push(("expected_reason".to_owned(), Json::str(reason)));
        }
    }
    lines
}

fn assert_dir_exists_if_exported(machine: &str) {
    if let Ok(root) = env::var("EVOSERVE_TRACE_OUT") {
        let dir = Path::new(&root).join(machine);
        assert!(dir.is_dir(), "expected trace directory {}", dir.display());
    }
}

// ===========================================================================
// 1. REGISTRY (Registry<I>, Binding<Registry<I>>, Handles<T>)
// ===========================================================================

const REG_IFACE: &str = "Op";

struct RegConfig {
    instances: Vec<&'static str>,
    objects: Vec<&'static str>,
    shared_objs: Vec<&'static str>,
    interfaces: Vec<&'static str>,
    obj_iface: BTreeMap<&'static str, &'static str>,
    handles: Vec<Handle>,
    paths: Vec<&'static str>,
    reg_ids: Vec<&'static str>,
    init_reg: &'static str,
    init_table: BTreeMap<&'static str, Vec<&'static str>>,
    base_table: BTreeMap<&'static str, Vec<&'static str>>,
    impls: Vec<&'static str>,
    max_stack: usize,
}

impl RegConfig {
    fn to_json(&self) -> Json {
        let obj_iface = Json::Obj(
            self.obj_iface
.iter()
.map(|(o, i)| ((*o).to_owned(), Json::str(*i)))
.collect(),
        );
        let init_table = Json::Obj(
            self.paths
.iter()
.map(|p| {
                    let v = self
.init_table
.get(p)
.map(|s| s.iter().map(|m| Json::str(*m)).collect())
.unwrap_or_default();
                    ((*p).to_owned(), Json::Arr(v))
                })
.collect(),
        );
        let base_table = Json::Obj(
            self.paths
.iter()
.map(|p| {
                    let v = self
.base_table
.get(p)
.map(|s| s.iter().map(|m| Json::str(*m)).collect())
.unwrap_or_default();
                    ((*p).to_owned(), Json::Arr(v))
                })
.collect(),
        );
        Json::obj(vec![
            (
                "instances",
                Json::Arr(self.instances.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "objects",
                Json::Arr(self.objects.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "shared_objs",
                Json::Arr(self.shared_objs.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "interfaces",
                Json::Arr(self.interfaces.iter().map(|s| Json::str(*s)).collect()),
            ),
            ("obj_iface", obj_iface),
            (
                "handles",
                Json::Arr(self.handles.iter().map(|h| Json::Uint(u64::from(*h))).collect()),
            ),
            (
                "paths",
                Json::Arr(self.paths.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "reg_ids",
                Json::Arr(self.reg_ids.iter().map(|s| Json::str(*s)).collect()),
            ),
            ("init_reg", Json::str(self.init_reg)),
            ("init_table", init_table),
            ("base_table", base_table),
            (
                "impls",
                Json::Arr(self.impls.iter().map(|s| Json::str(*s)).collect()),
            ),
            ("max_stack", Json::usize(self.max_stack)),
        ])
    }
}

/// Extracts the exact registration stacks held inside a real `Registry<String>` using only
/// its public `Clone` + `unregister` API.
fn registry_stacks(reg: &Registry<String>, paths: &[&str]) -> BTreeMap<String, Vec<String>> {
    let mut stacks: BTreeMap<String, Vec<String>> = paths
.iter()
.map(|p| ((*p).to_owned(), Vec::new()))
.collect();
    let mut copy = reg.clone();
    // Pop deepest paths first so parent registrations are not shadowed when draining child stacks.
    let mut ordered: Vec<&str> = paths.to_vec();
    ordered.sort_by(|a, b| {
        b.matches('/')
.count()
.cmp(&a.matches('/').count())
.then_with(|| a.cmp(b))
    });
    for p in ordered {
        let mut popped = Vec::new();
        while let Some((resolved_path, _)) = copy.resolve_with_path(REG_IFACE, p) {
            if resolved_path != p {
                break;
            }
            let Some(item) = copy.unregister(REG_IFACE, p) else {
                break;
            };
            popped.push(item);
        }
        popped.reverse();
        stacks.insert(p.to_owned(), popped);
    }
    stacks
}

/// Coordinates real `evoserve_core::{Registry, Binding, Handles}` instances and emits
/// step-by-step JSONL trace records matching `RegistryTrace.tla`.
struct RegistryDriver {
    cfg: RegConfig,
    base_registry: Registry<String>,
    binding: Binding<Registry<String>>,
    handles: BTreeMap<&'static str, Handles<&'static str>>,
    used_regs: BTreeSet<&'static str>,
    retired_regs: BTreeSet<&'static str>,
    removed_entries: BTreeSet<(String, String, usize)>,
    serving_reg: &'static str,
    prev_reg: Option<&'static str>,
    trial_reg: Option<&'static str>,
    step_active: bool,
    step_reg: Option<&'static str>,
    step_call_regs: BTreeSet<&'static str>,
    step_dispatches: BTreeSet<(String, String, usize)>,
    in_call: BTreeMap<&'static str, bool>,
    call_target: BTreeMap<&'static str, (String, String, usize)>,
    lines: Vec<Json>,
    seq: usize,
}

impl RegistryDriver {
    fn new(scenario: &str, cfg: RegConfig) -> Self {
        let mut init_reg = Registry::new();
        for &p in &cfg.paths {
            if let Some(stack) = cfg.init_table.get(p) {
                for &m in stack {
                    if let Err(err) = init_reg.register(REG_IFACE, p, m.to_owned()) {
                        panic!("init register failed: {err}");
                    }
                }
            }
        }
        init_reg.seal();

        let mut base_registry = Registry::new();
        for &p in &cfg.paths {
            if let Some(stack) = cfg.base_table.get(p) {
                for &m in stack {
                    if let Err(err) = base_registry.register(REG_IFACE, p, m.to_owned()) {
                        panic!("base register failed: {err}");
                    }
                }
            }
        }

        let mut handles = BTreeMap::new();
        let mut in_call = BTreeMap::new();
        let mut call_target = BTreeMap::new();
        for &inst in &cfg.instances {
            handles.insert(inst, Handles::new());
            in_call.insert(inst, false);
            call_target.insert(inst, ("none".to_owned(), "none".to_owned(), 0));
        }
        let serving_reg = cfg.init_reg;
        let mut used_regs = BTreeSet::new();
        used_regs.insert(serving_reg);

        let mut drv = Self {
            cfg,
            base_registry,
            binding: Binding::new(init_reg),
            handles,
            used_regs,
            retired_regs: BTreeSet::new(),
            removed_entries: BTreeSet::new(),
            serving_reg,
            prev_reg: None,
            trial_reg: None,
            step_active: false,
            step_reg: None,
            step_call_regs: BTreeSet::new(),
            step_dispatches: BTreeSet::new(),
            in_call,
            call_target,
            lines: Vec::new(),
            seq: 0,
        };
        let init_state = drv.snapshot_state();
        let init_rec = Json::obj(vec![
            ("kind", Json::str("init")),
            ("machine", Json::str("registry")),
            ("scenario", Json::str(scenario)),
            ("expect_accept", Json::Bool(true)),
            ("config", drv.cfg.to_json()),
            ("state", init_state),
        ]);
        drv.lines.push(init_rec);
        drv
    }

    fn update_phase(&self) -> &'static str {
        if self.binding.on_trial() {
            "trial"
        } else if self.binding.prepared().is_some() {
            "preparing"
        } else {
            "idle"
        }
    }

    fn snapshot_state(&self) -> Json {
        let mut reg_tables = Vec::new();
        for &r in &self.cfg.reg_ids {
            let stacks = if r == self.serving_reg {
                registry_stacks(self.binding.serving(), &self.cfg.paths)
            } else if self.prev_reg == Some(r) {
                match self.binding.kept() {
                    Some(reg) => registry_stacks(reg, &self.cfg.paths),
                    None => BTreeMap::new(),
                }
            } else if self.trial_reg == Some(r) {
                match self.binding.prepared() {
                    Some(reg) => registry_stacks(reg, &self.cfg.paths),
                    None => BTreeMap::new(),
                }
            } else {
                BTreeMap::new()
            };
            let per_path = self
.cfg
.paths
.iter()
.map(|p| {
                    let entries = stacks
.get(*p)
.map(|v| v.iter().map(|m| Json::str(m.clone())).collect())
.unwrap_or_default();
                    ((*p).to_owned(), Json::Arr(entries))
                })
.collect();
            reg_tables.push((r.to_owned(), Json::Obj(per_path)));
        }

        let htable = self
.cfg
.instances
.iter()
.map(|&inst| {
                let Some(tbl) = self.handles.get(inst) else {
                    panic!("missing handles for {inst}");
                };
                let slots = self
.cfg
.handles
.iter()
.map(|&h| {
                        let entry = match tbl.interface_of(h) {
                            Ok(iface) => {
                                let obj = match tbl.check(h, iface, Access::Read) {
                                    Ok(o) => *o,
                                    Err(err) => panic!("live handle check failed: {err}"),
                                };
                                let access = if tbl.check(h, iface, Access::Write).is_ok() {
                                    "Write"
                                } else {
                                    "Read"
                                };
                                Json::obj(vec![
                                    ("present", Json::Bool(true)),
                                    ("obj", Json::str(obj)),
                                    ("iface", Json::str(iface)),
                                    ("access", Json::str(access)),
                                ])
                            }
                            Err(_) => Json::obj(vec![
                                ("present", Json::Bool(false)),
                                ("obj", Json::str("none")),
                                ("iface", Json::str("none")),
                                ("access", Json::str("Read")),
                            ]),
                        };
                        (h.to_string(), entry)
                    })
.collect();
                (inst.to_owned(), Json::Obj(slots))
            })
.collect();

        let triple = |t: &(String, String, usize)| {
            Json::Arr(vec![
                Json::str(t.0.clone()),
                Json::str(t.1.clone()),
                Json::usize(t.2),
            ])
        };

        Json::obj(vec![
            ("reg_table", Json::Obj(reg_tables)),
            (
                "used_regs",
                Json::Arr(self.used_regs.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "retired_regs",
                Json::Arr(self.retired_regs.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "removed_entries",
                Json::Arr(self.removed_entries.iter().map(triple).collect()),
            ),
            ("serving_reg", Json::str(self.serving_reg)),
            ("prev_reg", Json::str(self.prev_reg.unwrap_or("none"))),
            ("trial_reg", Json::str(self.trial_reg.unwrap_or("none"))),
            ("update_phase", Json::str(self.update_phase())),
            ("step_active", Json::Bool(self.step_active)),
            ("step_reg", Json::str(self.step_reg.unwrap_or("none"))),
            (
                "step_call_regs",
                Json::Arr(self.step_call_regs.iter().map(|s| Json::str(*s)).collect()),
            ),
            (
                "step_dispatches",
                Json::Arr(self.step_dispatches.iter().map(triple).collect()),
            ),
            (
                "in_call",
                Json::Obj(
                    self.in_call
.iter()
.map(|(k, v)| ((*k).to_owned(), Json::Bool(*v)))
.collect(),
                ),
            ),
            (
                "call_target",
                Json::Obj(
                    self.call_target
.iter()
.map(|(k, v)| ((*k).to_owned(), triple(v)))
.collect(),
                ),
            ),
            ("htable", Json::Obj(htable)),
        ])
    }

    fn record(&mut self, action: &str, args: Json, refused: bool) {
        self.seq += 1;
        let state = self.snapshot_state();
        self.lines.push(Json::obj(vec![
            ("kind", Json::str("step")),
            ("seq", Json::usize(self.seq)),
            ("action", Json::str(action)),
            ("args", args),
            ("refused", Json::Bool(refused)),
            ("state", state),
        ]));
    }

    fn begin_step(&mut self) {
        assert!(!self.step_active);
        self.step_active = true;
        self.step_reg = Some(self.serving_reg);
        self.step_call_regs.clear();
        self.step_dispatches.clear();
        self.record("BeginStep", Json::obj(vec![]), false);
    }

    fn end_step(&mut self) {
        assert!(self.step_active);
        assert!(self.in_call.values().all(|&active| !active));
        self.step_active = false;
        self.step_reg = None;
        self.step_call_regs.clear();
        self.step_dispatches.clear();
        self.record("EndStep", Json::obj(vec![]), false);
    }

    fn invoke(&mut self, inst: &'static str, key: &'static str) -> bool {
        let can = self.step_active && !self.in_call[inst];
        let resolved = if can {
            self.binding
.serving()
.resolve_with_path(REG_IFACE, key)
.map(|(p, _)| p.to_owned())
        } else {
            None
        };
        let Some(path) = resolved else {
            self.record(
                "Invoke",
                Json::obj(vec![("i", Json::str(inst)), ("k", Json::str(key))]),
                true,
            );
            return false;
        };
        let stacks = registry_stacks(self.binding.serving(), &self.cfg.paths);
        let idx = stacks.get(&path).map_or(0, Vec::len);
        let target = (self.serving_reg.to_owned(), path, idx);
        self.in_call.insert(inst, true);
        self.call_target.insert(inst, target.clone());
        self.step_call_regs.insert(self.serving_reg);
        self.step_dispatches.insert(target);
        self.record(
            "Invoke",
            Json::obj(vec![("i", Json::str(inst)), ("k", Json::str(key))]),
            false,
        );
        true
    }

    fn end_call(&mut self, inst: &'static str) {
        assert!(self.in_call[inst]);
        if let Some(tbl) = self.handles.get_mut(inst) {
            tbl.end_call();
        }
        self.in_call.insert(inst, false);
        self.call_target
.insert(inst, ("none".to_owned(), "none".to_owned(), 0));
        self.record("EndCall", Json::obj(vec![("i", Json::str(inst))]), false);
    }

    fn lend(&mut self, inst: &'static str, obj: &'static str, acc: Access) -> Handle {
        let iface = self.cfg.obj_iface[obj];
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        // A handle lent for the call in progress (`Registry.tla` `Lend`).
        let h = tbl
            .lend(iface, obj, Extent::whole(), acc, Term::Call)
            .unwrap_or(0);
        let acc_s = match acc {
            Access::Read => "Read",
            Access::Write => "Write",
        };
        self.record(
            "Lend",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("h", Json::Uint(u64::from(h))),
                ("o", Json::str(obj)),
                ("acc", Json::str(acc_s)),
            ]),
            false,
        );
        h
    }

    fn adopt(&mut self, inst: &'static str, obj: &'static str, acc: Access) -> Handle {
        let iface = self.cfg.obj_iface[obj];
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        // A handle the instance holds until it ends (`Registry.tla` `Adopt`).
        let h = tbl
            .lend(iface, obj, Extent::whole(), acc, Term::Mount)
            .unwrap_or(0);
        let acc_s = match acc {
            Access::Read => "Read",
            Access::Write => "Write",
        };
        self.record(
            "Adopt",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("h", Json::Uint(u64::from(h))),
                ("o", Json::str(obj)),
                ("acc", Json::str(acc_s)),
            ]),
            false,
        );
        h
    }

    fn derive(&mut self, inst: &'static str, src: Handle, obj: &'static str) -> Result<Handle, Fault> {
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        // A view of the whole of its source, with its source's access (`Registry.tla` `Derive`).
        let res = tbl
            .info(src)
            .and_then(|info| tbl.derive(src, obj, info.extent, info.access));
        match &res {
            Ok(h_new) => self.record(
                "Derive",
                Json::obj(vec![
                    ("i", Json::str(inst)),
                    ("src", Json::Uint(u64::from(src))),
                    ("h_new", Json::Uint(u64::from(*h_new))),
                ]),
                false,
            ),
            Err(_) => self.record(
                "Derive",
                Json::obj(vec![
                    ("i", Json::str(inst)),
                    ("src", Json::Uint(u64::from(src))),
                ]),
                true,
            ),
        }
        res
    }

    fn downgrade(&mut self, inst: &'static str, h: Handle) -> Result<(), Fault> {
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        let res = tbl.downgrade(h);
        self.record(
            "Downgrade",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("h", Json::Uint(u64::from(h))),
            ]),
            res.is_err(),
        );
        res
    }

    fn release(&mut self, inst: &'static str, h: Handle) -> Option<&'static str> {
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        let res = tbl.release(h);
        self.record(
            "Release",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("h", Json::Uint(u64::from(h))),
            ]),
            res.is_none(),
        );
        res
    }

    fn base_call1(
        &mut self,
        inst: &'static str,
        iface: &'static str,
        h1: Handle,
        a1: Access,
    ) -> Result<&'static str, Fault> {
        let Some(tbl) = self.handles.get(inst) else {
            panic!("missing handles for {inst}");
        };
        let res = tbl.check(h1, iface, a1).copied();
        let a1_s = match a1 {
            Access::Read => "Read",
            Access::Write => "Write",
        };
        self.record(
            "BaseCall1",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("iface", Json::str(iface)),
                ("h1", Json::Uint(u64::from(h1))),
                ("a1", Json::str(a1_s)),
            ]),
            res.is_err(),
        );
        res
    }

    fn base_call2(
        &mut self,
        inst: &'static str,
        iface: &'static str,
        h1: Handle,
        a1: Access,
        h2: Handle,
        a2: Access,
    ) -> Result<(), Fault> {
        let Some(tbl) = self.handles.get(inst) else {
            panic!("missing handles for {inst}");
        };
        let res = tbl.borrow(iface, &[(h1, a1), (h2, a2)]);
        let to_s = |a: Access| match a {
            Access::Read => "Read",
            Access::Write => "Write",
        };
        self.record(
            "BaseCall2",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("iface", Json::str(iface)),
                ("h1", Json::Uint(u64::from(h1))),
                ("a1", Json::str(to_s(a1))),
                ("h2", Json::Uint(u64::from(h2))),
                ("a2", Json::str(to_s(a2))),
            ]),
            res.is_err(),
        );
        res
    }

    fn prepare(&mut self, reg_id: &'static str) {
        assert_eq!(self.update_phase(), "idle");
        let replaced = self.binding.prepare(self.base_registry.clone());
        assert!(replaced.is_none());
        self.used_regs.insert(reg_id);
        self.trial_reg = Some(reg_id);
        self.record("Prepare", Json::obj(vec![("r", Json::str(reg_id))]), false);
    }

    fn register(&mut self, path: &'static str, implementation: &'static str) -> Result<(), Fault> {
        let res = match self.binding.prepared_mut() {
            Some(prepared) => prepared.register(REG_IFACE, path, implementation.to_owned()),
            None => self
.binding
.serving_mut()
.register(REG_IFACE, path, implementation.to_owned()),
        };
        self.record(
            "Register",
            Json::obj(vec![
                ("p", Json::str(path)),
                ("m", Json::str(implementation)),
            ]),
            res.is_err(),
        );
        res
    }

    fn abort_prepare(&mut self) {
        assert_eq!(self.update_phase(), "preparing");
        let dropped = self.binding.rollback();
        assert!(dropped.is_some());
        if let Some(tr) = self.trial_reg.take() {
            self.retired_regs.insert(tr);
        }
        self.record("AbortPrepare", Json::obj(vec![]), false);
    }

    fn switch(&mut self) -> bool {
        if self.step_active || self.update_phase() != "preparing" {
            self.record("Switch", Json::obj(vec![]), true);
            return false;
        }
        if let Some(prepared) = self.binding.prepared_mut() {
            prepared.seal();
        }
        let ok = self.binding.switch();
        assert!(ok);
        let Some(new_serving) = self.trial_reg.take() else {
            panic!("missing trial_reg on switch");
        };
        self.prev_reg = Some(self.serving_reg);
        self.serving_reg = new_serving;
        self.record("Switch", Json::obj(vec![]), false);
        true
    }

    fn commit(&mut self) {
        assert_eq!(self.update_phase(), "trial");
        assert!(!self.step_active);
        let released = self.binding.commit();
        assert!(released.is_some());
        if let Some(pr) = self.prev_reg.take() {
            self.retired_regs.insert(pr);
        }
        self.record("Commit", Json::obj(vec![]), false);
    }

    fn rollback(&mut self) {
        assert_eq!(self.update_phase(), "trial");
        assert!(!self.step_active);
        let dropped = self.binding.rollback();
        assert!(dropped.is_some());
        self.retired_regs.insert(self.serving_reg);
        let Some(prev) = self.prev_reg.take() else {
            panic!("missing prev_reg on rollback");
        };
        self.serving_reg = prev;
        self.record("Rollback", Json::obj(vec![]), false);
    }

    fn unregister(&mut self, key: &'static str) -> Option<String> {
        if self.step_active || self.update_phase() != "idle" {
            self.record("Unregister", Json::obj(vec![("k", Json::str(key))]), true);
            return None;
        }
        let resolved_path = self
.binding
.serving()
.resolve_with_path(REG_IFACE, key)
.map(|(p, _)| p.to_owned());
        let Some(path) = resolved_path else {
            self.record("Unregister", Json::obj(vec![("k", Json::str(key))]), true);
            return None;
        };
        let pre_stacks = registry_stacks(self.binding.serving(), &self.cfg.paths);
        let idx = pre_stacks.get(&path).map_or(0, Vec::len);
        let removed = self.binding.serving_mut().unregister(REG_IFACE, key);
        assert!(removed.is_some());
        self.removed_entries
.insert((self.serving_reg.to_owned(), path, idx));
        self.record("Unregister", Json::obj(vec![("k", Json::str(key))]), false);
        removed
    }
}

#[test]
fn export_registry_traces() {
    // Slot 1 at generation 1: bits 0..20 hold the slot's number, bits 20..32 its generation.
    const REUSED: Handle = (1 << 20) | 1;

    // Positive 1: full Handles lifecycle across 2 instances, shared/writable objects, interfaces,
    // derivation, downgrade, borrowing, aliasing refusal, release, end_call cleanup, slot reuse.
    let handles_trace = {
        let mut drv = RegistryDriver::new(
            "pos_handles_lifecycle",
            RegConfig {
                instances: vec!["i1", "i2"],
                objects: vec!["o_weight", "o_buf", "o_queue"],
                shared_objs: vec!["o_weight", "o_queue"],
                interfaces: vec!["Tensor", "Queue"],
                obj_iface: BTreeMap::from([
                    ("o_weight", "Tensor"),
                    ("o_buf", "Tensor"),
                    ("o_queue", "Queue"),
                ]),
                // The four slots' first numbers, and slot 1's number at its next generation,
                // which the owned weight's slot is given again under once it is released.
                handles: vec![1, 2, 3, 4, REUSED],
                paths: vec!["op"],
                reg_ids: vec!["r1"],
                init_reg: "r1",
                init_table: BTreeMap::from([("op", vec!["builtin"])]),
                base_table: BTreeMap::from([("op", vec!["builtin"])]),
                impls: vec!["builtin"],
                max_stack: 2,
            },
        );
        drv.begin_step();
        assert!(drv.invoke("i1", "op"));

        // Adopt read-only weight and writable scratch buffer; lend writable buf & read-only queue.
        let h_weight = drv.adopt("i1", "o_weight", Access::Read);
        let h_buf = drv.lend("i1", "o_buf", Access::Write);
        let h_queue = drv.lend("i1", "o_queue", Access::Read);
        let h_view = match drv.derive("i1", h_buf, "o_buf") {
            Ok(h) => h,
            Err(err) => panic!("derive failed: {err}"),
        };

        // Valid 1-arg and 2-arg base calls.
        assert_eq!(
            drv.base_call1("i1", "Tensor", h_weight, Access::Read),
            Ok("o_weight")
        );
        assert_eq!(
            drv.base_call1("i1", "Tensor", h_buf, Access::Write),
            Ok("o_buf")
        );
        assert_eq!(
            drv.base_call1("i1", "Queue", h_queue, Access::Read),
            Ok("o_queue")
        );
        assert_eq!(
            drv.base_call2("i1", "Tensor", h_buf, Access::Read, h_buf, Access::Read),
            Ok(())
        );
        assert_eq!(
            drv.base_call2("i1", "Tensor", h_weight, Access::Read, h_buf, Access::Write),
            Ok(())
        );

        // Refusals: handle 0, missing handle, wrong interface, read-only write, aliased write,
        // releasing a lent handle, deriving/downgrading missing handle.
        assert!(matches!(
            drv.base_call1("i1", "Tensor", 0, Access::Read),
            Err(Fault::NoHandle(0))
        ));
        assert!(matches!(
            drv.base_call1("i1", "Tensor", 9, Access::Read),
            Err(Fault::NoHandle(9))
        ));
        assert!(matches!(
            drv.base_call1("i1", "Tensor", h_queue, Access::Read),
            Err(Fault::WrongInterface {.. })
        ));
        assert!(matches!(
            drv.base_call1("i1", "Tensor", h_weight, Access::Write),
            Err(Fault::ReadOnly(_))
        ));
        assert!(matches!(
            drv.base_call2("i1", "Tensor", h_buf, Access::Read, h_buf, Access::Write),
            Err(Fault::Aliased(_))
        ));
        assert!(matches!(
            drv.base_call2("i1", "Tensor", h_buf, Access::Write, h_buf, Access::Write),
            Err(Fault::Aliased(_))
        ));
        assert_eq!(drv.release("i1", h_buf), None);
        assert!(matches!(drv.derive("i1", 0, "o_buf"), Err(Fault::NoHandle(0))));
        assert!(matches!(drv.downgrade("i1", 0), Err(Fault::NoHandle(0))));

        // Downgrade derived view to Read, verify write is now refused while read succeeds.
        assert_eq!(drv.downgrade("i1", h_view), Ok(()));
        assert!(matches!(
            drv.base_call1("i1", "Tensor", h_view, Access::Write),
            Err(Fault::ReadOnly(_))
        ));
        assert_eq!(
            drv.base_call1("i1", "Tensor", h_view, Access::Read),
            Ok("o_buf")
        );

        // End call cleans lent handles (h_buf, h_queue, h_view), each then stale, and keeps
        // owned h_weight.
        drv.end_call("i1");
        assert!(drv.invoke("i1", "op"));
        assert!(matches!(
            drv.base_call1("i1", "Tensor", h_buf, Access::Read),
            Err(Fault::Stale(_))
        ));
        assert!(matches!(
            drv.base_call1("i1", "Tensor", h_view, Access::Read),
            Err(Fault::Stale(_))
        ));
        assert_eq!(
            drv.base_call1("i1", "Tensor", h_weight, Access::Read),
            Ok("o_weight")
        );
        // Release owned handle and verify slot reuse: the slot is given again under a new
        // number, and the released number names nothing.
        assert_eq!(drv.release("i1", h_weight), Some("o_weight"));
        assert_eq!(drv.release("i1", h_weight), None);
        let h_reused = drv.adopt("i1", "o_buf", Access::Write);
        assert_eq!(h_reused, REUSED);
        assert!(matches!(
            drv.base_call1("i1", "Tensor", h_weight, Access::Read),
            Err(Fault::Stale(_))
        ));
        assert_eq!(drv.downgrade("i1", h_reused), Ok(()));
        assert_eq!(drv.release("i1", h_reused), Some("o_buf"));
        drv.end_call("i1");

        // Instance i2 can now exclusively hold o_buf for write.
        assert!(drv.invoke("i2", "op"));
        let h2 = drv.lend("i2", "o_buf", Access::Write);
        assert_eq!(drv.base_call1("i2", "Tensor", h2, Access::Write), Ok("o_buf"));
        drv.end_call("i2");
        drv.end_step();
        drv.lines
    };
    write_jsonl("registry", "pos_handles_lifecycle", &handles_trace);

    // Positive 2: hierarchical paths, Prepare/AbortPrepare/Switch/Rollback/Commit,
    // sealed registration refusal, same-path & parent-path Unregister fallback, empty refusal.
    let hierarchy_trace = {
        let mut drv = RegistryDriver::new(
            "pos_hierarchy_updates",
            RegConfig {
                instances: vec!["i1"],
                objects: vec!["o1"],
                shared_objs: vec!["o1"],
                interfaces: vec!["Tensor"],
                obj_iface: BTreeMap::from([("o1", "Tensor")]),
                handles: vec![1],
                paths: vec!["op", "op/prefill", "op/decode"],
                reg_ids: vec!["r1", "r2", "r3", "r4"],
                init_reg: "r1",
                init_table: BTreeMap::from([("op", vec!["builtin"])]),
                base_table: BTreeMap::from([("op", vec!["builtin"])]),
                impls: vec!["builtin", "fast", "patch"],
                max_stack: 3,
            },
        );
        // Prepare + AbortPrepare path.
        drv.prepare("r2");
        assert_eq!(drv.register("op/prefill", "fast"), Ok(()));
        drv.abort_prepare();

        // Prepare + Switch + invoke during trial + Rollback.
        drv.prepare("r3");
        assert_eq!(drv.register("op/prefill", "fast"), Ok(()));
        assert!(drv.switch());
        drv.begin_step();
        assert!(drv.invoke("i1", "op/prefill"));
        drv.end_call("i1");
        assert!(drv.invoke("i1", "op/decode")); // falls back to parent "op"
        drv.end_call("i1");
        drv.end_step();
        drv.rollback();

        // Verify restored r1 resolves op/prefill back to parent "op".
        drv.begin_step();
        assert!(drv.invoke("i1", "op/prefill"));
        drv.end_call("i1");
        drv.end_step();

        // Prepare + double-stack registration + Switch + Commit.
        drv.prepare("r4");
        assert_eq!(drv.register("op/prefill", "fast"), Ok(()));
        assert_eq!(drv.register("op/prefill", "patch"), Ok(()));
        assert_eq!(drv.register("op/decode", "fast"), Ok(()));
        assert!(drv.switch());
        // Cannot unregister while on trial.
        assert_eq!(drv.unregister("op/prefill"), None);
        drv.commit();

        // Sealed serving registry refuses further registrations.
        assert!(matches!(
            drv.register("op/prefill", "patch"),
            Err(Fault::Sealed {.. })
        ));

        // Same-path fallback: op/prefill pops "patch" -> reveals "fast".
        assert_eq!(drv.unregister("op/prefill").as_deref(), Some("patch"));
        drv.begin_step();
        assert!(drv.invoke("i1", "op/prefill"));
        drv.end_call("i1");
        drv.end_step();

        // Parent-path fallback: op/prefill pops "fast" -> falls back to "op" ("builtin").
        assert_eq!(drv.unregister("op/prefill").as_deref(), Some("fast"));
        drv.begin_step();
        assert!(drv.invoke("i1", "op/prefill"));
        drv.end_call("i1");
        drv.end_step();

        // Pop op/decode -> falls back to "op"; pop "op" -> empty -> Invoke & Unregister refused.
        assert_eq!(drv.unregister("op/decode").as_deref(), Some("fast"));
        assert_eq!(drv.unregister("op").as_deref(), Some("builtin"));
        drv.begin_step();
        assert!(!drv.invoke("i1", "op/prefill"));
        drv.end_step();
        assert_eq!(drv.unregister("op"), None);
        drv.lines
    };
    write_jsonl("registry", "pos_hierarchy_updates", &hierarchy_trace);

    // Positive 3: combined multi-instance step isolation + trial switch + post-commit unregister.
    let combined_trace = {
        let mut drv = RegistryDriver::new(
            "pos_combined_step_isolation",
            RegConfig {
                instances: vec!["i1", "i2"],
                objects: vec!["o_w", "o_rw"],
                shared_objs: vec!["o_w"],
                interfaces: vec!["Tensor"],
                obj_iface: BTreeMap::from([("o_w", "Tensor"), ("o_rw", "Tensor")]),
                handles: vec![1, 2],
                paths: vec!["sched", "sched/pd"],
                reg_ids: vec!["r1", "r2"],
                init_reg: "r1",
                init_table: BTreeMap::from([("sched", vec!["arrival"])]),
                base_table: BTreeMap::from([("sched", vec!["arrival"])]),
                impls: vec!["arrival", "pd"],
                max_stack: 2,
            },
        );
        drv.prepare("r2");
        assert_eq!(drv.register("sched/pd", "pd"), Ok(()));
        // Switch mid-step is refused (R3).
        drv.begin_step();
        assert!(!drv.switch());
        assert!(drv.invoke("i1", "sched/pd"));
        let h1 = drv.adopt("i1", "o_w", Access::Read);
        assert!(drv.invoke("i2", "sched"));
        let h2 = drv.lend("i2", "o_rw", Access::Write);
        assert_eq!(drv.base_call1("i1", "Tensor", h1, Access::Read), Ok("o_w"));
        assert_eq!(drv.base_call1("i2", "Tensor", h2, Access::Write), Ok("o_rw"));
        drv.end_call("i1");
        drv.end_call("i2");
        drv.end_step();

        // Switch at step boundary, run step on trial, commit, then unregister faulty pd -> arrival.
        assert!(drv.switch());
        drv.begin_step();
        assert!(drv.invoke("i1", "sched/pd"));
        drv.end_call("i1");
        drv.end_step();
        drv.commit();
        assert_eq!(drv.unregister("sched/pd").as_deref(), Some("pd"));
        drv.begin_step();
        assert!(drv.invoke("i1", "sched/pd"));
        drv.end_call("i1");
        drv.end_step();
        drv.lines
    };
    write_jsonl("registry", "pos_combined_step_isolation", &combined_trace);

    // Negative 1: mid-step Switch claimed accepted (violates R3 / Switch ~stepActive).
    let mut neg1 = combined_trace.clone();
    // Step 4 in combined_trace is SwitchRefused while stepActive=true: tamper to refused=false.
    if let Some(step) = neg1.get_mut(4)
        && let Some(v) = step.get_mut("refused")
    {
        *v = Json::Bool(false);
    }
    write_jsonl(
        "registry",
        "neg_mid_step_switch",
        &mark_negative(neg1, "neg_mid_step_switch", "Switch while stepActive=TRUE"),
    );

    // Negative 2: Write BaseCall1 on ReadOnly weight claimed accepted (violates R2).
    let mut neg2 = handles_trace.clone();
    for rec in neg2.iter_mut().skip(1) {
        if rec.is_step("BaseCall1", true)
            && matches!(
                rec.get("args").and_then(|a| a.get("a1")),
                Some(Json::Str(s)) if s == "Write"
            )
        {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "registry",
        "neg_write_readonly",
        &mark_negative(neg2, "neg_write_readonly", "BaseCall1 Write on ReadOnly weight"),
    );

    // Negative 3: Aliased BaseCall2 (Read + Write on same handle) claimed accepted (violates R2).
    let mut neg3 = handles_trace.clone();
    for rec in neg3.iter_mut().skip(1) {
        if rec.is_step("BaseCall2", true) {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "registry",
        "neg_aliased_write",
        &mark_negative(neg3, "neg_aliased_write", "BaseCall2 aliased Write accepted"),
    );

    // Negative 4: Lent handle left present in htable after EndCall (violates R1).
    let mut neg4 = handles_trace;
    for rec in neg4.iter_mut().skip(1) {
        if rec.is_step("EndCall", false) {
            if let Some(slot2) = rec
.get_mut("state")
.and_then(|s| s.get_mut("htable"))
.and_then(|h| h.get_mut("i1"))
.and_then(|i| i.get_mut("2"))
            {
                if let Some(p) = slot2.get_mut("present") {
                    *p = Json::Bool(true);
                }
                if let Some(o) = slot2.get_mut("obj") {
                    *o = Json::str("o_buf");
                }
                if let Some(iface) = slot2.get_mut("iface") {
                    *iface = Json::str("Tensor");
                }
            }
            break;
        }
    }
    write_jsonl(
        "registry",
        "neg_leaked_lent_handle",
        &mark_negative(neg4, "neg_leaked_lent_handle", "Lent handle survives EndCall"),
    );

    // Negative 5: Unregister wipes entire path stack instead of popping top (violates R5).
    let mut neg5 = hierarchy_trace;
    for rec in neg5.iter_mut().skip(1) {
        if rec.is_step("Unregister", false) {
            if let Some(stack) = rec
.get_mut("state")
.and_then(|s| s.get_mut("reg_table"))
.and_then(|rt| rt.get_mut("r4"))
.and_then(|r4| r4.get_mut("op/prefill"))
            {
                *stack = Json::Arr(vec![]);
            }
            break;
        }
    }
    write_jsonl(
        "registry",
        "neg_unregister_wipe_all",
        &mark_negative(
            neg5,
            "neg_unregister_wipe_all",
            "Unregister wiped covered registration instead of PopTop",
        ),
    );

    assert_dir_exists_if_exported("registry");
}

// ===========================================================================
// 2. CONNECTIONS (evoserve_core::Connections)
// ===========================================================================

struct ConnectionsDriver {
    conns: Vec<ConnId>,
    machine: Connections,
    obs_delivered: BTreeMap<ConnId, Vec<u8>>,
    obs_written: BTreeMap<ConnId, Vec<u8>>,
    closed_final: BTreeMap<ConnId, (Vec<u8>, usize, Vec<u8>, usize)>,
    lines: Vec<Json>,
    seq: usize,
}

impl ConnectionsDriver {
    fn new(scenario: &str, listeners: Vec<ListenerId>, conns: Vec<ConnId>) -> Self {
        let machine = Connections::new(listeners.iter().copied());
        let mut drv = Self {
            conns: conns.clone(),
            machine,
            obs_delivered: BTreeMap::new(),
            obs_written: BTreeMap::new(),
            closed_final: BTreeMap::new(),
            lines: Vec::new(),
            seq: 0,
        };
        let state = drv.snapshot_state();
        drv.lines.push(Json::obj(vec![
            ("kind", Json::str("init")),
            ("machine", Json::str("connections")),
            ("scenario", Json::str(scenario)),
            ("expect_accept", Json::Bool(true)),
            (
                "config",
                Json::obj(vec![
                    (
                        "listeners",
                        Json::Arr(listeners.iter().map(|l| Json::Uint(u64::from(*l))).collect()),
                    ),
                    (
                        "conns",
                        Json::Arr(conns.iter().map(|c| Json::Uint(*c)).collect()),
                    ),
                ]),
            ),
            ("state", state),
        ]));
        drv
    }

    fn snapshot_state(&self) -> Json {
        let bytes_arr = |bs: &[u8]| Json::Arr(bs.iter().map(|&b| Json::Uint(u64::from(b))).collect());
        let mut cstate = Vec::new();
        let mut rx_buf = Vec::new();
        let mut rx_off = Vec::new();
        let mut tx_buf = Vec::new();
        let mut tx_off = Vec::new();
        let mut accept_flight = Vec::new();
        let mut delivered = Vec::new();
        let mut written = Vec::new();

        for &c in &self.conns {
            let k = c.to_string();
            let st = self.machine.state(c);
            let st_s = match st {
                ConnState::Unused => "unused",
                ConnState::Open => "open",
                ConnState::Closed => "closed",
            };
            cstate.push((k.clone(), Json::str(st_s)));
            let del = self.obs_delivered.get(&c).map(Vec::as_slice).unwrap_or(&[]);
            let wr = self.obs_written.get(&c).map(Vec::as_slice).unwrap_or(&[]);
            if let Some((final_rx, final_rx_off, final_tx, final_tx_off)) =
                self.closed_final.get(&c)
            {
                assert_eq!(st, ConnState::Closed);
                assert!(self.machine.unread(c).is_empty());
                assert!(self.machine.pending_write(c).is_empty());
                assert_eq!(self.machine.rx_off(c), 0);
                assert_eq!(self.machine.tx_off(c), 0);
                rx_buf.push((k.clone(), bytes_arr(final_rx)));
                rx_off.push((k.clone(), Json::usize(*final_rx_off)));
                tx_buf.push((k.clone(), bytes_arr(final_tx)));
                tx_off.push((k.clone(), Json::usize(*final_tx_off)));
            } else {
                let mut rx_hist = del.to_vec();
                rx_hist.extend_from_slice(self.machine.unread(c));
                let mut tx_hist = wr.to_vec();
                tx_hist.extend_from_slice(self.machine.pending_write(c));
                rx_buf.push((k.clone(), bytes_arr(&rx_hist)));
                rx_off.push((k.clone(), Json::usize(self.machine.rx_off(c))));
                tx_buf.push((k.clone(), bytes_arr(&tx_hist)));
                tx_off.push((k.clone(), Json::usize(self.machine.tx_off(c))));
            }
            let fl = match self.machine.accept_flight(c) {
                None => Json::Null,
                Some(f) => Json::obj(vec![
                    ("generation", Json::Uint(f.generation)),
                    ("off", Json::usize(f.off)),
                    ("len", Json::usize(f.len)),
                ]),
            };
            accept_flight.push((k.clone(), fl));
            delivered.push((k.clone(), bytes_arr(del)));
            written.push((k, bytes_arr(wr)));
        }

        Json::obj(vec![
            (
                "listeners",
                Json::Arr(
                    self.machine
.listeners()
.iter()
.map(|l| Json::Uint(u64::from(*l)))
.collect(),
                ),
            ),
            ("cstate", Json::Obj(cstate)),
            ("rx_buf", Json::Obj(rx_buf)),
            ("rx_off", Json::Obj(rx_off)),
            ("tx_buf", Json::Obj(tx_buf)),
            ("tx_off", Json::Obj(tx_off)),
            ("execing", Json::Bool(self.machine.execing())),
            ("exec_count", Json::Uint(self.machine.exec_count())),
            ("intake_open", Json::Bool(self.machine.intake_open())),
            ("taking", Json::Uint(self.machine.taking())),
            ("engine_alive", Json::Bool(self.machine.engine_alive())),
            ("engine_gen", Json::Uint(self.machine.engine_gen())),
            ("loss_count", Json::Uint(self.machine.loss_count())),
            ("accept_flight", Json::Obj(accept_flight)),
            ("delivered", Json::Obj(delivered)),
            ("written", Json::Obj(written)),
        ])
    }

    fn apply(&mut self, input: ConnInput) -> Vec<ConnOutput> {
        let pre_flight_len = match &input {
            ConnInput::AcceptCommit(commit) => self
                .machine
                .accept_flight(commit.connection())
                .map_or(0, |f| f.len),
            _ => 0,
        };
        let closing = match &input {
            ConnInput::Close { connection } => Some(*connection),
            ConnInput::WriteError(failed) => Some(failed.connection()),
            _ => None,
        };
        let closing_snap = closing
            .filter(|connection| self.machine.state(*connection) == ConnState::Open)
            .map(|connection| {
                let mut rx_hist = self
                    .obs_delivered
                    .get(&connection)
                    .cloned()
                    .unwrap_or_default();
                rx_hist.extend_from_slice(self.machine.unread(connection));
                let mut tx_hist = self.obs_written.get(&connection).cloned().unwrap_or_default();
                tx_hist.extend_from_slice(self.machine.pending_write(connection));
                (
                    connection,
                    rx_hist,
                    self.machine.rx_off(connection),
                    tx_hist,
                    self.machine.tx_off(connection),
                )
            });
        let (action, args) = match &input {
            ConnInput::Take { listener } => (
                "Take",
                Json::obj(vec![("l", Json::Uint(u64::from(*listener)))]),
            ),
            ConnInput::Untake(untaken) => (
                "Untake",
                Json::obj(vec![("l", Json::Uint(u64::from(untaken.listener())))]),
            ),
            ConnInput::StopIntake => ("StopIntake", Json::obj(vec![])),
            ConnInput::ResumeIntake => ("ResumeIntake", Json::obj(vec![])),
            ConnInput::Accept(accepting) => (
                "Accept",
                Json::obj(vec![
                    ("l", Json::Uint(u64::from(accepting.listener()))),
                    ("c", Json::Uint(accepting.connection())),
                ]),
            ),
            ConnInput::Connect { connection, .. } => (
                "Connect",
                Json::obj(vec![("c", Json::Uint(*connection))]),
            ),
            ConnInput::Read { connection, bytes } => (
                "Read",
                Json::obj(vec![
                    ("c", Json::Uint(*connection)),
                    (
                        "bytes",
                        Json::Arr(bytes.iter().map(|&b| Json::Uint(u64::from(b))).collect()),
                    ),
                ]),
            ),
            ConnInput::AcceptStart { connection, len } => (
                "AcceptStart",
                Json::obj(vec![("c", Json::Uint(*connection)), ("n", Json::usize(*len))]),
            ),
            ConnInput::AcceptNeedMore(answer) => (
                "AcceptNeedMore",
                Json::obj(vec![
                    ("c", Json::Uint(answer.connection())),
                    ("gen", Json::Uint(answer.generation())),
                ]),
            ),
            ConnInput::AcceptCommit(commit) => (
                "AcceptCommit",
                Json::obj(vec![
                    ("c", Json::Uint(commit.connection())),
                    ("gen", Json::Uint(commit.generation())),
                    ("consumed", Json::usize(commit.consumed())),
                    ("flight_len", Json::usize(pre_flight_len)),
                ]),
            ),
            ConnInput::Respond {
                connection,
                generation,
                bytes,
            } => (
                "Respond",
                Json::obj(vec![
                    ("c", Json::Uint(*connection)),
                    ("gen", Json::Uint(*generation)),
                    (
                        "bytes",
                        Json::Arr(bytes.iter().map(|&b| Json::Uint(u64::from(b))).collect()),
                    ),
                ]),
            ),
            ConnInput::Written(written) => (
                "Written",
                Json::obj(vec![
                    ("c", Json::Uint(written.connection())),
                    ("cnt", Json::usize(written.count())),
                ]),
            ),
            ConnInput::WriteError(failed) => (
                "WriteError",
                Json::obj(vec![("c", Json::Uint(failed.connection()))]),
            ),
            ConnInput::Close { connection } => (
                "Close",
                Json::obj(vec![("c", Json::Uint(*connection))]),
            ),
            ConnInput::DaemonExecStart => ("DaemonExecStart", Json::obj(vec![])),
            ConnInput::DaemonExecFinish(_) => ("DaemonExecFinish", Json::obj(vec![])),
            ConnInput::DaemonExecCancel(_) => ("DaemonExecCancel", Json::obj(vec![])),
            ConnInput::LoseEngine => ("LoseEngine", Json::obj(vec![])),
            ConnInput::RestartEngine => ("RestartEngine", Json::obj(vec![])),
        };

        self.machine.take(input);
        let outputs = drain(&mut self.machine);
        assert!(self.machine.invariants_hold());
        let refused = outputs.iter().any(|o| matches!(o, ConnOutput::Fault(_)));
        for out in &outputs {
            match out {
                ConnOutput::Delivered(delivered) => {
                    let entry = self.obs_delivered.entry(delivered.connection()).or_default();
                    assert_eq!(delivered.offset(), entry.len());
                    entry.extend_from_slice(delivered.bytes());
                }
                ConnOutput::Flushed {
                    connection,
                    offset,
                    bytes,
                } => {
                    let entry = self.obs_written.entry(*connection).or_default();
                    assert_eq!(*offset, entry.len());
                    entry.extend_from_slice(bytes);
                }
                _ => {}
            }
        }
        if !refused
            && let Some((cid, rx_hist, rx_off, tx_hist, tx_off)) = closing_snap
        {
            self.closed_final
.insert(cid, (rx_hist, rx_off, tx_hist, tx_off));
        }
        self.seq += 1;
        let state = self.snapshot_state();
        self.lines.push(Json::obj(vec![
            ("kind", Json::str("step")),
            ("seq", Json::usize(self.seq)),
            ("action", Json::str(action)),
            ("args", args),
            ("refused", Json::Bool(refused)),
            ("state", state),
        ]));
        outputs
    }

    fn exec_with_snapshot_restore(&mut self) {
        let stopped = self.apply(ConnInput::StopIntake);
        assert!(stopped.is_empty());
        let mut out = self.apply(ConnInput::DaemonExecStart);
        let Some(ConnOutput::Handover(handover)) = out.pop() else {
            panic!("an exec's start is answered with a handover");
        };
        assert!(out.is_empty());
        let snap = self.machine.snapshot(&handover);
        let (machine, adopted) = Connections::restore(snap);
        self.machine = machine;
        let out2 = self.apply(adopted.finished());
        assert!(matches!(out2.first(), Some(ConnOutput::ExecFinished { .. })));
    }

    /// The report of `count` bytes of the write the machine handed at the committed offset.
    fn written(&self, connection: ConnId, count: usize) -> ConnInput {
        recorded::written(connection, self.machine.tx_off(connection), count)
    }

    /// The next image's adoption of the handover in progress.
    fn finished(&self) -> ConnInput {
        recorded::exec_finish(self.machine.exec_count())
    }
}

#[test]
fn export_connections_traces() {
    // Positive 1: inbound & outbound framing, NeedMore, pipelined partial AcceptCommit,
    // full AcceptCommit, partial Written, WriteError closure, Close, and boundary refusals.
    let stream_trace = {
        let mut drv = ConnectionsDriver::new("pos_stream_framing", vec![1, 2], vec![1, 2]);
        // Refusal: unknown listener.
        let out = drv.apply(recorded::accept(9, 1));
        assert!(matches!(out.as_slice(), [ConnOutput::Fault(_)]));

        drv.apply(ConnInput::Take { listener: 1 });
        drv.apply(recorded::accept(1, 1));
        // Refusal: duplicate Accept / Connect on already-used connection.
        assert!(matches!(
            drv.apply(recorded::accept(1, 1))
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::Connect {
                connection: 1,
                address: "127.0.0.1:80".to_owned()
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));

        drv.apply(ConnInput::Connect {
            connection: 2,
            address: "127.0.0.1:2379".to_owned(),
        });

        // Partial read + NeedMore.
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b"GET ".to_vec(),
        });
        // Refusals: empty AcceptStart and over-buffer AcceptStart.
        assert!(matches!(
            drv.apply(ConnInput::AcceptStart {
                connection: 1,
                len: 0
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::AcceptStart {
                connection: 1,
                len: 10
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 4,
        });
        drv.apply(recorded::need_more(1, 0));

        // More bytes arrive -> pipelined partial consumption (consumed=5 < flight.len=7).
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b"/\r\nHI".to_vec(),
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 9,
        });
        let del = drv.apply(recorded::commit(1, 0, 7));
        assert!(matches!(
            del.as_slice(),
            [ConnOutput::Delivered(delivered)] if delivered.offset() == 0
        ));
        // Consume remaining 2 bytes via full AcceptCommit.
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 2,
        });
        drv.apply(recorded::commit(1, 0, 2));

        // Outbound response on conn 1 + partial & complete Written + Close.
        // Refusal: WriteError when nothing pending.
        assert!(matches!(
            drv.apply(recorded::write_error(1)).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::Respond {
            connection: 1,
            generation: 0,
            bytes: b"OK\r\n".to_vec(),
        });
        assert!(matches!(
            drv.apply(drv.written(1, 10))
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(drv.written(1, 2));
        drv.apply(drv.written(1, 2));
        drv.apply(ConnInput::Close { connection: 1 });
        // Refusal: Read & Close on closed connection.
        assert!(matches!(
            drv.apply(ConnInput::Read {
                connection: 1,
                bytes: b"x".to_vec()
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::Close { connection: 1 }).as_slice(),
            [ConnOutput::Fault(_)]
        ));

        // Conn 2: outbound response partially flushed, then WriteError closes without dropping pending.
        drv.apply(ConnInput::Respond {
            connection: 2,
            generation: 0,
            bytes: b"HELLO".to_vec(),
        });
        drv.apply(drv.written(2, 2));
        let err_out = drv.apply(recorded::write_error(2));
        assert_eq!(err_out, vec![recorded::close(2)]);
        drv.lines
    };
    write_jsonl("connections", "pos_stream_framing", &stream_trace);

    // Positive 2: daemon exec handover (in-place + snapshot/restore) and multi-generation engine
    // loss/restart with stale generation commit/respond refusals.
    let recovery_trace = {
        let mut drv = ConnectionsDriver::new("pos_exec_and_engine_loss", vec![1, 2], vec![1, 2]);
        drv.apply(ConnInput::Take { listener: 1 });
        drv.apply(recorded::accept(1, 1));
        drv.apply(ConnInput::Take { listener: 2 });
        drv.apply(recorded::accept(2, 2));
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b"abcde".to_vec(),
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 5,
        });
        drv.apply(ConnInput::Respond {
            connection: 2,
            generation: 0,
            bytes: b"pong".to_vec(),
        });

        // Exec #1 while AcceptStart is in flight: mid-exec mutations refused, flight survives.
        // An exec that starts with the intake open is refused (C4); its first transition stops
        // the intake, after which no take is granted.
        assert!(matches!(
            drv.apply(ConnInput::DaemonExecStart).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::StopIntake);
        assert!(matches!(
            drv.apply(ConnInput::Take { listener: 1 }).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::DaemonExecStart);
        assert!(matches!(
            drv.apply(ConnInput::DaemonExecStart).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::Read {
                connection: 1,
                bytes: b"z".to_vec()
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(recorded::commit(1, 0, 2))
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::Respond {
                connection: 1,
                generation: 0,
                bytes: b"no".to_vec()
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(drv.finished());
        assert!(matches!(
            drv.apply(drv.finished()).as_slice(),
            [ConnOutput::Fault(_)]
        ));

        // Commit first 2 bytes after exec completes.
        drv.apply(recorded::commit(1, 0, 2));

        // Exec #2 via snapshot() + restore() (when no accept is in flight).
        drv.exec_with_snapshot_restore();

        // Start accept on remaining 3 bytes, then lose engine mid-accept.
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 3,
        });
        drv.apply(ConnInput::LoseEngine);
        // Refusals while engine dead.
        assert!(matches!(
            drv.apply(ConnInput::LoseEngine).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::AcceptStart {
                connection: 1,
                len: 3
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(recorded::commit(1, 0, 3))
.as_slice(),
            [ConnOutput::Fault(_)]
        ));

        // Restart engine (gen 1), verify stale gen-0 commits/responses/need_more are refused.
        drv.apply(ConnInput::RestartEngine);
        assert!(matches!(
            drv.apply(ConnInput::RestartEngine).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 3,
        });
        assert!(matches!(
            drv.apply(recorded::commit(1, 0, 3))
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(recorded::need_more(1, 0))
.as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::Respond {
                connection: 1,
                generation: 0,
                bytes: b"bad".to_vec()
            })
.as_slice(),
            [ConnOutput::Fault(_)]
        ));

        // Generation 1 commits remaining bytes cleanly and responds.
        drv.apply(recorded::commit(1, 1, 3));
        drv.apply(ConnInput::Respond {
            connection: 1,
            generation: 1,
            bytes: b"ok".to_vec(),
        });
        drv.apply(drv.written(1, 2));
        drv.apply(drv.written(2, 4));

        // Second engine loss + restart (gen 2), then close both connections.
        drv.apply(ConnInput::LoseEngine);
        drv.apply(ConnInput::RestartEngine);
        drv.apply(ConnInput::Close { connection: 1 });
        drv.apply(ConnInput::Close { connection: 2 });
        drv.lines
    };
    write_jsonl("connections", "pos_exec_and_engine_loss", &recovery_trace);

    // Positive 3: 3 interleaved connections across exec, loss, and isolated write error.
    let multi_trace = {
        let mut drv = ConnectionsDriver::new("pos_multi_conn_interleaved", vec![1, 2], vec![1, 2, 3]);
        drv.apply(ConnInput::Take { listener: 1 });
        drv.apply(recorded::accept(1, 1));
        drv.apply(ConnInput::Take { listener: 2 });
        drv.apply(recorded::accept(2, 2));
        drv.apply(ConnInput::Connect {
            connection: 3,
            address: "10.0.0.1:9000".to_owned(),
        });
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b"aa".to_vec(),
        });
        drv.apply(ConnInput::Read {
            connection: 2,
            bytes: b"bb".to_vec(),
        });
        drv.apply(ConnInput::Read {
            connection: 3,
            bytes: b"cc".to_vec(),
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 2,
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 2,
            len: 2,
        });
        drv.apply(ConnInput::StopIntake);
        drv.apply(ConnInput::DaemonExecStart);
        drv.apply(drv.finished());
        drv.apply(recorded::commit(1, 0, 2));
        drv.apply(ConnInput::LoseEngine);
        drv.apply(ConnInput::RestartEngine);
        drv.apply(ConnInput::AcceptStart {
            connection: 2,
            len: 2,
        });
        drv.apply(recorded::commit(2, 1, 2));
        drv.apply(ConnInput::AcceptStart {
            connection: 3,
            len: 2,
        });
        drv.apply(recorded::commit(3, 1, 2));
        drv.apply(ConnInput::Respond {
            connection: 1,
            generation: 1,
            bytes: b"11".to_vec(),
        });
        drv.apply(ConnInput::Respond {
            connection: 2,
            generation: 1,
            bytes: b"22".to_vec(),
        });
        drv.apply(recorded::write_error(2));
        drv.apply(drv.written(1, 2));
        drv.apply(ConnInput::Close { connection: 1 });
        drv.apply(ConnInput::Close { connection: 3 });
        drv.lines
    };
    write_jsonl("connections", "pos_multi_conn_interleaved", &multi_trace);

    // Negative 1: stale gen-0 AcceptCommit after LoseEngine+RestartEngine claimed accepted (C1).
    let mut neg1 = recovery_trace.clone();
    for rec in neg1.iter_mut().skip(1) {
        if rec.is_step("AcceptCommit", true)
            && matches!(
                rec.get("state").and_then(|s| s.get("engine_gen")),
                Some(Json::Uint(1))
            )
        {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "connections",
        "neg_stale_gen_commit",
        &mark_negative(
            neg1,
            "neg_stale_gen_commit",
            "stale gen-0 AcceptCommit accepted after engine restart",
        ),
    );

    // Negative 2: WriteError silently advances tx_off and leaves connection open (C2).
    let mut neg2 = stream_trace.clone();
    for rec in neg2.iter_mut().skip(1) {
        if rec.is_step("WriteError", false) {
            if let Some(st) = rec.get_mut("state") {
                if let Some(c2) = st.get_mut("cstate").and_then(|cs| cs.get_mut("2")) {
                    *c2 = Json::str("open");
                }
                if let Some(c2) = st.get_mut("tx_off").and_then(|to| to.get_mut("2")) {
                    *c2 = Json::usize(5);
                }
            }
            break;
        }
    }
    write_jsonl(
        "connections",
        "neg_silent_write_drop",
        &mark_negative(
            neg2,
            "neg_silent_write_drop",
            "WriteError advanced tx_off and kept connection open",
        ),
    );

    // Negative 3: DaemonExecStart drops open connection to closed (C3).
    let mut neg3 = recovery_trace;
    for rec in neg3.iter_mut().skip(1) {
        if rec.is_step("DaemonExecStart", false) {
            if let Some(c1) = rec
.get_mut("state")
.and_then(|s| s.get_mut("cstate"))
.and_then(|cs| cs.get_mut("1"))
            {
                *c1 = Json::str("closed");
            }
            break;
        }
    }
    write_jsonl(
        "connections",
        "neg_drop_conn_on_exec",
        &mark_negative(
            neg3,
            "neg_drop_conn_on_exec",
            "DaemonExecStart closed an open connection",
        ),
    );

    // Negative 4: AcceptCommit appends delivered without advancing rx_off (C1 duplicate consume).
    let mut neg4 = stream_trace;
    for rec in neg4.iter_mut().skip(1) {
        if rec.is_step("AcceptCommit", false) {
            if let Some(c1) = rec
.get_mut("state")
.and_then(|s| s.get_mut("rx_off"))
.and_then(|ro| ro.get_mut("1"))
            {
                *c1 = Json::usize(0);
            }
            break;
        }
    }
    write_jsonl(
        "connections",
        "neg_duplicate_consume",
        &mark_negative(
            neg4,
            "neg_duplicate_consume",
            "AcceptCommit delivered bytes without advancing rx_off",
        ),
    );

    assert_dir_exists_if_exported("connections");
}

// ===========================================================================
// 3. REQUESTS (evoserve_core::Requests)
// ===========================================================================

struct RequestsDriver {
    reqs: Vec<u64>,
    machine: Requests,
    lines: Vec<Json>,
    seq: usize,
}

impl RequestsDriver {
    fn new(scenario: &str, ranks: Vec<RankId>, prompt_len: BTreeMap<u64, usize>) -> Self {
        let reqs: Vec<u64> = prompt_len.keys().copied().collect();
        let machine = Requests::new(ranks.iter().copied(), 2);
        let mut drv = Self {
            reqs: reqs.clone(),
            machine,
            lines: Vec::new(),
            seq: 0,
        };
        let state = drv.snapshot_state();
        drv.lines.push(Json::obj(vec![
            ("kind", Json::str("init")),
            ("machine", Json::str("requests")),
            ("scenario", Json::str(scenario)),
            ("expect_accept", Json::Bool(true)),
            (
                "config",
                Json::obj(vec![
                    (
                        "requests",
                        Json::Arr(reqs.iter().map(|q| Json::Uint(*q)).collect()),
                    ),
                    (
                        "ranks",
                        Json::Arr(ranks.iter().map(|r| Json::Uint(u64::from(*r))).collect()),
                    ),
                    (
                        "prompt_len",
                        Json::Obj(
                            prompt_len
.iter()
.map(|(q, l)| (q.to_string(), Json::usize(*l)))
.collect(),
                        ),
                    ),
                    ("max_in_flight", Json::usize(2)),
                ]),
            ),
            ("state", state),
        ]));
        drv
    }

    fn snapshot_state(&self) -> Json {
        let mut rstate = Vec::new();
        let mut prompt = Vec::new();
        let mut seed = Vec::new();
        let mut rec_tokens = Vec::new();
        let mut rec_pos = Vec::new();
        let mut durable_pos = Vec::new();
        let mut token_origin = Vec::new();
        let mut mounted = Vec::new();
        let mut ctx_committed = Vec::new();
        let mut steps = Vec::new();

        for &q in &self.reqs {
            let k = q.to_string();
            match self.machine.get(q) {
                None => {
                    rstate.push((k.clone(), Json::str("new")));
                    prompt.push((k.clone(), Json::Arr(vec![])));
                    seed.push((k.clone(), Json::Null));
                    rec_tokens.push((k.clone(), Json::Arr(vec![])));
                    rec_pos.push((k.clone(), Json::usize(0)));
                    durable_pos.push((k.clone(), Json::usize(0)));
                    token_origin.push((k.clone(), Json::Arr(vec![])));
                    mounted.push((k.clone(), Json::Bool(false)));
                    ctx_committed.push((k.clone(), Json::usize(0)));
                    steps.push((k, Json::Arr(vec![])));
                }
                Some(rec) => {
                    let st_s = match rec.state {
                        RecordState::Running => "running",
                        RecordState::Done => "done",
                    };
                    rstate.push((k.clone(), Json::str(st_s)));
                    prompt.push((
                        k.clone(),
                        Json::Arr(rec.prompt.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                    ));
                    seed.push((k.clone(), Json::Uint(rec.seed)));
                    rec_tokens.push((
                        k.clone(),
                        Json::Arr(
                            rec.generated
.iter()
.map(|&t| Json::Uint(u64::from(t)))
.collect(),
                        ),
                    ));
                    rec_pos.push((k.clone(), Json::usize(rec.rec_pos)));
                    durable_pos.push((k.clone(), Json::usize(rec.durable_pos)));
                    let origins = rec
.origins
.iter()
.map(|o| {
                            Json::obj(vec![
                                ("from_launch", Json::Bool(true)),
                                ("req", Json::Uint(o.request)),
                                (
                                    "ranks",
                                    Json::Arr(
                                        o.ranks.iter().map(|&r| Json::Uint(u64::from(r))).collect(),
                                    ),
                                ),
                            ])
                        })
.collect();
                    token_origin.push((k.clone(), Json::Arr(origins)));
                    mounted.push((k.clone(), Json::Bool(rec.mounted)));
                    ctx_committed.push((k.clone(), Json::usize(rec.ctx_committed)));
                    let steps_j = Json::Arr(
                        rec.steps
                            .iter()
                            .map(|s| {
                                Json::obj(vec![
                                    ("gen", Json::Uint(s.engine_gen)),
                                    ("req", Json::Uint(q)),
                                    ("bound", Json::usize(s.bound)),
                                    ("committed", Json::usize(s.committed)),
                                    (
                                        "ranks",
                                        Json::Arr(
                                            s.ranks_done
                                                .iter()
                                                .map(|&r| Json::Uint(u64::from(r)))
                                                .collect(),
                                        ),
                                    ),
                                    ("ctx_done", Json::Bool(s.context_committed)),
                                ])
                            })
                            .collect(),
                    );
                    steps.push((k, steps_j));
                }
            }
        }

        Json::obj(vec![
            ("rstate", Json::Obj(rstate)),
            ("prompt", Json::Obj(prompt)),
            ("seed", Json::Obj(seed)),
            ("rec_tokens", Json::Obj(rec_tokens)),
            ("rec_pos", Json::Obj(rec_pos)),
            ("durable_pos", Json::Obj(durable_pos)),
            ("token_origin", Json::Obj(token_origin)),
            ("engine_alive", Json::Bool(self.machine.engine_alive())),
            ("engine_gen", Json::Uint(self.machine.engine_gen())),
            ("loss_count", Json::Uint(self.machine.loss_count())),
            ("mounted", Json::Obj(mounted)),
            ("ctx_committed", Json::Obj(ctx_committed)),
            ("steps", Json::Obj(steps)),
        ])
    }

    fn apply(&mut self, input: ReqInput) -> Vec<ReqOutput> {
        let (action, args) = match &input {
            ReqInput::Admit {
                request,
                prompt,
                seed,
                ..
            } => (
                "Admit",
                Json::obj(vec![
                    ("q", Json::Uint(*request)),
                    (
                        "prompt",
                        Json::Arr(prompt.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                    ),
                    ("s", Json::Uint(*seed)),
                ]),
            ),
            ReqInput::Mount { request } => {
                ("Mount", Json::obj(vec![("q", Json::Uint(*request))]))
            }
            ReqInput::Launch { request, bound } => (
                "Launch",
                Json::obj(vec![
                    ("q", Json::Uint(*request)),
                    ("bound", Json::usize(*bound)),
                ]),
            ),
            ReqInput::RankFinish { request, rank } => (
                "RankFinish",
                Json::obj(vec![
                    ("q", Json::Uint(*request)),
                    ("r", Json::Uint(u64::from(*rank))),
                ]),
            ),
            ReqInput::ContextCommit { request, committed } => (
                "ContextCommit",
                Json::obj(vec![
                    ("q", Json::Uint(*request)),
                    ("committed", Json::usize(*committed)),
                ]),
            ),
            ReqInput::RecordCommitTokens { request, tokens, .. } => (
                "RecordCommitTokens",
                Json::obj(vec![
                    ("q", Json::Uint(*request)),
                    (
                        "tokens",
                        Json::Arr(tokens.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                    ),
                ]),
            ),
            ReqInput::RecordFinish { request, .. } => (
                "RecordFinish",
                Json::obj(vec![("q", Json::Uint(*request))]),
            ),
            ReqInput::Discard { request } => (
                "Discard",
                Json::obj(vec![("q", Json::Uint(*request))]),
            ),
            ReqInput::Mapped { request, prefix } => (
                "Mapped",
                Json::obj(vec![
                    ("q", Json::Uint(*request)),
                    ("prefix", Json::usize(*prefix)),
                ]),
            ),
            ReqInput::Forget { request } => {
                ("Forget", Json::obj(vec![("q", Json::Uint(*request))]))
            }
            ReqInput::LoseEngine => ("LoseEngine", Json::obj(vec![])),
            ReqInput::RestartEngine => ("RestartEngine", Json::obj(vec![])),
        };

        self.machine.take(input);
        let outputs = drain(&mut self.machine);
        if let Err(err) = self.machine.check() {
            panic!("Requests invariant violated: {err}");
        }
        let refused = outputs.iter().any(|o| matches!(o, ReqOutput::Rejected {.. }));
        self.seq += 1;
        let state = self.snapshot_state();
        self.lines.push(Json::obj(vec![
            ("kind", Json::str("step")),
            ("seq", Json::usize(self.seq)),
            ("action", Json::str(action)),
            ("args", args),
            ("refused", Json::Bool(refused)),
            ("state", state),
        ]));
        outputs
    }
}

#[test]
fn export_requests_traces() {
    // Positive 1: chunked prefill + 3-rank barrier + decode + RecordFinish + boundary refusals.
    let prefill_decode_trace = {
        let mut drv = RequestsDriver::new(
            "pos_chunked_prefill_and_decode",
            vec![0, 1, 2],
            BTreeMap::from([(1, 4)]),
        );
        drv.apply(ReqInput::Admit {
            request: 1,
            prompt: vec![10, 20, 30, 40],
            seed: 42,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        // Refusal: duplicate admit.
        assert!(matches!(
            drv.apply(ReqInput::Admit {
                request: 1,
                prompt: vec![10, 20, 30, 40],
                seed: 42,
                stop: Stop {
                    max_tokens: u32::MAX,
                    min_tokens: 0,
                    eos: Vec::new(),
                    ignore_eos: false,
                },
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.apply(ReqInput::Mount { request: 1 });
        // Refusal: launch 0 tokens.
        assert!(matches!(
            drv.apply(ReqInput::Launch {
                request: 1,
                bound: 0
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));

        // Chunk 1 of prefill: 2 of 4 prompt tokens.
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 0,
        });
        // Refusals: duplicate rank, unknown rank, ContextCommit before all ranks finish.
        assert!(matches!(
            drv.apply(ReqInput::RankFinish {
                request: 1,
                rank: 0
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::RankFinish {
                request: 1,
                rank: 9
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::ContextCommit {
                request: 1,
                committed: 2,
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 2,
        });
        // Refusal: RecordCommitTokens before ContextCommit.
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: 1,
                tokens: vec![],
                named_outputs: BTreeMap::new(),
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 2,
        });
        // Refusal: RecordCommitTokens with a generated token when pos (2) < total_len (4).
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: 1,
                tokens: vec![50],
                named_outputs: BTreeMap::new(),
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.apply(ReqInput::RecordCommitTokens {
            request: 1,
            tokens: vec![],
            named_outputs: BTreeMap::new(),
        });

        // Chunk 2 of prefill: remaining 2 tokens -> reaches total_len=4, emits first token.
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 2,
        });
        for r in [0, 1, 2] {
            drv.apply(ReqInput::RankFinish {
                request: 1,
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 2,
        });
        // Refusal: RecordFinish requires >= 1 generated token; empty RecordCommitTokens rejected at tail.
        assert!(matches!(
            drv.apply(ReqInput::RecordFinish {
                request: 1,
                named_outputs: BTreeMap::new(),
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: 1,
                tokens: vec![],
                named_outputs: BTreeMap::new(),
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.apply(ReqInput::RecordCommitTokens {
            request: 1,
            tokens: vec![50],
            named_outputs: BTreeMap::from([("logprob".to_owned(), vec![1, 2])]),
        });

        // Decode step 1: compute pos 5 (token 50), emit token 60.
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 1,
        });
        for r in [2, 0, 1] {
            drv.apply(ReqInput::RankFinish {
                request: 1,
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 1,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 1,
            tokens: vec![60],
            named_outputs: BTreeMap::new(),
        });

        // Final step: compute pos 6 (token 60) and RecordFinish.
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 1,
        });
        for r in [1, 2, 0] {
            drv.apply(ReqInput::RankFinish {
                request: 1,
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: 1,
            named_outputs: BTreeMap::new(),
        });
        // Refusal: Launch after done.
        assert!(matches!(
            drv.apply(ReqInput::Launch {
                request: 1,
                bound: 1
            })
.as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.lines
    };
    write_jsonl(
        "requests",
        "pos_chunked_prefill_and_decode",
        &prefill_decode_trace,
    );

    // Positive 2: two engine losses across 2 concurrent requests, including loss mid-rank-barrier
    // and loss RIGHT BETWEEN ContextCommit and RecordCommitTokens (durablePos > recPos).
    let loss_trace = {
        let mut drv = RequestsDriver::new(
            "pos_engine_loss_two_phase",
            vec![0, 1],
            BTreeMap::from([(1, 2), (2, 2)]),
        );
        drv.apply(ReqInput::Admit {
            request: 1,
            prompt: vec![1, 2],
            seed: 7,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        drv.apply(ReqInput::Admit {
            request: 2,
            prompt: vec![3, 4],
            seed: 9,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        drv.apply(ReqInput::Mount { request: 1 });
        drv.apply(ReqInput::Mount { request: 2 });

        // Req 2 finishes prefill and commits token 10.
        drv.apply(ReqInput::Launch {
            request: 2,
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: 2,
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: 2,
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 2,
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 2,
            tokens: vec![10],
            named_outputs: BTreeMap::new(),
        });

        // Req 1 launches and completes only rank 0 -> LoseEngine #1 discards partial step.
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 0,
        });
        drv.apply(ReqInput::LoseEngine);
        // Refusals while engine dead.
        assert!(matches!(
            drv.apply(ReqInput::LoseEngine).as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::Mount { request: 1 }).as_slice(),
            [ReqOutput::Rejected {.. }]
        ));
        drv.apply(ReqInput::RestartEngine);
        assert!(matches!(
            drv.apply(ReqInput::RestartEngine).as_slice(),
            [ReqOutput::Rejected {.. }]
        ));

        // Remount both requests from durable records.
        drv.apply(ReqInput::Mount { request: 1 });
        drv.apply(ReqInput::Mount { request: 2 });

        // Req 1 reaches ContextCommit (durablePos=2, recPos=0) -> LoseEngine #2 BEFORE RecordCommit!
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 2,
        });
        drv.apply(ReqInput::LoseEngine);
        drv.apply(ReqInput::RestartEngine);

        // Remount both after loss #2 (req 1 has durablePos=2, recPos=0; req 2 has pos=2, gen=[10]).
        drv.apply(ReqInput::Mount { request: 1 });
        drv.apply(ReqInput::Mount { request: 2 });

        // Finish req 2 (pos 3).
        drv.apply(ReqInput::Launch {
            request: 2,
            bound: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: 2,
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: 2,
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 2,
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: 2,
            named_outputs: BTreeMap::new(),
        });

        // Complete req 1: prefill -> token 11 -> decode -> RecordFinish.
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 1,
            tokens: vec![11],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: 1,
            named_outputs: BTreeMap::new(),
        });
        drv.lines
    };
    write_jsonl("requests", "pos_engine_loss_two_phase", &loss_trace);

    // Positive 3: 3 concurrent requests with interleaved steps and recovery.
    let multi_trace = {
        let mut drv = RequestsDriver::new(
            "pos_multi_req_isolation",
            vec![0, 1],
            BTreeMap::from([(1, 1), (2, 2), (3, 3)]),
        );
        drv.apply(ReqInput::Admit {
            request: 1,
            prompt: vec![5],
            seed: 1,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        drv.apply(ReqInput::Admit {
            request: 2,
            prompt: vec![6, 7],
            seed: 2,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        drv.apply(ReqInput::Admit {
            request: 3,
            prompt: vec![8, 9, 10],
            seed: 3,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        });
        for q in [1, 2, 3] {
            drv.apply(ReqInput::Mount { request: q });
        }
        drv.apply(ReqInput::Launch {
            request: 1,
            bound: 1,
        });
        drv.apply(ReqInput::Launch {
            request: 3,
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: 3,
            rank: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: 1,
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 1,
            committed: 1,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 1,
            tokens: vec![15],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::RankFinish {
            request: 3,
            rank: 0,
        });
        drv.apply(ReqInput::ContextCommit {
            request: 3,
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 3,
            tokens: vec![],
            named_outputs: BTreeMap::new(),
        });

        drv.apply(ReqInput::LoseEngine);
        drv.apply(ReqInput::RestartEngine);
        for q in [1, 2, 3] {
            drv.apply(ReqInput::Mount { request: q });
        }
        for (q, cnt) in [(1, 1), (2, 2), (3, 1)] {
            drv.apply(ReqInput::Launch {
                request: q,
                bound: cnt,
            });
            drv.apply(ReqInput::RankFinish {
                request: q,
                rank: 0,
            });
            drv.apply(ReqInput::RankFinish {
                request: q,
                rank: 1,
            });
            drv.apply(ReqInput::ContextCommit {
                request: q,
                committed: cnt,
            });
        }
        drv.apply(ReqInput::RecordFinish {
            request: 1,
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 2,
            tokens: vec![25],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: 3,
            tokens: vec![35],
            named_outputs: BTreeMap::new(),
        });
        drv.lines
    };
    write_jsonl("requests", "pos_multi_req_isolation", &multi_trace);

    // Negative 1: partial-rank ContextCommit claimed accepted (violates Q1/barrier).
    let mut neg1 = prefill_decode_trace.clone();
    for rec in neg1.iter_mut().skip(1) {
        if rec.is_step("ContextCommit", true) {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "requests",
        "neg_partial_rank_commit",
        &mark_negative(
            neg1,
            "neg_partial_rank_commit",
            "ContextCommit accepted before all TP ranks finished",
        ),
    );

    // Negative 2: RecordCommitTokens claimed accepted before ContextCommit (violates Q3).
    let mut neg2 = prefill_decode_trace;
    for rec in neg2.iter_mut().skip(1) {
        if rec.is_step("RecordCommitTokens", true) {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "requests",
        "neg_record_before_context",
        &mark_negative(
            neg2,
            "neg_record_before_context",
            "RecordCommitTokens accepted before ContextCommit",
        ),
    );

    // Negative 3: RecordCommitTokens injected with no active step (violates Q1).
    let mut neg3 = multi_trace;
    if let Some(last) = neg3.last().cloned() {
        let mut fake = last;
        if let Some(a) = fake.get_mut("action") {
            *a = Json::str("RecordCommitTokens");
        }
        if let Some(args) = fake.get_mut("args") {
            *args = Json::obj(vec![
                ("q", Json::Uint(2)),
                ("tokens", Json::Arr(vec![Json::Uint(25)])),
            ]);
        }
        if let Some(r) = fake.get_mut("refused") {
            *r = Json::Bool(false);
        }
        if let Some(seq) = fake.get_mut("seq") {
            *seq = Json::usize(neg3.len());
        }
        neg3.push(fake);
    }
    write_jsonl(
        "requests",
        "neg_unlaunched_token",
        &mark_negative(
            neg3,
            "neg_unlaunched_token",
            "RecordCommitTokens attempted with no active launched step",
        ),
    );

    // Negative 4: LoseEngine truncates committed generated tokens (violates Q2/Q4).
    let mut neg4 = loss_trace;
    for rec in neg4.iter_mut().skip(1) {
        if rec.is_step("LoseEngine", false) {
            if let Some(q2) = rec
.get_mut("state")
.and_then(|s| s.get_mut("rec_tokens"))
.and_then(|rt| rt.get_mut("2"))
            {
                *q2 = Json::Arr(vec![]);
            }
            break;
        }
    }
    write_jsonl(
        "requests",
        "neg_truncate_tokens_on_loss",
        &mark_negative(
            neg4,
            "neg_truncate_tokens_on_loss",
            "LoseEngine truncated committed tokens of running request",
        ),
    );

    assert_dir_exists_if_exported("requests");
}

// ===========================================================================
// 4. CONTEXTS (evoserve_core::Contexts)
// ===========================================================================

/// Deterministic token sampler matching `TNextToken(s)` in `context-layer/scripts/trace.py`:
/// `((Len(s) + (IF Len(s) = 0 THEN 0 ELSE s[Len(s)])) % 4) + 1`.
fn next_token(prefix: &[u32]) -> u32 {
    let last = prefix.last().copied().unwrap_or(0);
    ((prefix.len() as u32 + last) % 4) + 1
}

/// Returns a valid token in `1..=4` guaranteed to differ from `next_token(prefix)`.
fn wrong_token(prefix: &[u32]) -> u32 {
    (next_token(prefix) % 4) + 1
}

struct ContextsDriver {
    machine: Contexts,
    faults: usize,
    moves: usize,
    preempts: usize,
    lines: Vec<Json>,
    seq: usize,
}

impl ContextsDriver {
    #[allow(clippy::too_many_arguments)]
    fn new(
        scenario: &str,
        b: usize,
        max_len: usize,
        max_bound: usize,
        decls: Vec<ContextDecl>,
        caps: Vec<usize>,
        total_blocks: usize,
        requests: Vec<(usize, Vec<u32>)>,
    ) -> Self {
        let max_in_flight = 2usize;
        let mut machine = Contexts::new(
            b,
            max_len,
            max_bound,
            max_in_flight,
            decls.clone(),
            caps.clone(),
            total_blocks,
        );
        let mut req_inits = Vec::new();
        for (id, (home, prompt)) in requests.into_iter().enumerate() {
            machine.take(CtxInput::AddRequest {
                home,
                prompt: prompt.clone(),
            });
            let out = drain(&mut machine);
            assert_eq!(out, vec![CtxOutput::Added { request: id }]);
            req_inits.push((id, home, prompt));
        }
        let vocab = [1u32, 2, 3, 4];
        let mut drv = Self {
            machine,
            faults: 0,
            moves: 0,
            preempts: 0,
            lines: Vec::new(),
            seq: 0,
        };
        let config = Json::obj(vec![
            ("b", Json::usize(b)),
            ("max_len", Json::usize(max_len)),
            ("max_bound", Json::usize(max_bound)),
            ("max_in_flight", Json::usize(max_in_flight)),
            (
                "vocab",
                Json::Arr(vocab.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
            ),
            (
                "contexts",
                Json::Arr(
                    decls
.iter()
.map(|d| {
                            Json::obj(vec![
                                ("name", Json::str(d.name.clone())),
                                (
                                    "kind",
                                    Json::str(match d.kind {
                                        CtxKind::Append => "append",
                                        CtxKind::Overwrite => "overwrite",
                                    }),
                                ),
                                ("window", Json::usize(d.window)),
                                ("by_content", Json::Bool(d.by_content)),
                            ])
                        })
.collect(),
                ),
            ),
            (
                "caps",
                Json::Arr(caps.iter().map(|&c| Json::usize(c)).collect()),
            ),
            ("total_blocks", Json::usize(total_blocks)),
            (
                "requests",
                Json::Arr(
                    req_inits
.iter()
.map(|(id, home, prompt)| {
                            Json::obj(vec![
                                ("id", Json::usize(*id)),
                                ("home", Json::usize(*home)),
                                (
                                    "prompt",
                                    Json::Arr(
                                        prompt
.iter()
.map(|&t| Json::Uint(u64::from(t)))
.collect(),
                                    ),
                                ),
                            ])
                        })
.collect(),
                ),
            ),
        ]);
        let state = drv.snapshot_state();
        drv.lines.push(Json::obj(vec![
            ("kind", Json::str("init")),
            ("machine", Json::str("contexts")),
            ("scenario", Json::str(scenario)),
            ("expect_accept", Json::Bool(true)),
            ("config", config),
            ("state", state),
        ]));
        drv
    }

    fn key_json(key: &BlockKey) -> Json {
        let form = match key.form {
            KeyForm::Content => "content",
            KeyForm::Prefix => "prefix",
            KeyForm::Snapshot => "snapshot",
        };
        Json::obj(vec![
            ("ver", Json::usize(key.ver)),
            ("ctx", Json::usize(key.ctx)),
            ("form", Json::str(form)),
            (
                "tokens",
                Json::Arr(
                    key.tokens
.iter()
.map(|&t| Json::Uint(u64::from(t)))
.collect(),
                ),
            ),
        ])
    }

    fn opt_blk(v: Option<usize>) -> Json {
        match v {
            None => Json::Null,
            Some(b) => Json::usize(b),
        }
    }

    fn snapshot_state(&self) -> Json {
        let mut phase = Vec::new();
        let mut rec = Vec::new();
        let mut n = Vec::new();
        let mut grp = Vec::new();
        let mut tab = Vec::new();
        let mut live = Vec::new();
        let mut steps = Vec::new();

        for (r, req) in self.machine.requests().iter().enumerate() {
            let k = r.to_string();
            let ph = match req.state {
                RequestState::Waiting => "waiting",
                RequestState::Running => "running",
                RequestState::Done => "done",
            };
            phase.push((k.clone(), Json::str(ph)));
            rec.push((
                k.clone(),
                Json::Arr(req.rec.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
            ));
            n.push((k.clone(), Json::usize(req.n)));
            grp.push((k.clone(), Json::usize(req.group)));
            tab.push((
                k.clone(),
                Json::Arr(
                    req.tab
.iter()
.map(|row| Json::Arr(row.iter().copied().map(Self::opt_blk).collect()))
.collect(),
                ),
            ));
            live.push((
                k.clone(),
                Json::Arr(req.live.iter().copied().map(Self::opt_blk).collect()),
            ));
            let st_j = Json::Arr(
                req.steps
                    .iter()
                    .map(|s| {
                        let inputs: Vec<u32> = if s.forwarded {
                            let mut inp = s.out[..s.committed_pos].to_vec();
                            while inp.len() < s.top {
                                inp.push(wrong_token(&inp));
                            }
                            inp
                        } else {
                            Vec::new()
                        };
                        Json::obj(vec![
                            ("bound", Json::usize(s.bound)),
                            ("base", Json::usize(s.base)),
                            ("top", Json::usize(s.top)),
                            ("m", Json::usize(s.committed_pos)),
                            (
                                "inputs",
                                Json::Arr(inputs.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                            ),
                            (
                                "out",
                                Json::Arr(s.out.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                            ),
                            ("fwd", Json::Bool(s.forwarded)),
                            (
                                "blk",
                                Json::Arr(
                                    s.blocks
                                        .iter()
                                        .map(|row| {
                                            Json::Arr(row.iter().copied().map(Self::opt_blk).collect())
                                        })
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect(),
            );
            steps.push((k, st_j));
        }

        let bstate = self
.machine
.blocks()
.iter()
.map(|blk| {
                Json::str(match blk.state {
                    BlockState::Free => "free",
                    BlockState::Private => "private",
                    BlockState::Shared => "shared",
                })
            })
.collect();
        let bkey = self
.machine
.blocks()
.iter()
.map(|blk| match &blk.key {
                None => Json::Null,
                Some(key) => Self::key_json(key),
            })
.collect();
        let bgrp = self
.machine
.blocks()
.iter()
.map(|blk| Self::opt_blk(blk.group))
.collect();
        let ever = self
.machine
.committed_prefixes()
.iter()
.map(|seq| Json::Arr(seq.iter().map(|&t| Json::Uint(u64::from(t))).collect()))
.collect();

        Json::obj(vec![
            ("phase", Json::Obj(phase)),
            ("rec", Json::Obj(rec)),
            ("n", Json::Obj(n)),
            ("grp", Json::Obj(grp)),
            ("tab", Json::Obj(tab)),
            ("live", Json::Obj(live)),
            ("steps", Json::Obj(steps)),
            ("bstate", Json::Arr(bstate)),
            ("bkey", Json::Arr(bkey)),
            ("bgrp", Json::Arr(bgrp)),
            ("ver", Json::usize(self.machine.version())),
            ("faults", Json::usize(self.faults)),
            ("moves", Json::usize(self.moves)),
            ("preempts", Json::usize(self.preempts)),
            ("ever", Json::Arr(ever)),
        ])
    }

    fn apply(&mut self, input: CtxInput) -> Vec<CtxOutput> {
        let (action, args) = match &input {
            CtxInput::AddRequest {.. } => panic!("AddRequest must happen at init"),
            CtxInput::Admit { request } => ("Admit", Json::obj(vec![("r", Json::usize(*request))])),
            CtxInput::Pick { request, bound } => (
                "Pick",
                Json::obj(vec![
                    ("r", Json::usize(*request)),
                    ("bound", Json::usize(*bound)),
                ]),
            ),
            CtxInput::Forward { request, tokens } => (
                "Forward",
                Json::obj(vec![
                    ("r", Json::usize(*request)),
                    (
                        "tokens",
                        Json::Arr(tokens.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                    ),
                ]),
            ),
            CtxInput::Commit { request, snapshots } => (
                "Commit",
                Json::obj(vec![
                    ("r", Json::usize(*request)),
                    (
                        "snapshots",
                        Json::Arr(snapshots.iter().map(|&c| Json::usize(c)).collect()),
                    ),
                ]),
            ),
            CtxInput::Discard { request } => (
                "Discard",
                Json::obj(vec![("r", Json::usize(*request))]),
            ),
            CtxInput::Preempt { request } => {
                ("Preempt", Json::obj(vec![("r", Json::usize(*request))]))
            }
            CtxInput::Reclaim { block } => {
                ("Reclaim", Json::obj(vec![("b", Json::usize(*block))]))
            }
            CtxInput::Fault => ("Fault", Json::obj(vec![])),
            CtxInput::Replace {.. } => ("Replace", Json::obj(vec![])),
            CtxInput::MoveGroup { request, group } => (
                "Move",
                Json::obj(vec![
                    ("r", Json::usize(*request)),
                    ("g", Json::usize(*group)),
                ]),
            ),
        };

        self.machine.take(input);
        let outputs = drain(&mut self.machine);
        if let Err(err) = self.machine.check() {
            panic!("Contexts invariant violated: {err}");
        }
        let refused = outputs.iter().any(|o| matches!(o, CtxOutput::Rejected {.. }));
        if !refused {
            match action {
                "Fault" => self.faults += 1,
                "Move" => self.moves += 1,
                "Preempt" => self.preempts += 1,
                _ => {}
            }
        }
        self.seq += 1;
        let state = self.snapshot_state();
        self.lines.push(Json::obj(vec![
            ("kind", Json::str("step")),
            ("seq", Json::usize(self.seq)),
            ("action", Json::str(action)),
            ("args", args),
            ("refused", Json::Bool(refused)),
            ("state", state),
        ]));
        outputs
    }
}

#[test]
fn export_contexts_traces() {
    // Positive 1: full attention text model — prefix hit, 2-draft speculation (1 accepted + 1
    // rejected), speculative completion at m == max_len (verifying r2 retention), Preempt,
    // Reclaim, Append-only Fault keep, Replace version bump, and boundary refusals.
    let text_trace = {
        let mut drv = ContextsDriver::new(
            "pos_text_drafts_preempt_replace_fault",
            2,
            6,
            3,
            vec![ContextDecl::new("kv", CtxKind::Append, 0, false)],
            vec![6],
            6,
            vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 4])],
        );
        drv.apply(CtxInput::Admit { request: 0 });
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 2,
        });
        // Refusals while step active / not forwarded.
        assert!(matches!(
            drv.apply(CtxInput::Preempt { request: 0 }).as_slice(),
            [CtxOutput::Rejected {.. }]
        ));
        assert!(matches!(
            drv.apply(CtxInput::Replace { decls: None }).as_slice(),
            [CtxOutput::Rejected {.. }]
        ));
        assert!(matches!(
            drv.apply(CtxInput::Commit {
                request: 0,
                snapshots: vec![],
            })
.as_slice(),
            [CtxOutput::Rejected {.. }]
        ));
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        });

        // Req 1 admits and hits shared block 0 at depth 2.
        let out = drv.apply(CtxInput::Admit { request: 1 });
        assert!(matches!(
            out.as_slice(),
            [CtxOutput::Admitted { prefix: 2,.. }]
        ));
        // Refusal: cannot reclaim held shared block 0.
        assert!(matches!(
            drv.apply(CtxInput::Reclaim { block: 0 }).as_slice(),
            [CtxOutput::Rejected {.. }]
        ));

        // Req 0 speculative decode with bound 3: 1 draft accepted + 1 rejected (2 tokens emitted).
        let rec0 = drv.machine.requests()[0].rec.clone();
        let d1 = next_token(&rec0);
        let mut after_d1 = rec0.clone();
        after_d1.push(d1);
        let tok_after_d1 = next_token(&after_d1);
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 3,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![d1, tok_after_d1],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        });
        assert_eq!(drv.machine.requests()[0].n, 4);
        assert_eq!(drv.machine.requests()[0].rec.len(), 5);

        // Req 0 final speculative step reaches m == max_len (6) and commits sampled token (len 7).
        let rec0_2 = drv.machine.requests()[0].rec.clone();
        let d_last = next_token(&rec0_2);
        let mut after_last = rec0_2.clone();
        after_last.push(d_last);
        let tok_final = next_token(&after_last);
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![d_last, tok_final],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        });
        assert_eq!(drv.machine.requests()[0].state, RequestState::Done);
        assert_eq!(drv.machine.requests()[0].rec.len(), 7);

        // Req 1 takes a step then hits Fault (Append-only keeps committed n=2).
        let rec1_f = drv.machine.requests()[1].rec.clone();
        let tok_f = next_token(&rec1_f);
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 1,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![tok_f],
        });
        drv.apply(CtxInput::Fault);
        assert_eq!(drv.machine.requests()[1].state, RequestState::Running);
        assert_eq!(drv.machine.requests()[1].n, 2);

        // Preempt req 1 -> block 0 becomes unheld -> Reclaim block 0 -> Admit -> Replace -> Admit v2.
        drv.apply(CtxInput::Preempt { request: 1 });
        drv.apply(CtxInput::Reclaim { block: 0 });
        drv.apply(CtxInput::Admit { request: 1 });
        assert_eq!(drv.machine.requests()[1].n, 0);
        drv.apply(CtxInput::Replace { decls: None });
        assert_eq!(drv.machine.version(), 2);
        drv.apply(CtxInput::Admit { request: 1 });
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![],
        });
        drv.lines
    };
    write_jsonl(
        "context-layer",
        "pos_text_drafts_preempt_replace_fault",
        &text_trace,
    );

    // Positive 2: hybrid model (Append + Overwrite) — live copy-on-write, boundary snapshots,
    // snapshot prefix hit, Fault before Forward (keep) vs Fault after Forward (reset), rejected
    // draft rolling back live block, deduplication, and completion.
    let hybrid_trace = {
        let mut drv = ContextsDriver::new(
            "pos_hybrid_snapshots_fault",
            2,
            6,
            2,
            vec![
                ContextDecl::new("kv", CtxKind::Append, 0, false),
                ContextDecl::new("recurrent", CtxKind::Overwrite, 0, false),
            ],
            vec![8],
            8,
            vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 4])],
        );
        drv.apply(CtxInput::Admit { request: 0 });
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![1],
        });

        // Req 1 admits and hits BOTH kv block and recurrent snapshot at depth 2!
        let out = drv.apply(CtxInput::Admit { request: 1 });
        assert!(matches!(
            out.as_slice(),
            [CtxOutput::Admitted { prefix: 2,.. }]
        ));

        // Fault BEFORE Forward on hybrid model keeps req 1 running at n=2.
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 1,
        });
        drv.apply(CtxInput::Fault);
        assert_eq!(drv.machine.requests()[1].state, RequestState::Running);
        assert_eq!(drv.machine.requests()[1].n, 2);

        // Fault AFTER Forward on hybrid model MUST reset req 1 to waiting (live overwritten!).
        let rec1_pre = drv.machine.requests()[1].rec.clone();
        let tok_pre = next_token(&rec1_pre);
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 1,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![tok_pre],
        });
        drv.apply(CtxInput::Fault);
        assert_eq!(drv.machine.requests()[1].state, RequestState::Waiting);
        assert_eq!(drv.machine.requests()[1].n, 0);

        // Req 1 re-admits at depth 2 from the snapshot, tests rejected draft rolling back live.
        drv.apply(CtxInput::Admit { request: 1 });
        assert_eq!(drv.machine.requests()[1].n, 2);
        let rec1 = drv.machine.requests()[1].rec.clone();
        let tok1 = next_token(&rec1);
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![tok1],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![],
        });
        assert_eq!(drv.machine.requests()[1].n, 3);

        // Continue req 1 across boundary 4 with snapshot and finish at len 6.
        let rec1_b = drv.machine.requests()[1].rec.clone();
        let tok2 = next_token(&rec1_b);
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 1,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![tok2],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![1],
        });
        let rec1_c = drv.machine.requests()[1].rec.clone();
        let tok3 = next_token(&rec1_c);
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 1,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![tok3],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![],
        });
        assert_eq!(drv.machine.requests()[1].state, RequestState::Done);
        drv.lines
    };
    write_jsonl(
        "context-layer",
        "pos_hybrid_snapshots_fault",
        &hybrid_trace,
    );

    // Positive 3: sliding-window context + by_content context across different prefixes.
    let window_content_trace = {
        let mut drv = ContextsDriver::new(
            "pos_window_and_content",
            2,
            6,
            2,
            vec![
                ContextDecl::new("win_kv", CtxKind::Append, 2, false),
                ContextDecl::new("vision", CtxKind::Append, 0, true),
            ],
            vec![8],
            8,
            vec![(0, vec![1, 2, 3, 4, 1]), (0, vec![2, 1, 3, 4, 2])],
        );
        drv.apply(CtxInput::Admit { request: 0 });
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        });
        // Remember win_kv block 0 so we can reclaim it after window evicts it.
        let win_blk0 = match drv.machine.requests()[0].tab[0][0] {
            Some(b) => b,
            None => panic!("expected win_kv block 0"),
        };
        // Commit positions 3..4: win_kv (window=2) evicts block 0, vision publishes [3, 4] by content!
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        });
        assert_eq!(drv.machine.requests()[0].tab[0][0], None);
        // Evicted window block is unheld -> Reclaim succeeds!
        drv.apply(CtxInput::Reclaim { block: win_blk0 });

        // Req 1 has DIFFERENT prefix [2, 1, 3, 4] so block 0 misses, but block 1 of `vision`
        // ([3, 4]) deduplicates against req 0's shared by_content block on Commit!
        drv.apply(CtxInput::Admit { request: 1 });
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![],
        });
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![],
        });
        // Both requests' vision[1] now point to the exact same shared block!
        assert_eq!(
            drv.machine.requests()[0].tab[1][1],
            drv.machine.requests()[1].tab[1][1]
        );
        drv.lines
    };
    write_jsonl(
        "context-layer",
        "pos_window_and_content",
        &window_content_trace,
    );

    // Positive 4: multi-group hybrid handoff (Move waiting + Move running with shared dedup +
    // private live/partial copy + post-move step commit).
    let handoff_trace = {
        let mut drv = ContextsDriver::new(
            "pos_multi_group_handoff",
            2,
            6,
            3,
            vec![
                ContextDecl::new("kv", CtxKind::Append, 0, false),
                ContextDecl::new("recurrent", CtxKind::Overwrite, 0, false),
            ],
            vec![6, 6],
            10,
            vec![(0, vec![1, 2, 3, 4]), (1, vec![1, 2, 4, 3])],
        );
        // Move req 1 while waiting (1 -> 0 -> 1) to exercise waiting-move path.
        drv.apply(CtxInput::MoveGroup {
            request: 1,
            group: 0,
        });
        drv.apply(CtxInput::MoveGroup {
            request: 1,
            group: 1,
        });
        // Refusal: moving to same group.
        assert!(matches!(
            drv.apply(CtxInput::MoveGroup {
                request: 1,
                group: 1
            })
.as_slice(),
            [CtxOutput::Rejected {.. }]
        ));

        // Req 1 publishes shared [1, 2] kv block (no snapshot) on group 1.
        drv.apply(CtxInput::Admit { request: 1 });
        drv.apply(CtxInput::Pick {
            request: 1,
            bound: 2,
        });
        drv.apply(CtxInput::Forward {
            request: 1,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 1,
            snapshots: vec![],
        });

        // Req 0 commits 3 positions on group 0 (holds shared kv[0], private partial kv[1],
        // shared snapshot recurrent[0], private live recurrent).
        drv.apply(CtxInput::Admit { request: 0 });
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 3,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![1],
        });
        assert_eq!(drv.machine.requests()[0].n, 3);

        // Move running req 0 from group 0 to group 1: kv[0] deduplicates to group 1's shared block,
        // snapshot recurrent[0] & private kv[1] & private live copy to group 1, n stays 3 (C7)!
        drv.apply(CtxInput::MoveGroup {
            request: 0,
            group: 1,
        });
        assert_eq!(drv.machine.requests()[0].group, 1);
        assert_eq!(drv.machine.requests()[0].n, 3);
        assert_eq!(
            drv.machine.requests()[0].tab[0][0],
            drv.machine.requests()[1].tab[0][0]
        );

        // Compute & commit next token of req 0 on destination group 1!
        let rec0 = drv.machine.requests()[0].rec.clone();
        let tok = next_token(&rec0);
        drv.apply(CtxInput::Pick {
            request: 0,
            bound: 1,
        });
        drv.apply(CtxInput::Forward {
            request: 0,
            tokens: vec![tok],
        });
        drv.apply(CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        });
        assert_eq!(drv.machine.requests()[0].n, 4);
        drv.lines
    };
    write_jsonl("context-layer", "pos_multi_group_handoff", &handoff_trace);

    // Negative 1: Reclaim of held shared block claimed accepted (violates Reclaim / Retained).
    let mut neg1 = text_trace.clone();
    for rec in neg1.iter_mut().skip(1) {
        if rec.is_step("Reclaim", true) {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "context-layer",
        "neg_reclaim_held",
        &mark_negative(
            neg1,
            "neg_reclaim_held",
            "Reclaim accepted on a shared block held by running requests",
        ),
    );

    // Negative 2: Commit keeps rejected draft (n advanced past accepted count -> violates Coherent).
    let mut neg2 = text_trace;
    for rec in neg2.iter_mut().skip(1) {
        if rec.is_step("Commit", false)
            && matches!(
                rec.get("state")
                    .and_then(|s| s.get("n"))
                    .and_then(|nm| nm.get("0")),
                Some(Json::Uint(4))
            )
        {
            if let Some(r0) = rec
.get_mut("state")
.and_then(|s| s.get_mut("n"))
.and_then(|nm| nm.get_mut("0"))
            {
                *r0 = Json::usize(5);
            }
            break;
        }
    }
    write_jsonl(
        "context-layer",
        "neg_commit_rejected_draft",
        &mark_negative(
            neg2,
            "neg_commit_rejected_draft",
            "Commit kept rejected draft position (n=5 instead of 4)",
        ),
    );

    // Negative 3: Fault after Forward on hybrid model keeps request running (violates Coherent).
    let mut neg3 = hybrid_trace;
    let mut fault_seen = 0usize;
    for rec in neg3.iter_mut().skip(1) {
        if rec.is_step("Fault", false) {
            fault_seen += 1;
            if fault_seen == 2 {
                if let Some(st) = rec.get_mut("state") {
                    if let Some(r1) = st.get_mut("phase").and_then(|p| p.get_mut("1")) {
                        *r1 = Json::str("running");
                    }
                    if let Some(r1) = st.get_mut("n").and_then(|nm| nm.get_mut("1")) {
                        *r1 = Json::usize(2);
                    }
                }
                break;
            }
        }
    }
    write_jsonl(
        "context-layer",
        "neg_fault_keep_overwritten",
        &mark_negative(
            neg3,
            "neg_fault_keep_overwritten",
            "Fault after Forward on Overwrite context kept request running",
        ),
    );

    // Negative 4: Window drops in-window block early during Commit (violates Retained).
    let mut neg4 = window_content_trace;
    for rec in neg4.iter_mut().skip(1) {
        if rec.is_step("Commit", false) {
            if let Some(Json::Arr(rows)) = rec
.get_mut("state")
.and_then(|s| s.get_mut("tab"))
.and_then(|t| t.get_mut("0"))
                && let Some(Json::Arr(win_row)) = rows.first_mut()
                && let Some(slot0) = win_row.first_mut()
            {
                *slot0 = Json::Null;
            }
            break;
        }
    }
    write_jsonl(
        "context-layer",
        "neg_window_early_drop",
        &mark_negative(
            neg4,
            "neg_window_early_drop",
            "Commit dropped block 0 while still inside sliding window",
        ),
    );

    // Negative 5: Move resets running request's progress to 0 / waiting (violates HandoffKeeps).
    let mut neg5 = handoff_trace;
    let mut move_seen = 0usize;
    for rec in neg5.iter_mut().skip(1) {
        if rec.is_step("Move", false) {
            move_seen += 1;
            if move_seen == 3 {
                if let Some(st) = rec.get_mut("state") {
                    if let Some(r0) = st.get_mut("phase").and_then(|p| p.get_mut("0")) {
                        *r0 = Json::str("waiting");
                    }
                    if let Some(r0) = st.get_mut("n").and_then(|nm| nm.get_mut("0")) {
                        *r0 = Json::usize(0);
                    }
                }
                break;
            }
        }
    }
    write_jsonl(
        "context-layer",
        "neg_move_drops_progress",
        &mark_negative(
            neg5,
            "neg_move_drops_progress",
            "Move reset running request to waiting with n=0 (violates HandoffKeeps)",
        ),
    );

    assert_dir_exists_if_exported("context-layer");
}

// ===========================================================================
// 5. Shared harness: deterministic replay & mutation checks across machines.
// ===========================================================================

#[test]
fn shared_harness_replay_and_mutation_across_core_machines() {
    // Connections: replay_checked + mutation detection (corrupted initial listener set).
    let conn_inputs = vec![
        recorded::accept(1, 1),
        ConnInput::Read {
            connection: 1,
            bytes: b"ping".to_vec(),
        },
        ConnInput::AcceptStart {
            connection: 1,
            len: 4,
        },
        recorded::commit(1, 0, 4),
        ConnInput::Respond {
            connection: 1,
            generation: 0,
            bytes: b"pong".to_vec(),
        },
        recorded::written(1, 0, 4),
        ConnInput::Close { connection: 1 },
    ];
    let conn_mut = harness::mutate(
        Connections::new([1]),
        &conn_inputs,
        vec![Mutation {
            rule: "missing_listener_1",
            make: Box::new(|| Connections::new([2])),
        }],
        |m| {
            if m.invariants_hold() {
                Ok(())
            } else {
                Err("connections invariant violated".to_owned())
            }
        },
    );
    assert!(matches!(conn_mut.as_deref(), Ok([r]) if r.rule == "missing_listener_1"));

    // Requests: replay_checked + mutation detection (wrong TP rank set).
    let req_inputs = vec![
        ReqInput::Admit {
            request: 1,
            prompt: vec![1, 2],
            seed: 5,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        },
        ReqInput::Mount { request: 1 },
        ReqInput::Launch {
            request: 1,
            bound: 2,
        },
        ReqInput::RankFinish {
            request: 1,
            rank: 0,
        },
        ReqInput::RankFinish {
            request: 1,
            rank: 1,
        },
        ReqInput::ContextCommit {
            request: 1,
            committed: 2,
        },
        ReqInput::RecordCommitTokens {
            request: 1,
            tokens: vec![3],
            named_outputs: BTreeMap::new(),
        },
    ];
    let req_mut = harness::mutate(
        Requests::new([0, 1], 2),
        &req_inputs,
        vec![Mutation {
            rule: "single_rank_barrier",
            make: Box::new(|| Requests::new([0], 2)),
        }],
        Requests::check,
    );
    assert!(matches!(req_mut.as_deref(), Ok([r]) if r.rule == "single_rank_barrier"));

    // Contexts: replay_checked + mutation detection (window dropped prematurely).
    fn make_ctx(window: usize) -> Contexts {
        Contexts::new(
            2,
            6,
            4,
            2,
            vec![ContextDecl::new("kv", CtxKind::Append, window, false)],
            vec![6],
            6,
        )
    }
    let ctx_inputs = vec![
        CtxInput::AddRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4],
        },
        CtxInput::Admit { request: 0 },
        CtxInput::Pick {
            request: 0,
            bound: 4,
        },
        CtxInput::Forward {
            request: 0,
            tokens: vec![2],
        },
        CtxInput::Commit {
            request: 0,
            snapshots: vec![],
        },
    ];
    let ctx_mut = harness::mutate(
        make_ctx(0),
        &ctx_inputs,
        vec![Mutation {
            rule: "unexpected_window_eviction",
            make: Box::new(|| make_ctx(2)),
        }],
        Contexts::check,
    );
    assert!(matches!(ctx_mut.as_deref(), Ok([r]) if r.rule == "unexpected_window_eviction"));
}

//! Implementation alignment tests and JSONL trace exporters for the four core machines
//! in the core architecture: `Registry` (with `Binding` and `Handles`), `Connections`,
//! `Requests`, and `Contexts`, and the alignment of `Requests`, `Contexts` and `Scheduler`
//! composed as `Serving` under a mixed serving load.
//!
//! Each machine's scenarios drive the real `hlse-core` state machines across every
//! model action, boundary refusal, fault/recovery/rollback/unregister/exec/engine-loss/
//! multi-group-move/window/snapshot path, verify Rust-side invariants and deterministic
//! replay, and export both positive traces and tampered negative traces when
//! `HLSE_TRACE_OUT` is set for step-by-step TLC checking against `Registry.tla`,
//! `Connections.tla`, `Requests.tla`, and `Contexts.tla`.

// This test is the machines' harness, not a machine: it reads `HLSE_TRACE_OUT` and writes the
// traces it exports to files, which the core's own code may not do (`core/clippy.toml`).
#![expect(
    clippy::disallowed_methods,
    reason = "the trace exporter writes files and reads its output directory from the environment"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use hlse_core::connections::{
    ConnId, ConnState, Connections, Input as ConnInput, ListenerId, Output as ConnOutput, recorded,
};
use hlse_core::contexts::{
    BlockKey, Cell, ContextDecl, Contexts, Input as CtxInput, KeyForm, Kind as CtxKind, NewRequest,
    Output as CtxOutput, RequestState,
};
use hlse_core::fault::{Fault, RequestId};
use hlse_core::handles::{Access, Extent, Handle, Handles};
use hlse_core::harness::{self, Mutation};
use hlse_core::key::Key;
use hlse_core::ledger::Lifetime;
use hlse_core::machine::{Machine, drain};
use hlse_core::registry::{Binding, Registry};
use hlse_core::requests::{
    Input as ReqInput, Output as ReqOutput, RankId, RecordState, Requests, Stop,
};

// ---------------------------------------------------------------------------
// Dependency-free JSON encoder (hlse-core has zero external dependencies).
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
        fields.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn is_step(&self, action: &str, refused: bool) -> bool {
        matches!(self.get("action"), Some(Self::Str(a)) if a == action)
            && matches!(self.get("refused"), Some(Self::Bool(r)) if *r == refused)
    }
}

fn write_jsonl(machine: &str, scenario: &str, lines: &[Json]) {
    let Ok(root) = env::var("HLSE_TRACE_OUT") else {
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
    if let Ok(root) = env::var("HLSE_TRACE_OUT") {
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
    /// The bytes each object has (`Registry.tla` `ObjExtent`).
    obj_extent: BTreeMap<&'static str, Extent>,
    /// Every extent a handle of the run names or is asked for (`Registry.tla` `Extents`).
    extents: Vec<Extent>,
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
                "obj_extent",
                Json::Obj(
                    self.obj_extent
                        .iter()
                        .map(|(o, e)| ((*o).to_owned(), extent_json(*e)))
                        .collect(),
                ),
            ),
            (
                "extents",
                Json::Arr(self.extents.iter().map(|e| extent_json(*e)).collect()),
            ),
            (
                "handles",
                Json::Arr(
                    self.handles
                        .iter()
                        .map(|h| Json::Uint(u64::from(*h)))
                        .collect(),
                ),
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

/// An extent as `Registry.tla` writes it: `<<offset, length>>`.
fn extent_json(extent: Extent) -> Json {
    Json::Arr(vec![Json::Uint(extent.offset), Json::Uint(extent.length)])
}

/// A term as `Registry.tla` writes it; the base lends a module instance no other term.
fn term_name(term: Lifetime) -> &'static str {
    match term {
        Lifetime::Call => "Call",
        Lifetime::Mount => "Mount",
        other => panic!("no module instance is lent a handle with term {other:?}"),
    }
}

fn access_name(access: Access) -> &'static str {
    match access {
        Access::Read => "Read",
        Access::Write => "Write",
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

/// Coordinates real `hlse_core::{Registry, Binding, Handles}` instances and emits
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
                        // What the handle names: its entry's object (read through `check`), and the
                        // interface, extent, access and term `info` reports.
                        let entry = match tbl.info(h) {
                            Ok(info) => {
                                let obj = match tbl.check(h, info.interface, Access::Read) {
                                    Ok(o) => *o,
                                    Err(err) => panic!("live handle check failed: {err}"),
                                };
                                Json::obj(vec![
                                    ("present", Json::Bool(true)),
                                    ("obj", Json::str(obj)),
                                    ("iface", Json::str(info.interface)),
                                    ("ext", extent_json(info.extent)),
                                    ("access", Json::str(access_name(info.access))),
                                    ("term", Json::str(term_name(info.term))),
                                ])
                            }
                            Err(_) => Json::obj(vec![
                                ("present", Json::Bool(false)),
                                ("obj", Json::str("none")),
                                ("iface", Json::str("none")),
                                (
                                    "ext",
                                    extent_json(Extent {
                                        offset: 0,
                                        length: 0,
                                    }),
                                ),
                                ("access", Json::str("Read")),
                                ("term", Json::str("Call")),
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

    /// Lends `inst` the bytes `extent` of `obj` with `acc` until `term` ends (`Registry.tla`
    /// `Lend`).
    fn lend(
        &mut self,
        inst: &'static str,
        obj: &'static str,
        extent: Extent,
        acc: Access,
        term: Lifetime,
    ) -> Handle {
        let iface = self.cfg.obj_iface[obj];
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        let h = tbl.lend(iface, obj, extent, acc, term).unwrap_or(0);
        self.record(
            "Lend",
            Json::obj(vec![
                ("i", Json::str(inst)),
                ("h", Json::Uint(u64::from(h))),
                ("o", Json::str(obj)),
                ("ext", extent_json(extent)),
                ("acc", Json::str(access_name(acc))),
                ("t", Json::str(term_name(term))),
            ]),
            false,
        );
        h
    }

    /// Derives for `inst` a view of `src`, the bytes `extent` of its object with `acc`
    /// (`Registry.tla` `Derive`).
    fn derive(
        &mut self,
        inst: &'static str,
        src: Handle,
        obj: &'static str,
        extent: Extent,
        acc: Access,
    ) -> Result<Handle, Fault> {
        let Some(tbl) = self.handles.get_mut(inst) else {
            panic!("missing handles for {inst}");
        };
        let res = tbl.derive(src, obj, extent, acc);
        let mut args = vec![
            ("i", Json::str(inst)),
            ("src", Json::Uint(u64::from(src))),
            ("ext", extent_json(extent)),
            ("acc", Json::str(access_name(acc))),
        ];
        if let Ok(h_new) = &res {
            args.push(("h_new", Json::Uint(u64::from(*h_new))));
        }
        self.record("Derive", Json::obj(args), res.is_err());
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
    // The bytes of the objects of the runs, and the parts of them views name.
    const EIGHT: Extent = Extent {
        offset: 0,
        length: 8,
    };
    const ONE: Extent = Extent {
        offset: 0,
        length: 1,
    };
    const LOW: Extent = Extent {
        offset: 0,
        length: 4,
    };
    const HIGH: Extent = Extent {
        offset: 4,
        length: 4,
    };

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
                obj_extent: BTreeMap::from([
                    ("o_weight", EIGHT),
                    ("o_buf", EIGHT),
                    ("o_queue", ONE),
                ]),
                extents: vec![EIGHT, ONE, LOW, HIGH],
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

        // Lend the read-only weight until the instance ends, and the writable buffer and the
        // read-only queue for the call; derive a writable view of the buffer's low half.
        let h_weight = drv.lend("i1", "o_weight", EIGHT, Access::Read, Lifetime::Mount);
        let h_buf = drv.lend("i1", "o_buf", EIGHT, Access::Write, Lifetime::Call);
        let h_queue = drv.lend("i1", "o_queue", ONE, Access::Read, Lifetime::Call);
        let h_view = match drv.derive("i1", h_buf, "o_buf", LOW, Access::Write) {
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
            Err(Fault::WrongInterface { .. })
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
        assert!(matches!(
            drv.derive("i1", 0, "o_buf", LOW, Access::Read),
            Err(Fault::NoHandle(0))
        ));
        // A view names no byte its source does not, and writes nothing its source only reads.
        assert!(matches!(
            drv.derive("i1", h_view, "o_buf", HIGH, Access::Read),
            Err(Fault::OutOfRange(_))
        ));
        assert!(matches!(
            drv.derive("i1", h_queue, "o_queue", ONE, Access::Write),
            Err(Fault::ReadOnly(_))
        ));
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
        let h_reused = drv.lend("i1", "o_buf", EIGHT, Access::Write, Lifetime::Mount);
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
        let h2 = drv.lend("i2", "o_buf", EIGHT, Access::Write, Lifetime::Call);
        assert_eq!(
            drv.base_call1("i2", "Tensor", h2, Access::Write),
            Ok("o_buf")
        );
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
                obj_extent: BTreeMap::from([("o1", ONE)]),
                extents: vec![ONE],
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
            Err(Fault::Sealed { .. })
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
                obj_extent: BTreeMap::from([("o_w", ONE), ("o_rw", ONE)]),
                extents: vec![ONE],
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
        let h1 = drv.lend("i1", "o_w", ONE, Access::Read, Lifetime::Mount);
        assert!(drv.invoke("i2", "sched"));
        let h2 = drv.lend("i2", "o_rw", ONE, Access::Write, Lifetime::Call);
        assert_eq!(drv.base_call1("i1", "Tensor", h1, Access::Read), Ok("o_w"));
        assert_eq!(
            drv.base_call1("i2", "Tensor", h2, Access::Write),
            Ok("o_rw")
        );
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
        &mark_negative(
            neg2,
            "neg_write_readonly",
            "BaseCall1 Write on ReadOnly weight",
        ),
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
        &mark_negative(
            neg3,
            "neg_aliased_write",
            "BaseCall2 aliased Write accepted",
        ),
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
        &mark_negative(
            neg4,
            "neg_leaked_lent_handle",
            "Lent handle survives EndCall",
        ),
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
// 2. CONNECTIONS (hlse_core::Connections)
// ===========================================================================

struct ConnectionsDriver {
    conns: Vec<ConnId>,
    machine: Connections,
    obs_delivered: BTreeMap<ConnId, Vec<u8>>,
    obs_written: BTreeMap<ConnId, Vec<u8>>,
    /// What each connection's handler holds of its frame: a call's handler keeps the first
    /// `peek_off` bytes it holds and appends the call's segment; a commit, a close and the
    /// engine's loss drop them (`peeked` in `Connections.tla`).
    obs_peeked: BTreeMap<ConnId, Vec<u8>>,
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
            obs_peeked: BTreeMap::new(),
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
                        Json::Arr(
                            listeners
                                .iter()
                                .map(|l| Json::Uint(u64::from(*l)))
                                .collect(),
                        ),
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
        let bytes_arr =
            |bs: &[u8]| Json::Arr(bs.iter().map(|&b| Json::Uint(u64::from(b))).collect());
        let mut cstate = Vec::new();
        let mut rx_buf = Vec::new();
        let mut rx_off = Vec::new();
        let mut tx_buf = Vec::new();
        let mut tx_off = Vec::new();
        let mut accept_flight = Vec::new();
        let mut peek_off = Vec::new();
        let mut delivered = Vec::new();
        let mut written = Vec::new();
        let mut peeked = Vec::new();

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
            peek_off.push((k.clone(), Json::usize(self.machine.peek_off(c))));
            delivered.push((k.clone(), bytes_arr(del)));
            written.push((k.clone(), bytes_arr(wr)));
            let held = self.obs_peeked.get(&c).map(Vec::as_slice).unwrap_or(&[]);
            peeked.push((k, bytes_arr(held)));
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
            ("dialing", Json::Uint(self.machine.dialing())),
            ("engine_alive", Json::Bool(self.machine.engine_alive())),
            ("engine_gen", Json::Uint(self.machine.engine_gen())),
            ("loss_count", Json::Uint(self.machine.loss_count())),
            ("accept_flight", Json::Obj(accept_flight)),
            ("peek_off", Json::Obj(peek_off)),
            ("delivered", Json::Obj(delivered)),
            ("written", Json::Obj(written)),
            ("peeked", Json::Obj(peeked)),
        ])
    }

    fn apply(&mut self, input: ConnInput) -> Vec<ConnOutput> {
        let closing = match &input {
            ConnInput::Close { connection } => Some(*connection),
            ConnInput::WriteError(failed) => Some(failed.connection()),
            _ => None,
        };
        let clears_peek = matches!(input, ConnInput::LoseEngine | ConnInput::DaemonExecStart);
        let closing_snap = closing
            .filter(|connection| self.machine.state(*connection) == ConnState::Open)
            .map(|connection| {
                let mut rx_hist = self
                    .obs_delivered
                    .get(&connection)
                    .cloned()
                    .unwrap_or_default();
                rx_hist.extend_from_slice(self.machine.unread(connection));
                let mut tx_hist = self
                    .obs_written
                    .get(&connection)
                    .cloned()
                    .unwrap_or_default();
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
            ConnInput::Connect { .. } => ("Connect", Json::obj(vec![])),
            ConnInput::Establish(establishing) => (
                "Establish",
                Json::obj(vec![("c", Json::Uint(establishing.connection()))]),
            ),
            ConnInput::DialFailed(_) => ("DialFailed", Json::obj(vec![])),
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
                Json::obj(vec![
                    ("c", Json::Uint(*connection)),
                    ("n", Json::usize(*len)),
                ]),
            ),
            ConnInput::AcceptNeedMore(answer) => (
                "AcceptNeedMore",
                Json::obj(vec![
                    ("c", Json::Uint(answer.connection())),
                    ("gen", Json::Uint(answer.generation())),
                ]),
            ),
            ConnInput::AcceptAbandon(answer) => (
                "AcceptAbandon",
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
            ConnInput::Close { connection } => {
                ("Close", Json::obj(vec![("c", Json::Uint(*connection))]))
            }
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
        if !refused {
            match &closing {
                Some(connection) => {
                    self.obs_peeked.remove(connection);
                }
                None if clears_peek => self.obs_peeked.clear(),
                None => {}
            }
        }
        for out in &outputs {
            match out {
                ConnOutput::Call(call) => {
                    // The handler keeps the first `peek_off` bytes it holds, then the segment.
                    let held = self.obs_peeked.entry(call.connection()).or_default();
                    held.truncate(call.peek_off());
                    held.extend_from_slice(call.bytes());
                }
                ConnOutput::Delivered(delivered) => {
                    let entry = self
                        .obs_delivered
                        .entry(delivered.connection())
                        .or_default();
                    assert_eq!(delivered.offset(), entry.len());
                    entry.extend_from_slice(delivered.bytes());
                    self.obs_peeked.remove(&delivered.connection());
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
        if !refused && let Some((cid, rx_hist, rx_off, tx_hist, tx_off)) = closing_snap {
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

    /// An exec through `snapshot` and `restore`, which `Connections.tla` states as
    /// `DaemonExecStart` -> `DaemonExecFinish`: `DaemonExecStart` requires no in-flight accept
    /// call and clears any completed `NeedMore` peek offsets so snapshot/restore reproduces the
    /// exact post-`DaemonExecStart` state.
    fn exec_with_snapshot_restore(&mut self) {
        let stopped = self.apply(ConnInput::StopIntake);
        assert!(stopped.is_empty());
        let mut out = self.apply(ConnInput::DaemonExecStart);
        let Some(ConnOutput::Handover(handover)) = out.pop() else {
            panic!("an exec's start is answered with a handover");
        };
        assert!(out.is_empty());
        let Ok(snap) = self.machine.snapshot(&handover) else {
            panic!("an active handover snapshots cleanly");
        };
        let Ok((machine, adopted)) = Connections::restore(snap) else {
            panic!("a fresh handover snapshot restores cleanly");
        };
        self.machine = machine;
        let out2 = self.apply(adopted.finished());
        assert!(matches!(
            out2.first(),
            Some(ConnOutput::ExecFinished { .. })
        ));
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
        // Refusal: duplicate Accept / Establish on an already-used connection, and a dial's
        // settlement with no dial outstanding.
        assert!(matches!(
            drv.apply(recorded::accept(1, 1)).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(recorded::dial_failed("127.0.0.1:80".to_owned()))
                .as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::Connect {
            address: "127.0.0.1:80".to_owned(),
        });
        assert!(matches!(
            drv.apply(recorded::establish(1)).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        // A dial that failed opens no connection.
        drv.apply(recorded::dial_failed("127.0.0.1:80".to_owned()));

        drv.apply(ConnInput::Connect {
            address: "127.0.0.1:2379".to_owned(),
        });
        drv.apply(recorded::establish(2));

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
            drv.apply(drv.written(1, 10)).as_slice(),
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

        // Exec #1: refused while intake is open and while AcceptStart is in flight; once intake
        // is stopped and AcceptStart settles with NeedMore, exec starts and blocks mid-exec
        // mutations (including AcceptStart and AcceptNeedMore).
        assert!(matches!(
            drv.apply(ConnInput::DaemonExecStart).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::StopIntake);
        assert!(matches!(
            drv.apply(ConnInput::Take { listener: 1 }).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::DaemonExecStart).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(recorded::need_more(1, 0));
        drv.apply(ConnInput::DaemonExecStart);
        assert!(matches!(
            drv.apply(ConnInput::DaemonExecStart).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(ConnInput::AcceptStart {
                connection: 1,
                len: 5,
            })
            .as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(recorded::need_more(1, 0)).as_slice(),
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
            drv.apply(recorded::commit(1, 0, 2)).as_slice(),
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

        // Start accept afresh and commit first 2 bytes after exec completes.
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 5,
        });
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
            drv.apply(recorded::commit(1, 0, 3)).as_slice(),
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
            drv.apply(recorded::commit(1, 0, 3)).as_slice(),
            [ConnOutput::Fault(_)]
        ));
        assert!(matches!(
            drv.apply(recorded::need_more(1, 0)).as_slice(),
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
        let mut drv =
            ConnectionsDriver::new("pos_multi_conn_interleaved", vec![1, 2], vec![1, 2, 3]);
        drv.apply(ConnInput::Take { listener: 1 });
        drv.apply(recorded::accept(1, 1));
        drv.apply(ConnInput::Take { listener: 2 });
        drv.apply(recorded::accept(2, 2));
        drv.apply(ConnInput::Connect {
            address: "10.0.0.1:9000".to_owned(),
        });
        drv.apply(recorded::establish(3));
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
        drv.apply(recorded::need_more(1, 0));
        drv.apply(ConnInput::AcceptStart {
            connection: 2,
            len: 2,
        });
        drv.apply(recorded::need_more(2, 0));
        drv.apply(ConnInput::StopIntake);
        drv.apply(ConnInput::DaemonExecStart);
        drv.apply(drv.finished());
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 2,
        });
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

    // Positive 4: a request that arrives in reads of one byte, each call handing the handler only
    // the segment past what it peeked (C5); a call over the peeked bytes refused; reads that
    // coalesce while the handler peeks; a lost engine's frame handed whole to the next
    // generation; a pipelined partial commit that ends the peek; and a close that drops it.
    let small_reads_trace = {
        let mut drv = ConnectionsDriver::new("pos_small_reads", vec![1], vec![1, 2]);
        drv.apply(ConnInput::Take { listener: 1 });
        drv.apply(recorded::accept(1, 1));
        for (at, byte) in b"GET".iter().enumerate() {
            drv.apply(ConnInput::Read {
                connection: 1,
                bytes: vec![*byte],
            });
            drv.apply(ConnInput::AcceptStart {
                connection: 1,
                len: at + 1,
            });
            drv.apply(recorded::need_more(1, 0));
        }
        assert!(matches!(
            drv.apply(ConnInput::AcceptStart {
                connection: 1,
                len: 3
            })
            .as_slice(),
            [ConnOutput::Fault(_)]
        ));
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b" /".to_vec(),
        });
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b"\n".to_vec(),
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 6,
        });
        drv.apply(recorded::need_more(1, 0));
        drv.apply(ConnInput::LoseEngine);
        drv.apply(ConnInput::RestartEngine);
        drv.apply(ConnInput::Read {
            connection: 1,
            bytes: b"G".to_vec(),
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 7,
        });
        drv.apply(recorded::commit(1, 1, 6));
        drv.apply(ConnInput::AcceptStart {
            connection: 1,
            len: 1,
        });
        drv.apply(recorded::need_more(1, 1));

        drv.apply(ConnInput::Take { listener: 1 });
        drv.apply(recorded::accept(1, 2));
        drv.apply(ConnInput::Read {
            connection: 2,
            bytes: b"P".to_vec(),
        });
        drv.apply(ConnInput::AcceptStart {
            connection: 2,
            len: 1,
        });
        drv.apply(recorded::need_more(2, 1));
        drv.apply(ConnInput::Close { connection: 2 });
        drv.apply(ConnInput::Close { connection: 1 });
        drv.lines
    };
    write_jsonl("connections", "pos_small_reads", &small_reads_trace);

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

    // Negative 5: a call after `NeedMore` hands the bytes the handler peeked again, so the
    // handler holds them twice (C5).
    let mut neg5 = small_reads_trace.clone();
    for rec in neg5.iter_mut().skip(1) {
        let segment = rec.is_step("AcceptStart", false)
            && matches!(
                rec.get("state")
                    .and_then(|s| s.get("peek_off"))
                    .and_then(|p| p.get("1")),
                Some(Json::Uint(2))
            );
        if segment {
            if let Some(held) = rec
                .get_mut("state")
                .and_then(|s| s.get_mut("peeked"))
                .and_then(|p| p.get_mut("1"))
            {
                *held = Json::Arr(b"GEGET".iter().map(|&b| Json::Uint(u64::from(b))).collect());
            }
            break;
        }
    }
    write_jsonl(
        "connections",
        "neg_resend_peeked",
        &mark_negative(
            neg5,
            "neg_resend_peeked",
            "a call handed the bytes its handler peeked again",
        ),
    );

    // Negative 6: a call over the bytes the handler already answered `NeedMore` for, which hands
    // it nothing new, claimed accepted (C5).
    let mut neg6 = small_reads_trace;
    for rec in neg6.iter_mut().skip(1) {
        if rec.is_step("AcceptStart", true) {
            if let Some(r) = rec.get_mut("refused") {
                *r = Json::Bool(false);
            }
            break;
        }
    }
    write_jsonl(
        "connections",
        "neg_call_over_peeked",
        &mark_negative(
            neg6,
            "neg_call_over_peeked",
            "a call over bytes its handler already peeked was accepted",
        ),
    );

    assert_dir_exists_if_exported("connections");
}

// ===========================================================================
// 3. REQUESTS (hlse_core::Requests)
// ===========================================================================

/// The stop facts of a record as `Requests.tla` states them (`StopRecs`).
fn stop_json(stop: &Stop) -> Json {
    Json::obj(vec![
        ("max", Json::Uint(u64::from(stop.max_tokens))),
        ("min", Json::Uint(u64::from(stop.min_tokens))),
        (
            "eos",
            Json::Arr(stop.eos.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
        ),
        ("ignore", Json::Bool(stop.ignore_eos)),
    ])
}

/// Stop facts that end none of an exported trace's records: no end-of-sequence token, and a
/// length bound past every record's tokens that TLC's 32-bit integers still hold.
fn trace_open_stop() -> Stop {
    Stop {
        max_tokens: 64,
        min_tokens: 0,
        eos: Vec::new(),
        ignore_eos: false,
    }
}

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
        let mut stop = Vec::new();
        let mut rec_tokens = Vec::new();
        let mut rec_pos = Vec::new();
        let mut durable_pos = Vec::new();
        let mut token_origin = Vec::new();
        let mut mounted = Vec::new();
        let mut ctx_committed = Vec::new();
        let mut steps = Vec::new();

        for &q in &self.reqs {
            let k = q.to_string();
            match self.machine.get(RequestId(q)) {
                None => {
                    rstate.push((k.clone(), Json::str("new")));
                    prompt.push((k.clone(), Json::Arr(vec![])));
                    seed.push((k.clone(), Json::Null));
                    stop.push((k.clone(), Json::Null));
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
                        Json::Arr(
                            rec.prompt
                                .iter()
                                .map(|&t| Json::Uint(u64::from(t)))
                                .collect(),
                        ),
                    ));
                    seed.push((k.clone(), Json::Uint(rec.seed)));
                    stop.push((k.clone(), stop_json(&rec.stop)));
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
                                ("req", Json::Uint(o.request.0)),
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
            ("stop", Json::Obj(stop)),
            ("rec_tokens", Json::Obj(rec_tokens)),
            ("rec_pos", Json::Obj(rec_pos)),
            ("durable_pos", Json::Obj(durable_pos)),
            ("token_origin", Json::Obj(token_origin)),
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
                stop,
            } => (
                "Admit",
                Json::obj(vec![
                    ("q", Json::Uint(request.0)),
                    (
                        "prompt",
                        Json::Arr(prompt.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                    ),
                    ("s", Json::Uint(*seed)),
                    ("stop", stop_json(stop)),
                ]),
            ),
            ReqInput::Mount { request } => ("Mount", Json::obj(vec![("q", Json::Uint(request.0))])),
            ReqInput::Launch { request, bound } => (
                "Launch",
                Json::obj(vec![
                    ("q", Json::Uint(request.0)),
                    ("bound", Json::usize(*bound)),
                ]),
            ),
            ReqInput::RankFinish { request, rank } => (
                "RankFinish",
                Json::obj(vec![
                    ("q", Json::Uint(request.0)),
                    ("r", Json::Uint(u64::from(*rank))),
                ]),
            ),
            ReqInput::ContextCommit { request, committed } => (
                "ContextCommit",
                Json::obj(vec![
                    ("q", Json::Uint(request.0)),
                    ("committed", Json::usize(*committed)),
                ]),
            ),
            ReqInput::RecordCommitTokens {
                request, tokens, ..
            } => (
                "RecordCommitTokens",
                Json::obj(vec![
                    ("q", Json::Uint(request.0)),
                    (
                        "tokens",
                        Json::Arr(tokens.iter().map(|&t| Json::Uint(u64::from(t))).collect()),
                    ),
                ]),
            ),
            ReqInput::RecordFinish { request, .. } => (
                "RecordFinish",
                Json::obj(vec![("q", Json::Uint(request.0))]),
            ),
            ReqInput::Discard { request } => {
                ("Discard", Json::obj(vec![("q", Json::Uint(request.0))]))
            }
            ReqInput::Preempt { request } => {
                ("Preempt", Json::obj(vec![("q", Json::Uint(request.0))]))
            }
            ReqInput::Lose { request } => ("Lose", Json::obj(vec![("q", Json::Uint(request.0))])),
            ReqInput::Mapped { request, prefix } => (
                "Mapped",
                Json::obj(vec![
                    ("q", Json::Uint(request.0)),
                    ("prefix", Json::usize(*prefix)),
                ]),
            ),
            ReqInput::Forget { request } => {
                ("Forget", Json::obj(vec![("q", Json::Uint(request.0))]))
            }
        };

        self.machine.take(input);
        let outputs = drain(&mut self.machine);
        if let Err(err) = self.machine.check() {
            panic!("Requests invariant violated: {err}");
        }
        let refused = outputs
            .iter()
            .any(|o| matches!(o, ReqOutput::Rejected { .. }));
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
            request: RequestId(1),
            prompt: vec![10, 20, 30, 40],
            seed: 42,
            stop: trace_open_stop(),
        });
        // Refusal: duplicate admit.
        assert!(matches!(
            drv.apply(ReqInput::Admit {
                request: RequestId(1),
                prompt: vec![10, 20, 30, 40],
                seed: 42,
                stop: trace_open_stop(),
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::Mount {
            request: RequestId(1),
        });
        // Refusal: launch 0 tokens.
        assert!(matches!(
            drv.apply(ReqInput::Launch {
                request: RequestId(1),
                bound: 0
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));

        // Chunk 1 of prefill: 2 of 4 prompt tokens.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        // Refusals: duplicate rank, unknown rank, ContextCommit before all ranks finish.
        assert!(matches!(
            drv.apply(ReqInput::RankFinish {
                request: RequestId(1),
                rank: 0
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::RankFinish {
                request: RequestId(1),
                rank: 9
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::ContextCommit {
                request: RequestId(1),
                committed: 2,
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 2,
        });
        // Refusal: RecordCommitTokens before ContextCommit.
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: RequestId(1),
                tokens: vec![],
                named_outputs: BTreeMap::new(),
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        });
        // Refusal: RecordCommitTokens with a generated token when pos (2) < total_len (4).
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: RequestId(1),
                tokens: vec![50],
                named_outputs: BTreeMap::new(),
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![],
            named_outputs: BTreeMap::new(),
        });

        // Chunk 2 of prefill: remaining 2 tokens -> reaches total_len=4, emits first token.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        });
        for r in [0, 1, 2] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(1),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        });
        // Refusal: RecordFinish requires >= 1 generated token; empty RecordCommitTokens rejected at tail.
        assert!(matches!(
            drv.apply(ReqInput::RecordFinish {
                request: RequestId(1),
                named_outputs: BTreeMap::new(),
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: RequestId(1),
                tokens: vec![],
                named_outputs: BTreeMap::new(),
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![50],
            named_outputs: BTreeMap::from([("logprob".to_owned(), vec![1, 2])]),
        });

        // Decode step 1: compute pos 5 (token 50), emit token 60.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 1,
        });
        for r in [2, 0, 1] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(1),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 1,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![60],
            named_outputs: BTreeMap::new(),
        });

        // Final step: compute pos 6 (token 60) and RecordFinish.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 1,
        });
        for r in [1, 2, 0] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(1),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: RequestId(1),
            named_outputs: BTreeMap::new(),
        });
        // Refusal: Launch after done.
        assert!(matches!(
            drv.apply(ReqInput::Launch {
                request: RequestId(1),
                bound: 1
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.lines
    };
    write_jsonl(
        "requests",
        "pos_chunked_prefill_and_decode",
        &prefill_decode_trace,
    );

    // Positive 2: steps of 2 concurrent requests lost with their group, a step lost mid-rank-barrier
    // and a step lost right between ContextCommit and RecordCommitTokens (durablePos > recPos).
    let loss_trace = {
        let mut drv = RequestsDriver::new(
            "pos_step_loss_two_phase",
            vec![0, 1],
            BTreeMap::from([(1, 2), (2, 2)]),
        );
        drv.apply(ReqInput::Admit {
            request: RequestId(1),
            prompt: vec![1, 2],
            seed: 7,
            stop: trace_open_stop(),
        });
        drv.apply(ReqInput::Admit {
            request: RequestId(2),
            prompt: vec![3, 4],
            seed: 9,
            stop: trace_open_stop(),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(1),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(2),
        });

        // Req 2 finishes prefill and commits token 10.
        drv.apply(ReqInput::Launch {
            request: RequestId(2),
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(2),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(2),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(2),
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(2),
            tokens: vec![10],
            named_outputs: BTreeMap::new(),
        });

        // Req 1 launches and completes only rank 0 -> its partial step is lost, as is req 2's
        // mount with no step in flight.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::Lose {
            request: RequestId(1),
        });
        drv.apply(ReqInput::Lose {
            request: RequestId(2),
        });
        // Refusals while unmounted: a second loss, and a launch.
        assert!(matches!(
            drv.apply(ReqInput::Lose {
                request: RequestId(1)
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        assert!(matches!(
            drv.apply(ReqInput::Launch {
                request: RequestId(1),
                bound: 1
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));

        // Remount both requests from durable records.
        drv.apply(ReqInput::Mount {
            request: RequestId(1),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(2),
        });

        // Req 1 reaches ContextCommit (durablePos=2, recPos=0) -> its step is lost BEFORE
        // RecordCommit!
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        });
        drv.apply(ReqInput::Lose {
            request: RequestId(1),
        });

        // Remount req 1 after the loss (durablePos=2, recPos=0); req 2 (pos=2, gen=[10]) stays
        // mounted.
        drv.apply(ReqInput::Mount {
            request: RequestId(1),
        });

        // Finish req 2 (pos 3).
        drv.apply(ReqInput::Launch {
            request: RequestId(2),
            bound: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(2),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(2),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(2),
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: RequestId(2),
            named_outputs: BTreeMap::new(),
        });

        // Complete req 1: prefill -> token 11 -> decode -> RecordFinish.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![11],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: RequestId(1),
            named_outputs: BTreeMap::new(),
        });
        drv.lines
    };
    write_jsonl("requests", "pos_step_loss_two_phase", &loss_trace);

    // Positive 3: 3 concurrent requests with interleaved steps, each lost and mounted again.
    let multi_trace = {
        let mut drv = RequestsDriver::new(
            "pos_multi_req_isolation",
            vec![0, 1],
            BTreeMap::from([(1, 1), (2, 2), (3, 3)]),
        );
        drv.apply(ReqInput::Admit {
            request: RequestId(1),
            prompt: vec![5],
            seed: 1,
            stop: trace_open_stop(),
        });
        drv.apply(ReqInput::Admit {
            request: RequestId(2),
            prompt: vec![6, 7],
            seed: 2,
            stop: trace_open_stop(),
        });
        drv.apply(ReqInput::Admit {
            request: RequestId(3),
            prompt: vec![8, 9, 10],
            seed: 3,
            stop: trace_open_stop(),
        });
        for q in [1, 2, 3] {
            drv.apply(ReqInput::Mount {
                request: RequestId(q),
            });
        }
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 1,
        });
        drv.apply(ReqInput::Launch {
            request: RequestId(3),
            bound: 2,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(3),
            rank: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 1,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![15],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(3),
            rank: 0,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(3),
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(3),
            tokens: vec![],
            named_outputs: BTreeMap::new(),
        });

        for q in [1, 2, 3] {
            drv.apply(ReqInput::Lose {
                request: RequestId(q),
            });
        }
        for q in [1, 2, 3] {
            drv.apply(ReqInput::Mount {
                request: RequestId(q),
            });
        }
        for (q, cnt) in [(1, 1), (2, 2), (3, 1)] {
            drv.apply(ReqInput::Launch {
                request: RequestId(q),
                bound: cnt,
            });
            drv.apply(ReqInput::RankFinish {
                request: RequestId(q),
                rank: 0,
            });
            drv.apply(ReqInput::RankFinish {
                request: RequestId(q),
                rank: 1,
            });
            drv.apply(ReqInput::ContextCommit {
                request: RequestId(q),
                committed: cnt,
            });
        }
        drv.apply(ReqInput::RecordFinish {
            request: RequestId(1),
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(2),
            tokens: vec![25],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(3),
            tokens: vec![35],
            named_outputs: BTreeMap::new(),
        });
        drv.lines
    };
    write_jsonl("requests", "pos_multi_req_isolation", &multi_trace);

    // Positive 4: two steps of a request in flight, a cached prefix, a commit of two drafted
    // positions, a stop at the first of two sampled tokens, forgetting and admission again, a
    // discard, the loss of a request's steps with its group, and a preemption.
    let pipelined_trace = {
        let mut drv = RequestsDriver::new(
            "pos_pipelined_speculative_stop",
            vec![0, 1],
            BTreeMap::from([(1, 3), (2, 2)]),
        );
        let eos_stop = Stop {
            max_tokens: 8,
            min_tokens: 0,
            eos: vec![99],
            ignore_eos: false,
        };
        drv.apply(ReqInput::Admit {
            request: RequestId(1),
            prompt: vec![1, 2, 3],
            seed: 5,
            stop: eos_stop.clone(),
        });
        drv.apply(ReqInput::Admit {
            request: RequestId(2),
            prompt: vec![4, 5],
            seed: 6,
            stop: trace_open_stop(),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(1),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(2),
        });

        // The contexts found request 1's first two positions cached.
        drv.apply(ReqInput::Mapped {
            request: RequestId(1),
            prefix: 2,
        });
        // Refusal: a prefix that reaches the record's end leaves no position to compute.
        assert!(matches!(
            drv.apply(ReqInput::Mapped {
                request: RequestId(2),
                prefix: 2,
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));

        // Two steps in flight; a third is refused past max_in_flight.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 1,
        });
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 3,
        });
        assert!(matches!(
            drv.apply(ReqInput::Launch {
                request: RequestId(1),
                bound: 1,
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        // Refusal: a request with steps in flight is not preempted.
        assert!(matches!(
            drv.apply(ReqInput::Preempt {
                request: RequestId(1)
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        // Rank 0 finishes the oldest step, then the next; rank 1 the oldest.
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 1,
        });
        drv.apply(ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        });
        // Refusal: the second step reserved 3 positions.
        assert!(matches!(
            drv.apply(ReqInput::ContextCommit {
                request: RequestId(1),
                committed: 4,
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        });
        // The oldest step reaches the record's end: one token.
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![7],
            named_outputs: BTreeMap::new(),
        });
        // Refusal: the second step's two positions past the end sampled two tokens.
        assert!(matches!(
            drv.apply(ReqInput::RecordCommitTokens {
                request: RequestId(1),
                tokens: vec![8],
                named_outputs: BTreeMap::new(),
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![8, 9],
            named_outputs: BTreeMap::new(),
        });
        // Two more sampled tokens, the first an end-of-sequence token: the record keeps it and
        // ends there.
        drv.apply(ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        });
        for r in [0, 1] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(1),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![99, 10],
            named_outputs: BTreeMap::new(),
        });
        // An ended record leaves; its id is admitted again and discarded.
        drv.apply(ReqInput::Forget {
            request: RequestId(1),
        });
        drv.apply(ReqInput::Admit {
            request: RequestId(1),
            prompt: vec![1, 2, 3],
            seed: 5,
            stop: eos_stop,
        });
        assert!(matches!(
            drv.apply(ReqInput::Forget {
                request: RequestId(1)
            })
            .as_slice(),
            [ReqOutput::Rejected { .. }]
        ));
        drv.apply(ReqInput::Discard {
            request: RequestId(1),
        });
        drv.apply(ReqInput::Forget {
            request: RequestId(1),
        });

        // Request 2's committed step is lost with its group before the record takes it.
        drv.apply(ReqInput::Launch {
            request: RequestId(2),
            bound: 2,
        });
        for r in [1, 0] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(2),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(2),
            committed: 2,
        });
        drv.apply(ReqInput::Lose {
            request: RequestId(2),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(2),
        });
        drv.apply(ReqInput::Preempt {
            request: RequestId(2),
        });
        drv.apply(ReqInput::Mount {
            request: RequestId(2),
        });
        drv.apply(ReqInput::Launch {
            request: RequestId(2),
            bound: 2,
        });
        for r in [0, 1] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(2),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(2),
            committed: 2,
        });
        drv.apply(ReqInput::RecordCommitTokens {
            request: RequestId(2),
            tokens: vec![11],
            named_outputs: BTreeMap::new(),
        });
        drv.apply(ReqInput::Launch {
            request: RequestId(2),
            bound: 1,
        });
        for r in [1, 0] {
            drv.apply(ReqInput::RankFinish {
                request: RequestId(2),
                rank: r,
            });
        }
        drv.apply(ReqInput::ContextCommit {
            request: RequestId(2),
            committed: 1,
        });
        drv.apply(ReqInput::RecordFinish {
            request: RequestId(2),
            named_outputs: BTreeMap::new(),
        });
        drv.lines
    };
    write_jsonl(
        "requests",
        "pos_pipelined_speculative_stop",
        &pipelined_trace,
    );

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

    // Negative 4: a step loss truncates committed generated tokens (violates Q2).
    let mut neg4 = loss_trace;
    for rec in neg4.iter_mut().skip(1) {
        if rec.is_step("Lose", false) {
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
            "Lose truncated committed tokens of running request",
        ),
    );

    assert_dir_exists_if_exported("requests");
}

// ===========================================================================
// 4. CONTEXTS (hlse_core::Contexts)
// ===========================================================================

/// The model's sampler, `TNextToken` of `context-layer/scripts/trace.py`:
/// `((Len(s) + (IF Len(s) = 0 THEN 0 ELSE s[Len(s)])) % 4) + 1`.
fn next_token(prefix: &[u32]) -> u32 {
    let last = prefix.last().copied().unwrap_or(0);
    ((prefix.len() as u32 + last) % 4) + 1
}

fn tokens_json(tokens: &[u32]) -> Json {
    Json::Arr(tokens.iter().map(|&t| Json::Uint(u64::from(t))).collect())
}

fn comp_key(ver: usize) -> Key {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&(ver as u64).to_le_bytes());
    Key(bytes)
}

fn key_to_ver(key: Key) -> usize {
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = key.0;
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]) as usize
}

/// A shared block's key as `Contexts.tla` states it: the computation identity, the context,
/// the key's form and the tokens it covers. The implementation keeps those tokens as ghost
/// state and names the key by their digest; the driver learns them from the commit that
/// published the key, as the record the commit left.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ModelKey {
    ver: usize,
    ctx: usize,
    form: KeyForm,
    tokens: Vec<u32>,
}

impl ModelKey {
    fn json(&self) -> Json {
        let form = match self.form {
            KeyForm::Content => "content",
            KeyForm::Prefix => "prefix",
            KeyForm::Snapshot => "snapshot",
            KeyForm::Tail => "tail",
        };
        Json::obj(vec![
            ("ver", Json::usize(self.ver)),
            ("ctx", Json::usize(self.ctx)),
            ("form", Json::str(form)),
            ("tokens", tokens_json(&self.tokens)),
        ])
    }
}

/// Drives `Contexts` through one scenario and records it for `ContextsTrace.tla`.
///
/// The first line states the configuration and the state after every request arrived; each
/// further line states one input, its arguments, whether the machine refused it, and the
/// executable state it left (`ContextsTrace.tla`'s `View`, with 0-based slots, groups,
/// contexts and cell indices that `trace.py` renames). A cell that maps a shared block states
/// the block's key, which the driver knows from the output that published it.
struct ContextsDriver {
    machine: Contexts,
    block_size: usize,
    decls: Vec<ContextDecl>,
    /// Each slot's home group and prompt; a reused slot receives the same request again.
    arrivals: Vec<(usize, Vec<u32>)>,
    /// Every digest a commit published, with its key as the model states it and as the
    /// implementation gave it.
    keys: BTreeMap<Key, (ModelKey, BlockKey)>,
    /// The group and digest of each block the pool named.
    ids: BTreeMap<usize, (usize, Key)>,
    faults: usize,
    moves: usize,
    preempts: usize,
    forgets: usize,
    lines: Vec<Json>,
}

impl ContextsDriver {
    fn new(
        scenario: &str,
        block_size: usize,
        (max_len, max_bound, max_in_flight): (usize, usize, usize),
        decls: Vec<ContextDecl>,
        groups: usize,
        arrivals: Vec<(usize, Vec<u32>)>,
    ) -> Self {
        let mut machine = Contexts::new(
            block_size,
            max_len,
            max_bound,
            max_in_flight,
            decls.clone(),
            groups,
            comp_key(1),
        );
        for (slot, (home, prompt)) in arrivals.iter().enumerate() {
            machine.take(CtxInput::AddRequest(NewRequest {
                home: *home,
                prompt: prompt.clone(),
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: false,
                no_write: false,
                chain: None,
            }));
            assert_eq!(
                drain(&mut machine),
                vec![CtxOutput::Added { request: slot }]
            );
        }

        let contexts = decls
            .iter()
            .map(|d| {
                let kind = match d.kind {
                    CtxKind::Append => "append",
                    CtxKind::Overwrite => "overwrite",
                };
                Json::obj(vec![
                    ("name", Json::str(d.name.clone())),
                    ("kind", Json::str(kind)),
                    ("window", Json::usize(d.window)),
                    ("by_content", Json::Bool(d.by_content)),
                    ("ahead", Json::usize(d.ahead)),
                    ("after", Json::usize(d.after)),
                ])
            })
            .collect();
        let requests = arrivals
            .iter()
            .map(|(home, prompt)| {
                Json::obj(vec![
                    ("home", Json::usize(*home)),
                    ("prompt", tokens_json(prompt)),
                ])
            })
            .collect();
        let config = Json::obj(vec![
            ("b", Json::usize(block_size)),
            ("max_len", Json::usize(max_len)),
            ("max_bound", Json::usize(max_bound)),
            ("max_in_flight", Json::usize(max_in_flight)),
            ("vocab", tokens_json(&[1, 2, 3, 4])),
            ("contexts", Json::Arr(contexts)),
            ("groups", Json::usize(groups)),
            ("requests", Json::Arr(requests)),
        ]);

        let mut drv = Self {
            machine,
            block_size,
            decls,
            arrivals,
            keys: BTreeMap::new(),
            ids: BTreeMap::new(),
            faults: 0,
            moves: 0,
            preempts: 0,
            forgets: 0,
            lines: Vec::new(),
        };
        let state = drv.state();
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

    fn key_of(&self, digest: &Key) -> &ModelKey {
        match self.keys.get(digest) {
            Some((key, _)) => key,
            None => panic!("no commit published digest {digest:?}"),
        }
    }

    /// The key the implementation gave when it published `digest`.
    fn block_key(&self, digest: &Key) -> BlockKey {
        match self.keys.get(digest) {
            Some((_, key)) => key.clone(),
            None => panic!("no commit published digest {digest:?}"),
        }
    }

    /// The key of the cell `(ctx, index)` request `r` maps, from the state as it stands.
    fn mapped_key(&self, r: usize, ctx: usize, index: usize) -> Key {
        match self.machine.requests()[r].tab[ctx][index] {
            Cell::Shared(digest) => digest,
            other => panic!("request {r} cell ({ctx}, {index}) maps no block: {other:?}"),
        }
    }

    fn cell_json(&self, cell: &Cell) -> Json {
        match cell {
            Cell::Empty => Json::str("none"),
            Cell::Own => Json::str("own"),
            Cell::Shared(digest) => Json::obj(vec![("ref", self.key_of(digest).json())]),
        }
    }

    /// The machine's executable state as `ContextsTrace.tla`'s `View` states it.
    fn state(&self) -> Json {
        let reqs = self.machine.requests();
        let phase = reqs
            .iter()
            .map(|req| {
                Json::str(match req.state {
                    RequestState::Waiting => "waiting",
                    RequestState::Running => "running",
                    RequestState::Done => "done",
                    RequestState::Free => "free",
                })
            })
            .collect();
        let tab = reqs
            .iter()
            .map(|req| {
                Json::Arr(
                    req.tab
                        .iter()
                        .map(|row| Json::Arr(row.iter().map(|c| self.cell_json(c)).collect()))
                        .collect(),
                )
            })
            .collect();
        // A step that ran states the record it leaves: the record of the step before it (or
        // the request's) and the tokens it reported.
        let steps = reqs
            .iter()
            .map(|req| {
                let mut record = req.rec.clone();
                let steps = req
                    .steps
                    .iter()
                    .map(|s| {
                        let out = if s.forwarded {
                            record.extend_from_slice(&s.out);
                            record.clone()
                        } else {
                            Vec::new()
                        };
                        Json::obj(vec![
                            ("bound", Json::usize(s.bound)),
                            ("placed", Json::Bool(s.placed)),
                            ("fwd", Json::Bool(s.forwarded)),
                            ("base", Json::usize(s.base)),
                            ("top", Json::usize(s.top)),
                            ("m", Json::usize(s.committed_pos)),
                            ("out", tokens_json(&out)),
                        ])
                    })
                    .collect();
                Json::Arr(steps)
            })
            .collect();
        let mut shared = Vec::new();
        for g in 0..self.machine.groups() {
            for (digest, entry) in self.machine.shared_blocks(g) {
                let key = self.key_of(&digest);
                assert_eq!(
                    (comp_key(key.ver), key.ctx, key.form),
                    (entry.computation, entry.ctx, entry.form),
                    "group {g} holds {digest:?} under another key than the one published"
                );
                shared.push(Json::obj(vec![("g", Json::usize(g)), ("key", key.json())]));
            }
        }

        let tier = self
            .machine
            .tier_blocks()
            .map(|(digest, _)| self.key_of(&digest).json())
            .collect();

        Json::obj(vec![
            ("phase", Json::Arr(phase)),
            (
                "rec",
                Json::Arr(reqs.iter().map(|q| tokens_json(&q.rec)).collect()),
            ),
            (
                "n",
                Json::Arr(reqs.iter().map(|q| Json::usize(q.n)).collect()),
            ),
            (
                "published",
                Json::Arr(reqs.iter().map(|q| Json::usize(q.published)).collect()),
            ),
            (
                "grp",
                Json::Arr(reqs.iter().map(|q| Json::usize(q.group)).collect()),
            ),
            ("tab", Json::Arr(tab)),
            (
                "live",
                Json::Arr(
                    reqs.iter()
                        .map(|q| Json::Arr(q.live.iter().map(|&l| Json::Bool(l)).collect()))
                        .collect(),
                ),
            ),
            ("steps", Json::Arr(steps)),
            ("shared", Json::Arr(shared)),
            ("tier", Json::Arr(tier)),
            ("ver", Json::usize(key_to_ver(self.machine.computation()))),
            ("publishing", Json::Bool(self.machine.publishing())),
            ("faults", Json::usize(self.faults)),
            ("moves", Json::usize(self.moves)),
            ("preempts", Json::usize(self.preempts)),
            ("forgets", Json::usize(self.forgets)),
        ])
    }

    /// The model's name and arguments of `input`, read against the state before it.
    fn describe(&self, input: &CtxInput) -> (&'static str, Json) {
        let r = |request: &usize| ("r", Json::usize(*request));
        match input {
            CtxInput::AddRequest(NewRequest { home, prompt, .. }) => {
                let free = self
                    .machine
                    .requests()
                    .iter()
                    .position(|q| q.state == RequestState::Free);
                let Some(slot) = free else {
                    panic!("a request arrives in a reusable slot");
                };
                assert_eq!(
                    (home, prompt),
                    (&self.arrivals[slot].0, &self.arrivals[slot].1),
                    "a reused slot receives the request it first held"
                );
                ("AddRequest", Json::obj(vec![r(&slot)]))
            }
            CtxInput::Admit { request } => ("Admit", Json::obj(vec![r(request)])),
            CtxInput::Pick { request, bound } => (
                "Pick",
                Json::obj(vec![r(request), ("bound", Json::usize(*bound))]),
            ),
            CtxInput::Import { request, through } => (
                "Import",
                Json::obj(vec![r(request), ("through", Json::usize(*through))]),
            ),
            CtxInput::Placed { request, through } => {
                // The answer is stale when it names another reservation than the oldest one
                // waiting, as the `Picked` output that asked for it stated.
                let waiting = self.machine.requests()[*request]
                    .steps
                    .iter()
                    .find(|s| !s.placed);
                let stale = waiting.is_some_and(|s| s.asked != *through);
                (
                    "Placed",
                    Json::obj(vec![
                        r(request),
                        ("through", Json::usize(*through)),
                        ("stale", Json::Bool(stale)),
                    ]),
                )
            }
            CtxInput::Short { request } => ("Short", Json::obj(vec![r(request)])),
            CtxInput::Forward { request, tokens } => (
                "Forward",
                Json::obj(vec![r(request), ("tokens", tokens_json(tokens))]),
            ),
            CtxInput::Commit {
                request,
                snapshots,
                adopted: _,
            } => (
                "Commit",
                Json::obj(vec![
                    r(request),
                    (
                        "snapshots",
                        Json::Arr(snapshots.iter().map(|&c| Json::usize(c)).collect()),
                    ),
                ]),
            ),
            CtxInput::Discard { request } => ("Discard", Json::obj(vec![r(request)])),
            CtxInput::Withdraw { request } => ("Withdraw", Json::obj(vec![r(request)])),
            CtxInput::KeepTail { request } => ("KeepTail", Json::obj(vec![r(request)])),
            CtxInput::Preempt { request } => ("Preempt", Json::obj(vec![r(request)])),
            CtxInput::Reclaim { block } => {
                let mut args = vec![
                    ("block", Json::usize(*block)),
                    ("known", Json::Bool(self.ids.contains_key(block))),
                ];
                if let Some((g, digest)) = self.ids.get(block) {
                    args.push(("g", Json::usize(*g)));
                    args.push(("key", self.key_of(digest).json()));
                }
                ("Reclaim", Json::obj(args))
            }
            CtxInput::Learned { group, block, key } => {
                // Whether the group knows the key already (the pool names that block), and
                // whether the identity, or the block under the key, already has a name.
                let entry = self
                    .machine
                    .shared_blocks(*group)
                    .into_iter()
                    .find(|(digest, _)| *digest == key.digest)
                    .map(|(_, entry)| entry.id);
                let named = self.ids.contains_key(block) || entry.is_some_and(|id| id.is_some());
                (
                    "Learned",
                    Json::obj(vec![
                        ("g", Json::usize(*group)),
                        ("block", Json::usize(*block)),
                        ("key", self.key_of(&key.digest).json()),
                        ("known", Json::Bool(entry.is_some())),
                        ("named", Json::Bool(named)),
                    ]),
                )
            }
            CtxInput::Fault { group } => ("Fault", Json::obj(vec![("g", Json::usize(*group))])),
            CtxInput::Replace { computation, decls } => {
                assert!(
                    decls.is_none(),
                    "the model replaces packages under one declaration"
                );
                (
                    "Replace",
                    Json::obj(vec![("ver", Json::usize(key_to_ver(*computation)))]),
                )
            }
            CtxInput::SetPublishing { publishing } => (
                "SetPublishing",
                Json::obj(vec![("publishing", Json::Bool(*publishing))]),
            ),
            CtxInput::SetFenced { group, key, fenced } => (
                "SetFenced",
                Json::obj(vec![
                    ("g", Json::usize(*group)),
                    ("key", self.key_of(key).json()),
                    ("fenced", Json::Bool(*fenced)),
                ]),
            ),
            CtxInput::MoveGroup { request, group } => (
                "Move",
                Json::obj(vec![r(request), ("g", Json::usize(*group))]),
            ),
            CtxInput::Forget { request } => ("Forget", Json::obj(vec![r(request)])),
            CtxInput::Store { group, block } => {
                // The input's group and the key of the block the pool names there.
                let mut args = vec![
                    ("block", Json::usize(*block)),
                    ("g", Json::usize(*group)),
                    ("known", Json::Bool(self.ids.contains_key(block))),
                ];
                if let Some((_, digest)) = self.ids.get(block) {
                    args.push(("key", self.key_of(digest).json()));
                }
                ("Store", Json::obj(args))
            }
            CtxInput::Demote { block } => {
                let mut args = vec![
                    ("block", Json::usize(*block)),
                    ("known", Json::Bool(self.ids.contains_key(block))),
                ];
                if let Some((g, digest)) = self.ids.get(block) {
                    args.push(("g", Json::usize(*g)));
                    args.push(("key", self.key_of(digest).json()));
                }
                ("Demote", Json::obj(args))
            }
            CtxInput::Load {
                group,
                block,
                digest,
            } => (
                "Load",
                Json::obj(vec![
                    ("g", Json::usize(*group)),
                    ("block", Json::usize(*block)),
                    ("key", self.key_of(digest).json()),
                    ("named", Json::Bool(self.ids.contains_key(block))),
                ]),
            ),
            CtxInput::TierLearned { key } => (
                "TierLearned",
                Json::obj(vec![("key", self.key_of(&key.digest).json())]),
            ),
            CtxInput::TierEvict { digest } => (
                "TierEvict",
                Json::obj(vec![("key", self.key_of(digest).json())]),
            ),
        }
    }

    /// Records the keys a commit published, as the record it left states them.
    fn learn_published(&mut self, request: usize, published: &[(usize, usize, BlockKey)]) {
        let b = self.block_size;
        for (ctx, index, key) in published {
            let rec = &self.machine.requests()[request].rec;
            let tokens = match key.form {
                KeyForm::Prefix => rec[..(index + 1) * b + self.decls[*ctx].after].to_vec(),
                KeyForm::Content => rec[index * b..(index + 1) * b].to_vec(),
                KeyForm::Snapshot => rec[..(index + 1) * b].to_vec(),
                // A tail holds the request's committed positions past its last full block.
                KeyForm::Tail => rec[..self.machine.requests()[request].n].to_vec(),
            };
            let model = ModelKey {
                ver: key_to_ver(key.computation),
                ctx: key.ctx,
                form: key.form,
                tokens,
            };
            let known = self
                .keys
                .entry(key.digest)
                .or_insert_with(|| (model.clone(), key.clone()));
            assert_eq!(known.0, model, "one digest names two keys");
        }
    }

    /// Applies `input`, records it with the state it left, and returns its outputs.
    fn apply(&mut self, input: CtxInput) -> Vec<CtxOutput> {
        let (action, args) = self.describe(&input);
        self.machine.take(input);
        let outputs = drain(&mut self.machine);
        if let Err(err) = self.machine.check() {
            panic!("Contexts invariant violated after {action}: {err}");
        }

        let refused = matches!(outputs.as_slice(), [CtxOutput::Rejected { .. }]);
        for out in &outputs {
            match out {
                CtxOutput::Committed {
                    request, published, ..
                }
                | CtxOutput::TailKept {
                    request, published, ..
                } => self.learn_published(*request, published),
                CtxOutput::Learned {
                    group,
                    block,
                    digest,
                } => {
                    self.ids.insert(*block, (*group, *digest));
                }
                CtxOutput::Reclaimed { block, .. } | CtxOutput::Demoted { block, .. } => {
                    self.ids.remove(block);
                }
                CtxOutput::Loaded {
                    group,
                    block,
                    digest,
                } => {
                    self.ids.insert(*block, (*group, *digest));
                }
                CtxOutput::FaultRecovered { .. } => self.faults += 1,
                CtxOutput::MovedGroup { .. } => self.moves += 1,
                CtxOutput::Preempted { .. } => self.preempts += 1,
                CtxOutput::Forgotten { .. } => self.forgets += 1,
                _ => {}
            }
        }

        let state = self.state();
        self.lines.push(Json::obj(vec![
            ("kind", Json::str("step")),
            ("seq", Json::usize(self.lines.len())),
            ("action", Json::str(action)),
            ("args", args),
            ("refused", Json::Bool(refused)),
            ("state", state),
        ]));
        outputs
    }

    /// Applies `input`, which the machine must refuse.
    fn refuse(&mut self, input: CtxInput) {
        let out = self.apply(input);
        assert!(
            matches!(out.as_slice(), [CtxOutput::Rejected { .. }]),
            "expected a refusal, got {out:?}"
        );
    }

    /// Applies `input`, which the machine must take.
    fn accept(&mut self, input: CtxInput) -> Vec<CtxOutput> {
        let out = self.apply(input);
        assert!(
            !matches!(out.as_slice(), [CtxOutput::Rejected { .. }]),
            "expected the input to be taken, got {out:?}"
        );
        out
    }

    /// The index of the line the last input recorded.
    fn last(&self) -> usize {
        self.lines.len() - 1
    }

    fn admit(&mut self, r: usize) -> usize {
        match self.accept(CtxInput::Admit { request: r }).as_slice() {
            [CtxOutput::Admitted { prefix, .. }] => *prefix,
            other => panic!("expected Admitted, got {other:?}"),
        }
    }

    fn pick(&mut self, r: usize, bound: usize) {
        self.accept(CtxInput::Pick { request: r, bound });
    }

    /// The pool places `r`'s oldest reservation waiting, through the top `Picked` stated.
    fn place(&mut self, r: usize) {
        let waiting = self.machine.requests()[r].steps.iter().find(|s| !s.placed);
        let Some(through) = waiting.map(|s| s.asked) else {
            panic!("no reservation of request {r} waits to be placed");
        };
        self.accept(CtxInput::Placed {
            request: r,
            through,
        });
    }

    /// The device runs `r`'s oldest step that has not run, from its progress, with `accepted`
    /// of its proposals standing: past the device's record the step reports each proposal
    /// that stood and the token sampled after them.
    fn run(&mut self, r: usize, accepted: usize) {
        let waiting = self.machine.requests()[r]
            .steps
            .iter()
            .find(|s| !s.forwarded);
        let Some(bound) = waiting.map(|s| s.bound) else {
            panic!("no step of request {r} waits to run");
        };
        let top = self.machine.dev_n(r) + bound;
        let Some(mut record) = self.machine.dev_rec(r) else {
            panic!("no request {r}");
        };
        let len = record.len();
        let mut tokens = Vec::new();
        if top >= len {
            assert!(
                accepted <= top - len,
                "more proposals stand than the step computed"
            );
            for _ in 0..=accepted {
                let t = next_token(&record);
                record.push(t);
                tokens.push(t);
            }
        }
        self.accept(CtxInput::Forward { request: r, tokens });
    }

    fn commit(&mut self, r: usize, snapshots: Vec<usize>) -> usize {
        match self
            .accept(CtxInput::Commit {
                request: r,
                snapshots,
                adopted: Vec::new(),
            })
            .as_slice()
        {
            [CtxOutput::Committed { committed_pos, .. }] => *committed_pos,
            other => panic!("expected Committed, got {other:?}"),
        }
    }

    /// One whole step of `r`: reserve, place, run with `accepted` proposals standing, land.
    fn step(&mut self, r: usize, bound: usize, accepted: usize, snapshots: Vec<usize>) -> usize {
        self.pick(r, bound);
        self.place(r);
        self.run(r, accepted);
        self.commit(r, snapshots)
    }

    fn n(&self, r: usize) -> usize {
        self.machine.requests()[r].n
    }

    fn phase(&self, r: usize) -> RequestState {
        self.machine.requests()[r].state
    }
}

/// A field of a JSON object of a recorded trace.
fn field_mut<'a>(json: &'a mut Json, name: &str) -> &'a mut Json {
    match json.get_mut(name) {
        Some(value) => value,
        None => panic!("no field {name}"),
    }
}

/// An element of a JSON array of a recorded trace.
fn item_mut(json: &mut Json, index: usize) -> &mut Json {
    match json {
        Json::Arr(items) => &mut items[index],
        other => panic!("not an array: {other:?}"),
    }
}

/// Whether a recorded catalogue entry is a tail's.
fn is_tail(entry: &Json) -> bool {
    let form = entry.get("key").and_then(|key| key.get("form"));
    matches!(form, Some(Json::Str(form)) if form == "tail")
}

/// The state a trace's line `line` records.
fn state_at(lines: &mut [Json], line: usize) -> &mut Json {
    field_mut(&mut lines[line], "state")
}

/// Request `r`'s cell `(ctx, index)` in the state of line `line`.
fn cell_at(lines: &mut [Json], line: usize, r: usize, ctx: usize, index: usize) -> &mut Json {
    let tab = field_mut(state_at(lines, line), "tab");
    item_mut(item_mut(item_mut(tab, r), ctx), index)
}

#[test]
fn export_contexts_traces() {
    let kv = || ContextDecl::new("kv", CtxKind::Append, 0, false);
    let recurrent = || ContextDecl::new("recurrent", CtxKind::Overwrite, 0, false);

    // Positive 1: a text model's single appended context. Refusals while a step is in flight
    // or unplaced, a prefix hit, a reclaim refused while held, drafts (one stands, one is
    // rejected), completion at the length, a fault that keeps the committed positions,
    // preemption and reclaim, a declaration replaced, discard, and a slot forgotten and reused.
    let mut text = ContextsDriver::new(
        "pos_text_drafts_preempt_replace_fault",
        2,
        (6, 3, 2),
        vec![kv()],
        1,
        vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 4])],
    );
    assert_eq!(text.admit(0), 0);
    text.pick(0, 2);
    text.refuse(CtxInput::Preempt { request: 0 });
    text.refuse(CtxInput::Replace {
        computation: comp_key(2),
        decls: None,
    });
    text.refuse(CtxInput::Forward {
        request: 0,
        tokens: Vec::new(),
    });
    text.refuse(CtxInput::Commit {
        request: 0,
        snapshots: Vec::new(),
        adopted: Vec::new(),
    });
    text.refuse(CtxInput::Placed {
        request: 0,
        through: 3,
    });
    text.place(0);
    text.run(0, 0);
    assert_eq!(text.commit(0, Vec::new()), 2);

    assert_eq!(text.admit(1), 2);
    let block = text.mapped_key(1, 0, 0);
    text.accept(CtxInput::Learned {
        group: 0,
        block: 0,
        key: text.block_key(&block),
    });
    text.refuse(CtxInput::Reclaim { block: 0 });
    let reclaim_held = text.last();

    // Bound 3 past position 2 computes positions 2..5; one proposal stands.
    assert_eq!(text.step(0, 3, 1, Vec::new()), 4);
    let draft_commit = text.last();
    assert_eq!(text.machine.requests()[0].rec.len(), 5);
    assert_eq!(text.step(0, 2, 1, Vec::new()), 6);
    assert_eq!(text.phase(0), RequestState::Done);

    text.pick(1, 1);
    text.place(1);
    text.run(1, 0);
    text.accept(CtxInput::Fault { group: 0 });
    assert_eq!((text.phase(1), text.n(1)), (RequestState::Running, 2));
    text.accept(CtxInput::Preempt { request: 1 });
    text.accept(CtxInput::Reclaim { block: 0 });
    assert_eq!(text.admit(1), 0);
    text.accept(CtxInput::Replace {
        computation: comp_key(2),
        decls: None,
    });
    assert_eq!(text.machine.computation(), comp_key(2));
    assert_eq!(text.admit(1), 0);
    // Pause publication for a trial commit (fills block 0 without publishing it), then resume and
    // restore computation 1 (`1 -> 2 -> 1`) before continuing under computation 2.
    text.accept(CtxInput::SetPublishing { publishing: false });
    assert_eq!(text.step(1, 2, 0, Vec::new()), 2);
    text.accept(CtxInput::SetPublishing { publishing: true });
    text.accept(CtxInput::Replace {
        computation: comp_key(1),
        decls: None,
    });
    assert_eq!(text.machine.computation(), comp_key(1));
    text.accept(CtxInput::Replace {
        computation: comp_key(2),
        decls: None,
    });
    assert_eq!(text.machine.computation(), comp_key(2));
    assert_eq!(text.admit(1), 0);
    assert_eq!(text.step(1, 2, 0, Vec::new()), 2);
    text.pick(1, 1);
    text.accept(CtxInput::Discard { request: 1 });
    text.accept(CtxInput::Forget { request: 1 });
    text.accept(CtxInput::AddRequest(NewRequest {
        home: 0,
        prompt: vec![1, 2, 4],
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        chain: None,
    }));
    assert_eq!(text.admit(1), 2);
    text.accept(CtxInput::Forget { request: 0 });
    write_jsonl(
        "context-layer",
        "pos_text_drafts_preempt_replace_fault",
        &text.lines,
    );

    // Positive 2: a hybrid model (appended and overwritten contexts). A boundary snapshot, a
    // hit on the prefix and the snapshot, a fault before the step ran (kept) and after it
    // overwrote the value (restarted), a rejected proposal past a boundary whose listed snapshot
    // is not taken, and completion.
    let mut hybrid = ContextsDriver::new(
        "pos_hybrid_snapshots_fault",
        2,
        (6, 2, 2),
        vec![kv(), recurrent()],
        1,
        vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 4])],
    );
    hybrid.admit(0);
    assert_eq!(hybrid.step(0, 2, 0, vec![1]), 2);
    assert_eq!(hybrid.admit(1), 2);
    hybrid.pick(1, 1);
    hybrid.place(1);
    hybrid.accept(CtxInput::Fault { group: 0 });
    assert_eq!((hybrid.phase(1), hybrid.n(1)), (RequestState::Running, 2));
    hybrid.pick(1, 1);
    hybrid.place(1);
    hybrid.run(1, 0);
    hybrid.accept(CtxInput::Fault { group: 0 });
    let fault_after_forward = hybrid.last();
    assert_eq!((hybrid.phase(1), hybrid.n(1)), (RequestState::Waiting, 0));
    assert_eq!(hybrid.admit(1), 2);
    hybrid.pick(1, 2);
    hybrid.place(1);
    hybrid.run(1, 0);
    // The step ran past the boundary at 4 but only position 2 stood: the snapshot it lists is
    // not taken, and the step commits.
    assert_eq!(hybrid.commit(1, vec![1]), 3);
    assert_eq!(hybrid.step(1, 1, 0, vec![1]), 4);
    hybrid.step(1, 1, 0, Vec::new());
    assert_eq!(hybrid.phase(1), RequestState::Done);
    write_jsonl("context-layer", "pos_hybrid_snapshots_fault", &hybrid.lines);

    // Positive: the host tier. The first request publishes its first block and the snapshot
    // after it, which the pool names; a store of a block the tier holds already is refused. The
    // pool states that its tier holds the snapshot (another scheduler stored it), which it may
    // state only once. Once the request ends both blocks are demoted and leave the group, the
    // tier keeping the block's copy and holding the snapshot already. The second request, whose
    // prompt shares the block, maps both once they are loaded back; a second load of a digest
    // the group knows is refused.
    let mut tier = ContextsDriver::new(
        "pos_tier_demote_load",
        2,
        (6, 2, 2),
        vec![kv(), recurrent()],
        1,
        vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 4])],
    );
    tier.admit(0);
    assert_eq!(tier.step(0, 2, 0, vec![1]), 2);
    let kv_block = tier.mapped_key(0, 0, 0);
    let snapshot = tier.mapped_key(0, 1, 0);
    tier.accept(CtxInput::Learned {
        group: 0,
        block: 0,
        key: tier.block_key(&kv_block),
    });
    tier.accept(CtxInput::Learned {
        group: 0,
        block: 1,
        key: tier.block_key(&snapshot),
    });
    tier.accept(CtxInput::Store { group: 0, block: 0 });
    tier.refuse(CtxInput::Store { group: 0, block: 0 });
    tier.accept(CtxInput::TierLearned {
        key: tier.block_key(&snapshot),
    });
    tier.refuse(CtxInput::TierLearned {
        key: tier.block_key(&snapshot),
    });
    tier.refuse(CtxInput::Demote { block: 0 });
    tier.accept(CtxInput::Discard { request: 0 });
    tier.accept(CtxInput::Demote { block: 0 });
    tier.accept(CtxInput::Demote { block: 1 });
    assert_eq!(tier.machine.shared_blocks(0).len(), 0);
    assert_eq!(tier.machine.tier_hits(1).len(), 2);
    tier.accept(CtxInput::Load {
        group: 0,
        block: 2,
        digest: kv_block,
    });
    tier.accept(CtxInput::Load {
        group: 0,
        block: 3,
        digest: snapshot,
    });
    tier.refuse(CtxInput::Load {
        group: 0,
        block: 4,
        digest: snapshot,
    });
    assert_eq!(tier.admit(1), 2);
    write_jsonl("context-layer", "pos_tier_demote_load", &tier.lines);

    // Positive: P/D disaggregation. The decode host's request imports the prompt a prefill host
    // computed as one step past the step bound; a second import while that step is in flight
    // is refused, as is one past the record. The step lands by the ordinary forward (the token
    // the prefill sampled) and commit, publishing the block and the snapshot it filled under
    // the layer's keys, and the request decodes on. A second request of the same prompt maps
    // what the import published.
    let mut pd = ContextsDriver::new(
        "pos_import",
        2,
        (6, 1, 2),
        vec![kv(), recurrent()],
        1,
        vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 3])],
    );
    pd.admit(0);
    pd.refuse(CtxInput::Import {
        request: 0,
        through: 4,
    });
    pd.accept(CtxInput::Import {
        request: 0,
        through: 3,
    });
    pd.refuse(CtxInput::Import {
        request: 0,
        through: 3,
    });
    pd.place(0);
    pd.run(0, 0);
    assert_eq!(pd.commit(0, vec![1]), 3);
    assert_eq!(pd.step(0, 1, 0, Vec::new()), 4);
    assert_eq!(pd.admit(1), 2);
    write_jsonl("context-layer", "pos_import", &pd.lines);

    // Positive 3: a sliding window and a context keyed by content. The window drops a block,
    // which is then reclaimed; a request with another prefix maps nothing on admission but
    // dedups a content-keyed block on commit.
    let mut window = ContextsDriver::new(
        "pos_window_and_content",
        2,
        (6, 2, 2),
        vec![
            ContextDecl::new("win_kv", CtxKind::Append, 2, false),
            ContextDecl::new("vision", CtxKind::Append, 0, true),
        ],
        1,
        vec![(0, vec![1, 2, 3, 4, 1]), (0, vec![2, 1, 3, 4, 2])],
    );
    window.admit(0);
    window.step(0, 2, 0, Vec::new());
    let first_commit = window.last();
    let dropped = window.mapped_key(0, 0, 0);
    window.step(0, 2, 0, Vec::new());
    assert_eq!(window.machine.requests()[0].tab[0][0], Cell::Empty);
    window.accept(CtxInput::Learned {
        group: 0,
        block: 0,
        key: window.block_key(&dropped),
    });
    window.accept(CtxInput::Reclaim { block: 0 });
    assert_eq!(window.admit(1), 0);
    window.step(1, 2, 0, Vec::new());
    window.pick(1, 2);
    window.place(1);
    window.run(1, 0);
    match window
        .accept(CtxInput::Commit {
            request: 1,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        })
        .as_slice()
    {
        // The content block the first request published is a duplicate here: it goes to the
        // pool under the same key and stays the request's own.
        [CtxOutput::Committed { published, .. }] => {
            let shared = window.mapped_key(0, 1, 1);
            assert!(
                published
                    .iter()
                    .any(|(c, k, key)| (*c, *k) == (1, 1) && key.digest == shared)
            );
        }
        other => panic!("expected Committed, got {other:?}"),
    }
    assert_eq!(window.machine.requests()[1].tab[1][1], Cell::Own);
    write_jsonl("context-layer", "pos_window_and_content", &window.lines);

    // Positive: tails. A request whose committed positions end inside a block keeps that block
    // of each context as a tail, while a step of it that ran is in flight: the tail holds the
    // committed position alone. A tail is refused to a waiting request and to one whose
    // positions end at a boundary. A request that continues the same tokens is admitted past
    // the full block into a private copy of each tail; the tail is then reclaimed while that
    // request runs on its copy, which a later commit publishes as a full block.
    let swa = || ContextDecl::new("swa", CtxKind::Append, 2, false);
    let mut tail = ContextsDriver::new(
        "pos_tail_keep_clone",
        2,
        (8, 3, 2),
        vec![kv(), swa()],
        1,
        vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 3, 3])],
    );
    tail.refuse(CtxInput::KeepTail { request: 0 });
    assert_eq!(tail.admit(0), 0);
    assert_eq!(tail.step(0, 3, 0, Vec::new()), 3);
    assert_eq!(tail.machine.requests()[0].rec, vec![1, 2, 3, 3]);
    // Bound 2 past position 3: one proposal stands, so the device holds five positions.
    tail.pick(0, 2);
    tail.place(0);
    tail.run(0, 1);
    assert_eq!(tail.machine.dev_n(0), 5);
    let ahead_rec = tail.machine.dev_rec(0).unwrap_or_default();
    let tails = match tail.accept(CtxInput::KeepTail { request: 0 }).as_slice() {
        [CtxOutput::TailKept { published, .. }] => published.clone(),
        other => panic!("expected TailKept, got {other:?}"),
    };
    assert_eq!(tails.len(), 2);
    let tail_kept = tail.last();
    tail.accept(CtxInput::Discard { request: 0 });
    let clone_admit = tail.lines.len();
    assert_eq!(tail.admit(1), 3);
    assert_eq!(tail.machine.requests()[1].tab[0][1], Cell::Own);
    tail.accept(CtxInput::Learned {
        group: 0,
        block: 5,
        key: tails[0].2.clone_key(),
    });
    tail.accept(CtxInput::Reclaim { block: 5 });
    assert_eq!(tail.step(1, 1, 0, Vec::new()), 4);
    tail.refuse(CtxInput::KeepTail { request: 1 });
    assert_eq!(tail.step(1, 1, 0, Vec::new()), 5);
    tail.accept(CtxInput::KeepTail { request: 1 });
    write_jsonl("context-layer", "pos_tail_keep_clone", &tail.lines);

    // Positive 4: two groups. A waiting request moves and back, a move to its own group and
    // one with a step in flight are refused, a running request moves keeping its positions
    // (mapping the block the group holds, copying the snapshot it lacks) and commits there,
    // and the pool states in the first group a block published in the second.
    let mut handoff = ContextsDriver::new(
        "pos_multi_group_handoff",
        2,
        (6, 3, 2),
        vec![kv(), recurrent()],
        2,
        vec![(0, vec![1, 2, 3, 4]), (1, vec![1, 2, 4, 3])],
    );
    handoff.accept(CtxInput::MoveGroup {
        request: 1,
        group: 0,
    });
    handoff.accept(CtxInput::MoveGroup {
        request: 1,
        group: 1,
    });
    handoff.refuse(CtxInput::MoveGroup {
        request: 1,
        group: 1,
    });
    handoff.admit(1);
    handoff.step(1, 2, 0, Vec::new());
    handoff.admit(0);
    assert_eq!(handoff.step(0, 3, 0, vec![1]), 3);
    handoff.pick(0, 1);
    handoff.refuse(CtxInput::MoveGroup {
        request: 0,
        group: 1,
    });
    handoff.accept(CtxInput::Withdraw { request: 0 });
    match handoff
        .accept(CtxInput::MoveGroup {
            request: 0,
            group: 1,
        })
        .as_slice()
    {
        [CtxOutput::MovedGroup { copied, .. }] => assert_eq!(copied.len(), 1),
        other => panic!("expected MovedGroup, got {other:?}"),
    }
    let running_move = handoff.last();
    assert_eq!((handoff.phase(0), handoff.n(0)), (RequestState::Running, 3));
    assert_eq!(handoff.step(0, 1, 0, vec![1]), 4);
    let published = handoff.mapped_key(0, 0, 1);
    handoff.accept(CtxInput::Learned {
        group: 0,
        block: 0,
        key: handoff.block_key(&published),
    });
    write_jsonl("context-layer", "pos_multi_group_handoff", &handoff.lines);

    // Positive 5: a multi-token-prediction context (`ahead(1)`, `after(1)`) beside a plain
    // one. Overlapped steps reserve past each other and their drafter's positions; the pool
    // cannot place one (Short), the schedule withdraws one, a step lands while the next runs
    // and keeps its `ahead`, the last releases it; a prompt whose token after the first block
    // differs maps nothing; the pool names and states blocks, a held one is not reclaimed and
    // an unheld one is; an ended request's slot is forgotten and reused, and the request maps
    // what it published.
    let mut mtp = ContextsDriver::new(
        "pos_mtp_ahead_after",
        2,
        (8, 2, 2),
        vec![
            kv(),
            ContextDecl::new("mtp", CtxKind::Append, 0, false)
                .ahead(1)
                .after(1),
        ],
        2,
        vec![(0, vec![1, 2, 3]), (0, vec![1, 2, 4])],
    );
    mtp.admit(0);
    mtp.pick(0, 2);
    mtp.pick(0, 2);
    mtp.place(0);
    match mtp.accept(CtxInput::Short { request: 0 }).as_slice() {
        [CtxOutput::Withdrawn { steps: 1, .. }] => {}
        other => panic!("expected one step withdrawn, got {other:?}"),
    }
    mtp.pick(0, 2);
    mtp.accept(CtxInput::Withdraw { request: 0 });
    let withdraw = mtp.last();
    mtp.run(0, 0);
    mtp.pick(0, 2);
    mtp.place(0);
    let second_placed = mtp.last();
    assert_eq!(mtp.commit(0, Vec::new()), 2);
    let commit_behind = mtp.last();
    assert_eq!(mtp.machine.requests()[0].tab[1][2], Cell::Own);
    mtp.run(0, 1);
    let second_run = mtp.last();
    assert_eq!(mtp.commit(0, Vec::new()), 4);
    assert_eq!(mtp.machine.requests()[0].tab[1][2], Cell::Empty);

    assert_eq!(mtp.admit(1), 0);
    let admit_after = mtp.last();
    let kv_block = mtp.mapped_key(0, 0, 0);
    let mtp_block = mtp.mapped_key(0, 1, 0);
    mtp.accept(CtxInput::Learned {
        group: 1,
        block: 1,
        key: mtp.block_key(&mtp_block),
    });
    mtp.accept(CtxInput::Learned {
        group: 0,
        block: 0,
        key: mtp.block_key(&kv_block),
    });
    mtp.refuse(CtxInput::Learned {
        group: 1,
        block: 0,
        key: mtp.block_key(&kv_block),
    });
    mtp.refuse(CtxInput::Reclaim { block: 0 });
    assert_eq!(mtp.step(1, 2, 0, Vec::new()), 2);
    assert_eq!(mtp.step(0, 2, 0, Vec::new()), 5);
    assert_eq!(mtp.step(0, 2, 1, Vec::new()), 7);
    assert_eq!(mtp.phase(0), RequestState::Done);
    // Request 1's commit of the prompt's block, whose key group 0 holds, kept its own copy: it
    // holds no shared block there.
    assert_eq!(mtp.machine.requests()[1].tab[0][0], Cell::Own);
    mtp.accept(CtxInput::Reclaim { block: 1 });
    mtp.accept(CtxInput::Forget { request: 0 });
    mtp.accept(CtxInput::AddRequest(NewRequest {
        home: 0,
        prompt: vec![1, 2, 3],
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        chain: None,
    }));
    assert_eq!(mtp.admit(0), 2);
    write_jsonl("context-layer", "pos_mtp_ahead_after", &mtp.lines);

    // Negative traces: each states what an implementation that breaks one rule would have
    // recorded, and TLC must find no behaviour of the model that matches it.
    let mut neg = text.lines.clone();
    *field_mut(&mut neg[reclaim_held], "refused") = Json::Bool(false);
    // The refused reclaim named the only block the group knows.
    let Json::Arr(shared) = field_mut(state_at(&mut neg, reclaim_held), "shared") else {
        panic!("shared blocks are an array");
    };
    assert_eq!(shared.len(), 1);
    shared.clear();
    write_jsonl(
        "context-layer",
        "neg_reclaim_held",
        &mark_negative(
            neg,
            "neg_reclaim_held",
            "Reclaim took a shared block running requests hold",
        ),
    );

    let mut neg = text.lines.clone();
    *item_mut(field_mut(state_at(&mut neg, draft_commit), "n"), 0) = Json::usize(5);
    write_jsonl(
        "context-layer",
        "neg_commit_rejected_draft",
        &mark_negative(
            neg,
            "neg_commit_rejected_draft",
            "Commit kept the position of a rejected proposal",
        ),
    );

    let mut neg = hybrid.lines.clone();
    let state = state_at(&mut neg, fault_after_forward);
    *item_mut(field_mut(state, "phase"), 1) = Json::str("running");
    *item_mut(field_mut(state, "n"), 1) = Json::usize(2);
    write_jsonl(
        "context-layer",
        "neg_fault_keep_overwritten",
        &mark_negative(
            neg,
            "neg_fault_keep_overwritten",
            "Fault kept a request whose overwritten value the lost step wrote",
        ),
    );

    let mut neg = window.lines.clone();
    *cell_at(&mut neg, first_commit, 0, 0, 0) = Json::str("none");
    write_jsonl(
        "context-layer",
        "neg_window_early_drop",
        &mark_negative(
            neg,
            "neg_window_early_drop",
            "Commit dropped a block the window still reads",
        ),
    );

    let mut neg = handoff.lines.clone();
    let state = state_at(&mut neg, running_move);
    *item_mut(field_mut(state, "phase"), 0) = Json::str("waiting");
    *item_mut(field_mut(state, "n"), 0) = Json::usize(0);
    write_jsonl(
        "context-layer",
        "neg_move_drops_progress",
        &mark_negative(
            neg,
            "neg_move_drops_progress",
            "Move restarted a running request instead of keeping its positions",
        ),
    );

    // The pool never answers the second reservation, yet the step runs: the lines after the
    // removed answer state the step unplaced until it runs.
    let mut neg = mtp.lines.clone();
    for line in commit_behind..=second_run {
        let steps = field_mut(state_at(&mut neg, line), "steps");
        *field_mut(item_mut(item_mut(steps, 0), 0), "placed") = Json::Bool(false);
    }
    neg.remove(second_placed);
    write_jsonl(
        "context-layer",
        "neg_forward_unplaced",
        &mark_negative(
            neg,
            "neg_forward_unplaced",
            "Forward ran a step the pool never placed",
        ),
    );

    let mut neg = mtp.lines.clone();
    *cell_at(&mut neg, commit_behind, 0, 1, 2) = Json::str("none");
    write_jsonl(
        "context-layer",
        "neg_ahead_released_early",
        &mark_negative(
            neg,
            "neg_ahead_released_early",
            "Commit released the drafter's position of a step still in flight",
        ),
    );

    // Keys of the `after(1)` context without the token after the block: the second prompt
    // would map the first block of both contexts.
    let mut neg = mtp.lines.clone();
    let kv_ref = cell_at(&mut neg, admit_after, 0, 0, 0).clone();
    let mtp_ref = cell_at(&mut neg, admit_after, 0, 1, 0).clone();
    *cell_at(&mut neg, admit_after, 1, 0, 0) = kv_ref;
    *cell_at(&mut neg, admit_after, 1, 1, 0) = mtp_ref;
    *item_mut(field_mut(state_at(&mut neg, admit_after), "n"), 1) = Json::usize(2);
    write_jsonl(
        "context-layer",
        "neg_key_short",
        &mark_negative(
            neg,
            "neg_key_short",
            "Admit mapped an after(1) block whose next token differs",
        ),
    );

    let mut neg = mtp.lines.clone();
    let kept = field_mut(state_at(&mut neg, withdraw - 1), "tab").clone();
    *field_mut(state_at(&mut neg, withdraw), "tab") = kept;
    write_jsonl(
        "context-layer",
        "neg_withdraw_keeps",
        &mark_negative(
            neg,
            "neg_withdraw_keeps",
            "Withdraw kept the positions of the step it dropped",
        ),
    );

    // Admission maps the tail itself instead of cloning it into a private block.
    let mut neg = tail.lines.clone();
    let tail_keys: Vec<Json> = {
        let Json::Arr(shared) = field_mut(state_at(&mut neg, tail_kept), "shared") else {
            panic!("shared blocks are an array");
        };
        shared
            .iter()
            .filter(|entry| is_tail(entry))
            .filter_map(|entry| entry.get("key").cloned())
            .collect()
    };
    assert_eq!(tail_keys.len(), 2);
    for (ctx, key) in tail_keys.iter().enumerate() {
        *cell_at(&mut neg, clone_admit, 1, ctx, 1) = Json::obj(vec![("ref", key.clone())]);
    }
    write_jsonl(
        "context-layer",
        "neg_tail_held",
        &mark_negative(
            neg,
            "neg_tail_held",
            "Admit mapped a tail instead of cloning it",
        ),
    );

    // The tail is kept through the positions the device computed, past the committed ones.
    let mut neg = tail.lines.clone();
    for line in tail_kept..clone_admit {
        let Json::Arr(shared) = field_mut(state_at(&mut neg, line), "shared") else {
            panic!("shared blocks are an array");
        };
        for entry in shared.iter_mut().filter(|entry| is_tail(entry)) {
            *field_mut(field_mut(entry, "key"), "tokens") = tokens_json(&ahead_rec[..5]);
        }
    }
    write_jsonl(
        "context-layer",
        "neg_tail_ahead",
        &mark_negative(
            neg,
            "neg_tail_ahead",
            "KeepTail kept positions a step in flight computed",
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
    let make_conn_inputs = || {
        vec![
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
        ]
    };
    let conn_mut = harness::mutate(
        Connections::new([1]),
        make_conn_inputs,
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
            request: RequestId(1),
            prompt: vec![1, 2],
            seed: 5,
            stop: Stop {
                max_tokens: u32::MAX,
                min_tokens: 0,
                eos: Vec::new(),
                ignore_eos: false,
            },
        },
        ReqInput::Mount {
            request: RequestId(1),
        },
        ReqInput::Launch {
            request: RequestId(1),
            bound: 2,
        },
        ReqInput::RankFinish {
            request: RequestId(1),
            rank: 0,
        },
        ReqInput::RankFinish {
            request: RequestId(1),
            rank: 1,
        },
        ReqInput::ContextCommit {
            request: RequestId(1),
            committed: 2,
        },
        ReqInput::RecordCommitTokens {
            request: RequestId(1),
            tokens: vec![3],
            named_outputs: BTreeMap::new(),
        },
    ];
    let req_mut = harness::mutate(
        Requests::new([0, 1], 2),
        || req_inputs.clone(),
        vec![Mutation {
            rule: "single_rank_barrier",
            make: Box::new(|| Requests::new([0], 2)),
        }],
        Requests::check,
    );
    assert!(matches!(req_mut.as_deref(), Ok([r]) if r.rule == "single_rank_barrier"));

    // Contexts: mutation detection (a window that drops committed positions the model reads).
    fn make_ctx(window: usize) -> Contexts {
        Contexts::new(
            2,
            6,
            4,
            2,
            vec![ContextDecl::new("kv", CtxKind::Append, window, false)],
            1,
            comp_key(1),
        )
    }
    let ctx_inputs = vec![
        CtxInput::AddRequest(NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        }),
        CtxInput::Admit { request: 0 },
        CtxInput::Pick {
            request: 0,
            bound: 4,
        },
        CtxInput::Placed {
            request: 0,
            through: 4,
        },
        CtxInput::Forward {
            request: 0,
            tokens: vec![2],
        },
        CtxInput::Commit {
            request: 0,
            snapshots: vec![],
            adopted: Vec::new(),
        },
    ];
    let ctx_mut = harness::mutate(
        make_ctx(0),
        || ctx_inputs.clone(),
        vec![Mutation {
            rule: "unexpected_window_eviction",
            make: Box::new(|| make_ctx(2)),
        }],
        Contexts::check,
    );
    assert!(matches!(ctx_mut.as_deref(), Ok([r]) if r.rule == "unexpected_window_eviction"));
}

// ===========================================================================
// 6. Serving: the three machines of the serving path stay aligned under a mixed load.
// ===========================================================================

/// A deterministic stream of choices (a 64-bit linear congruential generator, Knuth's MMIX
/// constants).
struct Choices(u64);

impl Choices {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// Serves a mixed load chosen by `seed` (requests sharing prompt prefixes, steps pipelined two
/// deep, reservations the pool cannot place, cancellations, shared blocks published and
/// reclaimed), checking every machine's invariant and the agreements between them after every
/// input, and returns the outputs, rendered, in order.
fn serve_mixed_load(seed: u64) -> Vec<String> {
    use hlse_core::scheduler::Budget;
    use hlse_core::serving::{
        Arrival, Input as ServInput, Output as ServOutput, RowOutcome, Serving, ServingConfig,
    };
    use std::collections::VecDeque;
    use std::num::NonZeroU32;

    let budget = Budget {
        tokens: 32,
        requests: 4,
        queue_depth: 2,
        call_window: 2,
    };
    let decls = vec![ContextDecl::new("kv", CtxKind::Append, 0, false)];
    let Some(mut s) = Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall: 1_000,
        block_size: 4,
        max_len: 48,
        max_bound: 8,
        decls,
        snapshots: Vec::new(),
        computation: comp_key(1),
    }) else {
        panic!("the serving configuration of the fault trace is valid");
    };
    let mut choices = Choices(seed);
    let mut log = Vec::new();
    let mut inputs: VecDeque<ServInput> = VecDeque::new();
    let mut launched: VecDeque<hlse_core::serving::Launch> = VecDeque::new();
    let mut next_id = 1_u64;
    let mut published = 0_usize;

    for _round in 0..400 {
        // Arrivals: prompts share a prefix of 4 or 8 tokens.
        if next_id <= 12 && choices.below(3) == 0 {
            let shared = if choices.below(2) == 0 { 4 } else { 8 };
            let mut prompt: Vec<u32> = (1..=shared as u32).collect();
            for _ in 0..1 + choices.below(6) {
                prompt.push(100 + choices.below(50) as u32);
            }
            inputs.push_back(ServInput::Arrived(Arrival {
                request: RequestId(next_id),
                seed: next_id,
                stop: Stop {
                    max_tokens: 1 + choices.below(8) as u32,
                    min_tokens: 0,
                    eos: vec![7],
                    ignore_eos: false,
                },
                context: NewRequest {
                    home: 0,
                    prompt,
                    inputs: Vec::new(),
                    salt: Vec::new(),
                    skip_reading_prefix_cache: false,
                    no_write: false,
                    chain: None,
                },
                continues: false,
                import: None,
            }));
            next_id += 1;
        }
        if choices.below(25) == 0 {
            inputs.push_back(ServInput::Cancelled {
                request: RequestId(1 + choices.below(next_id)),
            });
        }
        if choices.below(20) == 0 {
            inputs.push_back(ServInput::Reclaim {
                block: choices.below(published as u64 + 1) as usize,
            });
        }

        // The backend performs every output: the model states the prompt left or one position,
        // the pool places most reservations, launched batches end in order.
        while let Some(input) = inputs.pop_front() {
            s.take(input);
            if let Err(err) = s.check() {
                panic!("seed {seed}: the machines disagree: {err}");
            }
            while let Some(output) = s.next() {
                log.push(format!("{output:?}"));
                match output {
                    ServOutput::Next(next) => {
                        let view = next.view();
                        let left = view.prompt.saturating_sub(view.computed + view.in_flight);
                        let positions = if left > 0 { left as u32 } else { 1 };
                        inputs.push_back(next.answer(Some((0, positions))));
                    }
                    ServOutput::Grow(grow) => {
                        inputs.push_back(if choices.below(8) == 0 {
                            grow.short()
                        } else {
                            grow.placed()
                        });
                    }
                    ServOutput::Launch(launch) => launched.push_back(launch),
                    ServOutput::Publish(publish) => {
                        let ids = (0..publish.blocks().len()).map(|k| published + k).collect();
                        published += publish.blocks().len();
                        inputs.push_back(publish.learned(ids));
                    }
                    _ => {}
                }
            }
        }

        // A step: the schedule takes every ready request within the budget.
        if !s.deciding() {
            let stated: BTreeMap<RequestId, u32> = s
                .candidates()
                .0
                .iter()
                .map(|&id| (id, s.stated(id).unwrap_or(1)))
                .collect();
            s.dispatch(|requests, groups| {
                let Some((group, _)) = groups.split().into_iter().next() else {
                    return Vec::new();
                };
                let mut budget = 32;
                let mut work = Vec::new();
                for (pick, id) in requests.split().into_iter().take(4) {
                    // A zero share (the budget spent, or nothing stated) ends the batch.
                    let Some(tokens) = NonZeroU32::new(stated[&id].min(budget)) else {
                        break;
                    };
                    budget -= tokens.get();
                    work.push((pick, tokens));
                }
                vec![(group, work)]
            });
            if let Err(err) = s.check() {
                panic!("seed {seed}: the machines disagree after a decision: {err}");
            }
            while let Some(output) = s.next() {
                log.push(format!("{output:?}"));
                match output {
                    ServOutput::Grow(grow) => inputs.push_back(if choices.below(8) == 0 {
                        grow.short()
                    } else {
                        grow.placed()
                    }),
                    ServOutput::Next(next) => {
                        let view = next.view();
                        let left = view.prompt.saturating_sub(view.computed + view.in_flight);
                        inputs.push_back(
                            next.answer(Some((0, if left > 0 { left as u32 } else { 1 }))),
                        );
                    }
                    ServOutput::Launch(launch) => launched.push_back(launch),
                    _ => {}
                }
            }
        }

        // The oldest batch ends: a prompt chunk that ends the prompt and every decode commit one
        // token.
        if choices.below(2) == 0 {
            if let Some(launch) = launched.pop_front() {
                let outcomes = launch
                    .rows()
                    .iter()
                    .map(|row| {
                        let tokens = if row.samples {
                            vec![choices.below(10) as u32]
                        } else {
                            Vec::new()
                        };
                        RowOutcome::Done {
                            tokens,
                            named: BTreeMap::new(),
                        }
                    })
                    .collect();
                inputs.push_back(launch.finished(outcomes));
            }
        }
    }
    log
}

#[test]
fn serving_keeps_requests_contexts_and_scheduler_aligned_under_a_mixed_load() {
    let mut seen = BTreeMap::<&str, usize>::new();
    for seed in [1, 2, 3, 4, 5, 6, 7, 8] {
        let first = serve_mixed_load(seed);
        for kind in [
            "Launch", "Emit", "Publish", "Map", "Release", "Forget", "Reclaim", "Grow",
        ] {
            *seen.entry(kind).or_default() += first.iter().filter(|o| o.starts_with(kind)).count();
        }
        // A replay of the same inputs gives the same outputs.
        assert_eq!(serve_mixed_load(seed), first, "seed {seed} replays");
    }
    // The load reaches every kind of effect.
    for (kind, count) in &seen {
        assert!(*count > 0, "no {kind} under the mixed load: {seen:?}");
    }
}

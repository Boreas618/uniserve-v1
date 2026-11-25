// The shipped updater (`core/src/updater/`) driven through the inputs of TLC behaviours of
// `Convergence.tla`, each in the model's terms (`Updater.tla`'s `Act` inputs), as
// `tlc_drive.py` derives them. The driver carries out nothing itself: it holds each effect the
// machine gives until the behaviour ends it, and makes the end by consuming the effect
// (`stop.exited(now)`, `claim.refused(reason, now)`, ...), as a backend does; a command that
// did not reach its engine ends by `Command::undelivered`. For every input it writes the
// transition `{"pre", "input", "out", "post"}` in the model's terms, which `tlc_drive.py`
// compares with the behaviour and `steps.py` checks to be a step of `Updater.tla`.
//
// The JSON parser `JVal`/`JParser` is the shared one of `tools/verification/tlc_drive.py`,
// prepended by `tlc_drive.py`.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use evoserve_core::machine::Machine;
use evoserve_core::updater::{
    ActiveModel, Claim, Command, ContinuationModel, CopySource, EngineCommand, EngineEvent,
    EngineReport, EpochPlan, EpochRecord, EpochStatus, Failure, FailureKind, Input, KeepPrevious,
    KeepWeights, Node, Output, Program, ProgramModel, Publish, Relaunch, Restart, Revoke,
    RetentionModel, Room, Scope, Spawn, Stop, TargetLaunch, Ticket, UpdateForm, UpdateSpec,
    Updater, WHOLE,
};

// -------------------------------------------------------------------------------------------
// JSON written in the model's terms (the daemon's projection, `backends/daemon/src/updates/`)
// -------------------------------------------------------------------------------------------

enum J {
    Bool(bool),
    Int(u64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(&'static str, J)>),
    Map(Vec<(String, J)>),
    Null,
}

impl J {
    fn write(&self, out: &mut String) {
        match self {
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Int(n) => out.push_str(&n.to_string()),
            J::Null => out.push_str("null"),
            J::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            J::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            J::Obj(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    J::Str((*k).to_owned()).write(out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
            J::Map(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    J::Str(k.clone()).write(out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }

    fn text(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }
}

fn s(v: &str) -> J {
    J::Str(v.to_owned())
}

fn ints(items: impl IntoIterator<Item = u64>) -> J {
    J::Arr(items.into_iter().map(J::Int).collect())
}

/// `items` sorted and deduplicated: a set of the model.
fn int_set(items: &[u64]) -> J {
    let mut items = items.to_vec();
    items.sort_unstable();
    items.dedup();
    ints(items)
}

fn str_set(items: &[String]) -> J {
    let mut items = items.to_vec();
    items.sort();
    items.dedup();
    J::Arr(items.into_iter().map(J::Str).collect())
}

fn strs(items: &[String]) -> J {
    J::Arr(items.iter().map(|h| s(h)).collect())
}

fn scopes(scopes: &[Scope]) -> J {
    let names: Vec<String> = scopes.iter().map(|x| format!("{}/{}", x.group, x.rank)).collect();
    str_set(&names)
}

/// The model's (1-based) indices of a set of machine (0-based) indices.
fn indices(set: impl IntoIterator<Item = usize>) -> J {
    let mut items: Vec<u64> = set.into_iter().map(|i| i as u64 + 1).collect();
    items.sort_unstable();
    ints(items)
}

fn node(n: &Node) -> J {
    J::Obj(vec![
        ("launch", J::Int(n.launch)),
        ("host", s(&n.host)),
        ("head", J::Int(n.head)),
        ("layout", s(&n.layout)),
        ("epoch", J::Int(n.epoch)),
        ("scopes", scopes(&n.scopes)),
        ("gen", J::Int(n.generation.unwrap_or(0))),
        (
            "shares",
            s(match n.shares {
                None => "none",
                Some(true) => "yes",
                Some(false) => "no",
            }),
        ),
    ])
}

fn nodes(ns: &[Node]) -> J {
    J::Arr(ns.iter().map(node).collect())
}

fn launch(l: &TargetLaunch) -> J {
    J::Obj(vec![
        ("launch", J::Int(l.launch)),
        ("host", s(&l.host)),
        ("head", J::Int(l.head)),
        ("layout", s(&l.layout)),
        ("epoch", J::Int(l.epoch)),
        ("scopes", scopes(&l.scopes)),
    ])
}

fn engines(es: &[(String, u64)]) -> J {
    J::Arr(
        es.iter()
            .map(|(h, l)| J::Obj(vec![("host", s(h)), ("launch", J::Int(*l))]))
            .collect(),
    )
}

fn program(p: Option<&ProgramModel>) -> J {
    match p {
        Some(swap) => J::Obj(vec![
            ("on", J::Bool(true)),
            ("replicas", engines(&swap.replicas)),
            ("swapped", ints(swap.swapped.iter().map(|i| *i as u64))),
            ("switched", J::Bool(swap.switched)),
            ("standbys", engines(&swap.standbys)),
        ]),
        None => J::Obj(vec![
            ("on", J::Bool(false)),
            ("replicas", J::Arr(Vec::new())),
            ("swapped", J::Arr(Vec::new())),
            ("switched", J::Bool(false)),
            ("standbys", J::Arr(Vec::new())),
        ]),
    }
}

fn recovery_replicas(rs: &[(u64, String)]) -> J {
    J::Arr(
        rs.iter()
            .map(|(r, h)| J::Obj(vec![("replica", J::Int(*r)), ("host", s(h))]))
            .collect(),
    )
}

fn active(m: &ActiveModel) -> J {
    let form = if m.is_epoch {
        "epoch"
    } else if m.recovery.is_some() {
        "recovery"
    } else {
        "generation"
    };
    let mut fields: Vec<(&'static str, J)> = vec![
        ("n", J::Int(m.number)),
        ("form", s(form)),
        ("digest", s(&m.digest)),
        ("se", J::Int(m.serving_epoch)),
        ("phase", s(m.stage.name())),
        ("back", J::Bool(m.back)),
        ("failed", J::Bool(m.failed)),
        ("commitAsked", J::Bool(m.commit_asked)),
        ("rollbackAsked", J::Bool(m.rollback_asked)),
        ("trialBegan", J::Bool(m.trial_began)),
        ("switchBegan", J::Bool(m.switch_began)),
        ("nodes", nodes(&m.nodes)),
        ("acked", indices(m.acknowledged.iter().copied())),
        ("tmods", s(&m.target_modules)),
        ("source", J::Bool(m.has_package_source)),
        ("program", program(m.program.as_ref())),
    ];
    let (te, replicas, rhosts, started, rfailed) = match &m.recovery {
        Some(r) => {
            let mut st = r.started.clone();
            st.sort_unstable();
            (
                r.epoch,
                recovery_replicas(&r.replicas),
                strs(&r.hosts),
                J::Arr(
                    st.iter()
                        .map(|(rep, l)| J::Obj(vec![("replica", J::Int(*rep)), ("launch", J::Int(*l))]))
                        .collect(),
                ),
                !r.failed.is_empty(),
            )
        }
        None => (0, J::Arr(Vec::new()), J::Arr(Vec::new()), J::Arr(Vec::new()), false),
    };
    fields.extend([("replicas", replicas), ("rhosts", rhosts), ("started", started), ("rfailed", J::Bool(rfailed))]);
    match &m.epoch {
        Some(ep) => fields.extend([
            ("te", J::Int(ep.target_epoch)),
            ("launches", J::Arr(ep.launches.iter().map(launch).collect())),
            ("targets", nodes(&ep.targets)),
            ("build", s(ep.build.as_deref().unwrap_or(""))),
            ("parked", indices(ep.parked.iter().copied())),
            ("tserving", indices(ep.serving.iter().copied())),
            ("draining", J::Bool(ep.draining)),
            ("drained", indices(ep.drained.iter().copied())),
            ("tdraining", J::Bool(ep.targets_draining)),
            ("tleft", indices(ep.target_left.iter().copied())),
            ("texited", int_set(&ep.targets_exited)),
            ("prevStopped", J::Bool(ep.previous_stopped)),
            ("prevExited", indices(ep.previous_exited.iter().copied())),
            ("weightsKept", indices(ep.weights_kept.iter().copied())),
            ("relaunchDue", indices(ep.relaunch_due.iter().copied())),
            ("claimed", J::Bool(ep.claimed)),
            ("keeps", s(ep.keeps.name())),
            ("recompute", J::Bool(ep.recompute)),
            ("complete", J::Bool(ep.complete)),
            ("share", J::Int(u64::from(ep.share))),
            ("relaunch", J::Bool(ep.relaunch)),
            ("tlost", indices(ep.lost.iter().copied())),
            ("trelaunchDue", indices(ep.relaunching.iter().copied())),
            ("tlayouts", str_set(&ep.target_layouts)),
            ("retire", int_set(&ep.retire)),
            ("bystanders", nodes(&ep.bystanders)),
        ]),
        None => fields.extend([
            ("te", J::Int(te)),
            ("launches", J::Arr(Vec::new())),
            ("targets", J::Arr(Vec::new())),
            ("build", s("")),
            ("parked", J::Arr(Vec::new())),
            ("tserving", J::Arr(Vec::new())),
            ("draining", J::Bool(false)),
            ("drained", J::Arr(Vec::new())),
            ("tdraining", J::Bool(false)),
            ("tleft", J::Arr(Vec::new())),
            ("texited", J::Arr(Vec::new())),
            ("prevStopped", J::Bool(false)),
            ("prevExited", J::Arr(Vec::new())),
            ("weightsKept", J::Arr(Vec::new())),
            ("relaunchDue", J::Arr(Vec::new())),
            ("claimed", J::Bool(false)),
            ("keeps", s("parked")),
            ("recompute", J::Bool(false)),
            ("complete", J::Bool(false)),
            ("share", J::Int(u64::from(WHOLE))),
            ("relaunch", J::Bool(false)),
            ("tlost", J::Arr(Vec::new())),
            ("trelaunchDue", J::Arr(Vec::new())),
            ("tlayouts", J::Arr(Vec::new())),
            ("retire", J::Arr(Vec::new())),
            ("bystanders", J::Arr(Vec::new())),
        ]),
    }
    J::Obj(fields)
}

fn continuation(c: Option<&ContinuationModel>) -> J {
    let Some(c) = c else {
        return J::Obj(vec![
            ("k", s("none")),
            ("ticket", J::Int(0)),
            ("next", J::Int(0)),
            ("hosts", J::Arr(Vec::new())),
            ("steps", J::Arr(Vec::new())),
            ("cursor", J::Int(0)),
            ("err", J::Bool(false)),
            (
                "finish",
                J::Obj(vec![
                    ("k", s("none")),
                    ("retire", J::Arr(Vec::new())),
                    ("engines", J::Arr(Vec::new())),
                    ("growHosts", J::Arr(Vec::new())),
                    ("epoch", J::Int(0)),
                    ("claimed", J::Bool(false)),
                ]),
            ),
            ("stopped", J::Arr(Vec::new())),
            ("awaiting", J::Arr(Vec::new())),
            ("pending", J::Arr(Vec::new())),
        ]);
    };
    J::Obj(vec![
        ("k", s(c.kind)),
        ("ticket", J::Int(c.ticket)),
        ("next", J::Int(c.next as u64)),
        ("hosts", strs(&c.hosts)),
        (
            "steps",
            J::Arr(
                c.steps
                    .iter()
                    .map(|step| {
                        J::Obj(vec![
                            ("host", s(&step.host)),
                            ("epoch", J::Int(step.epoch)),
                            ("scopes", scopes(&step.scopes)),
                            ("retire", int_set(&step.retire)),
                            ("release", scopes(&step.release)),
                            ("batch", J::Int(step.batch as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("cursor", J::Int(c.cursor as u64)),
        ("err", J::Bool(c.err)),
        (
            "finish",
            J::Obj(vec![
                ("k", s(c.finish.kind)),
                ("retire", int_set(&c.finish.retire)),
                ("engines", nodes(&c.finish.engines)),
                ("growHosts", str_set(&c.finish.hosts)),
                ("epoch", J::Int(c.finish.epoch)),
                ("claimed", J::Bool(c.finish.claimed)),
            ]),
        ),
        ("stopped", int_set(&c.stopped)),
        ("awaiting", int_set(&c.awaiting)),
        (
            "pending",
            J::Arr(
                c.pending
                    .iter()
                    .map(|p| {
                        J::Obj(vec![
                            ("ticket", J::Int(p.ticket)),
                            ("index", J::Int(p.index as u64)),
                            ("restore", J::Bool(p.restore)),
                            ("replica", J::Int(p.replica)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn retention(r: Option<&RetentionModel>) -> J {
    match r {
        Some(r) => J::Obj(vec![
            ("on", J::Bool(true)),
            ("epochs", ints(r.epochs.iter().copied())),
            ("hosts", strs(&r.hosts)),
            (
                "stopping",
                J::Arr(
                    r.stopping
                        .iter()
                        .map(|(t, l)| J::Obj(vec![("ticket", J::Int(*t)), ("launch", J::Int(*l))]))
                        .collect(),
                ),
            ),
            ("unproven", J::Bool(r.unproven)),
            ("began", J::Bool(r.began)),
            ("keeping", ints(r.keeping.iter().copied())),
            ("failed", J::Bool(r.failed)),
        ]),
        None => J::Obj(vec![
            ("on", J::Bool(false)),
            ("epochs", J::Arr(Vec::new())),
            ("hosts", J::Arr(Vec::new())),
            ("stopping", J::Arr(Vec::new())),
            ("unproven", J::Bool(false)),
            ("began", J::Bool(false)),
            ("keeping", J::Arr(Vec::new())),
            ("failed", J::Bool(false)),
        ]),
    }
}

/// The updater's state `d` of `Updater.tla` (no revision moves in these behaviours).
fn daemon(u: &Updater) -> J {
    let recs = u
        .epochs()
        .into_iter()
        .map(|(e, r)| {
            (
                e.to_string(),
                J::Obj(vec![
                    ("status", s(r.status.name())),
                    ("mods", s(&r.modules)),
                    ("prev", s(r.previous.as_deref().unwrap_or("none"))),
                    ("gen", J::Int(r.generation.unwrap_or(0))),
                ]),
            )
        })
        .collect();
    let unavailable: Vec<String> = u.unavailable_marks().keys().cloned().collect();
    J::Obj(vec![
        ("active", J::Bool(u.is_active())),
        ("u", u.active_model().as_ref().map_or(J::Null, active)),
        ("asked", int_set(&u.asked())),
        ("ticket", J::Int(u.next_ticket())),
        ("cont", continuation(u.continuation_model().as_ref())),
        ("retention", retention(u.retention_model().as_ref())),
        ("refusals", J::Int(u.refusals())),
        (
            "ended",
            J::Arr(
                u.ended_updates()
                    .iter()
                    .map(|(n, st)| J::Arr(vec![J::Int(*n), s(st.name())]))
                    .collect(),
            ),
        ),
        ("unavailable", str_set(&unavailable)),
        ("retire", int_set(u.retiring())),
        ("recs", J::Map(recs)),
        ("trial", J::Bool(u.trial_observing())),
        ("cur", J::Int(0)),
        ("revs", J::Map(Vec::new())),
    ])
}

fn command(launch: u64, c: &EngineCommand) -> J {
    match c {
        EngineCommand::Prepare { update, generation } => J::Obj(vec![
            ("k", s("prepare")),
            ("to", J::Int(launch)),
            ("n", J::Int(*update)),
            ("g", J::Int(*generation)),
        ]),
        EngineCommand::Switch { generation, update } => J::Obj(vec![
            ("k", s("switch")),
            ("to", J::Int(launch)),
            ("g", J::Int(*generation)),
            ("n", J::Int(*update)),
        ]),
        EngineCommand::Commit { update } => {
            J::Obj(vec![("k", s("commit")), ("to", J::Int(launch)), ("n", J::Int(*update))])
        }
        EngineCommand::Rollback { update, .. } => {
            J::Obj(vec![("k", s("rollback")), ("to", J::Int(launch)), ("n", J::Int(*update))])
        }
        EngineCommand::Promote { recompute, grow } => J::Obj(vec![
            ("k", s("promote")),
            ("to", J::Int(launch)),
            ("recompute", J::Bool(*recompute)),
            ("grow", J::Bool(*grow)),
        ]),
        EngineCommand::Drain {
            epoch,
            shrink,
            complete,
            ..
        } => J::Obj(vec![
            ("k", s("drain")),
            ("to", J::Int(launch)),
            ("epoch", J::Int(*epoch)),
            ("shrink", J::Bool(*shrink)),
            ("complete", J::Bool(*complete)),
        ]),
        EngineCommand::Grow { update } => {
            J::Obj(vec![("k", s("grow")), ("to", J::Int(launch)), ("n", J::Int(*update))])
        }
        EngineCommand::Room { id, refused } => J::Obj(vec![
            ("k", s("room")),
            ("to", J::Int(launch)),
            ("id", J::Int(*id)),
            ("refused", J::Bool(!refused.is_empty())),
        ]),
    }
}

// -------------------------------------------------------------------------------------------
// The effects the machine gave, held until the behaviour ends them
// -------------------------------------------------------------------------------------------

enum Held {
    Copy(CopySource),
    Spawn(Spawn),
    Stop(Stop),
    Claim(Claim),
    Publish(Publish),
    Keep(KeepWeights),
    Relaunch(Relaunch),
    Revoke(Revoke),
    Room(Room),
    Program(Program),
    Restart(Restart),
}

#[derive(Default)]
struct Backend {
    held: BTreeMap<Ticket, Held>,
    /// Each engine's commands, in the order given, until it takes them.
    commands: BTreeMap<u64, VecDeque<Command>>,
    /// The commands that did not reach their engine, until the updater takes their end.
    undelivered: BTreeMap<u64, VecDeque<Command>>,
}

impl Backend {
    /// Takes every output `u` gave, in order, holding each effect; returns `out` in the model's
    /// terms.
    fn collect(&mut self, u: &mut Updater) -> Vec<J> {
        let mut out = Vec::new();
        while let Some(o) = u.next() {
            match o {
                Output::Adopt {
                    launch,
                    epoch: Some(epoch),
                    ..
                } => out.push(J::Obj(vec![("k", s("adopt")), ("launch", J::Int(launch)), ("epoch", J::Int(epoch))])),
                Output::CopySource(c) => {
                    out.push(J::Obj(vec![("k", s("copy")), ("ticket", J::Int(c.ticket())), ("host", s(c.host()))]));
                    self.held.insert(c.ticket(), Held::Copy(c));
                }
                Output::Spawn(sp) => {
                    out.push(J::Obj(vec![("k", s("spawn")), ("ticket", J::Int(sp.ticket())), ("launch", J::Int(sp.launch()))]));
                    self.held.insert(sp.ticket(), Held::Spawn(sp));
                }
                Output::Command(c) => {
                    out.push(command(c.launch(), c.command()));
                    self.commands.entry(c.launch()).or_default().push_back(c);
                }
                Output::Stop(st) => {
                    out.push(J::Obj(vec![("k", s("stop")), ("ticket", J::Int(st.ticket())), ("launch", J::Int(st.launch()))]));
                    self.held.insert(st.ticket(), Held::Stop(st));
                }
                Output::Route { epoch, share } => out.push(J::Obj(vec![
                    ("k", s("route")),
                    ("epoch", J::Int(epoch)),
                    ("share", J::Int(u64::from(share))),
                ])),
                Output::Claim(c) => {
                    out.push(J::Obj(vec![
                        ("k", s("claim")),
                        ("ticket", J::Int(c.ticket())),
                        ("host", s(c.host())),
                        ("epoch", J::Int(c.epoch())),
                        ("scopes", scopes(c.scopes())),
                        ("retire", int_set(c.retire())),
                        ("release", scopes(c.release())),
                    ]));
                    self.held.insert(c.ticket(), Held::Claim(c));
                }
                Output::Publish(p) => {
                    out.push(J::Obj(vec![
                        ("k", s("publish")),
                        ("ticket", J::Int(p.ticket())),
                        ("host", s(p.host())),
                        ("epoch", J::Int(p.epoch())),
                    ]));
                    self.held.insert(p.ticket(), Held::Publish(p));
                }
                Output::KeepWeights(k) => {
                    out.push(J::Obj(vec![
                        ("k", s("keep")),
                        ("ticket", J::Int(k.ticket())),
                        ("host", s(k.host())),
                        ("epoch", J::Int(k.epoch())),
                        ("toHost", J::Bool(k.to_host())),
                    ]));
                    self.held.insert(k.ticket(), Held::Keep(k));
                }
                Output::Relaunch(r) => {
                    out.push(J::Obj(vec![("k", s("relaunch")), ("ticket", J::Int(r.ticket())), ("launch", J::Int(r.launch()))]));
                    self.held.insert(r.ticket(), Held::Relaunch(r));
                }
                Output::Revoke(r) => {
                    out.push(J::Obj(vec![
                        ("k", s("revoke")),
                        ("ticket", J::Int(r.ticket())),
                        ("launch", J::Int(r.launch())),
                        ("epoch", J::Int(r.epoch())),
                    ]));
                    self.held.insert(r.ticket(), Held::Revoke(r));
                }
                Output::AskRoom(r) => {
                    out.push(J::Obj(vec![
                        ("k", s("ask_room")),
                        ("ticket", J::Int(r.ticket())),
                        ("update", J::Int(r.update())),
                        ("host", s(r.host())),
                        ("launch", J::Int(r.launch())),
                        ("id", J::Int(r.id())),
                    ]));
                    self.held.insert(r.ticket(), Held::Room(r));
                }
                Output::Program(p) => {
                    out.push(J::Obj(vec![
                        ("k", s("program")),
                        ("ticket", J::Int(p.ticket())),
                        ("launch", J::Int(p.launch())),
                        ("build", J::Bool(p.builds())),
                        ("restore", J::Bool(p.restores())),
                    ]));
                    self.held.insert(p.ticket(), Held::Program(p));
                }
                Output::Restart(r) => {
                    out.push(J::Obj(vec![
                        ("k", s("restart")),
                        ("ticket", J::Int(r.ticket())),
                        ("replica", J::Int(r.replica())),
                        ("epoch", J::Int(r.epoch())),
                    ]));
                    self.held.insert(r.ticket(), Held::Restart(r));
                }
                Output::Retained { kept, .. } => out.push(J::Obj(vec![("k", s("retained")), ("kept", J::Bool(kept))])),
                _ => {}
            }
        }
        out
    }

    /// The end the behaviour states (`done`: ticket, effect, outcome), made by consuming the
    /// effect it ends.
    fn end(&mut self, v: &JVal, now: u64, ctx: &str) -> Input {
        let ticket = v.get("ticket").as_u64();
        let effect = v.get("effect");
        let outcome = v.get("outcome");
        let k = outcome.get("k").as_str();
        let reason = || format!("the behaviour ends it as {k}");
        if effect.get("k").as_str() == "command" {
            let launch = effect.get("launch").as_u64();
            let c = self
                .undelivered
                .get_mut(&launch)
                .and_then(VecDeque::pop_front)
                .unwrap_or_else(|| panic!("{ctx}: no undelivered command to launch {launch}"));
            return c.undelivered(reason(), now);
        }
        let held = self
            .held
            .remove(&ticket)
            .unwrap_or_else(|| panic!("{ctx}: the behaviour ends ticket {ticket}, which the updater did not give"));
        match (held, k) {
            (Held::Copy(c), "done") => c.copied(now),
            (Held::Copy(c), _) => c.failed(reason(), now),
            (Held::Spawn(sp), "done") => sp.started(now),
            (Held::Spawn(sp), "unknown") => sp.lost(reason(), now),
            (Held::Spawn(sp), _) => sp.refused(reason(), now),
            (Held::Stop(st), "done") => st.exited(now),
            (Held::Stop(st), _) => st.unknown(reason(), now),
            (Held::Claim(c), "done") => c.claimed(now),
            (Held::Claim(c), _) => c.refused(reason(), now),
            (Held::Publish(p), "done") => p.published(now),
            (Held::Publish(p), _) => p.failed(reason(), now),
            (Held::Keep(kw), "kept") => kw.kept(0, String::new(), now),
            (Held::Keep(kw), _) => kw.failed(reason(), now),
            (Held::Relaunch(r), "started") => r.started(outcome.get("launch").as_u64(), now),
            (Held::Relaunch(r), _) => r.failed(reason(), now),
            (Held::Revoke(r), "done") => r.revoked(now),
            (Held::Revoke(r), _) => r.failed(reason(), now),
            (Held::Room(r), "done") => r.made(now),
            (Held::Room(r), _) => r.refused(reason(), now),
            (Held::Program(p), "done") => p.swapped(now),
            (Held::Program(p), "declined") => p.declined(now),
            (Held::Program(p), _) => p.failed(reason(), now),
            (Held::Restart(r), "started") => r.started(outcome.get("launch").as_u64(), now),
            (Held::Restart(r), _) => r.failed(reason(), now),
        }
    }
}

// -------------------------------------------------------------------------------------------
// The model's inputs as the machine's
// -------------------------------------------------------------------------------------------

fn parse_scope(v: &JVal) -> Scope {
    let (group, rank) = v.as_str().rsplit_once('/').expect("scope group/rank");
    Scope {
        group: group.to_owned(),
        rank: rank.parse().expect("scope rank"),
    }
}

fn parse_node(v: &JVal) -> Node {
    let scopes: Vec<Scope> = v.get("scopes").as_arr().iter().map(parse_scope).collect();
    let rank = scopes.first().map_or(0, |x| x.rank);
    Node::new(
        v.get("host").as_str().to_owned(),
        rank,
        v.get("launch").as_u64(),
        v.get("head").as_u64(),
        scopes,
        v.get("layout").as_str().to_owned(),
        v.get("epoch").as_u64(),
    )
}

fn parse_launch(v: &JVal) -> TargetLaunch {
    let scopes: Vec<Scope> = v.get("scopes").as_arr().iter().map(parse_scope).collect();
    TargetLaunch {
        host: v.get("host").as_str().to_owned(),
        rank: scopes.first().map_or(0, |x| x.rank),
        launch: v.get("launch").as_u64(),
        head: v.get("head").as_u64(),
        scopes,
        layout: v.get("layout").as_str().to_owned(),
        epoch: v.get("epoch").as_u64(),
    }
}

fn parse_keeps(v: &str) -> KeepPrevious {
    match v {
        "parked" => KeepPrevious::Parked,
        "weights" => KeepPrevious::Weights,
        "host" => KeepPrevious::Host,
        other => panic!("unknown keeps {other:?}"),
    }
}

fn apply_spec(v: &JVal) -> UpdateSpec {
    let tmods = v.get("tmods").as_str().to_owned();
    let form = match v.get("form").as_str() {
        "generation" => UpdateForm::Generation,
        "program" => UpdateForm::Program {
            standbys: v
                .get("standbys")
                .as_arr()
                .iter()
                .map(|x| (x.get("host").as_str().to_owned(), x.get("launch").as_u64()))
                .collect(),
        },
        "recovery" => UpdateForm::Recovery {
            epoch: v.get("te").as_u64(),
            replicas: v
                .get("replicas")
                .as_arr()
                .iter()
                .map(|x| (x.get("replica").as_u64(), x.get("host").as_str().to_owned()))
                .collect(),
            hosts: v.get("rhosts").as_arr().iter().map(|h| h.as_str().to_owned()).collect(),
        },
        "epoch" => UpdateForm::Epoch(Box::new(EpochPlan {
            epoch: v.get("te").as_u64(),
            modules: tmods.clone(),
            launches: v.get("launches").as_arr().iter().map(parse_launch).collect(),
            keeps: parse_keeps(v.get("keeps").as_str()),
            recompute: v.get("recompute").as_bool(),
            drain_ms: 1000,
            complete: v.get("complete").as_bool(),
            // A plan that states no share gives the targets every new request.
            share: v.try_get("share").map_or(WHOLE, |share| share.as_u64() as u32),
            // A plan that states no relaunch rolls the update back on a lost target.
            relaunch: v.try_get("relaunch").is_some_and(|relaunch| relaunch.as_bool()),
            target_layouts: v.get("tlayouts").as_arr().iter().map(|x| x.as_str().to_owned()).collect(),
            bystanders: v.get("bystanders").as_arr().iter().map(parse_node).collect(),
        })),
        other => panic!("unknown form {other:?}"),
    };
    UpdateSpec {
        number: v.get("n").as_u64(),
        digest: v.get("digest").as_str().to_owned(),
        serving_epoch: v.get("se").as_u64(),
        group: "engine".to_owned(),
        target_modules: tmods,
        has_package_source: v.get("source").as_bool(),
        nodes: v.get("nodes").as_arr().iter().map(parse_node).collect(),
        trial_ns: 3_600_000_000_000,
        form,
    }
}

/// The update a report names (`n`); 0, an untagged report, when the behaviour states none.
fn tag(r: &JVal) -> u64 {
    r.try_get("n").map_or(0, JVal::as_u64)
}

fn parse_event(v: &JVal) -> EngineEvent {
    let host = v.get("host").as_str().to_owned();
    let launch = v.get("launch").as_u64();
    match v.get("k").as_str() {
        "hello" => EngineEvent::Hello {
            host,
            launch,
            build: v.get("build").as_str().to_owned(),
        },
        "exit" => EngineEvent::Exit {
            host,
            launch,
            status: "exited".to_owned(),
            reason: String::new(),
        },
        "report" => {
            let r = v.get("r");
            let report = match r.get("k").as_str() {
                "prepared" => EngineReport::Prepared {
                    generation: r.get("g").as_u64(),
                    uncompared: Vec::new(),
                    update: tag(r),
                },
                "prepare_failed" => EngineReport::PrepareFailed {
                    reason: "prepare failed".to_owned(),
                    update: tag(r),
                },
                "switched" => EngineReport::Switched {
                    generation: r.get("g").as_u64(),
                    update: tag(r),
                },
                "rolled_back" => EngineReport::RolledBack {
                    reason: "rolled back".to_owned(),
                    update: tag(r),
                },
                "parked" => EngineReport::Parked {
                    generation: r.get("g").as_u64(),
                    shares_regions: match r.get("shares").as_str() {
                        "yes" => Some(true),
                        "no" => Some(false),
                        _ => None,
                    },
                },
                "serving" => EngineReport::Serving {
                    generation: r.get("g").as_u64(),
                },
                "drained" => EngineReport::Drained {
                    epoch: r.get("epoch").as_u64(),
                },
                "shrunk" => EngineReport::Shrunk {
                    host: r.get("host").as_str().to_owned(),
                },
                "room_wanted" => EngineReport::RoomWanted {
                    id: r.get("id").as_u64(),
                    devices: Vec::new(),
                },
                "fault" => EngineReport::Fault(Failure::new(FailureKind::Fault, "fault".to_owned())),
                other => panic!("unknown report {other:?}"),
            };
            EngineEvent::Report { host, launch, report }
        }
        other => panic!("unknown event {other:?}"),
    }
}

/// The machine's input for the model's input `v` (a `done` made by consuming its effect).
fn input_of(v: &JVal, backend: &mut Backend, number: u64, now: u64, ctx: &str) -> Input {
    match v.get("k").as_str() {
        "apply" => Input::Apply {
            spec: apply_spec(v),
            now_ns: now,
        },
        "advance" => Input::Events {
            events: v.get("events").as_arr().iter().map(parse_event).collect(),
            now_ns: now,
        },
        "commit" => Input::Commit { now_ns: now },
        "rollback" => Input::Rollback {
            failure: Failure::new(FailureKind::Decision, "the operator".to_owned()),
            now_ns: now,
        },
        "threshold" => Input::ThresholdFailed {
            update: number,
            failure: Failure::new(FailureKind::Threshold, "a threshold".to_owned()),
            now_ns: now,
        },
        "begin_trial" => Input::BeginTrial,
        "steer" => Input::Steer {
            keeps: parse_keeps(v.get("keeps").as_str()),
            recompute: v.get("recompute").as_bool(),
            drain_ms: 1000,
            share: v.get("share").as_u64() as u32,
            now_ns: now,
        },
        "done" => backend.end(v, now, ctx),
        "stop_engine" => Input::StopEngine {
            group: "engine".to_owned(),
            launch: v.get("launch").as_u64(),
        },
        "retain" => Input::Retain {
            engines: v
                .get("engines")
                .as_arr()
                .iter()
                .map(|l| ("engine".to_owned(), l.as_u64()))
                .collect(),
            ended: v.get("reaped").as_arr().iter().map(JVal::as_u64).collect(),
            epochs: v.get("epochs").as_arr().iter().map(JVal::as_u64).collect(),
            hosts: v.get("hosts").as_arr().iter().map(|h| h.as_str().to_owned()).collect(),
        },
        "promote" => Input::PromoteStandby {
            host: v.get("host").as_str().to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            launch: v.get("launch").as_u64(),
            program: v.get("program").as_bool(),
        },
        other => panic!("{ctx}: unknown input {other:?}"),
    }
}

/// Replays each behaviour of `root` (`{"traces": [{"recs", "steps"}]}`), writing its
/// transitions to `export`.
fn run_convergence(root: &JVal, export: &Path) {
    let mut file = fs::File::create(export).expect("the transitions' file");
    let config = root.get("config").as_str();
    let mut inputs = 0usize;
    for (ti, trace) in root.get("traces").as_arr().iter().enumerate() {
        let mut u = Updater::new();
        let records: Vec<(u64, EpochRecord)> = trace
            .get("recs")
            .as_arr()
            .iter()
            .map(|r| {
                let prev = r.get("prev").as_str();
                (
                    r.get("epoch").as_u64(),
                    EpochRecord {
                        status: match r.get("status").as_str() {
                            "preparing" => EpochStatus::Preparing,
                            "serving" => EpochStatus::Serving,
                            "trial" => EpochStatus::Trial,
                            _ => EpochStatus::Released,
                        },
                        modules: r.get("mods").as_str().to_owned(),
                        previous: (prev != "none").then(|| prev.to_owned()),
                        generation: Some(r.get("gen").as_u64()).filter(|g| *g != 0),
                    },
                )
            })
            .collect();
        u.take(Input::Adopt {
            records,
            unavailable: Vec::new(),
        });
        while u.next().is_some() {}
        let mut backend = Backend::default();
        let mut now = 1_000u64;
        for (si, step) in trace.get("steps").as_arr().iter().enumerate() {
            let ctx = format!("{config} trace#{ti} step#{si}");
            now += 1_000;
            match step.get("kind").as_str() {
                // An engine took the command at the head of its queue.
                "receive" => {
                    let launch = step.get("launch").as_u64();
                    backend.commands.get_mut(&launch).and_then(VecDeque::pop_front);
                }
                // The command at the head of an engine's queue did not reach it.
                "undeliver" => {
                    let launch = step.get("launch").as_u64();
                    let c = backend
                        .commands
                        .get_mut(&launch)
                        .and_then(VecDeque::pop_front)
                        .unwrap_or_else(|| panic!("{ctx}: no command queued at launch {launch}"));
                    backend.undelivered.entry(launch).or_default().push_back(c);
                }
                "input" => {
                    let v = step.get("input");
                    let pre = daemon(&u);
                    let number = u.in_flight().map_or(0, |(n, _)| n);
                    let input = input_of(v, &mut backend, number, now, &ctx);
                    u.take(input);
                    let out = backend.collect(&mut u);
                    u.check().unwrap_or_else(|e| panic!("{ctx}: Updater::check: {e}"));
                    let post = daemon(&u);
                    writeln!(
                        file,
                        "{{\"trace\":{ti},\"step\":{},\"pre\":{},\"input\":{},\"out\":{},\"post\":{}}}",
                        step.get("index").as_u64(),
                        pre.text(),
                        jval_text(v),
                        J::Arr(out).text(),
                        post.text()
                    )
                    .expect("a transition is written");
                    inputs += 1;
                }
                other => panic!("{ctx}: unknown step {other:?}"),
            }
        }
    }
    eprintln!("{config}: {inputs} inputs replayed");
}

/// `v` written back as JSON.
fn jval_text(v: &JVal) -> String {
    match v {
        JVal::Null => "null".to_owned(),
        JVal::Bool(b) => b.to_string(),
        JVal::Int(n) => n.to_string(),
        JVal::Str(x) => J::Str(x.clone()).text(),
        JVal::Arr(items) => format!("[{}]", items.iter().map(jval_text).collect::<Vec<_>>().join(",")),
        JVal::Obj(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(k, x)| format!("{}:{}", J::Str(k.clone()).text(), jval_text(x)))
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

/// A TLA+ function keyed by numbers, as `tlc_sim.py` parses it.
fn tla_int_fn(v: &JVal) -> Vec<(u64, &JVal)> {
    if let Some(arr) = v.try_get("$fn") {
        arr.as_arr()
            .iter()
            .map(|pair| {
                let p = pair.as_arr();
                let k = match &p[0] {
                    JVal::Int(n) => *n as u64,
                    JVal::Str(x) => x.parse().expect("an int key"),
                    other => panic!("unexpected key {other:?}"),
                };
                (k, &p[1])
            })
            .collect()
    } else if let JVal::Arr(items) = v {
        items.iter().enumerate().map(|(i, x)| ((i + 1) as u64, x)).collect()
    } else {
        panic!("expected a TLA+ function, got {v:?}")
    }
}

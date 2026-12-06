// The shipped updater (`core/src/updater/`) driven through the inputs of TLC behaviours of
// `Convergence.tla`, each in the model's terms (`Updater.tla`'s `Act` inputs), as
// `tlc_drive.py` derives them. The driver carries out nothing itself: it holds each effect the
// machine gives until the behaviour ends it, and makes the end by consuming the effect
// (`stop.exited(now)`, `claim.refused(reason, now)`, ...), as a backend does; a command that
// did not reach its engine ends by `Command::undelivered`. For every input it writes the
// transition `{"pre", "input", "out", "post"}` in the model's terms, which `tlc_drive.py`
// compares with the behaviour and `steps.py` checks to be a step of `Updater.tla`.
//
// Uses `hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep}`.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use hlse_core::machine::Machine;
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};
use hlse_core::updater::{
    ActiveModel, Claim, Command, ContinuationModel, CopySource, EngineCommand, EngineEvent,
    EngineReport, EpochPlan, EpochRecord, EpochStatus, Failure, FailureKind, Input, KeepWeights,
    Node, Output, Program, ProgramModel, Publish, Relaunch, Restart, Revoke, RetentionModel, Room,
    Scope, Spawn, Stop, TargetLaunch, Ticket, UpdateForm, UpdateSpec, Updater, WHOLE,
};

// -------------------------------------------------------------------------------------------
// JSON written in the model's terms (the daemon's projection, `backends/daemon/src/updates/`)
// -------------------------------------------------------------------------------------------

fn s(v: &str) -> JsonValue {
    JsonValue::str(v)
}

fn ints(items: impl IntoIterator<Item = u64>) -> JsonValue {
    JsonValue::Arr(items.into_iter().map(JsonValue::uint).collect())
}

/// `items` sorted and deduplicated: a set of the model.
fn int_set(items: &[u64]) -> JsonValue {
    JsonValue::int_set(items)
}

fn str_set(items: &[String]) -> JsonValue {
    JsonValue::str_set(items)
}

fn strs(items: &[String]) -> JsonValue {
    JsonValue::Arr(items.iter().map(|h| s(h)).collect())
}

fn scopes(scopes: &[Scope]) -> JsonValue {
    let names: Vec<String> = scopes.iter().map(|x| format!("{}/{}", x.group, x.rank)).collect();
    str_set(&names)
}

/// The model's (1-based) indices of a set of machine (0-based) indices.
fn indices(set: impl IntoIterator<Item = usize>) -> JsonValue {
    let mut items: Vec<u64> = set.into_iter().map(|i| i as u64 + 1).collect();
    items.sort_unstable();
    ints(items)
}

fn node(n: &Node) -> JsonValue {
    JsonValue::obj(vec![
        ("launch", JsonValue::uint(n.launch)),
        ("host", s(&n.host)),
        ("head", JsonValue::uint(n.head)),
        ("layout", s(&n.layout)),
        ("epoch", JsonValue::uint(n.epoch)),
        ("scopes", scopes(&n.scopes)),
        ("gen", JsonValue::uint(n.generation.unwrap_or(0))),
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

fn nodes(ns: &[Node]) -> JsonValue {
    JsonValue::Arr(ns.iter().map(node).collect())
}

fn launch(l: &TargetLaunch) -> JsonValue {
    JsonValue::obj(vec![
        ("launch", JsonValue::uint(l.launch)),
        ("host", s(&l.host)),
        ("head", JsonValue::uint(l.head)),
        ("layout", s(&l.layout)),
        ("epoch", JsonValue::uint(l.epoch)),
        ("scopes", scopes(&l.scopes)),
    ])
}

fn engines(es: &[(String, u64)]) -> JsonValue {
    JsonValue::Arr(
        es.iter()
            .map(|(h, l)| JsonValue::obj(vec![("host", s(h)), ("launch", JsonValue::uint(*l))]))
            .collect(),
    )
}

fn program(p: Option<&ProgramModel>) -> JsonValue {
    match p {
        Some(swap) => JsonValue::obj(vec![
            ("on", JsonValue::Bool(true)),
            ("replicas", engines(&swap.replicas)),
            ("swapped", ints(swap.swapped.iter().map(|i| *i as u64))),
            ("switched", JsonValue::Bool(swap.switched)),
            ("standbys", engines(&swap.standbys)),
        ]),
        None => JsonValue::obj(vec![
            ("on", JsonValue::Bool(false)),
            ("replicas", JsonValue::Arr(Vec::new())),
            ("swapped", JsonValue::Arr(Vec::new())),
            ("switched", JsonValue::Bool(false)),
            ("standbys", JsonValue::Arr(Vec::new())),
        ]),
    }
}

fn recovery_replicas(rs: &[(u64, String)]) -> JsonValue {
    JsonValue::Arr(
        rs.iter()
            .map(|(r, h)| JsonValue::obj(vec![("replica", JsonValue::uint(*r)), ("host", s(h))]))
            .collect(),
    )
}

fn active(m: &ActiveModel) -> JsonValue {
    let form = if m.is_epoch {
        "epoch"
    } else if m.recovery.is_some() {
        "recovery"
    } else {
        "generation"
    };
    let mut fields: Vec<(&'static str, JsonValue)> = vec![
        ("n", JsonValue::uint(m.number)),
        ("form", s(form)),
        ("digest", s(&m.digest)),
        ("se", JsonValue::uint(m.serving_epoch)),
        ("phase", s(m.stage.name())),
        ("back", JsonValue::Bool(m.back)),
        ("failed", JsonValue::Bool(m.failed)),
        ("incorrect", JsonValue::Bool(m.incorrect)),
        ("commitAsked", JsonValue::Bool(m.commit_asked)),
        ("rollbackAsked", JsonValue::Bool(m.rollback_asked)),
        ("trialBegan", JsonValue::Bool(m.trial_began)),
        ("switchBegan", JsonValue::Bool(m.switch_began)),
        ("nodes", nodes(&m.nodes)),
        ("acked", indices(m.acknowledged.iter().copied())),
        ("tmods", s(&m.target_modules)),
        ("source", JsonValue::Bool(m.has_package_source)),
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
                JsonValue::Arr(
                    st.iter()
                        .map(|(rep, l)| JsonValue::obj(vec![("replica", JsonValue::uint(*rep)), ("launch", JsonValue::uint(*l))]))
                        .collect(),
                ),
                !r.failed.is_empty(),
            )
        }
        None => (0, JsonValue::Arr(Vec::new()), JsonValue::Arr(Vec::new()), JsonValue::Arr(Vec::new()), false),
    };
    fields.extend([("replicas", replicas), ("rhosts", rhosts), ("started", started), ("rfailed", JsonValue::Bool(rfailed))]);
    match &m.epoch {
        Some(ep) => fields.extend([
            ("te", JsonValue::uint(ep.target_epoch)),
            ("launches", JsonValue::Arr(ep.launches.iter().map(launch).collect())),
            ("targets", nodes(&ep.targets)),
            ("build", s(ep.build.as_deref().unwrap_or(""))),
            ("parked", indices(ep.parked.iter().copied())),
            ("tserving", indices(ep.serving.iter().copied())),
            ("draining", JsonValue::Bool(ep.draining)),
            ("drained", indices(ep.drained.iter().copied())),
            ("tdraining", JsonValue::Bool(ep.targets_draining)),
            ("tleft", indices(ep.target_left.iter().copied())),
            ("texited", int_set(&ep.targets_exited)),
            ("prevExited", indices(ep.previous_exited.iter().copied())),
            ("relaunchDue", indices(ep.relaunch_due.iter().copied())),
            ("claimed", JsonValue::Bool(ep.claimed)),
            ("recompute", JsonValue::Bool(ep.recompute)),
            ("complete", JsonValue::Bool(ep.complete)),
            ("share", JsonValue::uint(u64::from(ep.share))),
            ("relaunch", JsonValue::Bool(ep.relaunch)),
            ("tlost", indices(ep.lost.iter().copied())),
            ("trelaunchDue", indices(ep.relaunching.iter().copied())),
            ("tstaying", int_set(&ep.staying)),
            ("tlayouts", str_set(&ep.target_layouts)),
            ("retire", int_set(&ep.retire)),
            ("bystanders", nodes(&ep.bystanders)),
        ]),
        None => fields.extend([
            ("te", JsonValue::uint(te)),
            ("launches", JsonValue::Arr(Vec::new())),
            ("targets", JsonValue::Arr(Vec::new())),
            ("build", s("")),
            ("parked", JsonValue::Arr(Vec::new())),
            ("tserving", JsonValue::Arr(Vec::new())),
            ("draining", JsonValue::Bool(false)),
            ("drained", JsonValue::Arr(Vec::new())),
            ("tdraining", JsonValue::Bool(false)),
            ("tleft", JsonValue::Arr(Vec::new())),
            ("texited", JsonValue::Arr(Vec::new())),
            ("prevExited", JsonValue::Arr(Vec::new())),
            ("relaunchDue", JsonValue::Arr(Vec::new())),
            ("claimed", JsonValue::Bool(false)),
            ("recompute", JsonValue::Bool(false)),
            ("complete", JsonValue::Bool(false)),
            ("share", JsonValue::uint(u64::from(WHOLE))),
            ("relaunch", JsonValue::Bool(false)),
            ("tlost", JsonValue::Arr(Vec::new())),
            ("trelaunchDue", JsonValue::Arr(Vec::new())),
            ("tstaying", JsonValue::Arr(Vec::new())),
            ("tlayouts", JsonValue::Arr(Vec::new())),
            ("retire", JsonValue::Arr(Vec::new())),
            ("bystanders", JsonValue::Arr(Vec::new())),
        ]),
    }
    JsonValue::obj(fields)
}

fn continuation(c: Option<&ContinuationModel>) -> JsonValue {
    let Some(c) = c else {
        return JsonValue::obj(vec![
            ("k", s("none")),
            ("ticket", JsonValue::uint(0)),
            ("next", JsonValue::uint(0)),
            ("hosts", JsonValue::Arr(Vec::new())),
            ("steps", JsonValue::Arr(Vec::new())),
            ("cursor", JsonValue::uint(0)),
            ("err", JsonValue::Bool(false)),
            (
                "finish",
                JsonValue::obj(vec![
                    ("k", s("none")),
                    ("retire", JsonValue::Arr(Vec::new())),
                    ("engines", JsonValue::Arr(Vec::new())),
                    ("growHosts", JsonValue::Arr(Vec::new())),
                    ("epoch", JsonValue::uint(0)),
                    ("claimed", JsonValue::Bool(false)),
                ]),
            ),
            ("stopped", JsonValue::Arr(Vec::new())),
            ("awaiting", JsonValue::Arr(Vec::new())),
            ("pending", JsonValue::Arr(Vec::new())),
        ]);
    };
    JsonValue::obj(vec![
        ("k", s(c.kind)),
        ("ticket", JsonValue::uint(c.ticket)),
        ("next", JsonValue::uint(c.next as u64)),
        ("hosts", strs(&c.hosts)),
        (
            "steps",
            JsonValue::Arr(
                c.steps
                    .iter()
                    .map(|step| {
                        JsonValue::obj(vec![
                            ("host", s(&step.host)),
                            ("epoch", JsonValue::uint(step.epoch)),
                            ("scopes", scopes(&step.scopes)),
                            ("retire", int_set(&step.retire)),
                            ("release", scopes(&step.release)),
                            ("batch", JsonValue::uint(step.batch as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("cursor", JsonValue::uint(c.cursor as u64)),
        ("err", JsonValue::Bool(c.err)),
        (
            "finish",
            JsonValue::obj(vec![
                ("k", s(c.finish.kind)),
                ("retire", int_set(&c.finish.retire)),
                ("engines", nodes(&c.finish.engines)),
                ("growHosts", str_set(&c.finish.hosts)),
                ("epoch", JsonValue::uint(c.finish.epoch)),
                ("claimed", JsonValue::Bool(c.finish.claimed)),
            ]),
        ),
        ("stopped", int_set(&c.stopped)),
        ("awaiting", int_set(&c.awaiting)),
        (
            "pending",
            JsonValue::Arr(
                c.pending
                    .iter()
                    .map(|p| {
                        JsonValue::obj(vec![
                            ("ticket", JsonValue::uint(p.ticket)),
                            ("index", JsonValue::uint(p.index as u64)),
                            ("restore", JsonValue::Bool(p.restore)),
                            ("replica", JsonValue::uint(p.replica)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn retention(r: Option<&RetentionModel>) -> JsonValue {
    match r {
        Some(r) => JsonValue::obj(vec![
            ("on", JsonValue::Bool(true)),
            ("epochs", ints(r.epochs.iter().copied())),
            ("hosts", strs(&r.hosts)),
            (
                "stopping",
                JsonValue::Arr(
                    r.stopping
                        .iter()
                        .map(|(t, l)| JsonValue::obj(vec![("ticket", JsonValue::uint(*t)), ("launch", JsonValue::uint(*l))]))
                        .collect(),
                ),
            ),
            ("unproven", JsonValue::Bool(r.unproven)),
            ("began", JsonValue::Bool(r.began)),
            ("keeping", ints(r.keeping.iter().copied())),
            ("failed", JsonValue::Bool(r.failed)),
        ]),
        None => JsonValue::obj(vec![
            ("on", JsonValue::Bool(false)),
            ("epochs", JsonValue::Arr(Vec::new())),
            ("hosts", JsonValue::Arr(Vec::new())),
            ("stopping", JsonValue::Arr(Vec::new())),
            ("unproven", JsonValue::Bool(false)),
            ("began", JsonValue::Bool(false)),
            ("keeping", JsonValue::Arr(Vec::new())),
            ("failed", JsonValue::Bool(false)),
        ]),
    }
}

/// The updater's state `d` of `Updater.tla` (no revision moves in these behaviours).
fn daemon(u: &Updater) -> JsonValue {
    let recs = u
        .epochs()
        .into_iter()
        .map(|(e, r)| {
            (
                e.to_string(),
                JsonValue::obj(vec![
                    ("status", s(r.status.name())),
                    ("mods", s(&r.modules)),
                    ("prev", s(r.previous.as_deref().unwrap_or("none"))),
                    ("gen", JsonValue::uint(r.generation.unwrap_or(0))),
                ]),
            )
        })
        .collect();
    let unavailable: Vec<String> = u.unavailable_marks().keys().cloned().collect();
    JsonValue::obj(vec![
        ("active", JsonValue::Bool(u.is_active())),
        ("u", u.active_model().as_ref().map_or(JsonValue::Null, active)),
        ("asked", int_set(&u.asked())),
        ("ticket", JsonValue::uint(u.next_ticket())),
        ("cont", continuation(u.continuation_model().as_ref())),
        ("retention", retention(u.retention_model().as_ref())),
        ("refusals", JsonValue::uint(u.refusals())),
        (
            "ended",
            JsonValue::Arr(
                u.ended_updates()
                    .iter()
                    .map(|(n, st)| JsonValue::Arr(vec![JsonValue::uint(*n), s(st.name())]))
                    .collect(),
            ),
        ),
        ("unavailable", str_set(&unavailable)),
        ("retire", int_set(u.retiring())),
        ("recs", JsonValue::Obj(recs)),
        ("trial", JsonValue::Bool(u.trial_observing())),
        ("cur", JsonValue::uint(0)),
        ("revs", JsonValue::Obj(Vec::new())),
    ])
}

fn command(launch: u64, c: &EngineCommand) -> JsonValue {
    match c {
        EngineCommand::Prepare { update, generation } => JsonValue::obj(vec![
            ("k", s("prepare")),
            ("to", JsonValue::uint(launch)),
            ("n", JsonValue::uint(*update)),
            ("g", JsonValue::uint(*generation)),
        ]),
        EngineCommand::Switch { generation, update } => JsonValue::obj(vec![
            ("k", s("switch")),
            ("to", JsonValue::uint(launch)),
            ("g", JsonValue::uint(*generation)),
            ("n", JsonValue::uint(*update)),
        ]),
        EngineCommand::Commit { update } => {
            JsonValue::obj(vec![("k", s("commit")), ("to", JsonValue::uint(launch)), ("n", JsonValue::uint(*update))])
        }
        EngineCommand::Rollback { update, .. } => {
            JsonValue::obj(vec![("k", s("rollback")), ("to", JsonValue::uint(launch)), ("n", JsonValue::uint(*update))])
        }
        EngineCommand::Promote { recompute, grow } => JsonValue::obj(vec![
            ("k", s("promote")),
            ("to", JsonValue::uint(launch)),
            ("recompute", JsonValue::Bool(*recompute)),
            ("grow", JsonValue::Bool(*grow)),
        ]),
        EngineCommand::Drain {
            epoch,
            shrink,
            lend,
            complete,
            ..
        } => JsonValue::obj(vec![
            ("k", s("drain")),
            ("to", JsonValue::uint(launch)),
            ("epoch", JsonValue::uint(*epoch)),
            ("shrink", JsonValue::Bool(*shrink)),
            ("lend", JsonValue::Bool(*lend)),
            ("complete", JsonValue::Bool(*complete)),
        ]),
        EngineCommand::Grow { update } => {
            JsonValue::obj(vec![("k", s("grow")), ("to", JsonValue::uint(launch)), ("n", JsonValue::uint(*update))])
        }
        EngineCommand::Room { id, refused } => JsonValue::obj(vec![
            ("k", s("room")),
            ("to", JsonValue::uint(launch)),
            ("id", JsonValue::uint(*id)),
            ("refused", JsonValue::Bool(!refused.is_empty())),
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
    fn collect(&mut self, u: &mut Updater) -> Vec<JsonValue> {
        let mut out = Vec::new();
        while let Some(o) = u.next() {
            match o {
                Output::Adopt {
                    launch,
                    epoch: Some(epoch),
                    ..
                } => out.push(JsonValue::obj(vec![("k", s("adopt")), ("launch", JsonValue::uint(launch)), ("epoch", JsonValue::uint(epoch))])),
                Output::CopySource(c) => {
                    out.push(JsonValue::obj(vec![("k", s("copy")), ("ticket", JsonValue::uint(c.ticket())), ("host", s(c.host()))]));
                    self.held.insert(c.ticket(), Held::Copy(c));
                }
                Output::Spawn(sp) => {
                    out.push(JsonValue::obj(vec![("k", s("spawn")), ("ticket", JsonValue::uint(sp.ticket())), ("launch", JsonValue::uint(sp.launch()))]));
                    self.held.insert(sp.ticket(), Held::Spawn(sp));
                }
                Output::Command(c) => {
                    out.push(command(c.launch(), c.command()));
                    self.commands.entry(c.launch()).or_default().push_back(c);
                }
                Output::Stop(st) => {
                    out.push(JsonValue::obj(vec![("k", s("stop")), ("ticket", JsonValue::uint(st.ticket())), ("launch", JsonValue::uint(st.launch()))]));
                    self.held.insert(st.ticket(), Held::Stop(st));
                }
                Output::Route { epoch, share } => out.push(JsonValue::obj(vec![
                    ("k", s("route")),
                    ("epoch", JsonValue::uint(epoch)),
                    ("share", JsonValue::uint(u64::from(share))),
                ])),
                Output::Claim(c) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("claim")),
                        ("ticket", JsonValue::uint(c.ticket())),
                        ("host", s(c.host())),
                        ("epoch", JsonValue::uint(c.epoch())),
                        ("scopes", scopes(c.scopes())),
                        ("retire", int_set(c.retire())),
                        ("release", scopes(c.release())),
                    ]));
                    self.held.insert(c.ticket(), Held::Claim(c));
                }
                Output::Publish(p) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("publish")),
                        ("ticket", JsonValue::uint(p.ticket())),
                        ("host", s(p.host())),
                        ("epoch", JsonValue::uint(p.epoch())),
                    ]));
                    self.held.insert(p.ticket(), Held::Publish(p));
                }
                Output::KeepWeights(k) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("keep")),
                        ("ticket", JsonValue::uint(k.ticket())),
                        ("host", s(k.host())),
                        ("epoch", JsonValue::uint(k.epoch())),
                        ("toHost", JsonValue::Bool(k.to_host())),
                    ]));
                    self.held.insert(k.ticket(), Held::Keep(k));
                }
                Output::Relaunch(r) => {
                    out.push(JsonValue::obj(vec![("k", s("relaunch")), ("ticket", JsonValue::uint(r.ticket())), ("launch", JsonValue::uint(r.launch()))]));
                    self.held.insert(r.ticket(), Held::Relaunch(r));
                }
                Output::Revoke(r) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("revoke")),
                        ("ticket", JsonValue::uint(r.ticket())),
                        ("launch", JsonValue::uint(r.launch())),
                        ("epoch", JsonValue::uint(r.epoch())),
                    ]));
                    self.held.insert(r.ticket(), Held::Revoke(r));
                }
                Output::AskRoom(r) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("ask_room")),
                        ("ticket", JsonValue::uint(r.ticket())),
                        ("update", JsonValue::uint(r.update())),
                        ("host", s(r.host())),
                        ("launch", JsonValue::uint(r.launch())),
                        ("id", JsonValue::uint(r.id())),
                    ]));
                    self.held.insert(r.ticket(), Held::Room(r));
                }
                Output::Program(p) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("program")),
                        ("ticket", JsonValue::uint(p.ticket())),
                        ("launch", JsonValue::uint(p.launch())),
                        ("build", JsonValue::Bool(p.builds())),
                        ("restore", JsonValue::Bool(p.restores())),
                    ]));
                    self.held.insert(p.ticket(), Held::Program(p));
                }
                Output::Restart(r) => {
                    out.push(JsonValue::obj(vec![
                        ("k", s("restart")),
                        ("ticket", JsonValue::uint(r.ticket())),
                        ("replica", JsonValue::uint(r.replica())),
                        ("epoch", JsonValue::uint(r.epoch())),
                    ]));
                    self.held.insert(r.ticket(), Held::Restart(r));
                }
                Output::Retained { kept, .. } => out.push(JsonValue::obj(vec![("k", s("retained")), ("kept", JsonValue::Bool(kept))])),
                _ => {}
            }
        }
        out
    }

    /// The end the behaviour states (`done`: ticket, effect, outcome), made by consuming the
    /// effect it ends.
    fn end(&mut self, v: &JsonValue, now: u64, ctx: &str) -> Input {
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
            // A start that failed while targets still serve the engine's replica names them.
            (Held::Relaunch(r), _) => {
                let beside: Vec<u64> = outcome
                    .get("beside")
                    .as_arr()
                    .iter()
                    .map(JsonValue::as_u64)
                    .collect();
                if beside.is_empty() {
                    r.failed(reason(), now)
                } else {
                    r.failed_beside(reason(), beside, now)
                }
            }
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

fn parse_scope(v: &JsonValue) -> Scope {
    let (group, rank) = v.as_str().rsplit_once('/').expect("scope group/rank");
    Scope {
        group: group.to_owned(),
        rank: rank.parse().expect("scope rank"),
    }
}

fn parse_node(v: &JsonValue) -> Node {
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

fn parse_launch(v: &JsonValue) -> TargetLaunch {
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

fn apply_spec(v: &JsonValue) -> UpdateSpec {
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
            recompute: v.get("recompute").as_bool(),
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
fn tag(r: &JsonValue) -> u64 {
    r.try_get("n").map_or(0, JsonValue::as_u64)
}

fn parse_event(v: &JsonValue) -> EngineEvent {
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
                "incorrect" => EngineReport::Fault(Failure::new(
                    FailureKind::Incorrect,
                    "incorrect".to_owned(),
                )),
                other => panic!("unknown report {other:?}"),
            };
            EngineEvent::Report { host, launch, report }
        }
        other => panic!("unknown event {other:?}"),
    }
}

/// The machine's input for the model's input `v` (a `done` made by consuming its effect).
fn input_of(v: &JsonValue, backend: &mut Backend, number: u64, now: u64, ctx: &str) -> Input {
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
            recompute: v.get("recompute").as_bool(),
            share: v.get("share").as_u64() as u32,
            now_ns: now,
        },
        "done" => backend.end(v, now, ctx),
        "retain" => Input::Retain {
            engines: v
                .get("engines")
                .as_arr()
                .iter()
                .map(|l| ("engine".to_owned(), l.as_u64()))
                .collect(),
            ended: v.get("reaped").as_arr().iter().map(JsonValue::as_u64).collect(),
            epochs: v.get("epochs").as_arr().iter().map(JsonValue::as_u64).collect(),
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

struct ConvergenceTraceState {
    updater: Updater,
    backend: Backend,
    now: u64,
}

struct ConvergenceReplay {
    file: fs::File,
    inputs: usize,
}

impl TraceReplay for ConvergenceReplay {
    type State = ConvergenceTraceState;

    fn trace_steps<'a>(&self, trace: &'a JsonValue) -> &'a [JsonValue] {
        trace.get("steps").as_arr()
    }

    fn has_init_step(&self) -> bool {
        false
    }

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        trace: &JsonValue,
        _steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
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
        ConvergenceTraceState {
            updater: u,
            backend: Backend::default(),
            now: 1_000,
        }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let ctx = format!("{} trace#{} step#{}", step.config, step.trace_index, step.step_index);
        state.now += 1_000;
        let u = &mut state.updater;
        let backend = &mut state.backend;
        match step.action {
            // An engine took the command at the head of its queue.
            "receive" => {
                let launch = step.step.get("launch").as_u64();
                backend.commands.get_mut(&launch).and_then(VecDeque::pop_front);
            }
            // The command at the head of an engine's queue did not reach it.
            "undeliver" => {
                let launch = step.step.get("launch").as_u64();
                let c = backend
                    .commands
                    .get_mut(&launch)
                    .and_then(VecDeque::pop_front)
                    .unwrap_or_else(|| panic!("{ctx}: no command queued at launch {launch}"));
                backend.undelivered.entry(launch).or_default().push_back(c);
            }
            "input" => {
                let v = step.step.get("input");
                let pre = daemon(u);
                let number = u.in_flight().map_or(0, |(n, _)| n);
                let input = input_of(v, backend, number, state.now, &ctx);
                u.take(input);
                let out = backend.collect(u);
                u.check().unwrap_or_else(|e| panic!("{ctx}: Updater::check: {e}"));
                let post = daemon(u);
                writeln!(
                    self.file,
                    "{{\"trace\":{},\"step\":{},\"pre\":{},\"input\":{},\"out\":{},\"post\":{}}}",
                    step.trace_index,
                    step.step.get("index").as_u64(),
                    pre.to_json(),
                    v.to_json(),
                    JsonValue::Arr(out).to_json(),
                    post.to_json(),
                )
                .expect("a transition is written");
                self.inputs += 1;
            }
            other => panic!("{ctx}: unknown step {other:?}"),
        }
        StepAction::Continue
    }
}

/// Replays each behaviour of `root` (`{"traces": [{"recs", "steps"}]}`), writing its
/// transitions to `export`.
fn run_convergence(root: &JsonValue, export: &Path) {
    let file = fs::File::create(export).expect("the transitions' file");
    let mut driver = ReplayDriver::new(ConvergenceReplay { file, inputs: 0 });
    let report = driver.run(root);
    let inputs = driver.into_inner().inputs;
    eprintln!("{}: {inputs} inputs replayed", report.config);
}

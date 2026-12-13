//! Shared convergence-model (`Updater.tla`) JSON projection of [`Updater`] state, inputs, and
//! outputs.
//!
//! Both the daemon's runtime trace writer (`backends/daemon/src/updates/update.rs`) and the TLC
//! trace replay driver (`tools/verification/convergence/scripts/replay.rs`) invoke these functions
//! directly against the updater's concrete state types, keeping one projection definition without
//! mirror structs or external JSON dependencies in `hlse-core`.

use std::collections::BTreeSet;

use super::{
    ActiveForm, ActiveUpdate, ClaimFinish, ClaimStep, Continuation, Effect, EngineCommand,
    EpochRecord, FailureKind, Input, Node, Outcome, Output, ProgramSwap, Retention, RetireClaims,
    UnavailableMark, UpdateConfig, UpdateForm, WHOLE, WorkerId,
};

/// Minimal dependency-free JSON builder implemented by both `serde_json::Value` (via a local
/// newtype in the daemon) and `hlse_core::replay::JsonValue` (in the TLC replay driver).
pub trait Json: Sized {
    fn null() -> Self;
    fn bool(value: bool) -> Self;
    fn uint(value: u64) -> Self;
    fn str(value: &str) -> Self;
    fn arr(items: Vec<Self>) -> Self;
    fn obj(fields: Vec<(&'static str, Self)>) -> Self;
    /// Builds a JSON object whose keys are owned strings (used for TLA+ function tables such as
    /// epoch records keyed by epoch number).
    fn map(fields: Vec<(String, Self)>) -> Self;
}

fn sorted<T: Ord + Clone>(items: &[T]) -> Vec<T> {
    let mut items = items.to_vec();
    items.sort();
    items.dedup();
    items
}

fn ints<J: Json>(items: impl IntoIterator<Item = u64>) -> J {
    J::arr(items.into_iter().map(J::uint).collect())
}

fn int_set<J: Json>(items: &[u64]) -> J {
    ints(sorted(items))
}

fn strs<J: Json>(items: &[String]) -> J {
    J::arr(items.iter().map(|s| J::str(s)).collect())
}

fn str_set<J: Json>(items: &[String]) -> J {
    strs(&sorted(items))
}

fn scopes_json<J: Json>(scopes: &[WorkerId]) -> J {
    let names: Vec<String> = scopes
        .iter()
        .map(|scope| format!("{}/{}", scope.group, scope.rank))
        .collect();
    str_set(&names)
}

/// Converts 0-based machine indices into sorted 1-based TLA+ indices.
fn indices_json<J: Json>(indices: &[usize]) -> J {
    let set: BTreeSet<usize> = indices.iter().copied().collect();
    ints(set.into_iter().map(|i| i.saturating_add(1) as u64))
}

/// Returns the sorted 1-based indices of `targets` whose `launch` appears in `launches`.
fn launch_indices_json<J: Json>(targets: &[Node], launches: &[u64]) -> J {
    let set: BTreeSet<usize> = targets
        .iter()
        .enumerate()
        .filter(|(_, target)| launches.contains(&target.launch))
        .map(|(index, _)| index)
        .collect();
    ints(set.into_iter().map(|i| i.saturating_add(1) as u64))
}

fn model_index(index: usize) -> u64 {
    index.saturating_add(1) as u64
}

fn node_json<J: Json>(node: &Node) -> J {
    J::obj(vec![
        ("launch", J::uint(node.launch)),
        ("host", J::str(&node.host)),
        ("head", J::uint(node.head)),
        ("layout", J::str(&node.layout)),
        ("epoch", J::uint(node.epoch)),
        ("scopes", scopes_json(&node.scopes)),
        ("gen", J::uint(node.generation.unwrap_or(0))),
        (
            "shares",
            J::str(match node.shares {
                None => "none",
                Some(true) => "yes",
                Some(false) => "no",
            }),
        ),
    ])
}

fn nodes_json<J: Json>(nodes: &[Node]) -> J {
    J::arr(nodes.iter().map(node_json).collect())
}

/// Planned launch record (`Updater.tla` `u.launches[i]`), which omits runtime `gen`/`shares`.
fn launch_json<J: Json>(node: &Node) -> J {
    J::obj(vec![
        ("launch", J::uint(node.launch)),
        ("host", J::str(&node.host)),
        ("head", J::uint(node.head)),
        ("layout", J::str(&node.layout)),
        ("epoch", J::uint(node.epoch)),
        ("scopes", scopes_json(&node.scopes)),
    ])
}

fn engines_json<J: Json>(engines: &[(String, u64)]) -> J {
    J::arr(
        engines
            .iter()
            .map(|(host, launch)| {
                J::obj(vec![("host", J::str(host)), ("launch", J::uint(*launch))])
            })
            .collect(),
    )
}

fn recovery_replicas_json<J: Json>(replicas: &[(u64, String)]) -> J {
    J::arr(
        replicas
            .iter()
            .map(|(replica, host)| {
                J::obj(vec![("replica", J::uint(*replica)), ("host", J::str(host))])
            })
            .collect(),
    )
}

fn program_json<J: Json>(program: Option<&ProgramSwap>) -> J {
    match program {
        Some(swap) => J::obj(vec![
            ("on", J::bool(true)),
            ("replicas", engines_json(&swap.replicas)),
            ("swapped", indices_json(&swap.swapped)),
            ("switched", J::bool(swap.switched)),
            ("standbys", engines_json(&swap.standbys)),
        ]),
        None => J::obj(vec![
            ("on", J::bool(false)),
            ("replicas", J::arr(Vec::new())),
            ("swapped", J::arr(Vec::new())),
            ("switched", J::bool(false)),
            ("standbys", J::arr(Vec::new())),
        ]),
    }
}

/// Projects an initial [`UpdateConfig`] into the `Updater.tla` `apply` input record.
pub fn spec_json<J: Json>(spec: &UpdateConfig, queued_retire: &[u64]) -> J {
    let form = match &spec.form {
        UpdateForm::Generation => "generation",
        UpdateForm::Epoch(_) => "epoch",
        UpdateForm::Program { .. } => "program",
        UpdateForm::Recovery { .. } => "recovery",
    };
    let (
        tmods,
        te,
        launches,
        recompute,
        complete,
        share,
        relaunch,
        tlayouts,
        bystanders,
        standbys,
        replicas,
        rhosts,
    ) = match &spec.form {
        UpdateForm::Generation => (
            spec.target_modules.as_str(),
            0,
            J::arr(Vec::new()),
            false,
            false,
            WHOLE,
            false,
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
        ),
        UpdateForm::Program { standbys } => (
            spec.target_modules.as_str(),
            0,
            J::arr(Vec::new()),
            false,
            false,
            WHOLE,
            false,
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            engines_json(standbys),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
        ),
        UpdateForm::Recovery {
            epoch,
            replicas,
            hosts,
        } => (
            spec.target_modules.as_str(),
            *epoch,
            J::arr(Vec::new()),
            false,
            false,
            WHOLE,
            false,
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            recovery_replicas_json(replicas),
            strs(hosts),
        ),
        UpdateForm::Epoch(plan) => (
            plan.modules.as_str(),
            plan.epoch,
            J::arr(plan.launches.iter().map(launch_json).collect()),
            plan.recompute,
            plan.complete,
            plan.share,
            plan.relaunch,
            str_set(&plan.target_layouts),
            nodes_json(&plan.bystanders),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
        ),
    };
    J::obj(vec![
        ("n", J::uint(spec.number)),
        ("form", J::str(form)),
        ("digest", J::str(&spec.digest)),
        ("se", J::uint(spec.serving_epoch)),
        ("nodes", nodes_json(&spec.nodes)),
        ("tmods", J::str(tmods)),
        ("source", J::bool(spec.has_package_source)),
        ("te", J::uint(te)),
        ("launches", launches),
        ("recompute", J::bool(recompute)),
        ("complete", J::bool(complete)),
        ("share", J::uint(u64::from(share))),
        ("relaunch", J::bool(relaunch)),
        ("tlayouts", tlayouts),
        ("retire", int_set(queued_retire)),
        ("bystanders", bystanders),
        ("standbys", standbys),
        ("replicas", replicas),
        ("rhosts", rhosts),
    ])
}

/// Projects [`ActiveUpdate`] into the `Updater.tla` active update record `u`.
pub fn active_json<J: Json>(u: &ActiveUpdate) -> J {
    let form = match &u.form {
        ActiveForm::Epoch(_) => "epoch",
        ActiveForm::Recovery(_) => "recovery",
        ActiveForm::Generation => "generation",
    };
    let tmods = match &u.form {
        ActiveForm::Epoch(ep) => ep.plan.modules.as_str(),
        ActiveForm::Generation | ActiveForm::Recovery(_) => u.target_modules.as_str(),
    };
    let incorrect = u
        .failure
        .as_ref()
        .is_some_and(|failure| failure.kind == FailureKind::Incorrect);
    let untrusted = u
        .failure
        .as_ref()
        .is_some_and(|failure| failure.kind.is_untrusted());

    let mut fields = vec![
        ("n", J::uint(u.number)),
        ("form", J::str(form)),
        ("digest", J::str(&u.digest)),
        ("se", J::uint(u.serving_epoch)),
        ("phase", J::str(u.stage.name())),
        ("back", J::bool(u.back)),
        ("failed", J::bool(u.failure.is_some())),
        ("incorrect", J::bool(incorrect)),
        ("untrusted", J::bool(untrusted)),
        ("commitAsked", J::bool(u.commit_asked)),
        ("trialBegan", J::bool(u.trial_began_ns.is_some())),
        ("switchBegan", J::bool(u.switch_began_ns.is_some())),
        ("nodes", nodes_json(&u.nodes)),
        ("acked", indices_json(&u.acknowledged)),
        ("tmods", J::str(tmods)),
        ("source", J::bool(u.has_package_source)),
        ("program", program_json(u.program.as_ref())),
    ];

    let (recovery_te, replicas, rhosts, started, rfailed) = match &u.form {
        ActiveForm::Recovery(r) => {
            let mut st = r.started.clone();
            st.sort_unstable();
            (
                r.epoch,
                recovery_replicas_json(&r.replicas),
                strs(&r.hosts),
                J::arr(
                    st.iter()
                        .map(|(replica, launch)| {
                            J::obj(vec![
                                ("replica", J::uint(*replica)),
                                ("launch", J::uint(*launch)),
                            ])
                        })
                        .collect(),
                ),
                !r.failed.is_empty(),
            )
        }
        ActiveForm::Generation | ActiveForm::Epoch(_) => (
            0,
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            J::arr(Vec::new()),
            false,
        ),
    };
    fields.extend([
        ("replicas", replicas),
        ("rhosts", rhosts),
        ("started", started),
        ("rfailed", J::bool(rfailed)),
    ]);

    match &u.form {
        ActiveForm::Epoch(ep) => fields.extend([
            ("te", J::uint(ep.plan.epoch)),
            (
                "launches",
                J::arr(ep.plan.launches.iter().map(launch_json).collect()),
            ),
            ("targets", nodes_json(&ep.targets)),
            ("build", J::str(ep.build.as_deref().unwrap_or(""))),
            ("parked", indices_json(&ep.parked)),
            ("tserving", indices_json(&ep.serving)),
            ("draining", J::bool(ep.draining)),
            ("drained", indices_json(&ep.drained)),
            ("tdraining", J::bool(ep.targets_draining)),
            ("tleft", indices_json(&ep.target_left)),
            ("texited", int_set(&ep.targets_exited)),
            ("prevExited", indices_json(&ep.previous_exited)),
            ("relaunchDue", indices_json(&ep.relaunch_due)),
            ("sanHeld", indices_json(&ep.held_sanitizers)),
            ("claimed", J::bool(ep.claimed)),
            ("recompute", J::bool(ep.plan.recompute)),
            ("complete", J::bool(ep.plan.complete)),
            ("share", J::uint(u64::from(ep.plan.share))),
            ("relaunch", J::bool(ep.plan.relaunch)),
            ("tlost", launch_indices_json(&ep.targets, &ep.lost)),
            (
                "trelaunchDue",
                launch_indices_json(&ep.targets, &ep.relaunching),
            ),
            ("tstaying", int_set(&ep.staying)),
            ("tlayouts", str_set(&ep.plan.target_layouts)),
            ("retire", int_set(&ep.retire)),
            ("bystanders", nodes_json(&ep.plan.bystanders)),
        ]),
        ActiveForm::Generation | ActiveForm::Recovery(_) => fields.extend([
            ("te", J::uint(recovery_te)),
            ("launches", J::arr(Vec::new())),
            ("targets", J::arr(Vec::new())),
            ("build", J::str("")),
            ("parked", J::arr(Vec::new())),
            ("tserving", J::arr(Vec::new())),
            ("draining", J::bool(false)),
            ("drained", J::arr(Vec::new())),
            ("tdraining", J::bool(false)),
            ("tleft", J::arr(Vec::new())),
            ("texited", J::arr(Vec::new())),
            ("prevExited", J::arr(Vec::new())),
            ("relaunchDue", J::arr(Vec::new())),
            ("sanHeld", J::arr(Vec::new())),
            ("claimed", J::bool(false)),
            ("recompute", J::bool(false)),
            ("complete", J::bool(false)),
            ("share", J::uint(u64::from(WHOLE))),
            ("relaunch", J::bool(false)),
            ("tlost", J::arr(Vec::new())),
            ("trelaunchDue", J::arr(Vec::new())),
            ("tstaying", J::arr(Vec::new())),
            ("tlayouts", J::arr(Vec::new())),
            ("retire", J::arr(Vec::new())),
            ("bystanders", J::arr(Vec::new())),
        ]),
    }

    J::obj(fields)
}

fn empty_finish_json<J: Json>() -> J {
    J::obj(vec![
        ("k", J::str("none")),
        ("retire", J::arr(Vec::new())),
        ("engines", J::arr(Vec::new())),
        ("growHosts", J::arr(Vec::new())),
        ("epoch", J::uint(0)),
        ("claimed", J::bool(false)),
    ])
}

fn finish_json<J: Json>(finish: &ClaimFinish) -> J {
    match finish {
        ClaimFinish::Prepare {
            retire,
            serving,
            hosts,
        } => J::obj(vec![
            ("k", J::str("prepare")),
            ("retire", int_set(retire)),
            ("engines", nodes_json(serving)),
            ("growHosts", str_set(hosts)),
            ("epoch", J::uint(0)),
            ("claimed", J::bool(false)),
        ]),
        ClaimFinish::Abandon {
            epoch,
            hosts,
            claimed,
        } => J::obj(vec![
            ("k", J::str("abandon")),
            ("retire", J::arr(Vec::new())),
            ("engines", J::arr(Vec::new())),
            ("growHosts", str_set(hosts)),
            ("epoch", J::uint(*epoch)),
            ("claimed", J::bool(*claimed)),
        ]),
        ClaimFinish::Commit {
            released_hosts,
            targets,
        } => J::obj(vec![
            ("k", J::str("commit")),
            ("retire", J::arr(Vec::new())),
            ("engines", nodes_json(targets)),
            ("growHosts", str_set(released_hosts)),
            ("epoch", J::uint(0)),
            ("claimed", J::bool(false)),
        ]),
        ClaimFinish::Rollback { released_hosts } => J::obj(vec![
            ("k", J::str("rollback")),
            ("retire", J::arr(Vec::new())),
            ("engines", J::arr(Vec::new())),
            ("growHosts", str_set(released_hosts)),
            ("epoch", J::uint(0)),
            ("claimed", J::bool(false)),
        ]),
    }
}

fn pending_entry_json<J: Json>(ticket: u64, index: u64, restore: bool, replica: u64) -> J {
    J::obj(vec![
        ("ticket", J::uint(ticket)),
        ("index", J::uint(index)),
        ("restore", J::bool(restore)),
        ("replica", J::uint(replica)),
    ])
}

/// Projects the active continuation (`Updater.tla` `cont`); `None` is `NoCont`.
pub fn continuation_json<J: Json>(cont: Option<&Continuation>) -> J {
    let (kind, ticket, next, hosts, steps, cursor, err, finish, stopped, awaiting, pending) =
        match cont {
            None => (
                "none",
                0,
                0,
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
            ),
            Some(Continuation::CopySources {
                hosts,
                next_index,
                ticket,
            }) => (
                "copies",
                *ticket,
                model_index(*next_index),
                strs(hosts),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
            ),
            Some(Continuation::HoldSanitizers { pending }) => (
                "sanitizers",
                0,
                0,
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(
                    pending
                        .iter()
                        .map(|(ticket, index)| {
                            pending_entry_json(*ticket, model_index(*index), false, 0)
                        })
                        .collect(),
                ),
            ),
            Some(Continuation::SpawnTargets {
                next_index, ticket, ..
            }) => (
                "spawns",
                *ticket,
                model_index(*next_index),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
            ),
            Some(Continuation::ClaimSeq {
                steps,
                cursor,
                first_error,
                finish,
                ticket,
                stopped,
                awaiting,
            }) => (
                "claims",
                ticket.unwrap_or(0),
                0,
                J::arr(Vec::new()),
                J::arr(steps.iter().map(claim_step_json).collect()),
                model_index(*cursor),
                first_error.is_some(),
                finish_json(finish),
                int_set(stopped),
                int_set(awaiting),
                J::arr(Vec::new()),
            ),
            Some(Continuation::Programs { pending }) => (
                "programs",
                0,
                0,
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(
                    pending
                        .iter()
                        .map(|(ticket, index, restore)| {
                            pending_entry_json(*ticket, model_index(*index), *restore, 0)
                        })
                        .collect(),
                ),
            ),
            Some(Continuation::Restarts { pending }) => (
                "restarts",
                0,
                0,
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(
                    pending
                        .iter()
                        .map(|(ticket, replica)| pending_entry_json(*ticket, 0, false, *replica))
                        .collect(),
                ),
            ),
            Some(Continuation::Publications { pending }) => (
                "publications",
                0,
                0,
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                0,
                false,
                empty_finish_json(),
                J::arr(Vec::new()),
                J::arr(Vec::new()),
                J::arr(
                    pending
                        .iter()
                        .map(|ticket| pending_entry_json(*ticket, 0, false, 0))
                        .collect(),
                ),
            ),
        };
    J::obj(vec![
        ("k", J::str(kind)),
        ("ticket", J::uint(ticket)),
        ("next", J::uint(next)),
        ("hosts", hosts),
        ("steps", steps),
        ("cursor", J::uint(cursor)),
        ("err", J::bool(err)),
        ("finish", finish),
        ("stopped", stopped),
        ("awaiting", awaiting),
        ("pending", pending),
    ])
}

/// Projects the weight retention in flight (`Updater.tla` `retention`); `None` is `NoRetention`.
pub fn retention_json<J: Json>(retention: Option<&Retention>) -> J {
    match retention {
        Some(r) => J::obj(vec![
            ("on", J::bool(true)),
            ("epochs", ints(r.epochs.iter().copied())),
            ("hosts", strs(&r.hosts)),
            (
                "stopping",
                J::arr(
                    r.stopping
                        .iter()
                        .map(|(ticket, launch)| {
                            J::obj(vec![
                                ("ticket", J::uint(*ticket)),
                                ("launch", J::uint(*launch)),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("unproven", J::bool(!r.unproven.is_empty())),
            ("began", J::bool(r.began)),
            ("keeping", ints(r.keeping.iter().copied())),
            ("failed", J::bool(!r.failed.is_empty())),
        ]),
        None => J::obj(vec![
            ("on", J::bool(false)),
            ("epochs", J::arr(Vec::new())),
            ("hosts", J::arr(Vec::new())),
            ("stopping", J::arr(Vec::new())),
            ("unproven", J::bool(false)),
            ("began", J::bool(false)),
            ("keeping", J::arr(Vec::new())),
            ("failed", J::bool(false)),
        ]),
    }
}

/// Projects a claim step (`Updater.tla` `ClaimSteps`).
fn claim_step_json<J: Json>(step: &ClaimStep) -> J {
    J::obj(vec![
        ("host", J::str(&step.host)),
        ("epoch", J::uint(step.epoch)),
        ("scopes", scopes_json(&step.scopes)),
        ("retire", int_set(&step.retire)),
        ("release", scopes_json(&step.release)),
        ("batch", J::uint(step.batch as u64)),
    ])
}

/// Projects the retirement in flight (`Updater.tla` `retirement`); `None` is `NoRetirement`.
pub fn retirement_json<J: Json>(retirement: Option<&RetireClaims>) -> J {
    match retirement {
        Some(r) => J::obj(vec![
            ("on", J::bool(true)),
            ("retiring", int_set(&r.epochs)),
            (
                "steps",
                J::arr(r.steps.iter().map(claim_step_json).collect()),
            ),
            ("cursor", J::uint(model_index(r.cursor))),
            ("ticket", J::uint(r.ticket)),
            ("err", J::bool(r.refused.is_some())),
        ]),
        None => J::obj(vec![
            ("on", J::bool(false)),
            ("retiring", J::arr(Vec::new())),
            ("steps", J::arr(Vec::new())),
            ("cursor", J::uint(0)),
            ("ticket", J::uint(0)),
            ("err", J::bool(false)),
        ]),
    }
}

/// Projects an [`Input::Retire`] into the `Updater.tla` `retire` input record: the serving
/// engines and the hosts to claim on.
pub fn retire_json<J: Json>(nodes: &[Node], hosts: &[String]) -> J {
    J::obj(vec![
        ("k", J::str("retire")),
        ("nodes", nodes_json(nodes)),
        ("hosts", strs(hosts)),
    ])
}

/// Projects an [`EngineCommand`] sent to launch `launch` in `Updater.tla` terms.
pub fn command_json<J: Json>(launch: u64, command: &EngineCommand) -> J {
    match command {
        EngineCommand::Prepare { update, generation } => J::obj(vec![
            ("k", J::str("prepare")),
            ("to", J::uint(launch)),
            ("n", J::uint(*update)),
            ("g", J::uint(*generation)),
        ]),
        EngineCommand::Switch { generation, update } => J::obj(vec![
            ("k", J::str("switch")),
            ("to", J::uint(launch)),
            ("g", J::uint(*generation)),
            ("n", J::uint(*update)),
        ]),
        EngineCommand::Commit { update } => J::obj(vec![
            ("k", J::str("commit")),
            ("to", J::uint(launch)),
            ("n", J::uint(*update)),
        ]),
        EngineCommand::Rollback {
            update, untrusted, ..
        } => J::obj(vec![
            ("k", J::str("rollback")),
            ("to", J::uint(launch)),
            ("n", J::uint(*update)),
            ("untrusted", J::bool(*untrusted)),
        ]),
        EngineCommand::Promote { recompute, grow } => J::obj(vec![
            ("k", J::str("promote")),
            ("to", J::uint(launch)),
            ("recompute", J::bool(*recompute)),
            ("grow", J::bool(*grow)),
        ]),
        EngineCommand::Drain {
            epoch,
            shrink,
            lend,
            complete,
        } => J::obj(vec![
            ("k", J::str("drain")),
            ("to", J::uint(launch)),
            ("epoch", J::uint(*epoch)),
            ("shrink", J::bool(*shrink)),
            ("lend", J::bool(*lend)),
            ("complete", J::bool(*complete)),
        ]),
        EngineCommand::Grow { update } => J::obj(vec![
            ("k", J::str("grow")),
            ("to", J::uint(launch)),
            ("n", J::uint(*update)),
        ]),
    }
}

/// Projects an [`Output`] into the model's `out` stream entry; returns `None` for local notices
/// and records not modeled in `out`. When `include_route` is `true`, [`Output::Route`] is emitted
/// as well (used by the TLC replay driver; the daemon states routing from supervision instead).
pub fn output_json<J: Json>(output: &Output, include_route: bool) -> Option<J> {
    let value = match output {
        Output::Adopt {
            launch,
            epoch: Some(epoch),
            ..
        } => J::obj(vec![
            ("k", J::str("adopt")),
            ("launch", J::uint(*launch)),
            ("epoch", J::uint(*epoch)),
        ]),
        Output::CopySource(copy) => J::obj(vec![
            ("k", J::str("copy")),
            ("ticket", J::uint(copy.ticket())),
            ("host", J::str(copy.host())),
        ]),
        Output::Spawn(spawn) => J::obj(vec![
            ("k", J::str("spawn")),
            ("ticket", J::uint(spawn.ticket())),
            ("launch", J::uint(spawn.launch())),
        ]),
        Output::Command(command) => command_json(command.launch(), command.command()),
        Output::Stop(stop) => J::obj(vec![
            ("k", J::str("stop")),
            ("ticket", J::uint(stop.ticket())),
            ("launch", J::uint(stop.launch())),
        ]),
        Output::Route { epoch, share } if include_route => J::obj(vec![
            ("k", J::str("route")),
            ("epoch", J::uint(*epoch)),
            ("share", J::uint(u64::from(*share))),
        ]),
        Output::Claim(claim) => J::obj(vec![
            ("k", J::str("claim")),
            ("ticket", J::uint(claim.ticket())),
            ("host", J::str(claim.host())),
            ("epoch", J::uint(claim.epoch())),
            ("scopes", scopes_json(claim.scopes())),
            ("retire", int_set(claim.retire())),
            ("release", scopes_json(claim.release())),
        ]),
        Output::Publish(publish) => J::obj(vec![
            ("k", J::str("publish")),
            ("ticket", J::uint(publish.ticket())),
            ("host", J::str(publish.host())),
            ("epoch", J::uint(publish.epoch())),
        ]),
        Output::KeepWeights(keep) => J::obj(vec![
            ("k", J::str("keep")),
            ("ticket", J::uint(keep.ticket())),
            ("host", J::str(keep.host())),
            ("epoch", J::uint(keep.epoch())),
            ("toHost", J::bool(false)),
        ]),
        Output::Relaunch(relaunch) => J::obj(vec![
            ("k", J::str("relaunch")),
            ("ticket", J::uint(relaunch.ticket())),
            ("launch", J::uint(relaunch.launch())),
        ]),
        Output::Revoke(revoke) => J::obj(vec![
            ("k", J::str("revoke")),
            ("ticket", J::uint(revoke.ticket())),
            ("launch", J::uint(revoke.launch())),
            ("epoch", J::uint(revoke.epoch())),
        ]),
        Output::Program(program) => J::obj(vec![
            ("k", J::str("program")),
            ("ticket", J::uint(program.ticket())),
            ("launch", J::uint(program.launch())),
            ("build", J::bool(program.builds())),
            ("restore", J::bool(program.restores())),
        ]),
        Output::Restart(restart) => J::obj(vec![
            ("k", J::str("restart")),
            ("ticket", J::uint(restart.ticket())),
            ("replica", J::uint(restart.replica())),
            ("epoch", J::uint(restart.epoch())),
        ]),
        Output::HoldSanitizer(hold) => J::obj(vec![
            ("k", J::str("hold_sanitizer")),
            ("ticket", J::uint(hold.ticket())),
            ("launch", J::uint(hold.launch())),
            ("held", J::bool(hold.held())),
        ]),
        Output::Retained { kept, .. } => {
            J::obj(vec![("k", J::str("retained")), ("kept", J::bool(*kept))])
        }
        _ => return None,
    };
    Some(value)
}

/// Projects an [`Input::Done`] into the `Updater.tla` `done` input record.
pub fn done_json<J: Json>(input: &Input) -> J {
    let Input::Done { done, .. } = input else {
        return J::obj(vec![("k", J::str("other"))]);
    };
    let effect = match done.effect() {
        Effect::CopySource { host } => J::obj(vec![("k", J::str("copy")), ("host", J::str(host))]),
        Effect::Spawn { launch, .. } => {
            J::obj(vec![("k", J::str("spawn")), ("launch", J::uint(*launch))])
        }
        Effect::Command {
            host,
            launch,
            update,
        } => J::obj(vec![
            ("k", J::str("command")),
            ("host", J::str(host)),
            ("launch", J::uint(*launch)),
            ("n", J::uint(update.unwrap_or(0))),
        ]),
        Effect::Stop { launch } => {
            J::obj(vec![("k", J::str("stop")), ("launch", J::uint(*launch))])
        }
        Effect::Claim { host, epoch } => J::obj(vec![
            ("k", J::str("claim")),
            ("host", J::str(host)),
            ("epoch", J::uint(*epoch)),
        ]),
        Effect::Publish { host, epoch } => J::obj(vec![
            ("k", J::str("publish")),
            ("host", J::str(host)),
            ("epoch", J::uint(*epoch)),
        ]),
        Effect::KeepWeights { host, epoch } => J::obj(vec![
            ("k", J::str("keep")),
            ("host", J::str(host)),
            ("epoch", J::uint(*epoch)),
        ]),
        Effect::Relaunch { launch } => J::obj(vec![
            ("k", J::str("relaunch")),
            ("launch", J::uint(*launch)),
        ]),
        Effect::Revoke { launch } => {
            J::obj(vec![("k", J::str("revoke")), ("launch", J::uint(*launch))])
        }
        Effect::Program { launch, restore } => J::obj(vec![
            ("k", J::str("program")),
            ("launch", J::uint(*launch)),
            ("restore", J::bool(*restore)),
        ]),
        Effect::Restart { replica } => J::obj(vec![
            ("k", J::str("restart")),
            ("replica", J::uint(*replica)),
        ]),
        Effect::HoldSanitizer { launch, held } => J::obj(vec![
            ("k", J::str("hold_sanitizer")),
            ("launch", J::uint(*launch)),
            ("held", J::bool(*held)),
        ]),
    };
    let (kind, launch, targets) = match done.outcome() {
        Outcome::Done => ("done", 0, Vec::new()),
        Outcome::Kept { .. } => ("kept", 0, Vec::new()),
        Outcome::Started(launch) => ("started", *launch, Vec::new()),
        Outcome::Failed(_) => ("failed", 0, Vec::new()),
        Outcome::FailedBeside { targets, .. } => ("failed", 0, sorted(targets)),
        Outcome::Unknown(_) => ("unknown", 0, Vec::new()),
        Outcome::Declined => ("declined", 0, Vec::new()),
    };
    let outcome = J::obj(vec![
        ("k", J::str(kind)),
        ("launch", J::uint(launch)),
        ("beside", ints(targets)),
    ]);
    J::obj(vec![
        ("k", J::str("done")),
        ("ticket", J::uint(done.ticket())),
        ("effect", effect),
        ("outcome", outcome),
    ])
}

/// Projects the storage held for engines not proven ended ([`super::Updater::held`]) into the
/// `Updater.tla` set `held` of `<<epoch, launch>>` pairs.
pub fn held_json<J: Json>(held: &[(u64, u64)]) -> J {
    J::arr(
        sorted(held)
            .into_iter()
            .map(|(epoch, launch)| J::arr(vec![J::uint(epoch), J::uint(launch)]))
            .collect(),
    )
}

/// Projects an [`Input::Adopt`] batch into the `Updater.tla` `adopt` input record.
pub fn adopt_json<J: Json>(
    records: &[(u64, EpochRecord)],
    marks: &[UnavailableMark],
    retire: &[u64],
    held: &[(u64, u64)],
) -> J {
    let recs: Vec<(String, J)> = records
        .iter()
        .map(|(epoch, record)| {
            (
                epoch.to_string(),
                J::obj(vec![
                    ("status", J::str(record.status.name())),
                    ("mods", J::str(&record.modules)),
                    ("prev", J::str(record.previous.as_deref().unwrap_or("none"))),
                    ("gen", J::uint(record.generation.unwrap_or(0))),
                ]),
            )
        })
        .collect();
    let unavailable: Vec<String> = marks.iter().map(|mark| mark.digest.clone()).collect();
    J::obj(vec![
        ("k", J::str("adopt")),
        ("recs", J::map(recs)),
        ("unavailable", str_set(&unavailable)),
        ("retire", int_set(retire)),
        ("held", held_json(held)),
    ])
}

//! The trace of convergence: every input the leader's updater and the deployment's revisions act
//! on, with what the daemon sent doing so and the state it left, in the terms of the convergence
//! model (`tools/verification/convergence`, `Updater.tla`), which `scripts/steps.py` there
//! checks each transition and each run against.
//!
//! A trace is one file of JSON lines per daemon process, `<directory>/<deployment>-<pid>.jsonl`,
//! when `update_config.trace` names the directory. Each line is one record:
//!
//! - `{"input": I, "out": [O...], "daemon": D}`: the updater acted on input `I` (an apply, the
//!   events of one wake, a commit, a rollback, a threshold that rolled the trial back, the trial's
//!   beginning, a relaunch, a response to a target's ask for room, a standby's promotion), sent the
//!   outputs `O` in order (commands to engines, requests to nodes with whether the node refused
//!   them, the epoch requests are routed to, the asks for room passed to the leader) and left the
//!   state `D` (the update in flight, the updates that ended, the marks, the epochs waiting to be
//!   retired and the epoch records);
//! - `{"input": I, "revisions": R}`: the deployment's revisions moved by `I` (a revision begun,
//!   locked, converged or ended, the revisions abandoned when a leader starts again, a start of
//!   the stored current revision) and are `R` (`current` and each revision's result and lock).
//!
//! The first record of each kind is an `open`, which states where the trace starts. A failure to
//! write stops the trace and not the daemon.

use std::io::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use proto::process::{self, command, report};

use crate::supervision::processes::Event;

/// Where a trace's records go.
#[derive(Debug)]
enum Sink {
    /// The trace's file, until a write failed.
    File(Option<std::io::BufWriter<std::fs::File>>),
    /// Records kept in memory, for a reader in this process.
    #[cfg(test)]
    Memory(Vec<Value>),
}

/// One daemon's trace of convergence.
#[derive(Debug)]
pub(crate) struct Trace {
    sink: Mutex<Sink>,
}

impl Trace {
    /// The trace of this daemon process of `deployment` in `directory`, created with it.
    ///
    /// # Errors
    ///
    /// Fails when the directory or the file cannot be created.
    pub(crate) fn open(directory: &Path, deployment: &str) -> std::io::Result<Arc<Self>> {
        std::fs::create_dir_all(directory)?;
        let path = directory.join(format!("{deployment}-{}.jsonl", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(Arc::new(Self {
            sink: Mutex::new(Sink::File(Some(std::io::BufWriter::new(file)))),
        }))
    }

    /// A trace whose records stay in memory ([`Self::records`]).
    #[cfg(test)]
    pub(crate) fn memory() -> Arc<Self> {
        Arc::new(Self {
            sink: Mutex::new(Sink::Memory(Vec::new())),
        })
    }

    /// The records a memory trace holds, oldest first.
    #[cfg(test)]
    pub(crate) fn records(&self) -> Vec<Value> {
        match &*service::lock(&self.sink) {
            Sink::Memory(records) => records.clone(),
            Sink::File(_) => Vec::new(),
        }
    }

    /// Appends `record`, flushed, so that a daemon that ends abruptly leaves every record it
    /// wrote.
    pub(crate) fn record(&self, record: &Value) {
        match &mut *service::lock(&self.sink) {
            Sink::File(file) => {
                let Some(writer) = file.as_mut() else {
                    return;
                };
                let written = serde_json::to_writer(&mut *writer, record)
                    .map_err(std::io::Error::other)
                    .and_then(|()| writer.write_all(b"\n"))
                    .and_then(|()| writer.flush());
                if let Err(error) = written {
                    tracing::warn!(%error, "the convergence trace stopped: a record was not written");
                    *file = None;
                }
            }
            #[cfg(test)]
            Sink::Memory(records) => records.push(record.clone()),
        }
    }
}

/// A short name of `value`: the first 12 hexadecimal digits of its digest
/// ([`super::digest_of`]), which names a module set or a layout in a trace.
pub(crate) fn name_of(value: &impl serde::Serialize) -> String {
    let mut digest = super::digest_of(value);
    digest.truncate(12);
    digest
}

/// The short name of an epoch's build configuration as the model names it (`mods`, `tmods` and
/// `prev` of `Updater.tla`): the name of what built the epoch apart from the build its engines
/// run. The trace states that build apart (`build`), and the first target engine's hello writes
/// it into the epoch's record (`Update::hello`), which leaves what built the epoch as it was.
pub(crate) fn config_name(config: &proto::config::EngineConfig) -> String {
    let mut built = config.clone();
    built.executable = String::new();
    name_of(&built)
}

/// The scopes `scopes` as the model names them: `group/rank`.
pub(crate) fn scopes(scopes: &[process::Scope]) -> Value {
    let mut names: Vec<String> = scopes
        .iter()
        .map(|scope| format!("{}/{}", scope.group, scope.rank))
        .collect();
    names.sort();
    names.dedup();
    json!(names)
}

/// One event of a wake as the model's `advance` input states it.
pub(crate) fn event(event: &Event) -> Value {
    match event {
        Event::Hello {
            host,
            generation,
            build,
        } => json!({"k": "hello", "host": host, "launch": generation, "build": build}),
        Event::Report {
            host,
            generation,
            report,
        } => json!({"k": "report", "host": host, "launch": generation, "r": report_of(report)}),
        Event::Exit {
            host, generation, ..
        } => json!({"k": "exit", "host": host, "launch": generation}),
    }
}

/// A report as the model states it: what the update reads of it. Every report a failure is made
/// of (`Failure::of_report`) is a `fault`.
fn report_of(report: &process::Report) -> Value {
    match &report.kind {
        Some(report::Kind::Prepared(prepared)) => {
            json!({"k": "prepared", "g": prepared.generation})
        }
        Some(report::Kind::PrepareFailed(_)) => json!({"k": "prepare_failed"}),
        Some(report::Kind::Switched(switched)) => {
            json!({"k": "switched", "g": switched.generation})
        }
        Some(report::Kind::RolledBack(_)) => json!({"k": "rolled_back"}),
        Some(report::Kind::Parked(parked)) => json!({
            "k": "parked",
            "g": parked.generation,
            "shares": match parked.shares_regions {
                None => "none",
                Some(true) => "yes",
                Some(false) => "no",
            },
        }),
        Some(report::Kind::Serving(serving)) => json!({"k": "serving", "g": serving.generation}),
        Some(report::Kind::Drained(drained)) => json!({"k": "drained", "epoch": drained.epoch}),
        Some(report::Kind::Shrunk(shrunk)) => json!({"k": "shrunk", "host": shrunk.host}),
        Some(report::Kind::RoomWanted(wanted)) => json!({"k": "room_wanted", "id": wanted.id}),
        _ if proto::admin::Failure::of_report(report).is_some() => json!({"k": "fault"}),
        _ => json!({"k": "other"}),
    }
}

/// A command to the engine of launch generation `launch` as the model states it.
pub(crate) fn command_of(launch: u64, command: &process::Command) -> Value {
    match &command.kind {
        Some(command::Kind::Prepare(_)) => json!({"k": "prepare", "to": launch}),
        Some(command::Kind::Switch(switch)) => {
            json!({"k": "switch", "to": launch, "g": switch.generation})
        }
        Some(command::Kind::Commit(_)) => json!({"k": "commit", "to": launch}),
        Some(command::Kind::Rollback(_)) => json!({"k": "rollback", "to": launch}),
        Some(command::Kind::Promote(promote)) => json!({
            "k": "promote", "to": launch, "recompute": promote.recompute, "grow": promote.grow,
        }),
        Some(command::Kind::Drain(drain)) => json!({
            "k": "drain", "to": launch, "epoch": drain.epoch, "shrink": drain.shrink,
            "complete": drain.complete,
        }),
        Some(command::Kind::Grow(_)) => json!({"k": "grow", "to": launch}),
        Some(command::Kind::Room(room)) => json!({
            "k": "room", "to": launch, "id": room.id, "refused": !room.refused.is_empty(),
        }),
        Some(command::Kind::Pause(_)) => json!({"k": "pause", "to": launch}),
        None => json!({"k": "none", "to": launch}),
    }
}

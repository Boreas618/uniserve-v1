//! The deployment's revisions: every package the deployment converged to, kept in its persistent
//! state directory, and the link to the one that serves (the architecture documentation,
//! the architecture documentation).
//!
//! ```text
//! <state>/
//!   revisions/
//!     41/  source/  module_keys  revision.toml
//!     42/  source/  module_keys  revision.toml
//!   current -> revisions/41
//! ```
//!
//! `source/` holds the root package's own files (its `Cargo.toml` and `Cargo.lock` among them);
//! `revision.toml` records where it was read from (its address, the commit, the digest of what
//! its module is built from), the lock of each checkpoint it resolved (the commit and folder
//! its model, adapter and base were read at), the version of `hlse`, who submitted it, which
//! options changed and how each took effect, and how the change ended. A revision started again
//! resolves its checkpoints through those locks, so it serves the weights it was resolved to
//! whatever its package's references name by then.
//!
//! `module_keys` records the key of every compiled module the revision's engines loaded
//! (`builder::Key`, one per line, ascending; the architecture documentation). A revision begins with the
//! keys of the current one, whose modules its engines start out holding, and each key an engine
//! reports while the revision is the newest ([`record_module_keys`]) is added. Every engine
//! started for the revision, a relaunch, a standby, an epoch's target, a node's restart, is
//! launched with the record ([`recorded_module_keys`]) and finds those modules in the compile
//! cache by their keys, compiling none of them.
//!
//! A change writes its revision's directory, synced, before it converges ([`Revisions::begin`]);
//! once it converged, `current` is replaced by a link to it in one rename
//! ([`Revisions::converged`]), and a change that did not converge records why and leaves
//! `current` where it was ([`Revisions::ended`]). So the disk and the serving deployment
//! correspond at every moment: what serves is the revision `current` names, or the one that
//! converges. A leader that crashed while a revision converged finds it without a result when it
//! opens the directory again and records it abandoned. Nix keeps its generations the same way.
//!
//! The directory is per deployment and node, under the user's state directory
//! (`$XDG_STATE_HOME`, else `~/.local/state`), never the runtime directory, which ends with the
//! user's session.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use anyhow::{Context as _, ensure};
use proto::reload::{Change, UpdateKind, UpdateKinds};
use serde::{Deserialize, Serialize};

use super::Package;

/// The file of a revision that records its change.
const RECORD: &str = "revision.toml";

/// The directory of a revision that holds the root package's files.
const SOURCE: &str = "source";

/// The file of a revision that records the key of every compiled module its engines loaded.
const MODULE_KEYS: &str = "module_keys";

/// The link to the revision that serves.
const CURRENT: &str = "current";

/// The directory of the revisions.
const REVISIONS: &str = "revisions";

/// Durable role marker written by a leader before sending switchover state to its target
/// (`Leadership.tla`: `roles[Old] = "handing"`).
const SWITCHING: &str = "switching.toml";

/// Durable switchover outcome written by a target node when taking or refusing a switchover
/// (`Leadership.tla`: `answer`).
const SWITCHOVER: &str = "switchover.toml";

/// Durable record of an in-progress planned leader switchover written synced before sending state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Switching {
    /// Target host identity (`hosts[0]` of the switching revision).
    pub target: String,
    /// Target IP address so a restarted switching node can query the target.
    pub target_address: String,
    /// Converging revision number handed to the target.
    pub revision: u64,
    /// Join port of the target package (0 when single-node).
    #[serde(default)]
    pub join_port: u16,
}

/// Decisive outcome recorded by a target node for a switchover revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SwitchoverDecision {
    Taken,
    Refused { reason: String },
}

/// Durable answer recorded in `switchover.toml` on the switchover target node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchoverAnswer {
    pub revision: u64,
    #[serde(flatten)]
    pub outcome: SwitchoverDecision,
}

/// One stored revision serialized for cross-host leader switchover.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedRevision {
    pub number: u64,
    pub record_toml: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module_keys: Option<String>,
    pub source: BTreeMap<PathBuf, Vec<u8>>,
}

/// Snapshot of a leader's persistent revisions directory for cross-host leader switchover.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedRevisions {
    pub current: Option<u64>,
    pub revisions: Vec<ExportedRevision>,
}

/// The revisions a state directory keeps when no option states another number, beside the
/// current one and the one that converges.
pub const KEPT: usize = 64;

/// How a revision's change ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// The change is converging; nothing decided it yet.
    Converging,
    /// The deployment converged to it, and `current` names it.
    Converged,
    /// The change was refused or failed before it served, or its trial rolled it back; the
    /// deployment serves what `current` names.
    RolledBack,
    /// The leader ended while it converged, and it never served.
    Abandoned,
}

/// One option a revision changed: its path, how its change took effect, and its value before and
/// after, as its `config.toml` writes it (absent when the option is at its default).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diff {
    pub path: String,
    pub effect: UpdateKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous: Option<toml::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<toml::Value>,
}

/// What a revision's `revision.toml` records: when it was written and who submitted it, what it changed
/// and how, and how its change ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The revision's number.
    pub revision: u64,
    /// When the change began, in RFC 3339.
    pub time: String,
    /// Who submitted it: `start` for the package a node started with, `operator` for a run of
    /// `hlse serve` while the deployment serves, or the name of the controller whose
    /// returned options it is.
    pub submitter: String,
    /// Where the package was read from: its address, the directory, the commit and the digest
    /// of what its module is built from.
    pub source: super::Source,
    /// The sources the revision's checkpoints resolved to, each locked at the commit its
    /// resolution read (`hf://<owner>/<name>@<commit>[/<folder>]`): the model's, the adapter's
    /// and the base release's. A checkpoint read in place from a directory has none.
    #[serde(default, skip_serializing_if = "proto::checkpoint::Locks::is_empty")]
    pub checkpoints: proto::checkpoint::Locks,
    /// The built-in packages the revision is served with: their directory and the digest of
    /// their source as the package was read. Absent for a revision an executable that compiled
    /// its built-in packages in recorded, which differs from every built-in package read since.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtins: Option<proto::config::Package>,
    /// The version of `hlse` that converged it, with the digest of its executable.
    pub hlse: String,
    /// The heaviest effect of the change; absent for a change of nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect: Option<UpdateKind>,
    /// How the change ended.
    pub result: Status,
    /// Why it did not converge.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// How long it took to converge or to fail, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// The rows (real requests) the sanitizer calibrated the bounds it admitted the
    /// change under on, the fewest any engine stated (`proto::replay::calibration_statement`);
    /// absent for a change no sanitizer calibrated a bound for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_rows: Option<u64>,
    /// The rows the batch those real rows came from replayed once they were placed to the width
    /// the calibration is designed for, each real row counted once per position it was placed at
    /// (`proto::replay::calibration_statement`); present exactly when `calibration_rows` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_placements: Option<u64>,
    /// The options it changed.
    pub changes: Vec<Diff>,
}

/// A deployment's persistent state directory on this node.
#[derive(Debug)]
pub struct Revisions {
    root: PathBuf,
    /// The trace of convergence each change of the revisions is recorded in, once one is attached
    /// ([`Self::trace_to`]).
    trace: OnceLock<Arc<super::trace::Trace>>,
}

/// The persistent state directory of `deployment` on this node: `hlse/deployments/<name>`
/// in `$XDG_STATE_HOME`, else in `~/.local/state`.
///
/// # Errors
///
/// Fails when neither variable names a directory.
pub fn directory(deployment: &str) -> anyhow::Result<PathBuf> {
    let base = match std::env::var_os("XDG_STATE_HOME").filter(|value| !value.is_empty()) {
        Some(state) => PathBuf::from(state),
        None => std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .map(|home| PathBuf::from(home).join(".local/state"))
            .context("neither XDG_STATE_HOME nor HOME names the user's state directory")?,
    };
    Ok(base.join("hlse/deployments").join(deployment))
}

impl Revisions {
    /// Opens the state directory `root`, creating it when missing.
    ///
    /// # Errors
    ///
    /// Fails when the directory cannot be created.
    pub fn open(root: PathBuf) -> anyhow::Result<Self> {
        std::fs::create_dir_all(root.join(REVISIONS))
            .with_context(|| format!("creating the state directory {}", root.display()))?;
        Ok(Self {
            root,
            trace: OnceLock::new(),
        })
    }

    /// The state directory of `deployment` on this node, when it holds revisions; it is not
    /// created.
    ///
    /// # Errors
    ///
    /// Fails when neither variable names the user's state directory.
    fn existing(deployment: &str) -> anyhow::Result<Option<Self>> {
        let root = directory(deployment)?;
        Ok(root.join(REVISIONS).is_dir().then(|| Self {
            root,
            trace: OnceLock::new(),
        }))
    }

    /// Records every change of the revisions from now on in `trace`, starting with the
    /// revisions as they are; a trace attached already stays.
    pub(crate) fn trace_to(&self, trace: Arc<super::trace::Trace>) {
        if self.trace.set(trace).is_ok() {
            self.traced(serde_json::json!({"k": "open"}));
        }
    }

    /// Records that a start brings up revision `number`, the current one, from its stored
    /// package.
    pub(crate) fn started(&self, number: u64) {
        self.traced(serde_json::json!({"k": "start", "rev": number}));
    }

    /// The revisions in the terms of the convergence model (`tools/verification/convergence`,
    /// `cur` and `revs` of `Updater.tla`): the revision `current` names (0 for none), and each
    /// stored revision's result.
    fn model(&self) -> anyhow::Result<serde_json::Value> {
        let mut revisions = serde_json::Map::new();
        for number in self.numbers()? {
            let result = match self.record(number)?.result {
                Status::Converging => "converging",
                Status::Converged => "converged",
                Status::RolledBack => "rolled_back",
                Status::Abandoned => "abandoned",
            };
            revisions.insert(number.to_string(), serde_json::json!({"result": result}));
        }
        Ok(serde_json::json!({"cur": self.current()?.unwrap_or(0), "revs": revisions}))
    }

    /// Records `input` in the trace with the revisions it left; nothing without a trace.
    fn traced(&self, input: serde_json::Value) {
        let Some(trace) = self.trace.get() else {
            return;
        };
        match self.model() {
            Ok(revisions) => {
                trace.record(&serde_json::json!({"input": input, "revisions": revisions}))
            }
            Err(error) => {
                tracing::warn!("the convergence trace could not read the revisions: {error:#}")
            }
        }
    }

    /// Records every revision that never got a result as abandoned: it was converging when its
    /// leader ended, and a leader that starts again converges no revision yet. An exec's
    /// next image, which goes on with the change the previous image began, abandons nothing.
    ///
    /// # Errors
    ///
    /// Fails when the directory cannot be read or a record cannot be rewritten.
    pub fn abandon(&self) -> anyhow::Result<()> {
        for number in self.numbers()? {
            let mut record = self.record(number)?;
            if record.result == Status::Converging {
                record.result = Status::Abandoned;
                record.reason = Some("the leader ended while the revision converged".to_owned());
                self.write_record(&record)?;
            }
        }
        self.traced(serde_json::json!({"k": "abandon"}));
        Ok(())
    }

    /// The state directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The directory of revision `number`.
    fn path(&self, number: u64) -> PathBuf {
        self.root.join(REVISIONS).join(number.to_string())
    }

    /// The numbers of every stored revision, ascending.
    fn numbers(&self) -> anyhow::Result<Vec<u64>> {
        let directory = self.root.join(REVISIONS);
        let mut numbers = Vec::new();
        for entry in std::fs::read_dir(&directory)
            .with_context(|| format!("reading {}", directory.display()))?
        {
            let entry = entry.with_context(|| format!("reading {}", directory.display()))?;
            // A directory a crash left before its rename has a suffix and is no revision.
            if let Some(number) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse().ok())
            {
                numbers.push(number);
            }
        }
        numbers.sort_unstable();
        Ok(numbers)
    }

    /// The revision `current` names, if any.
    ///
    /// # Errors
    ///
    /// Fails when the link names no revision.
    pub fn current(&self) -> anyhow::Result<Option<u64>> {
        let link = self.root.join(CURRENT);
        match std::fs::read_link(&link) {
            Ok(target) => {
                let number = target
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.parse().ok())
                    .with_context(|| format!("{} names no revision", link.display()))?;
                Ok(Some(number))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("reading {}", link.display())),
        }
    }

    /// Revision `number`'s record.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be read.
    pub fn record(&self, number: u64) -> anyhow::Result<Record> {
        let path = self.path(number).join(RECORD);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("reading {}", path.display()))
    }

    /// Revision `number`: its package and record, preserving the built-in packages recorded for
    /// that revision so edits to built-in packages are detected as changes against the serving
    /// revision.
    ///
    /// # Errors
    ///
    /// Fails when the revision is missing or does not read.
    pub fn load(&self, number: u64) -> anyhow::Result<(Package, Record)> {
        let path = self.path(number);
        let record = self.record(number)?;
        let files = copied_files(&path.join(SOURCE))?;
        let source = record.source.clone();
        let builtins = record
            .builtins
            .clone()
            .with_context(|| format!("revision {number} records no built-in package snapshot"))?;
        let mut package = Package::from_files(files, source)
            .with_context(|| format!("reading revision {number}'s package"))?;
        package.config.engine.builtins = Some(builtins);
        Ok((package, record))
    }

    /// Selects the stored revision to roll back to from the current serving revision.
    ///
    /// - When `requested` is `Some(target)`, requires `target` to differ from the current
    ///   revision and to have converged (`Status::Converged`).
    /// - When `requested` is `None`, scans stored revisions strictly below `current` in
    ///   descending order and selects the most recent `Status::Converged` revision whose package
    ///   differs from the current serving package and is not rejected by `is_unavailable`.
    ///
    /// # Errors
    ///
    /// Fails when there is no serving revision, `requested` is invalid or did not converge, or
    /// no earlier eligible converged revision exists.
    pub fn rollback_target(
        &self,
        requested: Option<u64>,
        is_unavailable: impl Fn(&Package) -> bool,
    ) -> anyhow::Result<u64> {
        let current = self
            .current()?
            .context("the deployment has no serving revision to roll back from")?;
        if let Some(target) = requested {
            ensure!(
                target != current,
                "revision {target} is already the serving revision"
            );
            let record = self
                .record(target)
                .with_context(|| format!("revision {target} is not stored"))?;
            ensure!(
                record.result == Status::Converged,
                "revision {target} cannot be rolled back to because its result is {:?}",
                record.result
            );
            return Ok(target);
        }

        let (current_package, _) = self.load(current)?;
        for number in self.numbers()?.into_iter().rev() {
            if number >= current {
                continue;
            }
            let Ok(record) = self.record(number) else {
                continue;
            };
            if record.result != Status::Converged {
                continue;
            }
            let Ok((candidate, _)) = self.load(number) else {
                continue;
            };
            if crate::package::same(&current_package, &candidate) {
                continue;
            }
            if is_unavailable(&candidate) {
                continue;
            }
            return Ok(number);
        }

        anyhow::bail!(
            "no earlier converged revision is available to roll back to from revision {current}"
        )
    }

    /// Returns all earlier `Status::Converged` revisions strictly below `current`, ordered from
    /// newest to oldest, whose stored package differs from the current serving package.
    ///
    /// # Errors
    ///
    /// Fails when there is no serving revision or the current revision cannot be loaded.
    pub fn rollback_candidates(&self) -> anyhow::Result<Vec<(u64, Package, Record)>> {
        let current = self
            .current()?
            .context("the deployment has no serving revision to roll back from")?;
        let (current_package, _) = self.load(current)?;
        let mut candidates = Vec::new();
        for number in self.numbers()?.into_iter().rev() {
            if number >= current {
                continue;
            }
            let Ok(record) = self.record(number) else {
                continue;
            };
            if record.result != Status::Converged {
                continue;
            }
            let Ok((candidate, record)) = self.load(number) else {
                continue;
            };
            if crate::package::same(&current_package, &candidate) {
                continue;
            }
            candidates.push((number, candidate, record));
        }
        Ok(candidates)
    }

    /// Revision `number` refreshed to this executable image's built-in packages, used after a
    /// daemon `exec` so the newly executed image serves the revision with the built-in packages
    /// of its own sysroot (`builder::sysroot`) and records them on the revision.
    ///
    /// # Errors
    ///
    /// Fails when the revision is missing, does not read, or cannot be updated.
    pub fn load_for_image(&self, number: u64) -> anyhow::Result<(Package, Record)> {
        let (mut package, mut record) = self.load(number)?;
        let sysroot = builder::sysroot::locate()?;
        let builtins = builder::package::builtins(sysroot.path()).with_context(|| {
            format!(
                "reading this image's built-in packages in {} (named by {})",
                sysroot.path().display(),
                sysroot.origin()
            )
        })?;
        if record.builtins.as_ref() != Some(&builtins) {
            self.serve_with(number, &builtins)?;
            record.builtins = Some(builtins.clone());
        }
        package.config.engine.builtins = Some(builtins);
        Ok((package, record))
    }

    /// Writes the next revision, `package` as `submitter` submitted it, with the `changes` it makes of
    /// `previous` (the current revision's package, `None` for a deployment that starts from
    /// nothing) and the `checkpoints` its configuration resolved to, synced, and returns its
    /// number. `image` states that the change runs another `hlse` executable, which the
    /// daemon's exec takes whatever options change. Its change is converging until
    /// [`Self::converged`] or [`Self::ended`] decides it.
    ///
    /// # Errors
    ///
    /// Fails when the revision cannot be written.
    pub fn begin(
        &self,
        package: &Package,
        submitter: &str,
        previous: Option<&Package>,
        changes: &[Change],
        image: bool,
        checkpoints: &proto::checkpoint::Locks,
    ) -> anyhow::Result<u64> {
        let number = self.numbers()?.last().map_or(1, |last| last + 1);
        let previous_table = previous
            .map(super::text)
            .transpose()?
            .map(|text| text.parse::<toml::Table>())
            .transpose()
            .context("reading the previous revision's configuration")?;
        let next_table = super::text(package)?
            .parse::<toml::Table>()
            .context("reading the revision's configuration")?;
        let record = Record {
            revision: number,
            time: format_rfc3339_millis(SystemTime::now()),
            submitter: submitter.to_owned(),
            source: package.source.clone(),
            checkpoints: checkpoints.clone(),
            builtins: package.config.engine.builtins.clone(),
            hlse: super::hlse_version(),
            effect: if image {
                Some(UpdateKind::Daemon)
            } else {
                UpdateKinds::of(changes).heaviest()
            },
            result: Status::Converging,
            reason: None,
            seconds: None,
            calibration_rows: None,
            calibration_placements: None,
            changes: changes
                .iter()
                .map(|change| Diff {
                    path: change.path.clone(),
                    effect: change.effect,
                    previous: previous_table
                        .as_ref()
                        .and_then(|table| value_at(table, &change.path)),
                    next: value_at(&next_table, &change.path),
                })
                .collect(),
        };

        let record = toml::to_string_pretty(&record).context("printing the revision's record")?;
        // The revision's engines start out holding the current revision's modules.
        let keys = match self.current()? {
            Some(current) => lines(&self.module_keys(current)?),
            None => String::new(),
        };
        let staged = self.stage(
            number,
            &package.files,
            (!keys.is_empty()).then_some(keys.as_str()),
            &record,
        )?;
        let path = self.path(number);
        std::fs::rename(&staged, &path)
            .with_context(|| format!("renaming {} into place", staged.display()))?;
        sync_directory(&self.root.join(REVISIONS))?;
        self.traced(serde_json::json!({"k": "begin", "rev": number}));
        Ok(number)
    }

    /// Writes revision `number`'s directory under a name that is no number, `<number>.new` in
    /// `revisions`, and returns it for the caller to rename into place, so a crash never leaves a
    /// partial revision: the root package's `source` files, the module `keys` when there are any,
    /// and the `record`. Every file is written and synced at once, the syncs overlapped
    /// ([`write_tree`]): the directory is renamed into place only once all of them are durable,
    /// so a revision is whole or absent, and its syncs cost a network file system one round trip
    /// rather than one per file. A directory a crash left under that name is removed first.
    ///
    /// # Errors
    ///
    /// Fails when the directory cannot be removed or a file cannot be written or synced.
    fn stage(
        &self,
        number: u64,
        source: &BTreeMap<PathBuf, Vec<u8>>,
        keys: Option<&str>,
        record: &str,
    ) -> anyhow::Result<PathBuf> {
        let temporary = self.root.join(REVISIONS).join(format!("{number}.new"));
        if temporary.exists() {
            std::fs::remove_dir_all(&temporary)
                .with_context(|| format!("removing {}", temporary.display()))?;
        }
        let source_directory = temporary.join(SOURCE);
        let mut files: Vec<(PathBuf, &[u8])> = source
            .iter()
            .map(|(path, contents)| (source_directory.join(path), contents.as_slice()))
            .collect();
        if let Some(keys) = keys {
            files.push((temporary.join(MODULE_KEYS), keys.as_bytes()));
        }
        files.push((temporary.join(RECORD), record.as_bytes()));
        write_tree(&files)?;
        Ok(temporary)
    }

    /// The keys revision `number` records of the compiled modules its engines loaded, ascending;
    /// none when it records no file of them.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn module_keys(&self, number: u64) -> anyhow::Result<BTreeSet<String>> {
        let path = self.path(number).join(MODULE_KEYS);
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok(text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .collect()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(BTreeSet::new()),
            Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// The revision a running engine belongs to: the newest one that converges, or the current
    /// one when none converges; `None` before any revision.
    ///
    /// # Errors
    ///
    /// Fails when the directory or a record cannot be read.
    fn newest(&self) -> anyhow::Result<Option<u64>> {
        let current = self.current()?;
        for number in self.numbers()?.into_iter().rev() {
            if Some(number) == current || self.record(number)?.result == Status::Converging {
                return Ok(Some(number));
            }
        }
        Ok(current)
    }

    /// Adds `keys` to the record of the newest revision ([`Self::newest`]), synced; nothing when
    /// it records every one already.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be read or written.
    pub fn add_module_keys(&self, keys: &[String]) -> anyhow::Result<()> {
        let Some(number) = self.newest()? else {
            return Ok(());
        };
        let mut recorded = self.module_keys(number)?;
        let before = recorded.len();
        recorded.extend(keys.iter().cloned());
        if recorded.len() == before {
            return Ok(());
        }
        write_synced(
            &self.path(number).join(MODULE_KEYS),
            lines(&recorded).as_bytes(),
        )
    }

    /// Records that the deployment converged to revision `number` after `seconds`, and makes it
    /// current: a new link is renamed over `current`, so `current` names one revision or the
    /// other at every moment. `modules` is the effect the change of the modules (`"package"`,
    /// `"builtins"`) took when it was not the [`UpdateKind::Generation`] their options declare, which
    /// their changes are recorded as in the same write: [`UpdateKind::Program`] for a change the
    /// serving engines swapped at a step boundary, their modules differing in host code alone;
    /// [`UpdateKind::Epoch`] for one whose modules read weights the serving epoch did not hold.
    /// `calibration` is the sample the sanitizer calibrated the bounds it admitted the change
    /// under on, `(rows, placements)` ([`Record::calibration_rows`],
    /// [`Record::calibration_placements`]). The revisions beyond the newest few stay until
    /// [`Self::prune`].
    ///
    /// # Errors
    ///
    /// Fails when the record or the link cannot be written.
    pub fn converged(
        &self,
        number: u64,
        seconds: f64,
        (modules, calibration): (Option<UpdateKind>, Option<(u64, u64)>),
    ) -> anyhow::Result<()> {
        self.record_converged(number, seconds, (modules, calibration))?;
        self.make_current(number)
    }

    /// Records in revision `number`'s record that it converged after `seconds`, by this image,
    /// its module changes as `modules` when stated and the sample its bounds were calibrated on
    /// ([`Self::converged`]); returns the record written.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be read or written.
    fn record_converged(
        &self,
        number: u64,
        seconds: f64,
        (modules, calibration): (Option<UpdateKind>, Option<(u64, u64)>),
    ) -> anyhow::Result<Record> {
        let mut record = self.record(number)?;
        if let Some(effect) = modules {
            modules_took(&mut record, effect);
        }
        // The image that converged it, which an exec the change took replaced since its begin.
        record.hlse = super::hlse_version();
        record.result = Status::Converged;
        record.seconds = Some(seconds);
        record.calibration_rows = calibration.map(|(rows, _)| rows);
        record.calibration_placements = calibration.map(|(_, placements)| placements);
        self.write_record(&record)?;
        Ok(record)
    }

    /// Makes revision `number` current: a new link is renamed over `current`, so `current` names
    /// one revision or the other at every moment; the state directory is synced and the
    /// convergence traced.
    ///
    /// # Errors
    ///
    /// Fails when the link cannot be written.
    fn make_current(&self, number: u64) -> anyhow::Result<()> {
        let temporary = self.root.join(format!("{CURRENT}.new"));
        if std::fs::symlink_metadata(&temporary).is_ok() {
            std::fs::remove_file(&temporary)
                .with_context(|| format!("removing {}", temporary.display()))?;
        }
        std::os::unix::fs::symlink(Path::new(REVISIONS).join(number.to_string()), &temporary)
            .with_context(|| format!("linking {}", temporary.display()))?;
        std::fs::rename(&temporary, self.root.join(CURRENT))
            .with_context(|| format!("replacing {}", self.root.join(CURRENT).display()))?;
        sync_directory(&self.root)?;
        self.traced(serde_json::json!({"k": "converged", "rev": number}));
        Ok(())
    }

    /// Names `builtins` as the built-in packages revision `number` is served with: what an image
    /// records of a revision an earlier image began with its own built-in packages.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be read or written.
    fn serve_with(&self, number: u64, builtins: &proto::config::Package) -> anyhow::Result<()> {
        let mut record = self.record(number)?;
        record.builtins = Some(builtins.clone());
        self.write_record(&record)
    }

    /// Records that revision `number`'s change ended as `status` after `seconds`, for
    /// `reason`; `current` stays.
    ///
    /// # Errors
    ///
    /// Fails when the record cannot be written.
    pub fn ended(
        &self,
        number: u64,
        status: Status,
        reason: String,
        seconds: f64,
    ) -> anyhow::Result<()> {
        let mut record = self.record(number)?;
        record.result = status;
        record.reason = Some(reason);
        record.seconds = Some(seconds);
        self.write_record(&record)?;
        let result = match status {
            Status::Converging => "converging",
            Status::Converged => "converged",
            Status::RolledBack => "rolled_back",
            Status::Abandoned => "abandoned",
        };
        // The trace states the model's `ended` input (`Updater.tla`'s `RevisionStep`), which
        // names how the revision's change ended by `outcome`; its `revs` record keeps it as
        // `result`.
        self.traced(serde_json::json!({"k": "ended", "rev": number, "outcome": result}));
        Ok(())
    }

    /// Removes the revisions older than the newest `kept`, beside `current` and every revision
    /// that converges: housekeeping no change waits for, which removes no revision a reader
    /// may still name.
    ///
    /// # Errors
    ///
    /// Fails when a revision's record cannot be read or its directory removed.
    pub fn prune(&self, kept: usize) -> anyhow::Result<()> {
        let current = self.current()?;
        let numbers = self.numbers()?;
        let old = numbers.len().saturating_sub(kept);
        for number in numbers.into_iter().take(old) {
            if Some(number) == current || self.record(number)?.result == Status::Converging {
                continue;
            }
            let path = self.path(number);
            std::fs::remove_dir_all(&path)
                .with_context(|| format!("removing {}", path.display()))?;
        }
        Ok(())
    }

    /// Rewrites a revision's record in place, synced.
    fn write_record(&self, record: &Record) -> anyhow::Result<()> {
        ensure!(
            self.path(record.revision).is_dir(),
            "revision {} is not stored",
            record.revision
        );
        let text = toml::to_string_pretty(record).context("printing the revision's record")?;
        write_synced(&self.path(record.revision).join(RECORD), text.as_bytes())
    }

    /// Reads the durable `switching` marker if this node froze to switch leadership to another host.
    pub fn switching(&self) -> anyhow::Result<Option<Switching>> {
        let path = self.root.join(SWITCHING);
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text)
                .map(Some)
                .with_context(|| format!("reading {}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Persists the `switching` marker synced before sending switchover state (`Leadership.tla::Freeze`).
    pub fn write_switching(&self, switching: &Switching) -> anyhow::Result<()> {
        let text = toml::to_string_pretty(switching).context("printing the switching record")?;
        write_synced(&self.root.join(SWITCHING), text.as_bytes())
    }

    /// Removes the `switching` marker synced once the target refused or restarted without taking.
    pub fn clear_switching(&self) -> anyhow::Result<()> {
        let path = self.root.join(SWITCHING);
        match std::fs::remove_file(&path) {
            Ok(()) => sync_directory(&self.root),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error).with_context(|| format!("removing {}", path.display())),
        }
    }

    /// Reads this node's last recorded switchover answer, if any (`Leadership.tla::answer`).
    pub fn switchover_answer(&self) -> anyhow::Result<Option<SwitchoverAnswer>> {
        let path = self.root.join(SWITCHOVER);
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text)
                .map(Some)
                .with_context(|| format!("reading {}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Persists this node's switchover answer synced (`Take` or `Refuse`).
    pub fn write_switchover_answer(&self, answer: &SwitchoverAnswer) -> anyhow::Result<()> {
        let text = toml::to_string_pretty(answer).context("printing the switchover answer")?;
        write_synced(&self.root.join(SWITCHOVER), text.as_bytes())
    }

    /// Exports every stored revision and the current revision number for transfer to a new leader.
    pub fn export(&self) -> anyhow::Result<ExportedRevisions> {
        let current = self.current()?;
        let mut revisions = Vec::new();
        for number in self.numbers()? {
            let dir = self.path(number);
            let record_toml = std::fs::read_to_string(dir.join(RECORD))
                .with_context(|| format!("reading revision {number}'s record"))?;
            let module_keys = match std::fs::read_to_string(dir.join(MODULE_KEYS)) {
                Ok(text) => Some(text),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(error)
                        .with_context(|| format!("reading revision {number}'s module keys"));
                }
            };
            let source = copied_files(&dir.join(SOURCE))?;
            revisions.push(ExportedRevision {
                number,
                record_toml,
                module_keys,
                source,
            });
        }
        Ok(ExportedRevisions { current, revisions })
    }

    /// Stages exported revisions into `revisions/<number>` atomically without updating `current`.
    /// Safe to run before the decisive handover take; leaving `current` untouched preserves member
    /// status if binding listeners fails afterwards.
    pub fn stage_import(&self, exported: &ExportedRevisions) -> anyhow::Result<()> {
        let revisions_dir = self.root.join(REVISIONS);
        std::fs::create_dir_all(&revisions_dir)
            .with_context(|| format!("creating {}", revisions_dir.display()))?;
        for rev in &exported.revisions {
            let final_dir = self.path(rev.number);
            let temporary = self.stage(
                rev.number,
                &rev.source,
                rev.module_keys.as_deref(),
                &rev.record_toml,
            )?;
            if final_dir.exists() {
                std::fs::remove_dir_all(&final_dir)
                    .with_context(|| format!("replacing {}", final_dir.display()))?;
            }
            std::fs::rename(&temporary, &final_dir)
                .with_context(|| format!("renaming {} into place", temporary.display()))?;
        }
        sync_directory(&revisions_dir)
    }

    /// Single decisive commit of a planned leader switchover on the target node (`Leadership.tla::Take`):
    /// marks `number` converged, records `switchover.toml` as `Taken`, and atomically swaps `current`
    /// to point at `revisions/<number>`.
    pub fn take_converged(&self, number: u64, seconds: f64) -> anyhow::Result<Record> {
        let record = self.record_converged(number, seconds, (None, None))?;
        self.write_switchover_answer(&SwitchoverAnswer {
            revision: number,
            outcome: SwitchoverDecision::Taken,
        })?;
        self.make_current(number)?;
        Ok(record)
    }

    /// Removes the entire deployment state directory on an old leader after handover completion
    /// (`Handover.tla::OldEnd`, leaving nothing of the deployment on the old host).
    pub fn remove_all(&self) -> anyhow::Result<()> {
        match std::fs::remove_dir_all(&self.root) {
            Ok(()) => {
                if let Some(parent) = self.root.parent() {
                    let _ = sync_directory(parent);
                }
                Ok(())
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error).with_context(|| format!("removing {}", self.root.display())),
        }
    }
}

/// Records the changes of `record`'s modules, the deployment's package (`"package"`) and the
/// built-in packages (`"builtins"`), as `effect` where they were [`UpdateKind::Generation`], and
/// recomputes its heaviest effect: what a revision records of a change the serving engines
/// swapped as a program ([`UpdateKind::Program`]), or of one whose modules read weights the serving
/// epoch did not hold, which a new epoch loaded ([`UpdateKind::Epoch`]).
fn modules_took(record: &mut Record, effect: UpdateKind) {
    let mut updated = false;
    for diff in &mut record.changes {
        if matches!(diff.path.as_str(), "package" | "builtins")
            && diff.effect == UpdateKind::Generation
        {
            diff.effect = effect;
            updated = true;
        }
    }
    if updated && record.effect != Some(UpdateKind::Daemon) {
        let changes: Vec<Change> = record
            .changes
            .iter()
            .map(|diff| Change::new(diff.path.clone(), diff.effect))
            .collect();
        record.effect = UpdateKinds::of(&changes).heaviest();
    }
}

/// The keys `deployment`'s newest revision records of the compiled modules its engines loaded
/// ([`Revisions::newest`]), ascending: what the daemon's engine control states in the launch of
/// every engine it starts. Empty for a deployment with no revision on this node.
///
/// # Errors
///
/// Fails when the state directory or the record cannot be read.
pub(crate) fn recorded_module_keys(deployment: &str) -> anyhow::Result<Vec<String>> {
    let Some(revisions) = Revisions::existing(deployment)? else {
        return Ok(Vec::new());
    };
    Ok(match revisions.newest()? {
        Some(number) => revisions.module_keys(number)?.into_iter().collect(),
        None => Vec::new(),
    })
}

/// Adds `keys`, which an engine of `deployment` reported loading, to the record of its newest
/// revision ([`Revisions::add_module_keys`]); nothing for a deployment with no revision on this
/// node.
///
/// # Errors
///
/// Fails when the state directory or the record cannot be read or written.
pub(crate) fn record_module_keys(deployment: &str, keys: &[String]) -> anyhow::Result<()> {
    match Revisions::existing(deployment)? {
        Some(revisions) => revisions.add_module_keys(keys),
        None => Ok(()),
    }
}

/// `keys`, one per line.
fn lines<'a>(keys: impl IntoIterator<Item = &'a String>) -> String {
    keys.into_iter().map(|key| format!("{key}\n")).collect()
}

/// The value at the option path `path` of the configuration table `table`.
fn value_at(table: &toml::Table, path: &str) -> Option<toml::Value> {
    let mut parts = path.split('.');
    let mut value = table.get(parts.next()?)?;
    for part in parts {
        value = value.as_table()?.get(part)?;
    }
    Some(value.clone())
}

/// Writes `contents` to `path` through a file beside it renamed over it, the file synced before
/// the rename, creating the directories on the way.
///
/// # Errors
///
/// Fails when a directory or the file cannot be created, written or synced.
pub(crate) fn write_synced(path: &Path, contents: &[u8]) -> anyhow::Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    let parent = path
        .parent()
        .with_context(|| format!("{} has no directory", path.display()))?;
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("file");
    let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let temporary = parent.join(format!(".{name}.new.{}.{seq}", std::process::id()));
    let write_result = (|| -> anyhow::Result<()> {
        let mut file = std::fs::File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        file.write_all(contents)
            .and_then(|()| file.sync_all())
            .with_context(|| format!("writing {}", temporary.display()))?;
        std::fs::rename(&temporary, path).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    sync_directory(parent)
}

/// Writes every file of `files`, each named by its path in a directory no reader opens until the
/// caller renames it into place: the directories on the way created, every file written and
/// synced, then every directory that holds one synced, so the whole tree is durable before this
/// returns. The files are written on several threads ([`service::fork_join`]), which overlaps
/// the round trip each sync costs on a network file system. No file is renamed: the tree's own
/// rename is what makes it visible, whole.
///
/// # Errors
///
/// Fails when a directory or a file cannot be created, written or synced.
pub(crate) fn write_tree(files: &[(PathBuf, &[u8])]) -> anyhow::Result<()> {
    use std::io::Write as _;

    let directories: BTreeSet<&Path> = files.iter().filter_map(|(path, _)| path.parent()).collect();
    for directory in &directories {
        std::fs::create_dir_all(directory)
            .with_context(|| format!("creating {}", directory.display()))?;
    }
    service::fork_join(files, |(path, contents)| {
        let mut file =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        file.write_all(contents)
            .and_then(|()| file.sync_all())
            .with_context(|| format!("writing {}", path.display()))
    })
    .into_iter()
    .collect::<anyhow::Result<()>>()?;
    let directories: Vec<&Path> = directories.into_iter().collect();
    service::fork_join(&directories, |directory| sync_directory(directory))
        .into_iter()
        .collect()
}

/// Syncs the directory `path`, so the names a rename put there survive a crash.
fn sync_directory(path: &Path) -> anyhow::Result<()> {
    std::fs::File::open(path)
        .and_then(|directory| directory.sync_all())
        .with_context(|| format!("syncing {}", path.display()))
}

/// Every file beneath `directory`, by its path relative to it, with its contents: a copy the base
/// wrote of a package's files (`package::write`), which holds the files read of the package and
/// nothing else, so each is read back whatever its name.
///
/// # Errors
///
/// Fails when a directory or a file cannot be read.
fn copied_files(directory: &Path) -> anyhow::Result<BTreeMap<PathBuf, Vec<u8>>> {
    fn read(
        root: &Path,
        directory: &Path,
        files: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> anyhow::Result<()> {
        let entries = std::fs::read_dir(directory)
            .with_context(|| format!("reading {}", directory.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("reading {}", directory.display()))?;
            let path = entry.path();
            let kind = entry
                .file_type()
                .with_context(|| format!("reading {}", path.display()))?;
            if kind.is_dir() {
                read(root, &path, files)?;
            } else if kind.is_file() {
                let contents =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                let relative = path
                    .strip_prefix(root)
                    .with_context(|| format!("{} lies outside the copy", path.display()))?;
                files.insert(relative.to_owned(), contents);
            }
        }
        Ok(())
    }

    let mut files = BTreeMap::new();
    read(directory, directory, &mut files)?;
    Ok(files)
}

/// Formats a [`SystemTime`] as an RFC 3339 UTC timestamp with millisecond precision
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
fn format_rfc3339_millis(timestamp: SystemTime) -> String {
    let since_epoch = timestamp
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = since_epoch.as_secs();
    let millis = since_epoch.subsec_millis();
    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days conversion from Unix epoch (1970-01-01 = day 0).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn package(text: &str) -> Package {
        let mut config = crate::config::parse(text).unwrap().0;
        config.engine.mem_fraction_static.get_or_insert(0.7);
        Package::of("qwen3", config).unwrap()
    }

    /// A revision becomes current only once it converged: before, `current` names the previous
    /// one; a change that failed leaves it; and each record states what changed and how.
    #[test]
    fn current_names_the_last_converged_revision() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().join("qwen3")).unwrap();
        assert_eq!(revisions.current().unwrap(), None);

        let first = package("model = \"m\"\n");
        let start = proto::reload::changes(None, &first.config);
        let one = revisions
            .begin(
                &first,
                "start",
                None,
                &start,
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        assert_eq!(one, 1);
        assert_eq!(revisions.current().unwrap(), None);
        revisions.converged(one, 0.5, (None, None)).unwrap();
        assert_eq!(revisions.current().unwrap(), Some(1));

        let second = package("model = \"m\"\n[scheduler_config]\nchunked_prefill_size = 4096\n");
        let changes = proto::reload::changes(Some(&first.config), &second.config);
        let two = revisions
            .begin(
                &second,
                "chunk",
                Some(&first),
                &changes,
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        let record = revisions.record(two).unwrap();
        assert_eq!(record.submitter, "chunk");
        assert_eq!(record.effect, Some(UpdateKind::Step));
        assert_eq!(
            record.changes,
            [Diff {
                path: "scheduler_config.chunked_prefill_size".to_owned(),
                effect: UpdateKind::Step,
                previous: None,
                next: Some(toml::Value::Integer(4096)),
            }]
        );
        revisions
            .ended(two, Status::RolledBack, "refused".to_owned(), 0.1)
            .unwrap();
        assert_eq!(revisions.current().unwrap(), Some(1));
        let (package, record) = revisions.load(1).unwrap();
        assert_eq!(package, first);
        assert_eq!(record.result, Status::Converged);
    }

    /// Loading a revision preserves its recorded built-in packages digest rather than overwriting
    /// it with the live working tree's digest, so edits to built-in packages trigger updates.
    #[test]
    fn load_preserves_recorded_builtins_digest() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().join("qwen3")).unwrap();
        let mut first = package("model = \"m\"\n");
        let recorded = proto::config::Package {
            directory: "/srv/hlse/packages/builtins".to_owned(),
            digest: "1111111111111111".to_owned(),
            kernels: proto::config::Kernels::new(),
        };
        first.config.engine.builtins = Some(recorded.clone());
        let one = revisions
            .begin(
                &first,
                "start",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.converged(one, 0.1, (None, None)).unwrap();

        let (loaded, record) = revisions.load(one).unwrap();
        assert_eq!(loaded.config.engine.builtins.as_ref(), Some(&recorded));
        assert_eq!(record.builtins.as_ref(), Some(&recorded));
    }

    /// A change that runs another `hlse` executable records the daemon's exec as its effect
    /// though no option changes, and a converged revision names the image that converged it.
    #[test]
    fn a_change_of_the_executable_records_the_daemon_s_exec() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().join("qwen3")).unwrap();
        let first = package("model = \"m\"\n");
        let one = revisions
            .begin(
                &first,
                "start",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.converged(one, 0.5, (None, None)).unwrap();

        let two = revisions
            .begin(
                &first,
                "operator",
                Some(&first),
                &[],
                true,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.converged(two, 0.5, (None, None)).unwrap();
        let record = revisions.record(two).unwrap();
        assert_eq!(record.effect, Some(UpdateKind::Daemon));
        assert!(record.changes.is_empty());
        assert_eq!(record.hlse, super::super::hlse_version());
    }

    /// Reclassifying a program promotes the changes of both modules, the deployment's package
    /// and the built-in packages, from `UpdateKind::Generation` to `UpdateKind::Program` and updates the
    /// revision's heaviest effect accordingly.
    #[test]
    fn mark_program_effect_reclassifies_host_only_package_change() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().join("qwen3")).unwrap();
        let mut first = package("model = \"m\"\n");
        first.config.engine.package = Some(proto::config::Package {
            directory: "/srv/qwen3".to_owned(),
            digest: "1111111111111111".to_owned(),
            kernels: proto::config::Kernels::new(),
        });
        let one = revisions
            .begin(
                &first,
                "start",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.converged(one, 0.1, (None, None)).unwrap();

        let mut second = first.clone();
        second.config.engine.package = Some(proto::config::Package {
            directory: "/srv/qwen3".to_owned(),
            digest: "2222222222222222".to_owned(),
            kernels: proto::config::Kernels::new(),
        });
        second.config.engine.builtins = Some(proto::config::Package {
            directory: "/srv/hlse/packages/builtins".to_owned(),
            digest: "3333333333333333".to_owned(),
            kernels: proto::config::Kernels::new(),
        });
        let changes = proto::reload::changes(Some(&first.config), &second.config);
        let two = revisions
            .begin(
                &second,
                "operator",
                Some(&first),
                &changes,
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        assert_eq!(
            revisions.record(two).unwrap().effect,
            Some(UpdateKind::Generation)
        );

        revisions
            .converged(two, 0.05, (Some(UpdateKind::Program), Some((2, 4))))
            .unwrap();
        let record = revisions.record(two).unwrap();
        assert_eq!(record.effect, Some(UpdateKind::Program));
        // The sample the sanitizer calibrated the change's bounds on stays in its record: two
        // real rows, placed four times to fill the calibration's width.
        assert_eq!(record.calibration_rows, Some(2));
        assert_eq!(record.calibration_placements, Some(4));
        let changed: Vec<(&str, UpdateKind)> = record
            .changes
            .iter()
            .map(|change| (change.path.as_str(), change.effect))
            .collect();
        assert_eq!(
            changed,
            [
                ("package", UpdateKind::Program),
                ("builtins", UpdateKind::Program)
            ]
        );
    }

    /// A revision that was converging when its leader ended is recorded abandoned when a leader
    /// starts again, and `current` still names the one before it.
    #[test]
    fn a_crash_while_converging_abandons_the_revision() {
        let state = tempfile::tempdir().unwrap();
        let root = state.path().join("qwen3");
        let first = package("model = \"m\"\n");
        {
            let revisions = Revisions::open(root.clone()).unwrap();
            let one = revisions
                .begin(
                    &first,
                    "start",
                    None,
                    &[],
                    false,
                    &proto::checkpoint::Locks::default(),
                )
                .unwrap();
            revisions.converged(one, 0.1, (None, None)).unwrap();
            revisions
                .begin(
                    &package("model = \"n\"\n"),
                    "operator",
                    Some(&first),
                    &[],
                    false,
                    &proto::checkpoint::Locks::default(),
                )
                .unwrap();
        }
        let revisions = Revisions::open(root).unwrap();
        assert_eq!(revisions.record(2).unwrap().result, Status::Converging);
        revisions.abandon().unwrap();
        assert_eq!(revisions.current().unwrap(), Some(1));
        assert_eq!(revisions.record(2).unwrap().result, Status::Abandoned);
    }

    /// The keys an engine reports go to the newest revision, the one that converges; a revision
    /// begins with the current one's keys, and a rolled-back one leaves the current one's record
    /// as it was.
    #[test]
    fn a_revision_records_the_module_keys_its_engines_loaded() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().to_owned()).unwrap();
        let first = package("model = \"m\"\n");
        let key = |digit: char| digit.to_string().repeat(64);

        let one = revisions
            .begin(
                &first,
                "start",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.add_module_keys(&[key('b'), key('a')]).unwrap();
        revisions.converged(one, 0.1, (None, None)).unwrap();
        revisions.add_module_keys(&[key('a')]).unwrap();
        assert_eq!(
            revisions.module_keys(one).unwrap(),
            BTreeSet::from([key('a'), key('b')])
        );

        let two = revisions
            .begin(
                &first,
                "operator",
                Some(&first),
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        assert_eq!(
            revisions.module_keys(two).unwrap(),
            BTreeSet::from([key('a'), key('b')])
        );
        revisions.add_module_keys(&[key('c')]).unwrap();
        revisions
            .ended(two, Status::RolledBack, "refused".to_owned(), 0.1)
            .unwrap();
        assert_eq!(
            revisions.module_keys(two).unwrap(),
            BTreeSet::from([key('a'), key('b'), key('c')])
        );
        assert_eq!(
            revisions.module_keys(one).unwrap(),
            BTreeSet::from([key('a'), key('b')])
        );

        // With no revision converging, the current one is the newest.
        revisions.add_module_keys(&[key('d')]).unwrap();
        assert_eq!(
            revisions.module_keys(one).unwrap(),
            BTreeSet::from([key('a'), key('b'), key('d')])
        );
    }

    /// Pruning keeps the newest revisions and the current one, however old.
    #[test]
    fn pruning_keeps_the_current_revision() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().to_owned()).unwrap();
        let first = package("model = \"m\"\n");
        let one = revisions
            .begin(
                &first,
                "start",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.converged(one, 0.1, (None, None)).unwrap();
        for _ in 0..4 {
            let number = revisions
                .begin(
                    &first,
                    "operator",
                    None,
                    &[],
                    false,
                    &proto::checkpoint::Locks::default(),
                )
                .unwrap();
            revisions
                .ended(number, Status::RolledBack, "no".to_owned(), 0.0)
                .unwrap();
        }
        let last = revisions
            .begin(
                &first,
                "operator",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        revisions.converged(last, 0.1, (None, None)).unwrap();
        revisions.prune(2).unwrap();
        assert_eq!(revisions.numbers().unwrap(), [5, 6]);
        assert_eq!(revisions.current().unwrap(), Some(6));
    }

    /// Switching/answer persistence, export + stage_import + decisive take_converged, and remove_all
    /// satisfy the Leadership.tla state transitions on disk.
    #[test]
    fn switchover_export_take_and_cleanup_round_trip() {
        let old_dir = tempfile::tempdir().unwrap();
        let new_dir = tempfile::tempdir().unwrap();
        let old = Revisions::open(old_dir.path().join("dep")).unwrap();
        let new = Revisions::open(new_dir.path().join("dep")).unwrap();

        let p1 = package("model = \"m\"\nhosts = [\"a\", \"b\"]\n");
        let r1 = old
            .begin(
                &p1,
                "start",
                None,
                &[],
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();
        old.converged(r1, 0.2, (None, None)).unwrap();

        let p2 = package("model = \"m\"\nhosts = [\"b\"]\n");
        let changes = proto::reload::changes(Some(&p1.config), &p2.config);
        let r2 = old
            .begin(
                &p2,
                "operator",
                Some(&p1),
                &changes,
                false,
                &proto::checkpoint::Locks::default(),
            )
            .unwrap();

        let switching = Switching {
            target: "b".to_owned(),
            target_address: "10.0.0.2".to_owned(),
            revision: r2,
            join_port: 29500,
        };
        old.write_switching(&switching).unwrap();
        assert_eq!(old.switching().unwrap().as_ref(), Some(&switching));

        let exported = old.export().unwrap();
        assert_eq!(exported.current, Some(r1));
        assert_eq!(exported.revisions.len(), 2);

        // Staging writes revision files without making `new` leader of record yet.
        new.stage_import(&exported).unwrap();
        assert_eq!(new.current().unwrap(), None);
        assert_eq!(new.switchover_answer().unwrap(), None);

        // Decisive take swaps `current` -> r2 and records `Taken`.
        let taken = new.take_converged(r2, 1.5).unwrap();
        assert_eq!(taken.result, Status::Converged);
        assert_eq!(new.current().unwrap(), Some(r2));
        assert_eq!(
            new.switchover_answer().unwrap(),
            Some(SwitchoverAnswer {
                revision: r2,
                outcome: SwitchoverDecision::Taken,
            })
        );
        let (loaded, _) = new.load(r2).unwrap();
        assert_eq!(loaded.config.placement.hosts, vec!["b".to_owned()]);

        // Old leader removes its state directory completely (`OldEmpty`).
        old.remove_all().unwrap();
        assert!(!old.root().exists());
    }

    #[test]
    fn format_rfc3339_millis_matches_utc_calendar_dates() {
        use std::time::Duration;

        assert_eq!(
            format_rfc3339_millis(SystemTime::UNIX_EPOCH),
            "1970-01-01T00:00:00.000Z"
        );
        // 2024-02-29T23:59:59.456Z (leap day): 19782 days since 1970-01-01.
        let leap = SystemTime::UNIX_EPOCH
            + Duration::from_secs(19_782 * 86_400 + 86_399)
            + Duration::from_millis(456);
        assert_eq!(format_rfc3339_millis(leap), "2024-02-29T23:59:59.456Z");
    }

    #[test]
    fn concurrent_write_synced_to_same_path_never_races_on_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MODULE_KEYS);
        let threads = 8usize;
        let writes_per_thread = 25usize;

        std::thread::scope(|scope| {
            for tid in 0..threads {
                let target = path.clone();
                scope.spawn(move || {
                    for iter in 0..writes_per_thread {
                        let body = format!("writer-{tid}-iter-{iter}\n");
                        write_synced(&target, body.as_bytes())
                            .expect("concurrent write_synced must never collide on temp file");
                    }
                });
            }
        });

        let final_contents = std::fs::read_to_string(&path).unwrap();
        assert!(
            final_contents.starts_with("writer-") && final_contents.ends_with('\n'),
            "final file must be an intact atomic rename, got: {final_contents:?}"
        );
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != MODULE_KEYS)
            .collect();
        assert!(
            leftovers.is_empty(),
            "no stray temporary files may remain: {leftovers:?}"
        );
    }

    #[test]
    fn rollback_target_selects_latest_distinct_converged_and_skips_unavailable() {
        let state = tempfile::tempdir().unwrap();
        let revisions = Revisions::open(state.path().join("qwen3")).unwrap();
        let locks = proto::checkpoint::Locks::default();

        let make_pkg = |model: &str| {
            let mut pkg = package(&format!("model = \"{model}\"\n"));
            pkg.config.engine.builtins = Some(proto::config::Package {
                directory: "/srv/hlse/packages/builtins".to_owned(),
                digest: "builtins-digest".to_owned(),
                kernels: proto::config::Kernels::new(),
            });
            pkg
        };

        let good_a = make_pkg("model-a");
        let r1 = revisions
            .begin(&good_a, "start", None, &[], false, &locks)
            .unwrap();
        revisions.converged(r1, 0.1, (None, None)).unwrap();

        let bad_unavail = make_pkg("model-b");
        let r2 = revisions
            .begin(&bad_unavail, "operator", Some(&good_a), &[], false, &locks)
            .unwrap();
        revisions.converged(r2, 0.1, (None, None)).unwrap();

        let rolled_back = make_pkg("model-c");
        let r3 = revisions
            .begin(
                &rolled_back,
                "operator",
                Some(&bad_unavail),
                &[],
                false,
                &locks,
            )
            .unwrap();
        revisions
            .ended(r3, Status::RolledBack, "trial failed".to_owned(), 0.2)
            .unwrap();

        let current_bad = make_pkg("model-d");
        let r4 = revisions
            .begin(
                &current_bad,
                "operator",
                Some(&bad_unavail),
                &[],
                false,
                &locks,
            )
            .unwrap();
        revisions.converged(r4, 0.1, (None, None)).unwrap();

        // Identical duplicate revision on top should also be skipped when selecting last known good.
        let r5 = revisions
            .begin(
                &current_bad,
                "operator",
                Some(&current_bad),
                &[],
                false,
                &locks,
            )
            .unwrap();
        revisions.converged(r5, 0.1, (None, None)).unwrap();

        // Without unavailable filter, r2 is the latest distinct converged revision (r4 is same as r5,
        // r3 rolled back).
        assert_eq!(revisions.rollback_target(None, |_| false).unwrap(), r2);

        // When model-b is marked unavailable, automatic selection skips r2 and picks r1.
        let picked = revisions
            .rollback_target(None, |pkg| crate::config::model(&pkg.config) == "model-b")
            .unwrap();
        assert_eq!(picked, r1);

        // Explicit `--revision` accepts any earlier converged revision and rejects non-converged,
        // current, or missing revisions.
        assert_eq!(revisions.rollback_target(Some(r1), |_| false).unwrap(), r1);
        assert_eq!(revisions.rollback_target(Some(r2), |_| true).unwrap(), r2);
        assert!(revisions.rollback_target(Some(r3), |_| false).is_err());
        assert!(revisions.rollback_target(Some(r5), |_| false).is_err());
        assert!(revisions.rollback_target(Some(99), |_| false).is_err());
    }
}

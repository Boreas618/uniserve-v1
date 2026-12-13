//! How a change of the configuration takes effect: each option's declared effect, the
//! comparison of two configurations derived from those declarations, and how the effects of one
//! change merge.
//!
//! Every structure of the configuration derives [`Reload`] (`proto_derive::Reload`), and every
//! field states its effect with `#[reload(...)]`, so the comparison names every option and a
//! field added without a declaration does not compile. What the declaration cannot check, that
//! the stated effect is the right one, is the behavioral test's: a deployment started with one
//! configuration and moved to another behaves as one started with the other.
//!
//! A deployment that starts from nothing compares against no configuration at all
//! ([`changes`] with `None`), so every option counts as changed and the start is the same
//! comparison as every later change.

use std::collections::{BTreeMap, BTreeSet};

pub use proto_derive::Reload;
use serde::{Deserialize, Serialize};

/// How a change of an option takes effect, from the lightest to the heaviest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateKind {
    /// Each scheduler reads the new value at its next step, from the configuration snapshot it
    /// takes when the step begins.
    Step,
    /// The experts' order: the new order is prepared on the copy stream beside the batches and
    /// committed at one computation boundary; the epoch, the graphs' addresses and the requests
    /// stay.
    Order,
    /// A program is replaced between two of its calls; no graph is involved.
    Program,
    /// A kernel generation: the engines capture the new generation's graphs in the background
    /// and switch bucket by bucket, keeping the old graphs until the commit.
    Generation,
    /// A new engine starts beside the serving one, which drains.
    Epoch,
    /// The daemon, the node's state-holding process, executes its image again in place
    /// (`exec`), keeping its process id, every connection, the request records and every
    /// block's descriptor, and applies the rest of the change: its own options, the storage
    /// settings its storage server takes only at a start, and a new `hlse` executable.
    Daemon,
}

impl UpdateKind {
    /// The option's effect as a configuration file and a report name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Order => "order",
            Self::Program => "program",
            Self::Generation => "generation",
            Self::Epoch => "epoch",
            Self::Daemon => "daemon",
        }
    }
}

impl std::fmt::Display for UpdateKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// One changed option: its path in the configuration and how its change takes effect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Change {
    /// The option's path, such as `scheduler_config.chunked_prefill_size`.
    pub path: String,
    /// How its change takes effect.
    pub effect: UpdateKind,
}

impl Change {
    /// The change of the option at `path`, taking effect as `effect`.
    pub fn new(path: String, effect: UpdateKind) -> Self {
        Self { path, effect }
    }
}

/// Canonical map of every option path whose declared reload effect at start (`previous == None`)
/// is [`UpdateKind::Epoch`], mapped to its JSON value for deterministic identity hashing.
pub type EpochFields = BTreeMap<String, serde_json::Value>;

/// A configuration structure whose fields declare how a change of each takes effect.
///
/// Derived, never written by hand: `#[derive(Reload)]` with one `#[reload(...)]` attribute per
/// field ([`proto_derive::Reload`]).
pub trait Reload {
    /// Appends to `changes` every option of `next`, under `path`, that differs from `previous`,
    /// with its effect; with no previous configuration every option is a change.
    fn reload(previous: Option<&Self>, next: &Self, path: &str, changes: &mut Vec<Change>);

    /// Takes from `next` the value of every option whose change would take effect as `effect`:
    /// what a process that applies that effect alone, such as the daemon's next image, serves
    /// with while the rest of the change is still to come.
    fn take(&mut self, next: &Self, effect: UpdateKind);

    /// Inserts into `fields` every option of `self`, under `path`, whose declared reload effect
    /// at start (`previous == None`) is [`UpdateKind::Epoch`].
    fn epoch_fields(&self, path: &str, fields: &mut EpochFields);
}

/// Encodes one plain configuration field into canonical JSON for [`Reload::epoch_fields`].
pub fn encode_field(value: &impl Serialize) -> serde_json::Value {
    match serde_json::to_value(value) {
        Ok(encoded) => encoded,
        Err(error) => unreachable!("a configuration field always encodes to JSON: {error}"),
    }
}

/// Encodes `value` as compact canonical JSON with every object's keys sorted lexicographically,
/// independent of `serde_json`'s `preserve_order` or `HashMap` iteration order, and returns the
/// lowercase hexadecimal SHA-256 digest.
pub(crate) fn canonical_sha256(value: &impl Serialize) -> String {
    fn write_value(value: &serde_json::Value, out: &mut Vec<u8>) {
        match value {
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_)
            | serde_json::Value::String(_) => {
                if let Err(error) = serde_json::to_writer(&mut *out, value) {
                    unreachable!("a scalar JSON value always encodes: {error}");
                }
            }
            serde_json::Value::Array(items) => {
                out.push(b'[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    write_value(item, out);
                }
                out.push(b']');
            }
            serde_json::Value::Object(map) => {
                // Sort object keys lexicographically so hash identity never depends on map
                // insertion or hash-table iteration order.
                let mut entries: Vec<(&str, &serde_json::Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by_key(|(k, _)| *k);
                out.push(b'{');
                for (index, (key, val)) in entries.into_iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    if let Err(error) = serde_json::to_writer(&mut *out, key) {
                        unreachable!("a JSON object key always encodes: {error}");
                    }
                    out.push(b':');
                    write_value(val, out);
                }
                out.push(b'}');
            }
        }
    }

    let json = encode_field(value);
    let mut bytes = Vec::new();
    write_value(&json, &mut bytes);
    let digest = <sha2::Sha256 as sha2::Digest>::digest(&bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The option path `key` under `path`.
pub fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

/// Every option `next` changes of `previous`, with its effect, in declaration order; every
/// option of `next` when the deployment starts from nothing (`previous` is `None`).
pub fn changes<T: Reload>(previous: Option<&T>, next: &T) -> Vec<Change> {
    let mut changes = Vec::new();
    T::reload(previous, next, "", &mut changes);
    changes
}

/// Every option of `value` whose declared reload effect at start (`previous == None`) is
/// [`UpdateKind::Epoch`], keyed by its full configuration path.
pub fn epoch_fields<T: Reload>(value: &T) -> EpochFields {
    let mut fields = EpochFields::new();
    value.epoch_fields("", &mut fields);
    fields
}

/// Deterministic SHA-256 digest of every option of `value` whose declared reload effect at start
/// (`previous == None`) is [`UpdateKind::Epoch`].
pub fn epoch_identity<T: Reload>(value: &T) -> String {
    canonical_sha256(&epoch_fields(value))
}

/// The effects one change executes once merged: what each process of the deployment does.
///
/// The change takes one of two paths. On the fast path the serving engine process takes every
/// effect in place (`step`, `order`, `program`, `generation`). On the slow path the daemon
/// executes its image again (`daemon`) and a new engine process starts beside the serving one
/// (`epoch`); a new `hlse` executable takes both. The engines of a replica execute every
/// effect the change has, but one rule merges them: an epoch includes
/// every other effect an engine has, since its new processes are built from the new values.
/// A kernel generation switches bucket by bucket and so includes no step, and the experts'
/// order, a kernel generation and a program replacement do not include one another: each
/// prepares and switches by itself within one change.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateKinds {
    /// Whether the daemon executes its image again, which applies the rest.
    pub daemon: bool,
    /// What the engines execute, the epoch alone when there is one.
    pub engine: BTreeSet<UpdateKind>,
}

impl UpdateKinds {
    /// The merged effects of `changes`.
    pub fn of(changes: &[Change]) -> Self {
        let mut effects = Self::default();
        for change in changes {
            match change.effect {
                UpdateKind::Daemon => effects.daemon = true,
                effect => {
                    effects.engine.insert(effect);
                }
            }
        }
        if effects.engine.contains(&UpdateKind::Epoch) {
            effects.engine = BTreeSet::from([UpdateKind::Epoch]);
        }
        effects
    }

    /// The heaviest effect of the change, which a report names it by; `None` for a change of
    /// nothing.
    pub fn heaviest(&self) -> Option<UpdateKind> {
        if self.daemon {
            return Some(UpdateKind::Daemon);
        }
        self.engine.iter().next_back().copied()
    }

    /// Whether the engines execute `effect`.
    pub fn has(&self, effect: UpdateKind) -> bool {
        self.engine.contains(&effect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scheduler's limits: two options of one table.
    #[derive(Debug, Clone, Default, PartialEq, Reload)]
    struct Limits {
        #[reload(step)]
        chunk: u32,
        #[reload(by = budget)]
        budget: u32,
    }

    /// A budget that shrinks takes effect at the next step; one that grows needs new processes.
    fn budget(previous: Option<&u32>, next: &u32) -> UpdateKind {
        match previous {
            Some(previous) if next <= previous => UpdateKind::Step,
            _ => UpdateKind::Epoch,
        }
    }

    /// A configuration of a nested table and options of three other effects.
    #[derive(Debug, Clone, Default, PartialEq, Reload)]
    struct Config {
        #[reload(fields)]
        limits: Limits,
        #[reload(generation)]
        kernel: String,
        #[reload(daemon)]
        level: String,
        #[reload(epoch)]
        layout: u32,
    }

    fn paths(changes: &[Change]) -> Vec<(&str, UpdateKind)> {
        changes
            .iter()
            .map(|change| (change.path.as_str(), change.effect))
            .collect()
    }

    /// A start changes every option, each with its declared effect, under its full path.
    #[test]
    fn a_start_changes_every_option() {
        let start = changes(None, &Config::default());
        assert_eq!(
            paths(&start),
            [
                ("limits.chunk", UpdateKind::Step),
                ("limits.budget", UpdateKind::Epoch),
                ("kernel", UpdateKind::Generation),
                ("level", UpdateKind::Daemon),
                ("layout", UpdateKind::Epoch),
            ]
        );
        let effects = UpdateKinds::of(&start);
        assert!(effects.daemon);
        assert_eq!(effects.engine, BTreeSet::from([UpdateKind::Epoch]));
    }

    /// Only the options that differ are changes, and a value-dependent effect is decided from
    /// both values.
    #[test]
    fn only_differing_options_change() {
        let base = Config {
            limits: Limits {
                chunk: 8192,
                budget: 16,
            },
            ..Config::default()
        };
        assert!(changes(Some(&base), &base).is_empty());

        let mut smaller = base.clone();
        smaller.limits.chunk = 4096;
        smaller.limits.budget = 8;
        assert_eq!(
            paths(&changes(Some(&base), &smaller)),
            [
                ("limits.chunk", UpdateKind::Step),
                ("limits.budget", UpdateKind::Step)
            ]
        );

        let mut larger = base.clone();
        larger.limits.budget = 32;
        assert_eq!(
            paths(&changes(Some(&base), &larger)),
            [("limits.budget", UpdateKind::Epoch)]
        );
    }

    /// An epoch includes the steps, generations and programs of the same change; the daemon
    /// and the Storage Servers act on their own, and a Storage Server's replacement moves the
    /// engines to an epoch.
    #[test]
    fn an_epoch_includes_the_engines_lighter_effects() {
        let change = |effects: &[UpdateKind]| {
            effects
                .iter()
                .map(|effect| Change::new(String::new(), *effect))
                .collect::<Vec<_>>()
        };
        let light = UpdateKinds::of(&change(&[
            UpdateKind::Step,
            UpdateKind::Generation,
            UpdateKind::Order,
        ]));
        assert_eq!(
            light.engine,
            BTreeSet::from([UpdateKind::Step, UpdateKind::Order, UpdateKind::Generation])
        );
        assert_eq!(light.heaviest(), Some(UpdateKind::Generation));

        let epoch = UpdateKinds::of(&change(&[
            UpdateKind::Step,
            UpdateKind::Epoch,
            UpdateKind::Program,
        ]));
        assert_eq!(epoch.engine, BTreeSet::from([UpdateKind::Epoch]));

        let daemon = UpdateKinds::of(&change(&[UpdateKind::Step, UpdateKind::Daemon]));
        assert!(daemon.daemon);
        assert_eq!(daemon.engine, BTreeSet::from([UpdateKind::Step]));
        assert_eq!(daemon.heaviest(), Some(UpdateKind::Daemon));

        assert_eq!(UpdateKinds::of(&[]).heaviest(), None);
    }

    /// Taking one effect's options moves exactly those, so a daemon's next image serves the new
    /// daemon options beside the old engine options.
    #[test]
    fn taking_an_effect_moves_its_options_alone() {
        let base = Config {
            limits: Limits {
                chunk: 8192,
                budget: 16,
            },
            ..Config::default()
        };
        let target = Config {
            limits: Limits {
                chunk: 4096,
                budget: 8,
            },
            kernel: "trtllm".to_owned(),
            level: "debug".to_owned(),
            layout: 2,
        };
        let mut daemon = base.clone();
        daemon.take(&target, UpdateKind::Daemon);
        assert_eq!(daemon.level, "debug");
        assert_eq!(changes(Some(&daemon), &target).len(), 4);

        let mut stepped = base.clone();
        stepped.take(&target, UpdateKind::Step);
        assert_eq!(stepped.limits, target.limits);
        assert_eq!(stepped.kernel, base.kernel);
    }

    /// `epoch_fields` and `epoch_identity` derive strictly from the `#[reload(...)]` declarations:
    /// `epoch` and start-`Epoch` `by = ...` fields enter the identity while `step`, `generation`,
    /// and `daemon` fields do not.
    #[test]
    fn epoch_identity_derives_directly_from_reload_attributes() {
        let base = Config {
            limits: Limits {
                chunk: 8192,
                budget: 16,
            },
            kernel: "flash".to_owned(),
            level: "info".to_owned(),
            layout: 1,
        };
        let fields = epoch_fields(&base);
        let keys: Vec<&str> = fields.keys().map(String::as_str).collect();
        assert_eq!(keys, ["layout", "limits.budget"]);

        let mut non_epoch = base.clone();
        non_epoch.limits.chunk = 4096;
        non_epoch.kernel = "trtllm".to_owned();
        non_epoch.level = "debug".to_owned();
        assert_eq!(epoch_identity(&base), epoch_identity(&non_epoch));

        let mut layout_changed = base.clone();
        layout_changed.layout = 2;
        assert_ne!(epoch_identity(&base), epoch_identity(&layout_changed));

        let mut budget_changed = base.clone();
        budget_changed.limits.budget = 32;
        assert_ne!(epoch_identity(&base), epoch_identity(&budget_changed));
    }
}

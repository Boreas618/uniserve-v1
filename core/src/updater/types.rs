//! Public vocabulary, internal concrete state types, and pure helpers for [`Updater`].

use std::collections::{BTreeMap, BTreeSet};

use vstd::prelude::*;

use crate::collections::FifoQueue;
#[cfg(verus_keep_ghost)]
use super::spec::SpecEpochRecord;

verus! {

/// Where an update stands in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Preparing,
    Switching,
    Trial,
    Committed,
    RolledBack,
    Abandoned,
}

impl Stage {
    /// Spec version of [`Stage::ended`].
    pub open spec fn spec_ended(self) -> bool {
        match self {
            Stage::Committed | Stage::RolledBack | Stage::Abandoned => true,
            Stage::Preparing | Stage::Switching | Stage::Trial => false,
        }
    }

    /// Whether this stage ends the update.
    pub const fn ended(self) -> (res: bool)
        ensures
            res == self.spec_ended(),
    {
        match self {
            Self::Committed | Self::RolledBack | Self::Abandoned => true,
            Self::Preparing | Self::Switching | Self::Trial => false,
        }
    }

    /// Canonical lowercase name matching `Updater.tla`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Preparing => "preparing",
            Self::Switching => "switching",
            Self::Trial => "trial",
            Self::Committed => "committed",
            Self::RolledBack => "rolled_back",
            Self::Abandoned => "abandoned",
        }
    }
}

/// Lifecycle state of an epoch record (`Updater.tla` `recs[e].status`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EpochStatus {
    Preparing,
    Serving,
    Trial,
    Released,
}

impl EpochStatus {
    /// Canonical lowercase name matching `Updater.tla`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Preparing => "preparing",
            Self::Serving => "serving",
            Self::Trial => "trial",
            Self::Released => "released",
        }
    }
}

/// The share of new requests an epoch update's targets take while both sides serve, in
/// thousandths (`update_config.share`, `Updater.tla` `Whole`): every new request goes to the
/// target.
pub const WHOLE: u32 = 1000;

/// The generation every engine starts at, executing its epoch's modules (`Convergence.tla`
/// `Init`); a prepare names the generation one past its update's number, above it.
pub const FIRST_GENERATION: u64 = 1;

/// What an epoch update keeps of the previous epoch during its trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeepPrevious {
    Parked,
    Weights,
    Host,
}

impl KeepPrevious {
    /// Canonical lowercase name matching `Updater.tla`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Parked => "parked",
            Self::Weights => "weights",
            Self::Host => "host",
        }
    }
}

/// Classification of an update failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FailureKind {
    PrepareFailed,
    SpawnFailed,
    ClaimFailed,
    BuildMismatch,
    RolledBack,
    StaleModules,
    ProcessExit,
    Fault,
    Threshold,
    Decision,
}

/// Why an update did not stand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub kind: FailureKind,
    pub reason: String,
    /// Optional caller-supplied sub-kind tag preserved verbatim across core transitions.
    pub tag: Option<String>,
}

impl Failure {
    /// Creates a new failure value.
    pub fn new(kind: FailureKind, reason: String) -> (res: Self)
        ensures
            res.kind == kind,
            res.reason@ == reason@,
            res.tag.is_none(),
    {
        Self {
            kind,
            reason,
            tag: None,
        }
    }
}

/// One storage retention scope `(group, rank)` on a host.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Scope {
    pub group: String,
    pub rank: u32,
}

/// One engine process commanded by an update: either a serving engine or an epoch target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub host: String,
    pub rank: u32,
    pub launch: u64,
    pub head: u64,
    pub generation: Option<u64>,
    pub scopes: Vec<Scope>,
    pub layout: String,
    pub shares: Option<bool>,
    pub epoch: u64,
}

impl Node {
    /// Constructs an engine descriptor with unset generation and region sharing.
    pub fn new(
        host: String,
        rank: u32,
        launch: u64,
        head: u64,
        scopes: Vec<Scope>,
        layout: String,
        epoch: u64,
    ) -> Self {
        Self {
            host,
            rank,
            launch,
            head,
            generation: None,
            scopes,
            layout,
            shares: None,
            epoch,
        }
    }
}

/// One target engine launch planned by an epoch update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetLaunch {
    pub host: String,
    pub rank: u32,
    pub launch: u64,
    pub head: u64,
    pub scopes: Vec<Scope>,
    pub layout: String,
    pub epoch: u64,
}

/// Plan of an epoch update beside the serving engines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochPlan {
    pub epoch: u64,
    pub modules: String,
    pub launches: Vec<TargetLaunch>,
    pub keeps: KeepPrevious,
    pub recompute: bool,
    pub drain_ms: u64,
    /// The thousandths of new requests the targets take while the previous epoch serves the
    /// rest beside them ([`WHOLE`]: every one, the previous epoch draining once every target
    /// serves). Below [`WHOLE`] the previous epoch serves on into the trial and drains once the
    /// share is whole ([`Input::Steer`]) or the update commits.
    pub share: u32,
    pub complete: bool,
    /// What a target engine lost once the switch began (on the way to the trial or on it) makes
    /// of the update (`Updater.tla` `relaunch`): `true` starts it again in its place
    /// ([`Relaunch`], [`Output::TargetLost`]) and the trial goes on; `false` rolls the update
    /// back at once, the previous epoch serving again without waiting for any start.
    pub relaunch: bool,
    pub target_layouts: Vec<String>,
    pub bystanders: Vec<Node>,
}

/// Whether an update switches generations inside serving engines or starts a new epoch beside them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateForm {
    Generation,
    Epoch(Box<EpochPlan>),
    /// A generation's change whose modules may differ from the serving ones in host code alone:
    /// each replica's engine takes the target's program at its next step ([`Program`]), the first
    /// replica's engine building the modules every other one installs. When that engine finds the
    /// modules computing otherwise on the devices, the update goes on as [`UpdateForm::Generation`].
    /// Once the update commits, every parked standby engine of `standbys` (each by its host and
    /// the launch holding its world's first rank) installs the target's program as well.
    Program { standbys: Vec<(String, u64)> },
    /// The recovery of replicas whose engines are gone: each is started again directly at epoch
    /// `epoch`, which nothing served before ([`Restart`]), and once every start ended the epoch
    /// serves the replicas that started and is published on `hosts` ([`Publish`]). A start that
    /// fails leaves its replica serving nothing and is the update's failure; when none started,
    /// the epoch is released and the update abandoned. `replicas` names each replica by its
    /// ordinal and the host of the engine holding its world's first rank.
    Recovery {
        epoch: u64,
        replicas: Vec<(u64, String)>,
        hosts: Vec<String>,
    },
}

/// Immutable specification supplied when starting a new update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateSpec {
    pub number: u64,
    pub digest: String,
    pub serving_epoch: u64,
    pub group: String,
    pub target_modules: String,
    pub has_package_source: bool,
    pub nodes: Vec<Node>,
    pub trial_ns: u64,
    pub form: UpdateForm,
}

/// Pure daemon epoch record (`Updater.tla` `recs[e]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochRecord {
    pub status: EpochStatus,
    pub modules: String,
    pub previous: Option<String>,
    pub generation: Option<u64>,
}

/// Mark recording that a rolled-back target digest is unavailable without `force`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnavailableMark {
    pub digest: String,
    pub epoch: u64,
    pub reason: String,
    pub at_ns: u64,
}

/// One report arriving from an engine process. A report a generation command causes names the
/// update whose command caused it (`update`, `Updater.tla` `r.n`), and an update takes no report
/// of another; 0 is an engine of an interface version before the update tags, whose report is
/// taken as the update's in flight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineReport {
    Prepared {
        generation: u64,
        uncompared: Vec<String>,
        update: u64,
    },
    PrepareFailed {
        reason: String,
        update: u64,
    },
    Switched {
        generation: u64,
        update: u64,
    },
    RolledBack {
        reason: String,
        update: u64,
    },
    Parked {
        generation: u64,
        shares_regions: Option<bool>,
    },
    Serving {
        generation: u64,
    },
    Drained {
        epoch: u64,
    },
    Shrunk {
        host: String,
    },
    RoomWanted {
        id: u64,
        devices: Vec<([u8; 16], u64)>,
    },
    Fault(Failure),
}

/// One event from a supervised engine process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineEvent {
    Hello {
        host: String,
        launch: u64,
        build: String,
    },
    Report {
        host: String,
        launch: u64,
        report: EngineReport,
    },
    Exit {
        host: String,
        launch: u64,
        status: String,
        reason: String,
    },
}

/// Command emitted by [`Updater`] to an engine process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineCommand {
    /// Each generation command names the update that sends it (`update`), which the reports it
    /// causes echo. A prepare names the generation the engine prepares (`generation`): one past
    /// the update's number, the same for every engine and never another update's.
    Prepare {
        update: u64,
        generation: u64,
    },
    Switch {
        generation: u64,
        update: u64,
    },
    Commit {
        update: u64,
    },
    Rollback {
        reason: String,
        update: u64,
    },
    Promote {
        recompute: bool,
        grow: bool,
    },
    Drain {
        epoch: u64,
        deadline_ms: u64,
        shrink: bool,
        /// The replica that serves next shares no regions with this one and the update keeps
        /// the state of the requests in flight (no `recompute`): a request still running at the
        /// deadline lends its pages for its continuation to import instead of being evicted.
        lend: bool,
        complete: bool,
    },
    /// The engine grows into what an update's release freed; `update` names that update.
    Grow {
        update: u64,
    },
    Room {
        id: u64,
        refused: String,
    },
}

/// The identity [`Updater`] gives one effect it asks for. The response made by consuming the
/// effect carries it back, and the updater takes a response only for an identity it gave and has
/// not yet seen answered.
pub type Ticket = u64;

/// Copy the deployment package's source onto `host`. Only [`Updater`] constructs one; its result
/// is [`CopySource::copied`] or [`CopySource::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct CopySource {
    pub(super) ticket: Ticket,
    pub(super) host: String,
}

/// Start target launch `index` of an epoch update on `host`. Only [`Updater`] constructs one; its
/// result is [`Spawn::started`], [`Spawn::refused`] (the node started nothing) or [`Spawn::lost`]
/// (whether the node started it is unknown).
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Spawn {
    pub(super) ticket: Ticket,
    pub(super) index: usize,
    pub(super) host: String,
    pub(super) group: String,
    pub(super) rank: u32,
    pub(super) launch: u64,
}

/// Send `command` to the engine of launch `launch` on `host`. Only [`Updater`] constructs one; a
/// command that does not reach the engine is reported by [`Command::undelivered`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Command {
    pub(super) host: String,
    pub(super) launch: u64,
    pub(super) command: EngineCommand,
}

/// Stop the engine of launch `launch` of worker group `group`. Only [`Updater`] constructs one;
/// its result is [`Stop::exited`], once the process's node reaped it, or [`Stop::unknown`]: a stop
/// whose end was not proven, whatever the reason, leaves the process's storage held.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Stop {
    pub(super) ticket: Ticket,
    pub(super) group: String,
    pub(super) launch: u64,
}

/// Claim epoch `epoch`'s storage on `host` for `scopes`, retiring the storage of the epochs
/// `retire` and ending the epoch's retention of the scopes `release`: the one output that
/// reclaims storage, emitted only once the engines that used it are proven ended. Only
/// [`Updater`] constructs one; its result is [`Claim::claimed`] or [`Claim::refused`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Claim {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) epoch: u64,
    pub(super) scopes: Vec<Scope>,
    pub(super) retire: Vec<u64>,
    pub(super) release: Vec<Scope>,
}

/// Publish committed epoch `epoch` on `host`. Only [`Updater`] constructs one; its result is
/// [`Publish::published`] or [`Publish::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Publish {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) epoch: u64,
}

/// Keep epoch `epoch`'s weights on `host`, whose engines of the epoch were all proven ended, and
/// release the rest of the epoch's exclusive storage there, moving the weights to host storage
/// when `to_host`. Only [`Updater`] constructs one; its result is [`KeepWeights::kept`] or
/// [`KeepWeights::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct KeepWeights {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) epoch: u64,
    pub(super) to_host: bool,
}

/// Start the previous epoch's engine of launch `launch` on `host`, of the world whose scheduler
/// node is launch `head`, again for a rollback. Only [`Updater`] constructs one; its result is
/// [`Relaunch::started`] with the launch the engine started at, or [`Relaunch::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Relaunch {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) launch: u64,
    pub(super) head: u64,
}

/// Revoke the target engine of launch `launch` of epoch `epoch`, whose stop ended without proof
/// that it ended, so that it can serve nothing more: once no replica routes to the epoch, its
/// requests end and its storage's leases are revoked. Only [`Updater`] constructs one; its result
/// is [`Revoke::revoked`], or [`Revoke::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Revoke {
    pub(super) ticket: Ticket,
    pub(super) launch: u64,
    pub(super) epoch: u64,
}

/// Start replica `replica`'s engine again, its world's first rank on `host`, directly at epoch
/// `epoch` of a recovery ([`UpdateForm::Recovery`]). Only [`Updater`] constructs one; its result
/// is [`Restart::started`] with the launch the engine started at, or [`Restart::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Restart {
    pub(super) ticket: Ticket,
    pub(super) replica: u64,
    pub(super) host: String,
    pub(super) epoch: u64,
}

/// Have the engine of launch `launch` on `host`, which holds its replica's first rank, execute a
/// program at its next step: the target's when `restore` is false, building its modules when
/// `build` and installing the ones the building replica made otherwise; the serving one's again
/// when `restore`. Only [`Updater`] constructs one; its result is [`Program::swapped`],
/// [`Program::declined`] or [`Program::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Program {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) launch: u64,
    pub(super) build: bool,
    pub(super) restore: bool,
}

/// Make room in the serving engines' GPU quotas for the target of update `update`, launch
/// `launch` on `host`, which asked for it with ask `id`, naming each GPU's identity and the bytes
/// its quota must hold. Only [`Updater`] constructs one; its result is [`Room::made`] or
/// [`Room::refused`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct Room {
    pub(super) ticket: Ticket,
    pub(super) update: u64,
    pub(super) host: String,
    pub(super) launch: u64,
    pub(super) id: u64,
    pub(super) devices: Vec<([u8; 16], u64)>,
}

/// The effect a [`Done`] reports the end of, as the output it consumed named it.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum Effect {
    CopySource { host: String },
    Spawn { index: usize, host: String, launch: u64 },
    /// A command that did not reach its engine; `update` names the update of a generation
    /// command (prepare, switch, commit, rollback), `None` for a command of no update's
    /// generation (promote, drain, grow, room).
    Command { host: String, launch: u64, update: Option<u64> },
    Stop { launch: u64 },
    Claim { host: String, epoch: u64 },
    Publish { host: String, epoch: u64 },
    KeepWeights { host: String, epoch: u64 },
    Relaunch { launch: u64 },
    Revoke { launch: u64 },
    Room { update: u64, host: String, launch: u64, id: u64 },
    Program { launch: u64, restore: bool },
    Restart { replica: u64 },
}

/// How an effect ended, as the backend that carried it out saw it.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The effect took place: the node did what was asked, or the process was reaped.
    Done,
    /// The node kept the weights, having moved `moved_bytes` to host storage; `refused` says why
    /// it kept them on the GPUs instead, when it did.
    Kept { moved_bytes: u64, refused: String },
    /// The engine started (again) at this launch.
    Started(u64),
    /// The effect did not take place, for the reason stated.
    Failed(String),
    /// Whether the effect took place is unknown (no reply in time, a node lost): it is not taken
    /// as done.
    Unknown(String),
    /// The engine did not take the program: its modules compute otherwise on the devices than
    /// the ones it executes, a generation's change.
    Declined,
}

/// The end of one effect [`Updater`] asked for. Only the effect's own output constructs one, by
/// being consumed (for instance [`Stop::exited`]), so a backend reports only effects it was
/// handed, each once.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub struct Done {
    pub(super) ticket: Ticket,
    pub(super) effect: Effect,
    pub(super) outcome: Outcome,
}

/// Every input reaching [`Updater`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// Take the epochs, unavailable marks and retirements the deployment carries over: the
    /// epoch its first launch serves, or the records a daemon's previous image held.
    Adopt {
        records: Vec<(u64, EpochRecord)>,
        unavailable: Vec<UnavailableMark>,
    },
    /// Start a new update (`UpdateSpec`) at monotonic time `now_ns`.
    Apply { spec: UpdateSpec, now_ns: u64 },
    /// Process a wake's batch of engine events at `now_ns`.
    Events {
        events: Vec<EngineEvent>,
        now_ns: u64,
    },
    /// Commit the update in flight (or record `commit_asked` before `Trial`).
    Commit { now_ns: u64 },
    /// Roll back (or abandon before switching) the update in flight.
    Rollback { failure: Failure, now_ns: u64 },
    /// The end of an effect the updater asked for, made by consuming its output.
    Done { done: Done, now_ns: u64 },
    /// Mark that trial threshold observation began (only succeeds in [`Stage::Trial`]).
    BeginTrial,
    /// Roll back the trial if a threshold was crossed on update `update`.
    ThresholdFailed {
        update: u64,
        failure: Failure,
        now_ns: u64,
    },
    /// Advance monotonic time; auto-commits a trial whose deadline has passed.
    Tick { now_ns: u64 },
    /// Promote a parked standby outside an update; with `program`, its engine then executes the
    /// replica's serving program ([`Program`]), which it was not started with.
    PromoteStandby {
        host: String,
        group: String,
        rank: u32,
        launch: u64,
        program: bool,
    },
    /// Keep the weights of `epochs`, which no replica serves, on `hosts` and release the rest of
    /// their storage there, once every engine of theirs (`engines`, each by group and launch)
    /// is proven ended: each that is not among `ended`, which their nodes reaped already, is
    /// stopped first. A retention while another is in flight is refused. Its end is
    /// [`Output::Retained`].
    Retain {
        engines: Vec<(String, u64)>,
        ended: Vec<u64>,
        epochs: Vec<u64>,
        hosts: Vec<String>,
    },
    /// The step options of the epoch update in flight change: what the previous epoch keeps,
    /// how migrated requests continue, the drain's deadline, and the thousandths of new requests
    /// the targets take, which change until the previous epoch drains ([`EpochPlan::share`]).
    /// Any other update, and one that turned back or ended, is left as it is.
    Steer {
        keeps: KeepPrevious,
        recompute: bool,
        drain_ms: u64,
        share: u32,
        now_ns: u64,
    },
}

/// Summary snapshot of the active update for operator status reports and model projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateSnapshot {
    pub number: u64,
    pub digest: String,
    pub serving_epoch: u64,
    pub target_epoch: u64,
    pub stage: Stage,
    pub is_epoch: bool,
    pub back: bool,
    pub failure: Option<Failure>,
    pub commit_asked: bool,
    pub rollback_asked: bool,
    pub switch_began_ns: Option<u64>,
    pub switched_in_ns: Option<u64>,
    pub trial_began_ns: Option<u64>,
    pub trial_ns: u64,
    pub uncompared: Vec<String>,
    pub claim_failed: Option<String>,
    pub generation: Option<u64>,
    pub serving_count: usize,
    pub target_launch_count: usize,
    pub shrink: bool,
    pub kept: Option<KeepPrevious>,
    pub host_refused: Vec<String>,
    pub moved_bytes: u64,
    pub drain_ms: u64,
    pub build: Option<String>,
    /// The engines the update could not return to serving, by launch, each with why: their
    /// replicas serve nothing. A recovery names the replicas whose start failed, by ordinal.
    pub unserved: Vec<(u64, String)>,
    /// The storage the update left held because the end of the engines that used it was not
    /// proven, each naming the epoch and why.
    pub storage_kept: Vec<String>,
    /// The hosts that did not publish the committed epoch, each with why.
    pub publish_failed: Vec<String>,
    /// Whether the update swaps the replicas' programs in place ([`UpdateForm::Program`]): its
    /// first replica has not declined the target's program as a generation's change.
    pub program: bool,
    /// Whether the update is a recovery ([`UpdateForm::Recovery`]), whose `unserved` name
    /// replicas by their ordinal rather than engines by their launch.
    pub recovery: bool,
}

/// Every action [`Updater`] asks its backend to perform. Each effect on the deployment is a type
/// only the updater constructs ([`Spawn`], [`Command`], [`Stop`], [`Claim`], [`Publish`],
/// [`KeepWeights`], [`Relaunch`], [`Room`], [`CopySource`], [`Program`], [`Restart`]); the rest
/// are records and notices the backend keeps.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// Adopt an engine into process supervision; one a recovery started serves `epoch`.
    Adopt {
        host: String,
        group: String,
        rank: u32,
        launch: u64,
        epoch: Option<u64>,
    },
    CopySource(CopySource),
    Spawn(Spawn),
    Command(Command),
    Stop(Stop),
    /// Route `share` thousandths of the new requests of the replicas the update moves to
    /// `epoch`, and the rest to the epoch each serves ([`WHOLE`]: every one to `epoch`).
    Route { epoch: u64, share: u32 },
    /// Notify that the engine of launch `launch`, a target of update `update` at epoch `epoch`
    /// whose plan relaunches a lost target ([`EpochPlan::relaunch`]), was lost once the switch
    /// began and is started again in its place ([`Relaunch`]): the update goes on, and the
    /// deployment's controllers read the loss.
    TargetLost { update: u64, launch: u64, epoch: u64 },
    Claim(Claim),
    Publish(Publish),
    KeepWeights(KeepWeights),
    Relaunch(Relaunch),
    Revoke(Revoke),
    AskRoom(Room),
    Program(Program),
    Restart(Restart),
    /// Notify that update `update` entered `stage`.
    StageEntered { update: u64, stage: Stage },
    /// Notify that generation switch moved `epoch` to trial.
    EpochSwitched { epoch: u64 },
    /// Notify that generation commit finalized `epoch`.
    EpochCommitted { epoch: u64 },
    /// Notify that generation rollback restored `epoch`.
    EpochRolledBack { epoch: u64 },
    /// Notify that an epoch record changed.
    EpochRecorded {
        epoch: u64,
        status: EpochStatus,
        generation: Option<u64>,
        build: Option<String>,
    },
    /// Notify that update `number` reached terminal stage `stage`.
    UpdateEnded {
        number: u64,
        stage: Stage,
        unavailable: Option<UnavailableMark>,
        retire: Vec<u64>,
        snapshot: Box<UpdateSnapshot>,
    },
    /// Refuse [`Input::Apply`] because another update is already in flight.
    RefusedInProgress,
    /// The retention [`Input::Retain`] asked for ended: the hosts kept the weights of `epochs`
    /// and released the rest of their storage (`kept`), or why they did not or did not all.
    Retained {
        epochs: Vec<u64>,
        kept: bool,
        reason: String,
    },
}

// =============================================================================
// Verified pure helpers (strings, clones, sorted Vec sets/maps, layouts)
// =============================================================================

pub(super) fn stage_eq(a: Stage, b: Stage) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (Stage::Preparing, Stage::Preparing)
        | (Stage::Switching, Stage::Switching)
        | (Stage::Trial, Stage::Trial)
        | (Stage::Committed, Stage::Committed)
        | (Stage::RolledBack, Stage::RolledBack)
        | (Stage::Abandoned, Stage::Abandoned) => true,
        _ => false,
    }
}

pub(super) fn epoch_status_eq(a: EpochStatus, b: EpochStatus) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (EpochStatus::Preparing, EpochStatus::Preparing)
        | (EpochStatus::Serving, EpochStatus::Serving)
        | (EpochStatus::Trial, EpochStatus::Trial)
        | (EpochStatus::Released, EpochStatus::Released) => true,
        _ => false,
    }
}

pub(super) fn keep_previous_eq(a: KeepPrevious, b: KeepPrevious) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (KeepPrevious::Parked, KeepPrevious::Parked)
        | (KeepPrevious::Weights, KeepPrevious::Weights)
        | (KeepPrevious::Host, KeepPrevious::Host) => true,
        _ => false,
    }
}

pub(super) fn str_eq(a: &str, b: &str) -> (res: bool)
    ensures
        res <==> (a@ == b@),
{
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    proof {
        assert(ab@ == vstd::utf8::encode_utf8(a@));
        assert(bb@ == vstd::utf8::encode_utf8(b@));
    }
    if ab.len() != bb.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ab.len()
        invariant
            0 <= i <= ab@.len(),
            ab@.len() == bb@.len(),
            ab@ == vstd::utf8::encode_utf8(a@),
            bb@ == vstd::utf8::encode_utf8(b@),
            forall|k: int| 0 <= k < i ==> ab@[k] == bb@[k],
        decreases ab@.len() - i,
    {
        if ab[i] != bb[i] {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(ab@ =~= bb@);
        vstd::utf8::encode_utf8_valid_utf8(a@);
        vstd::utf8::encode_utf8_valid_utf8(b@);
        vstd::utf8::encode_utf8_decode_utf8(a@);
        vstd::utf8::encode_utf8_decode_utf8(b@);
        assert(vstd::utf8::decode_utf8(ab@) == a@);
        assert(vstd::utf8::decode_utf8(bb@) == b@);
    }
    true
}

/// Lexicographical UTF-8 byte comparison matching `str::cmp` / `BTreeSet<String>` ordering.
pub(super) fn str_lt(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let min_len = if ab.len() < bb.len() { ab.len() } else { bb.len() };
    let mut i: usize = 0;
    while i < min_len
        invariant
            0 <= i <= min_len,
            min_len <= ab@.len(),
            min_len <= bb@.len(),
        decreases min_len - i,
    {
        if ab[i] != bb[i] {
            return ab[i] < bb[i];
        }
        i = i + 1;
    }
    ab.len() < bb.len()
}

pub(super) fn push_u64(out: &mut String, n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut digits: Vec<char> = Vec::new();
    let mut rem = n;
    while rem > 0
        decreases rem,
    {
        let d = rem % 10;
        let ch = match d {
            0 => '0',
            1 => '1',
            2 => '2',
            3 => '3',
            4 => '4',
            5 => '5',
            6 => '6',
            7 => '7',
            8 => '8',
            _ => '9',
        };
        digits.push(ch);
        rem = rem / 10;
    }
    let mut i = digits.len();
    while i > 0
        invariant
            0 <= i <= digits@.len(),
        decreases i,
    {
        i = i - 1;
        out.push(digits[i]);
    }
}

pub(super) fn fmt_host_msg(host: &str, msg: &str) -> String {
    let mut out = String::new();
    out.push_str(host);
    out.push_str(": ");
    out.push_str(msg);
    out
}

pub(super) fn fmt_build_mismatch(host: &str, build: &str, expected: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine on ");
    out.push_str(host);
    out.push_str(" runs build ");
    out.push_str(build);
    out.push_str(", the epoch runs ");
    out.push_str(expected);
    out
}

pub(super) fn fmt_stale_modules(host: &str, held: u64, expected: u64) -> String {
    let mut out = String::new();
    out.push_str("the promoted engine on ");
    out.push_str(host);
    out.push_str(" executes generation ");
    push_u64(&mut out, held);
    out.push_str(" and the epoch's is ");
    push_u64(&mut out, expected);
    out.push_str(": requests are not moved onto modules the epoch does not serve");
    out
}

pub(super) fn fmt_process_exit(launch: u64, host: &str, status: &str, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" on ");
    out.push_str(host);
    out.push_str(" exited (");
    out.push_str(status);
    out.push_str(")");
    if !reason.is_empty() {
        out.push_str(": ");
        out.push_str(reason);
    }
    out
}

pub(super) fn fmt_target_unstarted(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the target engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(", lost on trial, did not start again: ");
    out.push_str(reason);
    out
}

pub(super) fn fmt_shared_host(host: &str, serving: u64) -> String {
    let mut out = String::new();
    out.push_str(host);
    out.push_str(": epoch ");
    push_u64(&mut out, serving);
    out.push_str(" serves other replicas on the host, which keep its storage");
    out
}

pub(super) fn fmt_room_refused(host: &str, refused: &str) -> String {
    let mut out = String::new();
    out.push_str("the serving epoch could not make room for the target on ");
    out.push_str(host);
    out.push_str(": ");
    out.push_str(refused);
    out
}

pub(super) fn fmt_storage_kept(epoch: u64) -> String {
    let mut out = String::new();
    out.push_str("epoch ");
    push_u64(&mut out, epoch);
    out.push_str(": its engines were not proven ended, so its storage stays held");
    out
}

pub(super) fn fmt_stop_unproven(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the stop of the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" proved no end: ");
    out.push_str(reason);
    out
}

pub(super) fn fmt_undelivered(launch: u64, host: &str, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("a command did not reach the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" on ");
    out.push_str(host);
    out.push_str(": ");
    out.push_str(reason);
    out
}

/// What an effect's end states of why it did not take place, or of what the node refused.
pub(super) fn outcome_reason(outcome: Outcome) -> String {
    match outcome {
        Outcome::Failed(reason) | Outcome::Unknown(reason) => reason,
        Outcome::Kept { refused, .. } => refused,
        Outcome::Declined => {
            let mut out = String::new();
            out.push_str("its modules compute otherwise on the devices");
            out
        }
        Outcome::Done | Outcome::Started(_) => String::new(),
    }
}

/// `parts` joined by `; `.
pub(super) fn join_strings(parts: &[String]) -> String {
    let mut out = String::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            0 <= i <= parts@.len(),
        decreases parts@.len() - i,
    {
        if i > 0 {
            out.push_str("; ");
        }
        out.push_str(parts[i].as_str());
        i = i + 1;
    }
    out
}

/// Why a retention of epochs did not keep their weights: an engine of theirs not proven ended.
pub(super) fn fmt_retention_unproven(unproven: &[String]) -> String {
    let mut out = String::new();
    out.push_str("the weights are not kept, since an engine of the epochs was not proven ended: ");
    let mut i: usize = 0;
    while i < unproven.len()
        invariant
            0 <= i <= unproven@.len(),
        decreases unproven@.len() - i,
    {
        if i > 0 {
            out.push_str("; ");
        }
        out.push_str(unproven[i].as_str());
        i = i + 1;
    }
    out
}

/// Why update program replica `launch` on `host` failed: it did not take the target's program.
pub(super) fn fmt_program_failed(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" did not take the program: ");
    out.push_str(reason);
    out
}

/// What a failed restore of replica `launch` leaves: it may still execute the target's program.
pub(super) fn fmt_program_kept(launch: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("; the engine of launch generation ");
    push_u64(&mut out, launch);
    out.push_str(" was not shown to execute the serving program again, and may execute the target's: ");
    out.push_str(reason);
    out
}

/// Why replica `replica` of a recovery serves nothing: its engine did not start.
pub(super) fn fmt_restart_failed(replica: u64, reason: &str) -> String {
    let mut out = String::new();
    out.push_str("replica ");
    push_u64(&mut out, replica);
    out.push_str(" did not start: ");
    out.push_str(reason);
    out
}

/// A copy of `src`'s engines, each by its host and launch.
pub(super) fn clone_replicas_of(src: &[(String, u64)]) -> (res: Vec<(String, u64)>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<(String, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push((clone_string(&src[i].0), src[i].1));
        i = i + 1;
    }
    out
}

/// A copy of a recovery's replicas, each by its ordinal and the host of its engine.
pub(super) fn clone_replicas(src: &[(u64, String)]) -> (res: Vec<(u64, String)>)
    ensures
        res@.len() == src@.len(),
{
    clone_unserved(src)
}

pub(super) fn clone_unserved(src: &[(u64, String)]) -> (res: Vec<(u64, String)>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<(u64, String)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push((src[i].0, clone_string(&src[i].1)));
        i = i + 1;
    }
    out
}

pub(super) fn fmt_ended_active(number: u64) -> String {
    let mut out = String::new();
    out.push_str("ended update ");
    push_u64(&mut out, number);
    out.push_str(" still occupies active slot");
    out
}

pub(super) fn sat_add(a: u64, b: u64) -> (res: u64)
    ensures
        res == (if a <= u64::MAX - b { (a + b) as u64 } else { u64::MAX }),
{
    if a <= u64::MAX - b {
        a + b
    } else {
        u64::MAX
    }
}

pub(super) fn sat_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        0
    }
}

pub(super) fn clone_string(s: &String) -> (res: String)
    ensures
        res@ == s@,
{
    s.as_str().to_owned()
}

pub(super) fn clone_opt_string(s: &Option<String>) -> (res: Option<String>)
    ensures
        res.is_some() == s.is_some(),
        match (s, res) {
            (Some(a), Some(b)) => a@ == b@,
            _ => true,
        },
{
    match s {
        Some(v) => Some(clone_string(v)),
        None => None,
    }
}

pub(super) fn clone_failure(f: &Failure) -> Failure {
    Failure {
        kind: f.kind,
        reason: clone_string(&f.reason),
        tag: clone_opt_string(&f.tag),
    }
}

pub(super) fn clone_opt_failure(f: &Option<Failure>) -> Option<Failure> {
    match f {
        Some(v) => Some(clone_failure(v)),
        None => None,
    }
}

pub(super) fn clone_scope(s: &Scope) -> (res: Scope)
    ensures
        res.group@ == s.group@,
        res.rank == s.rank,
{
    Scope {
        group: clone_string(&s.group),
        rank: s.rank,
    }
}

pub(super) fn clone_scopes(src: &[Scope]) -> Vec<Scope> {
    let mut out: Vec<Scope> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        out.push(clone_scope(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_node(n: &Node) -> (res: Node)
    ensures
        res.host@ == n.host@,
        res.rank == n.rank,
        res.launch == n.launch,
        res.head == n.head,
        res.generation == n.generation,
        res.layout@ == n.layout@,
        res.shares == n.shares,
        res.epoch == n.epoch,
{
    Node {
        host: clone_string(&n.host),
        rank: n.rank,
        launch: n.launch,
        head: n.head,
        generation: n.generation,
        scopes: clone_scopes(n.scopes.as_slice()),
        layout: clone_string(&n.layout),
        shares: n.shares,
        epoch: n.epoch,
    }
}

pub(super) fn clone_nodes(src: &[Node]) -> (res: Vec<Node>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<Node> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push(clone_node(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_target_launch(t: &TargetLaunch) -> TargetLaunch {
    TargetLaunch {
        host: clone_string(&t.host),
        rank: t.rank,
        launch: t.launch,
        head: t.head,
        scopes: clone_scopes(t.scopes.as_slice()),
        layout: clone_string(&t.layout),
        epoch: t.epoch,
    }
}

pub(super) fn clone_target_launches(src: &[TargetLaunch]) -> (res: Vec<TargetLaunch>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<TargetLaunch> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push(clone_target_launch(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_string_vec(src: &[String]) -> (res: Vec<String>)
    ensures
        res@.len() == src@.len(),
{
    let mut out: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
        decreases src@.len() - i,
    {
        out.push(clone_string(&src[i]));
        i = i + 1;
    }
    out
}

pub(super) fn clone_u64_vec(src: &[u64]) -> (res: Vec<u64>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

pub(super) fn clone_usize_vec(src: &[usize]) -> (res: Vec<usize>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

/// A copy of the program effects in flight `src`.
pub(super) fn clone_pending(src: &[(Ticket, usize, bool)]) -> (res: Vec<(Ticket, usize, bool)>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<(Ticket, usize, bool)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i = i + 1;
    }
    out
}

pub(super) fn clone_epoch_record(r: &EpochRecord) -> (res: EpochRecord)
    ensures
        res.status == r.status,
        res.modules@ == r.modules@,
        res.generation == r.generation,
        res.previous.is_some() == r.previous.is_some(),
{
    EpochRecord {
        status: r.status,
        modules: clone_string(&r.modules),
        previous: clone_opt_string(&r.previous),
        generation: r.generation,
    }
}

pub(super) fn clone_unavailable_mark(m: &UnavailableMark) -> (res: UnavailableMark)
    ensures
        res.digest@ == m.digest@,
        res.epoch == m.epoch,
        res.reason@ == m.reason@,
        res.at_ns == m.at_ns,
{
    UnavailableMark {
        digest: clone_string(&m.digest),
        epoch: m.epoch,
        reason: clone_string(&m.reason),
        at_ns: m.at_ns,
    }
}

pub(super) fn scope_eq(a: &Scope, b: &Scope) -> (res: bool)
    ensures
        res <==> (a.group@ == b.group@ && a.rank == b.rank),
{
    a.rank == b.rank && str_eq(a.group.as_str(), b.group.as_str())
}

pub(super) fn scopes_contains(scopes: &[Scope], target: &Scope) -> bool {
    let mut i: usize = 0;
    while i < scopes.len()
        invariant
            0 <= i <= scopes@.len(),
        decreases scopes@.len() - i,
    {
        if scope_eq(&scopes[i], target) {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn str_vec_contains(v: &[String], target: &str) -> bool {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if str_eq(v[i].as_str(), target) {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn u64_vec_contains(v: &[u64], target: u64) -> bool {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] == target {
            return true;
        }
        i = i + 1;
    }
    false
}

/// The values of `v` but `x`, in order.
pub(super) fn u64_vec_without(v: &[u64], x: u64) -> Vec<u64> {
    let mut rest: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] != x {
            rest.push(v[i]);
        }
        i = i + 1;
    }
    rest
}

pub(super) fn u64_vec_extend(dst: &mut Vec<u64>, src: &[u64]) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        dst.push(src[i]);
        i = i + 1;
    }
}

/// Whether `unserved` names the engine of launch `launch`.
pub(super) fn unserved_names(unserved: &[(u64, String)], launch: u64) -> bool {
    let mut i: usize = 0;
    while i < unserved.len()
        invariant
            0 <= i <= unserved@.len(),
        decreases unserved@.len() - i,
    {
        if unserved[i].0 == launch {
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn str_set_insert_sorted(v: &mut Vec<String>, item: String) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if str_eq(v[i].as_str(), item.as_str()) {
            return;
        }
        if str_lt(item.as_str(), v[i].as_str()) {
            v.insert(i, item);
            return;
        }
        i = i + 1;
    }
    v.push(item);
}

pub(super) fn u64_set_insert_sorted(v: &mut Vec<u64>, item: u64) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] == item {
            return;
        }
        if item < v[i] {
            v.insert(i, item);
            return;
        }
        i = i + 1;
    }
    v.push(item);
}

/// Well-formed sorted unique index set bounded by `bound`.
pub open spec fn idx_set_wf(v: Seq<usize>, bound: nat) -> bool {
    &&& forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]) < bound
    &&& forall|i: int, j: int| 0 <= i < j < v.len() ==> v[i] < v[j]
}

pub(super) proof fn lemma_idx_set_lower_bound(v: Seq<usize>, bound: nat, i: int)
    requires
        idx_set_wf(v, bound),
        0 <= i < v.len(),
    ensures
        i <= v[i],
    decreases i,
{
    if i > 0 {
        lemma_idx_set_lower_bound(v, bound, i - 1);
        assert(v[i - 1] < v[i]);
    }
}

pub(super) proof fn lemma_idx_set_len_bound(v: Seq<usize>, bound: nat)
    requires
        idx_set_wf(v, bound),
    ensures
        v.len() <= bound,
{
    if v.len() > 0 {
        lemma_idx_set_lower_bound(v, bound, v.len() - 1);
        assert(v[v.len() - 1] < bound);
    }
}

pub(super) proof fn lemma_idx_set_full(v: Seq<usize>, bound: nat)
    requires
        idx_set_wf(v, bound),
        v.len() == bound,
    ensures
        forall|k: usize| k < bound ==> v.to_set().contains(k),
{
    assert forall|k: usize| k < bound implies v.to_set().contains(k) by {
        lemma_idx_set_exact(v, bound, k as int);
        assert(v[k as int] == k);
    };
}

pub(super) proof fn lemma_idx_set_exact(v: Seq<usize>, bound: nat, i: int)
    requires
        idx_set_wf(v, bound),
        v.len() == bound,
        0 <= i < bound,
    ensures
        v[i] == i,
    decreases bound - i,
{
    lemma_idx_set_lower_bound(v, bound, i);
    if i == bound - 1 {
        assert(v[i] < bound);
    } else {
        lemma_idx_set_exact(v, bound, i + 1);
        assert(v[i] < v[i + 1]);
    }
}

pub(super) fn idx_set_contains(v: &Vec<usize>, x: usize) -> (res: bool)
    ensures
        res <==> v@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            proof {
                assert(v@[i as int] == x);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn idx_set_insert(v: &mut Vec<usize>, x: usize, Ghost(bound): Ghost<nat>) -> (inserted: bool)
    requires
        idx_set_wf(old(v)@, bound),
        x < bound,
    ensures
        idx_set_wf(final(v)@, bound),
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
        inserted <==> !old(v)@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            idx_set_wf(v@, bound),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k] < x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            proof {
                assert(old(v)@[i as int] == x);
                assert(old(v)@.to_set().contains(x));
                assert(final(v)@.to_set() =~= old(v)@.to_set().insert(x));
            }
            return false;
        }
        if x < v[i] {
            v.insert(i, x);
            proof {
                assert forall|k: int| 0 <= k < v@.len() implies (#[trigger] v@[k]) < bound by {
                    if k < i {
                        assert(v@[k] == old(v)@[k]);
                    } else if k == i {
                        assert(v@[k] == x);
                    } else {
                        assert(v@[k] == old(v)@[k - 1]);
                    }
                };
                assert forall|a: int, b: int| 0 <= a < b < v@.len() implies v@[a] < v@[b] by {
                    if b < i {
                        assert(v@[a] == old(v)@[a] && v@[b] == old(v)@[b]);
                    } else if b == i {
                        assert(v@[a] == old(v)@[a] && v@[b] == x);
                    } else if a < i {
                        assert(v@[a] == old(v)@[a] && v@[b] == old(v)@[b - 1]);
                    } else if a == i {
                        assert(v@[a] == x && v@[b] == old(v)@[b - 1]);
                        if b - 1 > i {
                            assert(old(v)@[i as int] < old(v)@[b - 1]);
                        }
                    } else {
                        assert(v@[a] == old(v)@[a - 1] && v@[b] == old(v)@[b - 1]);
                    }
                };
                assert(!old(v)@.to_set().contains(x)) by {
                    if old(v)@.to_set().contains(x) {
                        let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == x;
                        if j < i {
                            assert(old(v)@[j] < x);
                        } else if j == i {
                            assert(x < old(v)@[i as int]);
                        } else {
                            assert(old(v)@[i as int] < old(v)@[j]);
                        }
                    }
                };
                assert forall|y: usize| v@.to_set().contains(y) <==> old(v)@.to_set().insert(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                        if j < i {
                            assert(old(v)@[j] == y);
                        } else if j == i {
                            assert(y == x);
                        } else {
                            assert(old(v)@[j - 1] == y);
                        }
                    }
                    if old(v)@.to_set().insert(x).contains(y) {
                        if y == x {
                            assert(v@[i as int] == x);
                        } else {
                            let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == y;
                            if j < i {
                                assert(v@[j] == y);
                            } else {
                                assert(v@[j + 1] == y);
                            }
                        }
                    }
                };
            }
            return true;
        }
        i = i + 1;
    }
    v.push(x);
    proof {
        assert(!old(v)@.to_set().contains(x)) by {
            if old(v)@.to_set().contains(x) {
                let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == x;
                assert(old(v)@[j] < x);
            }
        };
        assert forall|y: usize| v@.to_set().contains(y) <==> old(v)@.to_set().insert(x).contains(y) by {
            if v@.to_set().contains(y) {
                let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                if j < old(v)@.len() {
                    assert(old(v)@[j] == y);
                } else {
                    assert(y == x);
                }
            }
            if old(v)@.to_set().insert(x).contains(y) {
                if y == x {
                    assert(v@[old(v)@.len() as int] == x);
                } else {
                    let j = choose|j: int| 0 <= j < old(v)@.len() && old(v)@[j] == y;
                    assert(v@[j] == y);
                }
            }
        };
    }
    true
}

pub(super) fn idx_set_remove(v: &mut Vec<usize>, x: usize, Ghost(bound): Ghost<nat>) -> (removed: bool)
    requires
        idx_set_wf(old(v)@, bound),
    ensures
        idx_set_wf(final(v)@, bound),
        final(v)@.to_set() =~= old(v)@.to_set().remove(x),
        removed <==> old(v)@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            idx_set_wf(v@, bound),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            let _ = v.remove(i);
            proof {
                assert(old(v)@[i as int] == x);
                assert forall|k: int| 0 <= k < v@.len() implies (#[trigger] v@[k]) < bound by {
                    if k < i {
                        assert(v@[k] == old(v)@[k]);
                    } else {
                        assert(v@[k] == old(v)@[k + 1]);
                    }
                };
                assert forall|a: int, b: int| 0 <= a < b < v@.len() implies v@[a] < v@[b] by {
                    let oa = if a < i { a } else { a + 1 };
                    let ob = if b < i { b } else { b + 1 };
                    assert(v@[a] == old(v)@[oa] && v@[b] == old(v)@[ob] && oa < ob);
                };
                assert forall|y: usize| v@.to_set().contains(y) <==> old(v)@.to_set().remove(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let j = choose|j: int| 0 <= j < v@.len() && v@[j] == y;
                        let oj = if j < i { j } else { j + 1 };
                        assert(old(v)@[oj] == y && oj != i);
                        if oj < i {
                            assert(old(v)@[oj] < old(v)@[i as int]);
                        } else {
                            assert(old(v)@[i as int] < old(v)@[oj]);
                        }
                    }
                    if old(v)@.to_set().remove(x).contains(y) {
                        let oj = choose|oj: int| 0 <= oj < old(v)@.len() && old(v)@[oj] == y;
                        assert(oj != i);
                        if oj < i {
                            assert(v@[oj] == y);
                        } else {
                            assert(v@[oj - 1] == y);
                        }
                    }
                };
            }
            return true;
        }
        i = i + 1;
    }
    proof {
        assert(!old(v)@.to_set().contains(x));
        assert(final(v)@.to_set() =~= old(v)@.to_set().remove(x));
    }
    false
}

/// Well-formed sorted unique epoch records table.
pub open spec fn records_wf(v: Seq<(u64, EpochRecord)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < v.len() ==> v[i].0 < v[j].0
}

pub open spec fn spec_epoch_record(r: EpochRecord) -> SpecEpochRecord {
    SpecEpochRecord {
        status: r.status,
        modules: r.modules@,
        previous: match r.previous {
            Some(p) => Some(p@),
            None => None,
        },
        generation: r.generation,
    }
}

pub open spec fn records_dom(v: Seq<(u64, EpochRecord)>) -> Set<u64> {
    v.map_values(|p: (u64, EpochRecord)| p.0).to_set()
}

pub(super) proof fn lemma_records_dom_iff(v: Seq<(u64, EpochRecord)>, e: u64)
    ensures
        records_dom(v).contains(e) <==> exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0 == e,
{
    let mv = v.map_values(|p: (u64, EpochRecord)| p.0);
    if records_dom(v).contains(e) {
        assert(mv.contains(e));
        let i = choose|i: int| 0 <= i < mv.len() && mv[i] == e;
        assert(v[i].0 == e);
    }
    if exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0 == e {
        let i = choose|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0 == e;
        assert(mv[i] == e);
        assert(mv.to_set().contains(e));
    }
}

pub open spec fn records_map(v: Seq<(u64, EpochRecord)>) -> Map<u64, SpecEpochRecord> {
    Map::new(
        records_dom(v),
        |e: u64| {
            let i = choose|i: int| 0 <= i < v.len() && v[i].0 == e;
            spec_epoch_record(v[i].1)
        },
    )
}

pub(super) fn records_find(v: &Vec<(u64, EpochRecord)>, epoch: u64) -> (res: Option<usize>)
    requires
        records_wf(v@),
    ensures
        match res {
            Some(idx) => {
                &&& idx < v@.len()
                &&& v@[idx as int].0 == epoch
                &&& records_dom(v@).contains(epoch)
            },
            None => !records_dom(v@).contains(epoch),
        },
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            records_wf(v@),
            forall|k: int| 0 <= k < i ==> v@[k].0 != epoch,
        decreases v@.len() - i,
    {
        if v[i].0 == epoch {
            proof {
                lemma_records_dom_iff(v@, epoch);
                assert(v@[i as int].0 == epoch);
                assert(records_dom(v@).contains(epoch));
            }
            return Some(i);
        }
        i = i + 1;
    }
    proof {
        lemma_records_dom_iff(v@, epoch);
    }
    None
}

pub(super) proof fn lemma_records_set_eq(
    old_v: Seq<(u64, EpochRecord)>,
    new_v: Seq<(u64, EpochRecord)>,
    i: int,
    epoch: u64,
    record: EpochRecord,
)
    requires
        records_wf(old_v),
        0 <= i < old_v.len(),
        old_v[i].0 == epoch,
        new_v == old_v.update(i, (epoch, record)),
    ensures
        records_wf(new_v),
        records_dom(new_v) =~= records_dom(old_v).insert(epoch),
        records_map(new_v) =~= records_map(old_v).insert(epoch, spec_epoch_record(record)),
{
    assert forall|e: u64| records_dom(new_v).contains(e) <==> records_dom(old_v).insert(epoch).contains(e) by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        if records_dom(new_v).contains(e) {
            let j = choose|j: int| 0 <= j < new_v.len() && (#[trigger] new_v[j]).0 == e;
            assert(old_v[j].0 == e);
        }
        if records_dom(old_v).insert(epoch).contains(e) {
            if e == epoch {
                assert(new_v[i].0 == epoch);
            } else {
                let j = choose|j: int| 0 <= j < old_v.len() && (#[trigger] old_v[j]).0 == e;
                assert(new_v[j].0 == e);
            }
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) implies
        records_map(new_v)[e] == records_map(old_v).insert(epoch, spec_epoch_record(record))[e]
    by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        let j = choose|j: int| 0 <= j < new_v.len() && new_v[j].0 == e;
        if e == epoch {
            if j < i { assert(new_v[j].0 < new_v[i].0); }
            if j > i { assert(new_v[i].0 < new_v[j].0); }
            assert(j == i);
        } else {
            assert(j != i);
            let oj = choose|oj: int| 0 <= oj < old_v.len() && old_v[oj].0 == e;
            if oj < j { assert(old_v[oj].0 < old_v[j].0); }
            if oj > j { assert(old_v[j].0 < old_v[oj].0); }
            assert(oj == j);
        }
    };
}

pub(super) proof fn lemma_records_insert_at(
    old_v: Seq<(u64, EpochRecord)>,
    new_v: Seq<(u64, EpochRecord)>,
    i: int,
    epoch: u64,
    record: EpochRecord,
)
    requires
        records_wf(old_v),
        0 <= i < old_v.len(),
        forall|k: int| 0 <= k < i ==> old_v[k].0 < epoch,
        epoch < old_v[i].0,
        new_v == old_v.insert(i, (epoch, record)),
    ensures
        records_wf(new_v),
        records_dom(new_v) =~= records_dom(old_v).insert(epoch),
        records_map(new_v) =~= records_map(old_v).insert(epoch, spec_epoch_record(record)),
{
    assert forall|a: int, b: int| 0 <= a < b < new_v.len() implies new_v[a].0 < new_v[b].0 by {
        if b < i {
            assert(new_v[a].0 == old_v[a].0 && new_v[b].0 == old_v[b].0);
        } else if b == i {
            assert(new_v[a].0 == old_v[a].0 && new_v[b].0 == epoch);
        } else if a < i {
            assert(new_v[a].0 == old_v[a].0 && new_v[b].0 == old_v[b - 1].0);
        } else if a == i {
            assert(new_v[a].0 == epoch && new_v[b].0 == old_v[b - 1].0);
            if b - 1 > i { assert(old_v[i].0 < old_v[b - 1].0); }
        } else {
            assert(new_v[a].0 == old_v[a - 1].0 && new_v[b].0 == old_v[b - 1].0);
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) <==> records_dom(old_v).insert(epoch).contains(e) by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        if records_dom(new_v).contains(e) {
            let j = choose|j: int| 0 <= j < new_v.len() && (#[trigger] new_v[j]).0 == e;
            if j < i { assert(old_v[j].0 == e); }
            else if j == i { assert(e == epoch); }
            else { assert(old_v[j - 1].0 == e); }
        }
        if records_dom(old_v).insert(epoch).contains(e) {
            if e == epoch {
                assert(new_v[i].0 == epoch);
            } else {
                let j = choose|j: int| 0 <= j < old_v.len() && (#[trigger] old_v[j]).0 == e;
                if j < i { assert(new_v[j].0 == e); }
                else { assert(new_v[j + 1].0 == e); }
            }
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) implies
        records_map(new_v)[e] == records_map(old_v).insert(epoch, spec_epoch_record(record))[e]
    by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        let j = choose|j: int| 0 <= j < new_v.len() && new_v[j].0 == e;
        if e == epoch {
            if j < i { assert(new_v[j].0 < new_v[i].0); }
            if j > i { assert(new_v[i].0 < new_v[j].0); }
            assert(j == i);
        } else {
            assert(j != i);
            let oj = choose|oj: int| 0 <= oj < old_v.len() && old_v[oj].0 == e;
            let expected_oj = if j < i { j } else { j - 1 };
            assert(old_v[expected_oj].0 == e);
            if oj < expected_oj { assert(old_v[oj].0 < old_v[expected_oj].0); }
            if oj > expected_oj { assert(old_v[expected_oj].0 < old_v[oj].0); }
            assert(oj == expected_oj);
        }
    };
}

pub(super) proof fn lemma_records_push(
    old_v: Seq<(u64, EpochRecord)>,
    new_v: Seq<(u64, EpochRecord)>,
    epoch: u64,
    record: EpochRecord,
)
    requires
        records_wf(old_v),
        forall|k: int| 0 <= k < old_v.len() ==> old_v[k].0 < epoch,
        new_v == old_v.push((epoch, record)),
    ensures
        records_wf(new_v),
        records_dom(new_v) =~= records_dom(old_v).insert(epoch),
        records_map(new_v) =~= records_map(old_v).insert(epoch, spec_epoch_record(record)),
{
    let last: int = old_v.len() as int;
    assert forall|e: u64| records_dom(new_v).contains(e) <==> records_dom(old_v).insert(epoch).contains(e) by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        if records_dom(new_v).contains(e) {
            let j = choose|j: int| 0 <= j < new_v.len() && (#[trigger] new_v[j]).0 == e;
            if j < last { assert(old_v[j].0 == e); }
            else { assert(e == epoch); }
        }
        if records_dom(old_v).insert(epoch).contains(e) {
            if e == epoch {
                assert(new_v[last].0 == epoch);
            } else {
                let j = choose|j: int| 0 <= j < old_v.len() && (#[trigger] old_v[j]).0 == e;
                assert(new_v[j].0 == e);
            }
        }
    };
    assert forall|e: u64| records_dom(new_v).contains(e) implies
        records_map(new_v)[e] == records_map(old_v).insert(epoch, spec_epoch_record(record))[e]
    by {
        lemma_records_dom_iff(new_v, e);
        lemma_records_dom_iff(old_v, e);
        let j = choose|j: int| 0 <= j < new_v.len() && new_v[j].0 == e;
        if e == epoch {
            if j < last { assert(new_v[j].0 < new_v[last].0); }
            assert(j == last);
        } else {
            assert(j < last);
            let oj = choose|oj: int| 0 <= oj < old_v.len() && old_v[oj].0 == e;
            if oj < j { assert(old_v[oj].0 < old_v[j].0); }
            if oj > j { assert(old_v[j].0 < old_v[oj].0); }
            assert(oj == j);
        }
    };
}

pub(super) fn records_insert(v: &mut Vec<(u64, EpochRecord)>, epoch: u64, record: EpochRecord)
    requires
        records_wf(old(v)@),
    ensures
        records_wf(final(v)@),
        records_dom(final(v)@) =~= records_dom(old(v)@).insert(epoch),
        records_map(final(v)@) =~= records_map(old(v)@).insert(epoch, spec_epoch_record(record)),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            records_wf(v@),
            v@ == old(v)@,
            forall|k: int| 0 <= k < i ==> v@[k].0 < epoch,
        decreases v@.len() - i,
    {
        if v[i].0 == epoch {
            v.set(i, (epoch, record));
            proof { lemma_records_set_eq(old(v)@, v@, i as int, epoch, record); }
            return;
        }
        if epoch < v[i].0 {
            v.insert(i, (epoch, record));
            proof { lemma_records_insert_at(old(v)@, v@, i as int, epoch, record); }
            return;
        }
        i = i + 1;
    }
    v.push((epoch, record));
    proof { lemma_records_push(old(v)@, v@, epoch, record); }
}

/// Well-formed unique unavailable marks table.
pub open spec fn unavail_wf(v: Seq<(String, UnavailableMark)>) -> bool {
    &&& forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]).0@ == v[i].1.digest@
    &&& forall|i: int, j: int| 0 <= i < j < v.len() ==> v[i].0@ != v[j].0@
}

pub open spec fn unavail_set(v: Seq<(String, UnavailableMark)>) -> Set<Seq<char>> {
    v.map_values(|p: (String, UnavailableMark)| p.0@).to_set()
}

pub(super) proof fn lemma_unavail_set_iff(v: Seq<(String, UnavailableMark)>, d: Seq<char>)
    ensures
        unavail_set(v).contains(d) <==> exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0@ == d,
{
    let mv = v.map_values(|p: (String, UnavailableMark)| p.0@);
    if unavail_set(v).contains(d) {
        assert(mv.contains(d));
        let i = choose|i: int| 0 <= i < mv.len() && mv[i] == d;
        assert(v[i].0@ == d);
    }
    if exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0@ == d {
        let i = choose|i: int| 0 <= i < v.len() && (#[trigger] v[i]).0@ == d;
        assert(mv[i] == d);
        assert(mv.to_set().contains(d));
    }
}

pub(super) fn unavail_insert(v: &mut Vec<(String, UnavailableMark)>, mark: UnavailableMark)
    requires
        unavail_wf(old(v)@),
    ensures
        unavail_wf(final(v)@),
        unavail_set(final(v)@) =~= unavail_set(old(v)@).insert(mark.digest@),
{
    let key = clone_string(&mark.digest);
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            unavail_wf(v@),
            v@ == old(v)@,
            key@ == mark.digest@,
            forall|k: int| 0 <= k < i ==> v@[k].0@ != key@,
        decreases v@.len() - i,
    {
        if str_eq(v[i].0.as_str(), key.as_str()) {
            v.set(i, (key, mark));
            proof {
                assert forall|d: Seq<char>| unavail_set(v@).contains(d) <==> unavail_set(old(v)@).insert(mark.digest@).contains(d) by {
                    lemma_unavail_set_iff(v@, d);
                    lemma_unavail_set_iff(old(v)@, d);
                    if unavail_set(v@).contains(d) {
                        let j = choose|j: int| 0 <= j < v@.len() && (#[trigger] v@[j]).0@ == d;
                        if j == i { assert(d == mark.digest@); }
                        else { assert(old(v)@[j].0@ == d); }
                    }
                    if unavail_set(old(v)@).insert(mark.digest@).contains(d) {
                        if d == mark.digest@ {
                            assert(v@[i as int].0@ == d);
                        } else {
                            let j = choose|j: int| 0 <= j < old(v)@.len() && (#[trigger] old(v)@[j]).0@ == d;
                            assert(j != i);
                            assert(v@[j].0@ == d);
                        }
                    }
                };
            }
            return;
        }
        i = i + 1;
    }
    v.push((key, mark));
    proof {
        let last = old(v)@.len();
        assert forall|d: Seq<char>| unavail_set(v@).contains(d) <==> unavail_set(old(v)@).insert(mark.digest@).contains(d) by {
            lemma_unavail_set_iff(v@, d);
            lemma_unavail_set_iff(old(v)@, d);
            if unavail_set(v@).contains(d) {
                let j = choose|j: int| 0 <= j < v@.len() && (#[trigger] v@[j]).0@ == d;
                if j < last { assert(old(v)@[j].0@ == d); }
                else { assert(d == mark.digest@); }
            }
            if unavail_set(old(v)@).insert(mark.digest@).contains(d) {
                if d == mark.digest@ {
                    assert(v@[last as int].0@ == d);
                } else {
                    let j = choose|j: int| 0 <= j < old(v)@.len() && (#[trigger] old(v)@[j]).0@ == d;
                    assert(v@[j].0@ == d);
                }
            }
        };
    }
}

pub(super) fn unavail_get<'a>(v: &'a Vec<(String, UnavailableMark)>, digest: &str) -> Option<&'a UnavailableMark> {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if str_eq(v[i].0.as_str(), digest) {
            return Some(&v[i].1);
        }
        i = i + 1;
    }
    None
}

// =============================================================================
// Layout and scope helpers
// =============================================================================

pub(super) fn stated_sharing(target: &Node, targets: &[Node]) -> Option<bool> {
    if let Some(s) = target.shares {
        return Some(s);
    }
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
        decreases targets@.len() - i,
    {
        if targets[i].launch == target.head {
            return targets[i].shares;
        }
        i = i + 1;
    }
    None
}

pub(super) fn shares_regions(serving: &Node, target: &Node, targets: &[Node]) -> bool {
    if !str_eq(serving.layout.as_str(), target.layout.as_str()) {
        return false;
    }
    match stated_sharing(target, targets) {
        Some(false) => false,
        _ => true,
    }
}

pub(super) fn drains_across(serving: &Node, targets: &[Node], target_layouts: &[String]) -> bool {
    if targets.is_empty() {
        return !str_vec_contains(target_layouts, serving.layout.as_str());
    }
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
        decreases targets@.len() - i,
    {
        if shares_regions(serving, &targets[i], targets) {
            return false;
        }
        i = i + 1;
    }
    true
}

pub(super) fn grows_across(target: &Node, targets: &[Node], serving: &[Node]) -> bool {
    let mut i: usize = 0;
    while i < serving.len()
        invariant
            0 <= i <= serving@.len(),
        decreases serving@.len() - i,
    {
        if shares_regions(&serving[i], target, targets) {
            return false;
        }
        i = i + 1;
    }
    true
}

pub(super) fn scopes_on(nodes: &[Node], host: &str) -> Vec<Scope> {
    let mut scopes: Vec<Scope> = Vec::new();
    let mut i: usize = 0;
    while i < nodes.len()
        invariant
            0 <= i <= nodes@.len(),
        decreases nodes@.len() - i,
    {
        if str_eq(nodes[i].host.as_str(), host) {
            let mut j: usize = 0;
            while j < nodes[i].scopes.len()
                invariant
                    0 <= i < nodes@.len(),
                    0 <= j <= nodes@[i as int].scopes@.len(),
                decreases nodes@[i as int].scopes@.len() - j,
            {
                let scope = &nodes[i].scopes[j];
                if !scopes_contains(scopes.as_slice(), scope) {
                    scopes.push(clone_scope(scope));
                }
                j = j + 1;
            }
        }
        i = i + 1;
    }
    scopes
}

// =============================================================================
// Internal concrete state types
// =============================================================================

/// Epoch-specific state of an active update.
#[derive(Clone, Debug)]
pub(super) struct EpochTrial {
    pub(super) plan: EpochPlan,
    /// The epochs whose storage the update's claims retire: those earlier updates dropped once
    /// their engines were proven ended, and the target's when the update ends without it.
    pub(super) retire: Vec<u64>,
    pub(super) targets: Vec<Node>,
    pub(super) build: Option<String>,
    pub(super) kept: KeepPrevious,
    pub(super) host_refused: Vec<String>,
    pub(super) moved_bytes: u64,
    pub(super) generation: Option<u64>,
    pub(super) parked: Vec<usize>,
    pub(super) serving: Vec<usize>,
    pub(super) draining: bool,
    pub(super) drained: Vec<usize>,
    pub(super) targets_draining: bool,
    pub(super) target_left: Vec<usize>,
    pub(super) previous_stopped: bool,
    pub(super) previous_exited: Vec<usize>,
    pub(super) weights_kept: Vec<usize>,
    pub(super) relaunch_due: Vec<usize>,
    pub(super) claimed: bool,
    /// The launches of the targets proven ended: their node reaped them, after a stop or as they
    /// exited by themselves.
    pub(super) targets_exited: Vec<u64>,
    /// The launches of the targets lost on trial whose start in their place is in flight
    /// ([`Relaunch`]): a commit, and a rollback's end, wait for each.
    pub(super) relaunching: Vec<u64>,
    /// The launches of the targets lost on trial that no started engine replaced yet: each is
    /// being started again while the trial goes on (`Updater.tla` `tlost`).
    pub(super) lost: Vec<u64>,
}

#[derive(Clone, Debug)]
pub(super) enum ActiveForm {
    Generation,
    Epoch(Box<EpochTrial>),
    Recovery(Box<Recovery>),
}

/// The state of a [`UpdateForm::Recovery`] update: the replicas it starts again at its epoch.
#[derive(Clone, Debug)]
pub(super) struct Recovery {
    pub(super) epoch: u64,
    /// Each replica to start again, by its ordinal and the host of its engine's first rank.
    pub(super) replicas: Vec<(u64, String)>,
    /// The hosts that publish the epoch once a replica serves it.
    pub(super) hosts: Vec<String>,
    /// The replicas whose engine started, each with the launch it started at.
    pub(super) started: Vec<(u64, u64)>,
    /// Why each replica whose engine did not start serves nothing.
    pub(super) failed: Vec<String>,
}

/// State of the single update currently in flight.
/// The retention of the weights of epochs no replica serves ([`Input::Retain`]).
#[derive(Clone, Debug)]
pub(super) struct Retention {
    pub(super) epochs: Vec<u64>,
    pub(super) hosts: Vec<String>,
    /// The stops in flight, each by its ticket and the launch it stops.
    pub(super) stopping: Vec<(Ticket, u64)>,
    /// Why an engine of the epochs was not proven ended, for each that was not.
    pub(super) unproven: Vec<String>,
    /// Whether the hosts were asked to keep the weights.
    pub(super) began: bool,
    /// The retentions in flight, by ticket.
    pub(super) keeping: Vec<Ticket>,
    /// Why a host did not keep the weights, for each that did not.
    pub(super) failed: Vec<String>,
}

/// The replicas' swap of a [`UpdateForm::Program`] update to the target's program.
#[derive(Clone, Debug)]
pub(super) struct ProgramSwap {
    /// Each replica, by the host and launch of the engine holding its world's first rank; the
    /// first builds the modules.
    pub(super) replicas: Vec<(String, u64)>,
    /// The replicas whose engine executes the target's program, by index into `replicas`.
    pub(super) swapped: Vec<usize>,
    /// Whether the serving epochs' records state the target's program, kept previous.
    pub(super) switched: bool,
    /// The parked standbys, each by the host and launch of its world's first rank, which install
    /// the target's program once the update committed.
    pub(super) standbys: Vec<(String, u64)>,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveUpdate {
    pub(super) number: u64,
    pub(super) digest: String,
    pub(super) serving_epoch: u64,
    pub(super) group: String,
    pub(super) target_modules: String,
    pub(super) has_package_source: bool,
    pub(super) stage: Stage,
    pub(super) form: ActiveForm,
    pub(super) nodes: Vec<Node>,
    pub(super) acknowledged: Vec<usize>,
    pub(super) back: bool,
    pub(super) failure: Option<Failure>,
    pub(super) commit_asked: bool,
    pub(super) rollback_asked: Option<Failure>,
    pub(super) trial_ns: u64,
    pub(super) switch_began_ns: Option<u64>,
    pub(super) switched_in_ns: Option<u64>,
    pub(super) trial_began_ns: Option<u64>,
    pub(super) uncompared: Vec<String>,
    pub(super) claim_failed: Option<String>,
    /// The engines the update could not return to serving, by launch, each with why.
    pub(super) unserved: Vec<(u64, String)>,
    /// The storage the update left held for want of a proven end of its engines.
    pub(super) storage_kept: Vec<String>,
    /// The hosts that did not publish the committed epoch, each with why.
    pub(super) publish_failed: Vec<String>,
    /// The swap of a [`UpdateForm::Program`] update, until its first replica declines it.
    pub(super) program: Option<ProgramSwap>,
}

#[derive(Clone, Debug)]
pub(super) struct ClaimStep {
    pub(super) host: String,
    pub(super) epoch: u64,
    pub(super) scopes: Vec<Scope>,
    pub(super) retire: Vec<u64>,
    pub(super) release: Vec<Scope>,
    pub(super) stop_on_error: bool,
    pub(super) batch: usize,
}

#[derive(Clone, Debug)]
pub(super) enum ClaimFinish {
    Prepare {
        retire: Vec<u64>,
        serving: Vec<Node>,
        hosts: Vec<String>,
        now_ns: u64,
    },
    Abandon {
        epoch: u64,
        hosts: Vec<String>,
        now_ns: u64,
        /// Whether the target epoch was claimed: an unclaimed one has no claim to retire it now,
        /// and its storage is retired by the next epoch update's first claim instead.
        claimed: bool,
    },
    Commit {
        released_hosts: Vec<String>,
        targets: Vec<Node>,
        now_ns: u64,
    },
    Rollback {
        released_hosts: Vec<String>,
        now_ns: u64,
    },
}

/// Pending multi-step sequence of effects, each awaiting the [`Done`] of the one in flight.
#[derive(Clone, Debug)]
pub(super) enum Continuation {
    CopySources {
        hosts: Vec<String>,
        next_index: usize,
        now_ns: u64,
        /// The copy in flight.
        ticket: Ticket,
    },
    SpawnTargets {
        next_index: usize,
        launches: Vec<TargetLaunch>,
        now_ns: u64,
        /// The spawn in flight.
        ticket: Ticket,
    },
    ClaimSeq {
        steps: Vec<ClaimStep>,
        cursor: usize,
        first_error: Option<String>,
        finish: ClaimFinish,
        /// The claim in flight; none while the sequence awaits its stops.
        ticket: Option<Ticket>,
        /// The launches stopped ahead of the sequence, whose storage it reclaims.
        stopped: Vec<u64>,
        /// The stopped launches whose end is not resolved yet: the sequence starts once each was
        /// proven ended or its stop ended without proof.
        awaiting: Vec<u64>,
    },
    /// The [`Program`] effects in flight, each by its ticket, its replica's index into
    /// [`ProgramSwap::replicas`], and whether it restores the serving program.
    Programs {
        pending: Vec<(Ticket, usize, bool)>,
    },
    /// The [`Restart`] effects of a recovery in flight, each by its ticket and its replica.
    Restarts {
        pending: Vec<(Ticket, u64)>,
    },
    /// The [`Publish`] effects of a committed recovery in flight, by ticket.
    Publications {
        pending: Vec<Ticket>,
    },
}

/// The updater's phase machine: every state of the update in flight and the deployment's
/// epochs, and the outputs one input gives, which [`Updater::take`] hands on.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug)]
pub struct Phases {
    pub(super) records: Vec<(u64, EpochRecord)>,
    pub(super) active: Option<ActiveUpdate>,
    pub(super) continuation: Option<Continuation>,
    pub(super) trial_observing: bool,
    pub(super) unavailable: Vec<(String, UnavailableMark)>,
    pub(super) retire: Vec<u64>,
    pub(super) ended: Vec<(u64, Stage)>,
    /// The outputs the input being taken gave, which `take` moves to the updater's queue.
    pub(super) outputs: FifoQueue<Output>,
    /// The identities of the effects asked for whose end has not been taken.
    pub(super) asked: Vec<Ticket>,
    /// The identity the next effect asked for takes.
    pub(super) next_ticket: Ticket,
    /// The retention of the weights of epochs no replica serves, while one is in flight.
    pub(super) retention: Option<Retention>,
}

/// Pure, deterministic updater state machine: its phase machine, and the outputs it gave that
/// the backend has not taken yet.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug)]
pub struct Updater {
    pub(super) phases: Phases,
    pub(super) outputs: FifoQueue<Output>,
    /// The responses taken that answered nothing the updater asked for.
    pub(super) refused: u64,
}

impl Default for Updater {
    fn default() -> Self {
        Self::new()
    }
}


} // verus!

// =============================================================================
// The effects' reading accessors and the responses made by consuming them
// =============================================================================

impl Done {
    fn of(ticket: Ticket, effect: Effect, outcome: Outcome, now_ns: u64) -> Input {
        Input::Done {
            done: Self {
                ticket,
                effect,
                outcome,
            },
            now_ns,
        }
    }

    /// The effect this reports the end of.
    pub fn effect(&self) -> &Effect {
        &self.effect
    }

    /// How the effect ended.
    pub fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    /// A response rebuilt from a recorded trace, which only verification builds replay.
    #[cfg(any(test, feature = "verification"))]
    pub fn replayed(ticket: Ticket, effect: Effect, outcome: Outcome) -> Self {
        Self {
            ticket,
            effect,
            outcome,
        }
    }
}

/// Effects rebuilt from a recorded trace, which only verification builds replay against the
/// backend that carries them out.
#[cfg(any(test, feature = "verification"))]
pub mod replayed {
    use super::{Claim, Command, EngineCommand, Scope, Spawn, Stop, Ticket};

    pub fn spawn(
        ticket: Ticket,
        index: usize,
        host: &str,
        group: &str,
        rank: u32,
        launch: u64,
    ) -> Spawn {
        Spawn {
            ticket,
            index,
            host: host.to_owned(),
            group: group.to_owned(),
            rank,
            launch,
        }
    }

    pub fn command(host: &str, launch: u64, command: EngineCommand) -> Command {
        Command {
            host: host.to_owned(),
            launch,
            command,
        }
    }

    pub fn stop(ticket: Ticket, group: &str, launch: u64) -> Stop {
        Stop {
            ticket,
            group: group.to_owned(),
            launch,
        }
    }

    pub fn claim(
        ticket: Ticket,
        host: &str,
        epoch: u64,
        scopes: Vec<Scope>,
        retire: Vec<u64>,
        release: Vec<Scope>,
    ) -> Claim {
        Claim {
            ticket,
            host: host.to_owned(),
            epoch,
            scopes,
            retire,
            release,
        }
    }
}

impl CopySource {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The node holds the source, as of `now_ns`.
    pub fn copied(self, now_ns: u64) -> Input {
        Done::of(
            self.ticket,
            Effect::CopySource { host: self.host },
            Outcome::Done,
            now_ns,
        )
    }

    /// The node holds no copy, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let outcome = Outcome::Failed(reason);
        Done::of(
            self.ticket,
            Effect::CopySource { host: self.host },
            outcome,
            now_ns,
        )
    }
}

impl Spawn {
    /// The index of the target launch in the update's plan.
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn group(&self) -> &str {
        &self.group
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Spawn {
            index: self.index,
            host: self.host,
            launch: self.launch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node started the engine.
    pub fn started(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The node refused the spawn for `reason` and started nothing.
    pub fn refused(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }

    /// Whether the node started the engine is unknown, for `reason`.
    pub fn lost(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Unknown(reason), now_ns)
    }
}

impl Command {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    pub fn command(&self) -> &EngineCommand {
        &self.command
    }

    /// The command did not reach the engine, for `reason`.
    pub fn undelivered(self, reason: String, now_ns: u64) -> Input {
        // A generation command names its update, which its end names in turn: the updater takes
        // the loss of an earlier update's command, which ended, as nothing to the update in
        // flight.
        let update = match self.command {
            EngineCommand::Prepare { update, .. }
            | EngineCommand::Switch { update, .. }
            | EngineCommand::Commit { update }
            | EngineCommand::Rollback { update, .. } => Some(update),
            EngineCommand::Promote { .. }
            | EngineCommand::Drain { .. }
            | EngineCommand::Grow { .. }
            | EngineCommand::Room { .. } => None,
        };
        let effect = Effect::Command {
            host: self.host,
            launch: self.launch,
            update,
        };
        // A command's delivery is not awaited, so it carries no ticket the updater tracks: the
        // updater checks it against the engines of its update instead.
        Done::of(0, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Stop {
    pub fn group(&self) -> &str {
        &self.group
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// The process's node reaped it: nothing of it runs.
    pub fn exited(self, now_ns: u64) -> Input {
        Done::of(
            self.ticket,
            Effect::Stop {
                launch: self.launch,
            },
            Outcome::Done,
            now_ns,
        )
    }

    /// The process was not proven ended, for `reason`: no node reaped it in time, or its node
    /// was lost.
    pub fn unknown(self, reason: String, now_ns: u64) -> Input {
        let outcome = Outcome::Unknown(reason);
        Done::of(
            self.ticket,
            Effect::Stop {
                launch: self.launch,
            },
            outcome,
            now_ns,
        )
    }
}

impl Claim {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn scopes(&self) -> &[Scope] {
        &self.scopes
    }

    pub fn retire(&self) -> &[u64] {
        &self.retire
    }

    pub fn release(&self) -> &[Scope] {
        &self.release
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Claim {
            host: self.host,
            epoch: self.epoch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node holds the claim.
    pub fn claimed(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The node refused the claim for `reason`, or whether it holds it is unknown.
    pub fn refused(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl Publish {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Publish {
            host: self.host,
            epoch: self.epoch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node published the epoch.
    pub fn published(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The node did not publish it, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl KeepWeights {
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn to_host(&self) -> bool {
        self.to_host
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::KeepWeights {
            host: self.host,
            epoch: self.epoch,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The node kept the weights, moving `moved_bytes` to host storage; `refused` says why it
    /// kept them on the GPUs instead, when it did.
    pub fn kept(self, moved_bytes: u64, refused: String, now_ns: u64) -> Input {
        self.done(
            Outcome::Kept {
                moved_bytes,
                refused,
            },
            now_ns,
        )
    }

    /// The node did not keep them, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl Relaunch {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The launch of the previous epoch's engine to start again.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// The launch of the scheduler node of the engine's world.
    pub fn head(&self) -> u64 {
        self.head
    }

    /// The engine started again at launch `launch`. Every start is a new process of a new launch
    /// generation, so a start stated at the launch this relaunch replaces is no start: it ends
    /// the relaunch as failed, and the replica serves nothing.
    pub fn started(self, launch: u64, now_ns: u64) -> Input {
        let effect = Effect::Relaunch {
            launch: self.launch,
        };
        let outcome = if launch == self.launch {
            Outcome::Failed(fmt_restated_launch(launch))
        } else {
            Outcome::Started(launch)
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The engine did not start again, for `reason`: its replica serves nothing.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let effect = Effect::Relaunch {
            launch: self.launch,
        };
        Done::of(self.ticket, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Revoke {
    /// The launch of the target engine to revoke.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// The target epoch the engine serves.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn ticket(&self) -> Ticket {
        self.ticket
    }

    /// The engine was revoked: no replica routes to its epoch, its requests ended and its
    /// storage's leases were revoked.
    pub fn revoked(self, now_ns: u64) -> Input {
        let effect = Effect::Revoke {
            launch: self.launch,
        };
        Done::of(self.ticket, effect, Outcome::Done, now_ns)
    }

    /// The engine was not revoked, for `reason`: it is still awaited.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let effect = Effect::Revoke {
            launch: self.launch,
        };
        Done::of(self.ticket, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Restart {
    /// The ordinal of the replica whose engine starts again.
    pub fn replica(&self) -> u64 {
        self.replica
    }

    /// The host of the engine holding the replica's first rank.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The epoch the engine starts at.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The replica's engine started at launch `launch` and serves the epoch.
    pub fn started(self, launch: u64, now_ns: u64) -> Input {
        let effect = Effect::Restart {
            replica: self.replica,
        };
        Done::of(self.ticket, effect, Outcome::Started(launch), now_ns)
    }

    /// The replica's engine did not start, for `reason`: the replica serves nothing.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        let effect = Effect::Restart {
            replica: self.replica,
        };
        Done::of(self.ticket, effect, Outcome::Failed(reason), now_ns)
    }
}

impl Program {
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The launch of the engine holding the replica's first rank.
    pub fn launch(&self) -> u64 {
        self.launch
    }

    /// Whether the engine builds the target's modules, which every other replica then installs.
    pub fn builds(&self) -> bool {
        self.build
    }

    /// Whether the engine executes the serving program again.
    pub fn restores(&self) -> bool {
        self.restore
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Program {
            launch: self.launch,
            restore: self.restore,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The engine executes the program from its next step.
    pub fn swapped(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The engine found the program's modules computing otherwise on the devices than the ones
    /// it executes: a generation's change, which it did not take.
    pub fn declined(self, now_ns: u64) -> Input {
        self.done(Outcome::Declined, now_ns)
    }

    /// The engine did not take the program, or whether it did is unknown, for `reason`.
    pub fn failed(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

impl Room {
    pub fn update(&self) -> u64 {
        self.update
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn launch(&self) -> u64 {
        self.launch
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn devices(&self) -> &[([u8; 16], u64)] {
        &self.devices
    }

    fn done(self, outcome: Outcome, now_ns: u64) -> Input {
        let effect = Effect::Room {
            update: self.update,
            host: self.host,
            launch: self.launch,
            id: self.id,
        };
        Done::of(self.ticket, effect, outcome, now_ns)
    }

    /// The serving engines made the room.
    pub fn made(self, now_ns: u64) -> Input {
        self.done(Outcome::Done, now_ns)
    }

    /// The serving engines could not make the room, for `reason`.
    pub fn refused(self, reason: String, now_ns: u64) -> Input {
        self.done(Outcome::Failed(reason), now_ns)
    }
}

// =============================================================================
/// Why a relaunch stated started at the launch it replaces is no start.
fn fmt_restated_launch(launch: u64) -> String {
    format!(
        "the start was stated at launch generation {launch}, the one it replaces: no engine started"
    )
}

// Public projection helpers & daemon adapter types (outside `verus!`)
// =============================================================================

impl Failure {
    /// Creates a new failure value carrying a caller-supplied sub-kind `tag`.
    pub fn with_tag(kind: FailureKind, reason: String, tag: impl Into<String>) -> Self {
        Self {
            kind,
            reason,
            tag: Some(tag.into()),
        }
    }
}

// The identities effects and their ends carry, read by the backends that record them (the
// convergence trace states each effect and each end by its ticket).

impl Done {
    /// The identity of the effect this reports the end of: 0 for a command's undelivery, which
    /// carries none.
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl CopySource {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Spawn {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Stop {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Claim {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Publish {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl KeepWeights {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Relaunch {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Restart {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Program {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Room {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

/// Complete convergence-model view of the active update (`Updater.tla` record `u`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveModel {
    pub number: u64,
    pub is_epoch: bool,
    pub digest: String,
    pub serving_epoch: u64,
    pub stage: Stage,
    pub back: bool,
    pub failed: bool,
    pub commit_asked: bool,
    pub rollback_asked: bool,
    pub trial_began: bool,
    pub switch_began: bool,
    pub nodes: Vec<Node>,
    pub acknowledged: BTreeSet<usize>,
    pub target_modules: String,
    /// Whether the update copies the deployment package's source to its engines' hosts before
    /// they prepare (`u.source`).
    pub has_package_source: bool,
    pub epoch: Option<ActiveEpochModel>,
    pub recovery: Option<ActiveRecoveryModel>,
    /// The swap of a program update, while its first replica has not declined it.
    pub program: Option<ProgramModel>,
}

/// The swap of a [`UpdateForm::Program`] update (`u.program`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramModel {
    /// Each replica, by the host and launch of the engine holding its world's first rank.
    pub replicas: Vec<(String, u64)>,
    /// The replicas executing the target's program, by index into `replicas`, in the order they
    /// took it.
    pub swapped: Vec<usize>,
    pub switched: bool,
    pub standbys: Vec<(String, u64)>,
}

/// One claim of a claim sequence (`cont.steps[i]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimStepModel {
    pub host: String,
    pub epoch: u64,
    pub scopes: Vec<Scope>,
    pub retire: Vec<u64>,
    pub release: Vec<Scope>,
    pub batch: usize,
}

/// What ends a claim sequence (`cont.finish`): its kind (`prepare`, `abandon`, `commit` or
/// `rollback`) and the fields that kind states, the others empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinishModel {
    pub kind: &'static str,
    pub retire: Vec<u64>,
    /// The serving engines and bystanders of a preparation, the targets of a commit.
    pub engines: Vec<Node>,
    /// The hosts the end grows engines on.
    pub hosts: Vec<String>,
    pub epoch: u64,
    pub claimed: bool,
}

/// One effect in flight of a continuation that awaits several (`cont.pending[i]`): a program's
/// replica index and whether it restores, or a restart's replica.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingModel {
    pub ticket: Ticket,
    pub index: usize,
    pub restore: bool,
    pub replica: u64,
}

/// The continuation of the update in flight (`Updater.tla` `cont`), one shape whatever its
/// kind: `copies`, `spawns`, `claims`, `programs`, `restarts` or `publications`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuationModel {
    pub kind: &'static str,
    /// The effect in flight of a sequence that awaits one at a time; 0 while a claim sequence
    /// awaits its stops.
    pub ticket: Ticket,
    /// The copies' next host, or the spawn in flight, by index into its sequence.
    pub next: usize,
    pub hosts: Vec<String>,
    pub steps: Vec<ClaimStepModel>,
    /// The claim in flight, by index into `steps`.
    pub cursor: usize,
    pub err: bool,
    pub finish: FinishModel,
    pub stopped: Vec<u64>,
    pub awaiting: Vec<u64>,
    pub pending: Vec<PendingModel>,
}

/// The retention in flight (`Updater.tla` `retention`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetentionModel {
    pub epochs: Vec<u64>,
    pub hosts: Vec<String>,
    /// The stops in flight, each by its ticket and the launch it stops.
    pub stopping: Vec<(Ticket, u64)>,
    pub unproven: bool,
    pub began: bool,
    pub keeping: Vec<Ticket>,
    pub failed: bool,
}

/// Recovery-specific fields of [`ActiveModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveRecoveryModel {
    pub epoch: u64,
    pub replicas: Vec<(u64, String)>,
    pub hosts: Vec<String>,
    pub started: Vec<(u64, u64)>,
    pub failed: Vec<String>,
}

/// Epoch-specific fields of [`ActiveModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveEpochModel {
    pub target_epoch: u64,
    pub modules: String,
    pub launches: Vec<TargetLaunch>,
    pub targets: Vec<Node>,
    pub build: Option<String>,
    pub parked: BTreeSet<usize>,
    pub serving: BTreeSet<usize>,
    pub draining: bool,
    pub drained: BTreeSet<usize>,
    pub targets_draining: bool,
    pub target_left: BTreeSet<usize>,
    pub previous_stopped: bool,
    pub previous_exited: BTreeSet<usize>,
    pub weights_kept: BTreeSet<usize>,
    pub relaunch_due: BTreeSet<usize>,
    pub claimed: bool,
    pub share: u32,
    /// The targets lost on trial and not replaced yet, by index.
    pub lost: BTreeSet<usize>,
    /// The targets lost on trial whose start in their place is in flight, by index.
    pub relaunching: BTreeSet<usize>,
    pub keeps: KeepPrevious,
    pub recompute: bool,
    pub complete: bool,
    pub relaunch: bool,
    pub target_layouts: Vec<String>,
    pub retire: Vec<u64>,
    pub bystanders: Vec<Node>,
    /// The launches of the targets proven ended.
    pub targets_exited: Vec<u64>,
}

/// The indices of the targets whose launch is among `launches`.
fn indices_of(targets: &[Node], launches: &[u64]) -> BTreeSet<usize> {
    targets
        .iter()
        .enumerate()
        .filter(|(_, target)| launches.contains(&target.launch))
        .map(|(index, _)| index)
        .collect()
}

/// The model's index (1-based) of a machine index (0-based).
fn model_index(index: usize) -> usize {
    index.saturating_add(1)
}

fn finish_model(finish: &ClaimFinish) -> FinishModel {
    let empty = FinishModel {
        kind: "none",
        retire: Vec::new(),
        engines: Vec::new(),
        hosts: Vec::new(),
        epoch: 0,
        claimed: false,
    };
    match finish {
        ClaimFinish::Prepare {
            retire,
            serving,
            hosts,
            ..
        } => FinishModel {
            kind: "prepare",
            retire: retire.clone(),
            engines: serving.clone(),
            hosts: hosts.clone(),
            ..empty
        },
        ClaimFinish::Abandon {
            epoch,
            hosts,
            claimed,
            ..
        } => FinishModel {
            kind: "abandon",
            hosts: hosts.clone(),
            epoch: *epoch,
            claimed: *claimed,
            ..empty
        },
        ClaimFinish::Commit {
            released_hosts,
            targets,
            ..
        } => FinishModel {
            kind: "commit",
            engines: targets.clone(),
            hosts: released_hosts.clone(),
            ..empty
        },
        ClaimFinish::Rollback { released_hosts, .. } => FinishModel {
            kind: "rollback",
            hosts: released_hosts.clone(),
            ..empty
        },
    }
}

impl Updater {
    /// Returns all recorded epochs by number.
    pub fn epochs(&self) -> BTreeMap<u64, EpochRecord> {
        self.phases.records.iter().cloned().collect()
    }

    /// Every unavailable target mark.
    pub fn unavailable_marks(&self) -> BTreeMap<String, UnavailableMark> {
        self.phases.unavailable.iter().cloned().collect()
    }

    /// Complete convergence-model view of the active update (`Updater.tla` `u`).
    pub fn active_model(&self) -> Option<ActiveModel> {
        let u = self.phases.active.as_ref()?;
        let recovery = match &u.form {
            ActiveForm::Recovery(r) => Some(ActiveRecoveryModel {
                epoch: r.epoch,
                replicas: r.replicas.clone(),
                hosts: r.hosts.clone(),
                started: r.started.clone(),
                failed: r.failed.clone(),
            }),
            _ => None,
        };
        let epoch = match &u.form {
            ActiveForm::Generation | ActiveForm::Recovery(_) => None,
            ActiveForm::Epoch(t) => Some(ActiveEpochModel {
                target_epoch: t.plan.epoch,
                modules: t.plan.modules.clone(),
                launches: t.plan.launches.clone(),
                targets: t.targets.clone(),
                build: t.build.clone(),
                parked: t.parked.iter().copied().collect(),
                serving: t.serving.iter().copied().collect(),
                draining: t.draining,
                drained: t.drained.iter().copied().collect(),
                targets_draining: t.targets_draining,
                target_left: t.target_left.iter().copied().collect(),
                previous_stopped: t.previous_stopped,
                previous_exited: t.previous_exited.iter().copied().collect(),
                weights_kept: t.weights_kept.iter().copied().collect(),
                relaunch_due: t.relaunch_due.iter().copied().collect(),
                claimed: t.claimed,
                share: t.plan.share,
                lost: indices_of(&t.targets, &t.lost),
                relaunching: indices_of(&t.targets, &t.relaunching),
                keeps: t.plan.keeps,
                recompute: t.plan.recompute,
                complete: t.plan.complete,
                relaunch: t.plan.relaunch,
                target_layouts: t.plan.target_layouts.clone(),
                retire: t.retire.clone(),
                bystanders: t.plan.bystanders.clone(),
                targets_exited: t.targets_exited.clone(),
            }),
        };
        let program = u.program.as_ref().map(|swap| ProgramModel {
            replicas: swap.replicas.clone(),
            swapped: swap.swapped.iter().copied().map(model_index).collect(),
            switched: swap.switched,
            standbys: swap.standbys.clone(),
        });
        Some(ActiveModel {
            number: u.number,
            is_epoch: epoch.is_some(),
            digest: u.digest.clone(),
            serving_epoch: u.serving_epoch,
            stage: u.stage,
            back: u.back,
            failed: u.failure.is_some(),
            commit_asked: u.commit_asked,
            rollback_asked: u.rollback_asked.is_some(),
            trial_began: u.trial_began_ns.is_some(),
            switch_began: u.switch_began_ns.is_some(),
            nodes: u.nodes.clone(),
            acknowledged: u.acknowledged.iter().copied().collect(),
            target_modules: u.target_modules.clone(),
            has_package_source: u.has_package_source,
            epoch,
            recovery,
            program,
        })
    }

    /// The identities of the effects whose end the updater awaits, ascending (`asked`).
    pub fn asked(&self) -> Vec<Ticket> {
        let mut asked = self.phases.asked.clone();
        asked.sort_unstable();
        asked
    }

    /// The identity the next effect asked for takes (`ticket`).
    pub fn next_ticket(&self) -> Ticket {
        self.phases.next_ticket
    }

    /// The continuation of the update in flight (`cont`), with the model's 1-based indices.
    pub fn continuation_model(&self) -> Option<ContinuationModel> {
        let empty = ContinuationModel {
            kind: "none",
            ticket: 0,
            next: 0,
            hosts: Vec::new(),
            steps: Vec::new(),
            cursor: 0,
            err: false,
            finish: FinishModel {
                kind: "none",
                retire: Vec::new(),
                engines: Vec::new(),
                hosts: Vec::new(),
                epoch: 0,
                claimed: false,
            },
            stopped: Vec::new(),
            awaiting: Vec::new(),
            pending: Vec::new(),
        };
        let pending = |ticket: Ticket, index: usize, restore: bool, replica: u64| PendingModel {
            ticket,
            index,
            restore,
            replica,
        };
        let model = match self.phases.continuation.as_ref()? {
            Continuation::CopySources {
                hosts,
                next_index,
                ticket,
                ..
            } => ContinuationModel {
                kind: "copies",
                ticket: *ticket,
                next: model_index(*next_index),
                hosts: hosts.clone(),
                ..empty
            },
            Continuation::SpawnTargets {
                next_index, ticket, ..
            } => ContinuationModel {
                kind: "spawns",
                ticket: *ticket,
                next: model_index(*next_index),
                ..empty
            },
            Continuation::ClaimSeq {
                steps,
                cursor,
                first_error,
                finish,
                ticket,
                stopped,
                awaiting,
            } => ContinuationModel {
                kind: "claims",
                ticket: ticket.unwrap_or(0),
                steps: steps
                    .iter()
                    .map(|step| ClaimStepModel {
                        host: step.host.clone(),
                        epoch: step.epoch,
                        scopes: step.scopes.clone(),
                        retire: step.retire.clone(),
                        release: step.release.clone(),
                        batch: step.batch,
                    })
                    .collect(),
                cursor: model_index(*cursor),
                err: first_error.is_some(),
                finish: finish_model(finish),
                stopped: stopped.clone(),
                awaiting: awaiting.clone(),
                ..empty
            },
            Continuation::Programs { pending: effects } => ContinuationModel {
                kind: "programs",
                pending: effects
                    .iter()
                    .map(|(ticket, index, restore)| pending(*ticket, model_index(*index), *restore, 0))
                    .collect(),
                ..empty
            },
            Continuation::Restarts { pending: effects } => ContinuationModel {
                kind: "restarts",
                pending: effects
                    .iter()
                    .map(|(ticket, replica)| pending(*ticket, 0, false, *replica))
                    .collect(),
                ..empty
            },
            Continuation::Publications { pending: effects } => ContinuationModel {
                kind: "publications",
                pending: effects
                    .iter()
                    .map(|ticket| pending(*ticket, 0, false, 0))
                    .collect(),
                ..empty
            },
        };
        Some(model)
    }

    /// The retention in flight (`retention`).
    pub fn retention_model(&self) -> Option<RetentionModel> {
        let retention = self.phases.retention.as_ref()?;
        Some(RetentionModel {
            epochs: retention.epochs.clone(),
            hosts: retention.hosts.clone(),
            stopping: retention.stopping.clone(),
            unproven: !retention.unproven.is_empty(),
            began: retention.began,
            keeping: retention.keeping.clone(),
            failed: !retention.failed.is_empty(),
        })
    }
}


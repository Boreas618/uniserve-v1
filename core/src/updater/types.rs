//! Public vocabulary, internal concrete state types and convergence-model views of [`Updater`].

use std::collections::BTreeMap;
use std::fmt;

use vstd::prelude::*;

use crate::collections::FifoQueue;

verus! {

/// Where an update stands in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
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
    /// A target computed a wrong value (non-finite logits, a device fault, corrupt weights): no
    /// replica may go on serving a target of the update.
    Incorrect,
    Threshold,
    Decision,
}

impl FailureKind {
    /// Spec version of [`FailureKind::is_untrusted`].
    pub open spec fn spec_untrusted(self) -> bool {
        match self {
            FailureKind::Fault
            | FailureKind::Incorrect
            | FailureKind::RolledBack
            | FailureKind::ProcessExit => true,
            FailureKind::PrepareFailed
            | FailureKind::SpawnFailed
            | FailureKind::ClaimFailed
            | FailureKind::BuildMismatch
            | FailureKind::StaleModules
            | FailureKind::Threshold
            | FailureKind::Decision => false,
        }
    }

    /// Whether a rollback caused by this failure kind treats the trial's outputs as untrusted:
    /// in-place rollbacks preempt and resume running requests from pre-trial trusted blocks, and
    /// epoch rollbacks neither lend target cache nor expect the previous epoch to import it.
    pub const fn is_untrusted(self) -> (res: bool)
        ensures
            res == self.spec_untrusted(),
    {
        match self {
            Self::Fault | Self::Incorrect | Self::RolledBack | Self::ProcessExit => true,
            Self::PrepareFailed
            | Self::SpawnFailed
            | Self::ClaimFailed
            | Self::BuildMismatch
            | Self::StaleModules
            | Self::Threshold
            | Self::Decision => false,
        }
    }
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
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

/// Plan of an epoch update beside the serving engines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochPlan {
    pub epoch: u64,
    pub modules: String,
    pub launches: Vec<Node>,
    pub recompute: bool,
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
pub struct UpdateConfig {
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
/// of another (including untagged `update == 0` reports).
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
    /// The drain of an engine failed (for example, because its target has no room for migrated
    /// cache) and the engine could not park. `epoch == 0` matches any active draining epoch
    /// (e.g. a `FaultKind::Drain` report carrying no epoch tag).
    DrainFailed {
        epoch: u64,
        reason: String,
    },
    Shrunk {
        host: String,
    },
    /// The engine finished releasing what a committed generation update kept (`update == 0`
    /// matches any releasing commit).
    Committed {
        update: u64,
    },
    Fault(Failure),
    /// The daemon's own account of a rolled-back epoch update's target, which the engine does
    /// not report: no request the daemon routed to it is in flight there any more, and every
    /// request that left it either ended or generates on the engine that serves next. The target
    /// is then of no use to any request, so the rollback stops it as it stops a target that
    /// reported `Drained`, without waiting for the target's own drain, which may wait on what
    /// only the target's end releases.
    HandedBack,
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
        /// Whether the trial's outputs may be untrusted: when set, the engine preempts and resumes
        /// running requests from pre-trial trusted blocks even if numerics are unchanged.
        untrusted: bool,
    },
    Promote {
        recompute: bool,
        grow: bool,
    },
    /// The engine stops at its next step boundary: it admits nothing more, and the requests it
    /// runs end as migratable once their steps in flight landed, or, with `complete`, run to
    /// their end.
    Drain {
        epoch: u64,
        shrink: bool,
        /// The update keeps the state of the requests in flight (no `recompute`): a running
        /// request is not evicted but lends its committed positions, which its continuation
        /// finds by key where the replica that serves next shares the regions and imports past
        /// that where it does not.
        lend: bool,
        complete: bool,
    },
    /// The engine grows into what an update's release freed; `update` names that update.
    Grow {
        update: u64,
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
/// release the rest of the epoch's exclusive storage there. Only [`Updater`] constructs one; its
/// result is [`KeepWeights::kept`] or [`KeepWeights::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct KeepWeights {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) epoch: u64,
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

/// Hold or release the colocated sanitizer on the serving engine of launch `launch` on `host`.
///
/// An epoch update holds every moved serving world's sanitizer (`held: true`) before spawning any
/// target engine, and releases each surviving held sanitizer (`held: false`) on abandon or
/// rollback. Only [`Updater`] constructs one; its result is [`HoldSanitizer::done`] or
/// [`HoldSanitizer::failed`].
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
#[must_use = "an effect of the updater is carried out and its end reported by consuming it"]
pub struct HoldSanitizer {
    pub(super) ticket: Ticket,
    pub(super) host: String,
    pub(super) launch: u64,
    pub(super) held: bool,
}
/// The effect a [`Done`] reports the end of, as the output it consumed named it.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum Effect {
    CopySource { host: String },
    Spawn { index: usize, host: String, launch: u64 },
    /// A command that did not reach its engine; `update` names the update of a generation
    /// command (prepare, switch, commit, rollback), `None` for a command of no update's
    /// generation (promote, drain, grow).
    Command { host: String, launch: u64, update: Option<u64> },
    Stop { launch: u64 },
    Claim { host: String, epoch: u64 },
    Publish { host: String, epoch: u64 },
    KeepWeights { host: String, epoch: u64 },
    Relaunch { launch: u64 },
    Revoke { launch: u64 },
    Program { launch: u64, restore: bool },
    Restart { replica: u64 },
    HoldSanitizer { launch: u64, held: bool },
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
    /// The previous engine a rollback asked to start again did not start, for `reason`, while
    /// the target engines of launches `targets`, which serve the same replica, still serve.
    FailedBeside { reason: String, targets: Vec<u64> },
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
    /// Take the epochs, unavailable marks and storage awaiting retirement the deployment carries
    /// over: the epoch its first launch serves, or what a daemon's previous image held. `retire`
    /// joins the epochs awaiting retirement ([`Updater::retiring`]), and `held` the storage held
    /// for engines not proven ended ([`Updater::held`]).
    Adopt {
        records: Vec<(u64, EpochRecord)>,
        unavailable: Vec<UnavailableMark>,
        retire: Vec<u64>,
        held: Vec<(u64, u64)>,
    },
    /// Start a new update (`UpdateConfig`) at monotonic time `now_ns`.
    Apply { spec: UpdateConfig, now_ns: u64 },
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
    /// Retire the epochs awaiting retirement ([`Updater::retiring`]) on the layout that serves
    /// now: `nodes` are the serving engines, each executing the epoch its replica serves, as an
    /// update's start states them, and `hosts` every host to claim on (those of `nodes` and
    /// those the epochs to retire ran on). Each serving epoch, ascending, is claimed on every
    /// host keeping the scopes it executes there, and every claim retires the epochs awaiting
    /// retirement; once the claims ended, the epochs are retired when none was refused. The
    /// backend states it once nothing is in flight: while an update, a retention or another
    /// retirement is, or when no epoch awaits retirement, it changes nothing. Its end is
    /// [`Output::Retired`].
    Retire { nodes: Vec<Node>, hosts: Vec<String> },
    /// The step options of the epoch update in flight change: how migrated requests continue,
    /// and the thousandths of new requests the targets take, which change until the previous
    /// epoch drains ([`EpochPlan::share`]). Any other update, and one that turned back or ended,
    /// is left as it is.
    Steer {
        recompute: bool,
        share: u32,
        now_ns: u64,
    },
}

/// The form of an update, as its snapshot and admin report name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum ChangeForm {
    /// New modules inside the serving engines.
    Generation,
    /// New host code of the modules alone, taken by the serving engines at their next step
    /// boundary without a new generation.
    Program,
    /// A new epoch beside the serving one.
    Epoch,
    /// Replicas whose engines are gone started again directly at a new epoch.
    Recovery,
}

/// Summary snapshot of the active update for operator status reports and model projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateSnapshot {
    pub number: u64,
    pub digest: String,
    pub serving_epoch: u64,
    pub target_epoch: u64,
    pub stage: Stage,
    pub form: ChangeForm,
    pub back: bool,
    pub failure: Option<Failure>,
    pub commit_asked: bool,
    pub switch_began_ns: Option<u64>,
    pub switched_in_ns: Option<u64>,
    pub trial_began_ns: Option<u64>,
    /// Whether trial observation had begun (`Input::BeginTrial`) for this update.
    pub trial_observed: bool,
    pub trial_ns: u64,
    pub uncompared: Vec<String>,
    pub claim_failed: Option<String>,
    pub generation: Option<u64>,
    pub serving_count: usize,
    pub target_launch_count: usize,
    pub shrink: bool,
    pub build: Option<String>,
    /// The engines the update could not return to serving, by launch, each with why: their
    /// replicas serve nothing. A recovery names the replicas whose start failed, by ordinal.
    pub unserved: Vec<(u64, String)>,
    /// The replicas a rollback left serving the target epoch, each by the launch of its previous
    /// engine, which did not start again, with why and which target engines serve it.
    pub on_target: Vec<(u64, String)>,
    /// The storage the update left held because the end of the engines that used it was not
    /// proven, each naming the epoch and why.
    pub storage_kept: Vec<String>,
    /// The hosts that did not publish the committed epoch, each with why.
    pub publish_failed: Vec<String>,
}

/// Every action [`Updater`] asks its backend to perform. Each effect on the deployment is a type
/// only the updater constructs ([`Spawn`], [`Command`], [`Stop`], [`Claim`], [`Publish`],
/// [`KeepWeights`], [`Relaunch`], [`CopySource`], [`Program`], [`Restart`]); the rest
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
    /// Notify that the targets of launches `targets`, of update `update` at epoch `epoch`, keep
    /// serving the replica whose previous engine of launch `previous` a rollback could not start
    /// again: the replica stays on the target epoch, the rollback neither drains nor stops them,
    /// and the epoch stays serving.
    TargetServes {
        update: u64,
        previous: u64,
        targets: Vec<u64>,
        epoch: u64,
    },
    Claim(Claim),
    Publish(Publish),
    KeepWeights(KeepWeights),
    Relaunch(Relaunch),
    Revoke(Revoke),
    Program(Program),
    Restart(Restart),
    HoldSanitizer(HoldSanitizer),
    /// Tell `host` that an abandoned or rolled-back epoch update `update` gave up its target
    /// `epochs`, emitted once per update per host so Storage Server returns the target's booking.
    GiveUpEpochs {
        update: u64,
        host: String,
        epochs: Vec<u64>,
    },
    /// Notify that update `update` entered `stage`.
    StageEntered { update: u64, stage: Stage },
    /// Notify that epoch `epoch`'s record changed to `record` (carrying the reported engine
    /// `build` when an epoch target announced one).
    EpochRecorded {
        epoch: u64,
        record: EpochRecord,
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
    /// Refuse [`Input::Apply`] because another update, or the claims of a retirement
    /// ([`Input::Retire`]), are in flight.
    RefusedInProgress,
    /// The retention [`Input::Retain`] asked for ended: the hosts kept the weights of `epochs`
    /// and released the rest of their storage (`kept`), or why they did not or did not all.
    Retained {
        epochs: Vec<u64>,
        kept: bool,
        reason: String,
    },
    /// Notify that `epochs` joined the epochs awaiting retirement outside an update's claims: the
    /// exits of their engines proved them ended, or a daemon's previous image left them awaiting
    /// it. The backend retires them by stating the serving layout ([`Input::Retire`]) once
    /// nothing is in flight.
    Retirable { epochs: Vec<u64> },
    /// The retirement [`Input::Retire`] began ended: the hosts retired `epochs` (`retired`), or
    /// why a claim was refused; refused, the epochs keep awaiting retirement.
    Retired {
        epochs: Vec<u64>,
        retired: bool,
        reason: String,
    },
}

// =============================================================================
// Read-only exposed state types (shared directly by trace/model projections)
// =============================================================================

/// Epoch-specific state of an active update.
#[derive(Clone, Debug)]
pub struct EpochUpdate {
    pub plan: EpochPlan,
    /// The epochs whose storage the update's claims retire: those earlier updates dropped once
    /// their engines were proven ended, and the target's when the update ends without it.
    pub retire: Vec<u64>,
    pub targets: Vec<Node>,
    pub build: Option<String>,
    pub generation: Option<u64>,
    pub parked: Vec<usize>,
    pub serving: Vec<usize>,
    pub draining: bool,
    pub drained: Vec<usize>,
    pub targets_draining: bool,
    pub target_left: Vec<usize>,
    pub previous_exited: Vec<usize>,
    pub relaunch_due: Vec<usize>,
    /// Indices into `nodes` of the serving worlds whose sanitizers were held for this epoch
    /// update (`Updater.tla` `sanHeld`), released on abandon or rollback if still alive.
    pub held_sanitizers: Vec<usize>,
    pub claimed: bool,
    /// The launches of the targets proven ended: their node reaped them, after a stop or as they
    /// exited by themselves.
    pub targets_exited: Vec<u64>,
    /// The launches of the targets lost on trial whose start in their place is in flight
    /// ([`Relaunch`]): a commit, and a rollback's end, wait for each.
    pub relaunching: Vec<u64>,
    /// The launches of the targets lost on trial that no started engine replaced yet: each is
    /// being started again while the trial goes on (`Updater.tla` `tlost`).
    pub lost: Vec<u64>,
    /// The launches of the targets that keep serving a replica whose previous engine a rollback
    /// could not start again (`Updater.tla` `tstaying`): the rollback neither drains nor stops
    /// them, and retires the target epoch only when none is left.
    pub staying: Vec<u64>,
    /// Whether [`Output::GiveUpEpochs`] has been emitted for this epoch update's targets.
    pub gave_up_targets: bool,
}

#[derive(Clone, Debug)]
pub enum ActiveForm {
    Generation,
    Epoch(Box<EpochUpdate>),
    Recovery(Box<Recovery>),
}

/// The state of a [`UpdateForm::Recovery`] update: the replicas it starts again at its epoch.
#[derive(Clone, Debug)]
pub struct Recovery {
    pub epoch: u64,
    /// Each replica to start again, by its ordinal and the host of its engine's first rank.
    pub replicas: Vec<(u64, String)>,
    /// The hosts that publish the epoch once a replica serves it.
    pub hosts: Vec<String>,
    /// The replicas whose engine started, each with the launch it started at.
    pub started: Vec<(u64, u64)>,
    /// Why each replica whose engine did not start serves nothing.
    pub failed: Vec<String>,
}

/// The retention of the weights of epochs no replica serves ([`Input::Retain`]).
#[derive(Clone, Debug)]
pub struct Retention {
    pub epochs: Vec<u64>,
    pub hosts: Vec<String>,
    /// The stops in flight, each by its ticket and the launch it stops.
    pub stopping: Vec<(Ticket, u64)>,
    /// Why an engine of the epochs was not proven ended, for each that was not.
    pub unproven: Vec<String>,
    /// Whether the hosts were asked to keep the weights.
    pub began: bool,
    /// The retentions in flight, by ticket.
    pub keeping: Vec<Ticket>,
    /// Why a host did not keep the weights, for each that did not.
    pub failed: Vec<String>,
}

/// The replicas' swap of a [`UpdateForm::Program`] update to the target's program.
#[derive(Clone, Debug)]
pub struct ProgramSwap {
    /// Each replica, by the host and launch of the engine holding its world's first rank; the
    /// first builds the modules.
    pub replicas: Vec<(String, u64)>,
    /// The replicas whose engine executes the target's program, by index into `replicas`.
    pub swapped: Vec<usize>,
    /// Whether the serving epochs' records state the target's program, kept previous.
    pub switched: bool,
    /// The parked standbys, each by the host and launch of its world's first rank, which install
    /// the target's program once the update committed.
    pub standbys: Vec<(String, u64)>,
}

/// State of the single update currently in flight.
#[derive(Clone, Debug)]
pub struct ActiveUpdate {
    pub number: u64,
    pub digest: String,
    pub serving_epoch: u64,
    pub group: String,
    pub target_modules: String,
    pub has_package_source: bool,
    pub stage: Stage,
    pub form: ActiveForm,
    pub nodes: Vec<Node>,
    pub acknowledged: Vec<usize>,
    pub back: bool,
    pub failure: Option<Failure>,
    pub commit_asked: bool,
    pub trial_ns: u64,
    pub switch_began_ns: Option<u64>,
    pub switched_in_ns: Option<u64>,
    pub trial_began_ns: Option<u64>,
    pub uncompared: Vec<String>,
    pub claim_failed: Option<String>,
    /// The engines the update could not return to serving, by launch, each with why.
    pub unserved: Vec<(u64, String)>,
    /// The replicas a rollback left on the target epoch, by the launch of their previous engine,
    /// each with why and which targets serve it.
    pub on_target: Vec<(u64, String)>,
    /// The storage the update left held for want of a proven end of its engines.
    pub storage_kept: Vec<String>,
    /// The hosts that did not publish the committed epoch, each with why.
    pub publish_failed: Vec<String>,
    /// The swap of a [`UpdateForm::Program`] update, until its first replica declines it.
    pub program: Option<ProgramSwap>,
}

#[derive(Clone, Debug)]
pub struct ClaimStep {
    pub host: String,
    pub epoch: u64,
    pub scopes: Vec<Scope>,
    pub retire: Vec<u64>,
    pub release: Vec<Scope>,
    pub batch: usize,
}

#[derive(Clone, Debug)]
pub enum ClaimFinish {
    Prepare {
        retire: Vec<u64>,
        serving: Vec<Node>,
        hosts: Vec<String>,
    },
    Abandon {
        epoch: u64,
        hosts: Vec<String>,
        /// Whether the target epoch was claimed: an unclaimed one has no claim to retire it now,
        /// and its epoch awaits retirement instead ([`Retirement`]).
        claimed: bool,
    },
    Commit {
        released_hosts: Vec<String>,
        targets: Vec<Node>,
    },
    Rollback {
        released_hosts: Vec<String>,
    },
}

/// Pending multi-step sequence of effects, each awaiting the [`Done`] of the one in flight.
#[derive(Clone, Debug)]
pub enum Continuation {
    CopySources {
        hosts: Vec<String>,
        next_index: usize,
        /// The copy in flight.
        ticket: Ticket,
    },
    /// The [`HoldSanitizer`] holds (`held: true`) in flight before an epoch update spawns its
    /// targets, each by its ticket and the head's index into `nodes`.
    HoldSanitizers {
        pending: Vec<(Ticket, usize)>,
    },
    SpawnTargets {
        next_index: usize,
        launches: Vec<Node>,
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

/// The claims of a retirement in flight ([`Input::Retire`]): one per host for each serving
/// epoch, ascending, every one retiring `epochs`, sent one at a time.
#[derive(Clone, Debug)]
pub struct RetireClaims {
    /// The epochs every claim retires: those awaiting retirement when it began.
    pub epochs: Vec<u64>,
    pub steps: Vec<ClaimStep>,
    /// The step whose claim is in flight.
    pub cursor: usize,
    /// The claim in flight.
    pub ticket: Ticket,
    /// Why the first claim refused was refused: the epochs then keep awaiting retirement.
    pub refused: Option<String>,
}

/// The storage of the epochs no update reclaims while it runs, and its retirement once nothing
/// is in flight (`Updater.tla` `retire`, `held` and `retirement`).
///
/// An update's claims retire no epoch an engine not proven ended may still use (a stop that ended
/// without proof, a node lost). Such an epoch's storage is held, one `(epoch, launch)` pair for
/// each of its engines whose end is not proven, past the update's end. The exit of the engine of
/// `launch`, which its node reaped, takes away every pair naming it, whatever update is in flight
/// or none; an epoch none of whose pairs is left awaits retirement ([`Output::Retirable`]), as
/// every epoch an update left unretired does. An epoch update's first claim retires the epochs
/// awaiting retirement when it starts; with no update in flight, the backend's statement of the
/// serving layout ([`Input::Retire`]) retires them by claims of their own.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
#[derive(Debug)]
pub struct Retirement {
    /// The epochs awaiting retirement, each once.
    pub(super) queued: Vec<u64>,
    /// Each `(epoch, launch)` whose storage stays held until the engine of `launch` is proven
    /// ended, each once.
    pub(super) held: Vec<(u64, u64)>,
    /// The claims of the retirement in flight, while one is.
    pub(super) claims: Option<RetireClaims>,
}

/// Pure, deterministic updater state machine: the deployment's recorded epochs, the single update
/// and retention in flight, awaited effect tickets, and pending outputs oldest first.
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Updater {
    pub(super) records: Vec<(u64, EpochRecord)>,
    pub(super) active: Option<ActiveUpdate>,
    pub(super) continuation: Option<Continuation>,
    pub(super) trial_observing: bool,
    pub(super) unavailable: Vec<(String, UnavailableMark)>,
    /// The storage awaiting retirement past the update that left it.
    pub(super) retire: Retirement,
    pub(super) ended: Vec<(u64, Stage)>,
    /// The outputs the updater gave that the backend has not taken yet, oldest first.
    pub(super) outputs: FifoQueue<Output>,
    /// The identities of the effects asked for whose end has not been taken.
    pub(super) asked: Vec<Ticket>,
    /// The identity the next effect asked for takes.
    pub(super) next_ticket: Ticket,
    /// The retention of the weights of epochs no replica serves, while one is in flight.
    pub(super) retention: Option<Retention>,
    /// Engines that received a committed generation update's `Commit` and have not yet reported
    /// `Committed`, exited, or failed command delivery: `(update_number, [(host, launch)])`.
    pub(super) releasing_commit: Option<(u64, Vec<(String, u64)>)>,
    /// The responses taken that answered nothing the updater asked for.
    pub(super) refused: u64,
    /// Ghost prefix of `outputs` present before the current `take` step began; every output
    /// appended after this prefix was emitted in the current step and is recorded in `asked`.
    pub(super) ghost_step_prefix: Ghost<Seq<Output>>,
}

impl Default for Updater {
    fn default() -> Self {
        Self::new()
    }
}


} // verus!

impl fmt::Display for Stage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Debug for Updater {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Updater")
            .field("records", &self.records)
            .field("active", &self.active)
            .field("continuation", &self.continuation)
            .field("trial_observing", &self.trial_observing)
            .field("unavailable", &self.unavailable)
            .field("retire", &self.retire.queued)
            .field("held", &self.retire.held)
            .field("retirement", &self.retire.claims)
            .field("ended", &self.ended)
            .field("outputs", &self.outputs)
            .field("asked", &self.asked)
            .field("next_ticket", &self.next_ticket)
            .field("retention", &self.retention)
            .field("releasing_commit", &self.releasing_commit)
            .field("refused", &self.refused)
            .finish()
    }
}

impl Updater {
    /// Returns all recorded epochs by number.
    pub fn epochs(&self) -> BTreeMap<u64, EpochRecord> {
        self.records.iter().cloned().collect()
    }

    /// Every unavailable target mark.
    pub fn unavailable_marks(&self) -> BTreeMap<String, UnavailableMark> {
        self.unavailable.iter().cloned().collect()
    }

    /// Read-only view of the active update in flight, if any.
    pub fn active(&self) -> Option<&ActiveUpdate> {
        self.active.as_ref()
    }

    /// The identities of the effects whose end the updater awaits, ascending (`asked`).
    pub fn asked(&self) -> Vec<Ticket> {
        let mut asked = self.asked.clone();
        asked.sort_unstable();
        asked
    }

    /// The identity the next effect asked for takes (`ticket`).
    pub fn next_ticket(&self) -> Ticket {
        self.next_ticket
    }

    /// Read-only view of the active update's pending continuation, if any.
    pub fn continuation(&self) -> Option<&Continuation> {
        self.continuation.as_ref()
    }

    /// Read-only view of the weight retention in flight, if any.
    pub fn retention(&self) -> Option<&Retention> {
        self.retention.as_ref()
    }

    /// Read-only view of the claims of the retirement in flight, if any.
    pub fn retirement(&self) -> Option<&RetireClaims> {
        self.retire.claims.as_ref()
    }
}

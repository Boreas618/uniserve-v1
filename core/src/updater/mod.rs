//! The deployment updater: pure state machine moving a deployment to a new generation or epoch
//! (`specs/core.md` §2.1, §2.2, §8 C2; aligned with `tools/verification/convergence/model/Updater.tla`,
//! `Convergence.tla`, and `Revisions.tla`).
//!
//! Holds no channels, threads, locks, or clocks: time arrives as monotonic nanoseconds (`now_ns`),
//! every engine event and operator/RPC result arrives through [`Machine::take`], and every engine
//! command, node RPC, epoch record update, room request, and lifecycle notification leaves in order
//! through [`Machine::next`].
//!
//! Fully verified in place with Verus without trusted axioms or unverified escapes:
//! - Internal state uses `Vec`-backed sorted sets/maps and `crate::collections::FifoQueue<Output>`.
//! - `Machine::take` preserves `Updater::inv()` and refines the 1-to-1 TLA+ transition system.
//! - The TLA+ specification (`spec_init`, `spec_next`, `spec_inv`) proves inductive preservation
//!   and all safety properties in `tools/verification/convergence/README.md`:
//!   - C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`),
//!   - C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`),
//!   - C3 (`Faithful`, `Holding`),
//!   - E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`).

use std::collections::{BTreeMap, BTreeSet};

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Maximum number of completed updates whose terminal stage [`Updater`] remembers.
pub const ENDED_KEPT: usize = 16;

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
    pub complete: bool,
    pub target_layouts: Vec<String>,
    pub retire: Vec<u64>,
    pub bystanders: Vec<Node>,
}

/// Whether an update switches generations inside serving engines or starts a new epoch beside them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateForm {
    Generation,
    Epoch(Box<EpochPlan>),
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

/// A target's request for GPU quota room during `Preparing`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoomRequest {
    pub update: u64,
    pub host: String,
    pub launch: u64,
    pub id: u64,
    pub devices: Vec<([u8; 16], u64)>,
}

/// Mark recording that a rolled-back target digest is unavailable without `force`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnavailableMark {
    pub digest: String,
    pub epoch: u64,
    pub reason: String,
    pub at_ns: u64,
}

/// One report arriving from an engine process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineReport {
    Prepared {
        generation: u64,
        uncompared: Vec<String>,
    },
    PrepareFailed {
        reason: String,
    },
    Switched {
        generation: u64,
    },
    RolledBack {
        reason: String,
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
    Prepare,
    Switch {
        generation: u64,
    },
    Commit,
    Rollback {
        reason: String,
    },
    Promote {
        recompute: bool,
        grow: bool,
    },
    Drain {
        epoch: u64,
        deadline_ms: u64,
        shrink: bool,
        complete: bool,
    },
    Grow,
    Room {
        id: u64,
        refused: String,
    },
}

/// Synchronous reply fed back to [`Updater`] after the backend executes a request-reply [`Output`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EffectReply {
    SourceCopied {
        ok: bool,
        reason: String,
    },
    Spawned {
        ok: bool,
        reason: String,
    },
    Claimed {
        ok: bool,
        reason: String,
    },
    WeightsKept {
        host: String,
        moved_bytes: u64,
        refused: String,
        error: Option<String>,
    },
}

/// Every input reaching [`Updater`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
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
    /// Deliver the leader's response to a target's [`RoomRequest`].
    RoomMade {
        update: u64,
        host: String,
        launch: u64,
        id: u64,
        devices_desc: String,
        made: Result<(), String>,
        now_ns: u64,
    },
    /// Record that previous-epoch engine `previous` relaunched as `launch`.
    Relaunched {
        previous: u64,
        launch: u64,
        now_ns: u64,
    },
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
    /// Promote a parked standby outside an update.
    PromoteStandby {
        host: String,
        group: String,
        rank: u32,
        launch: u64,
    },
    /// Feed back the result of the most recent request-reply [`Output`].
    EffectReply(EffectReply),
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
    pub relaunch_due: BTreeSet<u64>,
}

/// Every action [`Updater`] asks its backend to perform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Adopt an engine into process supervision.
    Adopt {
        host: String,
        group: String,
        rank: u32,
        launch: u64,
    },
    /// Copy deployment package source onto `host`; expects [`EffectReply::SourceCopied`].
    CopySource { host: String },
    /// Spawn target launch `index` on `host`; expects [`EffectReply::Spawned`].
    Spawn {
        index: usize,
        host: String,
        group: String,
        rank: u32,
        launch: u64,
    },
    /// Send a command to an engine process.
    Command {
        host: String,
        launch: u64,
        command: EngineCommand,
    },
    /// Stop engine `launch` (reaping it before returning).
    Stop { group: String, launch: u64 },
    /// Route new requests to `epoch`.
    Serve { epoch: u64 },
    /// Claim `epoch` on `host` keeping `scopes`, retiring `retire`, releasing `release`;
    /// expects [`EffectReply::Claimed`].
    Claim {
        host: String,
        epoch: u64,
        scopes: Vec<Scope>,
        retire: Vec<u64>,
        release: Vec<Scope>,
    },
    /// Publish committed `epoch` on `host`.
    Publish { host: String, epoch: u64 },
    /// Ask `host` to keep `epoch`'s weights (optionally moving to host storage);
    /// expects [`EffectReply::WeightsKept`].
    KeepWeights {
        host: String,
        epoch: u64,
        to_host: bool,
    },
    /// Forward a target's quota room request to the leader.
    AskRoom(RoomRequest),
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
}

// =============================================================================
// Verified pure helpers (strings, clones, sorted Vec sets/maps, layouts)
// =============================================================================

fn stage_eq(a: Stage, b: Stage) -> (res: bool)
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

fn epoch_status_eq(a: EpochStatus, b: EpochStatus) -> (res: bool)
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

fn keep_previous_eq(a: KeepPrevious, b: KeepPrevious) -> (res: bool)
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

fn str_eq(a: &str, b: &str) -> (res: bool)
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
fn str_lt(a: &str, b: &str) -> bool {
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

fn push_u64(out: &mut String, n: u64) {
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

fn fmt_host_msg(host: &str, msg: &str) -> String {
    let mut out = String::new();
    out.push_str(host);
    out.push_str(": ");
    out.push_str(msg);
    out
}

fn fmt_build_mismatch(host: &str, build: &str, expected: &str) -> String {
    let mut out = String::new();
    out.push_str("the engine on ");
    out.push_str(host);
    out.push_str(" runs build ");
    out.push_str(build);
    out.push_str(", the epoch runs ");
    out.push_str(expected);
    out
}

fn fmt_stale_modules(host: &str, held: u64, expected: u64) -> String {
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

fn fmt_process_exit(launch: u64, host: &str, status: &str, reason: &str) -> String {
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

fn fmt_shared_host(host: &str, serving: u64) -> String {
    let mut out = String::new();
    out.push_str(host);
    out.push_str(": epoch ");
    push_u64(&mut out, serving);
    out.push_str(" serves other replicas on the host, which keep its storage");
    out
}

fn fmt_room_refused(host: &str, devices_desc: &str, refused: &str) -> String {
    let mut out = String::new();
    out.push_str("the serving epoch could not make room for the target on ");
    out.push_str(host);
    out.push_str(" (");
    out.push_str(devices_desc);
    out.push_str("): ");
    out.push_str(refused);
    out
}

fn fmt_ended_active(number: u64) -> String {
    let mut out = String::new();
    out.push_str("ended update ");
    push_u64(&mut out, number);
    out.push_str(" still occupies active slot");
    out
}

fn sat_add(a: u64, b: u64) -> u64 {
    if a <= u64::MAX - b {
        a + b
    } else {
        u64::MAX
    }
}

fn sat_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        0
    }
}

fn clone_string(s: &String) -> (res: String)
    ensures
        res@ == s@,
{
    s.as_str().to_owned()
}

fn clone_opt_string(s: &Option<String>) -> (res: Option<String>)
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

fn clone_failure(f: &Failure) -> Failure {
    Failure {
        kind: f.kind,
        reason: clone_string(&f.reason),
        tag: clone_opt_string(&f.tag),
    }
}

fn clone_opt_failure(f: &Option<Failure>) -> Option<Failure> {
    match f {
        Some(v) => Some(clone_failure(v)),
        None => None,
    }
}

fn clone_scope(s: &Scope) -> (res: Scope)
    ensures
        res.group@ == s.group@,
        res.rank == s.rank,
{
    Scope {
        group: clone_string(&s.group),
        rank: s.rank,
    }
}

fn clone_scopes(src: &[Scope]) -> Vec<Scope> {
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

fn clone_node(n: &Node) -> (res: Node)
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

fn clone_nodes(src: &[Node]) -> (res: Vec<Node>)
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

fn clone_target_launch(t: &TargetLaunch) -> TargetLaunch {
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

fn clone_target_launches(src: &[TargetLaunch]) -> (res: Vec<TargetLaunch>)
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

fn clone_string_vec(src: &[String]) -> (res: Vec<String>)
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

fn clone_u64_vec(src: &[u64]) -> (res: Vec<u64>)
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

fn clone_epoch_record(r: &EpochRecord) -> (res: EpochRecord)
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

fn clone_unavailable_mark(m: &UnavailableMark) -> (res: UnavailableMark)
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

fn scope_eq(a: &Scope, b: &Scope) -> (res: bool)
    ensures
        res <==> (a.group@ == b.group@ && a.rank == b.rank),
{
    a.rank == b.rank && str_eq(a.group.as_str(), b.group.as_str())
}

fn scopes_contains(scopes: &[Scope], target: &Scope) -> bool {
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

fn str_vec_contains(v: &[String], target: &str) -> bool {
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

fn u64_vec_contains(v: &[u64], target: u64) -> bool {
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

fn u64_vec_extend(dst: &mut Vec<u64>, src: &[u64]) {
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

fn str_set_insert_sorted(v: &mut Vec<String>, item: String) {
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

fn u64_set_insert_sorted(v: &mut Vec<u64>, item: u64) {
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

proof fn lemma_idx_set_lower_bound(v: Seq<usize>, bound: nat, i: int)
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

proof fn lemma_idx_set_len_bound(v: Seq<usize>, bound: nat)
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

proof fn lemma_idx_set_full(v: Seq<usize>, bound: nat)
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

proof fn lemma_idx_set_exact(v: Seq<usize>, bound: nat, i: int)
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

fn idx_set_contains(v: &Vec<usize>, x: usize) -> (res: bool)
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

fn idx_set_insert(v: &mut Vec<usize>, x: usize, Ghost(bound): Ghost<nat>) -> (inserted: bool)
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

fn idx_set_remove(v: &mut Vec<usize>, x: usize, Ghost(bound): Ghost<nat>) -> (removed: bool)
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

proof fn lemma_records_dom_iff(v: Seq<(u64, EpochRecord)>, e: u64)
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

fn records_find(v: &Vec<(u64, EpochRecord)>, epoch: u64) -> (res: Option<usize>)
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

proof fn lemma_records_set_eq(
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

proof fn lemma_records_insert_at(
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

proof fn lemma_records_push(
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

fn records_insert(v: &mut Vec<(u64, EpochRecord)>, epoch: u64, record: EpochRecord)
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

proof fn lemma_unavail_set_iff(v: Seq<(String, UnavailableMark)>, d: Seq<char>)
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

fn unavail_insert(v: &mut Vec<(String, UnavailableMark)>, mark: UnavailableMark)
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

fn unavail_get<'a>(v: &'a Vec<(String, UnavailableMark)>, digest: &str) -> Option<&'a UnavailableMark> {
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

fn stated_sharing(target: &Node, targets: &[Node]) -> Option<bool> {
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

fn shares_regions(serving: &Node, target: &Node, targets: &[Node]) -> bool {
    if !str_eq(serving.layout.as_str(), target.layout.as_str()) {
        return false;
    }
    match stated_sharing(target, targets) {
        Some(false) => false,
        _ => true,
    }
}

fn drains_across(serving: &Node, targets: &[Node], target_layouts: &[String]) -> bool {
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

fn grows_across(target: &Node, targets: &[Node], serving: &[Node]) -> bool {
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

fn scopes_on(nodes: &[Node], host: &str) -> Vec<Scope> {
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
struct EpochTrial {
    plan: EpochPlan,
    targets: Vec<Node>,
    build: Option<String>,
    kept: KeepPrevious,
    host_refused: Vec<String>,
    moved_bytes: u64,
    generation: Option<u64>,
    parked: Vec<usize>,
    serving: Vec<usize>,
    draining: bool,
    drained: Vec<usize>,
    targets_draining: bool,
    target_left: Vec<usize>,
    previous_stopped: bool,
    previous_exited: Vec<usize>,
    weights_kept: Vec<usize>,
    relaunch_due: Vec<usize>,
    claimed: bool,
}

#[derive(Clone, Debug)]
enum ActiveForm {
    Generation,
    Epoch(Box<EpochTrial>),
}

/// State of the single update currently in flight.
#[derive(Clone, Debug)]
struct ActiveUpdate {
    number: u64,
    digest: String,
    serving_epoch: u64,
    group: String,
    target_modules: String,
    has_package_source: bool,
    stage: Stage,
    form: ActiveForm,
    nodes: Vec<Node>,
    acknowledged: Vec<usize>,
    back: bool,
    failure: Option<Failure>,
    commit_asked: bool,
    rollback_asked: Option<Failure>,
    trial_ns: u64,
    switch_began_ns: Option<u64>,
    switched_in_ns: Option<u64>,
    trial_began_ns: Option<u64>,
    uncompared: Vec<String>,
    claim_failed: Option<String>,
}

#[derive(Clone, Debug)]
struct ClaimStep {
    host: String,
    epoch: u64,
    scopes: Vec<Scope>,
    retire: Vec<u64>,
    release: Vec<Scope>,
    stop_on_error: bool,
    batch: usize,
}

#[derive(Clone, Debug)]
enum ClaimFinish {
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

/// Pending multi-step RPC sequence awaiting synchronous [`EffectReply`]s.
#[derive(Clone, Debug)]
enum Continuation {
    CopySources {
        hosts: Vec<String>,
        next_index: usize,
        now_ns: u64,
    },
    SpawnTargets {
        next_index: usize,
        launches: Vec<TargetLaunch>,
        now_ns: u64,
    },
    ClaimSeq {
        steps: Vec<ClaimStep>,
        cursor: usize,
        first_error: Option<String>,
        finish: ClaimFinish,
    },
}

/// Pure, deterministic updater state machine (`specs/core.md` §2.2, §8 C2).
#[derive(Clone, Debug)]
pub struct Updater {
    records: Vec<(u64, EpochRecord)>,
    active: Option<ActiveUpdate>,
    continuation: Option<Continuation>,
    trial_observing: bool,
    unavailable: Vec<(String, UnavailableMark)>,
    retire: Vec<u64>,
    ended: Vec<(u64, Stage)>,
    outputs: FifoQueue<Output>,
}

impl Default for Updater {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Abstract TLA+ specification types & predicates (Updater.tla / Convergence.tla / Revisions.tla)
// =============================================================================

/// Pure abstract epoch record (`Updater.tla` `recs[e]`).
pub ghost struct SpecEpochRecord {
    pub status: EpochStatus,
    pub modules: Seq<char>,
    pub previous: Option<Seq<char>>,
    pub generation: Option<u64>,
}

/// Abstract continuation kind pending synchronous node RPC replies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecContinuation {
    None,
    CopySources,
    SpawnTargets,
    ClaimPrepare,
    ClaimAbandon,
    ClaimCommit,
    ClaimRollback,
}

/// Pure abstract view of an active update (`Updater.tla` `u`).
pub ghost struct SpecActiveUpdate {
    pub number: u64,
    pub is_epoch: bool,
    pub digest: Seq<char>,
    pub serving_epoch: u64,
    pub stage: Stage,
    pub back: bool,
    pub failed: bool,
    pub commit_asked: bool,
    pub rollback_asked: bool,
    pub switch_began: bool,
    pub trial_began: bool,
    pub nodes_len: nat,
    pub acked: Set<usize>,
    pub target_epoch: u64,
    pub launches_len: nat,
    pub targets_len: nat,
    pub parked: Set<usize>,
    pub serving: Set<usize>,
    pub draining: bool,
    pub drained: Set<usize>,
    pub targets_draining: bool,
    pub target_left: Set<usize>,
    pub previous_stopped: bool,
    pub previous_exited: Set<usize>,
    pub weights_kept: Set<usize>,
    pub relaunch_due: Set<usize>,
    pub claimed: bool,
}

/// Pure abstract view of [`Updater`] (`Updater.tla` daemon state `d`).
pub ghost struct SpecUpdater {
    pub active: Option<SpecActiveUpdate>,
    pub continuation: SpecContinuation,
    pub trial_observing: bool,
    pub records: Map<u64, SpecEpochRecord>,
    pub unavailable: Set<Seq<char>>,
    pub retire: Set<u64>,
    pub ended: Seq<(u64, Stage)>,
}

/// Initial abstract daemon state (`Updater.tla` `InitDaemon`).
pub open spec fn spec_updater_init() -> SpecUpdater {
    SpecUpdater {
        active: None,
        continuation: SpecContinuation::None,
        trial_observing: false,
        records: Map::empty(),
        unavailable: Set::empty(),
        retire: Set::empty(),
        ended: Seq::empty(),
    }
}

/// Bounded ring-buffer append on `ended` (`Updater.tla` `Settle`).
pub open spec fn spec_ended_append(ended: Seq<(u64, Stage)>, entry: (u64, Stage)) -> Seq<(u64, Stage)> {
    let trimmed = if ended.len() == ENDED_KEPT {
        ended.subrange(1, ended.len() as int)
    } else {
        ended
    };
    trimmed.push(entry)
}

/// Inductive invariant on `SpecUpdater` (`Updater.tla`).
pub open spec fn spec_updater_inv(d: SpecUpdater) -> bool {
    &&& d.ended.len() <= ENDED_KEPT
    &&& forall|i: int| 0 <= i < d.ended.len() ==> (#[trigger] d.ended[i]).1.spec_ended()
    &&& d.trial_observing ==> d.active.is_some()
    &&& d.active.is_none() ==> d.continuation == SpecContinuation::None
    &&& match d.active {
        None => true,
        Some(u) => {
            &&& (!u.stage.spec_ended() || d.continuation != SpecContinuation::None)
            &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
            &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began && u.trial_began))
            &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began)
            &&& (d.trial_observing ==> (
                u.stage == Stage::Trial
                || (u.stage == Stage::Switching && u.back)
                || u.stage.spec_ended()
            ))
            &&& forall|x: usize| #[trigger] u.acked.contains(x) ==> x < u.nodes_len
            &&& (u.is_epoch ==> {
                &&& u.targets_len <= u.launches_len
                &&& forall|x: usize| #[trigger] u.parked.contains(x) ==> x < u.targets_len
                &&& forall|x: usize| #[trigger] u.serving.contains(x) ==> x < u.targets_len
                &&& forall|x: usize| #[trigger] u.target_left.contains(x) ==> x < u.targets_len
                &&& forall|x: usize| #[trigger] u.drained.contains(x) ==> x < u.nodes_len
                &&& forall|x: usize| #[trigger] u.previous_exited.contains(x) ==> x < u.nodes_len
                &&& forall|x: usize| #[trigger] u.weights_kept.contains(x) ==> x < u.nodes_len
                &&& forall|x: usize| #[trigger] u.relaunch_due.contains(x) ==> x < u.nodes_len
                &&& d.records.contains_key(u.target_epoch)
                &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> u.targets_len > 0)
            })
            &&& match d.continuation {
                SpecContinuation::None => true,
                SpecContinuation::CopySources => !u.is_epoch && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                SpecContinuation::SpawnTargets => u.is_epoch && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                SpecContinuation::ClaimPrepare => u.is_epoch && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                SpecContinuation::ClaimAbandon => u.is_epoch && !u.back && u.stage == Stage::Abandoned,
                SpecContinuation::ClaimCommit => u.is_epoch && !u.back && u.stage == Stage::Committed,
                SpecContinuation::ClaimRollback => u.is_epoch && u.back && u.stage == Stage::Switching,
            }
        }
    }
}

/// Abstract updater transition: `Updater` either stayed on the same update (preserving `ended`)
/// or settled the active update into `ended`.
pub open spec fn spec_updater_same_or_settled(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => {
            ||| {
                &&& post.active.is_some()
                &&& post.active.unwrap().number == u.number
                &&& post.active.unwrap().is_epoch == u.is_epoch
                &&& (u.back ==> post.active.unwrap().back)
                &&& post.ended == pre.ended
            }
            ||| {
                &&& post.active.is_none()
                &&& !post.trial_observing
                &&& post.continuation == SpecContinuation::None
                &&& (
                    (!u.back && post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed)))
                    || post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
                    || (!u.back && post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned)))
                )
            }
        }
    }
}

/// Abstract updater transition for starting a generation update.
pub open spec fn spec_updater_start_generation(pre: SpecUpdater, post: SpecUpdater, number: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& pre.active.is_none()
    &&& !post.trial_observing
    &&& post.ended == pre.ended
    &&& post.active.is_some()
    &&& post.active.unwrap().number == number
    &&& !post.active.unwrap().is_epoch
    &&& post.active.unwrap().stage == Stage::Preparing
    &&& !post.active.unwrap().back
}

/// Abstract updater transition for starting an epoch update.
pub open spec fn spec_updater_start_epoch(pre: SpecUpdater, post: SpecUpdater, number: u64, target_epoch: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& pre.active.is_none()
    &&& !post.trial_observing
    &&& post.ended == pre.ended
    &&& post.active.is_some()
    &&& post.active.unwrap().number == number
    &&& post.active.unwrap().is_epoch
    &&& post.active.unwrap().target_epoch == target_epoch
    &&& post.active.unwrap().stage == Stage::Preparing
    &&& !post.active.unwrap().back
    &&& post.records.contains_key(target_epoch)
}

/// Abstract updater transition for `BeginTrial`.
pub open spec fn spec_updater_begin_trial(pre: SpecUpdater, post: SpecUpdater) -> bool {
    match pre.active {
        Some(u) if u.stage == Stage::Trial => {
            post == SpecUpdater { trial_observing: true, ..pre }
        }
        _ => post == pre,
    }
}

/// Abstract updater transition for `Commit`.
pub open spec fn spec_updater_commit(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => match u.stage {
            Stage::Preparing => {
                &&& post.active == Some(SpecActiveUpdate { commit_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
                &&& post.ended == pre.ended
            }
            Stage::Switching if !u.back => {
                &&& post.active == Some(SpecActiveUpdate { commit_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
                &&& post.ended == pre.ended
            }
            Stage::Trial => {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& post.active.unwrap().stage == Stage::Committed
                    &&& !post.active.unwrap().back
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
                }
            }
            _ => post == pre,
        }
    }
}

/// Abstract updater transition for `Abandon`.
pub open spec fn spec_updater_abandon(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => {
            &&& !u.back
            &&& {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& post.active.unwrap().stage == Stage::Abandoned
                    &&& !post.active.unwrap().back
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                }
            }
        }
    }
}

/// Abstract updater transition for `Rollback`.
pub open spec fn spec_updater_rollback(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => match u.stage {
            Stage::Preparing => spec_updater_abandon(pre, post),
            Stage::Switching if !u.back => {
                &&& post.active == Some(SpecActiveUpdate { rollback_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
                &&& post.ended == pre.ended
            }
            Stage::Trial => {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& post.active.unwrap().back
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
                }
            }
            _ => post == pre,
        }
    }
}

/// Abstract updater transition for `ThresholdFailed`.
pub open spec fn spec_updater_threshold(pre: SpecUpdater, post: SpecUpdater, update: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        Some(u) if pre.trial_observing && u.number == update && u.stage == Stage::Trial => {
            spec_updater_rollback(pre, post)
        }
        _ => post == pre,
    }
}

/// Abstract updater transition for `Tick`.
pub open spec fn spec_updater_tick(pre: SpecUpdater, post: SpecUpdater) -> bool {
    ||| post == pre
    ||| (pre.active.is_some()
        && pre.active.unwrap().stage == Stage::Trial
        && spec_updater_commit(pre, post))
}

// =============================================================================
// Full Convergence + Revisions TLA+ Specification (`SpecState`) & Safety Proofs
// =============================================================================

/// Result state of a revision on disk (`Revisions.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RevResult {
    Converging,
    Converged,
    RolledBack,
    Abandoned,
}

/// Lifecycle state of an engine process (`Convergence.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngLife {
    Absent,
    Starting,
    Parked,
    Serving,
    Draining,
    Stopped,
    Exited,
}

impl EngLife {
    pub open spec fn alive(self) -> bool {
        match self {
            EngLife::Starting | EngLife::Parked | EngLife::Serving | EngLife::Draining => true,
            EngLife::Absent | EngLife::Stopped | EngLife::Exited => false,
        }
    }

    pub open spec fn dead(self) -> bool {
        !self.alive()
    }
}

/// Generation state of an engine process (`Convergence.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenState {
    Steady,
    Preparing,
    Prepared,
    Switching,
    Trial,
}

/// One job/batch item in a world's ordered stream (`Convergence.tla`).
pub ghost enum StreamJob {
    Batch { bucket: nat },
    Policy { generation: nat },
    Bucket { bucket: nat, generation: nat },
    Whole { generation: nat },
    Rollback { generation: nat, kept: nat },
    Release { generation: nat },
}

/// One executed batch record (`Convergence.tla` `ran`: `<<world, index, rank, gen>>`).
pub ghost struct BatchRun {
    pub world: nat,
    pub index: nat,
    pub rank: nat,
    pub generation: nat,
}

/// Content / cache key of a host device page (`Convergence.tla`).
pub ghost enum PageContent {
    None,
    EpochContent { seed: nat },
    Mixed,
}

/// One device page on a host (`Convergence.tla` `pages[h][k]`).
pub ghost struct SpecPage {
    pub owners: Set<nat>,
    pub holder: Option<nat>,
    pub content: PageContent,
    pub key: PageContent,
}

/// Lifecycle state of an inference request (`Convergence.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqState {
    Idle,
    Running,
    Migrating,
    Done,
}

/// One inference request (`Convergence.tla` `req[q]`).
pub ghost struct SpecReq {
    pub st: ReqState,
    pub replica: nat,
    pub epoch: nat,
    pub engine: nat,
    pub host: nat,
    pub page: nat,
    pub keep: bool,
    pub was: nat,
}

/// Combined TLA+ state of `Updater.tla`, `Convergence.tla`, and `Revisions.tla`.
pub ghost struct SpecState {
    // Daemon updater state (`Updater.tla`).
    pub daemon: SpecUpdater,
    // Revision state (`Revisions.tla`, C1).
    pub revs: Map<nat, RevResult>,
    pub cur: nat,
    pub serves: nat,
    pub leader: bool,
    // Convergence worlds / engines / streams (`Convergence.tla`, C2).
    pub worlds: Set<nat>,
    pub launches: Set<nat>,
    pub buckets: Set<nat>,
    pub head_of: Map<nat, nat>,
    pub host_of: Map<nat, nat>,
    pub epoch_of: Map<nat, nat>,
    pub replica_of: Map<nat, nat>,
    pub eng_life: Map<nat, EngLife>,
    pub eng_gst: Map<nat, GenState>,
    pub eng_gen: Map<nat, nat>,
    pub eng_next: Map<nat, nat>,
    pub eng_numbered: Map<nat, nat>,
    pub stream: Map<nat, Seq<StreamJob>>,
    pub pos: Map<nat, nat>,
    pub graph: Map<nat, Map<nat, nat>>,
    pub installed: Map<nat, Set<(nat, nat)>>,
    pub released: Map<nat, Set<nat>>,
    pub switching: Map<nat, Set<nat>>,
    pub ran: Set<BatchRun>,
    pub misrun: bool,
    pub rolled_at: Map<nat, nat>,
    pub rolled_gens: Set<nat>,
    pub rolled_targets: Set<nat>,
    pub commit_decided: bool,
    // Convergence pages / requests / replicas (`Convergence.tla`, C3 & E1-E4).
    pub replicas: Set<nat>,
    pub requests: Set<nat>,
    pub seed: Map<nat, nat>,
    pub pages: Map<(nat, nat), SpecPage>,
    pub reqs: Map<nat, SpecReq>,
    pub route: Map<nat, nat>,
    pub served_epoch: nat,
    pub role: Map<nat, nat>,
    pub misread: bool,
    pub late: bool,
}

/// Deterministic graph map transition (`ConvergenceInductive.tla` `GraphStep`).
pub open spec fn spec_graph_step(gm: Map<nat, nat>, j: StreamJob, buckets: Set<nat>) -> Map<nat, nat> {
    match j {
        StreamJob::Bucket { bucket, generation } => gm.insert(bucket, generation),
        StreamJob::Rollback { kept, .. } => Map::new(buckets, |_b: nat| kept),
        _ => gm,
    }
}

/// Deterministic graph map after taking the first `k` items of `s` (`ConvergenceInductive.tla` `GraphAt`).
pub open spec fn spec_graph_at(s: Seq<StreamJob>, k: nat, buckets: Set<nat>) -> Map<nat, nat>
    decreases k,
{
    if k == 0 || k > s.len() {
        Map::new(buckets, |_b: nat| 1nat)
    } else {
        spec_graph_step(spec_graph_at(s, (k - 1) as nat, buckets), s[k - 1], buckets)
    }
}

/// Generations released by the first `k` items of `s` (`ConvergenceInductive.tla` `ReleasedAt`).
pub open spec fn spec_released_at(s: Seq<StreamJob>, k: nat) -> Set<nat>
    decreases k,
{
    if k == 0 || k > s.len() {
        Set::empty()
    } else {
        let prev = spec_released_at(s, (k - 1) as nat);
        match s[k - 1] {
            StreamJob::Rollback { generation, .. } => prev.insert(generation),
            StreamJob::Release { generation } => prev.insert(generation),
            _ => prev,
        }
    }
}

/// Expected page content of a running request (`Convergence.tla` `Expected`).
pub open spec fn spec_expected_content(seed: Map<nat, nat>, r: SpecReq) -> PageContent {
    if r.keep {
        PageContent::Mixed
    } else {
        PageContent::EpochContent { seed: seed[r.epoch] }
    }
}

/// Whether update `n` ended in terminal stage `stage` (`Updater.tla` `UpdateEnded`).
pub open spec fn spec_update_ended(d: SpecUpdater, n: nat, stage: Stage) -> bool {
    exists|k: int| 0 <= k < d.ended.len() && (#[trigger] d.ended[k]).0 as nat == n && d.ended[k].1 == stage
}

/// Whether update `n` failed (`Updater.tla` `UpdateFailed`).
pub open spec fn spec_update_failed(d: SpecUpdater, n: nat) -> bool {
    spec_update_ended(d, n, Stage::RolledBack) || spec_update_ended(d, n, Stage::Abandoned)
}

/// Whether update `n` is currently in flight (`Updater.tla` `InFlight`).
pub open spec fn spec_in_flight(d: SpecUpdater, n: nat) -> bool {
    match d.active {
        Some(u) => u.number as nat == n,
        None => false,
    }
}

/// Whether a commit has been decided (`ConvergenceSafety.tla` `CommitDecided`).
pub open spec fn spec_commit_decided(s: SpecState) -> bool {
    ||| s.commit_decided
    ||| (match s.daemon.active { Some(u) => u.stage == Stage::Committed, None => false })
    ||| (exists|k: int| 0 <= k < s.daemon.ended.len() && (#[trigger] s.daemon.ended[k]).1 == Stage::Committed)
}

// -----------------------------------------------------------------------------
// Safety properties (C1, C2, C3, E1-E4 from ConvergenceSafety.tla & RevisionsSafety.tla)
// -----------------------------------------------------------------------------

/// C1a (`RevisionsSafety.tla` `CurrentConverged`): `current` names a stored, converged revision.
pub open spec fn spec_current_converged(s: SpecState) -> bool {
    s.cur != 0 ==> (s.revs.contains_key(s.cur) && s.revs[s.cur] == RevResult::Converged)
}

/// C1b (`RevisionsSafety.tla` `CurrentCommitted`): `current`'s update neither rolled back nor was abandoned.
pub open spec fn spec_current_committed(s: SpecState) -> bool {
    s.cur != 0 ==> !spec_update_failed(s.daemon, s.cur)
}

/// C1c (`RevisionsSafety.tla` `ServesCurrent`): while the leader runs, the deployment serves `current`.
pub open spec fn spec_serves_current(s: SpecState) -> bool {
    s.leader ==> s.serves == s.cur
}

/// C2a (`ConvergenceSafety.tla` `OneGeneration`): one batch runs one generation's graphs on every rank.
pub open spec fn spec_one_generation(s: SpecState) -> bool {
    forall|x: BatchRun, y: BatchRun|
        #[trigger] s.ran.contains(x) && #[trigger] s.ran.contains(y)
            && x.world == y.world && x.index == y.index
            ==> x.generation == y.generation
}

/// C2b (`ConvergenceSafety.tla` `HeldGraphs`): every batch runs on graphs the rank holds (installed, unreleased).
pub open spec fn spec_held_graphs(s: SpecState) -> bool {
    !s.misrun
}

/// C2c (`ConvergenceSafety.tla` `NoNewAfterRollback`): no batch runs a rolled-back generation and no
/// request computes on a rolled-back target.
pub open spec fn spec_no_new_after_rollback(s: SpecState) -> bool {
    &&& !s.late
    &&& forall|x: BatchRun| #[trigger] s.ran.contains(x) ==> {
        &&& s.stream.contains_key(x.world)
        &&& forall|j: int| 0 <= j < x.index && j < s.stream[x.world].len() ==> match #[trigger] s.stream[x.world][j] {
            StreamJob::Rollback { generation, .. } => generation != x.generation,
            _ => true,
        }
        &&& (s.rolled_at.contains_key(x.world) && s.rolled_at[x.world] != 0 && x.index >= s.rolled_at[x.world]
            ==> !s.rolled_gens.contains(x.generation))
    }
}

/// C2d (`ConvergenceSafety.tla` `ReleasedAfterCommit`): earlier graphs are released only after a commit
/// (or a rollback of that generation).
pub open spec fn spec_released_after_commit(s: SpecState) -> bool {
    forall|r: nat, g: nat|
        s.launches.contains(r) && s.released.contains_key(r) && #[trigger] s.released[r].contains(g) ==> {
            let w = s.head_of[r];
            ||| (s.stream.contains_key(w) && exists|j: int|
                    0 <= j < s.stream[w].len() && match #[trigger] s.stream[w][j] {
                        StreamJob::Rollback { generation, .. } => generation == g,
                        _ => false,
                    })
            ||| spec_commit_decided(s)
        }
}

/// C3a (`ConvergenceSafety.tla` `Faithful`): every block a request reads holds what its key names.
pub open spec fn spec_faithful(s: SpecState) -> bool {
    !s.misread
}

/// C3b (`ConvergenceSafety.tla` `Holding`): every request under way holds its page in its epoch's storage.
pub open spec fn spec_holding(s: SpecState) -> bool {
    forall|q: nat|
        s.requests.contains(q) && s.reqs.contains_key(q) && #[trigger] s.reqs[q].st == ReqState::Running ==> {
            let r = s.reqs[q];
            &&& s.pages.contains_key((r.host, r.page))
            &&& s.pages[(r.host, r.page)].owners.contains(r.epoch)
            &&& s.pages[(r.host, r.page)].holder == Some(q)
        }
}

/// E1 (`ConvergenceSafety.tla` `RoleOnly`): a role switch changes the role alone.
pub open spec fn spec_role_only(pre: SpecState, post: SpecState) -> bool {
    post.role != pre.role ==> (
        post.pages == pre.pages
        && post.reqs == pre.reqs
        && post.route == pre.route
    )
}

/// E2 (`ConvergenceSafety.tla` `SwitchMovesNoBlock`): a replica's switch to another epoch moves no block.
pub open spec fn spec_switch_moves_no_block(pre: SpecState, post: SpecState) -> bool {
    post.route != pre.route ==> post.pages == pre.pages
}

/// E3 (`ConvergenceSafety.tla` `KeptEpoch`): a request under way keeps the epoch it was routed to.
pub open spec fn spec_kept_epoch(pre: SpecState, post: SpecState) -> bool {
    forall|q: nat|
        pre.requests.contains(q) && pre.reqs.contains_key(q) && post.reqs.contains_key(q)
            && #[trigger] pre.reqs[q].st == ReqState::Running
            && post.reqs[q].st == ReqState::Running
            ==> post.reqs[q].epoch == pre.reqs[q].epoch
}

/// E4 (`ConvergenceSafety.tla` `OneAtATime`): replicas switch one at a time.
pub open spec fn spec_one_at_a_time(pre: SpecState, post: SpecState) -> bool {
    forall|r1: nat, r2: nat|
        pre.replicas.contains(r1) && pre.replicas.contains(r2)
            && pre.route.contains_key(r1) && post.route.contains_key(r1)
            && pre.route.contains_key(r2) && post.route.contains_key(r2)
            && #[trigger] post.route[r1] != pre.route[r1]
            && #[trigger] post.route[r2] != pre.route[r2]
            ==> r1 == r2
}

// -----------------------------------------------------------------------------
// Initial state & Inductive Invariant (`spec_init`, `spec_inv`)
// -----------------------------------------------------------------------------

/// Initial specification state (`Updater.tla` + `Convergence.tla` + `Revisions.tla` `Init`).
pub open spec fn spec_init(s: SpecState) -> bool {
    &&& s.daemon == spec_updater_init()
    &&& s.revs == Map::<nat, RevResult>::empty()
    &&& s.cur == 0
    &&& s.serves == 0
    &&& s.leader
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> s.launches.contains(w) && s.head_of.contains_key(w) && s.head_of[w] == w
    &&& forall|l: nat| #[trigger] s.launches.contains(l) ==> {
        &&& s.head_of.contains_key(l) && s.worlds.contains(s.head_of[l])
        &&& s.host_of.contains_key(l)
        &&& s.epoch_of.contains_key(l) && s.seed.contains_key(s.epoch_of[l])
        &&& s.replica_of.contains_key(l) && s.replicas.contains(s.replica_of[l])
        &&& s.eng_life.contains_key(l)
        &&& s.eng_gst.contains_key(l) && s.eng_gst[l] == GenState::Steady
        &&& s.eng_gen.contains_key(l) && s.eng_gen[l] == 1
        &&& s.eng_next.contains_key(l) && s.eng_next[l] == 0
        &&& s.eng_numbered.contains_key(l) && s.eng_numbered[l] == 1
        &&& s.pos.contains_key(l) && s.pos[l] == 0
        &&& s.graph.contains_key(l) && s.graph[l] == Map::new(s.buckets, |_b: nat| 1nat)
        &&& s.installed.contains_key(l)
            && (forall|b: nat| #[trigger] s.buckets.contains(b) ==> s.installed[l].contains((b, 1nat)))
        &&& s.released.contains_key(l) && s.released[l] == Set::<nat>::empty()
    }
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> {
        &&& s.stream.contains_key(w) && s.stream[w] == Seq::<StreamJob>::empty()
        &&& s.switching.contains_key(w) && s.switching[w] == Set::<nat>::empty()
        &&& s.rolled_at.contains_key(w) && s.rolled_at[w] == 0
    }
    &&& s.ran == Set::<BatchRun>::empty()
    &&& !s.misrun
    &&& s.rolled_gens == Set::<nat>::empty()
    &&& s.rolled_targets == Set::<nat>::empty()
    &&& !s.commit_decided
    &&& forall|hk: (nat, nat)| #[trigger] s.pages.contains_key(hk) ==> {
        &&& s.pages[hk].holder.is_none()
        &&& (s.pages[hk].key != PageContent::None ==> s.pages[hk].content == s.pages[hk].key)
    }
    &&& forall|q: nat| #[trigger] s.requests.contains(q) ==> {
        &&& s.reqs.contains_key(q)
        &&& s.reqs[q].st == ReqState::Idle
    }
    &&& forall|r: nat| #[trigger] s.replicas.contains(r) ==> {
        &&& s.route.contains_key(r) && s.seed.contains_key(s.route[r])
        &&& s.role.contains_key(r)
    }
    &&& !s.misread
    &&& !s.late
}

/// World-level stream invariant (`ConvergenceInductive.tla` `WorldStreamInv`).
pub open spec fn spec_world_stream_inv(s: SpecState, w: nat) -> bool {
    let st = s.stream[w];
    let len = st.len();
    &&& s.stream.contains_key(w)
    &&& s.switching.contains_key(w)
    &&& s.rolled_at.contains_key(w) && s.rolled_at[w] <= len
    &&& s.eng_gen[w] >= 1 && s.eng_gen[w] <= s.eng_numbered[w]
    &&& (forall|i: int| 0 <= i < len ==> match #[trigger] st[i] {
        StreamJob::Bucket { bucket, generation } =>
            s.buckets.contains(bucket)
            && forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((bucket, generation)),
        StreamJob::Rollback { kept, .. } =>
            forall|r: nat, b: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w && #[trigger] s.buckets.contains(b)
                ==> s.installed[r].contains((b, kept)),
        StreamJob::Batch { bucket } => s.buckets.contains(bucket),
        StreamJob::Release { .. } => spec_commit_decided(s),
        _ => true,
    })
    &&& (forall|r: nat, b: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w && #[trigger] s.buckets.contains(b)
        ==> s.installed[r].contains((b, s.eng_gen[w])))
    &&& (s.eng_gst[w] == GenState::Steady ==> {
        &&& s.eng_next[w] == 0
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_gen[w]
    })
    &&& ((s.eng_gst[w] == GenState::Preparing || s.eng_gst[w] == GenState::Prepared) ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_gen[w]
    })
    &&& (s.eng_gst[w] == GenState::Switching ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==>
            spec_graph_at(st, len, s.buckets)[b] == if s.switching[w].contains(b) { s.eng_next[w] } else { s.eng_gen[w] }
        &&& forall|b: nat, r: nat|
            #[trigger] s.buckets.contains(b) && s.switching[w].contains(b) && #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((b, s.eng_next[w]))
    })
    &&& (s.eng_gst[w] == GenState::Trial ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_next[w]
        &&& forall|b: nat, r: nat| #[trigger] s.buckets.contains(b) && #[trigger] s.launches.contains(r) && s.head_of[r] == w
            ==> s.installed[r].contains((b, s.eng_next[w]))
    })
    &&& !spec_released_at(st, len).contains(s.eng_gen[w])
    &&& (s.eng_gst[w] != GenState::Steady ==>
        forall|x: nat| #[trigger] spec_released_at(st, len).contains(x) ==> x < s.eng_next[w])
    &&& (forall|x: nat| #[trigger] spec_released_at(st, len).contains(x) ==> x <= s.eng_numbered[w])
    &&& (forall|k: nat, b: nat|
        #![trigger spec_graph_at(st, k, s.buckets)[b]]
        k <= len && s.buckets.contains(b) ==> {
            let g = spec_graph_at(st, k, s.buckets)[b];
            &&& !spec_released_at(st, k).contains(g)
            &&& forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((b, g))
        })
    &&& (s.rolled_at[w] != 0 ==> {
        &&& forall|k: nat, b: nat|
            #![trigger spec_graph_at(st, k, s.buckets)[b]]
            s.rolled_at[w] <= k <= len && s.buckets.contains(b)
                ==> !s.rolled_gens.contains(spec_graph_at(st, k, s.buckets)[b])
        &&& forall|x: nat| #[trigger] s.rolled_gens.contains(x) ==> x <= s.eng_numbered[w]
        &&& !s.rolled_gens.contains(s.eng_gen[w])
        &&& (s.eng_gst[w] != GenState::Steady ==> !s.rolled_gens.contains(s.eng_next[w]))
    })
}

/// Complete inductive invariant `spec_inv` (`RevisionsInductive` + `ConvergenceInductive` + `Updater.tla`).
pub open spec fn spec_inv(s: SpecState) -> bool {
    // 1. Daemon updater invariant & revision freshness.
    &&& spec_updater_inv(s.daemon)
    &&& spec_current_converged(s)
    &&& spec_current_committed(s)
    &&& spec_serves_current(s)
    &&& (s.cur != 0 ==> match s.daemon.active {
        Some(u) => u.number as nat != s.cur,
        None => true,
    })
    &&& (spec_commit_decided(s) ==> s.commit_decided)
    // 2. Topology & engine well-formedness.
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> s.launches.contains(w) && s.head_of.contains_key(w) && s.head_of[w] == w
    &&& forall|l: nat| #[trigger] s.launches.contains(l) ==> {
        &&& s.head_of.contains_key(l) && s.worlds.contains(s.head_of[l])
        &&& s.host_of.contains_key(l)
        &&& s.epoch_of.contains_key(l) && s.seed.contains_key(s.epoch_of[l])
        &&& s.replica_of.contains_key(l) && s.replicas.contains(s.replica_of[l])
        &&& s.eng_life.contains_key(l)
        &&& s.eng_gst.contains_key(l)
        &&& s.eng_gen.contains_key(l)
        &&& s.eng_next.contains_key(l)
        &&& s.eng_numbered.contains_key(l)
        &&& s.pos.contains_key(l) && s.pos[l] <= s.stream[s.head_of[l]].len()
        &&& s.graph.contains_key(l) && s.graph[l] == spec_graph_at(s.stream[s.head_of[l]], s.pos[l], s.buckets)
        &&& s.installed.contains_key(l)
        &&& s.released.contains_key(l) && s.released[l] == spec_released_at(s.stream[s.head_of[l]], s.pos[l])
    }
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> spec_world_stream_inv(s, w)
    &&& !s.misrun
    &&& forall|x: BatchRun| #[trigger] s.ran.contains(x) ==> {
        &&& s.worlds.contains(x.world)
        &&& x.index < s.stream[x.world].len()
        &&& match s.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } => {
                &&& s.buckets.contains(bucket)
                &&& x.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]
            }
            _ => false,
        }
    }
    // 3. Rolled-back targets are dead; no late compute.
    &&& !s.late
    &&& forall|l: nat| #[trigger] s.rolled_targets.contains(l) ==> s.launches.contains(l) && s.eng_life[l].dead()
    // 4. Page & request invariants (C3).
    &&& !s.misread
    &&& forall|hk: (nat, nat)| #[trigger] s.pages.contains_key(hk) ==> {
        s.pages[hk].key != PageContent::None ==> s.pages[hk].content == s.pages[hk].key
    }
    &&& forall|q: nat| #[trigger] s.requests.contains(q) ==> {
        &&& s.reqs.contains_key(q)
        &&& (s.reqs[q].st == ReqState::Running ==> {
            let r = s.reqs[q];
            &&& s.launches.contains(r.engine)
            &&& r.host == s.host_of[r.engine]
            &&& r.epoch == s.epoch_of[r.engine]
            &&& s.seed.contains_key(r.epoch)
            &&& (s.eng_life[r.engine] == EngLife::Serving || s.eng_life[r.engine] == EngLife::Draining)
            &&& s.pages.contains_key((r.host, r.page))
            &&& s.pages[(r.host, r.page)].owners.contains(r.epoch)
            &&& s.pages[(r.host, r.page)].holder == Some(q)
            &&& s.pages[(r.host, r.page)].content == spec_expected_content(s.seed, r)
        })
    }
    // 5. Replicas well-formed.
    &&& forall|r: nat| #[trigger] s.replicas.contains(r) ==> {
        &&& s.route.contains_key(r) && s.seed.contains_key(s.route[r])
        &&& s.role.contains_key(r)
    }
}

/// Frame predicate: all non-daemon fields of `SpecState` remain unchanged.
pub open spec fn spec_env_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.revs == pre.revs
    &&& post.cur == pre.cur
    &&& post.serves == pre.serves
    &&& post.leader == pre.leader
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.eng_life == pre.eng_life
    &&& post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen
    &&& post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered
    &&& post.stream == pre.stream
    &&& post.pos == pre.pos
    &&& post.graph == pre.graph
    &&& post.installed == pre.installed
    &&& post.released == pre.released
    &&& post.switching == pre.switching
    &&& post.ran == pre.ran
    &&& post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at
    &&& post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.pages == pre.pages
    &&& post.reqs == pre.reqs
    &&& post.route == pre.route
    &&& post.served_epoch == pre.served_epoch
    &&& post.role == pre.role
    &&& post.misread == pre.misread
    &&& post.late == pre.late
}

/// Frame predicate: all convergence environment fields unchanged (used by revision actions).
pub open spec fn spec_convergence_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.daemon == pre.daemon
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.eng_life == pre.eng_life
    &&& post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen
    &&& post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered
    &&& post.stream == pre.stream
    &&& post.pos == pre.pos
    &&& post.graph == pre.graph
    &&& post.installed == pre.installed
    &&& post.released == pre.released
    &&& post.switching == pre.switching
    &&& post.ran == pre.ran
    &&& post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at
    &&& post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.commit_decided == pre.commit_decided
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.pages == pre.pages
    &&& post.reqs == pre.reqs
    &&& post.route == pre.route
    &&& post.served_epoch == pre.served_epoch
    &&& post.role == pre.role
    &&& post.misread == pre.misread
    &&& post.late == pre.late
}

/// Frame predicate: revision + daemon + topology unchanged (used by environment steps).
pub open spec fn spec_daemon_and_revs_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.daemon == pre.daemon
    &&& post.revs == pre.revs
    &&& post.cur == pre.cur
    &&& post.serves == pre.serves
    &&& post.leader == pre.leader
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.commit_decided == pre.commit_decided
}

// -----------------------------------------------------------------------------
// 1-to-1 TLA+ Action spec fns matching Updater.tla & Revisions.tla
// -----------------------------------------------------------------------------

/// 1. Start a generation update (`Updater.tla` `ApplyUpdate` / `Start` for `"generation"`).
pub open spec fn spec_start_generation(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_generation(pre.daemon, post.daemon, number)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2. Start an epoch update (`Updater.tla` `ApplyUpdate` / `PrepareEpoch` for `"epoch"`).
pub open spec fn spec_start_epoch(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64, target_epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_epoch(pre.daemon, post.daemon, number, target_epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 3. Advance preparation acknowledgements / target spawning / claiming (`Updater.tla` `Preparing`).
pub open spec fn spec_prepare(pre: SpecState, post: SpecState) -> bool {
    &&& pre.daemon.active.is_some()
    &&& pre.daemon.active.unwrap().stage == Stage::Preparing
    &&& post.daemon.active.is_some()
    &&& post.daemon.active.unwrap().stage == Stage::Preparing
    &&& post.daemon.active.unwrap().number == pre.daemon.active.unwrap().number
    &&& post.daemon.active.unwrap().is_epoch == pre.daemon.active.unwrap().is_epoch
    &&& !post.daemon.active.unwrap().back
    &&& post.daemon.ended == pre.daemon.ended
    &&& spec_updater_inv(post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// Whether `d` currently shows a committed update (active in `Committed` or recorded in `ended`).
pub open spec fn spec_daemon_has_committed(d: SpecUpdater) -> bool {
    ||| (match d.active { Some(u) => u.stage == Stage::Committed, None => false })
    ||| (exists|k: int| 0 <= k < d.ended.len() && (#[trigger] d.ended[k]).1 == Stage::Committed)
}

/// 4. Switch from `Preparing` to `Switching(back=false)` or from `Switching(back=false)` to `Trial`
/// (`Updater.tla` `Switch` & `ProgressSwitch`).
pub open spec fn spec_switch(pre: SpecState, post: SpecState) -> bool {
    &&& pre.daemon.active.is_some()
    &&& !pre.daemon.active.unwrap().back
    &&& (pre.daemon.active.unwrap().stage == Stage::Preparing
        || pre.daemon.active.unwrap().stage == Stage::Switching)
    &&& spec_updater_same_or_settled(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 5. Arm trial threshold observation (`Updater.tla` `begin_trial`).
pub open spec fn spec_begin_trial(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_begin_trial(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// 6. Commit an active update (`Updater.tla` `CommitUpdate` / `Committed` / `Settle`).
pub open spec fn spec_commit(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_commit(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 7. Roll back an active update (`Updater.tla` `RollbackUpdate` / `RollBack` / `ProgressRollback`).
pub open spec fn spec_rollback(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_rollback(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 8. Abandon an update before serving (`Updater.tla` `Abandon`).
pub open spec fn spec_abandon(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_abandon(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 9. Threshold crossed during trial (`Updater.tla` `threshold`).
pub open spec fn spec_threshold(pre: SpecState, post: SpecState) -> bool {
    exists|update: u64| {
        &&& spec_updater_threshold(pre.daemon, post.daemon, update)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
    }
}

/// 10. Engine event wake / room reply / relaunch (`Updater.tla` `AdvanceUpdater`, `Relaunched`, `RoomMade`).
pub open spec fn spec_engine_event(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_same_or_settled(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 11. Node synchronous RPC reply (`CopySource` / `Spawn` / `Claim` / `KeepWeights` continuation).
pub open spec fn spec_node_reply(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_same_or_settled(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 12. Monotonic clock tick auto-committing an expired trial (`Updater::take(Input::Tick)`).
pub open spec fn spec_tick(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_tick(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 13. Write a new converging revision on disk (`Revisions.tla` `Begin`).
pub open spec fn spec_rev_begin(pre: SpecState, post: SpecState) -> bool {
    exists|next_rev: nat| {
        &&& pre.leader
        &&& next_rev > pre.cur
        &&& !pre.revs.contains_key(next_rev)
        &&& forall|m: nat| pre.revs.contains_key(m) ==> m < next_rev && pre.revs[m] != RevResult::Converging
        &&& post.revs == pre.revs.insert(next_rev, RevResult::Converging)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 14. Converge a revision (`Revisions.tla` `Converge`, `Updater.tla` `ConvergeAllowed` + `Prune`).
pub open spec fn spec_rev_converge(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat, pruned: Set<nat>| {
        &&& pre.leader
        &&& n != 0
        &&& pre.revs.contains_key(n)
        &&& pre.revs[n] == RevResult::Converging
        &&& !spec_in_flight(pre.daemon, n)
        &&& !spec_update_failed(pre.daemon, n)
        &&& !pruned.contains(n)
        &&& (forall|m: nat| pruned.contains(m) ==> pre.revs.contains_key(m) && pre.revs[m] != RevResult::Converging)
        &&& post.revs == pre.revs.insert(n, RevResult::Converged).remove_keys(pruned)
        &&& post.cur == n
        &&& post.serves == n
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 15. End a converging revision without promoting `current` (`Revisions.tla` `End`).
pub open spec fn spec_rev_end(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat, outcome: RevResult| {
        &&& pre.leader
        &&& (outcome == RevResult::RolledBack || outcome == RevResult::Abandoned)
        &&& pre.revs.contains_key(n)
        &&& pre.revs[n] == RevResult::Converging
        &&& post.revs == pre.revs.insert(n, outcome)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 16. Prune a stored revision that is neither `current` nor converging (`Revisions.tla` `Discard`).
pub open spec fn spec_rev_discard(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat| {
        &&& pre.revs.contains_key(n)
        &&& n != pre.cur
        &&& pre.revs[n] != RevResult::Converging
        &&& post.revs == pre.revs.remove(n)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 17. Leader crash or restart from stored `current` (`Revisions.tla` `Crash` / `Restart`).
pub open spec fn spec_rev_restart(pre: SpecState, post: SpecState) -> bool {
    ||| {
        // Crash: leader stops running.
        &&& pre.leader
        &&& !post.leader
        &&& post.revs == pre.revs
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& spec_convergence_unchanged(pre, post)
    }
    ||| {
        // Restart: abandon converging revisions and start from `current`.
        &&& !pre.leader
        &&& post.leader
        &&& post.revs == Map::new(
            pre.revs.dom(),
            |n: nat| if pre.revs[n] == RevResult::Converging { RevResult::Abandoned } else { pre.revs[n] },
        )
        &&& post.cur == pre.cur
        &&& post.serves == pre.cur
        &&& spec_convergence_unchanged(pre, post)
    }
}

// -----------------------------------------------------------------------------
// Convergence environment & data-plane steps (`Convergence.tla` for C2, C3, E1-E4)
// -----------------------------------------------------------------------------

/// A rank captures a bucket graph (`Convergence.tla` `Install`).
pub open spec fn spec_env_install(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, b: nat, g: nat| {
        &&& pre.launches.contains(r)
        &&& pre.buckets.contains(b)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.installed == pre.installed.insert(r, pre.installed[r].insert((b, g)))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World begins preparing or enters switching (`Convergence.tla` `Receive` Prepare/Switch).
pub open spec fn spec_env_world_gen_phase(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& {
            ||| {
                // Prepare next generation (strictly larger than numbered).
                &&& pre.eng_gst[w] == GenState::Steady
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Prepared)
                &&& post.eng_next == pre.eng_next.insert(w, pre.eng_numbered[w] + 1)
                &&& post.eng_numbered == pre.eng_numbered.insert(w, pre.eng_numbered[w] + 1)
                &&& post.switching == pre.switching
            }
            ||| {
                // Begin bucket-by-bucket switch.
                &&& pre.eng_gst[w] == GenState::Prepared
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Switching)
                &&& post.eng_next == pre.eng_next
                &&& post.eng_numbered == pre.eng_numbered
                &&& post.switching == pre.switching.insert(w, Set::empty())
            }
            ||| {
                // End switch once all buckets switched.
                &&& pre.eng_gst[w] == GenState::Switching
                &&& pre.switching[w] == pre.buckets
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Trial)
                &&& post.eng_next == pre.eng_next
                &&& post.eng_numbered == pre.eng_numbered
                &&& post.switching == pre.switching
            }
        }
        &&& post.eng_life == pre.eng_life && post.eng_gen == pre.eng_gen
        &&& post.stream == pre.stream && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World switches bucket `b` once every rank installed `(b, next)` (`Convergence.tla` `SwitchBucket`).
pub open spec fn spec_env_switch_bucket(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat, b: nat|
        #![trigger pre.worlds.contains(w), pre.buckets.contains(b)]
    {
        let g = pre.eng_next[w];
        &&& pre.worlds.contains(w) && pre.buckets.contains(b)
        &&& pre.eng_gst[w] == GenState::Switching
        &&& !pre.switching[w].contains(b)
        &&& forall|r: nat| pre.launches.contains(r) && pre.head_of[r] == w
            ==> pre.installed[r].contains((b, g))
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.switching == pre.switching.insert(w, pre.switching[w].insert(b))
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Bucket { bucket: b, generation: g }))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World commits after `CommitDecided` (`Convergence.tla` `Receive` Commit).
pub open spec fn spec_env_commit_world(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& pre.eng_gst[w] == GenState::Trial
        &&& spec_commit_decided(pre)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        &&& post.eng_gen == pre.eng_gen.insert(w, pre.eng_next[w])
        &&& post.eng_next == pre.eng_next.insert(w, 0)
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Release { generation: pre.eng_gen[w] }))
        &&& post.eng_life == pre.eng_life && post.eng_numbered == pre.eng_numbered
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World rolls back a generation (`Convergence.tla` `Receive` Rollback / `GoesBack`).
pub open spec fn spec_env_rollback_world(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& (pre.eng_gst[w] == GenState::Switching || pre.eng_gst[w] == GenState::Trial)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        &&& post.eng_next == pre.eng_next.insert(w, 0)
        &&& post.stream == pre.stream.insert(
            w,
            pre.stream[w].push(StreamJob::Rollback { generation: pre.eng_next[w], kept: pre.eng_gen[w] }),
        )
        &&& post.eng_life == pre.eng_life && post.eng_gen == pre.eng_gen
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Scheduler appends a batch to its world stream (`Convergence.tla` `Batch`).
pub open spec fn spec_env_batch(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat, b: nat| {
        &&& pre.worlds.contains(w) && pre.buckets.contains(b)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Batch { bucket: b }))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Rank `r` executes the next job/batch in its world's stream (`Convergence.tla` `Run`).
pub open spec fn spec_env_run_rank(pre: SpecState, post: SpecState, r: nat) -> bool {
    let w = pre.head_of[r];
    let i = pre.pos[r];
    let j = pre.stream[w][i as int];
    &&& pre.launches.contains(r)
    &&& i < pre.stream[w].len()
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.pos == pre.pos.insert(r, i + 1)
    &&& match j {
        StreamJob::Batch { bucket } => {
            let g = pre.graph[r][bucket];
            &&& post.ran == pre.ran.insert(BatchRun { world: w, index: i, rank: r, generation: g })
            &&& post.misrun == (pre.misrun || !pre.installed[r].contains((bucket, g)) || pre.released[r].contains(g))
            &&& post.graph == pre.graph
            &&& post.released == pre.released
        }
        StreamJob::Bucket { bucket, generation } => {
            &&& post.graph == pre.graph.insert(r, pre.graph[r].insert(bucket, generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun && post.released == pre.released
        }
        StreamJob::Rollback { generation, kept } => {
            &&& post.graph == pre.graph.insert(r, Map::new(pre.buckets, |_b: nat| kept))
            &&& post.released == pre.released.insert(r, pre.released[r].insert(generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun
        }
        StreamJob::Release { generation } => {
            &&& post.released == pre.released.insert(r, pre.released[r].insert(generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun && post.graph == pre.graph
        }
        _ => {
            &&& post.ran == pre.ran && post.misrun == pre.misrun
            &&& post.graph == pre.graph && post.released == pre.released
        }
    }
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.installed == pre.installed && post.switching == pre.switching
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
    &&& post.reqs == pre.reqs && post.route == pre.route
    &&& post.served_epoch == pre.served_epoch && post.role == pre.role
    &&& post.misread == pre.misread && post.late == pre.late
}

/// Rank executes the next job/batch in its world's stream (`Convergence.tla` `Run`).
pub open spec fn spec_env_run(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat| #[trigger] pre.launches.contains(r) && spec_env_run_rank(pre, post, r)
}

pub open spec fn spec_env_arrive_with(
    pre: SpecState,
    post: SpecState,
    q: nat,
    r: nat,
    l: nat,
    k: nat,
    keep: bool,
) -> bool {
    let e = pre.route[r];
    let h = pre.host_of[l];
    let expected = if keep { PageContent::Mixed } else { PageContent::EpochContent { seed: pre.seed[e] } };
    &&& pre.requests.contains(q) && pre.replicas.contains(r) && pre.launches.contains(l)
    &&& (pre.reqs[q].st == ReqState::Idle || pre.reqs[q].st == ReqState::Migrating)
    &&& pre.replica_of[l] == r && pre.epoch_of[l] == e
    &&& pre.eng_life[l] == EngLife::Serving
    &&& pre.pages.contains_key((h, k))
    &&& pre.pages[(h, k)].owners.contains(e)
    &&& pre.pages[(h, k)].holder.is_none()
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.late == (pre.late || pre.rolled_targets.contains(l))
    &&& post.misread == pre.misread
    &&& post.pages == pre.pages.insert((h, k), SpecPage {
        owners: pre.pages[(h, k)].owners,
        holder: Some(q),
        content: expected,
        key: PageContent::None,
    })
    &&& post.reqs == pre.reqs.insert(q, SpecReq {
        st: ReqState::Running,
        replica: r,
        epoch: e,
        engine: l,
        host: h,
        page: k,
        keep,
        was: pre.reqs[q].epoch,
    })
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.pos == pre.pos && post.graph == pre.graph
    &&& post.installed == pre.installed && post.released == pre.released
    &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
}

/// Request arrives on a serving engine of its replica's routed epoch (`Convergence.tla` `Arrive`).
pub open spec fn spec_env_arrive(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat, r: nat, l: nat, k: nat|
        #![trigger pre.requests.contains(q), pre.replicas.contains(r), pre.launches.contains(l), pre.pages.contains_key((pre.host_of[l], k))]
        spec_env_arrive_with(pre, post, q, r, l, k, true)
        || spec_env_arrive_with(pre, post, q, r, l, k, false)
}

/// Running request decodes, reading its held page (`Convergence.tla` `Decode`).
pub open spec fn spec_env_decode(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat|
        #![trigger pre.requests.contains(q)]
    {
        let x = pre.reqs[q];
        &&& pre.requests.contains(q)
        &&& x.st == ReqState::Running
        &&& (pre.eng_life[x.engine] == EngLife::Serving || pre.eng_life[x.engine] == EngLife::Draining)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.misread == (
            pre.misread
            || pre.pages[(x.host, x.page)].content != spec_expected_content(pre.seed, x)
            || pre.pages[(x.host, x.page)].holder != Some(q)
        )
        &&& post.late == (pre.late || pre.rolled_targets.contains(x.engine))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
    }
}

pub open spec fn spec_env_finish_or_migrate_with(
    pre: SpecState,
    post: SpecState,
    q: nat,
    next_st: ReqState,
) -> bool {
    let x = pre.reqs[q];
    let new_key = if x.keep { PageContent::None } else { PageContent::EpochContent { seed: pre.seed[x.epoch] } };
    &&& pre.requests.contains(q)
    &&& x.st == ReqState::Running
    &&& (next_st == ReqState::Done || next_st == ReqState::Migrating)
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.reqs == pre.reqs.insert(q, SpecReq { st: next_st, ..x })
    &&& post.pages == pre.pages.insert((x.host, x.page), SpecPage {
        holder: None,
        key: new_key,
        ..pre.pages[(x.host, x.page)]
    })
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.pos == pre.pos && post.graph == pre.graph
    &&& post.installed == pre.installed && post.released == pre.released
    &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
    &&& post.misread == pre.misread && post.late == pre.late
}

/// Running request finishes or migrates (`Convergence.tla` `Finish` / `Migrate`).
pub open spec fn spec_env_finish_or_migrate(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat|
        #![trigger pre.requests.contains(q)]
        spec_env_finish_or_migrate_with(pre, post, q, ReqState::Done)
        || spec_env_finish_or_migrate_with(pre, post, q, ReqState::Migrating)
}

/// Draining engine gives back an unheld page (`Convergence.tla` `GiveBack`).
pub open spec fn spec_env_give_back(pre: SpecState, post: SpecState) -> bool {
    exists|l: nat, k: nat|
        #![trigger pre.launches.contains(l), pre.pages.contains_key((pre.host_of[l], k))]
    {
        let h = pre.host_of[l];
        let e = pre.epoch_of[l];
        let pg = pre.pages[(h, k)];
        let new_owners = pg.owners.remove(e);
        let new_pg = if new_owners.is_empty() {
            SpecPage { owners: Set::empty(), holder: None, content: pg.content, key: PageContent::None }
        } else {
            SpecPage { owners: new_owners, ..pg }
        };
        &&& pre.launches.contains(l) && pre.eng_life[l] == EngLife::Draining
        &&& pre.pages.contains_key((h, k))
        &&& pg.owners.contains(e) && pg.holder.is_none()
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.pages == pre.pages.insert((h, k), new_pg)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// One replica follows the served epoch (`Convergence.tla` `Follow`; establishes E2, E3, E4).
pub open spec fn spec_env_follow(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, e: nat| {
        &&& pre.replicas.contains(r)
        &&& pre.seed.contains_key(e)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.route == pre.route.insert(r, e)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// One replica switches its role (`Convergence.tla` `RoleSwitch`; establishes E1).
pub open spec fn spec_env_role_switch(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, new_role: nat| {
        &&& pre.replicas.contains(r)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.role == pre.role.insert(r, new_role)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.route == pre.route && post.served_epoch == pre.served_epoch
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Disjunction of all convergence environment steps.
pub open spec fn spec_env_step(pre: SpecState, post: SpecState) -> bool {
    ||| spec_env_install(pre, post)
    ||| spec_env_world_gen_phase(pre, post)
    ||| spec_env_switch_bucket(pre, post)
    ||| spec_env_commit_world(pre, post)
    ||| spec_env_rollback_world(pre, post)
    ||| spec_env_batch(pre, post)
    ||| spec_env_run(pre, post)
    ||| spec_env_arrive(pre, post)
    ||| spec_env_decode(pre, post)
    ||| spec_env_finish_or_migrate(pre, post)
    ||| spec_env_give_back(pre, post)
    ||| spec_env_follow(pre, post)
    ||| spec_env_role_switch(pre, post)
}

/// 18. Full next-state relation (`Updater.tla` + `Revisions.tla` + `Convergence.tla` `Next` + stutter).
pub open spec fn spec_next(pre: SpecState, post: SpecState) -> bool {
    ||| post == pre
    ||| spec_start_generation(pre, post)
    ||| spec_start_epoch(pre, post)
    ||| spec_prepare(pre, post)
    ||| spec_switch(pre, post)
    ||| spec_begin_trial(pre, post)
    ||| spec_commit(pre, post)
    ||| spec_rollback(pre, post)
    ||| spec_abandon(pre, post)
    ||| spec_threshold(pre, post)
    ||| spec_engine_event(pre, post)
    ||| spec_node_reply(pre, post)
    ||| spec_tick(pre, post)
    ||| spec_rev_begin(pre, post)
    ||| spec_rev_converge(pre, post)
    ||| spec_rev_end(pre, post)
    ||| spec_rev_discard(pre, post)
    ||| spec_rev_restart(pre, post)
    ||| spec_env_step(pre, post)
}

// =============================================================================
// Inductive & Safety Proof Lemmas (small modular proofs for fast Z3)
// =============================================================================

proof fn lemma_graph_at_prefix(s: Seq<StreamJob>, j: StreamJob, k: nat, buckets: Set<nat>)
    requires
        k <= s.len(),
    ensures
        spec_graph_at(s.push(j), k, buckets) =~= spec_graph_at(s, k, buckets),
    decreases k,
{
    if k > 0 {
        lemma_graph_at_prefix(s, j, (k - 1) as nat, buckets);
        assert(s.push(j)[k - 1] == s[k - 1]);
    }
}

proof fn lemma_released_at_prefix(s: Seq<StreamJob>, j: StreamJob, k: nat)
    requires
        k <= s.len(),
    ensures
        spec_released_at(s.push(j), k) =~= spec_released_at(s, k),
    decreases k,
{
    if k > 0 {
        lemma_released_at_prefix(s, j, (k - 1) as nat);
        assert(s.push(j)[k - 1] == s[k - 1]);
    }
}

proof fn lemma_released_at_step(s: Seq<StreamJob>, k: nat)
    requires
        k < s.len(),
    ensures
        match s[k as int] {
            StreamJob::Rollback { generation, .. } => spec_released_at(s, k + 1) =~= spec_released_at(s, k).insert(generation),
            StreamJob::Release { generation } => spec_released_at(s, k + 1) =~= spec_released_at(s, k).insert(generation),
            _ => spec_released_at(s, k + 1) =~= spec_released_at(s, k),
        },
{
}

proof fn lemma_released_at_contains_iff(s: Seq<StreamJob>, k: nat, g: nat)
    requires
        k <= s.len(),
    ensures
        spec_released_at(s, k).contains(g) <==> exists|idx: int|
            0 <= idx < k && match #[trigger] s[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            },
    decreases k,
{
    if k > 0 {
        lemma_released_at_contains_iff(s, (k - 1) as nat, g);
        if spec_released_at(s, k).contains(g) {
            if !spec_released_at(s, (k - 1) as nat).contains(g) {
                assert(0 <= (k - 1) < k);
            } else {
                let idx = choose|idx: int| 0 <= idx < (k - 1) && match #[trigger] s[idx] {
                    StreamJob::Rollback { generation, .. } => generation == g,
                    StreamJob::Release { generation } => generation == g,
                    _ => false,
                };
                assert(0 <= idx < k);
            }
        }
        if exists|idx: int| 0 <= idx < k && match #[trigger] s[idx] {
            StreamJob::Rollback { generation, .. } => generation == g,
            StreamJob::Release { generation } => generation == g,
            _ => false,
        } {
            let idx = choose|idx: int| 0 <= idx < k && match #[trigger] s[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            };
            if idx < k - 1 {
                assert(spec_released_at(s, (k - 1) as nat).contains(g));
            } else {
                assert(idx == k - 1);
            }
        }
    }
}

proof fn lemma_ended_append_preserves_not_failed(
    ended: Seq<(u64, Stage)>,
    n: u64,
    st: Stage,
    cur: nat,
)
    requires
        n as nat != cur,
        !exists|k: int| 0 <= k < ended.len() && (#[trigger] ended[k]).0 as nat == cur
            && (ended[k].1 == Stage::RolledBack || ended[k].1 == Stage::Abandoned),
    ensures
        !exists|k: int| 0 <= k < spec_ended_append(ended, (n, st)).len()
            && (#[trigger] spec_ended_append(ended, (n, st))[k]).0 as nat == cur
            && (spec_ended_append(ended, (n, st))[k].1 == Stage::RolledBack
                || spec_ended_append(ended, (n, st))[k].1 == Stage::Abandoned),
{
    let app = spec_ended_append(ended, (n, st));
    if exists|k: int| 0 <= k < app.len() && (#[trigger] app[k]).0 as nat == cur
        && (app[k].1 == Stage::RolledBack || app[k].1 == Stage::Abandoned)
    {
        let k = choose|k: int| 0 <= k < app.len() && (#[trigger] app[k]).0 as nat == cur
            && (app[k].1 == Stage::RolledBack || app[k].1 == Stage::Abandoned);
        let trimmed = if ended.len() == ENDED_KEPT {
            ended.subrange(1, ended.len() as int)
        } else {
            ended
        };
        if k == trimmed.len() {
            assert(app[k] == (n, st));
            assert(false);
        } else if ended.len() == ENDED_KEPT {
            assert(app[k] == ended[k + 1]);
            assert(false);
        } else {
            assert(app[k] == ended[k]);
            assert(false);
        }
    }
}

/// Proof that `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: SpecState)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
{
    assert(spec_updater_inv(s.daemon));
    assert forall|w: nat| #[trigger] s.worlds.contains(w) implies spec_world_stream_inv(s, w) by {
        assert(s.launches.contains(w));
        let st = s.stream[w];
        assert(st.len() == 0);
        assert(spec_released_at(st, 0) == Set::<nat>::empty());
        assert forall|b: nat| #[trigger] s.buckets.contains(b) implies spec_graph_at(st, 0, s.buckets)[b] == s.eng_gen[w] by {
            assert(spec_graph_at(st, 0, s.buckets) == Map::new(s.buckets, |_b: nat| 1nat));
        };
        assert forall|k: nat, b: nat|
            #![trigger spec_graph_at(st, k, s.buckets)[b]]
            k <= 0 && s.buckets.contains(b) implies {
                let g = spec_graph_at(st, k, s.buckets)[b];
                !spec_released_at(st, k).contains(g)
                && forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                    ==> s.installed[r].contains((b, g))
            } by {
            assert(k == 0);
            assert(spec_graph_at(st, 0, s.buckets)[b] == 1nat);
        };
    };
    assert forall|l: nat| #[trigger] s.launches.contains(l) implies {
        s.graph[l] == spec_graph_at(s.stream[s.head_of[l]], s.pos[l], s.buckets)
        && s.released[l] == spec_released_at(s.stream[s.head_of[l]], s.pos[l])
    } by {
        let w = s.head_of[l];
        assert(s.pos[l] == 0);
        assert(s.graph[l] =~= spec_graph_at(s.stream[w], 0, s.buckets));
        assert(s.released[l] =~= spec_released_at(s.stream[w], 0));
    };
}

/// Helper lemma: any daemon-only step preserving `spec_updater_inv`, `active.number != cur`,
/// `CurrentCommitted`, and `commit_decided` latch preserves `spec_inv`.
proof fn lemma_daemon_only_preserves_inv(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_unchanged(pre, post),
        spec_updater_inv(post.daemon),
        pre.cur != 0 ==> match post.daemon.active {
            Some(u) => u.number as nat != pre.cur,
            None => true,
        },
        spec_current_committed(post),
        pre.commit_decided ==> post.commit_decided,
        spec_commit_decided(post) ==> post.commit_decided,
    ensures
        spec_inv(post),
{
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        let st = post.stream[w];
        assert(st == pre.stream[w]);
        assert forall|i: int| 0 <= i < st.len() implies match #[trigger] st[i] {
            StreamJob::Bucket { bucket, generation } =>
                post.buckets.contains(bucket)
                && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w
                    ==> post.installed[r].contains((bucket, generation)),
            StreamJob::Rollback { kept, .. } =>
                forall|r: nat, b: nat| post.launches.contains(r) && post.head_of[r] == w && post.buckets.contains(b)
                    ==> post.installed[r].contains((b, kept)),
            StreamJob::Batch { bucket } => post.buckets.contains(bucket),
            StreamJob::Release { .. } => spec_commit_decided(post),
            _ => true,
        } by {
            match st[i] {
                StreamJob::Release { .. } => {
                    assert(spec_commit_decided(pre));
                    assert(pre.commit_decided);
                    assert(post.commit_decided);
                }
                _ => {}
            }
        };
    };
}

proof fn lemma_step_daemon_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_generation(pre, post)
            || spec_start_epoch(pre, post)
            || spec_prepare(pre, post)
            || spec_switch(pre, post)
            || spec_begin_trial(pre, post)
            || spec_commit(pre, post)
            || spec_rollback(pre, post)
            || spec_abandon(pre, post)
            || spec_threshold(pre, post)
            || spec_engine_event(pre, post)
            || spec_node_reply(pre, post)
            || spec_tick(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    assert(pre.cur != 0 ==> match post.daemon.active {
        Some(u) => u.number as nat != pre.cur,
        None => true,
    });
    assert(spec_current_committed(post)) by {
        if post.cur != 0 {
            if post.daemon.ended != pre.daemon.ended {
                let u = pre.daemon.active.unwrap();
                assert(u.number as nat != pre.cur);
                if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Committed)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Committed, pre.cur);
                } else if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::RolledBack)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::RolledBack, pre.cur);
                } else {
                    assert(post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Abandoned)));
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Abandoned, pre.cur);
                }
            }
        }
    };
    assert(pre.commit_decided ==> post.commit_decided);
    assert(spec_commit_decided(post) ==> post.commit_decided) by {
        if spec_commit_decided(post) && !post.commit_decided {
            if spec_start_generation(pre, post)
                || spec_start_epoch(pre, post)
                || spec_prepare(pre, post)
                || spec_begin_trial(pre, post)
            {
                assert(post.daemon.ended == pre.daemon.ended);
                assert(spec_commit_decided(pre));
                assert(pre.commit_decided);
            }
        }
    };
    lemma_daemon_only_preserves_inv(pre, post);
}

proof fn lemma_step_rev_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_rev_begin(pre, post)
            || spec_rev_converge(pre, post)
            || spec_rev_end(pre, post)
            || spec_rev_discard(pre, post)
            || spec_rev_restart(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_convergence_unchanged(pre, post));
    assert(spec_current_converged(post));
    assert(spec_current_committed(post));
    assert(spec_serves_current(post));
    assert(post.cur != 0 ==> match post.daemon.active {
        Some(u) => u.number as nat != post.cur,
        None => true,
    }) by {
        if spec_rev_converge(pre, post) {
            assert(!spec_in_flight(pre.daemon, post.cur));
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
    };
}

proof fn lemma_step_env_stream_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_install(pre, post)
            || spec_env_world_gen_phase(pre, post)
            || spec_env_switch_bucket(pre, post)
            || spec_env_commit_world(pre, post)
            || spec_env_rollback_world(pre, post)
            || spec_env_batch(pre, post)
            || spec_env_run(pre, post),
    ensures
        spec_inv(post),
{
    if spec_env_install(pre, post) {
        let (r0, b0, g0) = choose|r: nat, b: nat, g: nat| {
            pre.launches.contains(r) && pre.buckets.contains(b)
            && post.installed == pre.installed.insert(r, pre.installed[r].insert((b, g)))
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
        };
    } else if spec_env_world_gen_phase(pre, post) {
        let w0 = choose|w: nat| pre.worlds.contains(w) && (
            (pre.eng_gst[w] == GenState::Steady
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Prepared)
                && post.eng_next == pre.eng_next.insert(w, pre.eng_numbered[w] + 1)
                && post.eng_numbered == pre.eng_numbered.insert(w, pre.eng_numbered[w] + 1)
                && post.switching == pre.switching)
            || (pre.eng_gst[w] == GenState::Prepared
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Switching)
                && post.eng_next == pre.eng_next
                && post.eng_numbered == pre.eng_numbered
                && post.switching == pre.switching.insert(w, Set::empty()))
            || (pre.eng_gst[w] == GenState::Switching
                && pre.switching[w] == pre.buckets
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Trial)
                && post.eng_next == pre.eng_next
                && post.eng_numbered == pre.eng_numbered
                && post.switching == pre.switching)
        );
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
        };
    } else if spec_env_switch_bucket(pre, post) {
        let (w0, b0) = choose|w: nat, b: nat|
            pre.worlds.contains(w) && pre.buckets.contains(b)
            && pre.eng_gst[w] == GenState::Switching
            && !pre.switching[w].contains(b)
            && (forall|r: nat| pre.launches.contains(r) && pre.head_of[r] == w
                ==> pre.installed[r].contains((b, pre.eng_next[w])))
            && post.switching == pre.switching.insert(w, pre.switching[w].insert(b))
            && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Bucket { bucket: b, generation: pre.eng_next[w] }));
        let old_st = pre.stream[w0];
        let job = StreamJob::Bucket { bucket: b0, generation: pre.eng_next[w0] };
        let new_st = old_st.push(job);
        assert(spec_world_stream_inv(pre, w0));
        lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
        lemma_released_at_prefix(old_st, job, old_st.len());
        lemma_released_at_step(new_st, old_st.len());
        assert forall|l: nat| post.launches.contains(l) implies {
            post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
            && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
        } by {
            if post.head_of[l] == w0 {
                lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
                lemma_released_at_prefix(old_st, job, pre.pos[l]);
            }
        };
        assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
            post.worlds.contains(x.world)
            && x.index < post.stream[x.world].len()
            && match post.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } =>
                    post.buckets.contains(bucket)
                    && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
                _ => false,
            }
        } by {
            if x.world == w0 {
                lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
            }
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
            if w == w0 {
                assert forall|k: nat, b: nat|
                    #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                    k <= new_st.len() && post.buckets.contains(b) implies {
                        let g = spec_graph_at(new_st, k, post.buckets)[b];
                        !spec_released_at(new_st, k).contains(g)
                        && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                            ==> post.installed[r].contains((b, g))
                    } by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        lemma_released_at_prefix(old_st, job, k);
                    } else {
                        assert(k == old_st.len() + 1);
                        assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()));
                        if b == b0 {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                        } else {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == spec_graph_at(old_st, old_st.len(), pre.buckets)[b]);
                        }
                    }
                };
                if post.rolled_at[w0] != 0 {
                    assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                        implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                    by {
                        if k <= old_st.len() {
                            lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        } else {
                            assert(k == old_st.len() + 1);
                            if b == b0 {
                                assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                            } else {
                                assert(spec_graph_at(new_st, k, post.buckets)[b] == spec_graph_at(old_st, old_st.len(), pre.buckets)[b]);
                            }
                        }
                    };
                }
            }
        };
    } else if spec_env_commit_world(pre, post) {
        let w0 = choose|w: nat| {
            pre.worlds.contains(w) && pre.eng_gst[w] == GenState::Trial && spec_commit_decided(pre)
            && post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
            && post.eng_gen == pre.eng_gen.insert(w, pre.eng_next[w])
            && post.eng_next == pre.eng_next.insert(w, 0)
            && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Release { generation: pre.eng_gen[w] }))
        };
        let old_st = pre.stream[w0];
        let job = StreamJob::Release { generation: pre.eng_gen[w0] };
        let new_st = old_st.push(job);
        assert(spec_world_stream_inv(pre, w0));
        lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
        lemma_released_at_prefix(old_st, job, old_st.len());
        lemma_released_at_step(new_st, old_st.len());
        assert forall|l: nat| post.launches.contains(l) implies {
            post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
            && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
        } by {
            if post.head_of[l] == w0 {
                lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
                lemma_released_at_prefix(old_st, job, pre.pos[l]);
            }
        };
        assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
            post.worlds.contains(x.world)
            && x.index < post.stream[x.world].len()
            && match post.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } =>
                    post.buckets.contains(bucket)
                    && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
                _ => false,
            }
        } by {
            if x.world == w0 {
                lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
            }
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
            if w == w0 {
                assert forall|k: nat, b: nat|
                    #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                    k <= new_st.len() && post.buckets.contains(b) implies {
                        let g = spec_graph_at(new_st, k, post.buckets)[b];
                        !spec_released_at(new_st, k).contains(g)
                        && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                            ==> post.installed[r].contains((b, g))
                    } by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        lemma_released_at_prefix(old_st, job, k);
                    } else {
                        assert(k == old_st.len() + 1);
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                        assert(pre.eng_gen[w0] < pre.eng_next[w0]);
                        assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()).insert(pre.eng_gen[w0]));
                    }
                };
                if post.rolled_at[w0] != 0 {
                    assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                        implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                    by {
                        if k <= old_st.len() {
                            lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        } else {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                        }
                    };
                }
            }
        };
    } else if spec_env_rollback_world(pre, post) {
        let w0 = choose|w: nat| {
            pre.worlds.contains(w)
            && (pre.eng_gst[w] == GenState::Switching || pre.eng_gst[w] == GenState::Trial)
            && post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
            && post.eng_next == pre.eng_next.insert(w, 0)
            && post.stream == pre.stream.insert(
                w,
                pre.stream[w].push(StreamJob::Rollback { generation: pre.eng_next[w], kept: pre.eng_gen[w] }),
            )
        };
        let old_st = pre.stream[w0];
        let job = StreamJob::Rollback { generation: pre.eng_next[w0], kept: pre.eng_gen[w0] };
        let new_st = old_st.push(job);
        assert(spec_world_stream_inv(pre, w0));
        lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
        lemma_released_at_prefix(old_st, job, old_st.len());
        lemma_released_at_step(new_st, old_st.len());
        assert forall|l: nat| post.launches.contains(l) implies {
            post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
            && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
        } by {
            if post.head_of[l] == w0 {
                lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
                lemma_released_at_prefix(old_st, job, pre.pos[l]);
            }
        };
        assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
            post.worlds.contains(x.world)
            && x.index < post.stream[x.world].len()
            && match post.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } =>
                    post.buckets.contains(bucket)
                    && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
                _ => false,
            }
        } by {
            if x.world == w0 {
                lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
            }
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
            if w == w0 {
                assert forall|k: nat, b: nat|
                    #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                    k <= new_st.len() && post.buckets.contains(b) implies {
                        let g = spec_graph_at(new_st, k, post.buckets)[b];
                        !spec_released_at(new_st, k).contains(g)
                        && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                            ==> post.installed[r].contains((b, g))
                    } by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        lemma_released_at_prefix(old_st, job, k);
                    } else {
                        assert(k == old_st.len() + 1);
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_gen[w0]);
                        assert(pre.eng_gen[w0] < pre.eng_next[w0]);
                        assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()).insert(pre.eng_next[w0]));
                    }
                };
                if post.rolled_at[w0] != 0 {
                    assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                        implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                    by {
                        if k <= old_st.len() {
                            lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        } else {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_gen[w0]);
                        }
                    };
                }
            }
        };
    } else if spec_env_batch(pre, post) {
        let (w0, b0) = choose|w: nat, b: nat| {
            pre.worlds.contains(w) && pre.buckets.contains(b)
            && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Batch { bucket: b }))
        };
        let old_st = pre.stream[w0];
        let job = StreamJob::Batch { bucket: b0 };
        let new_st = old_st.push(job);
        assert(spec_world_stream_inv(pre, w0));
        lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
        lemma_released_at_prefix(old_st, job, old_st.len());
        lemma_released_at_step(new_st, old_st.len());
        assert forall|l: nat| post.launches.contains(l) implies {
            post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
            && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
        } by {
            if post.head_of[l] == w0 {
                lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
                lemma_released_at_prefix(old_st, job, pre.pos[l]);
            }
        };
        assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
            post.worlds.contains(x.world)
            && x.index < post.stream[x.world].len()
            && match post.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } =>
                    post.buckets.contains(bucket)
                    && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
                _ => false,
            }
        } by {
            if x.world == w0 {
                lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
            }
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
            if w == w0 {
                assert forall|k: nat, b: nat|
                    #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                    k <= new_st.len() && post.buckets.contains(b) implies {
                        let g = spec_graph_at(new_st, k, post.buckets)[b];
                        !spec_released_at(new_st, k).contains(g)
                        && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                            ==> post.installed[r].contains((b, g))
                    } by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        lemma_released_at_prefix(old_st, job, k);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets) =~= spec_graph_at(old_st, old_st.len(), pre.buckets));
                        assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()));
                    }
                };
                if post.rolled_at[w0] != 0 {
                    assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                        implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                    by {
                        if k <= old_st.len() {
                            lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                        } else {
                            assert(spec_graph_at(new_st, k, post.buckets) =~= spec_graph_at(old_st, old_st.len(), pre.buckets));
                        }
                    };
                }
            }
        };
    } else {
        // spec_env_run
        let r0 = choose|r: nat| pre.launches.contains(r) && spec_env_run_rank(pre, post, r);
        let w = pre.head_of[r0];
        let i = pre.pos[r0];
        let st = pre.stream[w];
        assert(spec_world_stream_inv(pre, w));
        lemma_released_at_step(st, i);
        assert(post.graph[r0] =~= spec_graph_at(st, i + 1, pre.buckets));
        assert(post.released[r0] =~= spec_released_at(st, i + 1));
        match st[i as int] {
            StreamJob::Batch { bucket } => {
                assert(pre.buckets.contains(bucket));
                let g = pre.graph[r0][bucket];
                assert(g == spec_graph_at(st, i, pre.buckets)[bucket]);
                assert(pre.installed[r0].contains((bucket, g)));
                assert(!spec_released_at(st, i).contains(g));
                assert(!pre.released[r0].contains(g));
                assert(!post.misrun);
            }
            _ => {}
        }
        assert forall|w1: nat| post.worlds.contains(w1) implies spec_world_stream_inv(post, w1) by {
            assert(spec_world_stream_inv(pre, w1));
        };
    }
}

proof fn lemma_step_env_block_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_arrive(pre, post)
            || spec_env_decode(pre, post)
            || spec_env_finish_or_migrate(pre, post)
            || spec_env_give_back(pre, post)
            || spec_env_follow(pre, post)
            || spec_env_role_switch(pre, post),
    ensures
        spec_inv(post),
{
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
    };
    if spec_env_arrive(pre, post) {
        let (q0, r0, l0, k0) = choose|q: nat, r: nat, l: nat, k: nat|
            spec_env_arrive_with(pre, post, q, r, l, k, true)
            || spec_env_arrive_with(pre, post, q, r, l, k, false);
        assert(!pre.rolled_targets.contains(l0));
        assert(!post.late);
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.launches.contains(r.engine)
            && r.host == post.host_of[r.engine]
            && r.epoch == post.epoch_of[r.engine]
            && post.seed.contains_key(r.epoch)
            && (post.eng_life[r.engine] == EngLife::Serving || post.eng_life[r.engine] == EngLife::Draining)
            && post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            if q != q0 {
                let r = pre.reqs[q];
                assert(pre.pages[(r.host, r.page)].holder == Some(q));
                assert((r.host, r.page) != (pre.host_of[l0], k0));
            }
        };
    } else if spec_env_finish_or_migrate(pre, post) {
        let q0 = choose|q: nat|
            spec_env_finish_or_migrate_with(pre, post, q, ReqState::Done)
            || spec_env_finish_or_migrate_with(pre, post, q, ReqState::Migrating);
        let x0 = pre.reqs[q0];
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            assert(q != q0);
            let r = pre.reqs[q];
            assert(pre.pages[(r.host, r.page)].holder == Some(q));
            assert(pre.pages[(x0.host, x0.page)].holder == Some(q0));
            assert((r.host, r.page) != (x0.host, x0.page));
        };
    } else if spec_env_give_back(pre, post) {
        let (l0, k0) = choose|l: nat, k: nat|
            pre.launches.contains(l) && pre.eng_life[l] == EngLife::Draining
            && pre.pages.contains_key((pre.host_of[l], k))
            && pre.pages[(pre.host_of[l], k)].owners.contains(pre.epoch_of[l])
            && pre.pages[(pre.host_of[l], k)].holder.is_none()
            && post.pages == pre.pages.insert(
                (pre.host_of[l], k),
                if pre.pages[(pre.host_of[l], k)].owners.remove(pre.epoch_of[l]).is_empty() {
                    SpecPage {
                        owners: Set::empty(),
                        holder: None,
                        content: pre.pages[(pre.host_of[l], k)].content,
                        key: PageContent::None,
                    }
                } else {
                    SpecPage {
                        owners: pre.pages[(pre.host_of[l], k)].owners.remove(pre.epoch_of[l]),
                        ..pre.pages[(pre.host_of[l], k)]
                    }
                },
            );
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            let r = pre.reqs[q];
            assert(pre.pages[(r.host, r.page)].holder == Some(q));
            assert((r.host, r.page) != (pre.host_of[l0], k0));
        };
    }
}

/// Proof that `spec_inv(pre) && spec_next(pre, post) ==> spec_inv(post)`.
pub proof fn lemma_spec_next_preserves_inv(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
{
    if post == pre {
    } else if spec_start_generation(pre, post)
        || spec_start_epoch(pre, post)
        || spec_prepare(pre, post)
        || spec_switch(pre, post)
        || spec_begin_trial(pre, post)
        || spec_commit(pre, post)
        || spec_rollback(pre, post)
        || spec_abandon(pre, post)
        || spec_threshold(pre, post)
        || spec_engine_event(pre, post)
        || spec_node_reply(pre, post)
        || spec_tick(pre, post)
    {
        lemma_step_daemon_actions(pre, post);
    } else if spec_rev_begin(pre, post)
        || spec_rev_converge(pre, post)
        || spec_rev_end(pre, post)
        || spec_rev_discard(pre, post)
        || spec_rev_restart(pre, post)
    {
        lemma_step_rev_actions(pre, post);
    } else if spec_env_install(pre, post)
        || spec_env_world_gen_phase(pre, post)
        || spec_env_switch_bucket(pre, post)
        || spec_env_commit_world(pre, post)
        || spec_env_rollback_world(pre, post)
        || spec_env_batch(pre, post)
        || spec_env_run(pre, post)
    {
        lemma_step_env_stream_actions(pre, post);
    } else {
        lemma_step_env_block_actions(pre, post);
    }
}

/// Proof that `spec_inv` implies C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`).
pub proof fn lemma_spec_inv_implies_c1(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_current_converged(s),
        spec_current_committed(s),
        spec_serves_current(s),
{
}

/// Proof that `spec_inv` implies C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`).
pub proof fn lemma_spec_inv_implies_c2(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_one_generation(s),
        spec_held_graphs(s),
        spec_no_new_after_rollback(s),
        spec_released_after_commit(s),
{
    assert(spec_one_generation(s)) by {
        assert forall|x: BatchRun, y: BatchRun|
            #[trigger] s.ran.contains(x) && #[trigger] s.ran.contains(y)
                && x.world == y.world && x.index == y.index
            implies x.generation == y.generation
        by {
            match s.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } => {
                    assert(x.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]);
                    assert(y.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]);
                }
                _ => { assert(false); }
            }
        };
    };
    assert(spec_no_new_after_rollback(s)) by {
        assert forall|x: BatchRun| #[trigger] s.ran.contains(x) implies {
            s.stream.contains_key(x.world)
            && (forall|j: int| 0 <= j < x.index && j < s.stream[x.world].len() ==> match #[trigger] s.stream[x.world][j] {
                StreamJob::Rollback { generation, .. } => generation != x.generation,
                _ => true,
            })
            && (s.rolled_at.contains_key(x.world) && s.rolled_at[x.world] != 0 && x.index >= s.rolled_at[x.world]
                ==> !s.rolled_gens.contains(x.generation))
        } by {
            assert(spec_world_stream_inv(s, x.world));
            let st = s.stream[x.world];
            match st[x.index as int] {
                StreamJob::Batch { bucket } => {
                    assert(s.buckets.contains(bucket));
                    assert(x.generation == spec_graph_at(st, x.index, s.buckets)[bucket]);
                    assert(!spec_released_at(st, x.index).contains(x.generation));
                    lemma_released_at_contains_iff(st, x.index, x.generation);
                    assert forall|j: int| 0 <= j < x.index && j < st.len() implies match #[trigger] st[j] {
                        StreamJob::Rollback { generation, .. } => generation != x.generation,
                        _ => true,
                    } by {
                        match st[j] {
                            StreamJob::Rollback { generation, .. } => {
                                if generation == x.generation {
                                    assert(0 <= j < x.index);
                                    assert(spec_released_at(st, x.index).contains(x.generation));
                                }
                            }
                            _ => {}
                        }
                    };
                }
                _ => { assert(false); }
            }
        };
    };
    assert(spec_released_after_commit(s)) by {
        assert forall|r: nat, g: nat|
            s.launches.contains(r) && s.released.contains_key(r) && #[trigger] s.released[r].contains(g)
        implies {
            let w = s.head_of[r];
            (s.stream.contains_key(w) && exists|j: int|
                0 <= j < s.stream[w].len() && match #[trigger] s.stream[w][j] {
                    StreamJob::Rollback { generation, .. } => generation == g,
                    _ => false,
                })
            || spec_commit_decided(s)
        } by {
            let w = s.head_of[r];
            assert(spec_world_stream_inv(s, w));
            let st = s.stream[w];
            assert(spec_released_at(st, s.pos[r]).contains(g));
            lemma_released_at_contains_iff(st, s.pos[r], g);
            let idx = choose|idx: int| 0 <= idx < s.pos[r] && match #[trigger] st[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            };
            match st[idx] {
                StreamJob::Rollback { generation, .. } => {
                    assert(generation == g);
                }
                StreamJob::Release { .. } => {
                    assert(spec_commit_decided(s));
                }
                _ => { assert(false); }
            }
        };
    };
}

/// Proof that `spec_inv` implies C3 (`Faithful`, `Holding`).
pub proof fn lemma_spec_inv_implies_c3(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_faithful(s),
        spec_holding(s),
{
}

/// Proof that every step of `spec_next` satisfies E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`,
/// `KeptEpoch`, `OneAtATime`).
pub proof fn lemma_spec_next_implies_e1_to_e4(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_role_only(pre, post),
        spec_switch_moves_no_block(pre, post),
        spec_kept_epoch(pre, post),
        spec_one_at_a_time(pre, post),
{
    if spec_env_follow(pre, post) {
        let (r0, e0) = choose|r: nat, e: nat|
            pre.replicas.contains(r) && pre.seed.contains_key(e) && post.route == pre.route.insert(r, e);
        assert forall|r1: nat, r2: nat|
            pre.replicas.contains(r1) && pre.replicas.contains(r2)
                && pre.route.contains_key(r1) && post.route.contains_key(r1)
                && pre.route.contains_key(r2) && post.route.contains_key(r2)
                && #[trigger] post.route[r1] != pre.route[r1]
                && #[trigger] post.route[r2] != pre.route[r2]
            implies r1 == r2
        by {
            assert(r1 == r0 && r2 == r0);
        };
    }
}

// =============================================================================
// Concrete `Updater` specification view, concrete invariant, and implementation
// =============================================================================

impl Updater {
    /// Abstract view of the current continuation.
    pub closed spec fn spec_continuation(&self) -> SpecContinuation {
        match &self.continuation {
            None => SpecContinuation::None,
            Some(Continuation::CopySources { .. }) => SpecContinuation::CopySources,
            Some(Continuation::SpawnTargets { .. }) => SpecContinuation::SpawnTargets,
            Some(Continuation::ClaimSeq { finish, .. }) => match finish {
                ClaimFinish::Prepare { .. } => SpecContinuation::ClaimPrepare,
                ClaimFinish::Abandon { .. } => SpecContinuation::ClaimAbandon,
                ClaimFinish::Commit { .. } => SpecContinuation::ClaimCommit,
                ClaimFinish::Rollback { .. } => SpecContinuation::ClaimRollback,
            },
        }
    }

    /// Abstract view of an active update.
    closed spec fn spec_active_of(u: &ActiveUpdate) -> SpecActiveUpdate {
        match &u.form {
            ActiveForm::Generation => SpecActiveUpdate {
                number: u.number,
                is_epoch: false,
                digest: u.digest@,
                serving_epoch: u.serving_epoch,
                stage: u.stage,
                back: u.back,
                failed: u.failure.is_some(),
                commit_asked: u.commit_asked,
                rollback_asked: u.rollback_asked.is_some(),
                switch_began: u.switch_began_ns.is_some(),
                trial_began: u.trial_began_ns.is_some(),
                nodes_len: u.nodes@.len(),
                acked: u.acknowledged@.to_set(),
                target_epoch: u.serving_epoch,
                launches_len: 0,
                targets_len: 0,
                parked: Set::empty(),
                serving: Set::empty(),
                draining: false,
                drained: Set::empty(),
                targets_draining: false,
                target_left: Set::empty(),
                previous_stopped: false,
                previous_exited: Set::empty(),
                weights_kept: Set::empty(),
                relaunch_due: Set::empty(),
                claimed: false,
            },
            ActiveForm::Epoch(t) => SpecActiveUpdate {
                number: u.number,
                is_epoch: true,
                digest: u.digest@,
                serving_epoch: u.serving_epoch,
                stage: u.stage,
                back: u.back,
                failed: u.failure.is_some(),
                commit_asked: u.commit_asked,
                rollback_asked: u.rollback_asked.is_some(),
                switch_began: u.switch_began_ns.is_some(),
                trial_began: u.trial_began_ns.is_some(),
                nodes_len: u.nodes@.len(),
                acked: u.acknowledged@.to_set(),
                target_epoch: t.plan.epoch,
                launches_len: t.plan.launches@.len(),
                targets_len: t.targets@.len(),
                parked: t.parked@.to_set(),
                serving: t.serving@.to_set(),
                draining: t.draining,
                drained: t.drained@.to_set(),
                targets_draining: t.targets_draining,
                target_left: t.target_left@.to_set(),
                previous_stopped: t.previous_stopped,
                previous_exited: t.previous_exited@.to_set(),
                weights_kept: t.weights_kept@.to_set(),
                relaunch_due: t.relaunch_due@.to_set(),
                claimed: t.claimed,
            },
        }
    }

    /// Projection of the concrete [`Updater`] onto its TLA+ abstract view [`SpecUpdater`].
    pub closed spec fn spec_view(&self) -> SpecUpdater {
        SpecUpdater {
            active: match &self.active {
                Some(u) => Some(Self::spec_active_of(u)),
                None => None,
            },
            continuation: self.spec_continuation(),
            trial_observing: self.trial_observing,
            records: records_map(self.records@),
            unavailable: unavail_set(self.unavailable@),
            retire: self.retire@.to_set(),
            ended: self.ended@,
        }
    }

    /// Structural and behavioral invariant of the concrete [`Updater`].
    pub closed spec fn wf(&self) -> bool {
        &&& self.outputs.wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& self.ended@.len() <= ENDED_KEPT
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.active.is_none() ==> self.continuation.is_none()
        &&& match &self.continuation {
            None => true,
            Some(Continuation::CopySources { hosts, next_index, .. }) => *next_index <= hosts@.len(),
            Some(Continuation::SpawnTargets { next_index, launches, .. }) => *next_index < launches@.len(),
            Some(Continuation::ClaimSeq { steps, cursor, .. }) => *cursor < steps@.len(),
        }
        &&& match &self.active {
            None => true,
            Some(u) => {
                &&& (!u.stage.spec_ended() || self.continuation.is_some())
                &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                &&& (self.trial_observing ==> (
                    u.stage == Stage::Trial
                    || (u.stage == Stage::Switching && u.back)
                    || u.stage.spec_ended()
                ))
                &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                &&& match &u.form {
                    ActiveForm::Generation => match &self.continuation {
                        None => true,
                        Some(Continuation::CopySources { .. }) =>
                            !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                        _ => false,
                    },
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& match &self.continuation {
                            None => true,
                            Some(Continuation::SpawnTargets { next_index, launches, .. }) => {
                                &&& !u.back
                                &&& (u.stage == Stage::Preparing || u.stage == Stage::Abandoned)
                                &&& *next_index == t.targets@.len()
                                &&& launches@.len() == t.plan.launches@.len()
                            }
                            Some(Continuation::ClaimSeq { finish, .. }) => match finish {
                                ClaimFinish::Prepare { .. } =>
                                    !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                                ClaimFinish::Abandon { .. } => !u.back && u.stage == Stage::Abandoned,
                                ClaimFinish::Commit { .. } => !u.back && u.stage == Stage::Committed,
                                ClaimFinish::Rollback { .. } => u.back && u.stage == Stage::Switching,
                            },
                            Some(Continuation::CopySources { .. }) => false,
                        }
                    }
                }
            }
        }
    }

    proof fn lemma_wf_implies_spec_inv(&self)
        requires
            self.wf(),
        ensures
            spec_updater_inv(self.spec_view()),
    {
        if let Some(u) = &self.active {
            assert forall|x: usize| #[trigger] u.acknowledged@.to_set().contains(x) implies x < u.nodes@.len() by {
                let i = choose|i: int| 0 <= i < u.acknowledged@.len() && u.acknowledged@[i] == x;
                assert(u.acknowledged@[i] < u.nodes@.len());
            };
            if let ActiveForm::Epoch(t) = &u.form {
                assert forall|x: usize| #[trigger] t.parked@.to_set().contains(x) implies x < t.targets@.len() by {
                    let i = choose|i: int| 0 <= i < t.parked@.len() && t.parked@[i] == x;
                    assert(t.parked@[i] < t.targets@.len());
                };
                assert forall|x: usize| #[trigger] t.serving@.to_set().contains(x) implies x < t.targets@.len() by {
                    let i = choose|i: int| 0 <= i < t.serving@.len() && t.serving@[i] == x;
                    assert(t.serving@[i] < t.targets@.len());
                };
                assert forall|x: usize| #[trigger] t.target_left@.to_set().contains(x) implies x < t.targets@.len() by {
                    let i = choose|i: int| 0 <= i < t.target_left@.len() && t.target_left@[i] == x;
                    assert(t.target_left@[i] < t.targets@.len());
                };
                assert forall|x: usize| #[trigger] t.drained@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.drained@.len() && t.drained@[i] == x;
                    assert(t.drained@[i] < u.nodes@.len());
                };
                assert forall|x: usize| #[trigger] t.previous_exited@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.previous_exited@.len() && t.previous_exited@[i] == x;
                    assert(t.previous_exited@[i] < u.nodes@.len());
                };
                assert forall|x: usize| #[trigger] t.weights_kept@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.weights_kept@.len() && t.weights_kept@[i] == x;
                    assert(t.weights_kept@[i] < u.nodes@.len());
                };
                assert forall|x: usize| #[trigger] t.relaunch_due@.to_set().contains(x) implies x < u.nodes@.len() by {
                    let i = choose|i: int| 0 <= i < t.relaunch_due@.len() && t.relaunch_due@[i] == x;
                    assert(t.relaunch_due@[i] < u.nodes@.len());
                };
            }
        }
    }

    /// Creates an idle updater with no recorded epochs or active update.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_view() == spec_updater_init(),
    {
        let res = Self {
            records: Vec::new(),
            active: None,
            continuation: None,
            trial_observing: false,
            unavailable: Vec::new(),
            retire: Vec::new(),
            ended: Vec::new(),
            outputs: FifoQueue::new(),
        };
        proof {
            assert(records_dom(res.records@) =~= Set::empty());
            assert(records_map(res.records@) =~= Map::empty());
            assert(unavail_set(res.unavailable@) =~= Set::empty());
            assert(res.retire@.to_set() =~= Set::empty());
            assert(res.spec_view() == spec_updater_init());
        }
        res
    }

    /// Inserts or replaces an epoch record.
    pub fn record_epoch(&mut self, epoch: u64, record: EpochRecord)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        records_insert(&mut self.records, epoch, record);
    }

    /// Seeds epochs dropped by earlier updates so the next epoch update's first claim retires them.
    pub fn seed_retire(&mut self, epochs: &[u64])
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        u64_vec_extend(&mut self.retire, epochs);
    }

    /// Epochs queued for retirement by the next epoch update.
    pub fn retiring(&self) -> &[u64] {
        self.retire.as_slice()
    }

    /// Adopts unavailable target marks carried across daemon `exec`.
    pub fn adopt_unavailable(&mut self, marks: Vec<UnavailableMark>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut i: usize = 0;
        while i < marks.len()
            invariant
                0 <= i <= marks@.len(),
                self.wf(),
            decreases marks@.len() - i,
        {
            let m = clone_unavailable_mark(&marks[i]);
            unavail_insert(&mut self.unavailable, m);
            i = i + 1;
        }
    }

    /// Unavailable mark for `digest`, if any.
    pub fn unavailable(&self, digest: &str) -> Option<&UnavailableMark> {
        unavail_get(&self.unavailable, digest)
    }

    /// Whether an update is currently in flight.
    pub fn is_active(&self) -> (res: bool)
        ensures
            res == self.spec_view().active.is_some(),
    {
        self.active.is_some()
    }

    /// Active `(number, stage)` when an update is in flight.
    pub fn in_flight(&self) -> Option<(u64, Stage)> {
        match &self.active {
            Some(u) => Some((u.number, u.stage)),
            None => None,
        }
    }

    /// Whether trial threshold observation is currently armed.
    pub fn trial_observing(&self) -> bool {
        self.trial_observing
    }

    /// Stage of update `number` (in-flight or recently ended).
    pub fn stage_of(&self, number: u64) -> Option<Stage> {
        if let Some(u) = &self.active {
            if u.number == number {
                return Some(u.stage);
            }
        }
        let mut i = self.ended.len();
        while i > 0
            invariant
                0 <= i <= self.ended@.len(),
            decreases i,
        {
            i = i - 1;
            if self.ended[i].0 == number {
                return Some(self.ended[i].1);
            }
        }
        None
    }

    /// Recently completed `(number, stage)` pairs, oldest first.
    pub fn ended_updates(&self) -> &[(u64, Stage)] {
        self.ended.as_slice()
    }

    /// Monotonic deadline (`now_ns`) at which update `number`'s trial ends and auto-commits.
    pub fn trial_ends_ns(&self, number: u64) -> Option<u64> {
        let u = match &self.active {
            Some(u) => u,
            None => return None,
        };
        if u.number != number || !stage_eq(u.stage, Stage::Trial) {
            return None;
        }
        match u.trial_began_ns {
            Some(began) => Some(sat_add(began, u.trial_ns)),
            None => None,
        }
    }

    /// Whether a commit call would currently be accepted (`Preparing`, forward `Switching`, or `Trial`).
    pub fn can_commit(&self) -> bool {
        match &self.active {
            Some(u) => match (u.stage, u.back) {
                (Stage::Preparing, _) | (Stage::Switching, false) | (Stage::Trial, _) => true,
                _ => false,
            },
            None => false,
        }
    }

    /// Monotonic time (`now_ns`) when the active update entered `Switching`, if it stands on `Trial`.
    pub fn trial_switch_began_ns(&self) -> Option<u64> {
        match &self.active {
            Some(u) if stage_eq(u.stage, Stage::Trial) => u.switch_began_ns,
            _ => None,
        }
    }

    /// Snapshot of the currently active update for reports and diagnostics.
    pub fn snapshot(&self) -> Option<UpdateSnapshot>
        requires
            self.wf(),
    {
        match &self.active {
            Some(u) => Some(Self::snapshot_of(u)),
            None => None,
        }
    }

    fn snapshot_of(u: &ActiveUpdate) -> UpdateSnapshot
        requires
            match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(t) => idx_set_wf(t.relaunch_due@, u.nodes@.len()),
            },
    {
        match &u.form {
            ActiveForm::Generation => {
                let mut max_gen: Option<u64> = None;
                let mut i: usize = 0;
                while i < u.nodes.len()
                    invariant
                        0 <= i <= u.nodes@.len(),
                    decreases u.nodes@.len() - i,
                {
                    if let Some(g) = u.nodes[i].generation {
                        max_gen = match max_gen {
                            Some(cur) if cur >= g => Some(cur),
                            _ => Some(g),
                        };
                    }
                    i = i + 1;
                }
                UpdateSnapshot {
                    number: u.number,
                    digest: clone_string(&u.digest),
                    serving_epoch: u.serving_epoch,
                    target_epoch: u.serving_epoch,
                    stage: u.stage,
                    is_epoch: false,
                    back: u.back,
                    failure: clone_opt_failure(&u.failure),
                    commit_asked: u.commit_asked,
                    rollback_asked: u.rollback_asked.is_some(),
                    switch_began_ns: u.switch_began_ns,
                    switched_in_ns: u.switched_in_ns,
                    trial_began_ns: u.trial_began_ns,
                    trial_ns: u.trial_ns,
                    uncompared: clone_string_vec(u.uncompared.as_slice()),
                    claim_failed: clone_opt_string(&u.claim_failed),
                    generation: max_gen,
                    serving_count: u.nodes.len(),
                    target_launch_count: 0,
                    shrink: false,
                    kept: None,
                    host_refused: Vec::new(),
                    moved_bytes: 0,
                    drain_ms: 0,
                    build: None,
                    relaunch_due: BTreeSet::new(),
                }
            }
            ActiveForm::Epoch(t) => {
                let mut shrink = false;
                let mut i: usize = 0;
                while i < u.nodes.len()
                    invariant
                        0 <= i <= u.nodes@.len(),
                    decreases u.nodes@.len() - i,
                {
                    if drains_across(&u.nodes[i], t.targets.as_slice(), t.plan.target_layouts.as_slice()) {
                        shrink = true;
                        break;
                    }
                    i = i + 1;
                }
                let mut relaunch_due: BTreeSet<u64> = BTreeSet::new();
                let mut r: usize = 0;
                while r < t.relaunch_due.len()
                    invariant
                        0 <= r <= t.relaunch_due@.len(),
                        idx_set_wf(t.relaunch_due@, u.nodes@.len()),
                    decreases t.relaunch_due@.len() - r,
                {
                    let idx = t.relaunch_due[r];
                    relaunch_due.insert(u.nodes[idx].launch);
                    r = r + 1;
                }
                UpdateSnapshot {
                    number: u.number,
                    digest: clone_string(&u.digest),
                    serving_epoch: u.serving_epoch,
                    target_epoch: t.plan.epoch,
                    stage: u.stage,
                    is_epoch: true,
                    back: u.back,
                    failure: clone_opt_failure(&u.failure),
                    commit_asked: u.commit_asked,
                    rollback_asked: u.rollback_asked.is_some(),
                    switch_began_ns: u.switch_began_ns,
                    switched_in_ns: u.switched_in_ns,
                    trial_began_ns: u.trial_began_ns,
                    trial_ns: u.trial_ns,
                    uncompared: clone_string_vec(u.uncompared.as_slice()),
                    claim_failed: clone_opt_string(&u.claim_failed),
                    generation: t.generation,
                    serving_count: u.nodes.len(),
                    target_launch_count: t.plan.launches.len(),
                    shrink,
                    kept: Some(t.kept),
                    host_refused: clone_string_vec(t.host_refused.as_slice()),
                    moved_bytes: t.moved_bytes,
                    drain_ms: t.plan.drain_ms,
                    build: clone_opt_string(&t.build),
                    relaunch_due,
                }
            }
        }
    }

    /// Structural invariant check verified by the shared [`crate::harness`] after every step.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation found.
    pub fn check(&self) -> (res: Result<(), String>)
        requires
            self.wf(),
        ensures
            res is Ok,
    {
        if self.trial_observing && self.active.is_none() {
            return Err("trial_observing is armed with no active update".to_owned());
        }
        if let Some(u) = &self.active {
            if u.stage.ended() && self.continuation.is_none() {
                return Err(fmt_ended_active(u.number));
            }
            let mut i: usize = 0;
            while i < u.acknowledged.len()
                invariant
                    0 <= i <= u.acknowledged@.len(),
                    idx_set_wf(u.acknowledged@, u.nodes@.len()),
                decreases u.acknowledged@.len() - i,
            {
                if u.acknowledged[i] >= u.nodes.len() {
                    return Err("acknowledged index out of range".to_owned());
                }
                i = i + 1;
            }
            if let ActiveForm::Epoch(t) = &u.form {
                let mut k: usize = 0;
                while k < t.parked.len()
                    invariant
                        0 <= k <= t.parked@.len(),
                        idx_set_wf(t.parked@, t.targets@.len()),
                    decreases t.parked@.len() - k,
                {
                    if t.parked[k] >= t.targets.len() {
                        return Err("parked index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.serving.len()
                    invariant
                        0 <= k <= t.serving@.len(),
                        idx_set_wf(t.serving@, t.targets@.len()),
                    decreases t.serving@.len() - k,
                {
                    if t.serving[k] >= t.targets.len() {
                        return Err("serving target index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.target_left.len()
                    invariant
                        0 <= k <= t.target_left@.len(),
                        idx_set_wf(t.target_left@, t.targets@.len()),
                    decreases t.target_left@.len() - k,
                {
                    if t.target_left[k] >= t.targets.len() {
                        return Err("target_left index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.drained.len()
                    invariant
                        0 <= k <= t.drained@.len(),
                        idx_set_wf(t.drained@, u.nodes@.len()),
                    decreases t.drained@.len() - k,
                {
                    if t.drained[k] >= u.nodes.len() {
                        return Err("drained index out of range".to_owned());
                    }
                    k = k + 1;
                }
                k = 0;
                while k < t.relaunch_due.len()
                    invariant
                        0 <= k <= t.relaunch_due@.len(),
                        idx_set_wf(t.relaunch_due@, u.nodes@.len()),
                    decreases t.relaunch_due@.len() - k,
                {
                    if t.relaunch_due[k] >= u.nodes.len() {
                        return Err("relaunch_due index out of range".to_owned());
                    }
                    k = k + 1;
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Internal state-machine helpers
    // -------------------------------------------------------------------------

    fn emit(&mut self, output: Output)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        self.outputs.push_back(output);
    }

    fn active_is_ended(&self) -> (res: bool)
        ensures
            res <==> match &self.active {
                Some(u) => u.stage.spec_ended(),
                None => false,
            },
    {
        match &self.active {
            Some(u) => u.stage.ended(),
            None => false,
        }
    }

    fn finish_if_ended(&mut self, now_ns: u64)
        requires
            old(self).outputs.wf(),
            records_wf(old(self).records@),
            unavail_wf(old(self).unavailable@),
            old(self).ended@.len() <= ENDED_KEPT,
            forall|i: int| 0 <= i < old(self).ended@.len() ==> (#[trigger] old(self).ended@[i]).1.spec_ended(),
            old(self).trial_observing ==> old(self).active.is_some(),
            old(self).active.is_none() ==> old(self).continuation.is_none(),
            match &old(self).continuation {
                None => true,
                Some(Continuation::CopySources { hosts, next_index, .. }) => *next_index <= hosts@.len(),
                Some(Continuation::SpawnTargets { next_index, launches, .. }) => *next_index < launches@.len(),
                Some(Continuation::ClaimSeq { steps, cursor, .. }) => *cursor < steps@.len(),
            },
            match &old(self).active {
                None => true,
                Some(u) => {
                    &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                    &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                    &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                    &&& (old(self).trial_observing ==> (
                        u.stage == Stage::Trial
                        || (u.stage == Stage::Switching && u.back)
                        || u.stage.spec_ended()
                    ))
                    &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                    &&& match &u.form {
                        ActiveForm::Generation => match &old(self).continuation {
                            None => true,
                            Some(Continuation::CopySources { .. }) =>
                                !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                            _ => false,
                        },
                        ActiveForm::Epoch(t) => {
                            &&& t.targets@.len() <= t.plan.launches@.len()
                            &&& idx_set_wf(t.parked@, t.targets@.len())
                            &&& idx_set_wf(t.serving@, t.targets@.len())
                            &&& idx_set_wf(t.target_left@, t.targets@.len())
                            &&& idx_set_wf(t.drained@, u.nodes@.len())
                            &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                            &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                            &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                            &&& records_dom(old(self).records@).contains(t.plan.epoch)
                            &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                            &&& match &old(self).continuation {
                                None => true,
                                Some(Continuation::SpawnTargets { next_index, launches, .. }) => {
                                    &&& !u.back
                                    &&& (u.stage == Stage::Preparing || u.stage == Stage::Abandoned)
                                    &&& *next_index == t.targets@.len()
                                    &&& launches@.len() == t.plan.launches@.len()
                                }
                                Some(Continuation::ClaimSeq { finish, .. }) => match finish {
                                    ClaimFinish::Prepare { .. } =>
                                        !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                                    ClaimFinish::Abandon { .. } => !u.back && u.stage == Stage::Abandoned,
                                    ClaimFinish::Commit { .. } => !u.back && u.stage == Stage::Committed,
                                    ClaimFinish::Rollback { .. } => u.back && u.stage == Stage::Switching,
                                },
                                Some(Continuation::CopySources { .. }) => false,
                            }
                        }
                    }
                }
            },
        ensures
            final(self).wf(),
            final(self).records == old(self).records,
            match &old(self).active {
                Some(u) if old(self).continuation.is_none() && u.stage.spec_ended() => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, u.stage))
                }
                _ => {
                    &&& final(self).active == old(self).active
                    &&& final(self).continuation == old(self).continuation
                    &&& final(self).trial_observing == old(self).trial_observing
                    &&& final(self).unavailable == old(self).unavailable
                    &&& final(self).retire == old(self).retire
                    &&& final(self).ended == old(self).ended
                    &&& final(self).spec_view() == old(self).spec_view()
                }
            },
    {
        if self.continuation.is_some() {
            return;
        }
        if !self.active_is_ended() {
            return;
        }
        let u = match self.active.take() {
            Some(u) => u,
            None => return,
        };
        let snapshot = Box::new(Self::snapshot_of(&u));
        let target_epoch = match &u.form {
            ActiveForm::Generation => u.serving_epoch,
            ActiveForm::Epoch(t) => t.plan.epoch,
        };
        let unavailable = if stage_eq(u.stage, Stage::RolledBack) {
            match &u.failure {
                Some(failure) => Some(UnavailableMark {
                    digest: clone_string(&u.digest),
                    epoch: target_epoch,
                    reason: clone_string(&failure.reason),
                    at_ns: now_ns,
                }),
                None => None,
            }
        } else {
            None
        };
        if let Some(mark) = &unavailable {
            let m = clone_unavailable_mark(mark);
            unavail_insert(&mut self.unavailable, m);
        }
        let retire = match u.form {
            ActiveForm::Generation => Vec::new(),
            ActiveForm::Epoch(t) => t.plan.retire,
        };
        u64_vec_extend(&mut self.retire, retire.as_slice());
        let ghost old_ended = self.ended@;
        if self.ended.len() == ENDED_KEPT {
            let _ = self.ended.remove(0);
            proof {
                assert(self.ended@ =~= old_ended.subrange(1, old_ended.len() as int));
            }
        }
        self.ended.push((u.number, u.stage));
        proof {
            assert(self.ended@ =~= spec_ended_append(old_ended, (u.number, u.stage)));
        }
        self.trial_observing = false;
        self.emit(Output::UpdateEnded {
            number: u.number,
            stage: u.stage,
            unavailable,
            retire,
            snapshot,
        });
    }

    fn previous_epochs(u: &ActiveUpdate) -> Vec<u64> {
        let mut epochs: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < u.nodes.len()
            invariant
                0 <= i <= u.nodes@.len(),
            decreases u.nodes@.len() - i,
        {
            u64_set_insert_sorted(&mut epochs, u.nodes[i].epoch);
            i = i + 1;
        }
        epochs
    }

    fn previous_records(&self, u: &ActiveUpdate) -> Vec<u64>
        requires
            records_wf(self.records@),
    {
        let prev = Self::previous_epochs(u);
        let mut recorded: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < prev.len()
            invariant
                0 <= i <= prev@.len(),
                records_wf(self.records@),
            decreases prev@.len() - i,
        {
            if records_find(&self.records, prev[i]).is_some() {
                recorded.push(prev[i]);
            }
            i = i + 1;
        }
        if recorded.is_empty() {
            let mut single: Vec<u64> = Vec::new();
            single.push(u.serving_epoch);
            single
        } else {
            recorded
        }
    }

    fn hosts(u: &ActiveUpdate) -> Vec<String> {
        let mut hosts: Vec<String> = Vec::new();
        let mut i: usize = 0;
        while i < u.nodes.len()
            invariant
                0 <= i <= u.nodes@.len(),
            decreases u.nodes@.len() - i,
        {
            str_set_insert_sorted(&mut hosts, clone_string(&u.nodes[i].host));
            i = i + 1;
        }
        if let ActiveForm::Epoch(t) = &u.form {
            let mut j: usize = 0;
            while j < t.targets.len()
                invariant
                    0 <= j <= t.targets@.len(),
                decreases t.targets@.len() - j,
            {
                str_set_insert_sorted(&mut hosts, clone_string(&t.targets[j].host));
                j = j + 1;
            }
        }
        hosts
    }

    fn node_hosts(nodes: &[Node]) -> Vec<String> {
        let mut hosts: Vec<String> = Vec::new();
        let mut i: usize = 0;
        while i < nodes.len()
            invariant
                0 <= i <= nodes@.len(),
            decreases nodes@.len() - i,
        {
            str_set_insert_sorted(&mut hosts, clone_string(&nodes[i].host));
            i = i + 1;
        }
        hosts
    }

    fn node_of(u: &ActiveUpdate, host: &str, launch: u64) -> (res: Option<(usize, bool)>)
        ensures
            match res {
                Some((idx, true)) => match &u.form {
                    ActiveForm::Epoch(t) => idx < t.targets@.len(),
                    ActiveForm::Generation => false,
                },
                Some((idx, false)) => idx < u.nodes@.len(),
                None => true,
            },
    {
        if let ActiveForm::Epoch(t) = &u.form {
            let mut i: usize = 0;
            while i < t.targets.len()
                invariant
                    0 <= i <= t.targets@.len(),
                    match &u.form {
                        ActiveForm::Epoch(t2) => t2.targets@.len() == t.targets@.len(),
                        ActiveForm::Generation => false,
                    },
                decreases t.targets@.len() - i,
            {
                if t.targets[i].launch == launch && str_eq(t.targets[i].host.as_str(), host) {
                    return Some((i, true));
                }
                i = i + 1;
            }
        }
        let mut i: usize = 0;
        while i < u.nodes.len()
            invariant
                0 <= i <= u.nodes@.len(),
            decreases u.nodes@.len() - i,
        {
            if u.nodes[i].launch == launch && str_eq(u.nodes[i].host.as_str(), host) {
                return Some((i, false));
            }
            i = i + 1;
        }
        None
    }

    fn bystanders_of(u: &ActiveUpdate, epoch: u64) -> Vec<Node> {
        let mut out: Vec<Node> = Vec::new();
        if let ActiveForm::Epoch(t) = &u.form {
            let mut i: usize = 0;
            while i < t.plan.bystanders.len()
                invariant
                    0 <= i <= t.plan.bystanders@.len(),
                decreases t.plan.bystanders@.len() - i,
            {
                if t.plan.bystanders[i].epoch == epoch {
                    out.push(clone_node(&t.plan.bystanders[i]));
                }
                i = i + 1;
            }
        }
        out
    }

    fn emit_grow_on(&mut self, hosts: &[String], engines: &[Node])
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        let mut heads: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < engines.len()
            invariant
                0 <= i <= engines@.len(),
            decreases engines@.len() - i,
        {
            if str_vec_contains(hosts, engines[i].host.as_str()) {
                let h = engines[i].head;
                if !u64_vec_contains(heads.as_slice(), h) {
                    heads.push(h);
                }
            }
            i = i + 1;
        }
        let mut hi: usize = 0;
        while hi < heads.len()
            invariant
                0 <= hi <= heads@.len(),
                self.outputs.wf(),
                self.records == old(self).records,
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
            decreases heads@.len() - hi,
        {
            let head = heads[hi];
            let mut ej: usize = 0;
            while ej < engines.len()
                invariant
                    0 <= ej <= engines@.len(),
                    self.outputs.wf(),
                    self.records == old(self).records,
                    self.active == old(self).active,
                    self.continuation == old(self).continuation,
                    self.trial_observing == old(self).trial_observing,
                    self.unavailable == old(self).unavailable,
                    self.retire == old(self).retire,
                    self.ended == old(self).ended,
                decreases engines@.len() - ej,
            {
                if engines[ej].launch == head {
                    self.emit(Output::Command {
                        host: clone_string(&engines[ej].host),
                        launch: head,
                        command: EngineCommand::Grow,
                    });
                    break;
                }
                ej = ej + 1;
            }
            hi = hi + 1;
        }
    }

    fn build_claim_steps(
        hosts: &[String],
        epoch: u64,
        keeping: &[Node],
        retire: &[u64],
        releasing: &[Node],
        batch: usize,
    ) -> Vec<ClaimStep> {
        let mut out: Vec<ClaimStep> = Vec::new();
        let mut i: usize = 0;
        while i < hosts.len()
            invariant
                0 <= i <= hosts@.len(),
            decreases hosts@.len() - i,
        {
            let host = hosts[i].as_str();
            let scopes = scopes_on(keeping, host);
            let rel_all = scopes_on(releasing, host);
            let mut release: Vec<Scope> = Vec::new();
            let mut j: usize = 0;
            while j < rel_all.len()
                invariant
                    0 <= j <= rel_all@.len(),
                decreases rel_all@.len() - j,
            {
                if !scopes_contains(scopes.as_slice(), &rel_all[j]) {
                    release.push(clone_scope(&rel_all[j]));
                }
                j = j + 1;
            }
            out.push(ClaimStep {
                host: clone_string(&hosts[i]),
                epoch,
                scopes,
                retire: clone_u64_vec(retire),
                release,
                stop_on_error: true,
                batch,
            });
            i = i + 1;
        }
        out
    }

    fn append_claim_steps(dst: &mut Vec<ClaimStep>, mut src: Vec<ClaimStep>) {
        let mut i: usize = 0;
        while i < src.len()
            invariant
                0 <= i <= src@.len(),
            decreases src@.len() - i,
        {
            dst.push(ClaimStep {
                host: clone_string(&src[i].host),
                epoch: src[i].epoch,
                scopes: clone_scopes(src[i].scopes.as_slice()),
                retire: clone_u64_vec(src[i].retire.as_slice()),
                release: clone_scopes(src[i].release.as_slice()),
                stop_on_error: src[i].stop_on_error,
                batch: src[i].batch,
            });
            i = i + 1;
        }
        src.clear();
    }

    fn retire_everywhere_steps(&self, retire: &[u64]) -> Vec<ClaimStep> {
        let u = match &self.active {
            Some(u) => u,
            None => return Vec::new(),
        };
        let hosts = Self::hosts(u);
        let prev_epochs = Self::previous_epochs(u);
        let mut all: Vec<ClaimStep> = Vec::new();
        let mut batch: usize = 0;
        while batch < prev_epochs.len()
            invariant
                0 <= batch <= prev_epochs@.len(),
            decreases prev_epochs@.len() - batch,
        {
            let previous = prev_epochs[batch];
            let mut keeping: Vec<Node> = Vec::new();
            let mut ni: usize = 0;
            while ni < u.nodes.len()
                invariant
                    0 <= ni <= u.nodes@.len(),
                decreases u.nodes@.len() - ni,
            {
                if u.nodes[ni].epoch == previous {
                    keeping.push(clone_node(&u.nodes[ni]));
                }
                ni = ni + 1;
            }
            let bys = Self::bystanders_of(u, previous);
            let mut bi: usize = 0;
            while bi < bys.len()
                invariant
                    0 <= bi <= bys@.len(),
                decreases bys@.len() - bi,
            {
                keeping.push(clone_node(&bys[bi]));
                bi = bi + 1;
            }
            let steps = Self::build_claim_steps(
                hosts.as_slice(),
                previous,
                keeping.as_slice(),
                retire,
                &[],
                batch,
            );
            Self::append_claim_steps(&mut all, steps);
            batch = batch + 1;
        }
        all
    }

    /// Spec precondition for `start_claim_seq` / `complete_claim_seq`: `self` is well-formed
    /// except possibly `u.stage.spec_ended()` while `continuation` is temporarily `None` before
    /// installing the `ClaimSeq` or settling.
    closed spec fn claim_ready_wf(&self, finish: &ClaimFinish) -> bool {
        &&& self.outputs.wf()
        &&& records_wf(self.records@)
        &&& unavail_wf(self.unavailable@)
        &&& self.ended@.len() <= ENDED_KEPT
        &&& forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended()
        &&& self.trial_observing ==> self.active.is_some()
        &&& self.continuation.is_none()
        &&& match &self.active {
            None => false,
            Some(u) => {
                &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
                &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began_ns.is_some() && u.trial_began_ns.is_some()))
                &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began_ns.is_some())
                &&& (self.trial_observing ==> (
                    u.stage == Stage::Trial
                    || (u.stage == Stage::Switching && u.back)
                    || u.stage.spec_ended()
                ))
                &&& idx_set_wf(u.acknowledged@, u.nodes@.len())
                &&& match &u.form {
                    ActiveForm::Generation => false,
                    ActiveForm::Epoch(t) => {
                        &&& t.targets@.len() <= t.plan.launches@.len()
                        &&& idx_set_wf(t.parked@, t.targets@.len())
                        &&& idx_set_wf(t.serving@, t.targets@.len())
                        &&& idx_set_wf(t.target_left@, t.targets@.len())
                        &&& idx_set_wf(t.drained@, u.nodes@.len())
                        &&& idx_set_wf(t.previous_exited@, u.nodes@.len())
                        &&& idx_set_wf(t.weights_kept@, u.nodes@.len())
                        &&& idx_set_wf(t.relaunch_due@, u.nodes@.len())
                        &&& records_dom(self.records@).contains(t.plan.epoch)
                        &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> t.targets@.len() > 0)
                        &&& match finish {
                            ClaimFinish::Prepare { .. } =>
                                !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                            ClaimFinish::Abandon { .. } => !u.back && u.stage == Stage::Abandoned,
                            ClaimFinish::Commit { .. } => !u.back && u.stage == Stage::Committed,
                            ClaimFinish::Rollback { .. } => u.back && u.stage == Stage::Switching,
                        }
                    }
                }
            }
        }
    }

    fn start_claim_seq(&mut self, steps: Vec<ClaimStep>, finish: ClaimFinish)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match &final(self).active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false }
                        && final(self).active.unwrap().stage == Stage::Abandoned
                        && !final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match &final(self).active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match &final(self).active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false }
                        && final(self).active.unwrap().stage == Stage::Switching
                        && final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => true,
            },
    {
        if !steps.is_empty() {
            let output = Output::Claim {
                host: clone_string(&steps[0].host),
                epoch: steps[0].epoch,
                scopes: clone_scopes(steps[0].scopes.as_slice()),
                retire: clone_u64_vec(steps[0].retire.as_slice()),
                release: clone_scopes(steps[0].release.as_slice()),
            };
            self.continuation = Some(Continuation::ClaimSeq {
                steps,
                cursor: 0,
                first_error: None,
                finish,
            });
            self.emit(output);
        } else {
            self.complete_claim_seq_ok(finish);
        }
    }

    fn complete_claim_seq_ok(&mut self, finish: ClaimFinish)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            match (&old(self).active, &finish) {
                (Some(u), ClaimFinish::Prepare { .. }) => {
                    &&& final(self).records == old(self).records
                    &&& {
                        ||| (final(self).active.is_some()
                            && final(self).active.unwrap().number == u.number
                            && match (&u.form, &final(self).active.unwrap().form) {
                                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                                _ => false,
                            }
                            && final(self).active.unwrap().stage == u.stage
                            && !final(self).active.unwrap().back
                            && final(self).trial_observing == old(self).trial_observing
                            && final(self).ended == old(self).ended)
                        ||| (u.stage == Stage::Abandoned
                            && final(self).active.is_none()
                            && !final(self).trial_observing
                            && final(self).continuation.is_none()
                            && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned)))
                    }
                }
                (Some(u), ClaimFinish::Abandon { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Abandoned))
                }
                (Some(u), ClaimFinish::Commit { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed))
                }
                (Some(u), ClaimFinish::Rollback { .. }) => {
                    &&& final(self).active.is_none()
                    &&& !final(self).trial_observing
                    &&& final(self).continuation.is_none()
                    &&& final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack))
                }
                _ => true,
            },
    {
        match finish {
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            } => {
                if self.active_is_ended() {
                    self.finish_if_ended(now_ns);
                    return;
                }
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.claimed = true;
                        t.plan.retire.clear();
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if !retire.is_empty() {
                    self.emit_grow_on(hosts.as_slice(), serving.as_slice());
                }
            }
            ClaimFinish::Abandon {
                hosts,
                now_ns,
                ..
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                self.emit_grow_on(hosts.as_slice(), nodes.as_slice());
                self.finish_if_ended(now_ns);
            }
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            } => {
                self.emit_grow_on(released_hosts.as_slice(), targets.as_slice());
                self.finish_if_ended(now_ns);
            }
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                self.emit_grow_on(released_hosts.as_slice(), nodes.as_slice());
                self.set_stage_and_emit(Stage::RolledBack);
                self.finish_if_ended(now_ns);
            }
        }
    }

    fn complete_claim_seq(&mut self, first_error: Option<String>, finish: ClaimFinish)
        requires
            old(self).claim_ready_wf(&finish),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        match finish {
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            } => {
                if self.active_is_ended() {
                    self.finish_if_ended(now_ns);
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                if let Some(reason) = first_error {
                    self.abandon(Failure::new(FailureKind::ClaimFailed, reason), now_ns);
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.claimed = true;
                        t.plan.retire.clear();
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if !retire.is_empty() {
                    self.emit_grow_on(hosts.as_slice(), serving.as_slice());
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Abandon {
                epoch,
                hosts,
                now_ns,
            } => {
                if first_error.is_none() {
                    let nodes = match &self.active {
                        Some(u) => clone_nodes(u.nodes.as_slice()),
                        None => Vec::new(),
                    };
                    self.emit_grow_on(hosts.as_slice(), nodes.as_slice());
                } else if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    if let ActiveForm::Epoch(mut t) = u.form {
                        t.plan.retire.push(epoch);
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            } => {
                if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    self.active = Some(u);
                }
                self.emit_grow_on(released_hosts.as_slice(), targets.as_slice());
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            } => {
                let nodes = match &self.active {
                    Some(u) => clone_nodes(u.nodes.as_slice()),
                    None => Vec::new(),
                };
                if let Some(mut u) = self.active.take() {
                    u.claim_failed = first_error;
                    self.active = Some(u);
                }
                self.emit_grow_on(released_hosts.as_slice(), nodes.as_slice());
                self.set_stage_and_emit(Stage::RolledBack);
                self.finish_if_ended(now_ns);
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    /// Transitions `u.stage` to `stage`, clears `u.acknowledged`, and emits `Output::StageEntered`.
    fn set_stage_and_emit(&mut self, stage: Stage)
        requires
            old(self).outputs.wf(),
            old(self).active.is_some(),
        ensures
            final(self).outputs.wf(),
            final(self).records == old(self).records,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
            final(self).active.is_some(),
            final(self).active.unwrap().stage == stage,
            final(self).active.unwrap().acknowledged@.len() == 0,
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().digest == old(self).active.unwrap().digest,
            final(self).active.unwrap().serving_epoch == old(self).active.unwrap().serving_epoch,
            final(self).active.unwrap().group == old(self).active.unwrap().group,
            final(self).active.unwrap().target_modules == old(self).active.unwrap().target_modules,
            final(self).active.unwrap().has_package_source == old(self).active.unwrap().has_package_source,
            final(self).active.unwrap().form == old(self).active.unwrap().form,
            final(self).active.unwrap().nodes == old(self).active.unwrap().nodes,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().failure == old(self).active.unwrap().failure,
            final(self).active.unwrap().commit_asked == old(self).active.unwrap().commit_asked,
            final(self).active.unwrap().rollback_asked == old(self).active.unwrap().rollback_asked,
            final(self).active.unwrap().trial_ns == old(self).active.unwrap().trial_ns,
            final(self).active.unwrap().switch_began_ns == old(self).active.unwrap().switch_began_ns,
            final(self).active.unwrap().switched_in_ns == old(self).active.unwrap().switched_in_ns,
            final(self).active.unwrap().trial_began_ns == old(self).active.unwrap().trial_began_ns,
            final(self).active.unwrap().uncompared == old(self).active.unwrap().uncompared,
            final(self).active.unwrap().claim_failed == old(self).active.unwrap().claim_failed,
    {
        if let Some(mut u) = self.active.take() {
            u.stage = stage;
            u.acknowledged.clear();
            let number = u.number;
            self.active = Some(u);
            self.emit(Output::StageEntered {
                update: number,
                stage,
            });
        }
    }

    fn apply_update(&mut self, spec: UpdateSpec, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).active.is_some() ==> final(self).spec_view() == old(self).spec_view(),
            old(self).active.is_none() ==> match &spec.form {
                UpdateForm::Generation => spec_updater_start_generation(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                ),
                UpdateForm::Epoch(plan) => spec_updater_start_epoch(
                    old(self).spec_view(),
                    final(self).spec_view(),
                    spec.number,
                    plan.epoch,
                ),
            },
    {
        if self.active.is_some() {
            self.emit(Output::RefusedInProgress);
            return;
        }
        self.trial_observing = false;
        let is_gen = match &spec.form {
            UpdateForm::Generation => true,
            UpdateForm::Epoch(_) => false,
        };
        let ghost spec_target_epoch: u64 = match &spec.form {
            UpdateForm::Generation => spec.serving_epoch,
            UpdateForm::Epoch(plan) => plan.epoch,
        };
        let form = match spec.form {
            UpdateForm::Generation => ActiveForm::Generation,
            UpdateForm::Epoch(mut plan) => {
                u64_vec_extend(&mut plan.retire, self.retire.as_slice());
                self.retire.clear();
                let kept = plan.keeps;
                ActiveForm::Epoch(Box::new(EpochTrial {
                    plan: *plan,
                    targets: Vec::new(),
                    build: None,
                    kept,
                    host_refused: Vec::new(),
                    moved_bytes: 0,
                    generation: None,
                    parked: Vec::new(),
                    serving: Vec::new(),
                    draining: false,
                    drained: Vec::new(),
                    targets_draining: false,
                    target_left: Vec::new(),
                    previous_stopped: false,
                    previous_exited: Vec::new(),
                    weights_kept: Vec::new(),
                    relaunch_due: Vec::new(),
                    claimed: false,
                }))
            }
        };

        let mut i: usize = 0;
        while i < spec.nodes.len()
            invariant
                0 <= i <= spec.nodes@.len(),
                self.outputs.wf(),
                records_wf(self.records@),
                unavail_wf(self.unavailable@),
                self.ended@ == old(self).ended@,
                self.active.is_none(),
                self.continuation.is_none(),
                !self.trial_observing,
            decreases spec.nodes@.len() - i,
        {
            self.emit(Output::Adopt {
                host: clone_string(&spec.nodes[i].host),
                group: clone_string(&spec.group),
                rank: spec.nodes[i].rank,
                launch: spec.nodes[i].launch,
            });
            i = i + 1;
        }

        if let ActiveForm::Epoch(t) = &form {
            let epoch = t.plan.epoch;
            let modules = clone_string(&t.plan.modules);
            records_insert(
                &mut self.records,
                epoch,
                EpochRecord {
                    status: EpochStatus::Preparing,
                    modules,
                    previous: None,
                    generation: None,
                },
            );
            self.emit(Output::EpochRecorded {
                epoch,
                status: EpochStatus::Preparing,
                generation: None,
                build: None,
            });
        }

        let number = spec.number;
        let active = ActiveUpdate {
            number,
            digest: spec.digest,
            serving_epoch: spec.serving_epoch,
            group: spec.group,
            target_modules: spec.target_modules,
            has_package_source: spec.has_package_source,
            stage: Stage::Preparing,
            form,
            nodes: spec.nodes,
            acknowledged: Vec::new(),
            back: false,
            failure: None,
            commit_asked: false,
            rollback_asked: None,
            trial_ns: spec.trial_ns,
            switch_began_ns: None,
            switched_in_ns: None,
            trial_began_ns: None,
            uncompared: Vec::new(),
            claim_failed: None,
        };
        self.active = Some(active);
        self.emit(Output::StageEntered {
            update: number,
            stage: Stage::Preparing,
        });

        if is_gen {
            self.prepare_generation(now_ns);
        } else {
            self.prepare_epoch(now_ns);
        }
        proof {
            self.lemma_wf_implies_spec_inv();
            if !is_gen {
                assert(self.spec_view().records.contains_key(spec_target_epoch));
            }
        }
    }

    fn prepare_generation(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active == old(self).active,
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
    {
        let copy_hosts = match &self.active {
            Some(u) if u.has_package_source => Self::node_hosts(u.nodes.as_slice()),
            _ => Vec::new(),
        };
        if !copy_hosts.is_empty() {
            let first = clone_string(&copy_hosts[0]);
            self.continuation = Some(Continuation::CopySources {
                hosts: copy_hosts,
                next_index: 1,
                now_ns,
            });
            self.emit(Output::CopySource { host: first });
            return;
        }
        self.send_prepare_commands();
    }

    fn send_prepare_commands(&mut self)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).records == old(self).records,
            final(self).active == old(self).active,
            final(self).continuation == old(self).continuation,
            final(self).trial_observing == old(self).trial_observing,
            final(self).unavailable == old(self).unavailable,
            final(self).retire == old(self).retire,
            final(self).ended == old(self).ended,
    {
        let nodes = match &self.active {
            Some(u) => clone_nodes(u.nodes.as_slice()),
            None => Vec::new(),
        };
        let mut i: usize = 0;
        while i < nodes.len()
            invariant
                0 <= i <= nodes@.len(),
                self.outputs.wf(),
                self.records == old(self).records,
                self.active == old(self).active,
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.unavailable == old(self).unavailable,
                self.retire == old(self).retire,
                self.ended == old(self).ended,
            decreases nodes@.len() - i,
        {
            self.emit(Output::Command {
                host: clone_string(&nodes[i].host),
                launch: nodes[i].launch,
                command: EngineCommand::Prepare,
            });
            i = i + 1;
        }
    }

    fn prepare_epoch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => t.targets@.len() == 0,
                _ => false,
            },
        ensures
            final(self).wf(),
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == Stage::Preparing,
            !final(self).active.unwrap().back,
            match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                _ => false,
            },
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
    {
        let (group, launches) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => (
                    clone_string(&u.group),
                    clone_target_launches(t.plan.launches.as_slice()),
                ),
                ActiveForm::Generation => return,
            },
            None => return,
        };
        if !launches.is_empty() {
            let host = clone_string(&launches[0].host);
            let rank = launches[0].rank;
            let launch = launches[0].launch;
            self.continuation = Some(Continuation::SpawnTargets {
                next_index: 0,
                launches,
                now_ns,
            });
            self.emit(Output::Spawn {
                index: 0,
                host,
                group,
                rank,
                launch,
            });
        } else {
            self.claim_prepared_epoch(now_ns);
        }
    }

    fn claim_prepared_epoch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
        ensures
            final(self).wf(),
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == Stage::Preparing,
            !final(self).active.unwrap().back,
            match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                (ActiveForm::Epoch(t1), ActiveForm::Epoch(t2)) => t2.plan.epoch == t1.plan.epoch,
                _ => false,
            },
            final(self).records == old(self).records,
            final(self).ended == old(self).ended,
            final(self).trial_observing == old(self).trial_observing,
    {
        let (hosts, epoch, targets, retire, serving) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let mut srv = clone_nodes(u.nodes.as_slice());
                    let bys = clone_nodes(t.plan.bystanders.as_slice());
                    let mut bi: usize = 0;
                    while bi < bys.len()
                        invariant
                            0 <= bi <= bys@.len(),
                        decreases bys@.len() - bi,
                    {
                        srv.push(clone_node(&bys[bi]));
                        bi = bi + 1;
                    }
                    (
                        Self::hosts(u),
                        t.plan.epoch,
                        clone_nodes(t.targets.as_slice()),
                        clone_u64_vec(t.plan.retire.as_slice()),
                        srv,
                    )
                }
                ActiveForm::Generation => return,
            },
            None => return,
        };
        let steps = Self::build_claim_steps(
            hosts.as_slice(),
            epoch,
            targets.as_slice(),
            retire.as_slice(),
            &[],
            0,
        );
        self.start_claim_seq(
            steps,
            ClaimFinish::Prepare {
                retire,
                serving,
                hosts,
                now_ns,
            },
        );
    }

    fn reply_source_copied(
        &mut self,
        hosts: Vec<String>,
        next_index: usize,
        now_ns: u64,
        ok: bool,
        reason: String,
    )
        requires
            old(self).outputs.wf(),
            records_wf(old(self).records@),
            unavail_wf(old(self).unavailable@),
            old(self).ended@.len() <= ENDED_KEPT,
            forall|i: int| 0 <= i < old(self).ended@.len() ==> (#[trigger] old(self).ended@[i]).1.spec_ended(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            next_index <= hosts@.len(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing || old(self).active.unwrap().stage == Stage::Abandoned,
            old(self).trial_observing ==> old(self).active.unwrap().stage.spec_ended(),
            idx_set_wf(old(self).active.unwrap().acknowledged@, old(self).active.unwrap().nodes@.len()),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if self.active_is_ended() {
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if !ok {
            if let Some(mut u) = self.active.take() {
                u.failure = Some(Failure::new(FailureKind::PrepareFailed, reason));
                self.active = Some(u);
            }
            self.set_stage_and_emit(Stage::Abandoned);
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if next_index < hosts.len() {
            let next_host = clone_string(&hosts[next_index]);
            self.continuation = Some(Continuation::CopySources {
                hosts,
                next_index: next_index + 1,
                now_ns,
            });
            self.emit(Output::CopySource { host: next_host });
        } else {
            self.send_prepare_commands();
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn reply_spawned(
        &mut self,
        next_index: usize,
        launches: Vec<TargetLaunch>,
        now_ns: u64,
        ok: bool,
        reason: String,
    )
        requires
            old(self).outputs.wf(),
            records_wf(old(self).records@),
            unavail_wf(old(self).unavailable@),
            old(self).ended@.len() <= ENDED_KEPT,
            forall|i: int| 0 <= i < old(self).ended@.len() ==> (#[trigger] old(self).ended@[i]).1.spec_ended(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            next_index < launches@.len(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing || old(self).active.unwrap().stage == Stage::Abandoned,
            old(self).trial_observing ==> old(self).active.unwrap().stage.spec_ended(),
            idx_set_wf(old(self).active.unwrap().acknowledged@, old(self).active.unwrap().nodes@.len()),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => {
                    &&& t.targets@.len() <= t.plan.launches@.len()
                    &&& next_index == t.targets@.len()
                    &&& launches@.len() == t.plan.launches@.len()
                    &&& idx_set_wf(t.parked@, t.targets@.len())
                    &&& idx_set_wf(t.serving@, t.targets@.len())
                    &&& idx_set_wf(t.target_left@, t.targets@.len())
                    &&& idx_set_wf(t.drained@, old(self).active.unwrap().nodes@.len())
                    &&& idx_set_wf(t.previous_exited@, old(self).active.unwrap().nodes@.len())
                    &&& idx_set_wf(t.weights_kept@, old(self).active.unwrap().nodes@.len())
                    &&& idx_set_wf(t.relaunch_due@, old(self).active.unwrap().nodes@.len())
                    &&& records_dom(old(self).records@).contains(t.plan.epoch)
                }
                ActiveForm::Generation => false,
            },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if self.active_is_ended() {
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if !ok {
            self.abandon(Failure::new(FailureKind::SpawnFailed, reason), now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let l = &launches[next_index];
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                t.targets.push(Node::new(
                    clone_string(&l.host),
                    l.rank,
                    l.launch,
                    l.head,
                    clone_scopes(l.scopes.as_slice()),
                    clone_string(&l.layout),
                    l.epoch,
                ));
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let launch_count = launches.len();
        let next = next_index + 1;
        if next < launch_count {
            let host = clone_string(&launches[next].host);
            let rank = launches[next].rank;
            let launch = launches[next].launch;
            let group = match &self.active {
                Some(u) => clone_string(&u.group),
                None => String::new(),
            };
            self.continuation = Some(Continuation::SpawnTargets {
                next_index: next,
                launches,
                now_ns,
            });
            self.emit(Output::Spawn {
                index: next,
                host,
                group,
                rank,
                launch,
            });
        } else {
            self.claim_prepared_epoch(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn reply_claimed(
        &mut self,
        steps: Vec<ClaimStep>,
        mut cursor: usize,
        mut first_error: Option<String>,
        finish: ClaimFinish,
        ok: bool,
        reason: String,
    )
        requires
            old(self).claim_ready_wf(&finish),
            cursor < steps@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let n = steps.len();
        let completed_stop = steps[cursor].stop_on_error;
        let completed_batch = steps[cursor].batch;
        cursor = cursor + 1;
        if !ok {
            if first_error.is_none() {
                first_error = Some(reason);
            }
            if completed_stop {
                while cursor < n && steps[cursor].batch == completed_batch
                    invariant
                        0 <= cursor <= n,
                        n == steps@.len(),
                    decreases n - cursor,
                {
                    cursor = cursor + 1;
                }
            }
        }
        if cursor < n {
            let output = Output::Claim {
                host: clone_string(&steps[cursor].host),
                epoch: steps[cursor].epoch,
                scopes: clone_scopes(steps[cursor].scopes.as_slice()),
                retire: clone_u64_vec(steps[cursor].retire.as_slice()),
                release: clone_scopes(steps[cursor].release.as_slice()),
            };
            self.continuation = Some(Continuation::ClaimSeq {
                steps,
                cursor,
                first_error,
                finish,
            });
            self.emit(output);
            proof { self.lemma_wf_implies_spec_inv(); }
        } else {
            self.complete_claim_seq(first_error, finish);
        }
    }

    fn reply_weights_kept(
        &mut self,
        host: String,
        moved_bytes: u64,
        refused: String,
        error: Option<String>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                match error {
                    None => {
                        t.moved_bytes = sat_add(t.moved_bytes, moved_bytes);
                        if !refused.is_empty() {
                            t.kept = KeepPrevious::Weights;
                            t.host_refused.push(fmt_host_msg(host.as_str(), refused.as_str()));
                        }
                    }
                    Some(reason) => {
                        if keep_previous_eq(t.plan.keeps, KeepPrevious::Host) {
                            t.kept = KeepPrevious::Weights;
                        }
                        t.host_refused.push(fmt_host_msg(host.as_str(), reason.as_str()));
                    }
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_effect_reply(&mut self, reply: EffectReply)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let cont = self.continuation.take();
        match (cont, reply) {
            (
                Some(Continuation::CopySources {
                    hosts,
                    next_index,
                    now_ns,
                }),
                EffectReply::SourceCopied { ok, reason },
            ) => {
                self.reply_source_copied(hosts, next_index, now_ns, ok, reason);
            }
            (
                Some(Continuation::SpawnTargets {
                    next_index,
                    launches,
                    now_ns,
                }),
                EffectReply::Spawned { ok, reason },
            ) => {
                self.reply_spawned(next_index, launches, now_ns, ok, reason);
            }
            (
                Some(Continuation::ClaimSeq {
                    steps,
                    cursor,
                    first_error,
                    finish,
                }),
                EffectReply::Claimed { ok, reason },
            ) => {
                self.reply_claimed(steps, cursor, first_error, finish, ok, reason);
            }
            (
                other,
                EffectReply::WeightsKept {
                    host,
                    moved_bytes,
                    refused,
                    error,
                },
            ) => {
                self.continuation = other;
                self.reply_weights_kept(host, moved_bytes, refused, error);
            }
            (other, _) => {
                self.continuation = other;
                proof { self.lemma_wf_implies_spec_inv(); }
            }
        }
    }

    fn handle_events(&mut self, events: Vec<EngineEvent>, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if self.active.is_none() {
            let mut i: usize = 0;
            while i < events.len()
                invariant
                    0 <= i <= events@.len(),
                    self.wf(),
                    self.spec_view() == old(self).spec_view(),
                decreases events@.len() - i,
            {
                if let EngineEvent::Report {
                    host,
                    launch,
                    report: EngineReport::RoomWanted { id, .. },
                } = &events[i]
                {
                    self.emit(Output::Command {
                        host: clone_string(host),
                        launch: *launch,
                        command: EngineCommand::Room {
                            id: *id,
                            refused: "no epoch update prepares this engine".to_owned(),
                        },
                    });
                }
                i = i + 1;
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let ghost pre_view = self.spec_view();
        let mut i: usize = 0;
        while i < events.len()
            invariant
                0 <= i <= events@.len(),
                self.wf(),
                spec_updater_same_or_settled(pre_view, self.spec_view()),
            decreases events@.len() - i,
        {
            if self.active.is_none() || self.active_is_ended() {
                break;
            }
            match &events[i] {
                EngineEvent::Hello {
                    host,
                    launch,
                    build,
                } => self.handle_hello(host.as_str(), *launch, clone_string(build), now_ns),
                EngineEvent::Report {
                    host,
                    launch,
                    report,
                } => {
                    let rep = Self::clone_engine_report(report);
                    self.handle_report(host.as_str(), *launch, rep, now_ns);
                }
                EngineEvent::Exit {
                    host,
                    launch,
                    status,
                    reason,
                } => self.handle_exit(host.as_str(), *launch, status.as_str(), reason.as_str(), now_ns),
            }
            i = i + 1;
        }
        self.progress(now_ns);
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn clone_engine_report(r: &EngineReport) -> EngineReport {
        match r {
            EngineReport::Prepared { generation, uncompared } => EngineReport::Prepared {
                generation: *generation,
                uncompared: clone_string_vec(uncompared.as_slice()),
            },
            EngineReport::PrepareFailed { reason } => EngineReport::PrepareFailed {
                reason: clone_string(reason),
            },
            EngineReport::Switched { generation } => EngineReport::Switched {
                generation: *generation,
            },
            EngineReport::RolledBack { reason } => EngineReport::RolledBack {
                reason: clone_string(reason),
            },
            EngineReport::Parked { generation, shares_regions } => EngineReport::Parked {
                generation: *generation,
                shares_regions: *shares_regions,
            },
            EngineReport::Serving { generation } => EngineReport::Serving {
                generation: *generation,
            },
            EngineReport::Drained { epoch } => EngineReport::Drained { epoch: *epoch },
            EngineReport::Shrunk { host } => EngineReport::Shrunk {
                host: clone_string(host),
            },
            EngineReport::RoomWanted { id, devices } => {
                let mut devs: Vec<([u8; 16], u64)> = Vec::new();
                let mut i: usize = 0;
                while i < devices.len()
                    invariant
                        0 <= i <= devices@.len(),
                    decreases devices@.len() - i,
                {
                    devs.push(devices[i]);
                    i = i + 1;
                }
                EngineReport::RoomWanted {
                    id: *id,
                    devices: devs,
                }
            }
            EngineReport::Fault(f) => EngineReport::Fault(clone_failure(f)),
        }
    }

    fn handle_hello(&mut self, host: &str, launch: u64, build: String, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let valid_target = match &self.active {
            Some(u) => {
                stage_eq(u.stage, Stage::Preparing)
                    && match Self::node_of(u, host, launch) {
                        Some((_, true)) => true,
                        _ => false,
                    }
            }
            None => false,
        };
        if !valid_target {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let mut mismatch_reason: Option<String> = None;
        let mut recorded_out: Option<(u64, Option<u64>, String)> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                match &t.build {
                    Some(expected) => {
                        if !str_eq(expected.as_str(), build.as_str()) {
                            mismatch_reason = Some(fmt_build_mismatch(host, build.as_str(), expected.as_str()));
                        }
                    }
                    None => {
                        let epoch = t.plan.epoch;
                        let generation = t.generation;
                        t.build = Some(clone_string(&build));
                        recorded_out = Some((epoch, generation, build));
                    }
                }
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        if let Some(reason) = mismatch_reason {
            self.abandon(Failure::new(FailureKind::BuildMismatch, reason), now_ns);
        } else if let Some((epoch, generation, b)) = recorded_out {
            self.emit(Output::EpochRecorded {
                epoch,
                status: EpochStatus::Preparing,
                generation,
                build: Some(b),
            });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_report(&mut self, host: &str, launch: u64, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let lookup = match &self.active {
            Some(u) => Self::node_of(u, host, launch),
            None => None,
        };
        let (index, is_target) = match lookup {
            Some(pair) => pair,
            None => {
                if let EngineReport::RoomWanted { id, .. } = report {
                    self.emit(Output::Command {
                        host: host.to_owned(),
                        launch,
                        command: EngineCommand::Room {
                            id,
                            refused: "the engine is no target of the update".to_owned(),
                        },
                    });
                }
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if !is_target {
            if let EngineReport::RoomWanted { id, .. } = report {
                self.emit(Output::Command {
                    host: host.to_owned(),
                    launch,
                    command: EngineCommand::Room {
                        id,
                        refused: "a serving engine is given no room by its own update".to_owned(),
                    },
                });
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        }
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) => false,
            },
            None => false,
        };
        if is_gen {
            self.generation_report(index, report, now_ns);
        } else if is_target {
            self.target_report(index, report, now_ns);
        } else {
            self.previous_report(index, report);
        }
    }

    fn generation_report(&mut self, node: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form { ActiveForm::Generation => true, _ => false },
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back, report) {
            (
                Stage::Preparing,
                _,
                EngineReport::Prepared {
                    generation,
                    uncompared,
                },
            ) => {
                if let Some(mut u) = self.active.take() {
                    let mut i: usize = 0;
                    while i < uncompared.len()
                        invariant
                            0 <= i <= uncompared@.len(),
                        decreases uncompared@.len() - i,
                    {
                        u.uncompared.push(clone_string(&uncompared[i]));
                        i = i + 1;
                    }
                    let mut n = clone_node(&u.nodes[node]);
                    n.generation = Some(generation);
                    u.nodes.set(node, n);
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    self.active = Some(u);
                }
            }
            (Stage::Preparing, _, EngineReport::PrepareFailed { reason }) => {
                self.abandon(Failure::new(FailureKind::PrepareFailed, reason), now_ns);
            }
            (Stage::Preparing, _, EngineReport::Fault(failure)) => {
                self.abandon(failure, now_ns);
            }
            (Stage::Switching, false, EngineReport::Switched { .. }) => {
                if let Some(mut u) = self.active.take() {
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    self.active = Some(u);
                }
            }
            (Stage::Switching, false, EngineReport::RolledBack { reason })
            | (Stage::Trial, _, EngineReport::RolledBack { reason }) => {
                self.roll_back(
                    Failure::new(FailureKind::RolledBack, reason),
                    Some(node),
                    now_ns,
                );
            }
            (Stage::Switching, true, EngineReport::RolledBack { .. }) => {
                if let Some(mut u) = self.active.take() {
                    let ghost nlen = u.nodes@.len();
                    let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
                    self.active = Some(u);
                }
            }
            (Stage::Switching, false, EngineReport::Fault(failure))
            | (Stage::Trial, _, EngineReport::Fault(failure)) => {
                self.roll_back(failure, None, now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn target_report(&mut self, target: usize, report: EngineReport, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            match &old(self).active.unwrap().form {
                ActiveForm::Epoch(t) => target < t.targets@.len(),
                ActiveForm::Generation => false,
            },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back, report) {
            (
                Stage::Preparing,
                _,
                EngineReport::Parked {
                    generation,
                    shares_regions,
                },
            ) => {
                let mut epoch_update: Option<(u64, Option<String>)> = None;
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let mut tgt = clone_node(&t.targets[target]);
                        tgt.generation = Some(generation);
                        tgt.shares = shares_regions;
                        t.targets.set(target, tgt);
                        t.generation = Some(generation);
                        let ghost tlen = t.targets@.len();
                        let _ = idx_set_insert(&mut t.parked, target, Ghost(tlen));
                        epoch_update = Some((t.plan.epoch, clone_opt_string(&t.build)));
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if let Some((epoch, build)) = epoch_update {
                    if let Some(ridx) = records_find(&self.records, epoch) {
                        let mut rec = clone_epoch_record(&self.records[ridx].1);
                        rec.generation = Some(generation);
                        records_insert(&mut self.records, epoch, rec);
                    }
                    self.emit(Output::EpochRecorded {
                        epoch,
                        status: EpochStatus::Preparing,
                        generation: Some(generation),
                        build,
                    });
                }
            }
            (s, _, EngineReport::RoomWanted { id, .. }) if !stage_eq(s, Stage::Preparing) => {
                let info = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(t) => Some((clone_string(&t.targets[target].host), t.targets[target].launch)),
                        ActiveForm::Generation => None,
                    },
                    None => None,
                };
                if let Some((host, launch)) = info {
                    self.emit(Output::Command {
                        host,
                        launch,
                        command: EngineCommand::Room {
                            id,
                            refused: "the update no longer prepares its targets".to_owned(),
                        },
                    });
                }
            }
            (Stage::Preparing, _, EngineReport::RoomWanted { id, devices }) => {
                let req = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(t) => Some(RoomRequest {
                            update: u.number,
                            host: clone_string(&t.targets[target].host),
                            launch: t.targets[target].launch,
                            id,
                            devices,
                        }),
                        ActiveForm::Generation => None,
                    },
                    None => None,
                };
                if let Some(req) = req {
                    self.emit(Output::AskRoom(req));
                }
            }
            (Stage::Preparing, _, EngineReport::Fault(failure)) => {
                self.abandon(
                    Failure::new(FailureKind::PrepareFailed, failure.reason),
                    now_ns,
                );
            }
            (Stage::Preparing, _, EngineReport::PrepareFailed { reason }) => {
                self.abandon(Failure::new(FailureKind::PrepareFailed, reason), now_ns);
            }
            (Stage::Switching, false, EngineReport::Serving { generation: held }) => {
                let mismatch = match &self.active {
                    Some(u) => match &u.form {
                        ActiveForm::Epoch(t) => match t.generation {
                            Some(expected) if expected != held => Some(fmt_stale_modules(
                                t.targets[target].host.as_str(),
                                held,
                                expected,
                            )),
                            _ => None,
                        },
                        ActiveForm::Generation => None,
                    },
                    None => None,
                };
                if let Some(reason) = mismatch {
                    self.roll_back(
                        Failure::new(FailureKind::StaleModules, reason),
                        Some(target),
                        now_ns,
                    );
                } else {
                    let mut serve_epoch: Option<u64> = None;
                    if let Some(mut u) = self.active.take() {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let first = t.serving.is_empty();
                            let ghost tlen = t.targets@.len();
                            let _ = idx_set_insert(&mut t.serving, target, Ghost(tlen));
                            if first {
                                serve_epoch = Some(t.plan.epoch);
                            }
                            u.form = ActiveForm::Epoch(t);
                        }
                        self.active = Some(u);
                    }
                    if let Some(epoch) = serve_epoch {
                        self.emit(Output::Serve { epoch });
                    }
                }
            }
            (Stage::Switching, true, EngineReport::Drained { .. }) => {
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let ghost tlen = t.targets@.len();
                        let _ = idx_set_insert(&mut t.target_left, target, Ghost(tlen));
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
            }
            (Stage::Switching, true, EngineReport::Shrunk { host }) => {
                let mut growing: Vec<Node> = Vec::new();
                if let Some(u) = &self.active {
                    if let ActiveForm::Epoch(t) = &u.form {
                        let mut i: usize = 0;
                        while i < u.nodes.len()
                            invariant
                                0 <= i <= u.nodes@.len(),
                            decreases u.nodes@.len() - i,
                        {
                            if drains_across(&u.nodes[i], t.targets.as_slice(), t.plan.target_layouts.as_slice()) {
                                growing.push(clone_node(&u.nodes[i]));
                            }
                            i = i + 1;
                        }
                    }
                }
                let mut hvec: Vec<String> = Vec::new();
                hvec.push(host);
                self.emit_grow_on(hvec.as_slice(), growing.as_slice());
            }
            (Stage::Switching, true, EngineReport::Fault(_)) => {
                let mut stop: Option<(String, u64)> = None;
                if let Some(mut u) = self.active.take() {
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let ghost tlen = t.targets@.len();
                        if idx_set_insert(&mut t.target_left, target, Ghost(tlen)) {
                            stop = Some((clone_string(&u.group), t.targets[target].launch));
                        }
                        u.form = ActiveForm::Epoch(t);
                    }
                    self.active = Some(u);
                }
                if let Some((group, launch)) = stop {
                    self.emit(Output::Stop { group, launch });
                }
            }
            (Stage::Switching, false, EngineReport::Fault(failure))
            | (Stage::Trial, _, EngineReport::Fault(failure)) => {
                self.roll_back(failure, Some(target), now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn previous_report(&mut self, node: usize, report: EngineReport)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back, report) {
            (Stage::Switching, back, EngineReport::Drained { epoch }) => {
                let mut should_promote = false;
                if let Some(mut u) = self.active.take() {
                    if u.nodes[node].epoch == epoch {
                        if let ActiveForm::Epoch(mut t) = u.form {
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut t.drained, node, Ghost(nlen));
                            should_promote = back && !idx_set_contains(&t.relaunch_due, node);
                            u.form = ActiveForm::Epoch(t);
                        }
                    }
                    self.active = Some(u);
                }
                if should_promote {
                    self.promote_previous(node);
                }
            }
            (Stage::Switching, true, EngineReport::Serving { .. }) => {
                self.previous_serves(node);
            }
            (Stage::Switching | Stage::Trial, false, EngineReport::Shrunk { host }) => {
                let mut growing: Vec<Node> = Vec::new();
                if let Some(u) = &self.active {
                    if let ActiveForm::Epoch(t) = &u.form {
                        let mut i: usize = 0;
                        while i < t.targets.len()
                            invariant
                                0 <= i <= t.targets@.len(),
                            decreases t.targets@.len() - i,
                        {
                            if grows_across(&t.targets[i], t.targets.as_slice(), u.nodes.as_slice()) {
                                growing.push(clone_node(&t.targets[i]));
                            }
                            i = i + 1;
                        }
                    }
                }
                let mut hvec: Vec<String> = Vec::new();
                hvec.push(host);
                self.emit_grow_on(hvec.as_slice(), growing.as_slice());
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn previous_serves(&mut self, node: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            final(self).active.is_some(),
            final(self).active.unwrap().number == old(self).active.unwrap().number,
            final(self).active.unwrap().stage == old(self).active.unwrap().stage,
            final(self).active.unwrap().back == old(self).active.unwrap().back,
            final(self).active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
            match (&old(self).active.unwrap().form, &final(self).active.unwrap().form) {
                (ActiveForm::Generation, ActiveForm::Generation) => true,
                (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                _ => false,
            },
            final(self).continuation == old(self).continuation,
            final(self).ended == old(self).ended,
            final(self).records == old(self).records,
            final(self).trial_observing == old(self).trial_observing,
    {
        let mut serve_epoch: Option<u64> = None;
        if let Some(mut u) = self.active.take() {
            let epoch = u.nodes[node].epoch;
            let mut first = true;
            let mut i: usize = 0;
            while i < u.acknowledged.len()
                invariant
                    0 <= i <= u.acknowledged@.len(),
                    idx_set_wf(u.acknowledged@, u.nodes@.len()),
                decreases u.acknowledged@.len() - i,
            {
                let ack = u.acknowledged[i];
                if u.nodes[ack].epoch == epoch {
                    first = false;
                    break;
                }
                i = i + 1;
            }
            let ghost nlen = u.nodes@.len();
            let _ = idx_set_insert(&mut u.acknowledged, node, Ghost(nlen));
            let is_epoch = match &u.form {
                ActiveForm::Epoch(_) => true,
                ActiveForm::Generation => false,
            };
            if first && is_epoch {
                serve_epoch = Some(epoch);
            }
            self.active = Some(u);
        }
        if let Some(epoch) = serve_epoch {
            self.emit(Output::Serve { epoch });
        }
    }

    fn promote_previous(&mut self, node_idx: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node_idx < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            final(self).spec_view() == old(self).spec_view(),
    {
        let cmd = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let node = &u.nodes[node_idx];
                    Some((
                        clone_string(&node.host),
                        node.launch,
                        EngineCommand::Promote {
                            recompute: t.plan.recompute,
                            grow: drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice()),
                        },
                    ))
                }
                ActiveForm::Generation => None,
            },
            None => None,
        };
        if let Some((host, launch, command)) = cmd {
            self.emit(Output::Command {
                host,
                launch,
                command,
            });
        }
    }

    fn handle_exit(&mut self, host: &str, launch: u64, status: &str, reason: &str, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let lookup = match &self.active {
            Some(u) => Self::node_of(u, host, launch),
            None => None,
        };
        let (index, is_target) = match lookup {
            Some(pair) => pair,
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        let failure = Failure::new(
            FailureKind::ProcessExit,
            fmt_process_exit(launch, host, status, reason),
        );
        let (stage, back, is_gen) = match &self.active {
            Some(u) => (
                u.stage,
                u.back,
                match &u.form {
                    ActiveForm::Generation => true,
                    ActiveForm::Epoch(_) => false,
                },
            ),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if is_gen {
            match stage {
                Stage::Preparing => self.abandon(failure, now_ns),
                Stage::Switching | Stage::Trial => self.roll_back(failure, Some(index), now_ns),
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        if is_target {
            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    let ghost tlen = t.targets@.len();
                    let _ = idx_set_insert(&mut t.target_left, index, Ghost(tlen));
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
            match (stage, back) {
                (Stage::Preparing, _) => self.abandon(failure, now_ns),
                (Stage::Switching, false) | (Stage::Trial, _) => {
                    self.roll_back(failure, Some(index), now_ns);
                }
                _ => {}
            }
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let mut prev_stopped = false;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                let ghost nlen = u.nodes@.len();
                let _ = idx_set_insert(&mut t.previous_exited, index, Ghost(nlen));
                match (u.stage, u.back) {
                    (Stage::Switching, false) => {
                        let _ = idx_set_insert(&mut t.drained, index, Ghost(nlen));
                    }
                    (Stage::Switching, true) => {
                        let _ = idx_set_remove(&mut t.drained, index, Ghost(nlen));
                        if !idx_set_contains(&u.acknowledged, index) {
                            let _ = idx_set_insert(&mut t.relaunch_due, index, Ghost(nlen));
                        }
                    }
                    _ => {}
                }
                prev_stopped = t.previous_stopped;
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }

        if stage_eq(stage, Stage::Preparing) {
            self.abandon(failure, now_ns);
        } else if stage_eq(stage, Stage::Trial) && prev_stopped {
            self.keep_weights(index);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn keep_weights(&mut self, node_idx: usize)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            node_idx < old(self).active.unwrap().nodes@.len(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let mut emit_keep: Option<(String, u64, bool)> = None;
        if let Some(mut u) = self.active.take() {
            if stage_eq(u.stage, Stage::Trial) {
                let serving = u.nodes[node_idx].epoch;
                let host = clone_string(&u.nodes[node_idx].host);
                let bystanders = Self::bystanders_of(&u, serving);
                let mut shared = false;
                let mut bi: usize = 0;
                while bi < bystanders.len()
                    invariant
                        0 <= bi <= bystanders@.len(),
                    decreases bystanders@.len() - bi,
                {
                    if str_eq(bystanders[bi].host.as_str(), host.as_str()) {
                        shared = true;
                        break;
                    }
                    bi = bi + 1;
                }
                if let ActiveForm::Epoch(mut t) = u.form {
                    if t.previous_stopped {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_insert(&mut t.previous_exited, node_idx, Ghost(nlen));
                        let mut asked = false;
                        let mut wi: usize = 0;
                        while wi < t.weights_kept.len()
                            invariant
                                0 <= wi <= t.weights_kept@.len(),
                                idx_set_wf(t.weights_kept@, u.nodes@.len()),
                            decreases t.weights_kept@.len() - wi,
                        {
                            let kept_idx = t.weights_kept[wi];
                            if str_eq(u.nodes[kept_idx].host.as_str(), host.as_str()) {
                                asked = true;
                                break;
                            }
                            wi = wi + 1;
                        }
                        let _ = idx_set_insert(&mut t.weights_kept, node_idx, Ghost(nlen));
                        if !asked {
                            if shared {
                                t.kept = KeepPrevious::Parked;
                                t.host_refused.push(fmt_shared_host(host.as_str(), serving));
                            } else {
                                let to_host = keep_previous_eq(t.plan.keeps, KeepPrevious::Host);
                                emit_keep = Some((host, serving, to_host));
                            }
                        }
                    }
                    u.form = ActiveForm::Epoch(t);
                }
            }
            self.active = Some(u);
        }
        if let Some((host, epoch, to_host)) = emit_keep {
            self.emit(Output::KeepWeights {
                host,
                epoch,
                to_host,
            });
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_room_made(
        &mut self,
        update_num: u64,
        host: String,
        launch: u64,
        id: u64,
        devices_desc: String,
        made: Result<(), String>,
        now_ns: u64,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let valid = match &self.active {
            Some(u) => {
                u.number == update_num
                    && stage_eq(u.stage, Stage::Preparing)
                    && match Self::node_of(u, host.as_str(), launch) {
                        Some((_, true)) => true,
                        _ => false,
                    }
            }
            None => false,
        };
        if !valid {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let (is_err, refused) = match made {
            Ok(()) => (false, String::new()),
            Err(r) => (true, r),
        };
        self.emit(Output::Command {
            host: clone_string(&host),
            launch,
            command: EngineCommand::Room {
                id,
                refused: clone_string(&refused),
            },
        });
        if is_err {
            let reason = fmt_room_refused(host.as_str(), devices_desc.as_str(), refused.as_str());
            self.abandon(Failure::new(FailureKind::PrepareFailed, reason), now_ns);
        }
        self.finish_if_ended(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_relaunched(&mut self, previous: u64, launch: u64, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let mut adopt: Option<(usize, String, String, u32)> = None;
        if let Some(mut u) = self.active.take() {
            if stage_eq(u.stage, Stage::Switching) && u.back {
                let mut found: Option<usize> = None;
                let mut i: usize = 0;
                while i < u.nodes.len()
                    invariant
                        0 <= i <= u.nodes@.len(),
                        match found { Some(k) => k < u.nodes@.len(), None => true },
                    decreases u.nodes@.len() - i,
                {
                    if u.nodes[i].launch == previous {
                        found = Some(i);
                        break;
                    }
                    i = i + 1;
                }
                if let Some(idx) = found {
                    let mut n = clone_node(&u.nodes[idx]);
                    n.launch = launch;
                    u.nodes.set(idx, n);
                    let mut j: usize = 0;
                    while j < u.nodes.len()
                        invariant
                            0 <= j <= u.nodes@.len(),
                            u.nodes@.len() == old(self).active.unwrap().nodes@.len(),
                        decreases u.nodes@.len() - j,
                    {
                        if u.nodes[j].head == previous {
                            let mut other = clone_node(&u.nodes[j]);
                            other.head = launch;
                            u.nodes.set(j, other);
                        }
                        j = j + 1;
                    }
                    if let ActiveForm::Epoch(mut t) = u.form {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_remove(&mut t.relaunch_due, idx, Ghost(nlen));
                        u.form = ActiveForm::Epoch(t);
                    }
                    adopt = Some((
                        idx,
                        clone_string(&u.nodes[idx].host),
                        clone_string(&u.group),
                        u.nodes[idx].rank,
                    ));
                }
            }
            self.active = Some(u);
        }
        if let Some((idx, host, group, rank)) = adopt {
            self.emit(Output::Adopt {
                host,
                group,
                rank,
                launch,
            });
            self.previous_serves(idx);
            self.progress(now_ns);
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_commit(&mut self, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_commit(old(self).spec_view(), final(self).spec_view()),
    {
        let mut do_commit = false;
        if let Some(mut u) = self.active.take() {
            match (u.stage, u.back) {
                (Stage::Preparing, _) | (Stage::Switching, false) => {
                    u.commit_asked = true;
                }
                (Stage::Trial, _) => {
                    do_commit = true;
                }
                _ => {}
            }
            self.active = Some(u);
        }
        if do_commit {
            self.committed(now_ns);
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn handle_rollback(&mut self, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_rollback(old(self).spec_view(), final(self).spec_view()),
    {
        let (stage, back) = match &self.active {
            Some(u) => (u.stage, u.back),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back) {
            (Stage::Preparing, _) => {
                self.abandon(failure, now_ns);
                self.finish_if_ended(now_ns);
            }
            (Stage::Switching, false) => {
                if let Some(mut u) = self.active.take() {
                    if u.rollback_asked.is_none() {
                        u.rollback_asked = Some(failure);
                    }
                    self.active = Some(u);
                }
                self.finish_if_ended(now_ns);
                proof {
                    assert(self.spec_view().active == Some(SpecActiveUpdate {
                        rollback_asked: true,
                        ..old(self).spec_view().active.unwrap()
                    }));
                }
            }
            (Stage::Trial, _) => {
                self.roll_back(failure, None, now_ns);
                self.finish_if_ended(now_ns);
            }
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn abandon(&mut self, failure: Failure, now_ns: u64)
        requires
            old(self).wf(),
            old(self).active.is_some(),
            !old(self).active.unwrap().back,
            old(self).active.unwrap().stage == Stage::Preparing,
        ensures
            final(self).wf(),
            spec_updater_abandon(old(self).spec_view(), final(self).spec_view()),
    {
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) => false,
            },
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if let Some(mut u) = self.active.take() {
            u.failure = Some(clone_failure(&failure));
            self.active = Some(u);
        }
        if is_gen {
            let nodes = match &self.active {
                Some(u) => clone_nodes(u.nodes.as_slice()),
                None => Vec::new(),
            };
            let mut i: usize = 0;
            while i < nodes.len()
                invariant
                    0 <= i <= nodes@.len(),
                    self.outputs.wf(),
                    self.records == old(self).records,
                    self.continuation == old(self).continuation,
                    self.trial_observing == old(self).trial_observing,
                    self.unavailable == old(self).unavailable,
                    self.retire == old(self).retire,
                    self.ended == old(self).ended,
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Preparing,
                    !self.active.unwrap().back,
                    self.active.unwrap().nodes == old(self).active.unwrap().nodes,
                    self.active.unwrap().acknowledged == old(self).active.unwrap().acknowledged,
                    self.active.unwrap().form == old(self).active.unwrap().form,
                decreases nodes@.len() - i,
            {
                self.emit(Output::Command {
                    host: clone_string(&nodes[i].host),
                    launch: nodes[i].launch,
                    command: EngineCommand::Rollback {
                        reason: clone_string(&failure.reason),
                    },
                });
                i = i + 1;
            }
            self.set_stage_and_emit(Stage::Abandoned);
            self.finish_if_ended(now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let (epoch, claimed, generation, build, group, target_launches, target_hosts) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let mut tls: Vec<u64> = Vec::new();
                    let mut ti: usize = 0;
                    while ti < t.targets.len()
                        invariant
                            0 <= ti <= t.targets@.len(),
                        decreases t.targets@.len() - ti,
                    {
                        tls.push(t.targets[ti].launch);
                        ti = ti + 1;
                    }
                    let ths = Self::node_hosts(t.targets.as_slice());
                    (
                        t.plan.epoch,
                        t.claimed,
                        t.generation,
                        clone_opt_string(&t.build),
                        clone_string(&u.group),
                        tls,
                        ths,
                    )
                }
                ActiveForm::Generation => {
                    proof { self.lemma_wf_implies_spec_inv(); }
                    return;
                }
            },
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        if let Some(ridx) = records_find(&self.records, epoch) {
            let mut rec = clone_epoch_record(&self.records[ridx].1);
            rec.status = EpochStatus::Released;
            records_insert(&mut self.records, epoch, rec);
        }
        self.emit(Output::EpochRecorded {
            epoch,
            status: EpochStatus::Released,
            generation,
            build,
        });
        let mut li: usize = 0;
        while li < target_launches.len()
            invariant
                0 <= li <= target_launches@.len(),
                self.outputs.wf(),
                records_wf(self.records@),
                records_dom(self.records@).contains(epoch),
                unavail_wf(self.unavailable@),
                self.continuation == old(self).continuation,
                self.trial_observing == old(self).trial_observing,
                self.ended == old(self).ended,
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Preparing,
                !self.active.unwrap().back,
                self.active.unwrap().nodes == old(self).active.unwrap().nodes,
                self.active.unwrap().acknowledged == old(self).active.unwrap().acknowledged,
                self.active.unwrap().form == old(self).active.unwrap().form,
            decreases target_launches@.len() - li,
        {
            self.emit(Output::Stop {
                group: clone_string(&group),
                launch: target_launches[li],
            });
            li = li + 1;
        }
        self.set_stage_and_emit(Stage::Abandoned);
        if claimed && self.continuation.is_none() {
            let mut ret: Vec<u64> = Vec::new();
            ret.push(epoch);
            let steps = self.retire_everywhere_steps(ret.as_slice());
            self.start_claim_seq(
                steps,
                ClaimFinish::Abandon {
                    epoch,
                    hosts: target_hosts,
                    now_ns,
                },
            );
        } else {
            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    t.plan.retire.push(epoch);
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
            self.finish_if_ended(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn roll_back(&mut self, failure: Failure, failed: Option<usize>, now_ns: u64)
        requires
            old(self).wf(),
            match &old(self).active {
                Some(u) => u.stage == Stage::Switching || u.stage == Stage::Trial,
                None => true,
            },
            match (&old(self).active, failed) {
                (Some(u), Some(idx)) => match &u.form {
                    ActiveForm::Generation => idx < u.nodes@.len(),
                    ActiveForm::Epoch(t) => idx < t.targets@.len(),
                },
                _ => true,
            },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
            match &old(self).active {
                Some(u) if !(u.stage == Stage::Switching && u.back) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                _ => final(self).spec_view() == old(self).spec_view(),
            },
    {
        let already_rolling = match &self.active {
            None => true,
            Some(u) => stage_eq(u.stage, Stage::Switching) && u.back,
        };
        if already_rolling {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) => false,
            },
            None => return,
        };
        if let Some(mut u) = self.active.take() {
            if u.failure.is_none() {
                u.failure = Some(clone_failure(&failure));
            }
            u.back = true;
            self.active = Some(u);
        }
        self.set_stage_and_emit(Stage::Switching);

        if is_gen {
            let nodes = match &self.active {
                Some(u) => clone_nodes(u.nodes.as_slice()),
                None => Vec::new(),
            };
            let mut index: usize = 0;
            while index < nodes.len()
                invariant
                    0 <= index <= nodes@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == nodes@.len(),
                    match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                    self.ended@ == old(self).ended@,
                decreases nodes@.len() - index,
            {
                let is_failed = match failed {
                    Some(fidx) => fidx == index,
                    None => false,
                };
                if is_failed {
                    if let Some(mut u) = self.active.take() {
                        let ghost nlen = u.nodes@.len();
                        let _ = idx_set_insert(&mut u.acknowledged, index, Ghost(nlen));
                        self.active = Some(u);
                    }
                } else {
                    self.emit(Output::Command {
                        host: clone_string(&nodes[index].host),
                        launch: nodes[index].launch,
                        command: EngineCommand::Rollback {
                            reason: clone_string(&failure.reason),
                        },
                    });
                }
                index = index + 1;
            }
        } else {
            let mut still_serving: Vec<usize> = Vec::new();
            let mut promotes: Vec<(String, u64, EngineCommand)> = Vec::new();
            let mut stop_failed: Option<(String, u64)> = None;
            let mut record_released: Option<(u64, Option<u64>, Option<String>)> = None;

            if let Some(mut u) = self.active.take() {
                if let ActiveForm::Epoch(mut t) = u.form {
                    let epoch = t.plan.epoch;
                    record_released = Some((epoch, t.generation, clone_opt_string(&t.build)));
                    if let Some(idx) = failed {
                        let ghost tlen = t.targets@.len();
                        if idx_set_insert(&mut t.target_left, idx, Ghost(tlen)) {
                            stop_failed = Some((clone_string(&u.group), t.targets[idx].launch));
                        }
                    }
                    let ghost old_targets = t.targets@;
                    let ghost old_plan = t.plan;
                    let ghost old_parked = t.parked@;
                    let ghost old_serving = t.serving@;
                    let ghost old_target_left = t.target_left@;
                    let ghost old_drained = t.drained@;
                    let ghost old_prev_exited = t.previous_exited@;
                    let ghost old_weights_kept = t.weights_kept@;
                    let mut index: usize = 0;
                    while index < u.nodes.len()
                        invariant
                            0 <= index <= u.nodes@.len(),
                            t.targets@ == old_targets,
                            t.plan == old_plan,
                            t.parked@ == old_parked,
                            t.serving@ == old_serving,
                            t.target_left@ == old_target_left,
                            t.drained@ == old_drained,
                            t.previous_exited@ == old_prev_exited,
                            t.weights_kept@ == old_weights_kept,
                            idx_set_wf(t.relaunch_due@, u.nodes@.len()),
                            forall|k: int| 0 <= k < still_serving@.len() ==> still_serving@[k] < u.nodes@.len(),
                        decreases u.nodes@.len() - index,
                    {
                        if t.previous_stopped || idx_set_contains(&t.previous_exited, index) {
                            let ghost nlen = u.nodes@.len();
                            let _ = idx_set_insert(&mut t.relaunch_due, index, Ghost(nlen));
                        } else if !t.draining {
                            still_serving.push(index);
                        } else if idx_set_contains(&t.drained, index) {
                            let node = &u.nodes[index];
                            promotes.push((
                                clone_string(&node.host),
                                node.launch,
                                EngineCommand::Promote {
                                    recompute: t.plan.recompute,
                                    grow: drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice()),
                                },
                            ));
                        }
                        index = index + 1;
                    }
                    u.form = ActiveForm::Epoch(t);
                }
                self.active = Some(u);
            }
            if let Some((epoch, generation, build)) = record_released {
                if let Some(ridx) = records_find(&self.records, epoch) {
                    let mut rec = clone_epoch_record(&self.records[ridx].1);
                    rec.status = EpochStatus::Released;
                    records_insert(&mut self.records, epoch, rec);
                }
                self.emit(Output::EpochRecorded {
                    epoch,
                    status: EpochStatus::Released,
                    generation,
                    build,
                });
            }
            if let Some((group, launch)) = stop_failed {
                self.emit(Output::Stop { group, launch });
            }
            let mut pi: usize = 0;
            while pi < promotes.len()
                invariant
                    0 <= pi <= promotes@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
                    match &self.active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
                    self.ended@ == old(self).ended@,
                decreases promotes@.len() - pi,
            {
                let (h, l, cmd) = match &promotes[pi] {
                    (host, launch, EngineCommand::Promote { recompute, grow }) => (
                        clone_string(host),
                        *launch,
                        EngineCommand::Promote {
                            recompute: *recompute,
                            grow: *grow,
                        },
                    ),
                    (host, launch, _) => (clone_string(host), *launch, EngineCommand::Grow),
                };
                self.emit(Output::Command {
                    host: h,
                    launch: l,
                    command: cmd,
                });
                pi = pi + 1;
            }
            let mut si: usize = 0;
            while si < still_serving.len()
                invariant
                    0 <= si <= still_serving@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Switching,
                    self.active.unwrap().back,
                    self.active.unwrap().nodes@.len() == old(self).active.unwrap().nodes@.len(),
                    match &self.active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
                    self.ended@ == old(self).ended@,
                    forall|k: int| 0 <= k < still_serving@.len() ==> still_serving@[k] < self.active.unwrap().nodes@.len(),
                decreases still_serving@.len() - si,
            {
                self.previous_serves(still_serving[si]);
                si = si + 1;
            }
        }
        self.progress_rollback(now_ns);
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn prepared(u: &ActiveUpdate) -> (res: bool)
        ensures
            res ==> match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(t) => t.targets@.len() > 0,
            },
    {
        match &u.form {
            ActiveForm::Generation => u.acknowledged.len() == u.nodes.len(),
            ActiveForm::Epoch(t) => !t.targets.is_empty() && t.parked.len() == t.targets.len(),
        }
    }

    fn progress(&mut self, now_ns: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if self.continuation.is_some() {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let (stage, back, is_prepared) = match &self.active {
            Some(u) => (u.stage, u.back, Self::prepared(u)),
            None => {
                proof { self.lemma_wf_implies_spec_inv(); }
                return;
            }
        };
        match (stage, back) {
            (Stage::Preparing, _) if is_prepared => self.switch(now_ns),
            (Stage::Switching, false) => self.progress_switch(now_ns),
            (Stage::Switching, true) => self.progress_rollback(now_ns),
            _ => {}
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn switch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Preparing,
            !old(self).active.unwrap().back,
            match &old(self).active.unwrap().form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(t) => t.targets@.len() > 0,
            },
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        if let Some(mut u) = self.active.take() {
            u.switch_began_ns = Some(now_ns);
            self.active = Some(u);
        }
        self.set_stage_and_emit(Stage::Switching);
        let mut cmds: Vec<(String, u64, EngineCommand)> = Vec::new();
        if let Some(u) = &self.active {
            match &u.form {
                ActiveForm::Generation => {
                    let mut i: usize = 0;
                    while i < u.nodes.len()
                        invariant
                            0 <= i <= u.nodes@.len(),
                        decreases u.nodes@.len() - i,
                    {
                        let generation = match u.nodes[i].generation {
                            Some(g) => g,
                            None => 0,
                        };
                        cmds.push((
                            clone_string(&u.nodes[i].host),
                            u.nodes[i].launch,
                            EngineCommand::Switch { generation },
                        ));
                        i = i + 1;
                    }
                }
                ActiveForm::Epoch(t) => {
                    let mut i: usize = 0;
                    while i < t.targets.len()
                        invariant
                            0 <= i <= t.targets@.len(),
                        decreases t.targets@.len() - i,
                    {
                        let grow = grows_across(&t.targets[i], t.targets.as_slice(), u.nodes.as_slice());
                        cmds.push((
                            clone_string(&t.targets[i].host),
                            t.targets[i].launch,
                            EngineCommand::Promote {
                                recompute: t.plan.recompute,
                                grow,
                            },
                        ));
                        i = i + 1;
                    }
                }
            }
        }
        let mut ci: usize = 0;
        while ci < cmds.len()
            invariant
                0 <= ci <= cmds@.len(),
                self.wf(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                    _ => false,
                },
                !self.active.unwrap().back,
                self.ended@ == old(self).ended@,
            decreases cmds@.len() - ci,
        {
            let (host, launch, command) = match &cmds[ci] {
                (h, l, EngineCommand::Switch { generation }) => (
                    clone_string(h),
                    *l,
                    EngineCommand::Switch { generation: *generation },
                ),
                (h, l, EngineCommand::Promote { recompute, grow }) => (
                    clone_string(h),
                    *l,
                    EngineCommand::Promote {
                        recompute: *recompute,
                        grow: *grow,
                    },
                ),
                (h, l, _) => (clone_string(h), *l, EngineCommand::Prepare),
            };
            self.emit(Output::Command {
                host,
                launch,
                command,
            });
            ci = ci + 1;
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn progress_switch(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            !old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            spec_updater_same_or_settled(old(self).spec_view(), final(self).spec_view()),
    {
        let mut drain_cmds: Vec<(String, u64, u64, u64, bool, bool)> = Vec::new();
        let mut done = false;
        if let Some(mut u) = self.active.take() {
            match u.form {
                ActiveForm::Epoch(mut t) => {
                    if !t.draining && t.serving.len() == t.targets.len() {
                        t.draining = true;
                        let mut index: usize = 0;
                        while index < u.nodes.len()
                            invariant
                                0 <= index <= u.nodes@.len(),
                            decreases u.nodes@.len() - index,
                        {
                            if !idx_set_contains(&t.drained, index) {
                                let node = &u.nodes[index];
                                let shrink = drains_across(node, t.targets.as_slice(), t.plan.target_layouts.as_slice());
                                drain_cmds.push((
                                    clone_string(&node.host),
                                    node.launch,
                                    node.epoch,
                                    t.plan.drain_ms,
                                    shrink,
                                    t.plan.complete,
                                ));
                            }
                            index = index + 1;
                        }
                    }
                    done = t.draining && t.drained.len() == u.nodes.len();
                    u.form = ActiveForm::Epoch(t);
                }
                ActiveForm::Generation => {
                    done = u.acknowledged.len() == u.nodes.len();
                }
            }
            self.active = Some(u);
        }
        let mut di: usize = 0;
        while di < drain_cmds.len()
            invariant
                0 <= di <= drain_cmds@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases drain_cmds@.len() - di,
        {
            let (ref host, launch, epoch, deadline_ms, shrink, complete) = drain_cmds[di];
            self.emit(Output::Command {
                host: clone_string(host),
                launch,
                command: EngineCommand::Drain {
                    epoch,
                    deadline_ms,
                    shrink,
                    complete,
                },
            });
            di = di + 1;
        }
        if !done {
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }

        let prev_recs = match &self.active {
            Some(u) => self.previous_records(u),
            None => Vec::new(),
        };
        let mut target_trial_record: Option<(u64, Option<u64>, Option<String>)> = None;
        let mut switched_epochs: Vec<(u64, String)> = Vec::new();
        let mut rollback_asked: Option<Failure> = None;
        let mut stop_previous: Vec<(String, u64)> = Vec::new();
        let mut commit_asked = false;

        if let Some(mut u) = self.active.take() {
            u.switched_in_ns = match u.switch_began_ns {
                Some(began) => Some(sat_sub(now_ns, began)),
                None => None,
            };
            u.trial_began_ns = Some(now_ns);
            match u.form {
                ActiveForm::Generation => {
                    let mut ri: usize = 0;
                    while ri < prev_recs.len()
                        invariant
                            0 <= ri <= prev_recs@.len(),
                        decreases prev_recs@.len() - ri,
                    {
                        switched_epochs.push((prev_recs[ri], clone_string(&u.target_modules)));
                        ri = ri + 1;
                    }
                }
                ActiveForm::Epoch(mut t) => {
                    target_trial_record = Some((t.plan.epoch, t.generation, clone_opt_string(&t.build)));
                    if u.rollback_asked.is_none() && !keep_previous_eq(t.plan.keeps, KeepPrevious::Parked) {
                        t.previous_stopped = true;
                        let mut ni: usize = 0;
                        while ni < u.nodes.len()
                            invariant
                                0 <= ni <= u.nodes@.len(),
                            decreases u.nodes@.len() - ni,
                        {
                            stop_previous.push((clone_string(&u.group), u.nodes[ni].launch));
                            ni = ni + 1;
                        }
                    }
                    u.form = ActiveForm::Epoch(t);
                }
            }
            rollback_asked = u.rollback_asked.take();
            if rollback_asked.is_none() {
                commit_asked = u.commit_asked;
                u.commit_asked = false;
            }
            self.active = Some(u);
        }

        let mut si: usize = 0;
        while si < switched_epochs.len()
            invariant
                0 <= si <= switched_epochs@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                !self.active.unwrap().back,
                self.active.unwrap().switch_began_ns.is_some(),
                self.active.unwrap().trial_began_ns.is_some(),
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases switched_epochs@.len() - si,
        {
            let epoch = switched_epochs[si].0;
            let target_mods = clone_string(&switched_epochs[si].1);
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                let old_mods = rec.modules;
                rec.modules = target_mods;
                rec.previous = Some(old_mods);
                if epoch_status_eq(rec.status, EpochStatus::Serving) {
                    rec.status = EpochStatus::Trial;
                }
                records_insert(&mut self.records, epoch, rec);
            }
            self.emit(Output::EpochSwitched { epoch });
            si = si + 1;
        }
        if let Some((epoch, generation, build)) = target_trial_record {
            if let Some(ridx) = records_find(&self.records, epoch) {
                let mut rec = clone_epoch_record(&self.records[ridx].1);
                rec.status = EpochStatus::Trial;
                records_insert(&mut self.records, epoch, rec);
            }
            self.emit(Output::EpochRecorded {
                epoch,
                status: EpochStatus::Trial,
                generation,
                build,
            });
        }

        self.set_stage_and_emit(Stage::Trial);

        if let Some(failure) = rollback_asked {
            self.roll_back(failure, None, now_ns);
            proof { self.lemma_wf_implies_spec_inv(); }
            return;
        }
        let mut spi: usize = 0;
        while spi < stop_previous.len()
            invariant
                0 <= spi <= stop_previous@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Trial,
                !self.active.unwrap().back,
                match (&old(self).active.unwrap().form, &self.active.unwrap().form) {
                    (ActiveForm::Generation, ActiveForm::Generation) => true,
                    (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                    _ => false,
                },
                self.ended@ == old(self).ended@,
            decreases stop_previous@.len() - spi,
        {
            self.emit(Output::Stop {
                group: clone_string(&stop_previous[spi].0),
                launch: stop_previous[spi].1,
            });
            spi = spi + 1;
        }
        if commit_asked {
            self.committed(now_ns);
        }
        proof { self.lemma_wf_implies_spec_inv(); }
    }

    fn committed(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Trial,
            !old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            match &old(self).active {
                Some(u) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Generation, ActiveForm::Generation) => true,
                            (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                            _ => false,
                        }
                        && final(self).active.unwrap().stage == Stage::Committed
                        && !final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::Committed)))
                }
                None => true,
            },
    {
        let prev_recs = match &self.active {
            Some(u) => self.previous_records(u),
            None => Vec::new(),
        };
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) => false,
            },
            None => return,
        };
        if is_gen {
            let mut ri: usize = 0;
            while ri < prev_recs.len()
                invariant
                    0 <= ri <= prev_recs@.len(),
                    self.wf(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Trial,
                    !self.active.unwrap().back,
                    match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                    self.ended@ == old(self).ended@,
                decreases prev_recs@.len() - ri,
            {
                let epoch = prev_recs[ri];
                if let Some(ridx) = records_find(&self.records, epoch) {
                    let mut rec = clone_epoch_record(&self.records[ridx].1);
                    rec.previous = None;
                    rec.status = EpochStatus::Serving;
                    records_insert(&mut self.records, epoch, rec);
                }
                self.emit(Output::EpochCommitted { epoch });
                ri = ri + 1;
            }
            self.set_stage_and_emit(Stage::Committed);
            let nodes = match &self.active {
                Some(u) => clone_nodes(u.nodes.as_slice()),
                None => Vec::new(),
            };
            let mut ni: usize = 0;
            while ni < nodes.len()
                invariant
                    0 <= ni <= nodes@.len(),
                    self.outputs.wf(),
                    records_wf(self.records@),
                    unavail_wf(self.unavailable@),
                    self.ended@ == old(self).ended@,
                    self.ended@.len() <= ENDED_KEPT,
                    forall|i: int| 0 <= i < self.ended@.len() ==> (#[trigger] self.ended@[i]).1.spec_ended(),
                    self.continuation.is_none(),
                    self.active.is_some(),
                    self.active.unwrap().number == old(self).active.unwrap().number,
                    self.active.unwrap().stage == Stage::Committed,
                    !self.active.unwrap().back,
                    idx_set_wf(self.active.unwrap().acknowledged@, self.active.unwrap().nodes@.len()),
                    match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                decreases nodes@.len() - ni,
            {
                self.emit(Output::Command {
                    host: clone_string(&nodes[ni].host),
                    launch: nodes[ni].launch,
                    command: EngineCommand::Commit,
                });
                ni = ni + 1;
            }
            self.finish_if_ended(now_ns);
            return;
        }

        let (epoch, generation, build, targets, hosts, group, stop_nodes, released_hosts, claim_steps) = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Epoch(t) => {
                    let epoch = t.plan.epoch;
                    let generation = t.generation;
                    let build = clone_opt_string(&t.build);
                    let targets = clone_nodes(t.targets.as_slice());
                    let hosts = Self::hosts(u);
                    let group = clone_string(&u.group);
                    let mut stop_nodes: Vec<u64> = Vec::new();
                    let mut ni: usize = 0;
                    while ni < u.nodes.len()
                        invariant
                            0 <= ni <= u.nodes@.len(),
                        decreases u.nodes@.len() - ni,
                    {
                        stop_nodes.push(u.nodes[ni].launch);
                        ni = ni + 1;
                    }
                    let released_hosts = Self::node_hosts(u.nodes.as_slice());
                    let prev_epochs = Self::previous_epochs(u);
                    let mut retired: Vec<u64> = Vec::new();
                    let mut shared: Vec<u64> = Vec::new();
                    let mut pi: usize = 0;
                    while pi < prev_epochs.len()
                        invariant
                            0 <= pi <= prev_epochs@.len(),
                        decreases prev_epochs@.len() - pi,
                    {
                        let pe = prev_epochs[pi];
                        if Self::bystanders_of(u, pe).is_empty() {
                            retired.push(pe);
                        } else {
                            shared.push(pe);
                        }
                        pi = pi + 1;
                    }
                    let mut steps = Self::build_claim_steps(
                        hosts.as_slice(),
                        epoch,
                        targets.as_slice(),
                        retired.as_slice(),
                        &[],
                        0,
                    );
                    let mut si: usize = 0;
                    while si < shared.len()
                        invariant
                            0 <= si <= shared@.len(),
                        decreases shared@.len() - si,
                    {
                        let prev = shared[si];
                        let mut moved: Vec<Node> = Vec::new();
                        let mut mi: usize = 0;
                        while mi < u.nodes.len()
                            invariant
                                0 <= mi <= u.nodes@.len(),
                            decreases u.nodes@.len() - mi,
                        {
                            if u.nodes[mi].epoch == prev {
                                moved.push(clone_node(&u.nodes[mi]));
                            }
                            mi = mi + 1;
                        }
                        let staying = Self::bystanders_of(u, prev);
                        let rel_steps = Self::build_claim_steps(
                            hosts.as_slice(),
                            prev,
                            staying.as_slice(),
                            &[],
                            moved.as_slice(),
                            si + 1,
                        );
                        Self::append_claim_steps(&mut steps, rel_steps);
                        si = si + 1;
                    }
                    (
                        epoch,
                        generation,
                        build,
                        targets,
                        hosts,
                        group,
                        stop_nodes,
                        released_hosts,
                        steps,
                    )
                }
                ActiveForm::Generation => return,
            },
            None => return,
        };

        if let Some(ridx) = records_find(&self.records, epoch) {
            let mut rec = clone_epoch_record(&self.records[ridx].1);
            rec.status = EpochStatus::Serving;
            records_insert(&mut self.records, epoch, rec);
        }
        self.emit(Output::EpochRecorded {
            epoch,
            status: EpochStatus::Serving,
            generation,
            build,
        });
        self.set_stage_and_emit(Stage::Committed);
        let mut hi: usize = 0;
        while hi < hosts.len()
            invariant
                0 <= hi <= hosts@.len(),
                self.claim_ready_wf(&ClaimFinish::Commit {
                    released_hosts,
                    targets,
                    now_ns,
                }),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.ended@ == old(self).ended@,
            decreases hosts@.len() - hi,
        {
            self.emit(Output::Publish {
                host: clone_string(&hosts[hi]),
                epoch,
            });
            hi = hi + 1;
        }
        let mut sni: usize = 0;
        while sni < stop_nodes.len()
            invariant
                0 <= sni <= stop_nodes@.len(),
                self.claim_ready_wf(&ClaimFinish::Commit {
                    released_hosts,
                    targets,
                    now_ns,
                }),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.ended@ == old(self).ended@,
            decreases stop_nodes@.len() - sni,
        {
            self.emit(Output::Stop {
                group: clone_string(&group),
                launch: stop_nodes[sni],
            });
            sni = sni + 1;
        }
        self.start_claim_seq(
            claim_steps,
            ClaimFinish::Commit {
                released_hosts,
                targets,
                now_ns,
            },
        );
    }

    fn progress_rollback(&mut self, now_ns: u64)
        requires
            old(self).wf(),
            old(self).continuation.is_none(),
            old(self).active.is_some(),
            old(self).active.unwrap().stage == Stage::Switching,
            old(self).active.unwrap().back,
        ensures
            final(self).wf(),
            match &old(self).active {
                Some(u) => {
                    ||| (final(self).active.is_some()
                        && final(self).active.unwrap().number == u.number
                        && match (&u.form, &final(self).active.unwrap().form) {
                            (ActiveForm::Generation, ActiveForm::Generation) => true,
                            (ActiveForm::Epoch(_), ActiveForm::Epoch(_)) => true,
                            _ => false,
                        }
                        && final(self).active.unwrap().back
                        && final(self).ended@ == old(self).ended@)
                    ||| (final(self).active.is_none()
                        && !final(self).trial_observing
                        && final(self).continuation.is_none()
                        && final(self).ended@ == spec_ended_append(old(self).ended@, (u.number, Stage::RolledBack)))
                }
                None => true,
            },
    {
        let all_serve = match &self.active {
            Some(u) => u.acknowledged.len() == u.nodes.len(),
            None => false,
        };
        if !all_serve {
            return;
        }
        let is_gen = match &self.active {
            Some(u) => match &u.form {
                ActiveForm::Generation => true,
                ActiveForm::Epoch(_) => false,
            },
            None => return,
        };
        if is_gen {
            let trial_began = match &self.active {
                Some(u) => u.trial_began_ns.is_some(),
                None => false,
            };
            if trial_began {
                let prev_recs = match &self.active {
                    Some(u) => self.previous_records(u),
                    None => Vec::new(),
                };
                let mut ri: usize = 0;
                while ri < prev_recs.len()
                    invariant
                        0 <= ri <= prev_recs@.len(),
                        self.wf(),
                        self.continuation.is_none(),
                        self.active.is_some(),
                        self.active.unwrap().number == old(self).active.unwrap().number,
                        self.active.unwrap().stage == Stage::Switching,
                        self.active.unwrap().back,
                        match &self.active.unwrap().form { ActiveForm::Generation => true, _ => false },
                        self.ended@ == old(self).ended@,
                    decreases prev_recs@.len() - ri,
                {
                    let epoch = prev_recs[ri];
                    if let Some(ridx) = records_find(&self.records, epoch) {
                        let mut rec = clone_epoch_record(&self.records[ridx].1);
                        if let Some(prev) = rec.previous.take() {
                            rec.modules = prev;
                        }
                        rec.status = EpochStatus::Serving;
                        records_insert(&mut self.records, epoch, rec);
                    }
                    self.emit(Output::EpochRolledBack { epoch });
                    ri = ri + 1;
                }
            }
            self.set_stage_and_emit(Stage::RolledBack);
            self.finish_if_ended(now_ns);
            return;
        }

        let mut drain_targets: Vec<(String, u64, u64, u64, bool, bool)> = Vec::new();
        let mut all_left = false;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                if !t.targets_draining {
                    t.targets_draining = true;
                    let mut index: usize = 0;
                    while index < t.targets.len()
                        invariant
                            0 <= index <= t.targets@.len(),
                        decreases t.targets@.len() - index,
                    {
                        if !idx_set_contains(&t.target_left, index) {
                            let target = &t.targets[index];
                            let shrink = grows_across(target, t.targets.as_slice(), u.nodes.as_slice());
                            drain_targets.push((
                                clone_string(&target.host),
                                target.launch,
                                t.plan.epoch,
                                t.plan.drain_ms,
                                shrink,
                                t.plan.complete,
                            ));
                        }
                        index = index + 1;
                    }
                }
                all_left = t.target_left.len() == t.targets.len();
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let mut dti: usize = 0;
        while dti < drain_targets.len()
            invariant
                0 <= dti <= drain_targets@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                self.active.unwrap().back,
                match &self.active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
                self.ended@ == old(self).ended@,
            decreases drain_targets@.len() - dti,
        {
            let (ref host, launch, epoch, deadline_ms, shrink, complete) = drain_targets[dti];
            self.emit(Output::Command {
                host: clone_string(host),
                launch,
                command: EngineCommand::Drain {
                    epoch,
                    deadline_ms,
                    shrink,
                    complete,
                },
            });
            dti = dti + 1;
        }
        if !all_left {
            return;
        }

        let mut extracted: Option<(String, Vec<u64>, Vec<u64>, Vec<String>)> = None;
        if let Some(mut u) = self.active.take() {
            if let ActiveForm::Epoch(mut t) = u.form {
                t.plan.retire.push(t.plan.epoch);
                let retire = clone_u64_vec(t.plan.retire.as_slice());
                t.plan.retire.clear();
                let released = Self::node_hosts(t.targets.as_slice());
                let mut stops: Vec<u64> = Vec::new();
                let mut ti: usize = 0;
                while ti < t.targets.len()
                    invariant
                        0 <= ti <= t.targets@.len(),
                    decreases t.targets@.len() - ti,
                {
                    stops.push(t.targets[ti].launch);
                    ti = ti + 1;
                }
                extracted = Some((clone_string(&u.group), stops, retire, released));
                u.form = ActiveForm::Epoch(t);
            }
            self.active = Some(u);
        }
        let (group, stop_launches, retire, released_hosts) = match extracted {
            Some(v) => v,
            None => return,
        };
        let mut sli: usize = 0;
        while sli < stop_launches.len()
            invariant
                0 <= sli <= stop_launches@.len(),
                self.wf(),
                self.continuation.is_none(),
                self.active.is_some(),
                self.active.unwrap().number == old(self).active.unwrap().number,
                self.active.unwrap().stage == Stage::Switching,
                self.active.unwrap().back,
                match &self.active.unwrap().form { ActiveForm::Epoch(_) => true, _ => false },
                self.ended@ == old(self).ended@,
            decreases stop_launches@.len() - sli,
        {
            self.emit(Output::Stop {
                group: clone_string(&group),
                launch: stop_launches[sli],
            });
            sli = sli + 1;
        }
        let steps = self.retire_everywhere_steps(retire.as_slice());
        self.start_claim_seq(
            steps,
            ClaimFinish::Rollback {
                released_hosts,
                now_ns,
            },
        );
    }
}

/// Concrete-to-abstract step relation connecting every [`Updater::take`] input directly to the
/// corresponding TLA+ action (`Updater.tla` / `spec_next`).
pub open spec fn spec_updater_step_for_input(pre: SpecUpdater, post: SpecUpdater, input: Input) -> bool {
    match input {
        Input::Apply { spec, .. } => {
            if pre.active.is_some() {
                post == pre
            } else {
                match spec.form {
                    UpdateForm::Generation => spec_updater_start_generation(pre, post, spec.number),
                    UpdateForm::Epoch(plan) => spec_updater_start_epoch(pre, post, spec.number, plan.epoch),
                }
            }
        }
        Input::Events { .. } => spec_updater_same_or_settled(pre, post),
        Input::Commit { .. } => spec_updater_commit(pre, post),
        Input::Rollback { .. } => spec_updater_rollback(pre, post),
        Input::RoomMade { .. } => spec_updater_same_or_settled(pre, post),
        Input::Relaunched { .. } => spec_updater_same_or_settled(pre, post),
        Input::BeginTrial => spec_updater_begin_trial(pre, post),
        Input::ThresholdFailed { update, .. } => spec_updater_threshold(pre, post, update),
        Input::Tick { .. } => spec_updater_tick(pre, post),
        Input::PromoteStandby { .. } => post == pre,
        Input::EffectReply(_) => spec_updater_same_or_settled(pre, post),
    }
}

/// Refinement theorem: every concrete `Updater::take` step (with fresh update number w.r.t. `cur`)
/// lifts to a valid transition of `spec_next` on `SpecState` and therefore preserves `spec_inv`
/// and every safety property (C1, C2, C3, E1–E4).
pub proof fn lemma_take_refines_spec_next(
    pre: Updater,
    post: Updater,
    input: Input,
    s: SpecState,
) -> (post_s: SpecState)
    requires
        pre.inv(),
        post.inv(),
        Updater::spec_step(pre, post, input),
        spec_inv(s),
        s.daemon == pre.spec_view(),
        match input {
            Input::Apply { spec, .. } => s.cur != 0 ==> spec.number as nat != s.cur,
            _ => true,
        },
    ensures
        post_s.daemon == post.spec_view(),
        spec_next(s, post_s),
        spec_inv(post_s),
{
    let commit_decided_post = s.commit_decided
        || (match post.spec_view().active { Some(u) => u.stage == Stage::Committed, None => false })
        || (exists|k: int| 0 <= k < post.spec_view().ended.len() && (#[trigger] post.spec_view().ended[k]).1 == Stage::Committed);
    let post_s = SpecState {
        daemon: post.spec_view(),
        commit_decided: commit_decided_post,
        ..s
    };
    match input {
        Input::Apply { spec, .. } => {
            if pre.spec_view().active.is_some() {
                assert(post_s == s);
            } else {
                match spec.form {
                    UpdateForm::Generation => {
                        assert(spec_start_generation(s, post_s));
                    }
                    UpdateForm::Epoch(_) => {
                        assert(spec_start_epoch(s, post_s));
                    }
                }
            }
        }
        Input::Events { .. } | Input::RoomMade { .. } | Input::Relaunched { .. } => {
            assert(spec_engine_event(s, post_s));
        }
        Input::Commit { .. } => {
            assert(spec_commit(s, post_s));
        }
        Input::Rollback { .. } => {
            assert(spec_rollback(s, post_s));
        }
        Input::BeginTrial => {
            assert(spec_begin_trial(s, post_s));
        }
        Input::ThresholdFailed { .. } => {
            assert(spec_threshold(s, post_s));
        }
        Input::Tick { .. } => {
            assert(spec_tick(s, post_s));
        }
        Input::PromoteStandby { .. } => {
            assert(post_s == s);
        }
        Input::EffectReply(_) => {
            assert(spec_node_reply(s, post_s));
        }
    }
    lemma_spec_next_preserves_inv(s, post_s);
    post_s
}

impl Machine for Updater {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        spec_updater_step_for_input(pre.spec_view(), post.spec_view(), input)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Apply { spec, now_ns } => self.apply_update(spec, now_ns),
            Input::Events { events, now_ns } => self.handle_events(events, now_ns),
            Input::Commit { now_ns } => self.handle_commit(now_ns),
            Input::Rollback { failure, now_ns } => self.handle_rollback(failure, now_ns),
            Input::RoomMade {
                update,
                host,
                launch,
                id,
                devices_desc,
                made,
                now_ns,
            } => self.handle_room_made(update, host, launch, id, devices_desc, made, now_ns),
            Input::Relaunched {
                previous,
                launch,
                now_ns,
            } => self.handle_relaunched(previous, launch, now_ns),
            Input::BeginTrial => {
                let in_trial = match &self.active {
                    Some(u) => stage_eq(u.stage, Stage::Trial),
                    None => false,
                };
                if in_trial {
                    self.trial_observing = true;
                }
            }
            Input::ThresholdFailed {
                update,
                failure,
                now_ns,
            } => {
                let should_rollback = self.trial_observing && match &self.active {
                    Some(u) => u.number == update && stage_eq(u.stage, Stage::Trial),
                    None => false,
                };
                if should_rollback {
                    self.roll_back(failure, None, now_ns);
                    self.finish_if_ended(now_ns);
                }
                proof { self.lemma_wf_implies_spec_inv(); }
            }
            Input::Tick { now_ns } => {
                let expired = match &self.active {
                    Some(u) => {
                        stage_eq(u.stage, Stage::Trial)
                            && match u.trial_began_ns {
                                Some(began) => sat_add(began, u.trial_ns) <= now_ns,
                                None => false,
                            }
                    }
                    None => false,
                };
                if expired {
                    self.handle_commit(now_ns);
                }
            }
            Input::PromoteStandby {
                host,
                group,
                rank,
                launch,
            } => {
                self.emit(Output::Adopt {
                    host: clone_string(&host),
                    group,
                    rank,
                    launch,
                });
                self.emit(Output::Command {
                    host,
                    launch,
                    command: EngineCommand::Promote {
                        recompute: false,
                        grow: false,
                    },
                });
            }
            Input::EffectReply(reply) => self.handle_effect_reply(reply),
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.outputs.pop_front()
    }
}

} // verus!

// =============================================================================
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
    pub epoch: Option<ActiveEpochModel>,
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
    pub keeps: KeepPrevious,
    pub recompute: bool,
    pub complete: bool,
    pub target_layouts: Vec<String>,
    pub retire: Vec<u64>,
    pub bystanders: Vec<Node>,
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

    /// Complete convergence-model view of the active update (`Updater.tla` `u`).
    pub fn active_model(&self) -> Option<ActiveModel> {
        let u = self.active.as_ref()?;
        let epoch = match &u.form {
            ActiveForm::Generation => None,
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
                keeps: t.plan.keeps,
                recompute: t.plan.recompute,
                complete: t.plan.complete,
                target_layouts: t.plan.target_layouts.clone(),
                retire: t.plan.retire.clone(),
                bystanders: t.plan.bystanders.clone(),
            }),
        };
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
            epoch,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness;
    use crate::machine::drain;

    fn gen_spec() -> UpdateSpec {
        UpdateSpec {
            number: 1,
            digest: "d1".to_owned(),
            serving_epoch: 1,
            group: "engine".to_owned(),
            target_modules: "next".to_owned(),
            has_package_source: false,
            nodes: vec![
                Node::new(
                    "rank-0".to_owned(),
                    0,
                    4,
                    4,
                    vec![Scope {
                        group: "model".to_owned(),
                        rank: 0,
                    }],
                    "L0".to_owned(),
                    1,
                ),
                Node::new(
                    "rank-1".to_owned(),
                    1,
                    5,
                    5,
                    vec![Scope {
                        group: "model".to_owned(),
                        rank: 1,
                    }],
                    "L0".to_owned(),
                    1,
                ),
            ],
            trial_ns: 1_000,
            form: UpdateForm::Generation,
        }
    }

    #[test]
    fn generation_update_commits_on_tick_and_replays_deterministically() {
        let mut u = Updater::new();
        u.record_epoch(
            1,
            EpochRecord {
                status: EpochStatus::Serving,
                modules: "base".to_owned(),
                previous: None,
                generation: Some(1),
            },
        );

        let inputs = vec![
            Input::Apply {
                spec: gen_spec(),
                now_ns: 10,
            },
            Input::Events {
                events: vec![
                    EngineEvent::Report {
                        host: "rank-0".to_owned(),
                        launch: 4,
                        report: EngineReport::Prepared {
                            generation: 2,
                            uncompared: Vec::new(),
                        },
                    },
                    EngineEvent::Report {
                        host: "rank-1".to_owned(),
                        launch: 5,
                        report: EngineReport::Prepared {
                            generation: 2,
                            uncompared: Vec::new(),
                        },
                    },
                ],
                now_ns: 20,
            },
            Input::Events {
                events: vec![
                    EngineEvent::Report {
                        host: "rank-0".to_owned(),
                        launch: 4,
                        report: EngineReport::Switched { generation: 2 },
                    },
                    EngineEvent::Report {
                        host: "rank-1".to_owned(),
                        launch: 5,
                        report: EngineReport::Switched { generation: 2 },
                    },
                ],
                now_ns: 30,
            },
            Input::Tick { now_ns: 1_030 },
        ];

        let mut trace = Vec::new();
        for input in inputs {
            u.take(input.clone());
            let out = drain(&mut u);
            assert!(u.check().is_ok());
            trace.push((input, out));
        }
        assert_eq!(u.stage_of(1), Some(Stage::Committed));
        assert_eq!(u.epochs()[&1].modules, "next");
        assert_eq!(u.epochs()[&1].status, EpochStatus::Serving);

        let mut replay_u = Updater::new();
        replay_u.record_epoch(
            1,
            EpochRecord {
                status: EpochStatus::Serving,
                modules: "base".to_owned(),
                previous: None,
                generation: Some(1),
            },
        );
        assert_eq!(
            harness::replay_checked(&mut replay_u, trace, Updater::check),
            Ok(4)
        );
    }

    #[test]
    fn shared_harness_enumerates_generation_updater_without_invariant_violations() {
        let mut start = Updater::new();
        start.record_epoch(
            1,
            EpochRecord {
                status: EpochStatus::Serving,
                modules: "base".to_owned(),
                previous: None,
                generation: Some(1),
            },
        );
        start.take(Input::Apply {
            spec: gen_spec(),
            now_ns: 0,
        });
        let _ = drain(&mut start);

        let alphabet = vec![
            Input::Events {
                events: vec![EngineEvent::Report {
                    host: "rank-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    },
                }],
                now_ns: 10,
            },
            Input::Events {
                events: vec![EngineEvent::Report {
                    host: "rank-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Prepared {
                        generation: 2,
                        uncompared: Vec::new(),
                    },
                }],
                now_ns: 10,
            },
            Input::Events {
                events: vec![EngineEvent::Report {
                    host: "rank-0".to_owned(),
                    launch: 4,
                    report: EngineReport::Switched { generation: 2 },
                }],
                now_ns: 20,
            },
            Input::Events {
                events: vec![EngineEvent::Report {
                    host: "rank-1".to_owned(),
                    launch: 5,
                    report: EngineReport::Switched { generation: 2 },
                }],
                now_ns: 20,
            },
            Input::Commit { now_ns: 30 },
            Input::Rollback {
                failure: Failure::new(FailureKind::Decision, "op".to_owned()),
                now_ns: 30,
            },
        ];

        let mut ends = BTreeSet::new();
        let report = harness::enumerate(
            start,
            6,
            Clone::clone,
            |s, _| s.clone(),
            |s| {
                format!(
                    "{:?}|{:?}|{:?}",
                    s.in_flight(),
                    s.ended_updates(),
                    s.active
                        .as_ref()
                        .map(|u| (&u.acknowledged, u.back, u.commit_asked, u.rollback_asked.is_some()))
                )
            },
            |_| alphabet.clone(),
            Updater::check,
            |t| {
                for (_, stage) in t.post.ended_updates() {
                    ends.insert(*stage);
                }
            },
        )
        .unwrap();

        assert!(report.states > 3 && report.transitions > 10);
        assert!(ends.contains(&Stage::Committed));
        assert!(ends.contains(&Stage::Abandoned));
    }
}

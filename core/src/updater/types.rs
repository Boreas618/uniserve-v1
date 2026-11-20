//! Public vocabulary, internal concrete state types, and pure helpers for [`Updater`].

use std::collections::{BTreeMap, BTreeSet};

use vstd::prelude::*;

use crate::collections::FifoQueue;
#[cfg(verus_keep_ghost)]
use super::spec::SpecEpochRecord;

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

pub(super) fn fmt_shared_host(host: &str, serving: u64) -> String {
    let mut out = String::new();
    out.push_str(host);
    out.push_str(": epoch ");
    push_u64(&mut out, serving);
    out.push_str(" serves other replicas on the host, which keep its storage");
    out
}

pub(super) fn fmt_room_refused(host: &str, devices_desc: &str, refused: &str) -> String {
    let mut out = String::new();
    out.push_str("the serving epoch could not make room for the target on ");
    out.push_str(host);
    out.push_str(" (");
    out.push_str(devices_desc);
    out.push_str("): ");
    out.push_str(refused);
    out
}

pub(super) fn fmt_ended_active(number: u64) -> String {
    let mut out = String::new();
    out.push_str("ended update ");
    push_u64(&mut out, number);
    out.push_str(" still occupies active slot");
    out
}

pub(super) fn sat_add(a: u64, b: u64) -> u64 {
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
}

#[derive(Clone, Debug)]
pub(super) enum ActiveForm {
    Generation,
    Epoch(Box<EpochTrial>),
}

/// State of the single update currently in flight.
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
pub(super) enum Continuation {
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
    pub(super) records: Vec<(u64, EpochRecord)>,
    pub(super) active: Option<ActiveUpdate>,
    pub(super) continuation: Option<Continuation>,
    pub(super) trial_observing: bool,
    pub(super) unavailable: Vec<(String, UnavailableMark)>,
    pub(super) retire: Vec<u64>,
    pub(super) ended: Vec<(u64, Stage)>,
    pub(super) outputs: FifoQueue<Output>,
}

impl Default for Updater {
    fn default() -> Self {
        Self::new()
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


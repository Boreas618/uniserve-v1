//! Serving replicas, standby lifecycle, failure recovery, and replica-set registry.
//!
//! Each independent replica owns its request hold, migrator, served arguments, standby
//! failure-domain state, and recovery loop. [`super::replicas::Replicas`] owns the shared serving
//! set, active request processor/processors, adapter table, routing schedule, and deployment
//! replacement lock.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::Context as _;
use hlse_core::updater as core;
use proto::admin::ServingState;
use proto::request::{Request, wire};
use tokio::sync::watch;
use tracing::{debug, info, warn};

use super::prepare::stats_sink;
use super::replay_buffer::ReplayBuffer;
use super::standby::{
    Action, Input as StandbyInput, RunningProcess, StandbyOptions, StandbyRoom, Standbys, Storage,
    drive as drive_standbys, rooms, storage_policy,
};
use super::wal::{Migrator, Next, RequestCheckpoint, RequestEvents, Router, Wal};
use crate::config::Config;
use crate::engine::client::{
    EngineClient, EngineOp, EngineReply, EngineState, Program, StateSeeds, SubmitError,
};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp, NodeReply};
use crate::engine::hold::{AdmissionGate, GateChanges, GateState, GateTarget};
use crate::epoch::Epochs;
use crate::node::switchover::ReplicaSnapshot;
use crate::observation::record::Recorder;
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

/// One scheduler's live load slot used when selecting a replica for a request.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub(super) replica: u32,
    pub(super) scheduler: u32,
    pub(super) running: usize,
    /// The positions (tokens) a request routed here can take, free or held by cached blocks no
    /// request holds, as the scheduler's report states them (`Pages::positions`); `None` before
    /// the scheduler's first report.
    pub(super) free: Option<u64>,
}

/// Selected LoRA adapter identity passed on requests targeting a loaded adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSelection {
    pub slot: u32,
    pub identity: String,
}

/// A LoRA adapter the workers hold.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Adapter {
    /// The slot of the workers' adapter pool it lies in.
    pub(crate) slot: u32,
    /// What keeps its cache entries apart from every other adapter's, one
    /// loaded into the same slot before included: its name and a load's
    /// random identity.
    pub(crate) identity: String,
    /// The adapter's directory (`lora_path`), from which a new engine's workers load it again.
    pub(crate) path: String,
}

/// The standby started beside a replica's serving engine: a parked engine of the serving
/// epoch on every host its worker group spans, promoted in place together when the serving
/// engine is lost.
pub(crate) struct Standby {
    /// The standby world's scheduler node client, which holds its peers'.
    client: Arc<EngineClient>,
    /// Each host's standby engine and the launch number it was started under, from the
    /// deployment's one allocator, in the world's order.
    launches: Vec<(String, u64)>,
    /// The packages this standby's engines serve with, the built-in packages and the
    /// deployment's.
    program: Program,
}

/// What one replica serves, of which the deployment's status is made.
pub(crate) struct ReplicaStatus {
    /// The lifecycle state of the engine the replica's requests go to.
    pub(crate) engine: ServingState,
    /// Why the engine failed or no engine will serve.
    pub(crate) reason: Option<String>,
    /// The epoch the replica executes, or last executed while no engine serves it.
    pub(crate) epoch: u64,
    /// The requests the serving engine has in flight.
    pub(crate) in_flight: usize,
    /// The launch number of the engine that serves (the scheduler node's, for a world
    /// over several hosts); `None` while none serves, or for an engine this daemon did not
    /// start.
    pub(crate) launch: Option<u64>,
    /// The launch number of each member of the parked standby beside the serving engine, in
    /// the world's order: the serving launch a promotion leaves is its first.
    pub(crate) standby: Vec<u64>,
}

/// Deployment and per-worker-group `mem_fraction_static` limits enforced on a serving engine.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FractionLimits {
    pub(crate) deployment: f64,
    pub(crate) groups: BTreeMap<String, f64>,
}

impl FractionLimits {
    fn from_engine(engine: &proto::config::EngineConfig) -> Self {
        let groups = engine
            .parallel
            .worker_groups
            .iter()
            .filter_map(|group| Some((group.id.0.clone(), group.mem_fraction_static?)))
            .collect();
        Self {
            deployment: engine.mem_fraction_static,
            groups,
        }
    }

    fn raised_for(&self, target: &proto::config::EngineConfig) -> Option<Self> {
        let raised_dep = self.deployment.max(target.mem_fraction_static.min(1.0));
        let mut raised_groups = self.groups.clone();
        let mut any_raised = raised_dep > self.deployment;
        for (group_id, frac) in &mut raised_groups {
            let target_group_frac = target
                .parallel
                .worker_groups
                .iter()
                .find(|g| g.id.0 == *group_id)
                .and_then(|g| g.mem_fraction_static)
                .unwrap_or(target.mem_fraction_static)
                .min(1.0);
            if target_group_frac > *frac {
                *frac = target_group_frac;
                any_raised = true;
            }
        }
        any_raised.then_some(Self {
            deployment: raised_dep,
            groups: raised_groups,
        })
    }
}

/// Active temporary GPU memory fraction boost bound to one specific serving [`EngineClient`].
struct ActiveFractionBoost {
    token: u64,
    client: std::sync::Weak<EngineClient>,
    baseline: FractionLimits,
    /// True once the owning [`FractionBoostGuard`] ended with a failed `LowerFractions` restore
    /// on a still-living engine; allows explicit reconciliation or reuse of the authoritative
    /// `baseline` on the next epoch update while still rejecting concurrent active guards.
    restore_failed: bool,
}

/// Single authoritative ledger on [`Replica`] recording any temporarily borrowed GPU memory
/// fraction ceiling boost for an in-flight epoch update.
#[derive(Default)]
struct FractionLedger {
    active: Option<ActiveFractionBoost>,
    next_token: u64,
}

impl FractionLedger {
    /// Retires any recorded boost whose boosted [`EngineClient`] is dead, dropped, or no longer
    /// the replica's current serving client.
    fn retire_if_stale(&mut self, current: Option<&Arc<EngineClient>>) {
        let still_live = self.active.as_ref().is_some_and(|entry| {
            entry.client.upgrade().is_some_and(|boosted| {
                boosted.is_alive() && current.is_some_and(|curr| Arc::ptr_eq(curr, &boosted))
            })
        });
        if !still_live {
            self.active = None;
        }
    }
}

/// RAII guard for one serving replica's temporarily raised GPU memory fraction ceiling.
///
/// Automatically restores the baseline limits on drop if the guard is neither committed
/// ([`Self::commit`]) nor explicitly restored ([`Self::restore`]).
pub(crate) struct FractionBoostGuard {
    replica: Arc<Replica>,
    client: Arc<EngineClient>,
    token: u64,
    baseline: FractionLimits,
    runtime: Option<tokio::runtime::Handle>,
    active: bool,
}

impl FractionBoostGuard {
    /// The replica whose fraction ceiling this guard borrowed.
    pub(crate) fn replica(&self) -> &Arc<Replica> {
        &self.replica
    }

    /// Commits the epoch transition so this guard releases its ledger reservation without lowering
    /// the retired or upgraded engine.
    pub(crate) fn commit(mut self) {
        self.active = false;
        self.replica.clear_fraction_boost(self.token);
    }

    /// Explicitly restores the serving engine's baseline GPU memory fraction ceiling.
    ///
    /// Keeps the ledger entry intact and returns `Err` if `EngineOp::LowerFractions` fails on a
    /// live serving engine so daemon ledger state never silently diverges from the engine.
    pub(crate) async fn restore(mut self) -> Result<(), String> {
        self.active = false;
        self.replica
            .restore_fraction_boost(self.token, &self.client, &self.baseline)
            .await
    }
}

impl Drop for FractionBoostGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let replica = Arc::clone(&self.replica);
        let client = Arc::clone(&self.client);
        let token = self.token;
        let baseline = self.baseline.clone();
        warn!(
            replica = replica.ordinal(),
            "temporary GPU fraction boost guard dropped without commit or restore; restoring \
             baseline limits automatically"
        );
        if let Some(runtime) = &self.runtime {
            runtime.spawn(async move {
                if let Err(error) = replica
                    .restore_fraction_boost(token, &client, &baseline)
                    .await
                {
                    tracing::error!(
                        replica = replica.ordinal(),
                        %error,
                        "automatic RAII restore of temporary GPU fraction boost failed"
                    );
                }
            });
        } else {
            replica.mark_fraction_restore_failed(token);
            tracing::error!(
                replica = replica.ordinal(),
                "no Tokio runtime handle available to restore dropped GPU fraction boost"
            );
        }
    }
}

/// Collection of RAII [`FractionBoostGuard`]s held by an in-flight epoch update.
#[derive(Default)]
pub(crate) struct FractionBoosts(std::sync::Mutex<Vec<FractionBoostGuard>>);

impl FractionBoosts {
    pub(crate) fn new() -> Self {
        Self(std::sync::Mutex::new(Vec::new()))
    }

    pub(crate) fn push(&self, guard: FractionBoostGuard) {
        service::lock(&self.0).push(guard);
    }

    /// Commits all held guards once the target epoch commits.
    pub(crate) fn commit_all(&self) {
        let guards = std::mem::take(&mut *service::lock(&self.0));
        for guard in guards {
            guard.commit();
        }
    }

    /// Restores every boosted replica not in `kept` (committing those in `kept` that stayed on the
    /// target epoch), returning `(replica_ordinal, error)` for every restore that failed.
    pub(crate) async fn restore_except(&self, kept: &[Arc<Replica>]) -> Vec<(usize, String)> {
        let guards = std::mem::take(&mut *service::lock(&self.0));
        let mut failures = Vec::new();
        for guard in guards {
            let ordinal = guard.replica().ordinal();
            if kept.iter().any(|k| Arc::ptr_eq(k, guard.replica())) {
                guard.commit();
            } else if let Err(error) = guard.restore().await {
                failures.push((ordinal, error));
            }
        }
        failures
    }
}

/// RAII guard for an in-progress replica restart transition.
///
/// Enters `GateTarget::Waiting` on construction. Unless explicitly completed
/// ([`Self::complete`]), handed off to failover or deferred rollback ([`Self::disarm`]), or closed
/// with a specific failure reason ([`Self::close`]), dropping the guard closes `hold` so no
/// failed, cancelled, or panicked restart can strand callers in `GateTarget::Waiting`.
struct RestartHoldGuard<'a> {
    hold: &'a AdmissionGate,
    armed: bool,
}

impl<'a> RestartHoldGuard<'a> {
    fn hold(hold: &'a AdmissionGate) -> Self {
        hold.set_target(GateTarget::Waiting);
        Self { hold, armed: true }
    }

    fn complete(mut self, replica: &Replica, client: Arc<EngineClient>) {
        self.armed = false;
        replica.install_engine(client);
    }

    fn close(mut self, reason: String) {
        self.armed = false;
        self.hold.set_target(GateTarget::Closed(reason));
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for RestartHoldGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.hold.set_target(GateTarget::Closed(
                "the replica restart did not complete".to_owned(),
            ));
        }
    }
}

/// The target of an epoch update, which its follower joins and routes the deployment to.
pub(crate) struct EpochTarget {
    /// What starts and joins the replicas' engines.
    pub(crate) control: Arc<EngineControl>,
    /// Each target replica: the arguments it serves with, once it is no
    /// longer an engine that succeeds another, and its world's engines
    /// by host and launch number, the scheduler node's first.
    pub(crate) targets: Vec<(proto::config::EngineArgs, Vec<(String, u64)>)>,
    /// The deployment's replicas the update moves, by index (`updates::Sides`):
    /// every replica when the target has another number of replicas, which `targets` then all
    /// replace; and otherwise the replicas the change touches, in the order of `targets`, each
    /// replaced by the target of its index, the others serving on in their epochs.
    pub(crate) moved: Vec<usize>,
    /// The configuration the target serves.
    pub(crate) config: Box<Config>,
    /// The epoch the target serves.
    pub(crate) epoch: u64,
    /// Whether the requests in flight at the switch continue with the state they reached
    /// where the target computes otherwise (`in_flight = keep`).
    pub(crate) keep: bool,
    /// RAII guards for serving replicas whose GPU memory fraction limit was raised ahead of the
    /// epoch switch so the target epoch can reserve under its higher `mem_fraction_static` without
    /// violating `QuotaBound`; committed on switch commit or restored automatically on rollback,
    /// abandonment, or drop.
    pub(crate) fraction_boosts: FractionBoosts,
}

/// One independent replica: the engine its requests go to, the arguments
/// that engine serves with, and its standby.
///
/// # Lock ordering
///
/// - Async mutexes: `replacing` -> `standby_starting`.
/// - Synchronous mutexes: `serving` -> `standby` -> `adapters`. Synchronous guards are never held
///   across `.await`, and any removed [`Standby`] is dropped only after releasing `standby`.
pub(crate) struct Replica {
    epochs: Arc<Epochs>,
    updates: std::sync::Weak<crate::updates::Updater>,
    pub(super) ordinal: usize,
    migrator: Migrator,
    /// The hold every request passes.
    pub(super) hold: Arc<AdmissionGate>,
    /// What starts the leader's engine processes; unset for an engine run elsewhere.
    pub(super) control: std::sync::OnceLock<Arc<EngineControl>>,
    /// Co-locked serving state: `(served_engine_args, resolved_config)`.
    pub(super) serving: std::sync::Mutex<(Option<proto::config::EngineArgs>, Config)>,
    /// The model their statistics are labelled with.
    model_name: String,
    /// Held while an engine is replaced, by an epoch change, a commit, a
    /// rollback or a relaunch, so that replacements do not overlap.
    pub(super) replacing: Arc<tokio::sync::Mutex<()>>,
    /// The engine gave back its KV cache and graph storage.
    asleep: AtomicBool,
    /// The sleep paused new requests, which the wake lets through.
    sleep_paused: AtomicBool,
    /// The LoRA adapters the workers hold, by name.
    adapters: Arc<std::sync::Mutex<BTreeMap<String, Adapter>>>,
    /// Every engine's scheduler statistics.
    pub(super) observer: Arc<Observer>,
    /// The deployment's writer of the observation store.
    pub(super) recorder: Recorder,
    /// Co-locked standby state: `(live_standby, failure_domain_rules)`.
    standby: std::sync::Mutex<(Option<Standby>, Option<Standbys>)>,
    /// Serializes starting a standby.
    standby_starting: tokio::sync::Mutex<()>,
    /// Whether an epoch update owns this replica's engines.
    following: AtomicBool,
    /// Set once a rollback of this daemon's image is decided: this image starts no engine for
    /// the replica, neither a relaunch nor a standby, since an engine runs from the image and
    /// environment of the daemon that starts it and the rollback hands every engine to the
    /// previous image ([`Self::hold_launches`]).
    launches_held: AtomicBool,
    /// The engine was lost, its end proven, while launches were held: the image the rollback
    /// executes again starts it, or this one once its launches are released.
    relaunch: AtomicBool,
    /// Set once the daemon enters shutdown so [`Self::watch_engine`], [`Self::recover`], and
    /// [`Self::keep_standby`] never respawn an engine or standby while shutting down.
    stopping: AtomicBool,
    /// Whether this replica has admitted any request requiring a sampled or scored step
    /// (`SamplingParams::requires_sampled_step`), used to decide whether co-resident epoch
    /// replacements must pre-warm sampled decode and output prefill graphs.
    sampled_traffic: AtomicBool,
    /// Host-RAM write-ahead log shared across the leader daemon's replicas.
    pub(super) wal: Arc<Wal>,
    /// Host-RAM replay ring buffer shared across the leader daemon's replicas.
    replay_buffer: Arc<ReplayBuffer>,
    /// Single authoritative ledger of any active temporary GPU memory fraction boost on this
    /// replica.
    fraction_ledger: std::sync::Mutex<FractionLedger>,
    /// Automatic GPU failover notification sender attached by [`super::replicas::Replicas`].
    failover: std::sync::Mutex<
        Option<tokio::sync::mpsc::UnboundedSender<super::failover::FailoverRequest>>,
    >,
    /// Post-commit serving engine loss notification sender attached by
    /// [`super::replicas::Replicas`].
    serving_loss: std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedSender<ServingLoss>>>,
    /// Weak reference back to the deployment's [`Router`] (`Replicas`) for notifying cache-view
    /// attachment whenever this replica installs a new serving `EngineClient`.
    routes: std::sync::Weak<dyn Router>,
}

/// Notification emitted when a committed serving engine ends outside an in-flight update
/// (for example after a watchdog `Stalled`, fatal `Fault`, or unexpected process exit).
#[derive(Debug, Clone)]
pub(crate) struct ServingLoss {
    /// Ordinal of the replica that lost its serving engine.
    pub(crate) replica_ordinal: usize,
    /// Serving epoch that experienced the loss.
    pub(crate) epoch: u64,
    /// Human-readable loss reason reported by the watchdog or engine supervision.
    pub(crate) reason: String,
}

/// How long a replica's engine may take a program: building the target's modules compiles them.
const PROGRAM_BOUND: Duration = Duration::from_secs(600);

/// Has `client`'s engine take `taken`, which `program` asks of it, and returns how it took it.
pub(super) async fn take(client: &EngineClient, taken: Program, program: core::Program) -> Ended {
    let (program, applied) = apply_program(client, program, taken).await;
    match applied {
        Ok(Some(_)) => Ended::Swapped(program),
        Ok(None) => Ended::Declined(program),
        Err(reason) => Ended::Failed(program, reason),
    }
}

/// Has `client`'s engine execute `taken`, which `program` asks of it, from its next step, within
/// [`PROGRAM_BOUND`]: the modules it built of it once it does, `None` when it declined it (its
/// modules compute otherwise on the devices), or why it did not take it; with `program` back,
/// whose end the caller makes of it. The engine's own command carries the updater's effect, so
/// no program the updater did not ask for reaches an engine.
pub(super) async fn apply_program(
    client: &EngineClient,
    program: core::Program,
    taken: Program,
) -> (
    core::Program,
    Result<Option<crate::engine::client::Built>, String>,
) {
    let asked = std::time::Instant::now();
    let (program, reply) = client.take_program(program, taken, PROGRAM_BOUND).await;
    service::logging::phase("program", asked);
    let taken = match reply {
        Ok(EngineReply::ProgramApplied {
            swapped: true,
            built,
        }) => Ok(Some(built)),
        Ok(EngineReply::ProgramApplied { swapped: false, .. }) => Ok(None),
        Ok(_) => Err("an unexpected reply to the program".to_owned()),
        Err(error) => Err(error),
    };
    (program, taken)
}

/// How an engine took a program.
pub(super) enum Ended {
    Swapped(core::Program),
    Declined(core::Program),
    Failed(core::Program, String),
}

impl Ended {
    /// The program's end as the machine takes it, at the time the updater gives.
    pub(super) fn input(self) -> impl FnOnce(u64) -> core::Input {
        move |now_ns| match self {
            Self::Swapped(program) => program.swapped(now_ns),
            Self::Declined(program) => program.declined(now_ns),
            Self::Failed(program, reason) => program.failed(reason, now_ns),
        }
    }
}

impl Replica {
    /// Creates a new replica with an optional serving `client`; when `None`, the hold starts
    /// closed so a subsequent live update can recover the replica in place.
    #[expect(
        clippy::too_many_arguments,
        reason = "the replica's options, engine client, observer, recorder, ordinal, epoch table, updater, adapters, WAL, replay buffer and the deployment's routing"
    )]
    pub(crate) fn new_optional(
        options: &Config,
        client: Option<Arc<EngineClient>>,
        observer: Arc<Observer>,
        recorder: Recorder,
        ordinal: usize,
        epochs: Arc<Epochs>,
        updates: std::sync::Weak<crate::updates::Updater>,
        adapters: Arc<std::sync::Mutex<BTreeMap<String, Adapter>>>,
        routes: std::sync::Weak<dyn Router>,
        wal: Arc<Wal>,
        replay_buffer: Arc<ReplayBuffer>,
    ) -> Arc<Self> {
        let hold = Arc::new(AdmissionGate::new());
        let replica = Arc::new(Self {
            epochs,
            updates,
            ordinal,
            migrator: Migrator::new(
                Arc::clone(&hold),
                options.service.migration.max_migrations,
                Some(std::sync::Weak::clone(&routes)),
            )
            .with_wal_and_replay(
                Arc::clone(&wal),
                Arc::clone(&replay_buffer),
                u32::try_from(ordinal).unwrap_or(u32::MAX),
            ),
            hold: Arc::clone(&hold),
            control: std::sync::OnceLock::new(),
            serving: std::sync::Mutex::new((None, options.clone())),
            model_name: crate::config::model(options).to_owned(),
            replacing: Arc::new(tokio::sync::Mutex::new(())),
            asleep: AtomicBool::new(false),
            sleep_paused: AtomicBool::new(false),
            adapters,
            observer,
            recorder,
            standby: std::sync::Mutex::new((None, None)),
            standby_starting: tokio::sync::Mutex::new(()),
            following: AtomicBool::new(false),
            launches_held: AtomicBool::new(false),
            relaunch: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            sampled_traffic: AtomicBool::new(false),
            wal,
            replay_buffer,
            fraction_ledger: std::sync::Mutex::new(FractionLedger::default()),
            failover: std::sync::Mutex::new(None),
            serving_loss: std::sync::Mutex::new(None),
            routes,
        });
        match client {
            Some(client) => replica.install_engine(client),
            None => hold.set_target(GateTarget::Closed(
                "no engine serves the deployment; awaiting live update recovery".to_owned(),
            )),
        }
        replica
    }

    /// Installs `client` as this replica's serving engine and notifies the leader's cache view.
    pub(super) fn install_engine(&self, client: Arc<EngineClient>) {
        if let Some(routes) = self.routes.upgrade() {
            let ordinal = u32::try_from(self.ordinal).unwrap_or(u32::MAX);
            routes.on_client_installed(ordinal, &client);
        }
        self.hold.set_target(GateTarget::Engine(client));
    }

    /// Subscribes to changes in this replica's request hold.
    pub(super) fn hold_changes(&self) -> GateChanges {
        self.hold.changes()
    }

    /// Attaches the failover notification channel used when live NVML reports a GPU of this
    /// replica requires hardware recovery.
    pub(super) fn set_failover(
        &self,
        tx: tokio::sync::mpsc::UnboundedSender<super::failover::FailoverRequest>,
    ) {
        *service::lock(&self.failover) = Some(tx);
    }

    /// Attaches the post-commit serving-loss notification channel used when a committed serving
    /// engine stalls or faults outside an in-flight update.
    pub(super) fn set_serving_loss(&self, tx: tokio::sync::mpsc::UnboundedSender<ServingLoss>) {
        *service::lock(&self.serving_loss) = Some(tx);
    }

    /// Closes this replica's request hold with `reason` (for example when no healthy free GPU can
    /// serve failover).
    pub(crate) fn close(&self, reason: String) {
        self.hold.set_target(GateTarget::Closed(reason));
    }

    /// Updates the live per-request migration ceiling applied by this replica's migrator.
    pub(super) fn set_max_migrations(&self, max_migrations: u32) {
        self.migrator.set_max_migrations(max_migrations);
    }

    /// Retains at least `span` of scheduler reports on this replica's observer.
    pub(super) fn retain_observer_span(&self, span: Duration) {
        self.observer.retain(span);
    }

    /// Clones this replica's scheduler observer handle.
    pub(super) fn observer(&self) -> Arc<Observer> {
        Arc::clone(&self.observer)
    }

    /// Clones this replica's observation store recorder.
    pub(super) fn recorder(&self) -> Recorder {
        self.recorder.clone()
    }

    /// Number of in-flight requests currently assigned to this replica's serving engine.
    pub(super) fn in_flight(&self) -> usize {
        self.hold.client().map_or(0, |client| client.in_flight())
    }

    /// Waits until this replica's hold has a serving engine ready.
    pub(super) async fn wait_engine(&self) -> Result<(), SubmitError> {
        self.hold.ready(None).await.map(|_| ())
    }

    /// Serializes deployment-wide changes against this replica's own replacement lifecycle.
    pub(super) async fn lock_replacing(&self) -> tokio::sync::OwnedMutexGuard<()> {
        Arc::clone(&self.replacing).lock_owned().await
    }

    /// Places this replica under an active epoch update, optionally routing its hold onto
    /// `client` and recording state seeds to keep across the transition.
    pub(super) fn enter_update(&self, client: Option<Arc<EngineClient>>, keep_seeds: bool) {
        self.following.store(true, Ordering::SeqCst);
        if let Some(client) = client {
            if keep_seeds
                && let Some(previous) = self.hold.client()
                && let Some(kept) = StateSeeds::between(&previous, &client)
            {
                self.hold.keep(kept);
            }
            self.install_engine(client);
        }
        self.retire_stale_fraction_boost();
    }

    /// Releases this replica from an epoch update, immediately evicting and recovering any dead
    /// engine left on its hold after ending while the update owned it, or restarting standby
    /// monitoring otherwise.
    pub(super) fn leave_update(self: &Arc<Self>, resume_standby: bool) {
        self.following.store(false, Ordering::SeqCst);
        if !resume_standby || self.stopping.load(Ordering::SeqCst) {
            return;
        }
        if let Some(lost_client) = self.hold.client()
            && let Some(loss) = current_engine_loss(&lost_client)
        {
            warn!(
                engine = lost_client.engine(),
                epoch = lost_client.epoch(),
                reason = %loss.reason,
                "an engine left on the replica's hold ended during the epoch update; resuming \
                 loss recovery"
            );
            // Evict the dead client from `hold` synchronously so no concurrent health check,
            // admission, or `hlse serve` observes a dead launch handle before recovery acquires
            // `self.replacing`.
            self.hold.set_target(GateTarget::Waiting);
            if self.stopping.load(Ordering::SeqCst) {
                self.hold
                    .close_permanently("the daemon is shutting down".to_owned());
                return;
            }
            let replica = Arc::clone(self);
            tokio::spawn(async move {
                let replacing = replica.replacing.lock().await;
                if replica.stopping.load(Ordering::SeqCst) {
                    replica
                        .hold
                        .close_permanently("the daemon is shutting down".to_owned());
                    return;
                }
                if replica.following.load(Ordering::SeqCst)
                    || replica.hold.state() != GateState::Waiting
                {
                    return;
                }
                if let Some(replacement) = replica
                    .recover_after_loss(replacing, lost_client, loss)
                    .await
                {
                    replica.watch_engine(Arc::downgrade(&replacement)).await;
                }
            });
        } else {
            self.start_standby();
        }
    }

    /// Has this replica's hold direct its submissions wherever `leading`'s does, from now on and
    /// as it changes, while both replicas live: a target replica that served beside the replica it
    /// replaced and now serves no new request sends the requests it still holds, should they
    /// migrate, where that replica sends its own, including to the engine a relaunch starts.
    pub(super) fn follow_hold(&self, leading: &Replica) {
        let mut targets = leading.hold.targets();
        let hold = Arc::downgrade(&self.hold);
        tokio::spawn(async move {
            loop {
                let target = targets.borrow_and_update().clone();
                match hold.upgrade() {
                    Some(hold) => hold.set_target(target),
                    None => return,
                }
                if targets.changed().await.is_err() {
                    return;
                }
            }
        });
    }

    /// Replaces this replica's served launch arguments and configuration atomically.
    pub(super) fn set_serving_state(
        &self,
        args: Option<proto::config::EngineArgs>,
        config: Config,
    ) {
        let sanitizer_enabled = config.diagnostics.sanitizer.enabled;
        let mut serving = service::lock(&self.serving);
        serving.0 = args;
        serving.1 = config;
        drop(serving);
        self.replay_buffer.set_recording(sanitizer_enabled);
        self.retire_stale_fraction_boost();
    }

    /// Retires any stale temporary GPU fraction boost whose engine died or was replaced.
    fn retire_stale_fraction_boost(&self) {
        let current = self.client();
        service::lock(&self.fraction_ledger).retire_if_stale(current.as_ref());
    }

    /// Reconciles any un-restored temporary GPU memory fraction boost on this replica: retires the
    /// ledger entry immediately if the boosted engine died or was replaced, or retries
    /// `EngineOp::LowerFractions` with the authoritative original baseline if the same engine
    /// still serves.
    pub(crate) async fn reconcile_fraction_boost(&self) -> Result<(), String> {
        let pending = {
            let current = self.client();
            let mut ledger = service::lock(&self.fraction_ledger);
            ledger.retire_if_stale(current.as_ref());
            ledger.active.as_ref().and_then(|entry| {
                let client = entry.client.upgrade()?;
                Some((entry.token, client, entry.baseline.clone()))
            })
        };
        let Some((token, client, baseline)) = pending else {
            return Ok(());
        };
        self.restore_fraction_boost(token, &client, &baseline).await
    }

    /// Temporarily raises this replica's stated GPU memory fraction ceiling to cover `target`,
    /// recording the baseline in [`Self::fraction_ledger`] and returning an RAII
    /// [`FractionBoostGuard`] that restores automatically on drop unless committed or restored.
    ///
    /// Automatically retires stale ledger entries from dead or replaced engines. If an earlier
    /// restore failed transiently on the same still-living engine, reconciles or reuses that
    /// entry's authoritative original baseline instead of permanently locking the replica.
    pub(crate) async fn borrow_fraction_boost(
        self: &Arc<Self>,
        target: &proto::config::EngineConfig,
    ) -> anyhow::Result<Option<FractionBoostGuard>> {
        let (Some(client), Some(served)) = (self.client(), self.served()) else {
            self.retire_stale_fraction_boost();
            return Ok(None);
        };
        let served_baseline = FractionLimits::from_engine(&served.engine_config);

        enum BorrowPlan {
            None,
            ReconcileOnly,
            Raise {
                token: u64,
                baseline: FractionLimits,
                raised: FractionLimits,
                reused_failed: bool,
            },
        }

        let plan = {
            let mut ledger = service::lock(&self.fraction_ledger);
            ledger.retire_if_stale(Some(&client));
            if let Some(existing) = ledger.active.as_ref() {
                if !existing.restore_failed {
                    anyhow::bail!(
                        "replica {} already holds an active temporary GPU fraction boost",
                        self.ordinal
                    );
                }
                let baseline = existing.baseline.clone();
                if let Some(raised) = baseline.raised_for(target) {
                    ledger.next_token = ledger.next_token.wrapping_add(1).max(1);
                    let token = ledger.next_token;
                    ledger.active = Some(ActiveFractionBoost {
                        token,
                        client: Arc::downgrade(&client),
                        baseline: baseline.clone(),
                        restore_failed: false,
                    });
                    BorrowPlan::Raise {
                        token,
                        baseline,
                        raised,
                        reused_failed: true,
                    }
                } else {
                    BorrowPlan::ReconcileOnly
                }
            } else if let Some(raised) = served_baseline.raised_for(target) {
                ledger.next_token = ledger.next_token.wrapping_add(1).max(1);
                let token = ledger.next_token;
                ledger.active = Some(ActiveFractionBoost {
                    token,
                    client: Arc::downgrade(&client),
                    baseline: served_baseline.clone(),
                    restore_failed: false,
                });
                BorrowPlan::Raise {
                    token,
                    baseline: served_baseline,
                    raised,
                    reused_failed: false,
                }
            } else {
                BorrowPlan::None
            }
        };

        match plan {
            BorrowPlan::None => Ok(None),
            BorrowPlan::ReconcileOnly => {
                self.reconcile_fraction_boost().await.map_err(|error| {
                    anyhow::anyhow!(
                        "reconciling un-restored temporary GPU fraction boost before epoch start: \
                         {error}"
                    )
                })?;
                Ok(None)
            }
            BorrowPlan::Raise {
                token,
                baseline,
                raised,
                reused_failed,
            } => {
                if let Err(error) = client
                    .operate(EngineOp::LowerFractions {
                        deployment: raised.deployment,
                        groups: raised.groups,
                    })
                    .await
                {
                    if reused_failed {
                        // Engine still carries the previous un-restored boost; keep its baseline
                        // recoverable instead of erasing the ledger entry.
                        self.mark_fraction_restore_failed(token);
                    } else {
                        self.clear_fraction_boost(token);
                    }
                    anyhow::bail!(
                        "raising the serving replica's GPU fraction limit before epoch start: \
                         {error}"
                    );
                }
                info!(
                    replica = self.ordinal,
                    previous = baseline.deployment,
                    raised = raised.deployment,
                    "raised serving replica GPU fraction limit to match target epoch"
                );
                Ok(Some(FractionBoostGuard {
                    replica: Arc::clone(self),
                    client,
                    token,
                    baseline,
                    runtime: tokio::runtime::Handle::try_current().ok(),
                    active: true,
                }))
            }
        }
    }

    /// Whether this replica currently has an un-restored temporary GPU memory fraction boost
    /// recorded for its live serving engine in its single authoritative ledger.
    #[cfg(test)]
    pub(crate) fn has_active_fraction_boost(&self) -> bool {
        let current = self.client();
        let mut ledger = service::lock(&self.fraction_ledger);
        ledger.retire_if_stale(current.as_ref());
        ledger.active.is_some()
    }

    /// Exposes `AdmissionGate::ready(None)` for tests verifying that failed restarts wake blocked
    /// submission waiters promptly instead of stranding them in `GateTarget::Waiting`.
    #[cfg(test)]
    pub(crate) async fn hold_ready_for_test(&self) -> Result<(), SubmitError> {
        self.hold.ready(None).await.map(|_| ())
    }

    fn clear_fraction_boost(&self, token: u64) {
        let mut ledger = service::lock(&self.fraction_ledger);
        if ledger
            .active
            .as_ref()
            .is_some_and(|entry| entry.token == token)
        {
            ledger.active = None;
        }
    }

    fn mark_fraction_restore_failed(&self, token: u64) {
        let mut ledger = service::lock(&self.fraction_ledger);
        if let Some(entry) = ledger.active.as_mut()
            && entry.token == token
        {
            entry.restore_failed = true;
        }
    }

    async fn restore_fraction_boost(
        &self,
        token: u64,
        client: &Arc<EngineClient>,
        baseline: &FractionLimits,
    ) -> Result<(), String> {
        // If this replica already moved on to another engine (or the engine died / closed), the
        // old engine no longer serves here and the ledger entry is retired cleanly.
        let still_serving = client.is_alive()
            && self
                .client()
                .is_some_and(|current| Arc::ptr_eq(&current, client));
        if !still_serving {
            self.clear_fraction_boost(token);
            return Ok(());
        }
        if let Err(error) = client
            .operate(EngineOp::LowerFractions {
                deployment: baseline.deployment,
                groups: baseline.groups.clone(),
            })
            .await
        {
            self.mark_fraction_restore_failed(token);
            tracing::error!(
                replica = self.ordinal,
                %error,
                restored = baseline.deployment,
                "restoring temporarily raised GPU fraction limit failed; ledger retains baseline \
                 for reconciliation"
            );
            return Err(error);
        }
        self.clear_fraction_boost(token);
        info!(
            replica = self.ordinal,
            restored = baseline.deployment,
            "restored serving replica GPU fraction limit after ended epoch update"
        );
        Ok(())
    }

    /// Zero-based index of this replica in the deployment.
    pub(crate) fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Current configuration snapshot of this replica.
    pub(crate) fn config(&self) -> Config {
        service::lock(&self.serving).1.clone()
    }

    /// Lightweight snapshot of this replica's [`crate::config::ServerConfig`].
    pub(crate) fn server_config(&self) -> crate::config::ServerConfig {
        service::lock(&self.serving).1.service.server.clone()
    }

    /// The replica's condition media policy (`media_config`).
    pub(crate) fn media_config(&self) -> crate::config::MediaConfig {
        service::lock(&self.serving).1.checkpoint.media.clone()
    }

    /// Replaces the replica's configuration snapshot and keeps the leader's replay-buffer
    /// recording gate synchronized with `engine.sanitizer.enabled`.
    pub(crate) fn set_config(&self, config: Config) {
        let sanitizer_enabled = config.diagnostics.sanitizer.enabled;
        service::lock(&self.serving).1 = config;
        self.replay_buffer.set_recording(sanitizer_enabled);
    }

    /// Current served engine arguments, if this daemon launched or adopted the engine.
    pub(crate) fn served(&self) -> Option<proto::config::EngineArgs> {
        service::lock(&self.serving).0.clone()
    }

    /// Records the served engine arguments.
    pub(crate) fn set_served(&self, args: proto::config::EngineArgs) {
        service::lock(&self.serving).0 = Some(args);
    }

    /// States `revision`, the revision the deployment converged to, to the replica's running
    /// engine and to the arguments a relaunch of it starts from.
    ///
    /// An engine labels each scheduler report with the revision of the step values it last took
    /// (`SchedulerStats.revision`, `Tuning.revision`), and the observation store writes the
    /// report's probe samples under that revision. A change that keeps the engine running
    /// without new step values (a program or generation update, a change of the daemon's own
    /// options, no change at all) would otherwise leave the engine reporting the revision
    /// before it while the daemon serves the new one. The step values are the served
    /// configuration's, so the schedulers take the same values again under the new revision.
    ///
    /// A replica with no running engine or no served arguments has nothing to state. An engine
    /// that does not take the values keeps labelling its reports with the revision it last
    /// took; the change has converged regardless, so that is logged, not returned.
    pub(crate) async fn serve_revision(&self, revision: u64) {
        let Some(client) = self.client() else {
            return;
        };
        let tuning = {
            let mut serving = service::lock(&self.serving);
            let Some(served) = serving.0.as_mut() else {
                return;
            };
            served.revision = revision;
            proto::config::Tuning::of(&served.engine_config, revision)
        };

        if let Err(error) = client.operate(EngineOp::Tune(tuning)).await {
            warn!(
                %error,
                revision,
                "the engine's reports keep the revision of the step values it last took"
            );
        }
    }

    /// Binds this replica to the deployment's engine control.
    pub(crate) fn set_control(&self, control: Arc<EngineControl>) {
        let _ = self.control.set(control);
    }

    /// Returns the deployment's engine control, if bound.
    pub(crate) fn control(&self) -> Option<Arc<EngineControl>> {
        self.control.get().cloned()
    }

    /// Current engine client serving requests on this replica, if any.
    pub(crate) fn client(&self) -> Option<Arc<EngineClient>> {
        self.hold.client()
    }

    /// Whether this replica's hold currently accepts requests immediately.
    pub(crate) fn is_serving(&self) -> bool {
        self.hold.is_serving()
    }

    /// Whether new admissions on this replica are paused.
    pub(crate) fn is_paused(&self) -> bool {
        self.hold.is_paused()
    }

    /// Span window configured on this replica.
    pub(super) fn span_window(&self) -> Duration {
        service::lock(&self.serving)
            .1
            .diagnostics
            .profiling
            .span_window
    }

    /// Closes the replica's request socket to prevent orphaned dials.
    pub(super) fn close_requests(&self) {
        if let Some(control) = self.control.get() {
            control.close();
        }
    }

    /// Resolves once the replica's current engine has no requests in flight.
    pub(super) async fn drained(&self) {
        if let Some(client) = self.hold.client() {
            client.drained().await;
        }
    }

    /// The replica's shared admission gate, used to dispatch or serialize requests against its
    /// current serving engine.
    pub(super) fn hold(&self) -> Arc<AdmissionGate> {
        Arc::clone(&self.hold)
    }

    /// Where a route naming this replica's scheduler `scheduler` sends a request.
    pub(super) fn next_target(&self, scheduler: u32) -> Next {
        Next {
            hold: Arc::clone(&self.hold),
            replica: u32::try_from(self.ordinal).unwrap_or(u32::MAX),
            scheduler,
        }
    }

    /// Submits a request through this replica's migrator.
    pub(super) async fn submit(
        &self,
        request: Request,
        scheduler: Option<u32>,
        handoff: Option<Next>,
    ) -> Result<(RequestEvents, Option<u32>), SubmitError> {
        if let Request::Generation(ref generation) = request
            && generation.sampling.requires_sampled_step()
        {
            self.sampled_traffic.store(true, Ordering::Relaxed);
        }
        self.migrator.submit(request, scheduler, handoff).await
    }

    /// Takes over an in-flight engine request stream adopted across a daemon `exec`, or, for a
    /// request handed over with its migration pending (`continuity`), no stream: the engine
    /// ended that request, and its continuation is submitted from the record.
    pub(super) fn take_over(
        &self,
        engine_request: proto::request::RequestId,
        consumed: u64,
        record: Option<Request>,
        continuity: &RequestCheckpoint,
    ) -> Result<RequestEvents, SubmitError> {
        if let Some(Request::Generation(ref generation)) = record
            && generation.sampling.requires_sampled_step()
        {
            self.sampled_traffic.store(true, Ordering::Relaxed);
        }
        let stream = match continuity.migratable {
            Some(_) => None,
            None => {
                let client = self.hold.client().ok_or_else(|| {
                    SubmitError::Unavailable("adopted replica has no engine client".to_owned())
                })?;
                Some(client.take_over(engine_request, consumed)?)
            }
        };
        self.migrator
            .take_over(stream, consumed, record, continuity)
    }

    /// Whether this replica has observed any request requiring sampled/scored graphs.
    pub(super) fn uses_sampled_traffic(&self) -> bool {
        self.sampled_traffic.load(Ordering::Relaxed)
    }

    /// Active in-flight request count currently served by this replica across its schedulers.
    pub(super) fn active_rows(&self) -> u32 {
        let Some(client) = self.hold.client() else {
            return 0;
        };
        let total: usize = client
            .in_flight_by_scheduler()
            .into_iter()
            .map(|count| count as usize)
            .sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    /// Collects scheduler routing slots `(scheduler_index, slot)` from this replica.
    pub(super) fn scheduler_slots(&self) -> Vec<(u32, Slot)> {
        let Some(client) = self.hold.client() else {
            return Vec::new();
        };
        let replica = u32::try_from(self.ordinal).unwrap_or(u32::MAX);
        let epoch = client.epoch();
        let running = client.in_flight_by_scheduler();
        let mut out = Vec::with_capacity(running.len());
        for (scheduler, running) in running.into_iter().enumerate() {
            let scheduler = u32::try_from(scheduler).unwrap_or(u32::MAX);
            let free = self.observer.free_positions_for(epoch, scheduler);
            out.push((
                scheduler,
                Slot {
                    replica,
                    scheduler,
                    running: running as usize,
                    free,
                },
            ));
        }
        out
    }

    /// Begins failure handling after the owner has its serving or trial
    /// state. Standby owners are not recovered as committed replicas.
    #[expect(
        clippy::expect_used,
        reason = "the caller has constructed and assigned this replica before monitoring it"
    )]
    pub(crate) fn monitor(self: &Arc<Self>) {
        let client = self
            .hold
            .client()
            .expect("a constructed replica has its engine");
        tokio::spawn(Arc::clone(self).watch_engine(Arc::downgrade(&client)));
        self.start_standby();
    }

    /// Core engine launch step shared by every replica restart path (`recover`, `recover_with`,
    /// `relaunch_lost`, and `watch_engine`).
    ///
    /// Returns the launched client paired with its armed [`RestartHoldGuard`] (so the caller must
    /// either complete the hold transition, hand off to failover/rollback, or close the hold), or
    /// the launch error paired with the armed guard so failure paths can never strand
    /// `GateTarget::Waiting`.
    async fn launch_replacement(
        self: &Arc<Self>,
        relaunches: Option<&[(String, u64)]>,
    ) -> Result<(Arc<EngineClient>, RestartHoldGuard<'_>), (anyhow::Error, RestartHoldGuard<'_>)>
    {
        let guard = RestartHoldGuard::hold(&self.hold);
        let control = match self
            .control
            .get()
            .context("the replica has no engine control")
        {
            Ok(control) => Arc::clone(control),
            Err(error) => return Err((error, guard)),
        };
        let args = match service::lock(&self.serving)
            .0
            .clone()
            .context("the replica has no served arguments")
        {
            Ok(args) => args,
            Err(error) => return Err((error, guard)),
        };
        let sink = stats_sink(
            Arc::clone(&self.observer),
            self.recorder.clone(),
            self.ordinal,
        );
        let numbers: Option<Vec<u64>> =
            relaunches.map(|relaunches| relaunches.iter().map(|(_, launch)| *launch).collect());
        // A host whose Storage Server started again with the relaunch (its daemon lost its
        // processes) knows the epoch only from the relaunch's claim, under which it is private
        // until it is published again ([`publish_committed`]).
        let epochs = Arc::clone(&self.epochs);
        let launched = tokio::task::spawn_blocking(move || {
            let numbers = numbers
                .as_deref()
                .map_or(LaunchNumbers::Auto, LaunchNumbers::Exact);
            let published = args.clone();
            let client = control.start(args, numbers, sink)?;
            publish_committed(&control, &epochs, &published)
                .context("publishing the relaunched world's epoch")?;
            Ok::<_, anyhow::Error>(client)
        })
        .await;
        match launched {
            Ok(Ok(client)) => Ok((Arc::new(client), guard)),
            Ok(Err(error)) => Err((error, guard)),
            Err(error) => Err((anyhow::Error::from(error), guard)),
        }
    }

    /// Finalizes a launched replacement engine: updates failure-domain records, reloads LoRA
    /// adapters, releases the [`RestartHoldGuard`] onto `GateTarget::Engine`, and starts a
    /// standby.
    async fn complete_replacement(
        self: &Arc<Self>,
        client: &Arc<EngineClient>,
        relaunches: Option<&[(String, u64)]>,
        guard: RestartHoldGuard<'_>,
    ) {
        if let Some(relaunches) = relaunches
            && let Some(standbys) = service::lock(&self.standby).1.as_mut()
        {
            for (host, launch) in relaunches {
                let actions = drive_standbys(
                    standbys,
                    StandbyInput::Relaunched {
                        host: host.clone(),
                        launch: *launch,
                    },
                );
                debug_assert!(
                    actions.is_empty(),
                    "StandbyInput::Relaunched emitted unexpected actions: {actions:?}"
                );
            }
        }
        self.reload_adapters(client).await;
        guard.complete(self, Arc::clone(client));
        self.retire_stale_fraction_boost();
        info!("the relaunched engine serves");
        self.start_standby();
    }

    /// Restarts the committed epoch while the caller owns its replacement
    /// lock: the engine starts from the arguments this replica keeps, whose
    /// launch file states the epoch's module set.
    ///
    /// `relaunches` are the launch numbers the failure domain's rules took for the domain's
    /// engines, each host's in the world's order, at which the world starts and which the rules
    /// are told of once it serves ([`Standbys::relaunched`]); `None` starts it at fresh numbers.
    ///
    /// On failure, closes `self.hold` with `GateTarget::Closed(reason)` so waiting callers wake
    /// immediately with `SubmitError::Unavailable` rather than stranding in `GateTarget::Waiting`.
    pub(crate) async fn recover(
        self: &Arc<Self>,
        relaunches: Option<Vec<(String, u64)>>,
    ) -> anyhow::Result<Arc<EngineClient>> {
        anyhow::ensure!(
            !self.stopping.load(Ordering::SeqCst),
            "the daemon is shutting down"
        );
        match self.launch_replacement(relaunches.as_deref()).await {
            Ok((client, guard)) => {
                self.complete_replacement(&client, relaunches.as_deref(), guard)
                    .await;
                Ok(client)
            }
            Err((error, guard)) => {
                if self.stopping.load(Ordering::SeqCst) {
                    guard.close("the daemon is shutting down".to_owned());
                } else {
                    let reason = format!("the replica's engine did not start again: {error:#}");
                    tracing::error!(%reason, "no engine serves requests");
                    guard.close(reason);
                }
                Err(error)
            }
        }
    }

    /// Starts the standby in the background, if this replica serves and has none.
    pub(crate) fn start_standby(self: &Arc<Self>) {
        let replica = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(error) = replica.keep_standby().await {
                warn!(
                    model = %replica.model_name,
                    "the standby could not be started: {error:#}"
                );
            }
        });
    }

    /// Whether the epoch this replica's launch states is an epoch the deployment serves.
    fn serves_serving_epoch(&self) -> bool {
        if self.updates.upgrade().is_none() {
            return false;
        }
        let Some(served) = service::lock(&self.serving)
            .0
            .as_ref()
            .map(|args| args.epoch)
        else {
            return false;
        };
        if self.epochs.serving().is_none() {
            return true;
        }
        self.epochs.get(served).is_some_and(|record| {
            matches!(
                record.status,
                core::EpochRecordState::Serving | core::EpochRecordState::Trial
            )
        })
    }

    /// Synchronizes the failure-domain rules over `serving`'s engines and returns the standby lock.
    fn domain_of(
        &self,
        serving: &EngineClient,
    ) -> std::sync::MutexGuard<'_, (Option<Standby>, Option<Standbys>)> {
        let config = crate::config::engine_config(&service::lock(&self.serving).1).ok();
        let mut guard = service::lock(&self.standby);
        let current = guard.1.as_ref().is_some_and(|standbys| {
            let members: Vec<u64> = standbys
                .domains()
                .iter()
                .flatten()
                .map(|process| process.launch)
                .collect();
            let serving: Vec<u64> = serving
                .processes()
                .iter()
                .map(|process| process.launch)
                .collect();
            members == serving
        });
        if !current && let Some(config) = config {
            match domain_processes(serving, &config) {
                Ok(processes) => guard.1 = Some(Standbys::new(processes)),
                Err(error) => {
                    warn!("the serving engine forms no failure domain: {error:#}");
                    guard.1 = None;
                }
            }
        }
        guard
    }

    /// Applies the rules' `actions` that end standby processes: a `Terminate` ends the standby
    /// world, whose client shuts its engines down after releasing the standby lock.
    fn end_standby_world(&self, actions: &[Action]) {
        let ends = actions
            .iter()
            .any(|action| matches!(action, Action::Terminate { .. }));
        let ended = ends
            .then(|| service::lock(&self.standby).0.take())
            .flatten();
        if let Some(standby) = ended {
            info!(
                launches = ?standby.launches,
                "the failure domain's standby epoch is ended"
            );
        }
    }

    /// Applies the actions of a replacement round of the rules that end engines, and returns the
    /// round's relaunches: each host and the launch number its serving engine starts again at, in
    /// the domain's order, which is its world's.
    ///
    /// A `Terminate` ends the standby world ([`Self::end_standby_world`]). A `Stop` names a
    /// serving launch the round replaces, which the daemon's supervision stops: the wait ends
    /// with its report that the launch's processes ended, or with why the stop failed, which
    /// is logged; the round goes on either way, since the launch serves nothing more and the
    /// Storage Server ends its writes as the next engine claims its storage. A `Relaunch` is the
    /// caller's to start.
    async fn apply_ends(&self, actions: &[Action]) -> Vec<(String, u64)> {
        self.end_standby_world(actions);
        for action in actions {
            if let Action::Stop {
                host,
                group,
                launch,
            } = action
            {
                self.stop_launch(host, group, *launch).await;
            }
        }
        actions
            .iter()
            .filter_map(|action| match action {
                Action::Relaunch { host, launch, .. } => Some((host.clone(), *launch)),
                _ => None,
            })
            .collect()
    }

    /// Has the daemon's supervision stop launch `launch` of `group` on `host`, and waits for
    /// its report that the launch's processes ended.
    async fn stop_launch(&self, host: &str, group: &str, launch: u64) {
        let Some(control) = self.control() else {
            warn!(
                host,
                launch, "no engine control stops the launch the failure domain replaces"
            );
            return;
        };
        let processes = control.processes().clone();
        let stopping = group.to_owned();
        match tokio::task::spawn_blocking(move || processes.stop(&stopping, launch)).await {
            Ok(Ok(())) => info!(
                host,
                launch, "the launch the failure domain replaces was stopped"
            ),
            Ok(Err(error)) => warn!(
                host,
                launch, "the launch the failure domain replaces was not stopped: {error:#}"
            ),
            Err(error) => warn!(
                host,
                launch,
                "the stop of the launch the failure domain replaces did not complete: {error}"
            ),
        }
    }

    /// Ends the parked standby, if one is live.
    pub(crate) fn drop_standby(&self) {
        let (terminated, dropped) = {
            let mut guard = service::lock(&self.standby);
            let hosts: Vec<String> = guard
                .1
                .as_ref()
                .map(|standbys| {
                    standbys
                        .domains()
                        .iter()
                        .flatten()
                        .map(|process| process.host.clone())
                        .collect()
                })
                .unwrap_or_default();
            let terminated = guard.1.as_mut().is_some_and(|standbys| {
                hosts
                    .iter()
                    .flat_map(|host| {
                        drive_standbys(standbys, StandbyInput::Retired { host: host.clone() })
                    })
                    .any(|action| matches!(action, Action::Terminate { .. }))
            });
            (terminated, guard.0.take())
        };
        if let Some(standby) = dropped {
            if terminated {
                info!(
                    launches = ?standby.launches,
                    "the failure domain's standby epoch is ended"
                );
            } else {
                info!(
                    launches = ?standby.launches,
                    "the standby is dropped: its epoch no longer serves"
                );
            }
        }
    }

    /// Replaces the parked standby with one prepared from what the deployment runs now.
    pub(crate) fn restart_standby(self: &Arc<Self>) {
        let (terminated, replaced) = {
            let mut guard = service::lock(&self.standby);
            // Notify every host across all failure domains so multi-domain standbys
            // transition every domain back to `Phase::Absent` before restarting.
            let hosts: Vec<String> = guard
                .1
                .as_ref()
                .map(|standbys| {
                    standbys
                        .domains()
                        .iter()
                        .flatten()
                        .map(|process| process.host.clone())
                        .collect()
                })
                .unwrap_or_default();
            let terminated = guard.1.as_mut().is_some_and(|standbys| {
                hosts
                    .iter()
                    .flat_map(|host| {
                        drive_standbys(standbys, StandbyInput::StandbyLost { host: host.clone() })
                    })
                    .any(|action| matches!(action, Action::Terminate { .. }))
            });
            (terminated, guard.0.take())
        };
        if terminated && let Some(standby) = &replaced {
            info!(
                launches = ?standby.launches,
                "the failure domain's standby epoch is ended"
            );
        }
        drop(replaced);
        self.start_standby();
    }

    /// What each host of the serving engine can keep of a parked standby (`StandbyRoom`).
    async fn standby_rooms(&self, control: &Arc<EngineControl>) -> BTreeMap<String, StandbyRoom> {
        let reading = Arc::clone(control);
        let reports =
            tokio::task::spawn_blocking(move || reading.node_op(NodeOp::StorageReports)).await;
        let deployment = control.deployment().to_owned();
        match reports {
            Ok(Ok(NodeReply::StorageReports(reports))) => rooms(&reports, &deployment),
            Ok(Ok(_)) => {
                warn!("the nodes' quotas returned an unexpected reply");
                BTreeMap::new()
            }
            Ok(Err(error)) => {
                warn!("the nodes' quotas could not be read: {error:#}");
                BTreeMap::new()
            }
            Err(error) => {
                warn!("reading the nodes' quotas did not complete: {error}");
                BTreeMap::new()
            }
        }
    }

    /// Starts the standby that stands beside this replica's serving engine, if one is wanted
    /// and none is live.
    pub(crate) async fn keep_standby(self: &Arc<Self>) -> anyhow::Result<()> {
        let (wanted, storage) = {
            let serving = service::lock(&self.serving);
            (
                serving.1.engine.worker.standby,
                serving.1.engine.worker.standby_storage,
            )
        };
        if !wanted {
            return Ok(());
        }
        if self.stopping.load(Ordering::SeqCst) {
            debug!("no standby: the daemon is shutting down");
            return Ok(());
        }
        if self.launches_held.load(Ordering::SeqCst) {
            debug!("no standby: a rollback holds this image's launches");
            return Ok(());
        }
        debug!(model = %self.model_name, "keeping the replica's standby");
        let Some(control) = self.control.get().cloned() else {
            debug!("no standby: the replica has no engine control");
            return Ok(());
        };
        let _starting = self.standby_starting.lock().await;
        if self.stopping.load(Ordering::SeqCst) {
            debug!("no standby: the daemon entered shutdown");
            return Ok(());
        }
        let Some(serving) = self.hold.client() else {
            debug!("no standby: no engine serves the replica");
            return Ok(());
        };
        let serves_epoch = self.serves_serving_epoch();
        if !keeps_standby(wanted, serving.state(), serves_epoch) {
            debug!(
                state = ?serving.state(),
                serves_epoch,
                "no standby: the serving engine keeps none"
            );
            return Ok(());
        }
        let served_epoch = service::lock(&self.serving)
            .0
            .as_ref()
            .map(|args| args.epoch);
        let stale = service::lock(&self.standby)
            .0
            .as_ref()
            .is_some_and(|standby| Some(standby.client.epoch()) != served_epoch);
        if stale {
            self.drop_standby();
        }
        let retired = {
            let mut guard = service::lock(&self.standby);
            match guard.0.as_ref().map(|standby| standby.client.state()) {
                Some(EngineState::Parked) => {
                    debug!("no new standby: a parked one stands beside the replica");
                    return Ok(());
                }
                Some(_) => guard.0.take(),
                None => None,
            }
        };
        drop(retired);
        let Some(mut args) = service::lock(&self.serving).0.clone() else {
            debug!("no standby: the replica has no served arguments");
            return Ok(());
        };
        if self.updates.upgrade().is_none() {
            debug!("no standby: the deployment's updater is gone");
            return Ok(());
        }
        let rooms = self.standby_rooms(&control).await;
        let options = StandbyOptions {
            enabled: wanted,
            storage: storage_policy(storage),
        };
        let facts: Vec<(String, StandbyRoom)> = rooms
            .iter()
            .map(|(host, room)| (host.clone(), *room))
            .collect();

        let (spawns, members) = {
            let mut guard = self.domain_of(&serving);
            let Some(standbys) = guard.1.as_mut() else {
                return Ok(());
            };
            let members = standbys
                .domains()
                .into_iter()
                .flatten()
                .cloned()
                .collect::<Vec<_>>();
            let mut actions = drive_standbys(
                standbys,
                StandbyInput::Serve {
                    status: core::EpochRecordState::Serving,
                    options,
                    facts: facts.clone(),
                },
            );
            if actions
                .iter()
                .any(|action| matches!(action, Action::Allocate { .. }))
            {
                for action in &actions {
                    if let Action::Allocate { host, .. } = action {
                        let follow_up = drive_standbys(
                            standbys,
                            StandbyInput::Allocated {
                                host: host.clone(),
                                launch: control.launch_number(),
                            },
                        );
                        debug_assert!(
                            follow_up.is_empty(),
                            "StandbyInput::Allocated emitted unexpected actions: {follow_up:?}"
                        );
                    }
                }
                actions = drive_standbys(
                    standbys,
                    StandbyInput::Serve {
                        status: core::EpochRecordState::Serving,
                        options,
                        facts,
                    },
                );
            }
            let spawns: Vec<(String, u64, Storage)> = actions
                .into_iter()
                .filter_map(|action| match action {
                    Action::Spawn {
                        host,
                        launch,
                        storage,
                        ..
                    } => Some((host, launch, storage)),
                    _ => None,
                })
                .collect();
            (spawns, members)
        };
        if spawns.is_empty() {
            info!(
                model = %self.model_name,
                hosts = ?rooms.keys().collect::<Vec<_>>(),
                "the failure domain keeps no standby: a member's devices cannot keep one"
            );
            return Ok(());
        }
        let launches: Vec<(String, u64)> = members
            .iter()
            .filter_map(|member| {
                spawns
                    .iter()
                    .find(|(host, _, _)| *host == member.host)
                    .map(|(host, launch, _)| (host.clone(), *launch))
            })
            .collect();
        let storage = spawns[0].2;

        args.predecessor = Some(wire::Predecessor {
            epoch: serving.epoch(),
            warm_sampled: self.uses_sampled_traffic(),
            active_rows: self.active_rows(),
            // A standby names no modules of its predecessor's to open (`Predecessor::builtins`).
            ..Default::default()
        });
        args.standby_storage = match storage {
            Storage::Resident => crate::config::StandbyStorage::Resident,
            Storage::Suspended => crate::config::StandbyStorage::Suspended,
        };
        let sink = stats_sink(
            Arc::clone(&self.observer),
            self.recorder.clone(),
            self.ordinal,
        );
        let numbers: Vec<u64> = launches.iter().map(|(_, launch)| *launch).collect();
        let program = Program::of(&args.engine_config);
        let started = tokio::task::spawn_blocking(move || {
            control.start(args, LaunchNumbers::Exact(&numbers), sink)
        })
        .await?;
        let client = match started {
            Ok(client) => Arc::new(client),
            Err(error) => {
                self.lose_standby(&launches);
                return Err(error);
            }
        };
        if self.stopping.load(Ordering::SeqCst) {
            let timeout = self.server_config().shutdown_timeout;
            if let Err(error) = client.shutdown_within(timeout).await {
                warn!(%error, "standby started during daemon shutdown did not stop cleanly");
            }
            return Ok(());
        }
        info!(
            launches = ?launches,
            storage = ?storage,
            "the standby epoch of the failure domain is parked"
        );
        let replaced = {
            let mut guard = service::lock(&self.standby);
            if let Some(standbys) = guard.1.as_mut() {
                for (host, launch) in &launches {
                    let actions = drive_standbys(
                        standbys,
                        StandbyInput::Parked {
                            host: host.clone(),
                            launch: *launch,
                        },
                    );
                    debug_assert!(
                        actions.is_empty(),
                        "StandbyInput::Parked emitted unexpected actions: {actions:?}"
                    );
                }
            }
            guard.0.replace(Standby {
                client,
                launches,
                program,
            })
        };
        drop(replaced);
        Ok(())
    }

    /// The parked standby's engine holding its world's first rank, by its host and launch, with
    /// its client: what a program update's standbys install the target's program on.
    pub(super) fn standby_engine(&self) -> Option<(String, u64, Arc<EngineClient>)> {
        let guard = service::lock(&self.standby);
        let standby = guard.0.as_ref()?;
        let launch = standby.client.engine()?;
        let host = standby
            .launches
            .iter()
            .find(|(_, standby_launch)| *standby_launch == launch)
            .map(|(host, _)| host.clone())?;
        Some((host, launch, Arc::clone(&standby.client)))
    }

    /// How the parked standby of client `client` took `program`, the target's program of a
    /// committed program update: one that took it executes it from now on, and one that did not
    /// is started again from what the deployment runs now.
    pub(super) fn standby_took(
        self: &Arc<Self>,
        client: &Arc<EngineClient>,
        program: &Program,
        took: bool,
    ) {
        if took {
            if let Some(standby) = service::lock(&self.standby).0.as_mut()
                && Arc::ptr_eq(&standby.client, client)
            {
                standby.program = Program {
                    built: None,
                    ..program.clone()
                };
            }
            return;
        }
        warn!("the parked standby did not take the program update's program; it starts again");
        self.restart_standby();
    }

    /// Marks the standby of `launches` lost.
    fn lose_standby(&self, launches: &[(String, u64)]) {
        let ended = {
            let mut guard = service::lock(&self.standby);
            let terminates = guard.1.as_mut().is_some_and(|standbys| {
                launches
                    .iter()
                    .flat_map(|(host, _)| {
                        drive_standbys(standbys, StandbyInput::StandbyLost { host: host.clone() })
                    })
                    .any(|action| matches!(action, Action::Terminate { .. }))
            });
            terminates.then(|| guard.0.take()).flatten()
        };
        if let Some(standby) = ended {
            info!(
                launches = ?standby.launches,
                "the failure domain's standby epoch is ended"
            );
        }
    }

    /// Replaces the serving engine this replica lost as its failure domain's rules decide, and
    /// applies every action they return.
    ///
    /// Consumes the real structured [`proto::admin::Failure`] observed from the engine's `State`
    /// announcement (or `ProcessExit` when the process vanished without reporting one) and the
    /// failing host identity when known.
    async fn replace_lost(
        self: &Arc<Self>,
        failed_host: Option<&str>,
        failure: &proto::admin::Failure,
    ) -> Replacement {
        let starting = self.standby_starting.lock().await;
        let control = self.control();
        let (actions, cleared) = {
            let mut guard = service::lock(&self.standby);
            let actions = guard
                .1
                .as_mut()
                .and_then(|standbys| {
                    let host = failed_host
                        .filter(|candidate| {
                            standbys
                                .domains()
                                .iter()
                                .flatten()
                                .any(|member| member.host == *candidate)
                        })
                        .map(str::to_owned)
                        .or_else(|| {
                            standbys
                                .domains()
                                .first()
                                .and_then(|domain| domain.first())
                                .map(|member| member.host.clone())
                        })?;
                    let domain_failure = domain_replacement_failure(failure);
                    let actions = drive_standbys(
                        standbys,
                        StandbyInput::Failed {
                            host,
                            replaces_domain: domain_failure.kind.replaces_domain(),
                        },
                    );
                    Some(match &control {
                        Some(control) => allocate(standbys, control, actions),
                        None => actions,
                    })
                })
                .unwrap_or_default();
            if actions.is_empty() {
                guard.1 = None;
                (actions, guard.0.take())
            } else {
                (actions, None)
            }
        };
        drop(cleared);
        if actions.is_empty() {
            // No rules cover the engine, or they replace nothing: the standby beside it is of no
            // use to the engine that starts next at fresh numbers.
            return Replacement::Relaunch(None);
        }
        let promotions: Vec<(String, u64)> = actions
            .iter()
            .filter_map(|action| match action {
                Action::Promote { host, launch } => Some((host.clone(), *launch)),
                _ => None,
            })
            .collect();
        if promotions.is_empty() {
            // A member keeps no parked standby: the whole domain is relaunched, no member
            // promoted.
            drop(starting);
            return relaunch(self.apply_ends(&actions).await);
        }

        let standby = service::lock(&self.standby).0.take();
        self.hold.set_target(GateTarget::Waiting);
        drop(starting);
        let promoted = match standby {
            Some(standby) => self.promote(standby, &promotions).await,
            None => Err("the replica holds no standby client to promote".to_owned()),
        };
        match promoted {
            Ok(client) => Replacement::Promoted(client),
            Err(error) => {
                warn!("the standby could not be promoted: {error}; the domain is relaunched");
                let actions = match service::lock(&self.standby).1.as_mut() {
                    Some(standbys) => {
                        let failed = promotions
                            .iter()
                            .flat_map(|(host, _)| {
                                drive_standbys(
                                    standbys,
                                    StandbyInput::PromoteFailed { host: host.clone() },
                                )
                            })
                            .collect();
                        match &control {
                            Some(control) => allocate(standbys, control, failed),
                            None => failed,
                        }
                    }
                    None => Vec::new(),
                };
                relaunch(self.apply_ends(&actions).await)
            }
        }
    }

    /// Promotes the parked standby `standby` in place, every member of `promotions` on its host
    /// at its launch, and returns its client once it serves, with the launch it replaced
    /// stopped as the rules then decide.
    ///
    /// The requests leave the hold for the promoted standby before that stop, so serving does not
    /// wait for it; the requests the replaced engine still held migrate once its client proved
    /// its process gone. The next standby starts after the stop.
    ///
    /// # Errors
    ///
    /// Fails, with why, when the standby cannot be promoted or does not come to serve; the
    /// standby is dropped then, which ends it.
    async fn promote(
        self: &Arc<Self>,
        standby: Standby,
        promotions: &[(String, u64)],
    ) -> Result<Arc<EngineClient>, String> {
        let updater = self
            .updates
            .upgrade()
            .ok_or("the deployment's updater is gone")?;
        let (served, placed) = {
            let serving = service::lock(&self.serving);
            let placed = crate::config::engine_config(&serving.1)
                .and_then(|config| first_ranks(&config))
                .and_then(|ranks| {
                    promotions
                        .iter()
                        .map(|(host, launch)| Ok((host, *launch, first_rank(&ranks, host)?)))
                        .collect::<anyhow::Result<Vec<_>>>()
                })
                .map_err(|error| format!("its world places no rank: {error:#}"))?;
            (serving.0.clone(), placed)
        };
        // A standby started before the replica's last program update executes the program it was
        // started with: once promoted, its engine executes the replica's serving one, which the
        // updater asks of the engine holding the world's first rank.
        let head = standby.client.engine();
        let reprograms = served
            .as_ref()
            .is_some_and(|served| !standby.program.serves(&served.engine_config));
        for (host, launch, rank) in placed {
            let program = reprograms && Some(launch) == head;
            updater.promote(
                host,
                crate::engine::control::ENGINE_GROUP,
                rank,
                launch,
                program,
            );
        }
        standby
            .client
            .await_serving()
            .await
            .map_err(|error| error.to_string())?;

        let replaced: Vec<Action> = match service::lock(&self.standby).1.as_mut() {
            Some(standbys) => promotions
                .iter()
                .flat_map(|(host, launch)| {
                    drive_standbys(
                        standbys,
                        StandbyInput::Promoted {
                            host: host.clone(),
                            launch: *launch,
                        },
                    )
                })
                .collect(),
            None => Vec::new(),
        };
        if let Some(served) = served {
            let tuning = proto::config::Tuning::of(&served.engine_config, served.revision);
            if let Err(error) = standby.client.operate(EngineOp::Tune(tuning)).await {
                warn!(%error, "the promoted standby keeps its launch's step values");
            }
            let program = Program::of(&served.engine_config);
            for asked in updater.programs(|asked| Some(asked.launch()) == head) {
                let ended = take(&standby.client, program.clone(), asked).await;
                match &ended {
                    Ended::Swapped(_) => {}
                    Ended::Declined(_) => {
                        warn!("the promoted standby declined the replica's serving program");
                    }
                    Ended::Failed(_, reason) => {
                        warn!(%reason, "the promoted standby keeps its launch's host programs");
                    }
                }
                updater.done(ended.input());
            }
        }
        service::lock(&self.standby).1 = None;
        self.reload_adapters(&standby.client).await;
        self.install_engine(Arc::clone(&standby.client));
        info!(
            launches = ?standby.launches,
            "the failure domain's standby epoch was promoted"
        );
        self.apply_ends(&replaced).await;
        self.start_standby();
        Ok(standby.client)
    }

    /// Marks this replica as shutting down so engine loss never triggers a respawn or standby
    /// start during the drain and teardown window.
    pub(crate) fn begin_stopping(&self) {
        self.stopping.store(true, Ordering::SeqCst);
    }

    /// Ends the parked standby this replica keeps, if it has one, bounded by `shutdown_timeout`.
    pub(crate) async fn end_standby(&self) {
        let standby = {
            let mut guard = service::lock(&self.standby);
            guard.1 = None;
            guard.0.take()
        };
        if let Some(standby) = standby {
            let timeout = self.server_config().shutdown_timeout;
            if let Err(error) = standby.client.shutdown_within(timeout).await {
                warn!("the standby's shutdown did not complete cleanly: {error}");
            }
        }
    }

    /// Shuts the replica's standby and serving engine down, bounded by `shutdown_timeout`.
    pub(crate) async fn shutdown(&self) -> anyhow::Result<()> {
        self.begin_stopping();
        self.end_standby().await;
        let client = self.hold.client();
        self.hold
            .close_permanently("the daemon is shutting down".to_owned());
        self.retire_stale_fraction_boost();
        let Some(client) = client else {
            return Ok(());
        };
        let timeout = self.server_config().shutdown_timeout;
        client
            .shutdown_within(timeout)
            .await
            .map_err(|error| anyhow::anyhow!("engine shutdown did not complete cleanly: {error}"))
    }

    /// Starts a fresh engine on a closed/lost replica using newly submitted `target` config and
    /// `args`, then re-arms engine supervision so live updates recover a lost replica in place.
    /// Restores the prior config and served arguments — and closes `self.hold` via the unified
    /// [`Self::recover`] transition — if launch fails.
    pub(crate) async fn recover_with(
        self: &Arc<Self>,
        target: Config,
        args: proto::config::EngineArgs,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let target_sanitizer = target.diagnostics.sanitizer.enabled;
        let (prev_served, prev_config) = {
            let mut serving = service::lock(&self.serving);
            (
                serving.0.replace(args),
                std::mem::replace(&mut serving.1, target),
            )
        };
        self.replay_buffer.set_recording(target_sanitizer);
        match self.recover(None).await {
            Ok(client) => {
                self.monitor();
                Ok(client)
            }
            Err(error) => {
                self.set_serving_state(prev_served, prev_config);
                Err(error)
            }
        }
    }

    /// Captures this replica's serializable snapshot and live client for a daemon checkpoint or
    /// leader switchover. When the replica has no serving engine (e.g. closed after repeated
    /// crashes), yields `client: None` (`engine: 0`) so `hlse serve` can still exec to a fixed
    /// binary and recover in place.
    pub(crate) fn engine_snapshot(
        &self,
    ) -> anyhow::Result<(ReplicaSnapshot, Option<Arc<EngineClient>>)> {
        let client = self.hold.client();
        let engine = match &client {
            Some(client) => client
                .engine()
                .context("the serving engine is not one this daemon started")?,
            None => 0,
        };
        let control = self
            .control
            .get()
            .context("this leader starts no engine of its own")?;
        let (served, config) = {
            let serving = service::lock(&self.serving);
            let served = serving
                .0
                .clone()
                .context("this leader starts no engine of its own")?;
            (served, serving.1.clone())
        };
        let config = crate::config::printed(&config)?;
        let processes = client
            .as_ref()
            .map(|client| {
                client
                    .processes()
                    .into_iter()
                    .map(|process| (process.host, process.launch))
                    .collect()
            })
            .unwrap_or_default();
        let snapshot = ReplicaSnapshot {
            control: None,
            peer_controls: Vec::new(),
            next_engine: control.next_engine(),
            engine,
            processes,
            served,
            config,
            paused: self.hold.is_paused(),
            asleep: self.asleep.load(Ordering::Acquire),
            sleep_paused: self.sleep_paused.load(Ordering::Acquire),
            unavailable: self
                .updates
                .upgrade()
                .map(|updater| updater.unavailable_marks())
                .unwrap_or_default(),
            relaunch: self.relaunch.load(Ordering::SeqCst),
        };
        Ok((snapshot, client))
    }

    /// Holds this image's engine launches for the replica once a rollback is decided: an engine
    /// lost from now on is left, its end proven, for the image the rollback executes again,
    /// which starts it from its own image and environment, and no standby starts.
    pub(crate) fn hold_launches(&self) {
        self.launches_held.store(true, Ordering::SeqCst);
    }

    /// Releases the launches [`Self::hold_launches`] held, when the rollback's exec did not
    /// replace this image: an engine lost meanwhile starts here, since this image serves on.
    pub(crate) fn release_launches(self: &Arc<Self>) {
        self.launches_held.store(false, Ordering::SeqCst);
        if self.relaunch.swap(false, Ordering::SeqCst) {
            self.relaunch_lost();
        }
    }

    /// Starts the engine of a replica whose engine was lost, its end proven, from the arguments
    /// the replica serves, and watches it as any serving engine: one lost after a rollback was
    /// decided ([`EngineHandoff::relaunch`]), or the previous engine a rollback could not start
    /// again while no target serves the replica. Requests wait in the hold while the start runs;
    /// if the start fails, [`Self::recover`] closes the hold with the failure reason so waiting
    /// requests fail promptly instead of hanging indefinitely in `GateTarget::Waiting`.
    pub(crate) fn relaunch_lost(self: &Arc<Self>) {
        if self.stopping.load(Ordering::SeqCst) {
            return;
        }
        self.hold.set_target(GateTarget::Waiting);
        if self.stopping.load(Ordering::SeqCst) {
            self.hold
                .close_permanently("the daemon is shutting down".to_owned());
            return;
        }
        let replica = Arc::clone(self);
        tokio::spawn(async move {
            let _replacing = replica.replacing.lock().await;
            if replica.stopping.load(Ordering::SeqCst) {
                replica
                    .hold
                    .close_permanently("the daemon is shutting down".to_owned());
                return;
            }
            tracing::info!("the replica's lost engine starts again");
            match replica.recover(None).await {
                Ok(_) => replica.monitor(),
                Err(error) => {
                    tracing::error!(
                        error = format!("{error:#}"),
                        "the replica's lost engine did not start again; replica hold closed"
                    );
                }
            }
        });
    }

    /// Leaves the replica's lost engine, whose end is proven, to the image a decided rollback
    /// executes again, when this image's launches are held: the hold keeps requests waiting
    /// and the exec hands the replica over with no engine and its relaunch stated. Returns
    /// whether it did.
    fn defer_relaunch(&self, reason: &str) -> bool {
        if !self.launches_held.load(Ordering::SeqCst) {
            return false;
        }
        self.relaunch.store(true, Ordering::SeqCst);
        self.hold.set_target(GateTarget::Waiting);
        tracing::warn!(
            %reason,
            "the engine was lost after the rollback was decided; the previous image starts it"
        );
        true
    }

    /// Takes over the pause and sleep state of the previous image's replica.
    pub(crate) fn adopt_pause(&self, paused: bool, asleep: bool, sleep_paused: bool) {
        if paused {
            self.hold.set_paused(true);
        }
        self.asleep.store(asleep, Ordering::Release);
        self.sleep_paused.store(sleep_paused, Ordering::Release);
    }

    /// What this replica serves now.
    pub(crate) fn status(&self) -> ReplicaStatus {
        let (engine, reason) = match self.hold.state() {
            GateState::Engine(state) => match state {
                EngineState::Starting => (ServingState::Starting, None),
                EngineState::Parked => (ServingState::Parked, None),
                EngineState::Serving => (ServingState::Serving, None),
                EngineState::Draining => (ServingState::Draining, None),
                EngineState::Stopped => (ServingState::Stopped, None),
                EngineState::Failed(reason) => (ServingState::Failed, Some(reason)),
            },
            GateState::Waiting => (ServingState::Holding, None),
            GateState::Closed(reason) => (ServingState::Closed, Some(reason)),
        };
        let epoch = self.hold.client().map_or_else(
            || {
                service::lock(&self.serving)
                    .0
                    .as_ref()
                    .map_or(0, |args| args.epoch)
            },
            |client| client.epoch(),
        );
        ReplicaStatus {
            engine,
            reason,
            epoch,
            in_flight: self.hold.client().map_or(0, |client| client.in_flight()),
            launch: self.hold.client().and_then(|client| client.engine()),
            standby: service::lock(&self.standby)
                .0
                .as_ref()
                .map(|standby| standby.launches.iter().map(|(_, launch)| *launch).collect())
                .unwrap_or_default(),
        }
    }

    /// Holds new requests until [`Self::resume`]; returns whether requests were held already.
    pub(crate) fn pause(&self) -> bool {
        let paused = self.hold.set_paused(true);
        if !paused {
            info!("new requests wait: generation paused");
        }
        paused
    }

    /// Lets new requests reach the engine again.
    pub(crate) fn resume(&self) {
        self.hold.set_paused(false);
        info!("generation continues");
    }

    /// Has the serving engine `client` give back its KV cache and CUDA graph storage.
    pub(crate) async fn sleep(&self, client: &EngineClient) -> Result<(), UpdateError> {
        if self.asleep.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        if !self.hold.set_paused(true) {
            self.sleep_paused.store(true, Ordering::Release);
        }
        client
            .operate(EngineOp::ResizeCache(wire::CacheChange::Sleep))
            .await
            .map_err(|error| {
                UpdateError::Failed(anyhow::anyhow!(
                    "the engine did not sleep, and requests wait until it wakes: {error}"
                ))
            })?;
        info!("the engine sleeps: its KV cache and graph storage are given back");
        Ok(())
    }

    /// Has the serving engine `client` restore what [`Self::sleep`] gave back.
    pub(crate) async fn wake(&self, client: &EngineClient) -> Result<(), UpdateError> {
        client
            .operate(EngineOp::ResizeCache(wire::CacheChange::Wake))
            .await
            .map_err(|error| {
                UpdateError::Failed(anyhow::anyhow!("the engine did not wake: {error}"))
            })?;
        self.asleep.store(false, Ordering::Release);
        if self.sleep_paused.swap(false, Ordering::AcqRel) {
            self.hold.set_paused(false);
        }
        info!("the engine woke");
        Ok(())
    }

    /// Has the serving engine `client` revoke every cached prefix page.
    pub(crate) fn flush_cache(&self, client: &EngineClient) {
        client.flush_cache();
        info!("flushed the prefix cache");
    }

    /// Loads every adapter of this replica into `client`'s workers, as an engine that replaces
    /// another starts without them.
    pub(super) async fn reload_adapters(&self, client: &EngineClient) {
        let adapters: Vec<(String, Adapter)> = service::lock(&self.adapters)
            .iter()
            .map(|(name, adapter)| (name.clone(), adapter.clone()))
            .collect();
        for (name, adapter) in adapters {
            match client
                .operate(EngineOp::LoadAdapter {
                    slot: adapter.slot,
                    path: adapter.path.clone(),
                })
                .await
            {
                Ok(_) => info!(
                    adapter = name,
                    slot = adapter.slot,
                    "loaded the adapter again"
                ),
                Err(error) => {
                    service::lock(&self.adapters).remove(&name);
                    warn!(
                        adapter = name,
                        "the adapter did not load into the new engine, and requests naming it are \
                         refused: {error}"
                    );
                }
            }
        }
    }

    /// Queries live NVML recovery actions for every GPU placed by this replica's served engine
    /// configuration and returns any GPU requiring hardware recovery.
    async fn detect_unusable_gpus(&self) -> Vec<super::failover::UnusableGpu> {
        let Some(control) = self.control() else {
            return Vec::new();
        };
        let Some(engine_config) = service::lock(&self.serving)
            .0
            .as_ref()
            .map(|args| args.engine_config.clone())
        else {
            return Vec::new();
        };
        tokio::task::spawn_blocking(move || {
            super::failover::query_replica_unusable_gpus(&control, &engine_config)
        })
        .await
        .unwrap_or_default()
    }

    /// Marks every host named in `unusable` as unusable in the failure-domain rules
    /// ([`Standbys::unusable`]), terminating standbys and stopping sibling members without
    /// relaunching on the old layout.
    async fn mark_unusable_domain(&self, unusable: &[super::failover::UnusableGpu]) {
        let _starting = self.standby_starting.lock().await;
        let (actions, cleared_standby) = {
            let mut guard = service::lock(&self.standby);
            let mut actions = Vec::new();
            if let Some(standbys) = guard.1.as_mut() {
                let mut seen = std::collections::BTreeSet::new();
                for gpu in unusable {
                    if seen.insert(gpu.host.clone()) {
                        actions.extend(drive_standbys(
                            standbys,
                            StandbyInput::Unusable {
                                host: gpu.host.clone(),
                            },
                        ));
                    }
                }
            }
            guard.1 = None;
            let cleared = if actions
                .iter()
                .any(|action| matches!(action, Action::Terminate { .. }))
            {
                None
            } else {
                guard.0.take()
            };
            (actions, cleared)
        };
        drop(cleared_standby);
        if !actions.is_empty() {
            let _ = self.apply_ends(&actions).await;
        }
    }

    /// Hands an unrecoverable GPU failure to the leader's failover coordinator after stopping the
    /// failure domain and releasing `replacing` so the failover revision can acquire it cleanly.
    async fn trigger_failover(
        &self,
        replacing: tokio::sync::MutexGuard<'_, ()>,
        loss_reason: &str,
        unusable: Vec<super::failover::UnusableGpu>,
    ) {
        self.mark_unusable_domain(&unusable).await;
        let summary = super::failover::format_unusable(&unusable);
        let reason = format!("the engine was lost ({loss_reason}) because {summary}");
        let tx = service::lock(&self.failover).clone();
        if let Some(tx) = tx {
            // Keep the hold in `Holding` while the failover revision relocates this replica so
            // streaming requests wait cleanly (or route to healthy sibling replicas) instead of
            // failing immediately. `Node::handle_failover` closes the hold if placement fails.
            self.hold.set_target(GateTarget::Waiting);
            drop(replacing);
            let request = super::failover::FailoverRequest {
                replica_ordinal: self.ordinal,
                unusable,
                reason: reason.clone(),
            };
            if tx.send(request).is_err() {
                tracing::error!(%reason, "failover coordinator is gone; closing replica");
                self.hold.set_target(GateTarget::Closed(reason));
            }
        } else {
            tracing::error!(%reason, "unusable GPU requires failover; closing replica");
            self.hold.set_target(GateTarget::Closed(reason));
            drop(replacing);
        }
    }

    /// Watches the engine `client` names (scheduler node and every multi-host peer) while the
    /// hold serves it, and promotes a standby, triggers GPU failover, or launches another engine
    /// in its place once it is lost.
    ///
    /// An engine is lost only once its end is proven: a state of `Failed` or `Stopped` says that
    /// it serves no more, read from its request link, which may have ended while its process
    /// still computes. The engine (and every multi-host peer) is therefore terminated
    /// ([`EngineClient::terminate`]), and only its own report that it stopped or its process's
    /// reaping lets a replacement take its place. An engine whose end is not proven is replaced
    /// by nothing: the hold closes with why, since a replacement could compute beside it on the
    /// same devices.
    pub(super) async fn watch_engine(self: Arc<Self>, mut client: std::sync::Weak<EngineClient>) {
        loop {
            let Some(watches) = client.upgrade().map(|client| client.state_watches()) else {
                return;
            };
            let loss = self.await_loss(watches).await;
            let replacing = self.replacing.lock().await;
            if self.stopping.load(Ordering::SeqCst) {
                tracing::info!(
                    reason = %loss.reason,
                    "the engine ended during daemon shutdown; not restarting"
                );
                return;
            }
            let Some(lost_client) = client.upgrade() else {
                return;
            };
            if !self
                .hold
                .client()
                .is_some_and(|current| Arc::ptr_eq(&current, &lost_client))
            {
                return;
            }
            if self.following.load(Ordering::SeqCst) {
                tracing::info!(
                    reason = %loss.reason,
                    "the engine ended under an epoch update, which owns it"
                );
                return;
            }
            match self.recover_after_loss(replacing, lost_client, loss).await {
                Some(replacement) => client = Arc::downgrade(&replacement),
                None => return,
            }
        }
    }

    /// Executes the single replica loss-recovery sequence under `replacing` once `lost_client`
    /// is owned by this replica (either observed directly by [`Self::watch_engine`] or handed
    /// back already ended at [`Self::leave_update`]): proves process termination, checks GPU
    /// health for failover, promotes a standby or launches a replacement, and returns the new
    /// serving client when recovery succeeded.
    async fn recover_after_loss(
        self: &Arc<Self>,
        replacing: tokio::sync::MutexGuard<'_, ()>,
        lost_client: Arc<EngineClient>,
        loss: EngineLoss,
    ) -> Option<Arc<EngineClient>> {
        let observed_fault = lost_client.observed_fault(loss.host.as_deref());
        let (fault_host, failure) = match observed_fault {
            Some((host, fault)) => (
                host.or_else(|| loss.host.clone()),
                proto::admin::Failure::of_fault(&fault),
            ),
            None => (
                loss.host.clone(),
                proto::admin::Failure::new(
                    proto::admin::FailureKind::ProcessExit,
                    loss.reason.clone(),
                ),
            ),
        };
        let ended = lost_client.terminate().await;
        drop(lost_client);
        if self.stopping.load(Ordering::SeqCst) {
            tracing::info!(
                reason = %loss.reason,
                "daemon shutdown started while terminating lost engine; not restarting"
            );
            return None;
        }
        if let Err(unproven) = ended {
            let reason = format!(
                "the engine was lost ({}) and its end is not proven, so nothing replaces \
                 it: {unproven}",
                loss.reason
            );
            tracing::error!(%reason, "no engine serves requests");
            self.hold.set_target(GateTarget::Closed(reason));
            return None;
        }
        if self.defer_relaunch(&loss.reason) {
            return None;
        }
        // Live NVML recovery action is the sole source of truth for whether a GPU is
        // unrecoverable: never relaunch or promote on a GPU requiring hardware recovery.
        let unusable = self.detect_unusable_gpus().await;
        if !unusable.is_empty() {
            self.trigger_failover(replacing, &loss.reason, unusable)
                .await;
            return None;
        }
        // The failure domain's rules decide the replacement of an epoch that serves; an epoch
        // being prepared or on trial keeps no standby, and starts again at fresh numbers.
        let relaunches = if self.serves_serving_epoch() {
            if let Some(epoch) = service::lock(&self.serving)
                .0
                .as_ref()
                .map(|args| args.epoch)
                && let Some(tx) = service::lock(&self.serving_loss).clone()
            {
                let _ = tx.send(ServingLoss {
                    replica_ordinal: self.ordinal,
                    epoch,
                    reason: loss.reason.clone(),
                });
            }
            match self.replace_lost(fault_host.as_deref(), &failure).await {
                Replacement::Promoted(promoted) => {
                    tracing::info!(
                        reason = %loss.reason,
                        "the standby promoted in place; it serves"
                    );
                    return Some(promoted);
                }
                Replacement::Relaunch(relaunches) => relaunches,
            }
        } else {
            None
        };
        tracing::error!(reason = %loss.reason, "the engine was lost; starting another");
        match self.launch_replacement(relaunches.as_deref()).await {
            Ok((relaunched, guard))
                if self.launches_held.load(Ordering::SeqCst)
                    || self.stopping.load(Ordering::SeqCst) =>
            {
                let stopping = self.stopping.load(Ordering::SeqCst);
                // The rollback or daemon shutdown was decided while this engine started: end
                // it cleanly instead of exposing it as serving.
                let ended = relaunched.terminate().await;
                drop(relaunched);
                if stopping {
                    if let Err(unproven) = ended {
                        tracing::warn!(
                            %unproven,
                            "the engine relaunched as daemon shutdown started did not end \
                             provably"
                        );
                    }
                    guard.close("the daemon is shutting down".to_owned());
                    return None;
                }
                if let Err(unproven) = ended {
                    let reason = format!(
                        "the engine relaunched as the rollback was decided did not end \
                         provably, so nothing replaces it: {unproven}"
                    );
                    tracing::error!(%reason, "no engine serves requests");
                    guard.close(reason);
                    return None;
                }
                self.defer_relaunch(&loss.reason);
                guard.disarm();
                None
            }
            Ok((relaunched, guard)) => {
                self.complete_replacement(&relaunched, relaunches.as_deref(), guard)
                    .await;
                Some(relaunched)
            }
            Err((_, guard)) if self.stopping.load(Ordering::SeqCst) => {
                guard.close("the daemon is shutting down".to_owned());
                None
            }
            Err((error, guard)) => {
                // Re-check live NVML health in case the hardware recovery state became
                // visible during relaunch (`Gpus::claim` refused it).
                let unusable = self.detect_unusable_gpus().await;
                if !unusable.is_empty() {
                    guard.disarm();
                    self.trigger_failover(replacing, &loss.reason, unusable)
                        .await;
                    return None;
                }
                let reason = format!(
                    "the engine was lost ({}) and did not start again: {error:#}",
                    loss.reason
                );
                tracing::error!(%reason, "no engine serves requests");
                guard.close(reason);
                None
            }
        }
    }

    /// Waits until any engine in `watches` (scheduler node or multi-host peer) is lost, and
    /// returns the failing host (when known) and reason.
    async fn await_loss(
        &self,
        mut watches: Vec<(Option<String>, watch::Receiver<EngineState>)>,
    ) -> EngineLoss {
        if watches.is_empty() {
            return EngineLoss {
                host: None,
                reason: "the engine process ended".to_owned(),
            };
        }
        loop {
            for (host, states) in &mut watches {
                match states.borrow_and_update().clone() {
                    EngineState::Parked | EngineState::Draining => {
                        if !self.serves_serving_epoch() {
                            self.drop_standby();
                        }
                    }
                    EngineState::Starting | EngineState::Serving => {}
                    EngineState::Failed(error) => {
                        return EngineLoss {
                            host: host.clone(),
                            reason: format!("the engine failed: {error}"),
                        };
                    }
                    EngineState::Stopped => {
                        return EngineLoss {
                            host: host.clone(),
                            reason: "the engine process ended".to_owned(),
                        };
                    }
                }
            }
            let waits: Vec<_> = watches
                .iter_mut()
                .map(|(_, states)| Box::pin(states.changed()))
                .collect();
            let (result, index, _) = futures::future::select_all(waits).await;
            if result.is_err() {
                return EngineLoss {
                    host: watches[index].0.clone(),
                    reason: "the engine process ended".to_owned(),
                };
            }
        }
    }
}

/// Which host (when known) and why an engine world was lost ([`Replica::await_loss`]).
struct EngineLoss {
    host: Option<String>,
    reason: String,
}

/// Inspects `client`'s state watches (scheduler head and every multi-host peer) without blocking
/// and returns [`EngineLoss`] if any rank has already reached a terminal state (`Failed`,
/// `Stopped`, or closed watch channel).
fn current_engine_loss(client: &EngineClient) -> Option<EngineLoss> {
    let watches = client.state_watches();
    if watches.is_empty() {
        return Some(EngineLoss {
            host: None,
            reason: "the engine process ended".to_owned(),
        });
    }
    for (host, states) in watches {
        match states.borrow().clone() {
            EngineState::Failed(error) => {
                return Some(EngineLoss {
                    host,
                    reason: format!("the engine failed: {error}"),
                });
            }
            EngineState::Stopped => {
                return Some(EngineLoss {
                    host,
                    reason: "the engine process ended".to_owned(),
                });
            }
            EngineState::Starting
            | EngineState::Parked
            | EngineState::Serving
            | EngineState::Draining => {
                if states.has_changed().is_err() {
                    return Some(EngineLoss {
                        host,
                        reason: "the engine process ended".to_owned(),
                    });
                }
            }
        }
    }
    None
}

/// Publishes the epoch `served` names at the Storage Server of every host of its world, when the
/// deployment's records state it committed (`CoreEpochStatus::Serving`). Returns whether it did.
///
/// A committed epoch is published on every host its world claimed it on: a first start publishes
/// it (`Leader::start`) and an update's commit does. A host can still hold it private, claimed
/// and not published: its Storage Server started again with a relaunch of the world, or an
/// earlier image relaunched the world without publishing it. A get grants the tensors of a
/// private epoch to that epoch's processes alone, so a next epoch on that host would map none of
/// the weights the serving one retains and would publish every one of them again beside them.
/// An epoch that is not committed (preparing, or on trial) is left as it is: it is published by
/// its own commit, and a rollback discards what it published. Publication is idempotent.
///
/// Blocks on the daemon's process socket: call it off the runtime's worker threads.
///
/// # Errors
///
/// The world's hosts cannot be read from its configuration, or a host's daemon cannot be
/// reached or refuses the publication ([`NodeOp::PublishEpochs`]).
pub(crate) fn publish_committed(
    control: &EngineControl,
    epochs: &Epochs,
    served: &proto::config::EngineArgs,
) -> anyhow::Result<bool> {
    let committed = epochs
        .get(served.epoch)
        .is_some_and(|record| matches!(record.status, core::EpochRecordState::Serving));
    if !committed {
        return Ok(false);
    }

    let hosts: Vec<String> = crate::engine::control::world_hosts(&served.engine_config)?
        .into_iter()
        .map(|placed| placed.host)
        .collect();
    control.node_op(NodeOp::PublishEpochs {
        epochs: &[served.epoch],
        hosts: &hosts,
    })?;
    info!(
        epoch = served.epoch,
        ?hosts,
        "the serving epoch is published on its world's hosts"
    );
    Ok(true)
}

/// How a replica's failure domain replaces the serving engine the replica lost
/// ([`Replica::replace_lost`]).
enum Replacement {
    /// The domain's parked standby was promoted in place and serves.
    Promoted(Arc<EngineClient>),
    /// The domain's engines start again: each host at the launch number the rules took for it, in
    /// the world's order, or every host at a fresh number when no rules took any.
    Relaunch(Option<Vec<(String, u64)>>),
}

/// The relaunch of a replacement round whose relaunches are `relaunches`: at their launch numbers,
/// or at fresh numbers when the round took none.
fn relaunch(relaunches: Vec<(String, u64)>) -> Replacement {
    Replacement::Relaunch((!relaunches.is_empty()).then_some(relaunches))
}

/// The actions of a round of `standbys` once its launches are taken: each `Allocate` among
/// `actions` takes a number from the deployment's one allocator, `control`, which the rules
/// record, and gives way to what the round goes on with once its last number is recorded
/// ([`Standbys::allocated`]).
fn allocate(standbys: &mut Standbys, control: &EngineControl, actions: Vec<Action>) -> Vec<Action> {
    let mut round = Vec::with_capacity(actions.len());
    for action in actions {
        match action {
            Action::Allocate { host, .. } => {
                round.extend(drive_standbys(
                    standbys,
                    StandbyInput::Allocated {
                        host,
                        launch: control.launch_number(),
                    },
                ));
            }
            action => round.push(action),
        }
    }
    round
}

/// Whether a replica keeps a standby: the deployment reserved room for one,
/// the replica's engine serves, and its epoch is the one the deployment serves.
pub(super) fn keeps_standby(wanted: bool, serving: EngineState, epoch_serves: bool) -> bool {
    wanted && epoch_serves && serving == EngineState::Serving
}

/// Normalizes a fatal serving-engine failure for `Standbys::failed` once the lost engine process
/// has already exited and been reaped: domain-replacing kinds (`Device`, `ProcessExit`, `Stalled`)
/// keep their exact structured kind, while non-domain-replacing fatal exit reasons (`Scheduler`,
/// `Work`, `Operations`, `Weights`) map to `FailureKind::ProcessExit` (preserving `reason` and
/// `device`) so parked standbys still promote in place and multi-host domain siblings still
/// receive `Action::Stop`.
pub(super) fn domain_replacement_failure(failure: &proto::admin::Failure) -> proto::admin::Failure {
    if failure.kind.replaces_domain() {
        return failure.clone();
    }
    proto::admin::Failure {
        kind: proto::admin::FailureKind::ProcessExit,
        device: failure.device,
        reason: failure.reason.clone(),
    }
}

/// The first rank each host of `config`'s world holds, by host.
fn first_ranks(config: &proto::config::EngineConfig) -> anyhow::Result<BTreeMap<String, u32>> {
    Ok(crate::engine::control::world_hosts(config)?
        .into_iter()
        .map(|placed| (placed.host, placed.first))
        .collect())
}

/// The first rank `host` holds of the world `ranks` places.
fn first_rank(ranks: &BTreeMap<String, u32>, host: &str) -> anyhow::Result<u32> {
    ranks
        .get(host)
        .copied()
        .with_context(|| format!("the world places no rank on host {host}"))
}

/// The failure-domain rules' view of the serving engine.
fn domain_processes(
    serving: &EngineClient,
    config: &proto::config::EngineConfig,
) -> anyhow::Result<Vec<RunningProcess>> {
    let processes = serving.processes();
    let ranks = first_ranks(config)?;
    let spans = processes.len() > 1;
    processes
        .into_iter()
        .map(|process| {
            Ok(RunningProcess {
                rank: first_rank(&ranks, &process.host)?,
                host: process.host,
                group: crate::engine::control::ENGINE_GROUP.to_owned(),
                launch: process.launch,
                standby_launch: None,
                epoch: spans.then(|| serving.epoch()),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hlse_core::updater::EpochRecordState;
    use proto::admin::{Failure, FailureKind};
    use proto::common::FaultKind;
    use proto::request::StandbyStorage;

    #[test]
    fn non_domain_replacing_fatal_exits_normalize_to_process_exit_and_promote_standbys() {
        // Multi-host failure domain with parked standby on both hosts.
        let mut standbys = Standbys::new(vec![
            RunningProcess {
                rank: 0,
                host: "host-a".to_owned(),
                group: "g0".to_owned(),
                launch: 1,
                standby_launch: Some(2),
                epoch: Some(1),
            },
            RunningProcess {
                rank: 1,
                host: "host-b".to_owned(),
                group: "g0".to_owned(),
                launch: 3,
                standby_launch: Some(4),
                epoch: Some(1),
            },
        ]);
        let room = BTreeMap::from([
            (
                "host-a".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
            (
                "host-b".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
        ]);
        let spawned = drive_standbys(
            &mut standbys,
            StandbyInput::Serve {
                status: EpochRecordState::Serving,
                options: StandbyOptions {
                    enabled: true,
                    storage: storage_policy(StandbyStorage::Auto),
                },
                facts: room.into_iter().collect(),
            },
        );
        assert_eq!(spawned.len(), 2);
        let _ = drive_standbys(
            &mut standbys,
            StandbyInput::Parked {
                host: "host-a".to_owned(),
                launch: 2,
            },
        );
        let _ = drive_standbys(
            &mut standbys,
            StandbyInput::Parked {
                host: "host-b".to_owned(),
                launch: 4,
            },
        );

        for kind in [
            FailureKind::Fault(FaultKind::Work),
            FailureKind::Fault(FaultKind::Scheduler),
            FailureKind::Fault(FaultKind::Operations),
            FailureKind::Fault(FaultKind::Weights),
        ] {
            let original = Failure {
                kind,
                device: Some(0),
                reason: format!("fatal {kind:?} exit"),
            };
            let normalized = domain_replacement_failure(&original);
            assert_eq!(normalized.kind, FailureKind::ProcessExit);
            assert_eq!(normalized.device, original.device);
            assert_eq!(normalized.reason, original.reason);
        }

        // Domain-replacing kinds stay intact.
        for kind in [
            FailureKind::Fault(FaultKind::Device),
            FailureKind::Fault(FaultKind::ProcessExit),
            FailureKind::Stalled,
            FailureKind::ProcessExit,
        ] {
            let original = Failure {
                kind,
                device: Some(0),
                reason: format!("fatal {kind:?}"),
            };
            assert_eq!(domain_replacement_failure(&original), original);
        }

        // Passing an unnormalized `Work` fault yields no replacement actions; normalizing via
        // `domain_replacement_failure` after the process exited promotes both parked standbys and
        // stops host-b's serving engine.
        let work_failure = Failure {
            kind: FailureKind::Fault(FaultKind::Work),
            device: Some(0),
            reason: "worker batch failure caused exit".to_owned(),
        };
        assert!(
            drive_standbys(
                &mut standbys,
                StandbyInput::Failed {
                    host: "host-a".to_owned(),
                    replaces_domain: work_failure.kind.replaces_domain(),
                },
            )
            .is_empty()
        );

        let actions = drive_standbys(
            &mut standbys,
            StandbyInput::Failed {
                host: "host-a".to_owned(),
                replaces_domain: domain_replacement_failure(&work_failure)
                    .kind
                    .replaces_domain(),
            },
        );
        assert_eq!(
            actions,
            vec![
                Action::Promote {
                    host: "host-a".to_owned(),
                    launch: 2,
                },
                Action::Promote {
                    host: "host-b".to_owned(),
                    launch: 4,
                },
            ],
            "expected both parked standbys to promote on fatal Work exit"
        );
    }

    #[test]
    fn non_domain_replacing_fatal_exit_without_standby_stops_sibling_and_relaunches_domain() {
        let mut standbys = Standbys::new(vec![
            RunningProcess {
                rank: 0,
                host: "host-a".to_owned(),
                group: "g0".to_owned(),
                launch: 1,
                standby_launch: None,
                epoch: Some(1),
            },
            RunningProcess {
                rank: 1,
                host: "host-b".to_owned(),
                group: "g0".to_owned(),
                launch: 2,
                standby_launch: None,
                epoch: Some(1),
            },
        ]);
        let scheduler_failure = Failure {
            kind: FailureKind::Fault(FaultKind::Scheduler),
            device: None,
            reason: "scheduler fatal exit".to_owned(),
        };
        assert!(
            drive_standbys(
                &mut standbys,
                StandbyInput::Failed {
                    host: "host-a".to_owned(),
                    replaces_domain: scheduler_failure.kind.replaces_domain(),
                },
            )
            .is_empty()
        );

        let initial = drive_standbys(
            &mut standbys,
            StandbyInput::Failed {
                host: "host-a".to_owned(),
                replaces_domain: domain_replacement_failure(&scheduler_failure)
                    .kind
                    .replaces_domain(),
            },
        );
        assert!(
            initial
                .iter()
                .any(|action| matches!(action, Action::Allocate { host, .. } if host == "host-a")),
            "expected host-a relaunch allocation, got {initial:?}"
        );
        assert!(
            initial
                .iter()
                .any(|action| matches!(action, Action::Allocate { host, .. } if host == "host-b")),
            "expected host-b relaunch allocation, got {initial:?}"
        );
        let mut resolved = Vec::new();
        resolved.extend(drive_standbys(
            &mut standbys,
            StandbyInput::Allocated {
                host: "host-a".to_owned(),
                launch: 10,
            },
        ));
        resolved.extend(drive_standbys(
            &mut standbys,
            StandbyInput::Allocated {
                host: "host-b".to_owned(),
                launch: 11,
            },
        ));
        assert!(
            resolved.iter().any(|action| matches!(
                action,
                Action::Stop { host, launch: 2, .. } if host == "host-b"
            )),
            "expected sibling host-b stop on scheduler fatal exit, got {resolved:?}"
        );
        assert!(
            resolved.iter().any(|action| matches!(
                action,
                Action::Relaunch { host, launch: 10, .. } if host == "host-a"
            )),
            "expected host-a relaunch, got {resolved:?}"
        );
    }

    #[tokio::test]
    async fn restart_standby_clears_all_domains_in_multi_domain_standbys() {
        let (client, _engine) = crate::test_support::scripted_client(1, |_| Vec::new());
        let leader = crate::test_support::leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(client)],
        );
        let replica = Arc::clone(&leader.replicas()[0]);
        // Two independent failure domains (`host-a` and `host-b`), both parked.
        let mut standbys = Standbys::new(vec![
            RunningProcess {
                rank: 0,
                host: "host-a".to_owned(),
                group: "g-a".to_owned(),
                launch: 1,
                standby_launch: Some(11),
                epoch: Some(1),
            },
            RunningProcess {
                rank: 0,
                host: "host-b".to_owned(),
                group: "g-b".to_owned(),
                launch: 2,
                standby_launch: Some(12),
                epoch: Some(1),
            },
        ]);
        let opts = StandbyOptions {
            enabled: true,
            storage: super::super::standby::StoragePolicy::Resident,
        };
        let facts = vec![
            (
                "host-a".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
            (
                "host-b".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
        ];
        let _ = drive_standbys(
            &mut standbys,
            StandbyInput::Serve {
                status: hlse_core::updater::EpochRecordState::Serving,
                options: opts,
                facts,
            },
        );
        let _ = drive_standbys(
            &mut standbys,
            StandbyInput::Parked {
                host: "host-a".to_owned(),
                launch: 11,
            },
        );
        let _ = drive_standbys(
            &mut standbys,
            StandbyInput::Parked {
                host: "host-b".to_owned(),
                launch: 12,
            },
        );
        assert!(
            standbys
                .state()
                .iter()
                .all(|state| state.phase == hlse_core::standby::Phase::Parked),
            "both domains must start in Phase::Parked"
        );
        service::lock(&replica.standby).1 = Some(standbys);
        // Prevent background `start_standby` from mutating state after `restart_standby`.
        replica.begin_stopping();
        replica.restart_standby();

        let guard = service::lock(&replica.standby);
        let after = guard.1.as_ref().expect("standby machine still present");
        assert!(
            after
                .state()
                .iter()
                .all(|state| state.phase == hlse_core::standby::Phase::Absent),
            "restart_standby must transition every failure domain back to Absent, got {:?}",
            after.state()
        );
    }

    #[tokio::test]
    async fn promote_reloads_loaded_adapters_before_installing_standby() {
        use proto::request::wire::{self, from_engine, to_engine};

        let (initial, _initial_engine) = crate::test_support::scripted_client(1, |_| Vec::new());
        let leader = crate::test_support::leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(initial)],
        );
        let replica = Arc::clone(&leader.replicas()[0]);
        service::lock(&replica.adapters).insert(
            "lora-a".to_owned(),
            Adapter {
                slot: 3,
                identity: "lora-a#test".to_owned(),
                path: "/models/lora-a".to_owned(),
            },
        );

        let engine_cfg = crate::config::engine_config(&replica.config()).unwrap();
        let host = engine_cfg.parallel.engine_host.clone();
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let standby_client = Arc::new(
            EngineClient::new(
                reader,
                writer,
                1,
                crate::test_support::engine_info(),
                EngineState::Serving,
                Box::new(|_| {}),
                crate::test_support::unsupervised(77),
            )
            .unwrap()
            .on_host(&host),
        );
        let (loaded_tx, loaded_rx) = std::sync::mpsc::channel::<(u32, String)>();
        let mut link = service::Connection::new(link).unwrap();
        let peer = std::thread::spawn(move || {
            while let Ok(msg) = link.recv_next::<wire::ToEngine>() {
                if let Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::LoadAdapter(load)),
                })) = msg.kind
                {
                    let _ = loaded_tx.send((load.slot, load.path));
                    let _ = link.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: load.id,
                            error: String::new(),
                            reports: None,
                        })),
                    });
                }
            }
        });

        let standby = Standby {
            client: Arc::clone(&standby_client),
            launches: vec![(host.clone(), 77)],
            program: Program::of(&engine_cfg),
        };
        replica.begin_stopping();
        let promoted = replica
            .promote(standby, &[(host, 77)])
            .await
            .expect("promote standby");
        assert!(Arc::ptr_eq(&promoted, &standby_client));
        assert_eq!(
            loaded_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("promoted standby must reload LoRA adapters"),
            (3, "/models/lora-a".to_owned())
        );

        standby_client.detach();
        let _ = peer.join();
    }
}

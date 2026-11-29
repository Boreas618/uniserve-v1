//! Configuration change entry and update followers for [`Leader`] and [`Replica`].
//!
//! One change of the deployment's configuration is compared option by option
//! ([`proto::reload::changes`]) and executed as its declared effects:
//! - the daemon's own startup-only options: an exec of the daemon, whose next image applies the
//!   rest;
//! - an epoch (engines of another build, build configuration, checkpoint) or replaced Storage
//!   Server: an update in its epoch form, target engines started beside the serving ones;
//! - an edit of host code alone in the modules (the root package's or the built-in packages': a
//!   `Schedule`, `Handler`, `Controller`, `Processor`, `KvPolicy` or `Probe`, in whichever crate
//!   it lies), which leaves every module's device slice and the device probes as they were: an
//!   update in its program form, each replica's engine taking the program at its next step
//!   boundary (`Effect::Program`), the updater deciding from each replica's end whether the
//!   update commits or every replica is restored;
//! - any other change of the modules (code a `Model`, `Kernel`, `Runner` or `Tier` reaches, a
//!   kernel source, a probe of another device function) or of graph options: an update in its
//!   generation form, inside the serving engines;
//! - step options: in place, at the engines' next step or immediately in the daemon.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use proto::admin::{InFlight, Phase};
use proto::config::EngineConfig;
use proto::reload::{Effect, Effects, Reload as _};
use tokio::sync::watch;
use tracing::{info, warn};

use super::Leader;
use super::experts;
use super::prepare::{
    Checkpoints, deployment, epoch_hosts, epoch_launches, installed_media, prepare_engine,
    replica_configs, stats_sink,
};
use super::replica::{ControlThrottle, EpochTarget, Replica, Replicas};
use crate::config::{Config, Stated};
use crate::engine::client::{EngineClient, EngineOp, EngineReply, Program};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp};
use crate::epoch::{Change, Epoch};
use crate::updates::UpdateError;
use crate::updates::change::{Convergence, Serving, Sides};
use crate::updates::interference::{Throttle, Throttling, control as throttle_control};
use crate::updates::observe::{
    Baseline, Observer, Trial, controller_options, span as observe_span,
};
use crate::updates::update::{EpochSwitch, Node, Recovery, Update};
use evoserve_core::updater as core;

/// Whether `path` is a step-effect option the daemon applies itself, rather than one the
/// engines' schedulers read from [`proto::config::Tuning`].
fn is_daemon_step(path: &str) -> bool {
    matches!(
        path,
        "served_model_name"
            | "paused"
            | "asleep"
            | "flush"
            | "adapters"
            | "profiling_config.span_window"
    ) || matches!(
        path.split('.').next(),
        Some("server_config" | "update_config" | "migration_config" | "storage_config")
    )
}

/// The thousandths of new requests `share` (`update_config.share`, a fraction in `[0, 1]`) gives
/// an epoch update's targets, as the updater counts them ([`core::WHOLE`]: every one).
pub(crate) fn share_thousandths(share: f64) -> u32 {
    // The fraction is validated to lie in [0, 1], so the rounded product lies in 0..=WHOLE.
    let whole = f64::from(core::WHOLE);
    (share.clamp(0.0, 1.0) * whole).round() as u32
}

/// Whether `changes` change an option a generation takes.
fn takes_generation(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| change.effect == Effect::Generation)
}

/// Whether `target`'s graphs are captured otherwise than `serving`'s.
fn graphs_move(serving: &EngineConfig, target: &EngineConfig) -> bool {
    serving.graph_options() != target.graph_options()
}

/// The option paths of a generation's modules: the deployment's package and the built-in
/// packages.
const MODULES: [&str; 2] = ["package", "builtins"];

/// Whether moving from `serving` to `target` may be a program ([`Effect::Program`]): the
/// generation-effect options `changes` names are the modules alone ([`MODULES`]), some module
/// differs, the graph options other than the modules (buckets, logprobs, draft count) stay, and
/// so does every kernel source, since another kernel source is another kernel. Whether it is one
/// the engines tell from the modules' device slices: the program update's first replica declines
/// a program that computes otherwise, and the update goes on as a generation's.
fn modules_alone(
    changes: &[proto::reload::Change],
    serving: &EngineConfig,
    target: &EngineConfig,
) -> bool {
    let modules = |config: &EngineConfig| (config.builtins.clone(), config.package.clone());
    let kernels = |config: &EngineConfig| {
        (
            config.builtins.kernels.clone(),
            config
                .package
                .as_ref()
                .map(|package| package.kernels.clone()),
        )
    };
    let graphs = |config: &EngineConfig| {
        let mut options = config.graph_options();
        options.package = None;
        options.builtins = proto::config::Package::default();
        options
    };
    changes
        .iter()
        .filter(|change| change.effect == Effect::Generation)
        .all(|change| MODULES.contains(&change.path.as_str()))
        && modules(serving) != modules(target)
        && kernels(serving) == kernels(target)
        && graphs(serving) == graphs(target)
}

/// The target's program with the modules the first replica's engine built of it, once built.
type Built = Arc<std::sync::Mutex<Option<Program>>>;

/// How long the retention of closed epochs' weights may take: each engine's stop, then each
/// host's retention.
const RETAIN_BOUND: Duration = Duration::from_secs(660);

/// How long a replica's engine may take a program: building the target's modules compiles them.
const PROGRAM_BOUND: Duration = Duration::from_secs(600);

/// Whether `program` asks an engine of a program update's: a replica's serving engine or its
/// parked standby, as opposed to a promoted standby's.
fn of_update(replicas: &[Arc<Replica>], program: &core::Program) -> bool {
    let launch = program.launch();
    replicas.iter().any(|replica| {
        replica
            .client()
            .is_some_and(|client| holds(&client, launch))
            || replica
                .standby_engine()
                .is_some_and(|(_, standby, _)| standby == launch)
    })
}

/// Whether `client`'s world holds the engine of launch generation `launch`.
fn holds(client: &EngineClient, launch: u64) -> bool {
    client.engine() == Some(launch)
        || client
            .processes()
            .iter()
            .any(|process| process.engine == launch)
}

/// Has the engine `program` names take it: the target's program `target`, which the first
/// replica's engine builds into `built`, or the serving one again for a restore; a parked
/// standby installs the target's program the first replica built. Returns how it took it.
async fn take_program(
    replicas: &[Arc<Replica>],
    target: &Program,
    built: &Built,
    program: core::Program,
) -> Ended {
    let launch = program.launch();
    let found = replicas.iter().find_map(|replica| {
        let client = replica.client()?;
        holds(&client, launch).then(|| (Arc::clone(replica), client))
    });
    let Some((replica, client)) = found else {
        let standby = replicas.iter().find_map(|replica| {
            let (_, standby, client) = replica.standby_engine()?;
            (standby == launch).then(|| (Arc::clone(replica), client))
        });
        let Some((replica, client)) = standby else {
            let reason = format!("no replica's engine is launch generation {launch}");
            return Ended::Failed(program, reason);
        };
        let taken = service::lock(built)
            .clone()
            .unwrap_or_else(|| target.clone());
        let ended = take(&client, taken.clone(), program).await;
        replica.standby_took(&client, &taken, matches!(ended, Ended::Swapped(_)));
        return ended;
    };
    let taken = if program.restores() {
        match replica.served() {
            Some(served) => Program::of(&served.engine_config),
            None => {
                let reason = "the replica serves no launch to restore".to_owned();
                return Ended::Failed(program, reason);
            }
        }
    } else if program.builds() {
        target.clone()
    } else {
        service::lock(built)
            .clone()
            .unwrap_or_else(|| target.clone())
    };
    if !program.builds() {
        return take(&client, taken, program).await;
    }
    let (program, applied) = apply_program(&client, program, taken).await;
    match applied {
        Ok(Some(made)) => {
            *service::lock(built) = Some(target.clone().built(made));
            Ended::Swapped(program)
        }
        Ok(None) => Ended::Declined(program),
        Err(reason) => Ended::Failed(program, reason),
    }
}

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
async fn apply_program(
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

/// Has the engines the program update `number` asks programs of take them, the target's being
/// `target`, until the update ends or goes on as a generation's: the replicas' engines while it
/// is in flight, and the parked standbys its commit asks to install the target's program. Each
/// program's end is given to the updater, which decides the update from them; the change's
/// converger follows the update's phases as it follows every update's.
async fn swap_programs(
    updates: Arc<crate::updates::Updater>,
    replicas: Arc<Replicas>,
    number: u64,
    target: Program,
    built: Built,
) {
    let mut phases = updates.watch();
    loop {
        let wanted = updates.program_wanted();
        let serving = replicas.list();
        for program in updates.programs(|program| of_update(&serving, program)) {
            let (serving, updater) = (replicas.list(), Arc::clone(&updates));
            let (target, built) = (target.clone(), Arc::clone(&built));
            tokio::spawn(async move {
                let ended = take_program(&serving, &target, &built, program).await;
                updater.done(ended.input());
            });
        }
        // The form is read before the phase: an update that ends between the two reads is then
        // still taken as the program update it was. One that ended asks nothing more of it, and
        // the programs its commit asked of the standbys were taken above.
        let swaps = updates.swaps_program(number);
        match updates.phase_of(number) {
            Some(Phase::Preparing | Phase::Switching | Phase::Trial) if swaps => {}
            _ => return,
        }
        tokio::select! {
            () = wanted => {}
            changed = phases.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
    }
}

/// Whether `changes` move a step value the schedulers read from their next step's snapshot.
fn tunes(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| change.effect == Effect::Step && !is_daemon_step(&change.path))
}

/// Returns the sorted, deduplicated Storage Server TCP endpoints of the serving hosts that differ
/// from `target_host`, which a target process on `target_host` may read retained weights from.
/// Returns an empty list for an in-place update on the same host.
pub(crate) fn weight_peers_for(
    target_host: &str,
    serving_hosts: &[String],
    endpoints: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut peers: Vec<String> = serving_hosts
        .iter()
        .filter(|host| host.as_str() != target_host)
        .filter_map(|host| endpoints.get(host.as_str()))
        .filter(|tcp| !tcp.is_empty())
        .cloned()
        .collect();
    peers.sort();
    peers.dedup();
    peers
}

/// Returns `{ gpu -> 1 }` for every GPU of `deployment` on a host in `peer_hosts` whose quota
/// usage plus Transfer Server headroom (unheld `transfer_context` plus `transfer_staging`)
/// exceeds its quota `limit`.
///
/// A deployment that started single-node (`peer_hosts = 0`) filled its KV cache with
/// `transfer_staging = 0`; once grown to multi-node, `transfer_staging` adds 512 MiB of headroom,
/// creating a quota deficit until `EngineOp::ReserveStorage` shrinks the serving KV cache tail.
/// Asking for `1` byte on each affected GPU causes `Room::holds` to release the fewest tail KV
/// segments covering `quota_deficit + 1` so remote weight exposures do not fail on
/// `Item::TransferContext` or `Item::Staging`.
pub(crate) fn transfer_deficit_devices(
    reports: &[proto::admin::NodeUsage],
    deployment: &str,
    peer_hosts: &BTreeSet<String>,
) -> BTreeMap<storage::manifest::Gpu, u64> {
    let mut devices = BTreeMap::new();
    for report in reports {
        if !peer_hosts.contains(&report.host) {
            continue;
        }
        for quota in report
            .quotas
            .iter()
            .filter(|q| q.deployment.as_deref() == Some(deployment))
        {
            let Some(limit) = quota.limit else {
                continue;
            };
            let held_context = quota
                .reservations
                .iter()
                .any(|r| r.item == storage::Item::TransferContext);
            let transfer_headroom = (if held_context {
                0
            } else {
                quota.transfer_context
            })
            .saturating_add(quota.transfer_staging);
            if quota.usage().saturating_add(transfer_headroom) > limit {
                devices.insert(quota.gpu, 1);
            }
        }
    }
    devices
}

/// Each of `replicas` as an epoch change sides it ([`Sides::of`]): the launch its engine serves
/// with and the nodes of that engine ([`serving_nodes_of`]).
fn serving_of(replicas: &[Arc<Replica>]) -> Result<Vec<Serving>, UpdateError> {
    replicas
        .iter()
        .map(|replica| {
            let launch = replica.served();
            let nodes = serving_nodes_of(std::slice::from_ref(replica))?;
            Ok(Serving { launch, nodes })
        })
        .collect()
}

/// The serving engines of `replicas`, one node each, each executing the epoch its replica serves.
fn serving_nodes_of(replicas: &[Arc<Replica>]) -> Result<Vec<Node>, UpdateError> {
    let mut nodes: Vec<Node> = Vec::new();
    for replica in replicas {
        let Some(client) = replica.client() else {
            continue;
        };
        let (config, layout, epoch) = replica
            .served()
            .map(|served| {
                let layout = served.engine_config.layout();
                (served.engine_config, layout, served.epoch)
            })
            .ok_or_else(|| {
                UpdateError::Refused("a replica with an engine serves no launch".to_owned())
            })?;
        let ranks = crate::engine::control::world_hosts(&config)
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let first_of = |host: &str| {
            ranks
                .iter()
                .find(|ranks| ranks.host == host)
                .map(|ranks| ranks.first)
                .ok_or_else(|| {
                    UpdateError::Refused(format!(
                        "an engine serves on {host}, where its world places no rank"
                    ))
                })
        };
        let processes = client.processes();
        let mut placed = Vec::with_capacity(processes.len());
        for process in processes {
            placed.push((first_of(&process.host)?, process));
        }
        let head = placed
            .iter()
            .find(|(first, _)| *first == 0)
            .map(|(_, process)| process.engine)
            .ok_or_else(|| {
                UpdateError::Refused("no engine holds its world's first rank".to_owned())
            })?;
        for (rank, process) in placed {
            let scopes = crate::engine::control::host_scopes(&config, &process.host);
            nodes.push(Node::new(
                process.host,
                rank,
                process.engine,
                head,
                scopes,
                layout.clone(),
                epoch,
            ));
        }
    }
    Ok(nodes)
}

/// Keeps an existing replica's assigned devices when an update changes its
/// execution options without requesting a different set of ranks.
fn retain_devices(served: &EngineConfig, target: &mut EngineConfig) {
    for group in &mut target.parallel.worker_groups {
        if let Some(before) = served
            .parallel
            .worker_groups
            .iter()
            .find(|before| before.id == group.id)
            && before.ranks.len() == group.ranks.len()
        {
            group.ranks.clone_from(&before.ranks);
        }
    }
}

/// The engine the hold of an epoch's replica `index` serves while `clients` serve the deployment.
fn routed_client(clients: &[Option<Arc<EngineClient>>], index: usize) -> Option<Arc<EngineClient>> {
    let spread = index.checked_rem(clients.len())?;
    clients
        .get(index)
        .or(clients.get(spread))
        .cloned()
        .flatten()
}

/// Starts the world of a target lost on its way to the trial or on it again behind `holder`, from
/// `args`, in place of `lost`'s, and reports each of `relaunches` (the engines of that world the
/// updater asked to start again) as started at the launch of its place in the new world, or as
/// failed with why. Returns the started world's client, whose loss `holder` watches.
async fn restart_target(
    updater: &crate::updates::Updater,
    holder: &Arc<Replica>,
    control: &Arc<EngineControl>,
    lost: &EngineClient,
    args: proto::config::EngineArgs,
    relaunches: Vec<core::Relaunch>,
) -> Option<Arc<EngineClient>> {
    let stopped = launches(lost);
    let started = match holder.relaunch_target(control, args).await {
        Ok(started) => {
            tokio::spawn(Arc::clone(holder).watch_engine(Arc::downgrade(&started)));
            Ok(started)
        }
        Err(error) => {
            let reason = format!("the lost target did not start again: {error:#}");
            warn!(%reason);
            Err(reason)
        }
    };
    let launched: Result<Vec<u64>, &String> = started.as_ref().map(|started| launches(started));
    for relaunch in relaunches {
        // The world starts again rank for rank, as a previous epoch's does.
        let place = stopped
            .iter()
            .position(|launch| *launch == relaunch.launch());
        let ended = match &launched {
            Ok(launched) => place
                .and_then(|place| launched.get(place).copied())
                .ok_or_else(|| "the started world has no engine in its place".to_owned()),
            Err(reason) => Err((*reason).clone()),
        };
        updater.done(|now_ns| match ended {
            Ok(launch) => relaunch.started(launch, now_ns),
            Err(reason) => relaunch.failed(reason, now_ns),
        });
    }
    started.ok()
}

/// The launch generations of `client`'s world, the scheduler node's first.
fn launches(client: &EngineClient) -> Vec<u64> {
    client
        .processes()
        .into_iter()
        .map(|process| process.engine)
        .collect()
}

impl Leader {
    /// Changes the deployment to `target`, whose package states `stated` and whose checkpoints
    /// resolved to `checkpoints`, as operation `number` of revision `revision`. Every engine the
    /// change launches opens the resolved checkpoints: nothing is resolved again.
    ///
    /// A change that starts an update (`Convergence::Update`) renames the deployment to the
    /// target's served name once that update commits; one that converges in place renames it at
    /// once.
    pub(crate) async fn apply(
        &self,
        target: Config,
        stated: Stated,
        checkpoints: &Checkpoints,
        force: bool,
        number: u64,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let name = crate::config::served_model_name(&target).to_owned();
        let applied =
            Box::pin(self.apply_change(target, stated, checkpoints, force, number, revision)).await;
        if matches!(applied, Ok(Convergence::Update(_))) && *self.served_model_name() != *name {
            self.rename_after(number, &name);
        }
        applied
    }

    /// [`Self::apply`] but for the rename of a change an update carries.
    async fn apply_change(
        &self,
        target: Config,
        stated: Stated,
        checkpoints: &Checkpoints,
        force: bool,
        number: u64,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        // A change waits for a committed update still in flight to end, and is refused while one
        // that has not committed is.
        self.updates.committed_ended().await?;
        let _replacing = self
            .replicas
            .try_lock_replacing()
            .map_err(|_| UpdateError::InProgress)?;
        let replicas = self.replicas();
        if self.updates.in_flight().is_some() {
            return Err(UpdateError::InProgress);
        }
        let current = replicas[0].config();
        let changes = proto::reload::changes(Some(&current), &target);
        if replicas.iter().any(|replica| replica.client().is_none()) {
            if Effects::of(&changes).daemon {
                let mut next = current;
                next.take(&target, Effect::Daemon);
                return Ok(Convergence::Daemon {
                    config: Box::new(next),
                });
            }
            if Box::pin(self.recover_closed_replicas(
                &replicas,
                &current,
                (&target, &stated, checkpoints),
                number,
                revision,
            ))
            .await?
            {
                return Ok(Convergence::InPlace);
            }
        }
        let named = crate::epoch::change(&deployment(&current)?, &deployment(&target)?);
        if named == Change::Host {
            return self
                .apply_in_place(target, stated, checkpoints, revision)
                .await;
        }
        // The target as its engines open it: with the directory its drafter resolved to, which
        // a generation's graph options name and the epoch's record keeps.
        let mut next = deployment(&target)?;
        checkpoints.resolve_drafter(&mut next.engine);
        let Some((serving, record)) = self.epochs.serving() else {
            return self
                .apply_in_place(target, stated, checkpoints, revision)
                .await;
        };
        let form = if named == Change::Epoch || record.config.executable != next.engine.executable {
            Effect::Epoch
        } else if takes_generation(&changes) || graphs_move(&record.config, &next.engine) {
            Effect::Generation
        } else {
            return Box::pin(self.apply_in_place(target, stated, checkpoints, revision)).await;
        };
        if !force && let Some(mark) = self.updates.unavailable(&next) {
            return Err(UpdateError::Refused(format!(
                "the configuration was rolled back from epoch {} ({}); apply it again with force",
                mark.epoch, mark.reason
            )));
        }
        let options = target.update_config.clone();
        if form == Effect::Epoch {
            // A serving engine's operations thread runs its cache operations one after another,
            // and one may take seconds (a `Grow` that creates the segments a rollback or a commit
            // gave back): the room this update's targets ask for is made behind it, in its turn.
            // How long an operation waits says nothing about the engine's life, which its process
            // states: a lost engine is replaced once its end is proven (`Replica::watch_engine`).
            if current.flush != target.flush {
                for replica in self.replicas() {
                    if let Some(client) = replica.client() {
                        replica.flush_cache(&client);
                    }
                }
            }
            Box::pin(self.epoch_update(
                number,
                (&target, checkpoints),
                next,
                serving,
                &options,
                revision,
            ))
            .await
        } else {
            let mut lighter = target.clone();
            lighter.take(&current, Effect::Generation);
            if let applied @ Convergence::Daemon { .. } =
                Box::pin(self.apply_in_place(lighter, stated, checkpoints, revision)).await?
            {
                return Ok(applied);
            }
            let program = modules_alone(&changes, &record.config, &next.engine);
            // A generation switches every request of an engine at once: no part of the new
            // requests stays on the previous generation, so a part share cannot be served.
            if !program && share_thousandths(options.share) != core::WHOLE {
                return Err(UpdateError::Refused(format!(
                    "`update_config.share` of {} applies to an epoch update; a generation's \
                     update moves every request at once",
                    options.share
                )));
            }
            self.generation_update(number, next, serving, &options, revision, program)
                .await
        }
    }

    /// Whether the serving epoch's engines run another build than this daemon's image starts
    /// with its sysroot.
    pub(crate) fn runs_other_build(&self) -> bool {
        self.epochs
            .serving()
            .is_some_and(|(_, record)| record.config.executable != compile::sysroot::engine_build())
    }

    /// The per-replica path of a change that starts no update.
    async fn apply_in_place(
        &self,
        target: Config,
        stated: Stated,
        checkpoints: &Checkpoints,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let current = self.replicas()[0].config();
        let mut changed = false;
        for replica in self.replicas() {
            match Box::pin(replica.apply(target.clone(), stated.clone(), checkpoints, revision))
                .await?
            {
                applied @ (Convergence::Daemon { .. } | Convergence::Update(_)) => {
                    return Ok(applied);
                }
                Convergence::InPlace => changed = true,
                Convergence::Unchanged => {}
            }
        }
        if target.update_config != current.update_config {
            self.replicas
                .retain_observer_span(observe_span(&target.update_config));
        }
        let target_name = crate::config::served_model_name(&target);
        if target_name != crate::config::served_model_name(&current) {
            self.rename(target_name);
        }
        if target.adapters != current.adapters {
            self.hold_adapters(&target.adapters).await?;
        }
        Ok(if changed {
            Convergence::InPlace
        } else {
            Convergence::Unchanged
        })
    }

    /// Recovers the replicas whose engines are gone onto `target` as update `number`, in its
    /// recovery form ([`core::UpdateForm::Recovery`]): the updater asks for each replica's engine
    /// to start directly at a new epoch, which the leader does and reports, and records and
    /// publishes the epoch from each start's end. A deployment whose engine exited recovers this
    /// way instead of deadlocking on `NoEngine`.
    ///
    /// Returns `Ok(true)` when every replica was closed and now serves `target`; `Ok(false)` when
    /// no replica was closed, or the replicas that were now serve `target` beside the others.
    ///
    /// # Errors
    ///
    /// Fails when the recovery cannot be planned, and when a replica's engine did not start: the
    /// replicas that started serve the recovery's epoch, and the others serve nothing.
    async fn recover_closed_replicas(
        &self,
        replicas: &[Arc<Replica>],
        current: &Config,
        (target, stated, checkpoints): (&Config, &Stated, &Checkpoints),
        number: u64,
        revision: u64,
    ) -> Result<bool, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let control = replicas[0].control().ok_or(UpdateError::NoEngine)?;
        let engine_config =
            prepare_engine(target, stated, checkpoints, installed_media).map_err(refused)?;
        let hosts = epoch_hosts(&engine_config).map_err(refused)?;

        // Release private KV/state caches of epochs that no live replica serves anymore while
        // retaining their shared weights on the GPUs, so the recovering epoch starts with full
        // device quota without asking an absent epoch update for room or reloading weights.
        // Also inspect Storage Server quotas so epochs retained across a prior daemon exec or
        // failed recovery are included.
        let mut live_epochs = std::collections::BTreeSet::new();
        let mut dead_epochs = std::collections::BTreeSet::new();
        for replica in replicas {
            if let Some(served) = replica.served() {
                if replica.client().is_some() {
                    live_epochs.insert(served.epoch);
                } else {
                    dead_epochs.insert(served.epoch);
                }
            }
        }
        for &epoch in self.epochs.records().keys() {
            if !live_epochs.contains(&epoch) {
                dead_epochs.insert(epoch);
            }
        }
        {
            let querying = Arc::clone(&control);
            if let Ok(Ok(crate::engine::control::NodeReply::StorageReports(reports))) =
                tokio::task::spawn_blocking(move || querying.node_op(NodeOp::StorageReports)).await
            {
                for report in reports {
                    for quota in report.quotas {
                        for reservation in quota.reservations {
                            for epoch in reservation.epochs {
                                if !live_epochs.contains(&epoch) {
                                    dead_epochs.insert(epoch);
                                }
                            }
                        }
                    }
                }
            }
        }
        for epoch in &live_epochs {
            dead_epochs.remove(epoch);
        }
        let max_known_epoch = self
            .epochs
            .records()
            .keys()
            .chain(live_epochs.iter())
            .chain(dead_epochs.iter())
            .copied()
            .max()
            .unwrap_or(0);
        let target_epoch = max_known_epoch + 1;
        let launches = epoch_launches(&engine_config, target_epoch, revision).map_err(refused)?;
        if launches.len() != replicas.len() {
            return Err(UpdateError::Refused(format!(
                "cannot recover {} closed replica(s) into {} target replica(s)",
                replicas.len(),
                launches.len()
            )));
        }
        let explicit_devices = target.worker_groups.is_some()
            || (stated.contains("device_config.device")
                && target.device_config.device != proto::config::DeviceKind::Cuda)
            || !target.device_config.devices.is_empty();
        // The closed epochs whose storage the recovery's starts may take room from: those whose
        // engines the retention proved ended, or why there are none.
        let mut retired: Result<Vec<u64>, String> =
            Err("no closed epoch's engines were proven ended".to_owned());
        if !dead_epochs.is_empty() {
            // The updater keeps the weights of the epochs no replica serves only once every
            // engine of theirs is proven ended, its own records of the deployment's launches
            // naming them (the process table drops an ended process's row); an epoch of no engine
            // known there is left as it is, since nothing proves its engines ended.
            let crate::supervision::processes::ClosedEngines {
                engines,
                ended,
                epochs,
            } = self.updates.closed_engines(&dead_epochs);
            if !epochs.is_empty() {
                let retained = self
                    .updates
                    .retain(engines, ended, epochs.clone(), hosts.clone());
                retired = match tokio::time::timeout(RETAIN_BOUND, retained).await {
                    Ok(Ok(Ok(()))) => Ok(epochs),
                    Ok(Ok(Err(reason))) => {
                        warn!(
                            "the weights of closed epochs are not kept before recovery: {reason}"
                        );
                        Err(format!(
                            "the closed epochs' weights were not kept ({reason})"
                        ))
                    }
                    Ok(Err(_)) | Err(_) => {
                        warn!(
                            "the retention of closed epochs' weights did not end before recovery"
                        );
                        Err("the retention of the closed epochs did not end".to_owned())
                    }
                };
            }
        }

        // Each closed replica with the arguments its engine starts from at the recovery's epoch.
        let mut starts = BTreeMap::new();
        for (replica, mut args) in replicas.iter().zip(launches) {
            // A replica's own loss handling ([`Replica::watch_engine`]) relaunches it under its
            // replacement lock; holding that lock here keeps the two from starting two engines
            // on the replica's devices, and a replica it already relaunched is skipped.
            let _replacing = replica.lock_replacing().await;
            if replica.client().is_some() {
                continue;
            }
            if !explicit_devices
                && target.tensor_parallel_size == current.tensor_parallel_size
                && target.data_parallel_size == current.data_parallel_size
                && target.device_config.worker_hosts == current.device_config.worker_hosts
                && let Some(served) = replica.served()
                && args.engine_config.parallel.engine_host
                    == served.engine_config.parallel.engine_host
            {
                retain_devices(&served.engine_config, &mut args.engine_config);
            }
            let ordinal = u64::try_from(replica.ordinal()).unwrap_or(u64::MAX);
            starts.insert(ordinal, (Arc::clone(replica), args));
        }
        if starts.is_empty() {
            return Ok(false);
        }
        let closed = starts.len();
        let next = deployment(target)?;
        let recovery = Recovery {
            epoch: target_epoch,
            record: crate::epoch::EpochRecord {
                config: next.engine.clone(),
                previous: None,
                status: proto::admin::EpochState::Preparing,
                generation: None,
            },
            replicas: starts
                .iter()
                .map(|(ordinal, (_, args))| (*ordinal, args.host.clone()))
                .collect(),
            hosts,
        };
        // Each host's scopes of the recovery's engines, which a retirement there keeps.
        let mut scopes: BTreeMap<String, Vec<proto::process::Scope>> = BTreeMap::new();
        for (_, args) in starts.values() {
            for host in &recovery.hosts {
                let held = scopes.entry(host.clone()).or_default();
                for scope in crate::engine::control::host_scopes(&args.engine_config, host) {
                    if !held.contains(&scope) {
                        held.push(scope);
                    }
                }
            }
        }
        let serving = self.epochs.serving().map_or(0, |(epoch, _)| epoch.number());
        let group = crate::engine::control::ENGINE_GROUP.to_owned();
        // The starts' asks for room are made from the closed epochs' storage while the recovery
        // starts its replicas ([`Self::make_room`]), and from nothing once it ended.
        let _making =
            self.recovery_room
                .begin(RecoveryRoom::new(number, target_epoch, retired, scopes));
        self.updates
            .apply(Update::recovery(number, next, serving, group, recovery))?;
        let report = Box::pin(self.restart_replicas(number, target, starts)).await?;
        if report.phase != Phase::Committed {
            let reason = report.failure.map_or_else(
                || "the recovery did not commit".to_owned(),
                |failure| failure.reason,
            );
            return Err(UpdateError::Failed(anyhow::anyhow!(reason)));
        }
        if let Some(failure) = report.failure {
            // The replicas that started serve the recovery's epoch; the others serve nothing,
            // and the change did not converge.
            return Err(UpdateError::Failed(anyhow::anyhow!(failure.reason)));
        }
        info!(
            epoch = target_epoch,
            recovered = closed,
            "recovered closed replica(s) via live update"
        );
        if closed == replicas.len() {
            if target.update_config != current.update_config {
                self.replicas
                    .retain_observer_span(observe_span(&target.update_config));
            }
            let target_name = crate::config::served_model_name(target);
            if target_name != crate::config::served_model_name(current) {
                self.rename(target_name);
            }
            if target.adapters != current.adapters {
                self.hold_adapters(&target.adapters).await?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Starts the replicas' engines the recovery `number` asks for, each from its arguments in
    /// `starts` onto `target`, until the recovery ends, and returns its report: each start's end
    /// is given to the updater, which decides the recovery from them.
    async fn restart_replicas(
        &self,
        number: u64,
        target: &Config,
        mut starts: BTreeMap<u64, (Arc<Replica>, proto::config::EngineArgs)>,
    ) -> Result<proto::admin::UpdateReport, UpdateError> {
        let mut phases = self.updates.watch();
        loop {
            let wanted = self.updates.restart_wanted();
            for restart in self.updates.restarts() {
                let updater = Arc::clone(&self.updates);
                let Some((replica, args)) = starts.remove(&restart.replica()) else {
                    let reason = format!(
                        "replica {} has no launch the recovery planned",
                        restart.replica()
                    );
                    updater.done(|now_ns| restart.failed(reason, now_ns));
                    continue;
                };
                let target = target.clone();
                tokio::spawn(async move {
                    match replica.recover_with(target, args).await {
                        Ok(client) => match client.engine() {
                            Some(launch) => updater.restarted(restart, launch, client.interface()),
                            None => updater.done(|now_ns| {
                                let reason = "the engine started names no launch generation";
                                restart.failed(reason.to_owned(), now_ns)
                            }),
                        },
                        Err(error) => {
                            let reason = format!("{error:#}");
                            updater.done(|now_ns| restart.failed(reason, now_ns));
                        }
                    }
                });
            }
            match self.updates.phase_of(number) {
                Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
                Some(Phase::Committed | Phase::RolledBack | Phase::Abandoned) | None => {
                    return self
                        .updates
                        .status()
                        .filter(|report| report.update == number)
                        .ok_or_else(|| {
                            UpdateError::Failed(anyhow::anyhow!(
                                "the updater keeps no report of the recovery"
                            ))
                        });
                }
            }
            tokio::select! {
                () = wanted => {}
                changed = phases.changed() => {
                    if changed.is_err() {
                        return Err(UpdateError::Failed(anyhow::anyhow!(
                            "the updater ended before the recovery did"
                        )));
                    }
                }
            }
        }
    }

    /// Starts an update in its generation form, or in its program form when `program`: the
    /// replicas' engines first try to take the target's modules as a program at their next step
    /// ([`core::UpdateForm::Program`]), and the update decides each step from their ends.
    async fn generation_update(
        &self,
        number: u64,
        next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
        program: bool,
    ) -> Result<Convergence, UpdateError> {
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::NoEngine);
        }
        let group = crate::engine::control::ENGINE_GROUP.to_owned();
        let update = if program {
            // The parked standbys install the program once the update committed, as the
            // replicas' engines took it.
            let standbys = self
                .replicas()
                .iter()
                .filter_map(|replica| {
                    replica
                        .standby_engine()
                        .map(|(host, launch, _)| (host, launch))
                })
                .collect();
            Update::program(
                number,
                next.clone(),
                serving,
                group,
                nodes,
                standbys,
                options.trial,
            )
        } else {
            Update::generation(
                number,
                next.clone(),
                Arc::clone(&self.epochs),
                serving,
                group,
                nodes,
                options.trial,
            )
        };
        let report = self.updates.apply(update)?;
        self.replicas.retain_observer_span(observe_span(options));
        // The target's program with the modules the first replica's engine built of it, once it
        // built them: what every other replica, and every parked standby, installs.
        let built: Built = Arc::default();
        for replica in self.replicas() {
            let (follower, updater) = (Arc::clone(&replica), Arc::clone(&self.updates));
            let (target, kept) = (next.clone(), options.clone());
            let built = Arc::clone(&built);
            tokio::spawn(async move {
                follower
                    .follow_generation(&updater, number, &kept, target, revision, built)
                    .await;
            });
        }
        if program {
            tokio::spawn(swap_programs(
                Arc::clone(&self.updates),
                Arc::clone(&self.replicas),
                number,
                Program::of(&next.engine),
                built,
            ));
        }
        Ok(Convergence::Update(Box::new(report)))
    }

    /// The serving engines, one node each.
    fn serving_nodes(&self) -> Result<Vec<Node>, UpdateError> {
        serving_nodes_of(&self.replicas())
    }

    /// Starts an update in its epoch form.
    #[allow(clippy::too_many_arguments)]
    async fn epoch_update(
        &self,
        number: u64,
        (target, checkpoints): (&Config, &Checkpoints),
        next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let replicas = self.replicas();
        let control = replicas[0].control().ok_or(UpdateError::NoEngine)?;
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no engine serving epoch {} has a launch generation: this daemon neither \
                 started nor adopted one",
                serving.number()
            )));
        }
        let target_epoch = self
            .epochs
            .records()
            .keys()
            .copied()
            .max()
            .unwrap_or(serving.number())
            + 1;

        let engine = prepare_engine(
            target,
            &Stated::from_paths(Vec::new()),
            checkpoints,
            installed_media,
        )
        .map_err(refused)?;
        let served = replicas[0].served();
        let processes_otherwise = served
            .as_ref()
            .is_some_and(|served| served.engine_config.model.model != engine.model.model);

        let launches = epoch_launches(&engine, target_epoch, revision).map_err(refused)?;
        let found = serving_of(&replicas)?;
        let target_count = launches.len();
        let Sides {
            moved,
            draining: nodes,
            bystanders,
            targets: starting,
        } = Sides::of(found, launches);
        let predecessors: Vec<u64> = starting
            .iter()
            .map(|(index, _)| {
                replicas
                    .get(*index)
                    .and_then(|replica| replica.served().map(|s| s.epoch))
                    .unwrap_or(serving.number())
            })
            .collect();
        let launches: Vec<_> = starting.into_iter().map(|(_, args)| args).collect();
        if moved.len() < replicas.len() {
            info!(
                moved = ?moved,
                replicas = replicas.len(),
                "the epoch change moves the replicas it touches, and the others serve on"
            );
        } else if target_count != replicas.len() {
            info!(
                serving = replicas.len(),
                target = target_count,
                "the target has another number of replicas: the epoch change moves every replica"
            );
        }
        let configs: Vec<_> = launches
            .iter()
            .map(|args| args.engine_config.clone())
            .collect();
        let serving_hosts: Vec<String> = nodes
            .iter()
            .chain(bystanders.iter())
            .map(|node| node.host.clone())
            .collect();
        let mut worlds = Vec::with_capacity(launches.len());
        let mut crosses_hosts = false;
        for args in launches {
            let hosts =
                crate::engine::control::world_hosts(&args.engine_config).map_err(refused)?;
            if hosts.iter().any(|target_host| {
                serving_hosts
                    .iter()
                    .any(|serving_host| serving_host != &target_host.host)
            }) {
                crosses_hosts = true;
            }
            let numbers: Vec<u64> = hosts.iter().map(|_| control.launch_number()).collect();
            worlds.push((args, hosts, numbers));
        }
        let storage_endpoints = if crosses_hosts {
            let query = Arc::clone(&control);
            match tokio::task::spawn_blocking(move || query.storage_endpoints()).await {
                Ok(Ok(endpoints)) => endpoints,
                Ok(Err(error)) => {
                    warn!(
                        error = format!("{error:#}"),
                        "could not read nodes' Storage Server TCP endpoints for cross-host weight peers"
                    );
                    BTreeMap::new()
                }
                Err(error) => {
                    warn!(
                        %error,
                        "Storage Server endpoint query panicked while preparing cross-host epoch"
                    );
                    BTreeMap::new()
                }
            }
        } else {
            BTreeMap::new()
        };
        let target_layouts: Vec<_> = configs.iter().map(EngineConfig::layout).collect();
        let mut launches = Vec::new();
        let mut targets = Vec::with_capacity(worlds.len());
        let mut weight_peer_hosts = BTreeSet::new();
        for ((args, _, numbers), predecessor) in worlds.into_iter().zip(&predecessors) {
            let mut parked = args.clone();
            parked.predecessor = Some(proto::request::wire::Predecessor {
                epoch: *predecessor,
            });
            let (placing, numbering) = (Arc::clone(&control), numbers.clone());
            let mut world =
                tokio::task::spawn_blocking(move || placing.target_world(&parked, &numbering))
                    .await
                    .map_err(|error| UpdateError::Failed(anyhow::anyhow!("{error}")))?
                    .map_err(UpdateError::Failed)?;
            for (launch, _) in &mut world {
                launch.weight_peers =
                    weight_peers_for(&launch.host, &serving_hosts, &storage_endpoints);
                if !launch.weight_peers.is_empty() {
                    for serving_host in &serving_hosts {
                        if serving_host != &launch.host
                            && storage_endpoints
                                .get(serving_host.as_str())
                                .is_some_and(|tcp| !tcp.is_empty())
                        {
                            weight_peer_hosts.insert(serving_host.clone());
                        }
                    }
                    info!(
                        host = %launch.host,
                        epoch = target_epoch,
                        weight_peers = ?launch.weight_peers,
                        "target epoch will read retained weights from peer Storage Servers"
                    );
                }
            }
            let processes = world
                .iter()
                .map(|(launch, _)| (launch.host.clone(), launch.engine))
                .collect();
            launches.extend(world);
            targets.push((args, processes));
        }

        #[expect(
            clippy::expect_used,
            reason = "an `EpochId`'s record exists: no record is ever removed"
        )]
        let serving_record = self
            .epochs
            .get(serving.number())
            .expect("a recorded epoch's record is never removed");
        let mut record = serving_record;
        record.config = next.engine.clone();
        record.previous = None;
        record.generation = None;

        // If the target raises `mem_fraction_static` above a moved serving replica's current limit,
        // raise the serving replica's quota limit first so the Storage Server's S1 min-across-epochs
        // limit does not trap the starting target epoch under the predecessor's lower fraction.
        let mut raised_fractions = Vec::new();
        for &index in &moved {
            let Some(replica) = replicas.get(index) else {
                continue;
            };
            let (Some(client), Some(served)) = (replica.client(), replica.served()) else {
                continue;
            };
            let prev_dep = served.engine_config.mem_fraction_static;
            let prev_groups: BTreeMap<String, f64> = served
                .engine_config
                .parallel
                .worker_groups
                .iter()
                .filter_map(|group| Some((group.id.0.clone(), group.mem_fraction_static?)))
                .collect();
            let raised_dep = prev_dep.max(engine.mem_fraction_static);
            let mut raised_groups = prev_groups.clone();
            let mut any_raised = raised_dep > prev_dep;
            for (group_id, frac) in &mut raised_groups {
                let target_group_frac = engine
                    .parallel
                    .worker_groups
                    .iter()
                    .find(|g| g.id.0 == *group_id)
                    .and_then(|g| g.mem_fraction_static)
                    .unwrap_or(engine.mem_fraction_static);
                if target_group_frac > *frac {
                    *frac = target_group_frac;
                    any_raised = true;
                }
            }
            if any_raised {
                client
                    .operate(EngineOp::LowerFractions {
                        deployment: raised_dep,
                        groups: raised_groups,
                    })
                    .await
                    .map_err(|error| {
                        UpdateError::Failed(anyhow::anyhow!(
                            "raising the serving replica's GPU fraction limit before epoch start: {error}"
                        ))
                    })?;
                info!(
                    replica = replica.ordinal(),
                    previous = prev_dep,
                    raised = raised_dep,
                    "raised serving replica GPU quota fraction ahead of epoch update"
                );
                raised_fractions.push((index, prev_dep, prev_groups));
            }
        }

        // Before launching cross-host targets that will pull weights from serving hosts' Storage
        // Servers, clear any transfer-headroom quota deficit on those serving hosts (for example,
        // a server that started single-node with `transfer_staging = 0` and grew to multi-node).
        if !weight_peer_hosts.is_empty() {
            let query = Arc::clone(&control);
            match tokio::task::spawn_blocking(move || query.node_op(NodeOp::StorageReports)).await {
                Ok(Ok(crate::engine::control::NodeReply::StorageReports(reports))) => {
                    let deficit_devices = transfer_deficit_devices(
                        &reports,
                        control.deployment(),
                        &weight_peer_hosts,
                    );
                    if !deficit_devices.is_empty() {
                        info!(
                            hosts = ?weight_peer_hosts,
                            gpus = deficit_devices.len(),
                            "clearing transfer headroom quota deficit on serving GPUs before \
                             cross-host weight transfer"
                        );
                        self.reserve_storage_on_serving(deficit_devices)
                            .await
                            .map_err(|reason| {
                                UpdateError::Failed(anyhow::anyhow!(
                                    "making transfer headroom on serving hosts before cross-host \
                                     epoch: {reason}"
                                ))
                            })?;
                    }
                }
                Ok(Ok(_)) => {
                    warn!(
                        "StorageReports returned an unexpected reply while checking transfer \
                         headroom"
                    );
                }
                Ok(Err(error)) => {
                    warn!(
                        error = format!("{error:#}"),
                        "could not read StorageReports while checking transfer headroom"
                    );
                }
                Err(error) => {
                    warn!(
                        %error,
                        "StorageReports task panicked while checking transfer headroom"
                    );
                }
            }
        }

        // What a target lost once the switch began makes of the update is the serving engine's
        // controllers' statement (`Controller::target_lost`), read now: at the loss no package
        // code can run, the target's engine being gone and the previous epoch possibly stopped.
        let relaunch = match moved
            .iter()
            .find_map(|index| replicas.get(*index).and_then(|replica| replica.client()))
        {
            Some(client) => match client.operate(EngineOp::ReadTargetLost).await {
                Ok(EngineReply::TargetLostStated(stated)) => {
                    stated == proto::request::wire::TargetLost::Relaunch
                }
                Ok(other) => {
                    warn!(
                        ?other,
                        "the controllers answered what a lost target makes otherwise"
                    );
                    false
                }
                Err(error) => {
                    warn!(
                        %error,
                        "the controllers did not state what a lost target makes of the update: \
                         a lost target rolls it back"
                    );
                    false
                }
            },
            None => false,
        };

        let update = Update::epoch(
            number,
            next.clone(),
            Arc::clone(&self.epochs),
            serving,
            crate::engine::control::ENGINE_GROUP.to_owned(),
            nodes,
            EpochSwitch {
                epoch: target_epoch,
                record,
                launches,
                keeps: options.previous_epoch,
                recompute: options.in_flight == InFlight::Recompute,
                drain: Duration::from_secs_f64(options.drain_s),
                complete: processes_otherwise,
                share: share_thousandths(options.share),
                relaunch,
                target_layouts,
                bystanders,
            },
            options.trial,
        );
        let report = match self.updates.apply(update) {
            Ok(report) => report,
            Err(error) => {
                for (index, prev_dep, prev_groups) in raised_fractions {
                    if let Some(client) = replicas.get(index).and_then(|r| r.client()) {
                        let _ = client
                            .operate(EngineOp::LowerFractions {
                                deployment: prev_dep,
                                groups: prev_groups,
                            })
                            .await;
                    }
                }
                return Err(error);
            }
        };
        let epoch_target = EpochTarget {
            control: Arc::clone(&control),
            targets,
            moved,
            config: Box::new(target.clone()),
            epoch: target_epoch,
            keep: options.in_flight == InFlight::Keep,
            raised_fractions,
        };
        let (registry, first, updater, kept) = (
            Arc::clone(&self.replicas),
            Arc::clone(&replicas[0]),
            Arc::clone(&self.updates),
            options.clone(),
        );
        self.replicas.retain_observer_span(observe_span(options));
        tokio::spawn(async move {
            Box::pin(registry.follow_epoch(&first, &updater, number, &kept, epoch_target)).await;
        });
        Ok(Convergence::Update(Box::new(report)))
    }

    /// Takes at a start what of `config` the daemon executes itself rather than the engines'
    /// launch.
    pub(crate) async fn take_start(&self, config: &Config) -> Result<(), UpdateError> {
        for replica in self.replicas() {
            if config.paused {
                replica.pause();
            }
        }
        if !config.adapters.is_empty() {
            self.hold_adapters(&config.adapters).await?;
        }
        if config.asleep {
            for replica in self.replicas() {
                let client = replica.client().ok_or(UpdateError::NoEngine)?;
                replica.sleep(&client).await?;
            }
        }
        Ok(())
    }

    /// Spawns the background task that makes room in serving engines' KV caches whenever an
    /// epoch update's target requests GPU quota room, until `stop` is cancelled.
    ///
    /// Asks for disjoint GPUs run concurrently so multi-host and multi-replica reshapes reclaim
    /// KV cache segments in parallel, while asks that touch the same GPU serialize on per-GPU
    /// locks acquired in sorted UUID order to prevent deadlock.
    pub(crate) fn spawn_room_maker(self: &Arc<Self>, stop: &tokio_util::sync::CancellationToken) {
        let Some(mut asks) = self.updates.room_asks() else {
            return;
        };
        let weak = Arc::downgrade(self);
        let stop = stop.clone();
        let gpu_locks: Arc<
            std::sync::Mutex<BTreeMap<storage::manifest::Gpu, Arc<tokio::sync::Mutex<()>>>>,
        > = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
        tokio::spawn(async move {
            loop {
                let wanted = tokio::select! {
                    () = stop.cancelled() => return,
                    wanted = asks.recv() => match wanted {
                        Some(wanted) => wanted,
                        None => return,
                    },
                };
                let Some(leader) = weak.upgrade() else {
                    return;
                };
                let gpu_locks = Arc::clone(&gpu_locks);
                let stop = stop.clone();
                tokio::spawn(async move {
                    // Serialize only asks that overlap on a GPU; acquire per-GPU locks in
                    // sorted UUID order so multi-GPU asks cannot deadlock.
                    let mut gpus: Vec<storage::manifest::Gpu> =
                        wanted.devices().iter().map(|&(gpu, _)| gpu).collect();
                    gpus.sort_unstable();
                    gpus.dedup();
                    let locks: Vec<Arc<tokio::sync::Mutex<()>>> = {
                        let mut table = service::lock(&gpu_locks);
                        gpus.into_iter()
                            .map(|gpu| {
                                Arc::clone(
                                    table
                                        .entry(gpu)
                                        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
                                )
                            })
                            .collect()
                    };
                    let mut guards = Vec::with_capacity(locks.len());
                    for lock in locks {
                        let guard = tokio::select! {
                            () = stop.cancelled() => return,
                            guard = lock.lock_owned() => guard,
                        };
                        guards.push(guard);
                    }

                    let made = tokio::select! {
                        () = stop.cancelled() => return,
                        made = leader.make_room(&wanted) => made,
                    };
                    drop(guards);

                    match &made {
                        Ok(()) => info!(
                            update = wanted.update(),
                            host = %wanted.host(),
                            launch = wanted.launch(),
                            "the serving engines made the room the target asked for"
                        ),
                        Err(reason) => warn!(
                            update = wanted.update(),
                            host = %wanted.host(),
                            launch = wanted.launch(),
                            %reason,
                            "the serving engines could not make the room the target asked for"
                        ),
                    }
                    let devices = wanted
                        .devices()
                        .iter()
                        .map(|(gpu, bytes)| {
                            format!("{bytes} bytes on {}", storage::protocol::gpu_name(gpu))
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    leader.updates.done(|now_ns| match made {
                        Ok(()) => wanted.made(now_ns),
                        Err(reason) => wanted.refused(format!("{reason} ({devices})"), now_ns),
                    });
                });
            }
        });
    }

    /// Makes the room `wanted` asks for. A recovery's start, which no serving epoch stands
    /// beside, takes it from the storage of the closed epochs the recovery retained
    /// ([`RecoveryRoom::make`]); an epoch update's target has every serving engine give back the
    /// tail of its KV cache until each GPU `wanted` names holds the stated bytes beside
    /// everything its quota reserves.
    async fn make_room(&self, wanted: &core::Room) -> Result<(), String> {
        if let Some(recovery) = self.recovery_room.of(wanted.update()) {
            let control = self
                .replicas()
                .first()
                .and_then(|replica| replica.control())
                .ok_or_else(|| "this leader starts no engine of its own".to_owned())?;
            return recovery.make(control, wanted.host()).await;
        }
        let devices: BTreeMap<storage::manifest::Gpu, u64> =
            wanted.devices().iter().copied().collect();
        self.reserve_storage_on_serving(devices).await
    }

    /// Fans out `EngineOp::ReserveStorage(devices)` across every distinct serving engine client.
    async fn reserve_storage_on_serving(
        &self,
        devices: BTreeMap<storage::manifest::Gpu, u64>,
    ) -> Result<(), String> {
        let mut clients: Vec<Arc<EngineClient>> = Vec::new();
        for replica in self.replicas() {
            if let Some(client) = replica.client()
                && !clients.iter().any(|held| Arc::ptr_eq(held, &client))
            {
                clients.push(client);
            }
        }
        if clients.is_empty() {
            return Err("no serving engine holds a KV cache to give room from".to_owned());
        }

        // Fan out across all serving engines concurrently so independent replicas on distinct
        // GPUs shrink their KV cache tails in parallel rather than sequentially.
        futures::future::try_join_all(clients.into_iter().map(|client| {
            let devices = devices.clone();
            async move { client.operate(EngineOp::ReserveStorage(devices)).await }
        }))
        .await?;
        Ok(())
    }
}

/// The recovery in flight whose starts ask for room, if any ([`Leader::make_room`]).
#[derive(Default)]
pub(crate) struct RecoveryRooms(std::sync::Mutex<Option<Arc<RecoveryRoom>>>);

impl RecoveryRooms {
    /// Makes `room` the recovery whose starts' asks are answered, until the returned guard drops.
    fn begin(&self, room: RecoveryRoom) -> RecoveryRoomGuard<'_> {
        *service::lock(&self.0) = Some(Arc::new(room));
        RecoveryRoomGuard(self)
    }

    /// The recovery of update `update`, while it starts its replicas.
    fn of(&self, update: u64) -> Option<Arc<RecoveryRoom>> {
        service::lock(&self.0)
            .as_ref()
            .filter(|room| room.update == update)
            .cloned()
    }
}

/// Ends the recovery's answers to asks for room as the recovery ends.
struct RecoveryRoomGuard<'a>(&'a RecoveryRooms);

impl Drop for RecoveryRoomGuard<'_> {
    fn drop(&mut self) {
        *service::lock(&self.0.0) = None;
    }
}

/// Where a recovery's starts take room from: the storage the closed epochs it recovers from
/// hold on each host. Their engines were proven ended and no replica serves them, so the first
/// ask on a host retires them there, all at once, by a claim of the recovery's epoch that keeps
/// the recovery's own scopes on the host; the weights a recovered engine already maps stay, as
/// its epoch retains them too. Every ask on a host is answered by that one retirement.
pub(crate) struct RecoveryRoom {
    /// The recovery's update number.
    update: u64,
    /// The epoch the recovery starts its replicas at.
    epoch: u64,
    /// The closed epochs to retire, or why none may be.
    retire: Result<Vec<u64>, String>,
    /// Each host's scopes of the recovery's engines.
    scopes: BTreeMap<String, Vec<proto::process::Scope>>,
    /// Each host's retirement, once its first ask began it.
    retired: std::sync::Mutex<BTreeMap<String, Arc<Retirement>>>,
}

/// One host's retirement of the closed epochs: its end, once it ended, which every ask on the
/// host is answered by.
type Retirement = tokio::sync::OnceCell<Result<(), String>>;

impl RecoveryRoom {
    fn new(
        update: u64,
        epoch: u64,
        retire: Result<Vec<u64>, String>,
        scopes: BTreeMap<String, Vec<proto::process::Scope>>,
    ) -> Self {
        Self {
            update,
            epoch,
            retire,
            scopes,
            retired: std::sync::Mutex::default(),
        }
    }

    /// Makes room on `host` by retiring the closed epochs there, once: an ask that finds the
    /// retirement begun waits for its end. `Err` says why no room was made.
    async fn make(&self, control: Arc<EngineControl>, host: &str) -> Result<(), String> {
        let retire = match &self.retire {
            Ok(retire) if !retire.is_empty() => retire.clone(),
            Ok(_) => return Err("the recovery retains no closed epoch's storage".to_owned()),
            Err(reason) => {
                return Err(format!(
                    "no closed epoch's storage gives room for the recovery: {reason}"
                ));
            }
        };
        let once = Arc::clone(
            service::lock(&self.retired)
                .entry(host.to_owned())
                .or_default(),
        );
        let (epoch, scopes) = (
            self.epoch,
            self.scopes.get(host).cloned().unwrap_or_default(),
        );
        once.get_or_init(|| async {
            let host = host.to_owned();
            let ended = retire.clone();
            let retired = tokio::task::spawn_blocking(move || {
                control.node_op(NodeOp::RetireEpochs {
                    host: &host,
                    epoch,
                    scopes: &scopes,
                    retire: &ended,
                })
            })
            .await;
            match retired {
                Ok(Ok(_)) => {
                    info!(
                        epochs = ?retire,
                        epoch,
                        "retired the closed epochs' storage for the recovery's room"
                    );
                    Ok(())
                }
                Ok(Err(error)) => Err(format!("{error:#}")),
                Err(error) => Err(format!("the retirement did not end: {error}")),
            }
        })
        .await
        .clone()
    }
}

impl Replica {
    /// Applies what of `target` no update moves.
    pub(crate) async fn apply(
        self: &Arc<Self>,
        target: Config,
        stated: Stated,
        checkpoints: &Checkpoints,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        // The target's checkpoints were resolved before the change took the deployment's turn
        // or any lock ([`super::prepare::resolve_checkpoints`]): nothing downloads under this
        // lock.
        let _replacing = self
            .replacing
            .try_lock()
            .map_err(|_| UpdateError::InProgress)?;
        let current = service::lock(&self.config).clone();
        let changes = proto::reload::changes(Some(&current), &target);
        if changes.is_empty() {
            *service::lock(&self.config) = target;
            return Ok(Convergence::Unchanged);
        }
        if Effects::of(&changes).daemon {
            let mut next = current;
            next.take(&target, Effect::Daemon);
            return Ok(Convergence::Daemon {
                config: Box::new(next),
            });
        }
        let served = service::lock(&self.served)
            .clone()
            .ok_or(UpdateError::NoEngine)?;
        let engine = prepare_engine(&target, &stated, checkpoints, installed_media)
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let replicas =
            replica_configs(&engine).map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let mut target_engine = replicas.get(self.ordinal).cloned().ok_or_else(|| {
            UpdateError::Refused("the target changes the replica group".to_owned())
        })?;
        let explicit_devices = target.worker_groups.is_some()
            || (stated.contains("device_config.device")
                && target.device_config.device != proto::config::DeviceKind::Cuda)
            || !target.device_config.devices.is_empty();
        if !explicit_devices
            && target.tensor_parallel_size == current.tensor_parallel_size
            && target.data_parallel_size == current.data_parallel_size
            && target.device_config.worker_hosts == current.device_config.worker_hosts
            && target_engine.parallel.engine_host == served.engine_config.parallel.engine_host
        {
            retain_devices(&served.engine_config, &mut target_engine);
        }
        Box::pin(self.take(
            &current,
            target,
            &changes,
            target_engine,
            Some(served),
            revision,
        ))
        .await
    }

    /// Takes in place the changes `changes` of `current` that `target` makes.
    pub(crate) async fn take(
        self: &Arc<Self>,
        current: &Config,
        target: Config,
        changes: &[proto::reload::Change],
        target_engine: EngineConfig,
        served: Option<proto::config::EngineArgs>,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let unmoved: Vec<_> = changes
            .iter()
            .filter(|change| !matches!(change.effect, Effect::Step | Effect::Order))
            .map(|change| change.path.as_str())
            .collect();
        if !unmoved.is_empty() {
            return Err(UpdateError::Refused(format!(
                "no form of update moves the change of {}",
                unmoved.join(", ")
            )));
        }
        let running = self.hold.client().ok_or(UpdateError::NoEngine)?;
        if current.asleep && !target.asleep {
            self.wake(&running).await?;
        }
        if current.paused != target.paused {
            if target.paused {
                self.pause();
            } else {
                self.resume();
            }
        }
        if current.moe_config.expert_order != target.moe_config.expert_order {
            experts::reorder(
                self.ordinal,
                &running,
                &current.moe_config.expert_order,
                &target.moe_config.expert_order,
                || {
                    if let Some(served) = service::lock(&self.served).as_mut() {
                        served.engine_config.moe.expert_order =
                            target.moe_config.expert_order.clone();
                    }
                },
            )
            .await?;
        }
        if current.flush != target.flush {
            self.flush_cache(&running);
        }
        if current.migration_config.max_migrations != target.migration_config.max_migrations {
            self.set_max_migrations(target.migration_config.max_migrations);
        }
        let shares = |config: &EngineConfig| {
            let groups: BTreeMap<String, f64> = config
                .parallel
                .worker_groups
                .iter()
                .filter_map(|group| Some((group.id.0.clone(), group.mem_fraction_static?)))
                .collect();
            (config.mem_fraction_static, groups)
        };
        let lowered = shares(&target_engine);
        if served
            .as_ref()
            .is_some_and(|served| shares(&served.engine_config) != lowered)
        {
            let (deployment, groups) = lowered;
            running
                .operate(EngineOp::LowerFractions {
                    deployment,
                    groups: groups.clone(),
                })
                .await
                .map_err(|error| {
                    anyhow::anyhow!("the engine did not take the lower shares of the GPUs: {error}")
                })?;
            info!(
                deployment,
                ?groups,
                "the engine took the lower shares of the GPUs"
            );
        }
        if tunes(changes) {
            let tuning = proto::config::Tuning::of(&target_engine, revision);
            running
                .operate(EngineOp::Tune(tuning))
                .await
                .map_err(|error| {
                    anyhow::anyhow!("the engine did not take the step values: {error}")
                })?;
            info!(
                revision,
                "the schedulers take the step values at their next step"
            );
        }
        if !current.asleep && target.asleep {
            self.sleep(&running).await?;
        }
        if let Some(mut args) = served {
            args.engine_config = target_engine;
            args.revision = revision;
            *service::lock(&self.served) = Some(args);
        }
        *service::lock(&self.config) = target;
        Ok(Convergence::InPlace)
    }

    /// Resolves once update `number` ended, or once the updater states another update or none.
    async fn ended(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Phase)>>,
    ) {
        while !updater.phase_of(number).is_none_or(Phase::ended) {
            if phases.changed().await.is_err() {
                return;
            }
        }
    }

    /// Waits for the next thing an update's follower acts on: the update's next phase, or the
    /// end of its trial, which commits it. The controllers judge the trial apart from its
    /// followers (`updates::controllers`).
    async fn next_phase(
        updater: &crate::updates::Updater,
        number: u64,
        phases: &mut watch::Receiver<Option<(u64, Phase)>>,
    ) -> Option<Phase> {
        let ends = updater.ends(number);
        let expiry = async {
            match ends {
                Some(ends) => tokio::time::sleep_until(ends.into()).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            changed = phases.changed() => {
                if changed.is_err() {
                    return None;
                }
            }
            () = expiry => updater.conclude(number),
        }
        phases.borrow_and_update();
        updater.phase_of(number)
    }

    /// Follows a generation update for this replica.
    pub(crate) async fn follow_generation(
        self: &Arc<Self>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        options: &crate::config::UpdateConfig,
        target: Epoch,
        revision: u64,
        built: Built,
    ) {
        // The engine configuration is the leader's resolved target, whose drafter names the
        // directory the engines opened, which a relaunch and a standby open again.
        let Epoch {
            config,
            engine: target,
        } = target;
        let mut phases = updater.watch();
        let mut began = false;
        let mut phase = updater.phase_of(number);
        let kept_config = self.config();
        loop {
            match phase {
                Some(Phase::Trial) if !began => {
                    let epoch = self.hold.client().map(|client| client.epoch());
                    let target_opts = controller_options(&config, None);
                    let kept_opts = controller_options(&kept_config, Some("kept"));
                    let began_trial = updater.begin_trial(|switch| {
                        Trial::begin(
                            epoch
                                .map(|epoch| {
                                    Baseline::new(
                                        Arc::clone(&self.observer),
                                        epoch,
                                        Some(epoch),
                                        options.baseline,
                                        switch,
                                    )
                                })
                                .into_iter()
                                .collect(),
                            self.recorder.requests().counts(),
                            target_opts,
                            kept_opts,
                        )
                        .over(self.recorder.clone())
                    });
                    began = began_trial;
                }
                Some(Phase::Committed) => {
                    *service::lock(&self.config) = config;
                    if let Some(args) = service::lock(&self.served).as_mut() {
                        args.engine_config.take_generation(&target);
                        args.revision = revision;
                    }
                    // A program the serving engines took, the updater has the parked standby
                    // install as well; a generation's change starts it again.
                    if service::lock(&built).is_none() {
                        self.restart_standby();
                    }
                    return;
                }
                Some(Phase::RolledBack | Phase::Abandoned) | None => return,
                Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
            }
            phase = Self::next_phase(updater, number, &mut phases).await;
        }
    }

    /// Starts the previous epoch's world of this replica again for a rollback, from `args`.
    async fn relaunch_previous(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        args: Option<proto::config::EngineArgs>,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let args = args.context("the replica has no served arguments")?;
        let client = self.start_world(control, args).await?;
        info!("the previous epoch started again on the weights it kept");
        Ok(client)
    }

    /// Starts the target's world of this replica again in place of one lost on trial, from the
    /// arguments `args` the target serves with: an update's trial goes on with it.
    async fn relaunch_target(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        args: proto::config::EngineArgs,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let client = self.start_world(control, args).await?;
        info!("the target lost on trial started again in its place");
        Ok(client)
    }

    /// Starts a world of this replica from `args` at the next launch generations, its statistics
    /// recorded as the replica's.
    async fn start_world(
        self: &Arc<Self>,
        control: &Arc<EngineControl>,
        args: proto::config::EngineArgs,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let generation = control.launch_number();
        let sink = stats_sink(
            Arc::clone(&self.observer),
            self.recorder.clone(),
            self.ordinal,
        );
        let starting = Arc::clone(control);
        let client = Arc::new(
            tokio::task::spawn_blocking(move || {
                starting.start(args, LaunchNumbers::StartingAt(generation), sink)
            })
            .await??,
        );
        self.reload_adapters(&client).await;
        info!(generation, "a world of the replica started");
        Ok(client)
    }
}

impl Replicas {
    /// Follows an epoch update across the deployment's replicas.
    async fn follow_epoch(
        self: &Arc<Self>,
        first: &Arc<Replica>,
        updater: &Arc<crate::updates::Updater>,
        number: u64,
        options: &crate::config::UpdateConfig,
        target: EpochTarget,
    ) {
        let EpochTarget {
            control,
            targets,
            moved,
            config,
            epoch,
            keep,
            raised_fractions,
        } = target;
        let config = *config;
        let recorder = first.recorder();
        let deployment: Vec<Arc<Replica>> = self.list();
        let restore_fractions = || {
            let deployment = deployment.clone();
            let raised = raised_fractions.clone();
            async move {
                for (index, prev_dep, prev_groups) in raised {
                    if let Some(client) = deployment.get(index).and_then(|r| r.client()) {
                        let _ = client
                            .operate(EngineOp::LowerFractions {
                                deployment: prev_dep,
                                groups: prev_groups,
                            })
                            .await;
                    }
                }
            }
        };
        let previous: Vec<Arc<Replica>> = moved
            .iter()
            .filter_map(|index| deployment.get(*index).cloned())
            .collect();
        let partial = previous.len() < deployment.len();
        let mut phases = updater.watch();

        let preparing = tokio_util::sync::CancellationToken::new();
        let preparation = preparing.clone().drop_guard();
        let throttled: Vec<_> = previous
            .iter()
            .filter_map(|replica| {
                let slowdown = options.transfer_slowdown?;
                let serving = replica.client()?;
                let observer = replica.observer();
                let throttling = Throttling::new(
                    &observer,
                    serving.epoch(),
                    slowdown,
                    options,
                    Instant::now(),
                );
                Some((observer, throttling))
            })
            .collect();
        let steps = Arc::new(std::sync::Mutex::new(proto::admin::StepTime::default()));
        updater.watch_transfers(Arc::clone(&steps));
        tokio::spawn(throttle_control(
            Arc::new(ControlThrottle(Arc::clone(&control))) as Arc<dyn Throttle>,
            throttled,
            preparing,
            steps,
        ));

        let (abandon, abandoned) = match service::Cancel::new() {
            Ok(pair) => pair,
            Err(error) => {
                let reason = format!("awaiting the update's targets: {error}");
                warn!(epoch, "{reason}");
                updater.rollback(proto::admin::Failure::new(
                    proto::admin::FailureKind::PrepareFailed,
                    reason,
                ));
                return;
            }
        };
        let observers: Vec<Arc<Observer>> = (0..targets.len())
            .map(|index| match previous.get(index) {
                Some(replica) => replica.observer(),
                None => Arc::new(Observer::new(observe_span(options))),
            })
            .collect();
        let joining =
            targets
                .iter()
                .zip(&observers)
                .enumerate()
                .map(|(index, (target, observer))| {
                    let ordinal = previous
                        .get(index)
                        .map_or(index, |replica| replica.ordinal());
                    let sink = stats_sink(Arc::clone(observer), recorder.clone(), ordinal);
                    let (control, processes) = (Arc::clone(&control), target.1.clone());
                    let abandoned = abandoned.clone();
                    tokio::task::spawn_blocking(move || {
                        control.join_target(&processes, epoch, sink, &abandoned)
                    })
                });
        let joined = tokio::select! {
            joined = futures::future::join_all(joining) => joined,
            () = Replica::ended(updater, number, &mut phases) => {
                info!(
                    epoch,
                    "the update ended before its targets joined; the waits for their dials end \
                     with it"
                );
                abandon.cancel();
                restore_fractions().await;
                return;
            }
        };
        drop(abandon);
        let mut clients: Vec<Arc<EngineClient>> = Vec::with_capacity(targets.len());
        for joined in joined {
            let reason = match joined {
                Ok(Ok(client)) => {
                    clients.push(Arc::new(client));
                    continue;
                }
                Ok(Err(error)) => format!("the update's target did not join: {error:#}"),
                Err(error) => format!("joining the update's target ended: {error}"),
            };
            warn!(epoch, "{reason}");
            updater.rollback(proto::admin::Failure::new(
                proto::admin::FailureKind::PrepareFailed,
                reason,
            ));
            restore_fractions().await;
            return;
        }

        let mut served = self.epochs().served();
        let mut phase = updater.phase_of(number);
        // The relaunches asked before any target serves, of engines that are no target: the loop
        // after the switch starts them, as it starts those it is asked for.
        let mut deferred: Vec<core::Relaunch> = Vec::new();
        loop {
            if *served.borrow_and_update() >= epoch {
                break;
            }
            if phase.is_none_or(Phase::ended) {
                for relaunch in deferred {
                    updater.done(|now_ns| {
                        relaunch.failed("the update ended before it was started".to_owned(), now_ns)
                    });
                }
                restore_fractions().await;
                return;
            }
            // A target lost on the way to serving starts again in its place before any request
            // reaches it; the world it started is the one the switch routes to.
            for relaunch in updater.relaunches() {
                let lost = clients
                    .iter()
                    .position(|client| launches(client).contains(&relaunch.launch()));
                let Some(index) = lost else {
                    deferred.push(relaunch);
                    continue;
                };
                let holder = previous.get(index).unwrap_or(first);
                let started = restart_target(
                    updater,
                    holder,
                    &control,
                    &clients[index],
                    targets[index].0.clone(),
                    vec![relaunch],
                )
                .await;
                if let Some(started) = started {
                    clients[index] = started;
                }
            }
            tokio::select! {
                changed = served.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
                () = updater.relaunch_wanted() => {}
                next = Replica::next_phase(updater, number, &mut phases) => {
                    phase = next;
                }
            }
        }
        drop(preparation);

        let before: Vec<_> = previous
            .iter()
            .map(|replica| (replica.client(), replica.served()))
            .collect();
        let config_before = first.config();

        let route = |replicas: &[Arc<Replica>],
                     serving: &[Arc<Replica>],
                     clients: &[Option<Arc<EngineClient>>],
                     keeps: bool| {
            for (index, replica) in replicas.iter().enumerate() {
                replica.enter_update(routed_client(clients, index), keeps);
            }
            if partial {
                self.replace_serving(deployment.clone());
            } else {
                self.replace_serving(serving.to_vec());
            }
        };
        // Every new request of the moved replicas goes to the targets: each moved replica's hold
        // follows its target (a target beyond them is a replica of its own), and the requests the
        // previous epoch's drain migrates follow the holds. Returns the replicas that route to the
        // targets and every replica whose hold the update moved.
        let make_whole = |clients: &[Arc<EngineClient>]| {
            let mut routed: Vec<Arc<Replica>> = Vec::with_capacity(clients.len());
            for (index, (client, (args, _))) in clients.iter().zip(&targets).enumerate() {
                let replica = match previous.get(index) {
                    Some(replica) => Arc::clone(replica),
                    None => {
                        let replica = self.create_replica(
                            &config,
                            Arc::clone(client),
                            Arc::clone(&observers[index]),
                            recorder.clone(),
                            index,
                        );
                        replica.set_control(Arc::clone(&control));
                        replica
                    }
                };
                replica.set_served(args.clone());
                replica.set_config(config.clone());
                routed.push(replica);
            }
            let target_clients: Vec<_> = clients.iter().cloned().map(Some).collect();
            let mut everyone = routed.clone();
            everyone.extend(previous.iter().skip(routed.len()).cloned());
            route(&everyone, &routed, &target_clients, keep);
            for (replica, client) in routed.iter().zip(clients) {
                tokio::spawn(Arc::clone(replica).watch_engine(Arc::downgrade(client)));
            }
            (routed, everyone)
        };
        // Once one side takes every new request again, the target replicas that served beside
        // the moved ones take none: the requests they still hold migrate wherever the replica of
        // their index sends its own. They stay under the update, so none recovers an engine.
        let retire_beside = |beside: &[Arc<Replica>], leading: &[Arc<Replica>]| {
            self.end_split();
            for (index, replica) in beside.iter().enumerate() {
                if let Some(spread) = index.checked_rem(leading.len()) {
                    replica.follow_hold(&leading[spread]);
                }
            }
        };

        // With a part share each target serves as a replica of its own beside the replica it
        // replaces, which serves on in the previous epoch: the new requests of the moved replicas
        // are split between the two sides (`Replicas::excluded`) until the share is whole.
        let mut share = self.epochs().share();
        let mut beside: Vec<Arc<Replica>> = Vec::new();
        let mut routed: Vec<Arc<Replica>> = Vec::new();
        if *share.borrow_and_update() < core::WHOLE {
            for (index, (client, (args, _))) in clients.iter().zip(&targets).enumerate() {
                let replica = self.create_replica(
                    &config,
                    Arc::clone(client),
                    Arc::clone(&observers[index]),
                    recorder.clone(),
                    deployment.len() + index,
                );
                replica.set_control(Arc::clone(&control));
                replica.set_served(args.clone());
                replica.enter_update(None, false);
                tokio::spawn(Arc::clone(&replica).watch_engine(Arc::downgrade(client)));
                beside.push(replica);
            }
            let mut serving = deployment.clone();
            serving.extend(beside.iter().cloned());
            self.replace_serving(serving);
            self.begin_split(previous.clone(), beside.clone());
            info!(
                epoch,
                replicas = beside.len(),
                share = *share.borrow(),
                "the update's targets serve a part of the new requests beside the replicas they \
                 replace"
            );
        } else {
            (routed, _) = make_whole(&clients);
            info!(
                epoch,
                replicas = routed.len(),
                "the update's target serves the deployment"
            );
        }

        // The update goes back to the previous epoch: the moved replicas serve their previous
        // configuration again, every replica the update moved routing to the engines
        // `serving_again` names (each moved replica's engine before the update, or the world a
        // rollback started in its place), and the targets that served beside them retire.
        let go_back = |routed: &[Arc<Replica>], serving_again: &[Option<Arc<EngineClient>>]| {
            for (replica, (_, args)) in previous.iter().zip(&before) {
                replica.replace_served(args.clone());
                replica.set_config(config_before.clone());
            }
            let mut everyone = previous.clone();
            everyone.extend(routed.iter().skip(previous.len()).cloned());
            route(&everyone, &previous, serving_again, false);
            if routed.is_empty() {
                retire_beside(&beside, &previous);
            }
        };

        let previous_epoch = before
            .iter()
            .find_map(|(client, _)| client.as_ref())
            .map(|client| client.epoch());
        let mut began = false;
        let mut serving_again: Vec<Option<Arc<EngineClient>>> =
            before.iter().map(|(client, _)| client.clone()).collect();
        let mut relaunched: Vec<Option<Result<Vec<u64>, String>>> = vec![None; previous.len()];
        let mut returned = false;
        let mut phase = updater.phase_of(number);
        while phase.is_some_and(|phase| !phase.ended()) {
            if phase == Some(Phase::Trial) && !began {
                let judged = || observers.iter().take(previous.len());
                let target_opts = controller_options(&config, None);
                let kept_opts = controller_options(&config_before, Some("kept"));
                let began_trial = updater.begin_trial(|switch| {
                    let baselines = judged()
                        .map(|observer| {
                            Baseline::new(
                                Arc::clone(observer),
                                epoch,
                                previous_epoch,
                                options.baseline,
                                switch,
                            )
                        })
                        .collect();
                    Trial::begin(
                        baselines,
                        recorder.requests().counts(),
                        target_opts,
                        kept_opts,
                    )
                    .over(recorder.clone())
                });
                began = began_trial;
            }
            // The engines of the previous epoch the rollback starts again, by replica: a replica's
            // world starts once, and each engine's start is reported by consuming its relaunch.
            let mut asked = std::mem::take(&mut deferred);
            asked.extend(updater.relaunches());
            if !asked.is_empty() {
                let mut wanted: BTreeMap<usize, Vec<core::Relaunch>> = BTreeMap::new();
                let mut lost: BTreeMap<usize, Vec<core::Relaunch>> = BTreeMap::new();
                for relaunch in asked {
                    // A target lost on trial: its world starts again in its place.
                    if let Some(index) = clients
                        .iter()
                        .position(|client| launches(client).contains(&relaunch.launch()))
                    {
                        lost.entry(index).or_default().push(relaunch);
                        continue;
                    }
                    let replica = (0..previous.len()).find(|index| {
                        before[*index]
                            .0
                            .as_ref()
                            .is_some_and(|client| launches(client).contains(&relaunch.launch()))
                    });
                    match replica {
                        Some(index) => wanted.entry(index).or_default().push(relaunch),
                        None => updater.done(|now_ns| {
                            relaunch.failed(
                                "no replica of the previous epoch ran the engine".to_owned(),
                                now_ns,
                            )
                        }),
                    }
                }
                for (index, relaunches) in lost {
                    // The replica that routes to the target: its own while the targets take a
                    // part share, else the moved replica.
                    let holder = if routed.is_empty() {
                        Arc::clone(&beside[index])
                    } else {
                        Arc::clone(&routed[index])
                    };
                    let started = restart_target(
                        updater,
                        &holder,
                        &control,
                        &clients[index],
                        targets[index].0.clone(),
                        relaunches,
                    )
                    .await;
                    if let Some(started) = started {
                        clients[index] = started;
                        // The replica's hold follows the target's new world unless the update
                        // already went back.
                        if !returned && routed.is_empty() {
                            holder.enter_update(Some(Arc::clone(&clients[index])), false);
                        } else if !returned {
                            let target_clients: Vec<_> =
                                clients.iter().cloned().map(Some).collect();
                            let mut everyone = routed.clone();
                            everyone.extend(previous.iter().skip(routed.len()).cloned());
                            route(&everyone, &routed, &target_clients, keep);
                        }
                    }
                }
                for (index, relaunches) in wanted {
                    if relaunched[index].is_none() {
                        let replica = &previous[index];
                        let started = replica
                            .relaunch_previous(&control, before[index].1.clone())
                            .await;
                        relaunched[index] = Some(match started {
                            Ok(started) => {
                                tokio::spawn(
                                    Arc::clone(replica).watch_engine(Arc::downgrade(&started)),
                                );
                                let launched = launches(&started);
                                serving_again[index] = Some(started);
                                Ok(launched)
                            }
                            Err(error) => {
                                let reason =
                                    format!("the previous epoch did not start again: {error:#}");
                                tracing::error!(%reason, "no engine serves the replica's requests");
                                serving_again[index] = None;
                                replica.close_hold(reason.clone());
                                Err(reason)
                            }
                        });
                    }
                    let stopped = before[index].0.as_deref().map(launches).unwrap_or_default();
                    for relaunch in relaunches {
                        // The world starts again rank for rank: the engine of the stopped
                        // world's rank is the new world's of the same place.
                        let place = stopped
                            .iter()
                            .position(|launch| *launch == relaunch.launch());
                        let outcome = match &relaunched[index] {
                            Some(Ok(launched)) => place
                                .and_then(|place| launched.get(place).copied())
                                .ok_or_else(|| {
                                    "the started world has no engine in its place".to_owned()
                                }),
                            Some(Err(reason)) => Err(reason.clone()),
                            None => Err("the world did not start".to_owned()),
                        };
                        updater.done(|now_ns| match outcome {
                            Ok(launch) => relaunch.started(launch, now_ns),
                            Err(reason) => relaunch.failed(reason, now_ns),
                        });
                    }
                }
                returned = false;
                phase = updater.phase_of(number);
                continue;
            }
            if !returned && *served.borrow_and_update() < epoch {
                returned = true;
                go_back(&routed, &serving_again);
                warn!(
                    epoch,
                    "the update returns the deployment to the previous epoch"
                );
            }
            // A part share made whole (by a steer, or by the commit) sends every new request of
            // the moved replicas to the targets, and the previous epoch drains.
            if !returned && routed.is_empty() && *share.borrow_and_update() >= core::WHOLE {
                (routed, _) = make_whole(&clients);
                retire_beside(&beside, &routed);
                info!(
                    epoch,
                    replicas = routed.len(),
                    "the update's targets take every new request"
                );
            }
            // A target whose stop ended without proof may serve on: the rollback revokes it once
            // no replica routes to the target's epoch. Its connection closes, so its requests end,
            // and the rollback's claims then retire the epoch's storage.
            if returned {
                let revocations = updater.revocations();
                for revoke in revocations {
                    let revoked = clients
                        .iter()
                        .find(|client| launches(client).contains(&revoke.launch()))
                        .cloned();
                    if let Some(client) = revoked {
                        let _ = tokio::task::spawn_blocking(move || client.detach()).await;
                    }
                    warn!(
                        epoch,
                        launch = revoke.launch(),
                        "a target whose end was not proven is revoked"
                    );
                    updater.done(|now_ns| revoke.revoked(now_ns));
                }
            }
            tokio::select! {
                changed = served.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                () = updater.relaunch_wanted() => {}
                () = updater.revocation_wanted() => {}
                changed = share.changed(), if routed.is_empty() && !returned => {
                    if changed.is_err() {
                        break;
                    }
                }
                next = Replica::next_phase(updater, number, &mut phases) => phase = next,
            }
        }

        // A commit makes a part share whole before the update ends; should both reach this loop at
        // once, the targets take every new request now.
        if phase == Some(Phase::Committed) && !returned && routed.is_empty() {
            (routed, _) = make_whole(&clients);
            retire_beside(&beside, &routed);
        }
        if phase != Some(Phase::Committed) && !returned {
            go_back(&routed, &serving_again);
        }
        if phase != Some(Phase::Committed) {
            restore_fractions().await;
        }
        let active = self.list();
        for replica in previous.iter().chain(&routed) {
            if !active.iter().any(|live| Arc::ptr_eq(live, replica)) {
                replica.leave_update(false);
            }
        }
        for replica in active {
            replica.leave_update(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A package of source digest `digest` whose path package `kernels` holds one kernel source
    /// of digest `kernel`.
    fn package(digest: &str, kernel: &str) -> proto::config::Package {
        proto::config::Package {
            directory: "/srv/packages/builtins".to_owned(),
            digest: digest.to_owned(),
            kernels: [(
                "builtin-kernels".to_owned(),
                [("gdn.cu".to_owned(), kernel.to_owned())].into(),
            )]
            .into(),
        }
    }

    /// The engine configuration of the default deployment with `builtins` and `package`.
    fn served(
        builtins: proto::config::Package,
        package: Option<proto::config::Package>,
    ) -> EngineConfig {
        let mut config = crate::config::engine_config(&Config::default()).unwrap();
        config.builtins = builtins;
        config.package = package;
        config
    }

    fn generation(paths: &[&str]) -> Vec<proto::reload::Change> {
        paths
            .iter()
            .map(|path| proto::reload::Change::new((*path).to_owned(), Effect::Generation))
            .collect()
    }

    /// A change of either module, or of both, with every kernel source and graph option kept, is
    /// the engines' to tell as a program from the modules' slices.
    #[test]
    fn a_change_of_modules_alone_may_be_a_program() {
        let serving = served(package("a", "k"), Some(package("p", "k")));

        let builtins = served(package("b", "k"), Some(package("p", "k")));
        assert!(modules_alone(
            &generation(&["builtins"]),
            &serving,
            &builtins
        ));

        let root = served(package("a", "k"), Some(package("q", "k")));
        assert!(modules_alone(&generation(&["package"]), &serving, &root));

        let both = served(package("b", "k"), Some(package("q", "k")));
        assert!(modules_alone(
            &generation(&["package", "builtins"]),
            &serving,
            &both
        ));
    }

    /// Another kernel source, another generation option, a graph option or no change of a module
    /// takes a generation without asking the engines.
    #[test]
    fn a_change_beyond_host_code_takes_a_generation() {
        let serving = served(package("a", "k"), None);

        let kernel = served(package("b", "l"), None);
        assert!(!modules_alone(
            &generation(&["builtins"]),
            &serving,
            &kernel
        ));

        let option = served(package("b", "k"), None);
        assert!(!modules_alone(
            &generation(&["builtins", "max_logprobs"]),
            &serving,
            &option
        ));

        let mut graphs = served(package("b", "k"), None);
        graphs.max_logprobs = graphs.max_logprobs.saturating_add(1);
        assert!(!modules_alone(
            &generation(&["builtins"]),
            &serving,
            &graphs
        ));

        assert!(!modules_alone(&[], &serving, &serving));
    }

    #[tokio::test]
    async fn an_epoch_change_sides_a_serving_replica_without_holding_its_lock() {
        let leader = crate::test_support::scripted_leader();
        let replicas = leader.replicas();
        assert!(
            replicas.iter().all(|replica| replica.client().is_some()),
            "every replica has an engine"
        );
        let launch = proto::config::EngineArgs::new(
            crate::config::engine_config(&Config::default()).unwrap(),
        );
        for replica in &replicas {
            replica.set_served(launch.clone());
        }
        let expected: Vec<_> = replicas
            .iter()
            .map(|replica| {
                serving_nodes_of(std::slice::from_ref(replica)).map_err(|error| error.to_string())
            })
            .collect();

        let (sided, received) = std::sync::mpsc::channel();
        let sides = replicas.clone();
        std::thread::spawn(move || {
            let _ = sided.send(serving_of(&sides).map_err(|error| error.to_string()));
        });
        let found = received
            .recv_timeout(Duration::from_secs(10))
            .expect("the change sides the replicas instead of blocking on their `served` lock");

        match found {
            Ok(found) => {
                assert_eq!(found.len(), replicas.len());
                for (serving, nodes) in found.iter().zip(&expected) {
                    assert_eq!(serving.launch.as_ref(), Some(&launch));
                    let nodes = nodes.as_ref().expect("the nodes alone are found");
                    assert_eq!(serving.nodes.len(), nodes.len());
                }
            }
            Err(error) => {
                let alone = expected
                    .iter()
                    .find_map(|nodes| nodes.as_ref().err())
                    .expect("the change fails only as finding the nodes alone fails");
                assert_eq!(&error, alone);
            }
        }
        leader.shutdown().await.unwrap();
    }

    #[test]
    fn the_daemons_own_step_options_send_no_step_values() {
        let served = Config::default();
        let changed = |change: &dyn Fn(&mut Config)| {
            let mut target = served.clone();
            change(&mut target);
            proto::reload::changes(Some(&served), &target)
        };
        for daemon in [
            changed(&|target| target.paused = true),
            changed(&|target| target.asleep = true),
            changed(&|target| target.flush = 1),
            changed(&|target| target.served_model_name = Some("renamed".to_owned())),
            changed(&|target| {
                target
                    .adapters
                    .insert("sql".to_owned(), "/adapters/sql".to_owned());
            }),
            changed(&|target| {
                target.server_config.request_timeout = Some(Duration::from_secs(45));
            }),
            changed(&|target| target.update_config.drain_s = 12.0),
            changed(&|target| target.migration_config.max_migrations = 8),
        ] {
            assert_eq!(
                Effects::of(&daemon).heaviest(),
                Some(Effect::Step),
                "{daemon:?}"
            );
            assert!(!tunes(&daemon), "{daemon:?}");
        }
        for engine_step in [
            changed(&|target| target.max_num_batched_tokens = std::num::NonZeroUsize::new(4096)),
            changed(&|target| {
                target.scheduler_config.starvation_timeout = Duration::from_secs(45);
            }),
            changed(&|target| {
                target.scheduler_config.schedule_fuel =
                    std::num::NonZeroU64::new(25_000_000).unwrap();
            }),
            changed(&|target| target.kv_cache_config.lease = Duration::from_secs(90)),
        ] {
            assert_eq!(
                Effects::of(&engine_step).heaviest(),
                Some(Effect::Step),
                "{engine_step:?}"
            );
            assert!(tunes(&engine_step), "{engine_step:?}");
        }
        let order = changed(&|target| {
            target
                .moe_config
                .expert_order
                .insert("model.layers.0.mlp".to_owned(), vec![1, 0]);
        });
        assert_eq!(Effects::of(&order).heaviest(), Some(Effect::Order));
        assert!(!tunes(&order));
    }

    #[test]
    fn a_layout_is_the_parallel_configuration_slots_and_kv_layout() {
        let served =
            crate::config::engine_config(&Config::default()).expect("the configuration resolves");
        let same = |change: &dyn Fn(&mut EngineConfig)| {
            let mut target = served.clone();
            change(&mut target);
            served.layout() == target.layout()
        };
        assert!(same(&|_| {}));
        assert!(same(
            &|target| target.kv_cache.arena_bytes = std::num::NonZeroU64::new(1 << 30)
        ));
        assert!(same(
            &|target| target.kv_cache.host_tier = !target.kv_cache.host_tier
        ));
        assert!(!same(&|target| target.parallel.worker_groups[0].ranks[0]
            .device =
            proto::config::RankDevice::cuda(3)));
        assert!(!same(
            &|target| target.max_running_requests = std::num::NonZeroUsize::new(3).unwrap()
        ));
        assert!(!same(
            &|target| target.kv_cache.block_size = std::num::NonZeroU32::new(32)
        ));
        assert!(same(&|target| {
            target.cuda_graph.decode_batch_sizes =
                Some(vec![std::num::NonZeroU32::new(2).unwrap()]);
        }));
    }

    async fn serving(directory: &std::path::Path) -> Leader {
        let leader = crate::test_support::scripted_leader();
        let config = leader.serving_config();
        let control = EngineControl::new(
            &directory.join("requests.sock"),
            service::Endpoint::unix(directory.join("processes.sock")).to_string(),
            crate::config::leader_host(&config),
            "deployment".to_owned(),
        )
        .unwrap();
        leader.replicas()[0].set_control(Arc::new(control));
        leader.epochs().record(
            1,
            crate::epoch::EpochRecord {
                config: crate::config::engine_config(&config).unwrap(),
                previous: None,
                status: proto::admin::EpochState::Serving,
                generation: Some(1),
            },
        );
        leader
    }

    fn changed(leader: &Leader, change: impl FnOnce(&mut Config)) -> Config {
        let mut config = leader.serving_config();
        change(&mut config);
        config
    }

    async fn apply(leader: &Leader, target: Config) -> Result<Convergence, UpdateError> {
        let stated = Stated::from_paths(Vec::new());
        let checkpoints = Checkpoints::default();
        Box::pin(leader.apply(target, stated, &checkpoints, false, 2, 2)).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unchanged_package_converges_unchanged() {
        let directory = tempfile::tempdir().unwrap();
        let leader = serving(directory.path()).await;
        let current = changed(&leader, |_| {});

        assert!(
            !leader.runs_other_build(),
            "the serving engines run this image's build"
        );
        let applied = apply(&leader, current).await.unwrap();
        assert_eq!(applied, Convergence::Unchanged);
        assert!(leader.updater().in_flight().is_none(), "no update started");

        let fewer = changed(&leader, |config| {
            config.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
        });
        let moved = apply(&leader, fewer).await;
        assert!(
            !matches!(moved, Ok(Convergence::Unchanged | Convergence::InPlace)),
            "a change of the slot count is an epoch: {moved:?}"
        );
    }

    /// An epoch change submitted while the serving engine's operations thread is busy (here an
    /// engine that answers no cache operation, as one whose thread still creates the segments a
    /// `Grow` gave it) leaves that engine serving: a busy operations thread is no lost engine,
    /// and only the engine's end replaces it.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_epoch_change_beside_a_busy_operations_thread_keeps_the_serving_engine() {
        let directory = tempfile::tempdir().unwrap();
        let leader = serving(directory.path()).await;
        let replica = Arc::clone(&leader.replicas()[0]);
        let engine = replica.client().expect("the replica serves an engine");

        let fewer = changed(&leader, |config| {
            config.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
        });
        let moved = tokio::time::timeout(Duration::from_secs(30), apply(&leader, fewer))
            .await
            .expect("the change ends");
        assert!(
            !matches!(moved, Ok(Convergence::Unchanged | Convergence::InPlace)),
            "a change of the slot count is an epoch: {moved:?}"
        );

        let serving = replica
            .client()
            .expect("the replica still serves an engine after the change");
        assert!(
            Arc::ptr_eq(&serving, &engine),
            "the engine that served before the change serves on"
        );
        assert!(
            matches!(replica.status().engine, proto::admin::ServingState::Serving),
            "the replica serves, not closed: {:?}",
            replica.status().engine
        );
    }

    /// A recovery's starts take their room from the closed epochs it retained: the first ask on a
    /// host retires them there by a claim of the recovery's epoch that keeps the recovery's scopes
    /// on the host, and an ask on that host while or after it does waits for that one
    /// retirement. With no closed epoch proven ended, no room is made and nothing is retired.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_recoverys_room_retires_the_closed_epochs_once_per_host() {
        let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
        let directory = tempfile::tempdir().unwrap();
        let control = Arc::new(
            EngineControl::new(
                &directory.path().join("requests.sock"),
                supervision.endpoint.to_string(),
                "host-0".to_owned(),
                "test".to_owned(),
            )
            .unwrap(),
        );
        let scope = proto::process::Scope {
            group: "model".to_owned(),
            rank: 0,
        };
        let room = RecoveryRoom::new(
            7,
            3,
            Ok(vec![1, 2]),
            BTreeMap::from([("host-0".to_owned(), vec![scope.clone()])]),
        );

        let (first, second) = tokio::join!(
            room.make(Arc::clone(&control), "host-0"),
            room.make(Arc::clone(&control), "host-0")
        );
        assert_eq!((first, second), (Ok(()), Ok(())));
        assert_eq!(room.make(Arc::clone(&control), "host-0").await, Ok(()));
        let claims = supervision.claims();
        assert_eq!(claims.len(), 1, "one retirement for the host: {claims:?}");
        let claim = &claims[0];
        assert_eq!(
            (
                claim.host.as_str(),
                claim.epoch,
                claim.scopes.as_slice(),
                claim.retire.as_slice()
            ),
            ("host-0", 3, [scope].as_slice(), [1, 2].as_slice())
        );

        let unproven = RecoveryRoom::new(
            7,
            3,
            Err("the stop of launch 4 ended without proof".to_owned()),
            BTreeMap::new(),
        );
        let refused = unproven.make(control, "host-0").await;
        assert!(
            refused
                .as_ref()
                .is_err_and(|reason| reason.contains("launch 4")),
            "{refused:?}"
        );
        assert_eq!(supervision.claims().len(), 1, "nothing more retired");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn engines_of_another_build_than_the_daemons_image_are_an_epoch() {
        let directory = tempfile::tempdir().unwrap();
        let leader = serving(directory.path()).await;
        let epochs = leader.epochs();
        let (serving, mut record) = epochs.serving().unwrap();
        record.config.executable = "1.0.0+0123456789abcdef".to_owned();
        epochs.record(serving.number(), record);

        let current = changed(&leader, |_| {});
        assert!(
            leader.runs_other_build(),
            "the package again moves the engines to this daemon's build"
        );
        let applied = apply(&leader, current).await;
        assert!(
            !matches!(applied, Ok(Convergence::Unchanged | Convergence::InPlace)),
            "engines of another build are an epoch: {applied:?}"
        );
    }

    /// `weight_peers_for` is empty for an in-place update on the same host and lists every other
    /// serving host's Storage Server TCP endpoint (sorted, deduplicated) for a cross-host target.
    #[test]
    fn weight_peers_lists_other_serving_hosts_storage_endpoints() {
        let endpoints = BTreeMap::from([
            ("host-a".to_owned(), "10.0.0.1:41001".to_owned()),
            ("host-b".to_owned(), "10.0.0.2:41002".to_owned()),
            ("host-c".to_owned(), String::new()),
        ]);
        let single = vec!["host-a".to_owned()];
        assert!(weight_peers_for("host-a", &single, &endpoints).is_empty());
        assert_eq!(
            weight_peers_for("host-b", &single, &endpoints),
            vec!["10.0.0.1:41001".to_owned()]
        );

        let pair = vec![
            "host-b".to_owned(),
            "host-a".to_owned(),
            "host-a".to_owned(),
        ];
        assert_eq!(
            weight_peers_for("host-d", &pair, &endpoints),
            vec!["10.0.0.1:41001".to_owned(), "10.0.0.2:41002".to_owned()]
        );
        assert_eq!(
            weight_peers_for("host-b", &pair, &endpoints),
            vec!["10.0.0.1:41001".to_owned()]
        );
    }

    /// When explicit `worker_groups` places its first rank on another host and `engine_host` is
    /// omitted, `config::engine_config` defaults `engine_host` to that first rank's host so
    /// `world_hosts` places the target epoch on the new host cleanly.
    #[test]
    fn explicit_worker_groups_on_another_host_defaults_engine_host() {
        let config = Config {
            hosts: vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()],
            worker_groups: Some(vec![proto::config::WorkerGroupConfig {
                id: proto::config::WorkerGroupId("engine".to_owned()),
                role: proto::config::WorkerGroupRole::Model,
                copies: 1,
                ranks: (0..4)
                    .map(|gpu| proto::config::WorkerRank {
                        host: "10.0.0.2".to_owned(),
                        device: proto::config::RankDevice::cuda(gpu),
                    })
                    .collect(),
                blocks: proto::config::WorkerGroupConfig::single_block(
                    proto::config::DEFAULT_BLOCK,
                    4,
                ),
                queue_depth: 1,
                mem_fraction_static: None,
            }]),
            ..Config::default()
        };
        let engine = crate::config::engine_config(&config).unwrap();
        assert_eq!(engine.parallel.engine_host, "10.0.0.2");
        let hosts = crate::engine::control::world_hosts(&engine).unwrap();
        assert_eq!(hosts.len(), 1);
        assert_eq!(hosts[0].host, "10.0.0.2");
        assert_eq!(hosts[0].devices, vec![0, 1, 2, 3]);
    }

    /// `transfer_deficit_devices` selects only GPUs of the deployment on weight-peer hosts whose
    /// usage plus Transfer Server headroom (unheld `transfer_context` + `transfer_staging`)
    /// exceeds their quota limit, requesting `1` byte so `MakeRoom` clears `quota_deficit`.
    #[test]
    fn transfer_deficit_devices_flags_only_peer_host_gpus_with_transfer_headroom_deficit() {
        let gib = 1_u64 << 30;
        let mib = 1_u64 << 20;
        let quota = |gpu: [u8; 16],
                     deployment: Option<&str>,
                     limit: Option<u64>,
                     kv_bytes: u64,
                     held_ctx: Option<u64>,
                     transfer_context: u64,
                     transfer_staging: u64| {
            let mut reservations = vec![storage::protocol::Reservation {
                item: storage::Item::CacheSegment,
                scope: None,
                epochs: vec![1],
                segment: None,
                bytes: kv_bytes,
            }];
            if let Some(bytes) = held_ctx {
                reservations.push(storage::protocol::Reservation {
                    item: storage::Item::TransferContext,
                    scope: None,
                    epochs: Vec::new(),
                    segment: None,
                    bytes,
                });
            }
            storage::protocol::Quota {
                gpu,
                deployment: deployment.map(str::to_owned),
                total: 100 * gib,
                limit,
                reservations,
                host_link_bytes_per_second: None,
                transfer_context,
                transfer_staging,
            }
        };

        let gpu_deficit = [1; 16];
        let gpu_held_ctx_fits = [2; 16];
        let gpu_slack = [3; 16];
        let gpu_other_dep = [4; 16];
        let gpu_no_limit = [5; 16];
        let gpu_non_peer = [6; 16];

        let reports = vec![
            proto::admin::NodeUsage {
                host: "host-a".to_owned(),
                quotas: vec![
                    // Grown single-node server: filled to limit - transfer_context, now
                    // transfer_staging (512 MiB) creates a 512 MiB deficit.
                    quota(
                        gpu_deficit,
                        Some("dep"),
                        Some(90 * gib),
                        90 * gib - 300 * mib,
                        None,
                        300 * mib,
                        512 * mib,
                    ),
                    // Context already reserved in `reservations`: must not be double-counted.
                    quota(
                        gpu_held_ctx_fits,
                        Some("dep"),
                        Some(90 * gib),
                        89 * gib,
                        Some(300 * mib),
                        300 * mib,
                        512 * mib,
                    ),
                    // Fits with unheld context + staging.
                    quota(
                        gpu_slack,
                        Some("dep"),
                        Some(90 * gib),
                        88 * gib,
                        None,
                        300 * mib,
                        512 * mib,
                    ),
                    // Another deployment on the same host: ignored.
                    quota(
                        gpu_other_dep,
                        Some("other"),
                        Some(90 * gib),
                        90 * gib,
                        None,
                        300 * mib,
                        512 * mib,
                    ),
                    // No quota limit: ignored.
                    quota(
                        gpu_no_limit,
                        Some("dep"),
                        None,
                        90 * gib,
                        None,
                        300 * mib,
                        512 * mib,
                    ),
                ],
                host_storage: storage::protocol::HostStorage::default(),
                tasks: Vec::new(),
            },
            proto::admin::NodeUsage {
                host: "host-b".to_owned(),
                quotas: vec![quota(
                    gpu_non_peer,
                    Some("dep"),
                    Some(90 * gib),
                    90 * gib,
                    None,
                    300 * mib,
                    512 * mib,
                )],
                host_storage: storage::protocol::HostStorage::default(),
                tasks: Vec::new(),
            },
        ];

        let peers = BTreeSet::from(["host-a".to_owned()]);
        let devices = transfer_deficit_devices(&reports, "dep", &peers);
        assert_eq!(devices, BTreeMap::from([(gpu_deficit, 1)]));
    }
}

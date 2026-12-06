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
use super::replica::{ControlThrottle, Ended, EpochTarget, Replica, apply_program, take};
use super::replicas::Replicas;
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
use hlse_core::updater as core;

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

/// Has the engines the program update `number` asks programs of take them, the target's being
/// `target`, until the update ends or goes on as a generation's: the replicas' engines while it
/// is in flight, the restores it asks once it turned back (an update abandoned or rolled back
/// while a replica's build was in flight restores that replica when the build lands, after its
/// phase already ended), and the parked standbys its commit asks to install the target's
/// program. Each program's end is given to the updater, which decides the update from them; the
/// change's converger follows the update's phases as it follows every update's.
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
        // The update stays the updater's active one, whatever its phase, until no program it
        // asked is in flight: an abandoned or rolled-back update still awaits the restore of a
        // replica whose build ended after it turned back, which only this taker issues. Once it
        // is no longer active (or went on as a generation's) it asks nothing more, and the
        // programs its end asked of the standbys were taken above.
        if !updates.swaps_program(number) {
            return;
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
/// `StorageTag::TransferContext` or `StorageTag::Staging`.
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
                .any(|r| r.tag == storage::StorageTag::TransferContext);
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

/// The fraction of every GPU of `deployment` an epoch update lends its quota for the time its
/// targets load beside the serving epoch: the least, over the GPUs `reports` name, of what the
/// device holds free outside every quota on it, less what a target that states `target` of the
/// GPU raises the quota's limit by first. Each GPU's free memory is NVML's at the reports
/// (`NodeUsage::devices`); what each quota of the GPU leaves of its limit is memory it may still
/// take, and the Transfer Server's context and stagings are counted whether it holds them or not
/// (`division::transfer_headroom`'s rule). Zero when a GPU states no memory or no limit: the
/// update then lends nothing, and its targets load in the quota alone. Rounded down to a
/// thousandth, so a rank's stated fraction never passes what was measured.
pub(crate) fn lendable(reports: &[proto::admin::NodeUsage], deployment: &str, target: f64) -> f64 {
    let mut lent: Option<f64> = None;
    for report in reports {
        for quota in report
            .quotas
            .iter()
            .filter(|quota| quota.deployment.as_deref() == Some(deployment))
        {
            let (Some(limit), Some(memory)) = (
                quota.limit,
                report.devices.iter().find(|device| device.gpu == quota.gpu),
            ) else {
                return 0.0;
            };
            if memory.total == 0 {
                return 0.0;
            }
            // What every quota of the GPU may still take of its limit lies inside the quotas.
            let inside: u64 = report
                .quotas
                .iter()
                .filter(|other| other.gpu == quota.gpu)
                .map(|other| {
                    let held_context = other
                        .reservations
                        .iter()
                        .any(|reservation| reservation.tag == storage::StorageTag::TransferContext);
                    let headroom = if held_context {
                        0
                    } else {
                        other.transfer_context
                    }
                    .saturating_add(other.transfer_staging);
                    other.limit.map_or(0, |limit| {
                        limit.saturating_sub(other.usage().saturating_add(headroom))
                    })
                })
                .sum();
            let total = memory.total as f64;
            let outside = memory.free.saturating_sub(inside) as f64 / total;
            // A target that states more of the GPU than the limit raises it by that first.
            let raised = (target - limit as f64 / total).max(0.0);
            let gpu = (outside - raised).max(0.0);
            lent = Some(lent.map_or(gpu, |lent| lent.min(gpu)));
        }
    }
    lent.map_or(0.0, |lent| (lent * 1000.0).floor() / 1000.0)
}

/// Why an epoch update cannot take `options`, by the option's name: the switch hands every
/// request of the previous epoch over to its targets at one step boundary (`docs/admin.md`,
/// "Switching"), and a share below one would have the previous epoch serve on beside the targets
/// into the trial. `None` when the update takes them.
pub(crate) fn beside_refusal(options: &crate::config::UpdateConfig) -> Option<String> {
    if options.share < 1.0 {
        return Some(format!(
            "update_config.share = {} has the previous epoch serve on beside the targets, and an \
             epoch update hands every request over at one step boundary: state 1",
            options.share
        ));
    }
    None
}

/// An epoch update's target's predecessor: the engine of epoch `epoch` whose replica serves
/// `config`, with the modules it serves (`Predecessor::builtins`), the packages of that committed
/// configuration as its engines take them (`crate::config::engine_config`), and its SDK ABI
/// identity (`Predecessor::abi_identity`). A configuration no package was read for names the empty
/// built-in packages, so no modules. When the predecessor engine did not report `abi_identity`
/// (an earlier engine build), it matches this daemon's SDK ABI only when `served_build` names this
/// daemon's own build; otherwise `abi_identity` is left empty so the target skips pre-opening and
/// formats migrated continuation sessions with its own processor. Nothing is lent yet.
pub(crate) fn predecessor_serving(
    epoch: u64,
    config: &Config,
    served_build: Option<&str>,
    abi_identity: Option<&str>,
) -> proto::request::wire::Predecessor {
    let builtins = config.builtins.clone().unwrap_or_default();
    let abi_identity = match abi_identity {
        Some(id) if !id.is_empty() => id.to_owned(),
        _ if served_build.is_none_or(|b| b.is_empty() || b == compile::sysroot::engine_build()) => {
            hlse::abi::IDENTITY.to_owned()
        }
        _ => String::new(),
    };
    proto::request::wire::Predecessor {
        epoch,
        lent: 0.0,
        builtins: builtins.directory,
        builtins_digest: builtins.digest,
        package: config
            .package
            .as_ref()
            .map(|package| package.directory.clone()),
        package_digest: config
            .package
            .as_ref()
            .map(|package| package.digest.clone())
            .unwrap_or_default(),
        abi_identity,
    }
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

    /// Whether the serving epoch's engines run another build than the engines this daemon's
    /// image starts (`compile::sysroot::engine_build`).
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
        let floor = live_epochs
            .iter()
            .chain(dead_epochs.iter())
            .copied()
            .max()
            .unwrap_or(0);
        let target_epoch = self.epochs.allocate_epoch(floor);
        let launches = epoch_launches(&engine_config, target_epoch, revision).map_err(refused)?;
        if launches.len() != replicas.len() {
            return Err(UpdateError::Refused(format!(
                "cannot recover {} closed replica(s) into {} target replica(s)",
                replicas.len(),
                launches.len()
            )));
        }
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

        // The closed replicas' ranks start on the GPUs holding the weights their hosts retain
        // ([`placement`]), unless the target states their devices.
        let placed = if placement::states_devices(target) {
            placement::Placement::default()
        } else {
            let closed: Vec<_> = replicas
                .iter()
                .zip(&launches)
                .filter(|(replica, _)| replica.client().is_none())
                .map(|(_, args)| args.clone())
                .collect();
            placement::place(&control, &closed).await?
        };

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
            placed.apply(&mut args.engine_config);
            let ordinal = u64::try_from(replica.ordinal()).unwrap_or(u64::MAX);
            starts.insert(ordinal, (Arc::clone(replica), args));
        }
        if starts.is_empty() {
            return Ok(false);
        }
        let closed = starts.len();
        let mut next = deployment(target)?;
        placed.apply(&mut next.engine);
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
            Update::generation(number, next.clone(), serving, group, nodes, options.trial)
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
        mut next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
    ) -> Result<Convergence, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        if let Some(reason) = beside_refusal(options) {
            return Err(UpdateError::Refused(reason));
        }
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

        // The target's engines map the weights the serving epochs retain only where those
        // epochs are published: each committed epoch a replica serves is published on its
        // world's hosts before any target engine starts, whichever image started or adopted
        // the world ([`super::replica::publish_committed`]). A host that refuses fails the
        // update before it starts anything, rather than leaving its targets to publish every
        // weight again beside the serving ones.
        let served: Vec<_> = replicas
            .iter()
            .filter_map(|replica| replica.served())
            .collect();
        let (publishing, epochs) = (Arc::clone(&control), Arc::clone(&self.epochs));
        tokio::task::spawn_blocking(move || {
            served.iter().try_for_each(|served| {
                super::replica::publish_committed(&publishing, &epochs, served)
                    .map(drop)
                    .with_context(|| format!("publishing serving epoch {}", served.epoch))
            })
        })
        .await
        .map_err(|error| UpdateError::Failed(anyhow::anyhow!("{error}")))?
        .map_err(refused)?;

        let target_epoch = self.epochs.allocate_epoch(serving.number());

        let mut engine = prepare_engine(
            target,
            &Stated::from_paths(Vec::new()),
            checkpoints,
            installed_media,
        )
        .map_err(refused)?;
        // The target's ranks run on the GPUs already holding their weights ([`placement`]),
        // unless the target states their devices: the launches, the epoch's record and the
        // update's target all carry the placed devices.
        if !placement::states_devices(target) {
            let numbered = epoch_launches(&engine, target_epoch, revision).map_err(refused)?;
            let placed = placement::place(&control, &numbered).await?;
            placed.apply(&mut engine);
            placed.apply(&mut next.engine);
        }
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
        // Each target succeeds the engine of the replica it replaces, or the serving epoch where
        // it replaces none, and names the modules that engine serves: the requests it drains to
        // the target name the processor of those modules, which the target opens before it parks.
        let predecessors: Vec<proto::request::wire::Predecessor> = starting
            .iter()
            .map(|(index, _)| {
                let replica = replicas.get(*index);
                let predecessor = replica.unwrap_or(&replicas[0]);
                let served = predecessor.served();
                let epoch = replica
                    .and_then(|replica| replica.served().map(|s| s.epoch))
                    .unwrap_or(serving.number());
                let served_build = served.as_ref().map(|s| s.engine_config.executable.as_str());
                let client = predecessor.client();
                let abi_identity = client.as_ref().and_then(|c| c.abi_identity());
                predecessor_serving(epoch, &predecessor.config(), served_build, abi_identity)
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

        // Each moved serving engine ends its shadow sandbox before the lend is measured and any
        // target starts, and answers once the sandbox's processes exited: the targets' starts and
        // sandboxes take the device memory it held, which the lend then counts free. Every path
        // out of the update but its commit, whose predecessors exit, releases the holds again
        // (`follow_epoch`, or the holds' drop on a return before the update is applied).
        let shadows = ShadowHolds::hold(
            moved
                .iter()
                .filter_map(|index| replicas.get(*index)?.client())
                .collect(),
        )
        .await?;

        // The targets load, divide and warm up beside the serving epoch in the device memory
        // outside the quota, which the update lends the quota: each target states its own
        // fraction with the lent one (`Predecessor::lent`), and the serving engines state the
        // lend beside their shares below. No KV cache grows into a lend. A target settles once
        // its predecessor exited and returns the lend once its cache fits its own share, at its
        // settle or at its first grow after the commit retired its predecessor's storage; a
        // rollback ends the serving engines' lend again.
        let target_fraction = engine
            .parallel
            .worker_groups
            .iter()
            .filter_map(|group| group.mem_fraction_static)
            .fold(engine.mem_fraction_static, f64::max);
        let measuring = Arc::clone(&control);
        let lent =
            match tokio::task::spawn_blocking(move || measuring.node_op(NodeOp::MemoryReports))
                .await
            {
                Ok(Ok(crate::engine::control::NodeReply::StorageReports(reports))) => {
                    lendable(&reports, control.deployment(), target_fraction)
                        .min(1.0 - target_fraction)
                        .max(0.0)
                }
                Ok(Ok(other)) => {
                    warn!(
                        ?other,
                        "the GPUs' memory came back as another reply: nothing is lent"
                    );
                    0.0
                }
                Ok(Err(error)) => {
                    warn!(
                        error = format!("{error:#}"),
                        "the GPUs' memory could not be read: nothing is lent"
                    );
                    0.0
                }
                Err(error) => {
                    warn!(%error, "reading the GPUs' memory did not complete: nothing is lent");
                    0.0
                }
            };
        info!(
            epoch = target_epoch,
            lent,
            "the update lends the quota this fraction of each GPU, which its devices hold free \
             outside every quota, until each target's KV cache fits its own share"
        );

        let mut launches = Vec::new();
        let mut targets = Vec::with_capacity(worlds.len());
        let mut weight_peer_hosts = BTreeSet::new();
        for ((args, _, numbers), predecessor) in worlds.into_iter().zip(&predecessors) {
            let mut parked = args.clone();
            parked.predecessor = Some(proto::request::wire::Predecessor {
                lent,
                ..predecessor.clone()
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

        // Each moved serving replica states the lend beside its shares, so its limit reaches the
        // target's fraction with the lent one, as its targets state it, and the Storage Server's
        // quota bound (`QuotaBound`), whose limit is the least any epoch states, holds the
        // targets beside the serving epoch; its KV cache keeps to its shares (`ResizeCache::lent`).
        // Every path out of the update but its commit ends the serving lend again
        // (`follow_epoch`); a commit retires the serving epoch's statement, and each target
        // returns its own lend once its KV cache fits its share.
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
            // The serving engine keeps its shares, which its KV cache fills, and states the lend
            // beside them: the most any of its shares must rise by to reach its target's share
            // with the update's lend, which its cache never grows into.
            let raised_dep = prev_dep.max((engine.mem_fraction_static + lent).min(1.0));
            let mut serving_lent = raised_dep - prev_dep;
            for (group_id, frac) in &prev_groups {
                let target_group_frac = engine
                    .parallel
                    .worker_groups
                    .iter()
                    .find(|g| g.id.0 == *group_id)
                    .and_then(|g| g.mem_fraction_static)
                    .unwrap_or(engine.mem_fraction_static);
                let target_group_frac = (target_group_frac + lent).min(1.0);
                serving_lent = serving_lent.max(target_group_frac - frac);
            }
            if serving_lent > 0.0 {
                client
                    .operate(EngineOp::LowerFractions {
                        deployment: prev_dep,
                        groups: prev_groups.clone(),
                        lent: serving_lent,
                    })
                    .await
                    .map_err(|error| {
                        UpdateError::Failed(anyhow::anyhow!(
                            "raising the serving replica's GPU fraction limit before epoch start: {error}"
                        ))
                    })?;
                info!(
                    replica = replica.ordinal(),
                    share = prev_dep,
                    lent = serving_lent,
                    "the serving replica states the update's lend beside its share, which its KV \
                     cache keeps to"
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
            serving,
            crate::engine::control::ENGINE_GROUP.to_owned(),
            nodes,
            EpochSwitch {
                epoch: target_epoch,
                record,
                launches,
                recompute: options.in_flight == InFlight::Recompute,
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
                                lent: 0.0,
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
            held_shadows: shadows.keep(),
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

    /// Spawns the background task that decides the room an engine's start asks for in its GPUs'
    /// quotas ([`Self::make_room`]), until `stop` is cancelled.
    ///
    /// Asks for disjoint GPUs run concurrently, while asks that touch the same GPU serialize on
    /// per-GPU locks acquired in sorted UUID order to prevent deadlock.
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
                            "the leader made the room an update's load asked for"
                        ),
                        Err(reason) => warn!(
                            update = wanted.update(),
                            host = %wanted.host(),
                            launch = wanted.launch(),
                            %reason,
                            "the leader refused the room an update's load asked for"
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

    /// Makes the room `wanted` asks for, or refuses it. A recovery's start, which no serving
    /// epoch stands beside, takes it from the storage of the closed epochs the recovery retained
    /// ([`RecoveryRoom::make`]).
    ///
    /// Every other ask is refused: no serving engine gives back any of its KV cache for an update.
    /// An epoch update's target loads beside the serving epoch in the device memory the update
    /// lends the quota ([`lendable`]) and settles only once its predecessor exited, and a
    /// generation takes the standing update room its ranks hold from their start
    /// (`docs/architecture.md`, "Memory across an update"), so a graph is never instantiated over
    /// memory a KV cache gave back and serving never pauses to give it back. The refusal abandons
    /// the update, which states it with the GPUs and bytes asked for.
    async fn make_room(&self, wanted: &core::Room) -> Result<(), String> {
        if let Some(recovery) = self.recovery_room.of(wanted.update()) {
            let control = self
                .replicas()
                .first()
                .and_then(|replica| replica.control())
                .ok_or_else(|| "this leader starts no engine of its own".to_owned())?;
            return recovery.make(control, wanted.host()).await;
        }
        Err(
            "the update's load does not fit beside the serving epoch in the quota and the device \
             memory the update lent it, and no serving engine gives back its KV cache for an \
             update"
                .to_owned(),
        )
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

mod follow;
mod placement;
/// The serving engines whose shadow sandboxes an epoch update holds ended while it prepares
/// (`EngineOp::HoldShadow`), so its targets start in the device memory the sandboxes held.
/// Dropped while it still holds engines (the update returned before it was applied), it releases
/// each hold on a task of its own; an applied update takes the engines ([`Self::keep`]), and its
/// follower releases them when the update ends with them serving on.
struct ShadowHolds {
    engines: Vec<Arc<EngineClient>>,
}

impl ShadowHolds {
    /// Holds the sandbox of each of `engines` ended, every hold answered once that engine's
    /// sandbox exited.
    ///
    /// # Errors
    ///
    /// An engine that does not answer its hold: the update fails, as its targets would start
    /// beside a sandbox whose device memory it cannot count on, and every hold is released.
    async fn hold(engines: Vec<Arc<EngineClient>>) -> Result<Self, UpdateError> {
        let holds = Self { engines };
        let answers = futures::future::join_all(
            holds
                .engines
                .iter()
                .map(|engine| engine.operate(EngineOp::HoldShadow { held: true })),
        )
        .await;
        if let Some(reason) = answers.into_iter().find_map(Result::err) {
            return Err(UpdateError::Failed(anyhow::anyhow!(
                "a serving engine did not end its shadow sandbox before the update's targets \
                 start: {reason}"
            )));
        }
        Ok(holds)
    }

    /// The engines held, which the update's follower releases ([`release_shadow`]).
    fn keep(mut self) -> Vec<Arc<EngineClient>> {
        std::mem::take(&mut self.engines)
    }
}

impl Drop for ShadowHolds {
    fn drop(&mut self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        for engine in self.engines.drain(..) {
            runtime.spawn(async move { release_shadow(&engine).await });
        }
    }
}

/// Releases the hold of `engine`'s shadow sandbox, which the engine then starts again: the update
/// that held it ended with the engine serving on. An engine that does not answer serves on
/// without a sandbox until its next start.
pub(super) async fn release_shadow(engine: &EngineClient) {
    if let Err(error) = engine.operate(EngineOp::HoldShadow { held: false }).await {
        warn!(%error, "a serving engine did not start its shadow sandbox again");
    }
}

#[cfg(test)]
mod tests;

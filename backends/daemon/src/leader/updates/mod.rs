//! Configuration change entry and update followers for [`Leader`] and [`Replica`].
//!
//! One change of the deployment's configuration is compared option by option
//! ([`proto::reload::changes`]) and executed as its declared effects:
//! - the daemon's own startup-only options: an exec of the daemon, whose next image applies the
//!   rest;
//! - an epoch (engines of another build, build configuration, checkpoint) or replaced Storage
//!   Server: an update in its epoch form, target engines started beside the serving ones;
//! - an edit of host code alone in the modules (the root package's or the built-in packages': a
//!   `Schedule`, `Handler`, `Controller`, `Processor`, `KvConnector` or `Probe`, in whichever crate
//!   it lies), which leaves every module's device slice and the device probes as they were: an
//!   update in its program form, each replica's engine taking the program at its next step
//!   boundary (`UpdateKind::Program`), the updater deciding from each replica's end whether the
//!   update commits or every replica is restored;
//! - any other change of the modules (code a `Model`, `Kernel`, `Runner` or `Tier` reaches, a
//!   kernel source, a probe of another device function) or of graph options: an update in its
//!   generation form, inside the serving engines;
//! - step options: in place, at the engines' next step or immediately in the daemon.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use proto::admin::{EpochStatus, InFlight, Stage};
use proto::config::EngineConfig;
use proto::reload::{Reload as _, UpdateKind, UpdateKinds};
use tokio::sync::watch;
use tracing::{info, warn};

use super::Leader;
use super::experts;
use super::prepare::{
    Checkpoints, deployment, epoch_hosts, epoch_launches, installed_media, prepare_engine,
    replica_configs, stats_sink,
};
use super::replica::{Ended, EpochTarget, FractionBoosts, Replica, apply_program, take};
use super::replicas::Replicas;
use super::wal::Wal;
use crate::config::{Config, ExplicitKeys};
use crate::engine::client::{EngineClient, EngineOp, EngineReply, Program};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp, NodeReply};
use crate::epoch::Epoch;
use crate::updates::UpdateError;
use crate::updates::change::{ApplyKind, Rollout, Serving};
use crate::updates::interference::{InterferenceBaseline, control as throttle_control};
use crate::updates::observe::{
    Observer, Trial, TrialBaseline, controller_options, span as observe_span,
};
use crate::updates::update;
use hlse_core::updater::{self as core, Node};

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
        .any(|change| change.effect == UpdateKind::Generation)
}

/// Whether `target`'s graphs are captured otherwise than `serving`'s.
fn graphs_move(serving: &EngineConfig, target: &EngineConfig) -> bool {
    serving.graph_options() != target.graph_options()
}

/// The option paths of a generation's modules: the deployment's package and the built-in
/// packages.
const MODULES: [&str; 2] = ["package", "builtins"];

/// Whether `target`'s modules, the built-in packages' or the deployment's, differ from
/// `serving`'s: the one change of a generation's options that may change which weights the model
/// reads, and so the epoch's weights ([`Leader::modules_need_epoch`]). The other options a
/// generation takes (the buckets, the candidates, the drafts and the drafter) change no weight
/// of the serving checkpoint: a drafter's weights load beside it.
fn modules_move(serving: &EngineConfig, target: &EngineConfig) -> bool {
    serving.builtins != target.builtins || serving.package != target.package
}

/// Whether moving from `serving` to `target` may be a program ([`UpdateKind::Program`]): the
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
    let modules = |config: &EngineConfig| (Arc::clone(&config.builtins), config.package.clone());
    let kernels = |config: &EngineConfig| {
        (
            config.builtins.kernels.clone(),
            // Treat a root package with zero kernel sources identically to `package = None` so
            // switching between a host-only package (e.g., a custom PD schedule) and the built-in
            // schedule stays on the `UpdateKind::Program` fast path instead of escalating to a full
            // generation + sanitizer update.
            config
                .package
                .as_ref()
                .map(|package| package.kernels.clone())
                .filter(|kernels| !kernels.is_empty()),
        )
    };
    let graphs = |config: &EngineConfig| {
        let mut options = config.graph_options();
        options.package = None;
        options.builtins = Default::default();
        options
    };
    changes
        .iter()
        .filter(|change| change.effect == UpdateKind::Generation)
        .all(|change| MODULES.contains(&change.path.as_str()))
        && modules(serving) != modules(target)
        && kernels(serving) == kernels(target)
        && graphs(serving) == graphs(target)
}

/// The target's program with the modules the first replica's engine built of it, once built.
type Built = Arc<std::sync::Mutex<Option<Program>>>;

/// How long the retention of closed epochs' weights may take: each engine's stop, then each
/// host's retention.
/// Upper bound for waiting on weight retention to settle: derived at compile time from
/// `effects::KEEP_BOUND` (per-host weight retention) plus `effects::STOP_BOUND` (engine stop).
const RETAIN_BOUND: Duration = Duration::from_secs(
    crate::updates::effects::KEEP_BOUND.as_secs() + crate::updates::effects::STOP_BOUND.as_secs(),
);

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

/// Whether `client`'s world holds the engine of launch number `launch`.
fn holds(client: &EngineClient, launch: u64) -> bool {
    client.engine() == Some(launch)
        || client
            .processes()
            .iter()
            .any(|process| process.launch == launch)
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
            replicate_built_modules(replicas, &replica, target).await;
            Ended::Swapped(program)
        }
        Ok(None) => {
            replicate_built_modules(replicas, &replica, target).await;
            Ended::Declined(program)
        }
        Err(reason) => Ended::Failed(program, reason),
    }
}

/// Has every host of `client`'s world (its scheduler node's and each peer's) hold the source of
/// `target`'s module and every kernel source of `target`'s packages, through `control`, as a
/// launch's host does before the launch starts (`EngineControl::hold_source`); a host that
/// holds them already keeps its copy. The hosts are asked at once, and the first refusal refuses
/// the change, naming its host.
///
/// # Errors
///
/// A host's node refuses or does not answer the copy, or a copy's task panics.
async fn hold_sources(
    control: &Arc<EngineControl>,
    client: &EngineClient,
    target: &EngineConfig,
) -> Result<(), UpdateError> {
    let hosts: std::collections::BTreeSet<String> = client
        .processes()
        .into_iter()
        .map(|process| process.host)
        .collect();
    let mut copies = tokio::task::JoinSet::new();
    for host in hosts {
        let control = Arc::clone(control);
        let (package, builtins) = (target.package.clone(), Arc::clone(&target.builtins));
        copies.spawn_blocking(move || {
            control
                .hold_source(&host, (package.as_deref(), &builtins))
                .with_context(|| {
                    format!(
                        "giving {host} the target's sources before asking which weights its \
                         modules read"
                    )
                })
        });
    }
    while let Some(copied) = copies.join_next().await {
        copied
            .map_err(|error| UpdateError::Failed(anyhow::anyhow!("a source copy failed: {error}")))?
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
    }
    Ok(())
}

/// Replicates the sealed `.wasm` + `.slice` artifacts that the building replica just compiled on
/// the leader host to every other host holding a replica or standby, over the daemon supervision
/// link (never sharing the engine token-event link). Failures are logged and ignored so sibling
/// hosts can fall back to compiling from their `CopySource` tree.
async fn replicate_built_modules(
    replicas: &[Arc<Replica>],
    builder: &Arc<Replica>,
    target: &Program,
) {
    let Some(control) = builder.control() else {
        return;
    };
    let leader_host = control.host();
    let mut remote_hosts = std::collections::BTreeSet::new();
    for replica in replicas {
        if let Some(served) = replica.served()
            && !served.host.is_empty()
            && served.host != leader_host
        {
            remote_hosts.insert(served.host);
        }
        if let Some(client) = replica.client() {
            for process in client.processes() {
                if !process.host.is_empty() && process.host != leader_host {
                    remote_hosts.insert(process.host);
                }
            }
        }
        if let Some((host, _, _)) = replica.standby_engine()
            && !host.is_empty()
            && host != leader_host
        {
            remote_hosts.insert(host);
        }
    }
    if remote_hosts.is_empty() {
        return;
    }

    let mut digests = Vec::new();
    if !target.builtins.digest.is_empty() {
        digests.push(target.builtins.digest.clone());
    }
    if let Some(package) = &target.package
        && !package.digest.is_empty()
    {
        digests.push(package.digest.clone());
    }
    if digests.is_empty() {
        return;
    }

    let mut tasks = tokio::task::JoinSet::new();
    for host in remote_hosts {
        let control = Arc::clone(&control);
        let digests = digests.clone();
        tasks.spawn_blocking(move || (host.clone(), control.copy_modules(&host, &digests)));
    }
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((host, Err(error))) => {
                warn!(
                    host = %host,
                    %error,
                    "failed to replicate compiled modules to sibling host; sibling will compile from source"
                );
            }
            Err(error) => {
                warn!(%error, "compiled module replication task panicked");
            }
            Ok((_, Ok(()))) => {}
        }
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
    wal: Arc<Wal>,
    number: u64,
    target: Program,
    built: Built,
) {
    let mut phases = updates.watch();
    let mut requests = updates.watch_requests();
    // Serialize program swaps and rollback restores strictly FIFO per target launch while
    // allowing distinct replicas/launches to execute concurrently.
    let mut lanes: BTreeMap<u64, tokio::sync::mpsc::UnboundedSender<core::Program>> =
        BTreeMap::new();
    loop {
        requests.borrow_and_update();
        let serving = replicas.list();
        for program in updates.programs(|program| of_update(&serving, program)) {
            let launch = program.launch();
            let sender = lanes.entry(launch).or_insert_with(|| {
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<core::Program>();
                let (replicas, updater) = (Arc::clone(&replicas), Arc::clone(&updates));
                let (target, built) = (target.clone(), Arc::clone(&built));
                tokio::spawn(async move {
                    while let Some(program) = rx.recv().await {
                        let serving = replicas.list();
                        let ended = take_program(&serving, &target, &built, program).await;
                        updater.done(ended.input());
                    }
                });
                tx
            });
            if let Err(unsent) = sender.send(program) {
                let program = unsent.0;
                let (serving, updater) = (replicas.list(), Arc::clone(&updates));
                let (target, built) = (target.clone(), Arc::clone(&built));
                tokio::spawn(async move {
                    let ended = take_program(&serving, &target, &built, program).await;
                    updater.done(ended.input());
                });
            }
        }
        // The update stays the updater's active one, whatever its phase, until no program it
        // asked is in flight: an abandoned or rolled-back update still awaits the restore of a
        // replica whose build ended after it turned back, which only this taker issues. Once it
        // is no longer active (or went on as a generation's) it asks nothing more, and the
        // programs its end asked of the standbys were taken above.
        if !updates.swaps_program(number) {
            if updates.phase_of(number) == Some(Stage::Committed) {
                let epoch = replicas.advance_program_epoch();
                let active = wal.clear_decodes_and_snapshot_active();
                replicas.reevaluate_transfers(epoch, &wal, active).await;
            }
            return;
        }
        tokio::select! {
            changed = requests.changed() => {
                if changed.is_err() {
                    return;
                }
            }
            changed = phases.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
    }
}

/// Returns whether every live surviving replica (those not in `recovered_ordinals`) already runs
/// the exact resolved engine configuration planned in `target_launches` and no daemon-level
/// control change requires updating surviving replicas.
///
/// Normalizes shorthand `parallel.tensor_parallel_size` before comparing so materializing a
/// shorthand config into explicit `worker_groups` during failover does not needlessly restart
/// healthy sibling replicas.
fn surviving_replicas_match(
    replicas: &[Arc<Replica>],
    recovered_ordinals: &std::collections::BTreeSet<u64>,
    target_launches: &[proto::config::EngineArgs],
    current: &Config,
    target: &Config,
) -> bool {
    if current.controls.paused != target.controls.paused
        || current.controls.asleep != target.controls.asleep
        || current.controls.flush != target.controls.flush
        || current.service.migration != target.service.migration
    {
        return false;
    }
    replicas
        .iter()
        .zip(target_launches)
        .all(|(replica, launch)| {
            let ordinal = u64::try_from(replica.ordinal()).unwrap_or(u64::MAX);
            if recovered_ordinals.contains(&ordinal) {
                return true;
            }
            replica.served().is_some_and(|served| {
                same_replica_engine_config(&served.engine_config, &launch.engine_config)
            })
        })
}

/// Compares two per-replica resolved [`proto::config::EngineConfig`] values ignoring shorthand
/// placement fields (`parallel.tensor_parallel_size` and `device`, since `worker_groups` already
/// carries every rank's resolved host, device, and queue depth).
fn same_replica_engine_config(
    served: &proto::config::EngineConfig,
    target: &proto::config::EngineConfig,
) -> bool {
    let mut left = served.clone();
    let mut right = target.clone();
    left.parallel.tensor_parallel_size = std::num::NonZeroUsize::MIN;
    right.parallel.tensor_parallel_size = std::num::NonZeroUsize::MIN;
    left.device = proto::config::DeviceConfig::default();
    right.device = proto::config::DeviceConfig::default();
    left == right
}

/// Whether `changes` move a step value the schedulers read from their next step's snapshot.
fn tunes(changes: &[proto::reload::Change]) -> bool {
    changes
        .iter()
        .any(|change| change.effect == UpdateKind::Step && !is_daemon_step(&change.path))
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
    warm_sampled: bool,
    active_rows: u32,
) -> proto::request::wire::Predecessor {
    let builtins = config.engine.builtins.clone().unwrap_or_default();
    let abi_identity = match abi_identity {
        Some(id) if !id.is_empty() => id.to_owned(),
        _ if served_build.is_none_or(|b| b.is_empty() || b == builder::sysroot::engine_build()) => {
            hlse::abi::IDENTITY.to_owned()
        }
        _ => String::new(),
    };
    proto::request::wire::Predecessor {
        epoch,
        builtins: builtins.directory,
        builtins_digest: builtins.digest,
        package: config
            .engine
            .package
            .as_ref()
            .map(|package| package.directory.clone()),
        package_digest: config
            .engine
            .package
            .as_ref()
            .map(|package| package.digest.clone())
            .unwrap_or_default(),
        abi_identity,
        warm_sampled,
        active_rows,
        precopy_targets: Vec::new(),
    }
}

/// Finds the union-find root of `node` with path halving.
fn find_root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// The ordered scheduler ordinals (`precopy_targets`) assigned to each starting target engine in
/// `starting`, matching the device-overlap scoping of `BufferPool::owners_of`.
///
/// Each target engine opens one buffer-pool session on `parallel.engine_host`'s Storage Server and
/// receives owners from every predecessor serving group on that same Storage Server whose ranks
/// share at least one `(host, device)` with any serving group of the target engine. Giving every
/// starting scheduler on a host the same flat list double-shards whenever a predecessor's serving
/// groups partition the host's GPUs across separate target engines (for example `DEP4 -> DP4`,
/// `DP2TP2 -> DP4`, `DP2TP4 -> DP4TP2`, or `DP4TP2 -> DP8`), dropping every owner hashed to a
/// sibling target whose `owners_of` listing never includes that predecessor group.
///
/// On each Storage Server (`engine_host`), two starting target engines share predecessor owners if
/// and only if they lie in the same connected component of the bipartite overlap graph between
/// starting target engines (represented by the union of their serving groups' `(host, device)`
/// ranks) and serving predecessor groups (each represented by its own `(host, device)` ranks). Each
/// target engine receives the sorted scheduler ordinals of its connected component, which reduces
/// to its own scheduler ordinals when it overlaps no predecessor serving group.
fn precopy_targets_for(
    serving: &[EngineConfig],
    starting: &[(usize, proto::config::EngineArgs)],
) -> Result<Vec<Vec<u32>>, UpdateError> {
    let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));

    let mut own_ordinals: Vec<Vec<u32>> = Vec::with_capacity(starting.len());
    let mut target_devices: Vec<BTreeSet<(&str, proto::config::RankDevice)>> =
        Vec::with_capacity(starting.len());
    let mut targets_by_host: BTreeMap<&str, Vec<usize>> = BTreeMap::new();

    for (pos, (_, args)) in starting.iter().enumerate() {
        let parallel = &args.engine_config.parallel;
        let count =
            u32::try_from(parallel.data_parallel_size.get()).map_err(|e| refused(e.into()))?;
        let mut ordinals = Vec::with_capacity(count as usize);
        for local in 0..count {
            ordinals.push(args.scheduler_ordinal(local).map_err(refused)?);
        }
        let devices: BTreeSet<(&str, proto::config::RankDevice)> = parallel
            .worker_groups
            .iter()
            .filter(|group| group.role.serves_requests())
            .flat_map(|group| group.ranks.iter())
            .map(|rank| (rank.host.as_str(), rank.device))
            .collect();

        own_ordinals.push(ordinals);
        target_devices.push(devices);
        targets_by_host
            .entry(parallel.engine_host.as_str())
            .or_default()
            .push(pos);
    }

    // Group serving predecessor groups by their Storage Server host (`engine_host`), keeping each
    // serving group distinct so a multi-scheduler engine (such as DEP4) exposes one device set per
    // BufferPool group rather than one host-wide union.
    let mut pred_groups_by_host: BTreeMap<&str, Vec<BTreeSet<(&str, proto::config::RankDevice)>>> =
        BTreeMap::new();
    for config in serving {
        let entry = pred_groups_by_host
            .entry(config.parallel.engine_host.as_str())
            .or_default();
        for group in config
            .parallel
            .worker_groups
            .iter()
            .filter(|group| group.role.serves_requests())
        {
            let devices: BTreeSet<(&str, proto::config::RankDevice)> = group
                .ranks
                .iter()
                .map(|rank| (rank.host.as_str(), rank.device))
                .collect();
            if !devices.is_empty() {
                entry.push(devices);
            }
        }
    }

    let mut parent: Vec<usize> = (0..starting.len()).collect();
    for (host, target_indices) in &targets_by_host {
        let Some(pred_groups) = pred_groups_by_host.get(host) else {
            continue;
        };
        for pred_devices in pred_groups {
            let mut first_overlapping: Option<usize> = None;
            for &pos in target_indices {
                if !target_devices[pos].is_disjoint(pred_devices) {
                    match first_overlapping {
                        Some(first) => {
                            let ra = find_root(&mut parent, first);
                            let rb = find_root(&mut parent, pos);
                            if ra != rb {
                                parent[rb] = ra;
                            }
                        }
                        None => first_overlapping = Some(pos),
                    }
                }
            }
        }
    }

    let mut component_ordinals: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (pos, ordinals) in own_ordinals.iter().enumerate() {
        let root = find_root(&mut parent, pos);
        component_ordinals
            .entry(root)
            .or_default()
            .extend(ordinals.iter().copied());
    }
    for ordinals in component_ordinals.values_mut() {
        ordinals.sort_unstable();
        ordinals.dedup();
    }

    Ok((0..starting.len())
        .map(|pos| {
            let root = find_root(&mut parent, pos);
            component_ordinals[&root].clone()
        })
        .collect())
}

/// Each of `replicas` as an epoch change sides it ([`Rollout::of`]): the launch its engine serves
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
            .map(|(_, process)| process.launch)
            .ok_or_else(|| {
                UpdateError::Refused("no engine holds its world's first rank".to_owned())
            })?;
        for (rank, process) in placed {
            let scopes = crate::engine::control::host_scopes(&config, &process.host);
            nodes.push(update::node(
                process.host,
                rank,
                process.launch,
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

/// The launch numbers of `client`'s world, the scheduler node's first.
fn launches(client: &EngineClient) -> Vec<u64> {
    client
        .processes()
        .into_iter()
        .map(|process| process.launch)
        .collect()
}

impl Leader {
    /// Changes the deployment to `target`, whose package states `stated` and whose checkpoints
    /// resolved to `checkpoints`, as operation `number` of revision `revision`. Every engine the
    /// change launches opens the resolved checkpoints: nothing is resolved again.
    ///
    /// A change that starts an update (`ApplyKind::Update`) renames the deployment to the
    /// target's served name once that update commits; one that converges in place renames it at
    /// once.
    pub(crate) async fn apply(
        &self,
        target: Config,
        stated: ExplicitKeys,
        checkpoints: &Checkpoints,
        force: bool,
        number: u64,
        revision: u64,
    ) -> Result<ApplyKind, UpdateError> {
        let name = crate::config::served_model_name(&target).to_owned();
        let applied =
            Box::pin(self.apply_change(target, stated, checkpoints, force, number, revision)).await;
        if matches!(applied, Ok(ApplyKind::Update { .. })) && *self.served_model_name() != *name {
            self.rename_after(number, &name);
        }
        applied
    }

    /// [`Self::apply`] but for the rename of a change an update carries.
    async fn apply_change(
        &self,
        target: Config,
        stated: ExplicitKeys,
        checkpoints: &Checkpoints,
        force: bool,
        number: u64,
        revision: u64,
    ) -> Result<ApplyKind, UpdateError> {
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
        let first_replica = replicas.first().ok_or(UpdateError::NoEngine)?;
        let current = first_replica.config();
        let changes = proto::reload::changes(Some(&current), &target);
        if replicas.iter().any(|replica| replica.client().is_none()) {
            if UpdateKinds::of(&changes).daemon {
                let mut next = current;
                next.take(&target, UpdateKind::Daemon);
                return Ok(ApplyKind::Daemon {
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
                return Ok(ApplyKind::Unchanged);
            }
        }
        let effects = UpdateKinds::of(&changes);
        if effects.daemon {
            return self
                .apply_in_place(target, stated, checkpoints, revision)
                .await;
        }
        // The target as its engines open it: with its resolved drafter directory and speculative
        // token count, which a generation's graph options name and the epoch's record keeps.
        let mut next = deployment(&target)?;
        checkpoints
            .resolve_speculative(&mut next.engine, target.engine.speculative.is_some())
            .map_err(|error| UpdateError::Refused(format!("{error:#}")))?;
        let Some((serving, record)) = self.epochs.serving() else {
            return self
                .apply_in_place(target, stated, checkpoints, revision)
                .await;
        };
        let form = if effects.has(UpdateKind::Epoch)
            || record.engine_config.executable != next.engine.executable
        {
            UpdateKind::Epoch
        } else if takes_generation(&changes) || graphs_move(&record.engine_config, &next.engine) {
            UpdateKind::Generation
        } else {
            return Box::pin(self.apply_in_place(target, stated, checkpoints, revision)).await;
        };
        // Modules that read weights the serving epoch does not hold change the epoch's weights,
        // which a kernel generation, computing over the serving weights, cannot take: the update
        // is an epoch, whose targets map every weight the serving epoch published under the same
        // key and load the rest beside it. So is one whose serving engine cannot tell.
        let weights = form == UpdateKind::Generation
            && modules_move(&record.engine_config, &next.engine)
            && self.modules_need_epoch(&next.engine).await?;
        let form = if weights { UpdateKind::Epoch } else { form };
        if !force && let Some(mark) = self.updates.unavailable(&next) {
            return Err(UpdateError::Refused(format!(
                "the configuration was rolled back from epoch {} ({}); apply it again with force",
                mark.epoch, mark.reason
            )));
        }
        let options = target.service.update.clone();
        if form == UpdateKind::Epoch {
            // A serving engine's operations thread runs its cache operations one after another,
            // and one may take seconds (a `Grow` that creates the segments a rollback or a commit
            // gave back): the room this update's targets ask for is made behind it, in its turn.
            // How long an operation waits says nothing about the engine's life, which its process
            // states: a lost engine is replaced once its end is proven (`Replica::watch_engine`).
            if current.controls.flush != target.controls.flush {
                for replica in self.replicas() {
                    if let Some(client) = replica.client() {
                        replica.flush_cache(&client);
                    }
                }
            }
            let started = Box::pin(self.epoch_update(
                number,
                (&target, checkpoints),
                next,
                serving,
                &options,
                revision,
            ))
            .await?;
            Ok(match started {
                ApplyKind::Update { report, .. } => ApplyKind::Update { report, weights },
                other => other,
            })
        } else {
            let program = modules_alone(&changes, &record.engine_config, &next.engine);
            // Validate generation update preconditions BEFORE pre-applying any step/adapter
            // changes in place so a refused request leaves serving replicas completely untouched.
            if !program && share_thousandths(options.share) != core::WHOLE {
                return Err(UpdateError::Refused(format!(
                    "`update_config.share` of {} applies to an epoch update; a generation's \
                     update moves every request at once",
                    options.share
                )));
            }
            let mut lighter = target.clone();
            lighter.take(&current, UpdateKind::Generation);
            // Defer `served_model_name` changes until update commit (`Leader::apply::rename_after`)
            // so a rolled-back generation update never leaves the deployment renamed.
            lighter
                .checkpoint
                .served_model_name
                .clone_from(&current.checkpoint.served_model_name);
            let pre_changes = proto::reload::changes(Some(&current), &lighter);
            let pre_revision = replicas
                .iter()
                .find_map(|replica| replica.served().map(|args| args.revision))
                .unwrap_or(0);
            if !pre_changes.is_empty()
                && let applied @ ApplyKind::Daemon { .. } =
                    Box::pin(self.apply_in_place(lighter, stated.clone(), checkpoints, revision))
                        .await?
            {
                return Ok(applied);
            }
            let pre_rollback = (!pre_changes.is_empty()).then(|| {
                Box::new(follow::GenerationPreRollback {
                    previous: current.clone(),
                    stated: stated.clone(),
                    checkpoints: checkpoints.clone(),
                    previous_revision: pre_revision,
                })
            });
            match self
                .generation_update(
                    number,
                    next,
                    serving,
                    &options,
                    revision,
                    program,
                    pre_rollback,
                )
                .await
            {
                Ok(applied) => Ok(applied),
                Err(error) => {
                    if !pre_changes.is_empty()
                        && let Err(revert_error) = Box::pin(self.apply_in_place(
                            current,
                            stated,
                            checkpoints,
                            pre_revision,
                        ))
                        .await
                    {
                        warn!(
                            %revert_error,
                            "rolling back pre-applied step changes after generation update failed \
                             to start failed"
                        );
                    }
                    Err(error)
                }
            }
        }
    }

    /// Whether the change of the modules to `target`'s must take effect as an epoch: the model of
    /// `target`'s modules reads weights the serving epoch does not hold, as the first replica's
    /// serving engine answers for every rank of every host it holds
    /// (`EngineOp::ReadAddedWeights`), or that engine speaks an engine interface before
    /// [`proto::ADDED_WEIGHTS`] and so cannot tell. Every replica serves the same modules over the
    /// same checkpoint, so one engine's answer is every replica's. The engine opens the model on
    /// the meta device, reading no weight's bytes, and keeps the modules it built for the update
    /// that follows.
    ///
    /// The engine builds the modules on its scheduler node from that host's copy of the target's
    /// source, and every rank of every host of its world opens their model under the target's
    /// kernel sources, read by digest from its own host: before the question, each host of the
    /// engine's world holds the target's source and kernel sources ([`hold_sources`]). The
    /// update has its hosts hold them again before it prepares or swaps anything (the updater's
    /// `CopySource`), whatever this question copied.
    ///
    /// An engine speaks the version its first hello agreed for its whole life, and one started
    /// while its daemon could still roll back to an earlier image agreed on that image's version
    /// (`crate::engine::VersionWindow`). Without the answer the daemon cannot know whether the
    /// modules keep the epoch's weights, so it takes the epoch, which is right for any change:
    /// its targets start from the target's configuration and speak the whole interface.
    ///
    /// # Errors
    ///
    /// No replica's engine serves, a host of its world cannot be given the target's sources, or
    /// an engine that speaks the question cannot answer it (it fails, a peer of it fails, or it
    /// answers otherwise): the update is refused rather than planned as a generation that may not
    /// fit beside the serving weights.
    async fn modules_need_epoch(&self, target: &EngineConfig) -> Result<bool, UpdateError> {
        let replicas = self.replicas();
        let (replica, client) = replicas
            .iter()
            .find_map(|replica| {
                let client = replica.client()?;
                client.is_serving().then_some((replica, client))
            })
            .or_else(|| {
                replicas
                    .iter()
                    .find_map(|replica| Some((replica, replica.client()?)))
            })
            .ok_or(UpdateError::NoEngine)?;
        if let Some(version) = client.interface()
            && version < proto::ADDED_WEIGHTS
        {
            info!(
                version,
                "the serving engine speaks an engine interface too old to tell which weights the \
                 target's modules read: the update is an epoch"
            );
            return Ok(true);
        }
        let control = replica
            .control()
            .or_else(|| replicas.iter().find_map(|r| r.control()))
            .ok_or(UpdateError::NoEngine)?;
        hold_sources(&control, &client, target).await?;
        let asked = EngineOp::ReadAddedWeights {
            builtins: (*target.builtins).clone(),
            package: target.package.as_deref().cloned(),
        };
        let added = match client.operate(asked).await {
            Ok(EngineReply::AddedWeights(added)) => added,
            Ok(other) => {
                return Err(UpdateError::Refused(format!(
                    "the serving engine answered which weights the target's modules read with \
                     {other:?}"
                )));
            }
            Err(reason) => {
                return Err(UpdateError::Refused(format!(
                    "the serving engine could not tell which weights the target's modules read: \
                     {reason}"
                )));
            }
        };
        if added.weights == 0 {
            return Ok(false);
        }
        info!(
            weights = added.weights,
            bytes = added.bytes,
            first = added.first.as_deref().unwrap_or_default(),
            "the target's modules read weights the serving epoch does not hold: the update is an \
             epoch"
        );
        Ok(true)
    }

    /// Whether the serving epoch's engines run another build than the engines this daemon's
    /// image starts (`builder::sysroot::engine_build`).
    pub(crate) fn runs_other_build(&self) -> bool {
        self.epochs.serving().is_some_and(|(_, record)| {
            record.engine_config.executable != builder::sysroot::engine_build()
        })
    }

    /// The per-replica path of a change that starts no update.
    async fn apply_in_place(
        &self,
        target: Config,
        stated: ExplicitKeys,
        checkpoints: &Checkpoints,
        revision: u64,
    ) -> Result<ApplyKind, UpdateError> {
        let replicas = self.replicas();
        let current = replicas.first().ok_or(UpdateError::NoEngine)?.config();
        for replica in replicas {
            match Box::pin(replica.apply(target.clone(), stated.clone(), checkpoints, revision))
                .await?
            {
                applied @ (ApplyKind::Daemon { .. } | ApplyKind::Update { .. }) => {
                    return Ok(applied);
                }
                ApplyKind::Unchanged => {}
            }
        }
        if observe_span(&target) != observe_span(&current) {
            self.replicas.retain_observer_span(observe_span(&target));
        }
        let target_name = crate::config::served_model_name(&target);
        if target_name != crate::config::served_model_name(&current) {
            self.rename(target_name);
        }
        if target.controls.adapters != current.controls.adapters {
            self.hold_adapters(&target.controls.adapters).await?;
        }
        Ok(ApplyKind::Unchanged)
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
        (target, stated, checkpoints): (&Config, &ExplicitKeys, &Checkpoints),
        number: u64,
        revision: u64,
    ) -> Result<bool, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        let control = replicas
            .iter()
            .find_map(|replica| replica.control())
            .ok_or(UpdateError::NoEngine)?;
        let engine_config =
            prepare_engine(target, stated, checkpoints, installed_media).map_err(refused)?;
        let hosts = epoch_hosts(&engine_config).map_err(refused)?;

        // Acquire every replica's replacement lock in replica order (matching `Replicas::quiesce`
        // and `Replicas::hold_adapters`) BEFORE classifying live/dead epochs, retaining weights,
        // placing ranks, or restarting replicas. A replica's own loss recovery
        // (`Replica::watch_engine` / `Replica::leave_update`) runs under `replica.replacing`;
        // waiting for it first prevents classifying an actively relaunching epoch as dead,
        // stopping its in-flight replacement engine, stripping its retained KV/rollback cache, or
        // racing against `restart_replicas` / `recover_with`.
        let mut replica_guards = Vec::with_capacity(replicas.len());
        for replica in replicas {
            replica_guards.push(replica.lock_replacing().await);
        }
        if replicas.iter().all(|replica| replica.client().is_some()) {
            return Ok(false);
        }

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
        let policy_states = self.policy_states_snapshot();
        let mut launches =
            epoch_launches(&engine_config, target_epoch, revision).map_err(refused)?;
        for launch in &mut launches {
            launch.policy_states = policy_states.clone();
        }
        if launches.len() != replicas.len() {
            return Err(UpdateError::Refused(format!(
                "cannot recover {} closed replica(s) into {} target replica(s)",
                replicas.len(),
                launches.len()
            )));
        }
        if !dead_epochs.is_empty() {
            // Retain weights on both current and target hosts so epochs whose replicas moved off a
            // host still release their private KV caches where they ran.
            let mut retain_hosts = hosts.clone();
            if let Ok(current_engine) = crate::config::engine_config(current)
                && let Ok(current_hosts) = epoch_hosts(&current_engine)
            {
                for host in current_hosts {
                    if !retain_hosts.contains(&host) {
                        retain_hosts.push(host);
                    }
                }
            }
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
                let retained = self.updates.retain(engines, ended, epochs, retain_hosts);
                match tokio::time::timeout(RETAIN_BOUND, retained).await {
                    Ok(Ok(Ok(()))) => {}
                    Ok(Ok(Err(reason))) => {
                        warn!(
                            "the weights of closed epochs are not kept before recovery: {reason}"
                        );
                    }
                    Ok(Err(_)) | Err(_) => {
                        warn!(
                            "the retention of closed epochs' weights did not end before recovery"
                        );
                    }
                }
            }
        }

        // The closed replicas' ranks start on the GPUs holding the weights their hosts retain
        // ([`placement`]), unless the target states their devices.
        let placed = if placement::states_devices(target) {
            placement::RankPermutation::default()
        } else {
            let closed: Vec<_> = replicas
                .iter()
                .zip(&launches)
                .filter(|(replica, _)| replica.client().is_none())
                .map(|(_, args)| args.clone())
                .collect();
            placement::place(&control, &closed).await?
        };

        let target_launches = launches.clone();
        // Collect hosts that may hold retained weights (surviving replicas and prior hosts) so a
        // replica relocating onto another host copies weights from peer Storage Servers.
        let mut weight_source_hosts: Vec<String> = Vec::new();
        for replica in replicas {
            if let Some(served) = replica.served()
                && let Ok(placed_hosts) = crate::engine::control::world_hosts(&served.engine_config)
            {
                for placed_host in placed_hosts {
                    if !weight_source_hosts.contains(&placed_host.host) {
                        weight_source_hosts.push(placed_host.host);
                    }
                }
            }
        }
        if let Ok(current_engine) = crate::config::engine_config(current)
            && let Ok(current_hosts) = epoch_hosts(&current_engine)
        {
            for host in current_hosts {
                if !weight_source_hosts.contains(&host) {
                    weight_source_hosts.push(host);
                }
            }
        }

        // Each closed replica with the arguments its engine starts from at the recovery's epoch.
        // Every replica's replacement lock is already held in `replica_guards` for the entire
        // classification, retention, placement, and restart sequence.
        let mut starts = BTreeMap::new();
        for (replica, mut args) in replicas.iter().zip(launches) {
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

        // Populate `weight_peers` when any recovering replica launches on a host different from
        // existing weight-holding hosts, and scope `Recovery.hosts` to the hosts actually
        // launching `target_epoch`.
        let mut starts_hosts: Vec<String> = Vec::new();
        let mut crosses_hosts = false;
        for (_, args) in starts.values() {
            for placed_host in
                crate::engine::control::world_hosts(&args.engine_config).map_err(refused)?
            {
                if !starts_hosts.contains(&placed_host.host) {
                    starts_hosts.push(placed_host.host.clone());
                }
                if weight_source_hosts
                    .iter()
                    .any(|source| source != &placed_host.host)
                {
                    crosses_hosts = true;
                }
            }
        }
        if crosses_hosts {
            let query = Arc::clone(&control);
            if let Ok(Ok(endpoints)) =
                tokio::task::spawn_blocking(move || query.storage_endpoints()).await
            {
                for (_, args) in starts.values_mut() {
                    args.weight_peers =
                        weight_peers_for(&args.host, &weight_source_hosts, &endpoints);
                }
            }
        }

        let recovered_ordinals: std::collections::BTreeSet<u64> = starts.keys().copied().collect();
        let closed = starts.len();
        let mut next = deployment(target)?;
        placed.apply(&mut next.engine);
        let record = EpochStatus {
            epoch: target_epoch,
            engine_config: next.engine.clone(),
            previous: None,
            status: core::EpochRecordState::Preparing,
            generation: None,
        };
        let recovery_replicas: Vec<(u64, String)> = starts
            .iter()
            .map(|(ordinal, (_, args))| (*ordinal, args.host.clone()))
            .collect();
        let serving = self.epochs.serving().map_or(0, |(epoch, _)| epoch.number());
        let group = crate::engine::control::ENGINE_GROUP.to_owned();
        self.updates.apply(update::recovery(
            number,
            next,
            serving,
            group,
            record,
            recovery_replicas,
            starts_hosts,
        ))?;
        let report = Box::pin(self.restart_replicas(number, target, starts)).await?;
        if report.phase != Stage::Committed {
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
        let surviving_unchanged = closed == replicas.len()
            || surviving_replicas_match(
                replicas,
                &recovered_ordinals,
                &target_launches,
                current,
                target,
            );
        if surviving_unchanged {
            for replica in replicas {
                let ordinal = u64::try_from(replica.ordinal()).unwrap_or(u64::MAX);
                if !recovered_ordinals.contains(&ordinal) {
                    replica.set_config(target.clone());
                }
            }
            // Release per-replica replacement locks before `hold_adapters`, which acquires them
            // in the same replica order.
            drop(replica_guards);
            if observe_span(target) != observe_span(current) {
                self.replicas.retain_observer_span(observe_span(target));
            }
            let target_name = crate::config::served_model_name(target);
            if target_name != crate::config::served_model_name(current) {
                self.rename(target_name);
            }
            if target.controls.adapters != current.controls.adapters {
                self.hold_adapters(&target.controls.adapters).await?;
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
        let mut requests = self.updates.watch_requests();
        loop {
            requests.borrow_and_update();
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
                Some(Stage::Preparing | Stage::Switching | Stage::Trial) => {}
                Some(Stage::Committed | Stage::RolledBack | Stage::Abandoned) | None => {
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
                changed = requests.changed() => {
                    if changed.is_err() {
                        return Err(UpdateError::Failed(anyhow::anyhow!(
                            "the updater ended before the recovery did"
                        )));
                    }
                }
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
    #[expect(
        clippy::too_many_arguments,
        reason = "starts a generation or program update with its target, options, and optional pre-mutation rollback state"
    )]
    async fn generation_update(
        &self,
        number: u64,
        next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
        program: bool,
        pre_rollback: Option<Box<follow::GenerationPreRollback>>,
    ) -> Result<ApplyKind, UpdateError> {
        let nodes = self.serving_nodes()?;
        if nodes.is_empty() {
            return Err(UpdateError::NoEngine);
        }
        let group = crate::engine::control::ENGINE_GROUP.to_owned();
        // Always snapshot any available real `ReplayBuffer` batches even when `program == true`,
        // because an `ApplyProgram` whose WASM modules alter GPU computation (`computes_alike ==
        // false`) escalates directly into `Prepare` and runs the pre-switch `Sanitizer`. For
        // pure-program candidates (`program == true`) do not block waiting on an idle buffer;
        // explicit generation updates (`program == false`) wait up to `timeout` for real traffic.
        let replay_batches = if sanitizer_uses_replay(&next.engine) {
            let wait = if program {
                ReplayWait::Never
            } else {
                ReplayWait::Always
            };
            self.snapshot_replay_batches(&next.engine, wait).await?
        } else {
            Vec::new()
        };
        let (spec, payload) = if program {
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
            update::program(
                number,
                next.clone(),
                serving,
                group,
                nodes,
                standbys,
                options.trial,
            )
        } else {
            update::generation(number, next.clone(), serving, group, nodes, options.trial)
        };
        let report = self
            .updates
            .apply((spec, payload.with_replay_batches(replay_batches)))?;
        self.replicas
            .retain_observer_span(observe_span(&next.config));
        // The target's program with the modules the first replica's engine built of it, once it
        // built them: what every other replica, and every parked standby, installs.
        let built: Built = Arc::default();
        let (registry, wal, updater) = (
            Arc::clone(&self.replicas),
            Arc::clone(&self.wal),
            Arc::clone(&self.updates),
        );
        let (target_epoch, kept_options) = (next.clone(), options.clone());
        let follower_built = Arc::clone(&built);
        tokio::spawn(async move {
            registry
                .follow_generation(
                    &wal,
                    &updater,
                    number,
                    &kept_options,
                    Box::new(target_epoch),
                    revision,
                    follower_built,
                    pre_rollback,
                )
                .await;
        });
        if program {
            tokio::spawn(swap_programs(
                Arc::clone(&self.updates),
                Arc::clone(&self.replicas),
                Arc::clone(&self.wal),
                number,
                Program::of(&next.engine),
                built,
            ));
        }
        Ok(ApplyKind::Update {
            report: Box::new(report),
            weights: false,
        })
    }

    /// The serving engines, one node each.
    fn serving_nodes(&self) -> Result<Vec<Node>, UpdateError> {
        serving_nodes_of(&self.replicas())
    }

    /// Starts an update in its epoch form.
    async fn epoch_update(
        &self,
        number: u64,
        (target, checkpoints): (&Config, &Checkpoints),
        mut next: Epoch,
        serving: crate::epoch::EpochId,
        options: &crate::config::UpdateConfig,
        revision: u64,
    ) -> Result<ApplyKind, UpdateError> {
        let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
        if let Some(reason) = beside_refusal(options) {
            return Err(UpdateError::Refused(reason));
        }
        let replicas = self.replicas();
        let first_replica = replicas.first().ok_or(UpdateError::NoEngine)?;
        let control = replicas
            .iter()
            .find_map(|replica| replica.control())
            .ok_or(UpdateError::NoEngine)?;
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
            &ExplicitKeys::from_paths(Vec::new()),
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
        let served = replicas.iter().find_map(|replica| replica.served());
        let processes_otherwise = served
            .as_ref()
            .is_some_and(|served| served.engine_config.model.model != engine.model.model);

        let launches = epoch_launches(&engine, target_epoch, revision).map_err(refused)?;
        let found = serving_of(&replicas)?;
        let serving_configs: Vec<EngineConfig> = found
            .iter()
            .filter_map(|replica| {
                replica
                    .launch
                    .as_ref()
                    .map(|launch| launch.engine_config.clone())
            })
            .collect();
        let target_count = launches.len();
        let Rollout {
            moved,
            draining: nodes,
            bystanders,
            targets: starting,
        } = Rollout::of(found, launches);
        // Each target succeeds the engine of the replica it replaces, or the serving epoch where
        // it replaces none, and names the modules that engine serves: the requests it drains to
        // the target name the processor of those modules, which the target opens before it parks.
        // Observed sampling mode and active concurrency travel alongside so co-resident targets
        // warm only the foreground buckets needed for live traffic across the switch.
        let any_sampled = replicas
            .iter()
            .any(|replica| replica.uses_sampled_traffic());
        let total_active = replicas.iter().fold(0u32, |acc, replica| {
            acc.saturating_add(replica.active_rows())
        });
        let same_replica_count = target_count == replicas.len();
        let precopy_targets = precopy_targets_for(&serving_configs, &starting)?;
        let predecessors: Vec<proto::request::wire::Predecessor> = starting
            .iter()
            .zip(precopy_targets)
            .map(|((index, _), precopy_targets)| {
                let replica = replicas.get(*index);
                let predecessor = replica.unwrap_or(first_replica);
                let served = predecessor.served();
                let epoch = replica
                    .and_then(|replica| replica.served().map(|s| s.epoch))
                    .unwrap_or(serving.number());
                let served_build = served.as_ref().map(|s| s.engine_config.executable.as_str());
                let client = predecessor.client();
                let abi_identity = client.as_ref().and_then(|c| c.abi_identity());
                let (warm_sampled, active_rows) = if same_replica_count {
                    (
                        predecessor.uses_sampled_traffic(),
                        predecessor.active_rows(),
                    )
                } else {
                    (
                        any_sampled,
                        total_active
                            .div_ceil(u32::try_from(target_count.max(1)).unwrap_or(u32::MAX)),
                    )
                };
                let mut source = predecessor_serving(
                    epoch,
                    &predecessor.config(),
                    served_build,
                    abi_identity,
                    warm_sampled,
                    active_rows,
                );
                source.precopy_targets = precopy_targets;
                source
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

        // Capture real `ReplayBuffer` batches once so `core::updater`'s `Output::HoldSanitizer`
        // effects (`Leader::spawn_sanitizer_holder`) hold every moved serving world's sanitizer
        // paused and publish Gen 0 `GoldenRef` before any target engine spawns, and release each
        // surviving held sanitizer on abandon or rollback.
        let epoch_replay = if sanitizer_uses_replay(&engine) {
            self.snapshot_replay_batches(&engine, ReplayWait::WhileServed)
                .await?
        } else {
            Vec::new()
        };

        let mut launches = Vec::new();
        let mut targets = Vec::with_capacity(worlds.len());
        for ((args, _, numbers), predecessor) in worlds.into_iter().zip(&predecessors) {
            let mut parked = args.clone();
            parked.predecessor = Some(predecessor.clone());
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
        record.epoch = target_epoch;
        record.engine_config = next.engine.clone();
        record.previous = None;
        record.generation = None;

        // If the target raises `mem_fraction_static` above the serving epoch's limit, borrow a
        // temporary boost on each moved serving replica through its single authoritative ledger
        // (`FractionBoosts` RAII guards) so the target can reserve under its higher fraction
        // without violating `QuotaBound`. Any early error, apply rejection, rollback, or drop
        // restores every already-raised replica automatically and never discards restore errors.
        let fraction_boosts = FractionBoosts::new();
        for &index in &moved {
            let Some(replica) = replicas.get(index) else {
                continue;
            };
            match replica.borrow_fraction_boost(&engine).await {
                Ok(Some(guard)) => fraction_boosts.push(guard),
                Ok(None) => {}
                Err(error) => {
                    let restore_failures = fraction_boosts.restore_except(&[]).await;
                    if !restore_failures.is_empty() {
                        tracing::error!(
                            failures = ?restore_failures,
                            "failed to restore previously raised replica GPU fractions after boost failure"
                        );
                    }
                    return Err(UpdateError::Failed(error));
                }
            }
        }

        // What a target lost once the switch began makes of the update is the serving engine's
        // controllers' statement (`Controller::target_lost`), read now: at the loss no package
        // code can run, the target's engine being gone and the previous epoch possibly stopped.
        let serving_client = moved
            .iter()
            .find_map(|index| replicas.get(*index).and_then(|replica| replica.client()));
        let relaunch = match serving_client.as_ref() {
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

        // Snapshot the serving epoch's live `Checkpointable` policy soft states (`Controller`,
        // `Schedule`, `Allocator`, `KvConnector`) and hand them to every target epoch launch so
        // the new engines restore them before their first scheduling step or controller call.
        let policy_states = self
            .snapshot_live_policy_states(serving_client.as_deref())
            .await;
        let mut launches = launches;
        if !policy_states.is_empty() {
            for (launch, _) in &mut launches {
                launch.policy_states = policy_states.clone();
            }
            for (target_args, _) in &mut targets {
                target_args.policy_states = policy_states.clone();
            }
        }

        let plan = update::epoch_plan(
            &record,
            &launches,
            &target_layouts,
            &bystanders,
            (
                options.in_flight == InFlight::Recompute,
                processes_otherwise,
                share_thousandths(options.share),
                relaunch,
            ),
        );
        let (spec, payload) = update::epoch(
            (
                number,
                serving,
                crate::engine::control::ENGINE_GROUP.to_owned(),
            ),
            next.clone(),
            nodes,
            options.trial,
            plan,
            record,
            launches,
        );
        let report = match self
            .updates
            .apply((spec, payload.with_replay_batches(epoch_replay)))
        {
            Ok(report) => report,
            Err(error) => {
                let expiring = Arc::clone(&control);
                let _ = tokio::task::spawn_blocking(move || {
                    expiring.node_op(NodeOp::ExpirePending {
                        epoch: target_epoch,
                    })
                })
                .await;
                let restore_failures = fraction_boosts.restore_except(&[]).await;
                if !restore_failures.is_empty() {
                    tracing::error!(
                        failures = ?restore_failures,
                        "restoring raised replica GPU fractions failed after update apply error"
                    );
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
            fraction_boosts,
        };
        let (registry, first, updater, kept) = (
            Arc::clone(&self.replicas),
            Arc::clone(first_replica),
            Arc::clone(&self.updates),
            options.clone(),
        );
        self.replicas.retain_observer_span(observe_span(target));
        tokio::spawn(async move {
            Box::pin(registry.follow_epoch(&first, &updater, number, &kept, epoch_target)).await;
        });
        Ok(ApplyKind::Update {
            report: Box::new(report),
            weights: false,
        })
    }

    /// Takes at a start what of `config` the daemon executes itself rather than the engines'
    /// launch.
    pub(crate) async fn take_start(&self, config: &Config) -> Result<(), UpdateError> {
        for replica in self.replicas() {
            if config.controls.paused {
                replica.pause();
            }
        }
        if !config.controls.adapters.is_empty() {
            self.hold_adapters(&config.controls.adapters).await?;
        }
        if config.controls.asleep {
            for replica in self.replicas() {
                let client = replica.client().ok_or(UpdateError::NoEngine)?;
                replica.sleep(&client).await?;
            }
        }
        Ok(())
    }
}

impl Leader {
    /// Builds the [`proto::replay::ReplayFilter`] for `engine`, leaving `max_row_tokens` unset
    /// when `engine.model.max_model_len == 0` (checkpoint default).
    fn replay_filter(engine: &EngineConfig) -> proto::replay::ReplayFilter {
        // `engine.model.max_model_len == 0` means the deployment omitted `max_model_len` in favor
        // of the checkpoint default (`proto::config::ModelConfig::max_model_len`). Do not turn `0`
        // into `Some(MAX_FOLLOWUP_TOKENS)` (4 tokens), which would filter out every real request;
        // `ReplayBuffer` still windows rows to `max_total_tokens` and the engine-side `Sanitizer`
        // enforces the checkpoint's resolved `max_captured_row_len()`.
        let max_row_tokens = (engine.model.max_model_len > 0).then(|| {
            (engine.model.max_model_len as usize)
                .saturating_add(crate::leader::replay_buffer::MAX_FOLLOWUP_TOKENS)
        });
        proto::replay::ReplayFilter {
            max_total_tokens: engine.sanitizer.replay_tokens.get(),
            max_row_tokens,
            max_batches: 4,
            exclude_multimodal: true,
        }
    }

    /// Snapshots real captured serving batches from [`Self::replay_buffer`] for `Sanitizer`
    /// verification (`ReplayBuffer::calibration_snapshot`): batches of at least
    /// [`proto::replay::TARGET_CALIBRATION_ROWS`] rows when the ring holds any, else the widest
    /// real batches it holds, taken at once. Only a ring that holds no real batch makes the
    /// update wait, as `wait` states, up to `engine.sanitizer.timeout` for the first real request
    /// rather than synthesizing a fallback batch.
    async fn snapshot_replay_batches(
        &self,
        engine: &EngineConfig,
        wait: ReplayWait,
    ) -> Result<Vec<u8>, UpdateError> {
        let filter = Self::replay_filter(engine);
        let buffer = Arc::clone(self.replay_buffer());
        // Right after a succession the predecessor's batches may still be on their way into the
        // ring ([`ReplayBuffer::settle`]); the snapshot reads them once they are.
        let settling = Arc::clone(&buffer);
        tokio::task::spawn_blocking(move || settling.settle())
            .await
            .map_err(|error| {
                UpdateError::Failed(anyhow::anyhow!(
                    "waiting for the predecessor's replay batches: {error}"
                ))
            })?;
        let mut batches = buffer.calibration_snapshot(&filter);
        let waits = match wait {
            ReplayWait::Always => true,
            ReplayWait::WhileServed => !buffer.is_empty(),
            ReplayWait::Never => false,
        };
        if batches.is_empty() && waits {
            let recording = buffer.enable_recording_temporarily();
            let timeout = engine.sanitizer.timeout;
            // The sanitizer verifies a candidate only on real traffic: the update waits for a
            // request, which the submitting command also reports ([`ReplayBuffer::traffic`]).
            tracing::info!(
                timeout_s = timeout.as_secs(),
                "the update waits for a real request: the sanitizer verifies only on real \
                 traffic, and the replay buffer holds no real request to verify on"
            );
            let began = std::time::Instant::now();
            let wait_buf = Arc::clone(&buffer);
            let wait_filter = filter.clone();
            batches = tokio::task::spawn_blocking(move || {
                let _recording = recording;
                wait_buf.wait_for_matching(&wait_filter, timeout)
            })
            .await
            .unwrap_or_default();
            if !batches.is_empty() {
                tracing::info!(
                    waited_ms = began.elapsed().as_millis() as u64,
                    batches = batches.len(),
                    "a real request arrived: the update goes on"
                );
            }
            if batches.is_empty() {
                return Err(UpdateError::Failed(anyhow::anyhow!(
                    "sanitizer timed out after {}s waiting for a real request in the \
                     ReplayBuffer, which it verifies the update on (send a real request before \
                     triggering an update)",
                    timeout.as_secs()
                )));
            }
        }
        if batches.is_empty() {
            return Ok(Vec::new());
        }
        // The rows the sanitizer can calibrate on: fewer than a full calibration batch only when
        // the ring recorded fewer real requests of one step kind, which the verdict then states.
        let widest = batches
            .iter()
            .map(|batch| batch.rows.len())
            .max()
            .unwrap_or(0);
        if widest < proto::replay::TARGET_CALIBRATION_ROWS {
            tracing::info!(
                widest_rows = widest,
                target_rows = proto::replay::TARGET_CALIBRATION_ROWS,
                batches = batches.len(),
                "the update verifies on every real request the replay buffer recorded, fewer than \
                 a full calibration batch holds"
            );
        }
        service::msgpack::encode(&batches).map_err(|error| {
            UpdateError::Failed(anyhow::anyhow!("encoding ReplayBuffer batches: {error}"))
        })
    }
}

/// When an update whose ring holds no real batch its filter admits waits for the first real
/// request before it takes the replay batches its sanitizer verifies with
/// ([`Leader::snapshot_replay_batches`]). A ring that holds any such batch never makes an update
/// wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplayWait {
    /// A generation's update: it verifies its candidate on the batches, so it waits for them.
    Always,
    /// An epoch update: it waits when the ring recorded traffic but holds no batch the filter
    /// admits; a ring that recorded none leaves its target uncompared.
    WhileServed,
    /// A program's update: it takes what the ring holds now and does not wait.
    Never,
}

/// Whether `engine` runs a real-GPU token sanitizer that consumes `ReplayBuffer` batches.
fn sanitizer_uses_replay(engine: &EngineConfig) -> bool {
    engine.sanitizer.enabled
        && engine.load.format != "dummy"
        && engine.device.device == proto::config::DeviceKind::Cuda
        && !engine.parallel.worker_groups.is_empty()
}

mod follow;
mod placement;

impl Leader {
    /// Carries out every `Output::HoldSanitizer` effect the core [`crate::updates::Updater`]
    /// asks for: invokes `EngineOp::HoldSanitizer` on the serving world's engine and reports the
    /// result by consuming the linear [`hlse_core::updater::HoldSanitizer`] token.
    pub(crate) fn spawn_sanitizer_holder(
        self: &Arc<Self>,
        stop: &tokio_util::sync::CancellationToken,
    ) {
        let weak = Arc::downgrade(self);
        let mut requests = self.updates.watch_requests();
        let stop = stop.clone();
        tokio::spawn(async move {
            loop {
                let Some(leader) = weak.upgrade() else {
                    return;
                };
                requests.borrow_and_update();
                let asks = leader.updates.hold_sanitizers();
                if asks.is_empty() {
                    tokio::select! {
                        () = stop.cancelled() => return,
                        changed = requests.changed() => {
                            if changed.is_err() {
                                return;
                            }
                        }
                    }
                    continue;
                }
                for (hold, replay_batches) in asks {
                    let leader = Arc::clone(&leader);
                    tokio::spawn(async move {
                        let launch = hold.launch();
                        let held = hold.held();
                        let client = leader.replicas.list().into_iter().find_map(|replica| {
                            let client = replica.client()?;
                            holds(&client, launch).then_some(client)
                        });
                        let result: Result<(), String> = match client {
                            Some(engine) => engine
                                .operate(EngineOp::HoldSanitizer {
                                    held,
                                    replay_batches,
                                })
                                .await
                                .map(|_| ()),
                            None if !held => Ok(()),
                            None => Err(format!(
                                "serving engine launch {launch} has no active control client"
                            )),
                        };
                        match result {
                            Ok(()) => leader.updates.done(|now_ns| hold.done(now_ns)),
                            Err(error) => {
                                if !held {
                                    warn!(
                                        launch,
                                        %error,
                                        "a serving engine did not release its sanitizer hold"
                                    );
                                }
                                let reason = format!(
                                    "serving engine launch {launch} did not {} its sanitizer: \
                                     {error}",
                                    if held { "hold" } else { "release" }
                                );
                                leader.updates.done(|now_ns| hold.failed(reason, now_ns));
                            }
                        }
                    });
                }
            }
        });
    }

    /// Retires the epochs awaiting retirement once nothing is in flight: each time the updater
    /// notes that epochs joined them outside an update's claims ([`hlse_core::updater::Output::Retirable`]),
    /// and once at the start for those a previous image left, this waits until the updater is
    /// idle and states the engines that serve, as an update's start states them
    /// ([`serving_nodes_of`]), as the layout the retirement claims on
    /// ([`crate::updates::Updater::retire`]). An update that began between the idle state and
    /// the statement takes it first: its first claim retires the epochs, and the layout is stated
    /// again once it ended if any still await retirement.
    pub(crate) fn spawn_retirer(self: &Arc<Self>, stop: &tokio_util::sync::CancellationToken) {
        let weak = Arc::downgrade(self);
        let mut retirable = self.updates.watch_retirable();
        let updates = Arc::clone(&self.updates);
        let stop = stop.clone();
        tokio::spawn(async move {
            let mut noted = true;
            loop {
                if !noted {
                    tokio::select! {
                        () = stop.cancelled() => return,
                        changed = retirable.changed() => {
                            if changed.is_err() {
                                return;
                            }
                        }
                    }
                }
                noted = false;
                retirable.borrow_and_update();
                loop {
                    tokio::select! {
                        () = stop.cancelled() => return,
                        () = updates.idle() => {}
                    }
                    if updates.retiring().is_empty() {
                        break;
                    }
                    let Some(leader) = weak.upgrade() else {
                        return;
                    };
                    let nodes = match serving_nodes_of(&leader.replicas()) {
                        Ok(nodes) => nodes,
                        Err(error) => {
                            warn!(
                                %error,
                                "the serving layout is unknown: the epochs awaiting retirement \
                                 keep awaiting it"
                            );
                            break;
                        }
                    };
                    if updates.retire(nodes) {
                        break;
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests;

//! Peer-node epoch startup, world rendezvous (`meet`), rank warmup, weight-binding construction,
//! and per-epoch probe/marker instrumentation shared with [`super::start`].

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, bail};
use arc_swap::ArcSwap;
use hlse_core::updater::FIRST_GENERATION;
use proto::config::{DeviceKind, EngineArgs, SchedulerConfig, Tuning, WorkerGroupConfig};
use storage::runtime::GroupId;

use super::planes::{EpochTransition, ExecutionPlane, Observability, PeerLinks, SchedulerPlane};
use super::{Engine, Startup};
use crate::batch::{Generations, Numerics};
use crate::executor::Route;
use crate::executor::messages::{FromPeer, MainProcessResponse};
use crate::executor::peers::{Liveness, Remote};
use crate::executor::upstream::{PeerCancelHooks, Upstream};
use crate::parallel::{Rendezvous, SERVING};
use crate::process::control::StartProgress;
use crate::process::sanitizer::SanitizerMember;
use crate::process::topology::binding::{Target as LoadTarget, WeightBinding};
use crate::process::topology::ranks::{
    LoadedRank, Meeting, ModelRunner, Placing, bind, capacities, open_ranks_with, served,
    spawn_workers,
};
use crate::process::topology::shapes::{Bounds, step_budget};
use crate::process::updates::generation::PeerModules;
use crate::process::updates::operations;
use crate::profiling::counters::Counters;
use crate::scheduler::ceilings;
use crate::worker::Worker;
use crate::worker::completion::Status;
use platform::Background;

/// Starts this process as a peer of its epoch's scheduler node, over `channel`, its registered
/// connection, whose loss `liveness` watches, once its ranks (`ranks`, of `model_runner`) loaded
/// (module documentation): it reads the session the scheduler node relays, opens the session's
/// host regions at its own host's Storage Server (`storage`), opens, binds, spawns and warms its
/// ranks over the relayed session, responds with what they hold, and serves the scheduler node's
/// jobs and operations, among them the reservation of its ranks' warm processes and the segments
/// their quotas then hold, which the scheduler node's start asks for once every rank is warm.
///
/// The engine of a peer holds no scheduler and no session head: the scheduler node's schedulers
/// drive its ranks, and its `session` closes the host regions' session at its host. It holds
/// `numerics`, what its ranks' kernels compute with, as the generation its updates keep.
///
/// # Errors
///
/// As [`start`]'s steps, or a session that does not arrive.
pub(super) fn start_peer(
    background: &Background,
    launch: &EngineArgs,
    startup: &mut Startup<'_>,
    (model_runner, mut ranks, numerics): (&ModelRunner, Vec<LoadedRank>, Numerics),
    (mut channel, liveness): (service::Connection, Arc<Liveness>),
    (store, egress, nvtx_ranges, kernel_records): (
        Arc<crate::stats::Store>,
        Arc<dyn registry::Egress>,
        Arc<AtomicBool>,
        Arc<crate::profiling::kernel_records::KernelRecords>,
    ),
    progress: &StartProgress,
) -> Result<Engine> {
    let storage = startup.storage;
    progress.stage("awaiting_session");
    let (id, open, opened) =
        crate::executor::peers::session(&mut channel, Some(liveness.cancel().as_ref()))?;

    let prepared = (|| -> Result<_> {
        progress.stage("opening_session");
        let hosts = startup.connect(launch)?;
        hosts.open_hosts(&open)?;

        // What attaches to the graphs precedes opening ranks and spawning workers, as on the
        // scheduler node.
        let (probing, markers) = if launch.engine_config.device.device != DeviceKind::Meta {
            let (probing, markers) = instrument(
                background,
                launch,
                model_runner,
                crate::modules::kernels::compiler(),
                &store,
                &egress,
            )?;
            (Some(probing), markers)
        } else {
            (None, None)
        };
        let host_parts = crate::process::control::host::EpochContext::current().shared_host_parts();
        let created = open_ranks_with(
            background,
            &mut ranks,
            &open,
            &opened,
            markers.as_ref(),
            &store,
        )?;
        // The scheduler node states where the ranks keep their units at its own host's buffer
        // pool, naming this host's Storage Server.
        let endpoint = storage.tcp.clone().unwrap_or_default();
        let places = bind(
            background,
            &mut ranks,
            &open,
            &opened,
            Placing::Head(&endpoint),
            &host_parts,
        )?;

        let queue_depths: Vec<usize> = ranks
            .iter()
            .map(|rank| rank.model_runner.queue_depth().unwrap_or(2))
            .collect();
        // A peer holds no queue pair: its ended sequences reach the scheduler node over its link.
        let crate::process::topology::ranks::SpawnedWorkers {
            watermarks,
            workers,
            coupled_groups,
            union_leases,
        } = spawn_workers(
            background,
            &mut ranks,
            (&open, &opened),
            &|_| Ok(Vec::new()),
            &[],
            markers.clone(),
            Arc::clone(&nvtx_ranges),
        )?;
        // Until the engine holds the workers, a failure of the start closes all their queues
        // before any worker is joined: an expert union's workers end together (`Closing`).
        let closing = crate::worker::Closing::new(&workers);
        progress.stage("warming_up");
        warm_up(&workers, warmup_profile(launch))?;
        warm_staging(background, &workers, &queue_depths)?;
        let mut route = Route::new(watermarks, workers.clone(), Vec::new())?;
        for coupled in coupled_groups {
            route.add_coupled_groups(coupled);
        }
        for holder in union_leases {
            route.add_extra_collective_lease(holder);
        }
        if let Some(cancel) = crate::process::control::host::current_cancel() {
            route.set_cancel(cancel);
        }
        route.activate_collective_leases(
            crate::process::control::host::current_cancel().as_deref(),
        )?;
        let route = Arc::new(route);

        let streams: Vec<(&'static str, platform::Stream)> = ranks
            .iter()
            .flat_map(|rank| rank.streams.iter().cloned())
            .collect();
        let counters = if streams.is_empty() {
            None
        } else {
            Counters::start(&streams)
        };
        // The kernels' records, which the counters' kernel record carries, once the counters run.
        kernel_records.set(launch.engine_config.profiling.kernel_records.as_deref());

        let mut capacities = capacities(&ranks, &open, (&[], Vec::new()))?;
        served(&mut capacities, (&ranks, &workers), &open)?;
        let binding = weight_binding(launch, model_runner, &ranks, &workers, Vec::new())?;
        // The first rank this peer holds orders its member among the sandbox's others.
        let first_rank = ranks
            .iter()
            .map(|rank| rank.model_runner.rank())
            .min()
            .context("a peer holds no rank")?;
        drop(ranks);

        Ok((
            hosts, probing, markers, created, endpoint, places, route, workers, closing, streams,
            counters, capacities, binding, first_rank,
        ))
    })();
    let (
        hosts,
        probing,
        markers,
        created,
        endpoint,
        places,
        route,
        workers,
        closing,
        streams,
        counters,
        capacities,
        binding,
        first_rank,
    ) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            let _ = channel.send(&FromPeer {
                id,
                response: MainProcessResponse::failed(format!("{error:#}"), &[], 0),
            });
            let _ = channel.try_flush();
            return Err(error);
        }
    };

    let placed = MainProcessResponse::Placed {
        endpoint,
        created,
        places,
        capacities: capacities.clone(),
    };
    channel
        .deliver(&FromPeer {
            id,
            response: placed,
        })
        .context("responding to the scheduler node's session")?;

    let peer_modules = Arc::new(PeerModules::default());
    // A peer runs no scheduler: its step values are the launch's until the scheduler node relays
    // a revision's, which its control thread takes (its watchdog's bound, its report period, its
    // NVTX ranges).
    let tuning = Arc::new(ArcSwap::from_pointee(Tuning::of(
        &launch.engine_config,
        launch.revision,
    )));
    // The scheduler node's sanitizer holds this host's ranks in a member the peer starts
    // and ends as the scheduler node asks.
    let sanitizer_member = Arc::new(SanitizerMember::new(
        launch.clone(),
        storage.clone(),
        first_rank,
    ));
    let operate = operations::operator(
        (
            Arc::clone(&binding),
            workers.iter().map(Arc::downgrade).collect(),
        ),
        (
            Arc::clone(&peer_modules),
            Arc::clone(&sanitizer_member),
            hosts.clone(),
        ),
        Arc::clone(&tuning),
        (
            Arc::clone(&nvtx_ranges),
            Arc::clone(&kernel_records),
            probing.clone(),
        ),
    );
    let cancel_modules = Arc::clone(&peer_modules);
    let disconnect_modules = Arc::clone(&peer_modules);
    let cancel_hooks = PeerCancelHooks {
        on_cancel_prepare: Some(Arc::new(move |generation, reason| {
            cancel_modules.cancel(generation, reason);
        })),
        on_disconnect: Some(Arc::new(move |reason| {
            crate::process::control::host::clear_serving_route();
            disconnect_modules.close(reason);
        })),
    };
    let local_devices: std::collections::BTreeMap<platform::DeviceId, GroupId> = workers
        .iter()
        .filter_map(|worker| Some((worker.device()?, worker.group())))
        .collect();
    let scheduler = launch
        .world
        .as_ref()
        .context("a peer engine process serves an engine of no world")?
        .scheduler;
    crate::process::control::host::publish_serving_route(
        &route,
        Some(scheduler),
        local_devices,
        std::collections::BTreeSet::new(),
    );
    let upstream = match Upstream::serve(
        channel,
        Arc::clone(&route),
        Arc::clone(&liveness),
        operate,
        cancel_hooks,
    ) {
        Ok(upstream) => upstream,
        Err(error) => {
            crate::process::control::host::clear_serving_route();
            return Err(error.into());
        }
    };
    // A sanitizer on this host whose session the scheduler node takes no part in asks it, over
    // this link, for the slots of its steps on the route that drives these ranks.
    crate::process::control::host::publish_slot_asks(upstream.slot_asks());
    // The member this host holds of the scheduler node's sanitizer takes the room its storage
    // lacks from the epoch's KV cache, whose segments only the scheduler node releases: it asks
    // over this link.
    let room_asks = upstream.room_asks();
    sanitizer_member.take_room_through(Arc::new(move |needed| room_asks.ask(needed)));

    let peer_hosts = hosts.clone();
    let session: Box<dyn FnOnce() -> Result<()> + Send> = Box::new(move || hosts.close());
    let ceilings = ceilings(capacities.iter().map(|(_, capacity)| capacity));
    let limits = launch.engine_config.model.generation_limits.clone();
    let bounds = Bounds::of(
        capacities,
        ceilings,
        limits,
        (
            SchedulerConfig::of(
                &launch.engine_config,
                launch.engine_config.scheduler.max_batch.get(),
                step_budget(&launch.engine_config, &ceilings),
            ),
            None,
        ),
    );
    closing.release();
    Ok(Engine {
        schedulers: SchedulerPlane {
            threads: Vec::new(),
            bounds,
            tuning,
            // A peer runs no scheduler: the scheduler node serves the deployment's requests within
            // its ranks' slots, and the peer states the launch's bound.
            max_running_requests: launch.engine_config.max_running_requests.get(),
            served: Arc::new(Generations::new(FIRST_GENERATION, FIRST_GENERATION)),
            numerics,
            storage_endpoint: None,
        },
        execution: ExecutionPlane {
            workers,
            groups: Some(route),
            binding,
            head: None,
            session,
        },
        peers: PeerLinks {
            peer_hosts: Some(peer_hosts),
            remotes: Vec::new(),
            upstream: Some(upstream),
            peer_modules: Some(peer_modules),
            sanitizer_member: Some(sanitizer_member),
            liveness: Some(liveness),
        },
        transition: EpochTransition::none(),
        observability: Observability {
            counters: Arc::new(Mutex::new(counters)),
            streams: Arc::new(streams),
            probing,
            markers,
            kernel_records,
            nvtx_ranges,
            live_pages: Vec::new(),
        },
    })
}

/// Derives the foreground startup warmup profile from `launch`: cold starts warm greedy decode
/// tiers, while co-resident replacements bound decode/verify tiers to the predecessor's observed
/// concurrency and warm sampled decode graphs only when the predecessor served sampled traffic.
pub(super) fn warmup_profile(launch: &EngineArgs) -> crate::runner::buckets::WarmupProfile {
    crate::runner::buckets::WarmupProfile::from_predecessor(
        launch.predecessor.as_ref(),
        launch.engine_config.kv_cache.block_tokens(),
    )
}

/// Captures every bucket of every worker's runners, each worker's on its capture thread, and
/// waits for each. Every bucket was planned by its rank's load before any worker started
/// (`crate::process::ranks::load`): a first use of a kernel, and a plan a native module builds
/// for a shape, waits for its device under a lock of the whole process, so each happened while
/// no capture of the process was open, and the warm-up only captures.
///
/// The start creates only the fewest segments of each KV region before the warm-up
/// (`ModelRunner::divide`), so what the warm-up and the graphs' instantiation add to a process
/// (instantiated graphs, the libraries' state) lies in quota the cache has not taken, and the
/// rest of the cache is created once the graphs are instantiated
/// (`WeightBinding::instantiate_graphs`, `epoch::create_fitting`). Where other deployments'
/// storage or other processes hold the device's memory, a warm-up allocation fails, and so does
/// the start: the failure names the bytes the device had free as the warm-up began.
///
/// # Errors
///
/// The first worker whose warm-up failed or was cancelled.
pub(super) fn warm_up(
    workers: &[Arc<Worker>],
    profile: crate::runner::buckets::WarmupProfile,
) -> Result<()> {
    // What each worker's device has free as the warm-up begins: the room its growth has.
    let free: Vec<Option<(i32, u64)>> = workers
        .iter()
        .map(|worker| {
            let device = worker.device()?;
            let free = device.memory_info().ok()?.free;
            Some((device.0, free))
        })
        .collect();
    let began = std::time::Instant::now();
    let submissions: Vec<_> = workers
        .iter()
        .map(|worker| worker.warm_up(profile))
        .collect();

    for (index, submission) in submissions.into_iter().enumerate() {
        match submission?.wait() {
            Status::Success(_) => {}
            Status::Failed(fault) => match free.get(index).copied().flatten() {
                Some((device, free)) => bail!(
                    "rank {index}'s warm-up failed: {fault}; the warm-up grows the process beside \
                     the storage the deployment's quota holds, into device {device}'s memory \
                     outside the quota, of which {free} bytes were free as it began"
                ),
                None => bail!("rank {index}'s warm-up failed: {fault}"),
            },
            Status::Cancelled => bail!("rank {index}'s warm-up was cancelled"),
        }
    }
    tracing::info!(
        workers = workers.len(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        "every worker captured its buckets"
    );

    Ok(())
}

/// Pre-warms each worker's per-device page-locked staging slabs off the worker threads (and in
/// parallel across distinct devices) once warmup captures have finalized
/// [`crate::runner::Runner::host_staging`], preventing both `hlse.worker.control` stalls and cold
/// `cuMemHostAlloc` stalls under `driver_gate` on the first live serving step after a switch.
pub(super) fn warm_staging(
    background: &Background,
    workers: &[Arc<Worker>],
    queue_depths: &[usize],
) -> Result<()> {
    let mut by_device: std::collections::BTreeMap<platform::DeviceId, (usize, usize)> =
        std::collections::BTreeMap::new();
    for (index, worker) in workers.iter().enumerate() {
        let Some((device, bytes)) = worker
            .staging_requirement()
            .with_context(|| format!("querying page-locked staging for rank {index}"))?
        else {
            continue;
        };
        let depth = queue_depths.get(index).copied().unwrap_or(2);
        let slots = Worker::staging_warm_slots(depth);
        by_device
            .entry(device)
            .and_modify(|(max_slots, max_bytes)| {
                *max_slots = (*max_slots).max(slots);
                *max_bytes = (*max_bytes).max(bytes);
            })
            .or_insert((slots, bytes));
    }
    if by_device.is_empty() {
        return Ok(());
    }
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = by_device
            .into_iter()
            .map(|(device, (slots, bytes))| {
                background.spawn_in(scope, move |background| {
                    platform::warm_pinned(background, device, slots, bytes).with_context(|| {
                        format!("warming page-locked staging for device {device:?}")
                    })?;
                    tracing::info!(
                        ?device,
                        slots,
                        bytes,
                        "warmed per-device page-locked staging slabs"
                    );
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("staging warm thread panicked"))?
            })
            .collect()
    });
    for result in results {
        result?;
    }
    Ok(())
}

/// The weight binding over `ranks`, each served by its worker of `workers`, and the ranks of the
/// peers behind `remotes`: what the engine changes of the ranks' storages, and how it loads the
/// model the launch serves again.
pub(super) fn weight_binding(
    launch: &EngineArgs,
    model_runner: &ModelRunner,
    ranks: &[LoadedRank],
    workers: &[Arc<Worker>],
    remotes: Vec<(Vec<GroupId>, Arc<Remote>)>,
) -> Result<Arc<WeightBinding>> {
    let mut served = Vec::with_capacity(ranks.len());
    for (rank, worker) in ranks.iter().zip(workers) {
        if let Some(rank) = rank.data_rank(worker)? {
            served.push(rank);
        }
    }

    let target = LoadTarget::of(&launch.engine_config, model_runner.experts());
    Ok(Arc::new(WeightBinding::new(served, target, remotes)))
}

/// Installs the probe points of the devices `model_runner` serves, after setting the NVTX
/// ranges' switch as `profiling_config.nvtx_ranges` states and starting the engine's probe
/// runtime over the launch's built-in packages and deployment's package: the range markers on every device, with their modules
/// compiled through `compiler`, the compile cache of the devices, placing in the first
/// generation's graphs the device functions the packages' probes attach to
/// (`crate::probes::device`); and the counters' record of each graph launch as a whole, in which
/// the executables are then instantiated ([`crate::profiling::counters::record_whole_graphs`]).
///
/// Called before the ranks' workers start and capture the warm-up's graphs.
///
/// # Errors
///
/// A marker module that does not compile or load, or a device that cannot hold the markers'
/// buffers.
pub(super) fn instrument(
    background: &Background,
    launch: &EngineArgs,
    model_runner: &ModelRunner,
    compiler: Option<&crate::modules::kernels::Compiler>,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<(
    Arc<crate::probes::Probing>,
    Option<Arc<crate::profiling::markers::Markers>>,
)> {
    let (builtins, package): (&proto::config::Package, _) = (
        &launch.engine_config.builtins,
        launch.engine_config.package.as_deref(),
    );
    let probing = Arc::new(crate::probes::Probing::start(
        builtins,
        package,
        Arc::clone(store),
        Arc::clone(egress),
    ));

    // A start of no device places no stamp, so its graphs carry none.
    let markers = if let Some(compiler) = compiler
        && let Some(kernels) = model_runner.compile_range_markers(
            background,
            compiler,
            &crate::modules::sources(builtins, package, None)
                .context("reading the range markers' kernel sources")?,
        )? {
        let sink_probing = Arc::clone(&probing);
        let markers = crate::profiling::markers::Markers::with_calibration_interval(
            background,
            kernels,
            Arc::new(move |closed| sink_probing.close(closed)),
            launch.engine_config.worker.report_period,
        )
        .context("installing the range markers")?;
        markers.place(0, probing.device(builtins, package));
        Some(markers)
    } else {
        None
    };

    crate::profiling::counters::record_whole_graphs();
    Ok((probing, markers))
}

/// The session's numbers of the worker groups `groups` (numbered as `numbers`) that hold a rank on
/// the host of the deployment's rank `rank`: the groups a peer link whose ranks start at `rank`
/// serves ranks of.
///
/// # Errors
///
/// A rank the deployment's groups do not place.
pub(super) fn held_groups(
    groups: &[WorkerGroupConfig],
    numbers: &[GroupId],
    rank: u32,
) -> Result<Vec<GroupId>> {
    let (group, position) = WorkerGroupConfig::member_rank(groups, rank as usize)
        .with_context(|| format!("the deployment's worker groups place no rank {rank}"))?;
    let host = &groups[group].ranks[position].host;

    Ok(groups
        .iter()
        .zip(numbers)
        .filter(|(group, _)| group.ranks.iter().any(|placed| placed.host == *host))
        .map(|(_, number)| *number)
        .collect())
}

/// The channels to the epoch's other main processes, as [`meet`] opened them.
pub(super) enum Links {
    /// This process holds every rank of its group.
    Alone,
    /// The scheduler node's: every peer's registered channel, by the first rank it serves.
    Accepted(Vec<(u32, service::Connection)>),
    /// A peer's: its channel to the scheduler node.
    Registered(service::Connection),
}

/// Meets the epoch's other main processes the launch names: the scheduler node accepts every
/// peer's registration on the listener it inherited, and a peer connects to it and registers,
/// each within the epoch's join bound (`worker_config.join_timeout`). Returns where the group's
/// ranks form their host group, and the channels.
///
/// # Errors
///
/// Fails when a peer does not register in time, or registers for another epoch or build.
pub(super) fn meet(launch: &EngineArgs) -> Result<(Meeting, Links)> {
    let Some(world) = &launch.world else {
        return Ok((Meeting::Local, Links::Alone));
    };
    let join = launch.engine_config.worker.join_timeout;
    let rendezvous = |listener| {
        Meeting::World(Rendezvous {
            listener,
            endpoint: world.store.clone(),
            epoch: world.scheduler,
            formation: SERVING,
            timeout: join,
        })
    };
    match world.inherited {
        Some(inherited) => {
            // SAFETY: the daemon reserved both sockets for this process and its supervisor
            // placed them at these descriptors (`Spawn::inherit`); nothing else in the process
            // owns them.
            let (channel, store) = unsafe {
                (
                    <std::net::TcpListener as std::os::fd::FromRawFd>::from_raw_fd(
                        inherited.channel,
                    ),
                    <std::net::TcpListener as std::os::fd::FromRawFd>::from_raw_fd(inherited.store),
                )
            };
            let listener = service::Listener::from_tcp(channel)
                .context("taking the peer listener this process inherited")?;
            tracing::info!(
                peers = world.peers,
                channel = %world.channel,
                "awaiting the epoch's peer main processes"
            );
            let accepted = crate::executor::peers::accept(
                &listener,
                world.peers as usize,
                launch.engine,
                join,
            )?;
            Ok((rendezvous(Some(store)), Links::Accepted(accepted)))
        }
        None => {
            let channel = crate::executor::peers::register(
                &world.channel,
                launch.rank,
                world.scheduler,
                join,
            )?;
            tracing::info!(
                rank = launch.rank,
                scheduler = %world.channel,
                "registered with the epoch's scheduler node"
            );
            Ok((rendezvous(None), Links::Registered(channel)))
        }
    }
}

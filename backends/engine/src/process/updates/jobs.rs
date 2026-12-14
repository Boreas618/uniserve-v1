//! Off-control-thread worker routines for generation preparation, switch, commit, rollback,
//! predecessor settlement, and incremental KV-cache growth, dispatched via [`FnJob`] and
//! [`SilentJob`] without one-off `*Job` wrapper structs.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::Sender;
use hlse_core::epoch::{EpochInput, EpochOutput};
use service::lock;

use super::verify::{Verification, Verifier, effective_generation_numerics, verify};
use super::{Prepared, Shaped, epoch, generation, operations};
use crate::batch::Numerics;
use crate::process::control::EpochLoop;
use crate::process::control::jobs::{ControlHandle, FnJob, Lane, SilentJob};
use crate::process::control::reports;
use crate::process::ingress::{HandlerPool, chat, router};
use crate::process::topology::{binding, ranks, shapes};
use platform::Background;

/// Builds candidate runner options and scheduling bounds for a generation's `stated` graph options
/// when they differ from `serving`. Runs on the preparation worker thread because
/// [`shapes::runner_options`] queries `Runner::buckets` and may compile the deployment's wasm
/// module, which must never block the engine's control loop.
fn shape_generation(
    config: &proto::config::EngineConfig,
    engine_bounds: &shapes::Bounds,
    serving: &proto::config::GraphOptions,
    stated: proto::config::GraphOptions,
) -> Result<(generation::Options, shapes::Bounds)> {
    // Only the buckets, the candidates, the drafts and the acceptance rule the model opens with
    // shape the runners by themselves: options that differ in their modules alone keep every
    // runner's shape and graphs while the generation's model computes in them, and capture again
    // only the buckets whose launches it changes.
    let reshapes = stated.reshapes(serving);
    let runners = shapes::runner_options(config, &stated)
        .map_err(|error| anyhow::anyhow!("the generation's graph options: {error:#}"))?;
    let bounds = engine_bounds.under(config, &runners, stated.max_logprobs);
    Ok((
        generation::Options {
            stated,
            runners,
            reshapes,
            recapture: false,
            serving: serving.clone(),
        },
        bounds,
    ))
}

/// Has `shaped`, a generation's graph options and bounds, name the checkpoint its schedulers ask
/// what each request computes next ([`crate::scheduler::GraphLimits::model`]) when its options
/// state another drafter than `serving`'s: the checkpoint of a deployment of `config` with the
/// generation's drafter composed, the one its ranks' model reads. A generation of the serving
/// drafter keeps the serving checkpoint, and an engine whose schedulers ask no model asks none.
///
/// # Errors
///
/// The generation's checkpoint does not open or its drafter does not compose.
fn asked_model(
    shaped: &mut Shaped,
    serving: &proto::config::GraphOptions,
    config: &proto::config::EngineConfig,
) -> Result<()> {
    if shaped.options.drafter == serving.drafter || shaped.bounds.scheduling.model.is_none() {
        return Ok(());
    }

    let mut drafting = config.clone();
    drafting.speculative.model_dir = shaped.options.drafter.as_ref().map(PathBuf::from);
    let checkpoint = ranks::read_checkpoint(&drafting)
        .context("opening the checkpoint the generation's schedulers ask")?;
    let mut limits = (*shaped.bounds.scheduling).clone();
    limits.model = Some(crate::scheduler::ModelCheckpoint(Arc::new(checkpoint)));
    shaped.bounds.scheduling = Arc::new(limits);
    Ok(())
}

/// Inputs for building, verifying, compiling, and staging a candidate generation beside live
/// serving on a detached worker thread.
pub(super) struct PrepareInputs {
    pub(super) generation: u64,
    pub(super) stated_graphs: Option<proto::config::GraphOptions>,
    pub(super) builtins: proto::config::Package,
    pub(super) package: Option<proto::config::Package>,
    pub(super) next_drafts: u32,
    pub(super) next_drafter: Option<String>,
    pub(super) serving_options: proto::config::GraphOptions,
    pub(super) serving_numerics: Numerics,
    pub(super) engine_config: proto::config::EngineConfig,
    pub(super) engine_bounds: shapes::Bounds,
    pub(super) workers: Vec<Arc<crate::worker::Worker>>,
    pub(super) sandbox: Verifier,
    pub(super) route: Option<Arc<crate::executor::Route>>,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) peer_modules: Option<Arc<generation::PeerModules>>,
    pub(super) control: ControlHandle,
    pub(super) alone: bool,
    pub(super) replay_batches: Vec<proto::replay::ReplayBatch>,
    pub(super) store: Arc<crate::stats::Store>,
    pub(super) egress: Arc<dyn registry::Egress>,
    pub(super) probing: Option<Arc<crate::probes::Probing>>,
    pub(super) markers: Option<Arc<crate::profiling::markers::Markers>>,
}

/// Builds, verifies, compiles, and stages a candidate generation beside live serving.
pub(super) fn prepare_generation(
    background: &Background,
    inputs: PrepareInputs,
) -> Result<(Prepared, Vec<String>)> {
    let PrepareInputs {
        generation,
        stated_graphs,
        builtins,
        package,
        next_drafts,
        next_drafter,
        serving_options,
        serving_numerics,
        engine_config,
        engine_bounds,
        workers,
        sandbox,
        route,
        binding,
        peer_modules,
        control,
        alone,
        replay_batches,
        store,
        egress,
        probing,
        markers,
    } = inputs;

    // Gives back the epoch's own KV cache tail, its running requests giving way to the host
    // where they hold it, until each device has room for what the generation maps there, the
    // peers' devices among them (`generation::make_room`), on the operations thread, where the
    // epoch's segments change, while the schedulers serve. Only the scheduler node calls it: a
    // peer asks the scheduler node for its room. A process of one device makes its room so
    // too: its KV cache fills its quota as any process's does, and only the boundary's module
    // loads, which wait on no other device, skip the control thread when it serves alone.
    let room_control = control.clone();
    let room = move |devices: std::collections::BTreeMap<[u8; 16], u64>| -> Result<()> {
        let (reply, replied) = crossbeam_channel::bounded(1);
        let devices_bound = (devices, crate::storage::capacity::Bound::Quota);
        let answer = move |made| {
            let _ = reply.send(made);
        };
        if !room_control.post(move |proc, _| proc.own_room(devices_bound, answer)) {
            bail!("the control thread ended before making room for the generation");
        }
        replied.recv().map_err(|_| {
            anyhow::anyhow!("the engine ended before making room for the generation")
        })?
    };
    // The epoch's sanitizer verifies the generation with storage of its own outside every quota,
    // and takes the room a raise of it lacks from the same tail, on one device as on several.
    let sanitizer_room = super::sanitizer_room(control.clone());

    // Loads staged CUDA modules on the operations thread inside a single batch boundary so no
    // NCCL collective is in flight on any rank during `cuLibraryLoadData` /
    // `cuKernelGetFunction`. Routing through the control thread serializes the boundary with
    // `Drain` and refuses to pause if the engine began draining or discarded the update.
    let boundary = move |job: generation::BoundaryJob| -> Result<()> {
        if alone {
            return service::logging::timed("load", || job(background));
        }
        let (reply, replied) = crossbeam_channel::bounded(1);
        if !control.post(move |proc, _| proc.load_modules(generation, job, reply)) {
            bail!("the control thread ended before loading modules");
        }
        replied
            .recv()
            .map_err(|_| anyhow::anyhow!("the engine ended before loading modules"))?
    };

    // Build candidate runner options (which may compile the deployment's wasm module) and
    // resolve package probes on the preparation worker thread rather than the control loop
    // so building wasm modules never stalls HTTP intake, streaming output, or `/v1/models`.
    let shaped = match stated_graphs
        .map(|stated| shape_generation(&engine_config, &engine_bounds, &serving_options, stated))
        .transpose()
    {
        Ok(shaped) => shaped,
        Err(error) => {
            let reason = format!("{error:#}");
            if let Some(peer_modules) = peer_modules.as_ref() {
                peer_modules.finish_early(generation, Err(reason));
            } else {
                binding.cancel_peer_prepare(generation, &reason);
            }
            return Err(error);
        }
    };
    let (mut options, bounds) = shaped.unzip();
    let device_probes = |builtins, pkg| {
        probing.as_ref().map_or_else(
            || crate::probes::Probing::device_points(builtins, pkg, &store, &egress),
            |probing| probing.device(builtins, pkg),
        )
    };
    let next_probes = device_probes(&builtins, package.as_ref());
    if let Some(markers) = markers.as_ref() {
        markers.place(generation, Arc::clone(&next_probes));
    }
    let mut resolve = || -> Result<Verification> {
        if let Some(options) = options.as_mut() {
            let serving_probes = device_probes(
                &serving_options.builtins,
                serving_options.package.as_deref(),
            );
            options.recapture = next_probes != serving_probes;
        }
        // The generation is verified in the sanitizer before anything of it reaches the
        // engine.
        verify(
            &sandbox,
            (generation, options.as_ref()),
            (replay_batches.clone(), Some(Arc::clone(&sanitizer_room))),
            (&serving_options, &engine_config),
            (probing.as_deref(), &store, &egress),
        )
    };
    let Verification {
        admitted,
        uncompared,
        opens: verified_opens,
        calibration,
    } = match resolve() {
        Ok(verification) => verification,
        Err(error) => {
            let reason = format!("{error:#}");
            if let Some(peer_modules) = peer_modules.as_ref() {
                peer_modules.finish_early(generation, Err(reason));
            } else {
                binding.cancel_peer_prepare(generation, &reason);
            }
            return Err(error);
        }
    };

    // The models this process opens for the generation: its binding counts every open of a
    // rank's model, and the preparation is the only one that opens any while it runs.
    let opened_before = binding.opens();
    generation::kernels(
        background,
        &workers,
        (generation, options.as_ref()),
        &binding,
        peer_modules.as_ref(),
        markers.as_deref(),
        (&boundary, &room),
    )
    .and_then(|(sources, reshaped)| {
        // The generation's graph options with the bounds they hold the engine to, and how its
        // staging found the runners compute it: options that keep the serving shapes still
        // leave them when the generation's model does not compute in them, and the switch
        // follows what the workers prepared.
        let mut shaped = options
            .as_ref()
            .zip(bounds)
            .map(|(options, bounds)| Shaped {
                options: options.stated.clone(),
                bounds,
                reshapes: reshaped,
            });

        // A generation that composes another drafter has the schedulers ask the model of its
        // checkpoint, as its ranks' model reads it; opened here, beside serving, so its
        // switch reads no file.
        if let Some(shaped) = shaped.as_mut() {
            asked_model(shaped, &serving_options, &engine_config)?;
        }
        let schedule = generation::schedule(&builtins, package.as_ref())?;
        let slices = crate::modules::slices(&builtins, package.as_ref())
            .context("building the generation's device slices")?;
        let drafter = ranks::drafter_identity(
            next_drafts,
            next_drafter.as_deref().map(std::path::Path::new),
            &engine_config.load.format,
        )?;
        let drafter_unchanged = if (
            serving_options.num_draft_tokens,
            serving_options.drafter.as_deref(),
        ) == (next_drafts, next_drafter.as_deref())
        {
            true
        } else {
            let serving_drafter = ranks::drafter_identity(
                serving_options.num_draft_tokens,
                serving_options.drafter.as_deref().map(std::path::Path::new),
                &engine_config.load.format,
            )?;
            drafter == serving_drafter
        };
        // The numerics follow what the options state the kernels compute with, whatever shapes
        // the runners compute it in.
        let reshapes = options.as_ref().is_some_and(|options| options.reshapes);
        let candidate_numerics =
            crate::modules::numerics((&builtins, package.as_ref()), &slices, drafter.as_ref());
        let numerics = effective_generation_numerics(
            serving_numerics,
            candidate_numerics,
            admitted,
            &uncompared,
            drafter_unchanged,
            reshapes,
        );
        if numerics == serving_numerics && candidate_numerics != serving_numerics {
            tracing::info!(
                generation,
                "sanitizer-admitted kernel generation inherits serving numerics; in-flight \
                 requests and shared prefix cache continue without recomputation"
            );
        }
        generation::ready_first(route.as_ref(), &workers, generation)?;
        let opens = verified_opens + (binding.opens() - opened_before);
        let prepared = Prepared {
            schedule,
            shaped,
            sources,
            numerics,
            opens,
            calibration,
        };
        Ok((prepared, uncompared))
    })
}

/// Result of installing a host program update on the serialized operations thread.
pub(super) struct ProgramSwap {
    pub(super) target: (proto::config::Package, Option<proto::config::Package>),
    pub(super) built: (crate::modules::Built, Option<crate::modules::Built>),
    pub(super) result: Result<()>,
}

/// Swaps host schedule, router, handler pool, and processor instances at a step boundary on the
/// serialized operations thread.
pub(super) fn apply_program_swap(
    schedulers: &[Sender<crate::scheduler::Message>],
    chat: &chat::ChatEngine,
    router: &router::Router,
    handlers: &HandlerPool,
    program: reports::ProgramReady,
    queued: Instant,
) -> ProgramSwap {
    service::logging::phase("queued", queued);
    let reports::ProgramReady {
        target,
        schedule,
        built,
        instances,
    } = program;
    let reports::Instances {
        schedules,
        router: routed,
        handlers: hosts,
    } = instances;
    let result = generation::swap_schedule(schedulers, schedules);
    if result.is_ok() {
        // The requests that arrive from here on are routed and handled by the program's
        // instances, prepared beside serving.
        service::logging::timed("adopt", || {
            let replaced = router.install(routed);
            crate::reaper::reap(replaced);
            handlers.install(hosts);
            chat.adopt_processor(
                &crate::package::processor::Modules::of(&target.0, target.1.as_ref()),
                schedule,
            );
        });
    }
    ProgramSwap {
        target,
        built,
        result,
    }
}

/// Outcome of committing a trial generation: either the generation committed or a late bucket
/// switch failure forced an immediate rollback on the operations thread.
pub(super) enum CommitOutcome {
    Committed {
        generation: u64,
        result: Result<()>,
    },
    RolledBack {
        update: u64,
        reason: String,
        result: Result<()>,
    },
}

/// Checks whether the co-resident predecessor epoch's device storage has retired; once gone,
/// refreshes every scheduler's catalogue (`Message::Relist`), re-settles this epoch's exact solo
/// `Item::Process` reservation across local and peer ranks (releasing any co-resident same-PID
/// over-charge before KV growth), and refreshes the unaccounted-memory baseline.
pub(in crate::process) fn settle_retired_predecessor(
    background: &Background,
    schedulers: &[Sender<crate::scheduler::Message>],
    binding: &binding::WeightBinding,
    predecessor: u64,
) -> bool {
    match binding.holds_storage_of(predecessor) {
        Ok(false) => {
            for scheduler in schedulers {
                let _ = scheduler.send(crate::scheduler::Message::Relist);
            }
            if let Err(error) = binding.settle_process_all(background) {
                tracing::warn!(
                    predecessor,
                    error = %format!("{error:#}"),
                    "settling exact process storage after predecessor retirement failed"
                );
            }
            binding.refresh_ledger_baseline(&format!(
                "the retirement of predecessor epoch {predecessor}"
            ));
            true
        }
        Ok(true) => false,
        Err(error) => {
            tracing::warn!(
                predecessor,
                error = %format!("{error:#}"),
                "checking whether the predecessor's storage retired failed; will retry on the \
                 next grow"
            );
            false
        }
    }
}

/// Mutable state carried across incremental KV-cache grow rounds on `Lane::Serial`.
pub(super) struct GrowState {
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: crate::storage::client::StorageClient,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) relist: Option<u64>,
    pub(super) switch_host: Arc<std::sync::Mutex<operations::reclaim::ReclaimState>>,
    pub(super) plans: Arc<std::sync::Mutex<operations::handover::Plans>>,
    pub(super) grow_retrigger: Arc<AtomicU64>,
    pub(super) transfers: Option<Arc<std::sync::Mutex<Option<epoch::Transfers>>>>,
    pub(super) round: u32,
    pub(super) first_round: bool,
    pub(super) blocked_grants: BTreeSet<usize>,
}

/// Outcome of one incremental grow round: whether predecessor storage retired during this round,
/// any retrigger token consumed by the worker, and the next round's state (or `None` when growth
/// reached fixpoint).
struct GrowStep {
    predecessor_retired: bool,
    consumed_retrigger_gen: u64,
    next: Option<Box<GrowState>>,
}

/// Dispatches one incremental KV-cache grow round on `Lane::Serial`, self-requeueing between
/// rounds so `ExpandArena`, `Reclaim`, `ReleaseShrunk`, and `Drain` never stall behind a
/// multi-second grow loop.
///
/// All growth triggers (`Command::Grow`, `Promote { grow }`, `Event::LiftReclaim`, and
/// `ResizeCache { Grow }`) converge here so rounds never interleave and every waiting admin
/// `ResizeCache { Grow }` caller receives its `Operated` reply when the chain settles.
pub(super) fn dispatch_grow_round(proc: &mut EpochLoop, mut state: GrowState) {
    proc.dispatch(FnJob::new(
        Lane::Serial,
        move |background| -> Result<GrowStep> {
            // `epoch::grow_round` acquires per-group `binding.restructuring_groups(&groups)` locks
            // around each independent worker-group bucket (splitting `kv_rw` and `kv_ro`), so we
            // never hold a whole-epoch `binding.restructuring()` lock across all DP groups.
            let mut predecessor_retired = false;
            if state.first_round {
                if let Some(predecessor) = state.relist
                    && settle_retired_predecessor(background, &state.schedulers, &state.binding, predecessor)
                {
                    state.relist = None;
                    predecessor_retired = true;
                }
                if let Some(ref transfers) = state.transfers {
                    let held = *lock(transfers);
                    if let Some(held) = held {
                        match epoch::end_transfers(&state.head, &state.binding, held) {
                            Ok(true) => *lock(transfers) = None,
                            Ok(false) => {}
                            Err(error) => tracing::warn!(
                                error = %format!("{error:#}"),
                                "the target keeps its transfer session, and the next grow closes it"
                            ),
                        }
                    }
                }
                epoch::state_growth(&state.schedulers, &state.head, &state.binding, true)?;
                state.first_round = false;
            }

            if lock(&state.switch_host).has_active_reclaim() || lock(&state.plans).is_active() {
                let _ = epoch::state_growth(&state.schedulers, &state.head, &state.binding, false);
                return Ok(GrowStep {
                    predecessor_retired,
                    consumed_retrigger_gen: 0,
                    next: None,
                });
            }

            match epoch::grow_round(background,
                &state.schedulers,
                &state.head,
                &state.binding,
                state.round,
                &mut state.blocked_grants,
            ) {
                Ok((0, _)) => {
                    // Close two post-switch seams before clearing `Message::Growing`:
                    // 1. Another `Grow` arrived while this round was running (`grow_retrigger`);
                    // 2. The co-resident predecessor retired during this round, releasing GPU quota
                    //    after `grow_round` already returned `created == 0`.
                    let consumed_retrigger_gen = state.grow_retrigger.swap(0, Ordering::AcqRel);
                    let retired_now = state.relist.is_some_and(|predecessor| {
                        settle_retired_predecessor(background, &state.schedulers, &state.binding, predecessor)
                    });
                    if retired_now {
                        state.relist = None;
                        predecessor_retired = true;
                    }
                    if consumed_retrigger_gen != 0 || retired_now {
                        state.round = state.round.clamp(1, epoch::MAX_GROW_ROUND);
                        state.first_round = true;
                        return Ok(GrowStep {
                            predecessor_retired,
                            consumed_retrigger_gen,
                            next: Some(Box::new(state)),
                        });
                    }
                    epoch::state_growth(&state.schedulers, &state.head, &state.binding, false)?;
                    Ok(GrowStep {
                        predecessor_retired,
                        consumed_retrigger_gen: 0,
                        next: None,
                    })
                }
                Ok((_, _)) => {
                    state.round = state.round.saturating_mul(2).min(epoch::MAX_GROW_ROUND);
                    Ok(GrowStep {
                        predecessor_retired,
                        consumed_retrigger_gen: 0,
                        next: Some(Box::new(state)),
                    })
                }
                Err(error) => {
                    let _ =
                        epoch::state_growth(&state.schedulers, &state.head, &state.binding, false);
                    Err(error)
                }
            }
        },
        move |outcome: Result<GrowStep>, proc: &mut EpochLoop, _| match outcome {
            Ok(GrowStep {
                predecessor_retired,
                consumed_retrigger_gen,
                next: Some(mut next),
            }) => {
                let reclaim_active = lock(&proc.storage.switch_host).has_active_reclaim()
                    || lock(&proc.storage.plans).is_active();
                for output in proc.step_control(EpochInput::GrowRoundContinue {
                    predecessor_retired,
                    consumed_retrigger_gen,
                    reclaim_active,
                }) {
                    match output {
                        EpochOutput::ContinueGrow { relist_predecessor } => {
                            next.relist = relist_predecessor;
                            dispatch_grow_round(proc, *next);
                            return;
                        }
                        EpochOutput::StopGrow { clear_growing } => {
                            if clear_growing {
                                let schedulers = next.schedulers;
                                let head = next.head;
                                let binding = next.binding;
                                proc.dispatch(SilentJob::serial(move |_| {
                                    let _held = binding.restructuring();
                                    let _ =
                                        epoch::state_growth(&schedulers, &head, &binding, false);
                                }));
                            }
                            proc.storage.growth.retrigger_signal.store(0, Ordering::Release);
                            for (front, id) in proc.storage.growth.take_all_waiters() {
                                proc.operated(front, id, Ok(None));
                            }
                            return;
                        }
                        _ => {}
                    }
                }
            }
            Ok(GrowStep {
                predecessor_retired,
                consumed_retrigger_gen: _,
                next: None,
            }) => {
                let reclaim_active = lock(&proc.storage.switch_host).has_active_reclaim()
                    || lock(&proc.storage.plans).is_active();
                let has_session = proc.segment_parts().is_ok();
                let done_waiters = std::mem::take(&mut proc.storage.growth.waiters);
                for (front, id) in done_waiters {
                    proc.operated(front, id, Ok(None));
                }
                let queued = std::mem::take(&mut proc.storage.growth.next_waiters);
                proc.storage.growth.retrigger_signal.store(0, Ordering::Release);
                let outputs = proc.step_control(EpochInput::GrowFinished {
                    predecessor_retired,
                    ok: true,
                    reclaim_active,
                    has_session,
                });
                let mut restarted = false;
                for output in outputs {
                    if let EpochOutput::GrowEnded {
                        failed: false,
                        restart_grow: Some(relist),
                    } = output
                        && let Ok((schedulers, head, binding)) = proc.segment_parts()
                    {
                        restarted = true;
                        proc.storage.growth.waiters = queued.clone();
                        let switch_host = Arc::clone(&proc.storage.switch_host);
                        let plans = Arc::clone(&proc.storage.plans);
                        let grow_retrigger = Arc::clone(&proc.storage.growth.retrigger_signal);
                        let transfers = proc
                            .engine
                            .as_ref()
                            .map(|engine| Arc::clone(&engine.transition.transfers));
                        dispatch_grow_round(
                            proc,
                            GrowState {
                                schedulers,
                                head,
                                binding,
                                relist,
                                switch_host,
                                plans,
                                grow_retrigger,
                                transfers,
                                round: 1,
                                first_round: true,
                                blocked_grants: BTreeSet::new(),
                            },
                        );
                    }
                }
                if !restarted {
                    for (front, id) in queued {
                        proc.operated(front, id, Ok(None));
                    }
                }
            }
            Err(error) => {
                let message = format!("{error:#}");
                let partial = crate::error::has_partial_unmap(&error);
                if partial {
                    tracing::error!(error = %message, "partial VMM unmap divergence while growing the cache");
                } else {
                    tracing::warn!(error = %message, "growing the cache failed");
                }
                proc.storage.growth.retrigger_signal.store(0, Ordering::Release);
                let _ = proc.step_control(EpochInput::GrowFinished {
                    predecessor_retired: false,
                    ok: false,
                    reclaim_active: false,
                    has_session: false,
                });
                for (front, id) in proc.storage.growth.take_all_waiters() {
                    proc.operated(front, id, Err(anyhow::anyhow!(message.clone())));
                }
                if partial {
                    let reason = format!(
                        "partial VMM unmap divergence while growing the cache: {message}"
                    );
                    proc.fail(
                        reason.clone(),
                        crate::process::control::lifecycle::fault(
                            proto::process::FaultKind::Release,
                            reason,
                            None,
                        ),
                    );
                }
            }
        },
    ));
}

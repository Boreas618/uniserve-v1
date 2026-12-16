//! Per-rank sanitizer execution state, scoped thread spawning with [`ops::SourceScope`]
//! inheritance, `PoisonPool` opening, reclaim, and orderly teardown.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::thread::{Scope, ScopedJoinHandle};

use anyhow::{Context as _, Result, anyhow};
use platform::{Background, DeviceId, PinnedBuffer, PinnedReservation, Stream};

use crate::package::PackageModel;
use crate::process::control::host::CancelSignal;
use crate::process::topology::ranks::{Loaded, LoadedRank, ModelRunner, fewest_units};
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::step;
use crate::runner::{Forward, Runner as _};
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;
use crate::storage::pool::{CacheRegions, KvStorage, PageTable};
use crate::storage::weights::WeightStore;

use super::super::poison::{PoisonLayout, PoisonTampering, build_poison_layout, poison_tables};
use super::super::progress::Watch;
use super::super::replay::SuiteOutputs;
use super::Failure;
use super::memory::{
    SANITIZER_UNIT, measure_sanitizer_bytes, reserve_outside, sanitizer_cache_config,
    vmm_granularity,
};

/// Spawns a scoped child thread named `name` that captures and enters the parent thread's active
/// [`crate::process::control::host::EpochContext`] (propagating isolated `ops::SourceScope`,
/// `platform::StreamScope`, `platform::private::PrivateScope`, and `CancelSignal`) and runs
/// `work` with a capability of its own, admitted as the parent's `background` is: a rank's work
/// maps, measures and releases device storage on its own thread.
pub(super) fn spawn_scoped_with_scope<'scope, T: Send + 'scope>(
    background: &Background,
    scope: &'scope Scope<'scope, '_>,
    name: String,
    work: impl FnOnce(&Background) -> T + Send + 'scope,
) -> std::io::Result<ScopedJoinHandle<'scope, T>> {
    let host_ctx = crate::process::control::host::EpochContext::current();
    background.spawn_scoped(
        std::thread::Builder::new().name(name),
        scope,
        move |background| {
            let _ctx_guard = host_ctx.enter();
            work(background)
        },
    )
}

/// Spawns a scoped rank worker thread (`sanitizer-rank-{index}`) that inherits and enters the
/// parent thread's active [`ops::SourceScope`], with a capability admitted as `background` is.
pub(super) fn spawn_rank<'scope, T: Send + 'scope>(
    background: &Background,
    scope: &'scope Scope<'scope, '_>,
    index: usize,
    work: impl FnOnce(&Background) -> T + Send + 'scope,
) -> std::io::Result<ScopedJoinHandle<'scope, T>> {
    spawn_scoped_with_scope(background, scope, format!("sanitizer-rank-{index}"), work)
}

/// Reusable page-locked host readback buffer for one sanitizer rank so every replay step issues a
/// single async DMA batch (`chosen`, `logits`, `future`, `lengths`) behind its forward without
/// pageable-memory staging stalls or per-step heap page faults.
pub(super) struct PinnedReadback {
    device: DeviceId,
    buffer: Option<Arc<PinnedBuffer>>,
}

impl PinnedReadback {
    pub(super) fn new(device: DeviceId) -> Self {
        Self {
            device,
            buffer: None,
        }
    }

    /// Returns a page-locked buffer holding at least `bytes`, growing geometrically on demand.
    pub(super) fn ensure(
        &mut self,
        background: &Background,
        bytes: usize,
    ) -> crate::error::Result<Arc<PinnedBuffer>> {
        let needed = bytes.max(4096);
        if let Some(buffer) = &self.buffer
            && buffer.len() >= needed
        {
            return Ok(Arc::clone(buffer));
        }
        let alloc = needed.next_power_of_two();
        let buffer = Arc::new(PinnedBuffer::new(background, self.device, alloc)?);
        self.buffer = Some(Arc::clone(&buffer));
        Ok(buffer)
    }
}

/// One rank of pinned Gen 0 `GoldenRef` inside the sanitizer worker.
///
/// `GoldenRank` holds the epoch's initial trusted Gen 0 model, runner, kernels, keys, and
/// `PoisonPool` arena. Intermediate generation commits NEVER overwrite `GoldenRank`.
pub(super) struct GoldenRank {
    pub(super) model_runner: ModelRunner,
    pub(super) device: DeviceId,
    pub(super) stream: Stream,
    pub(super) client: Option<Arc<StorageClient>>,
    pub(super) store: Arc<WeightStore>,
    pub(super) cache: Arc<Mutex<KvStorage>>,
    pub(super) tables: PageTable,
    pub(super) poison_layout: PoisonLayout,
    /// Exact-sized activation region for `GoldenRef`'s runner (zero headroom).
    pub(super) region: Arc<Storage>,
    pub(super) region_bytes: usize,
    /// Pinned Gen 0 model, runner (behind `Arc<Mutex<_>>` so rare eager/diagnostic steps can
    /// dispatch through `'static + Send` `SanitizerSlotAction` closures with zero contention),
    /// kernels, launch keys, and weight load order.
    pub(super) model: Arc<PackageModel>,
    pub(super) runner: Arc<Mutex<step::ModelRunner>>,
    pub(super) kernels: Arc<ops::Generation>,
    pub(super) keys: BTreeSet<ops::LaunchRecord>,
    pub(super) golden_weights: Vec<(weights::WeightKey, bool)>,
    /// RAII guard keeping this rank's isolated `PrivateScope` `SanitizerAccounting` hook
    /// registered for the entire `Session` lifetime; dropped LAST after teardown flushes.
    pub(super) private: Option<Arc<crate::storage::client::AccountingGuard>>,
    /// Whether the offline diagnostic difference kernels have been compiled for this rank.
    pub(super) differences: bool,
    pub(super) watch: Arc<Watch>,
    /// Reusable page-locked host staging for batched async replay step readback.
    pub(super) readback: PinnedReadback,
    /// The page-locked staging one step of the rank's runner carves from its exclusive
    /// reservation ([`crate::runner::Runner::host_staging`]), held for as long as the rank lives
    /// and entered on whichever thread (sanitizer rank or serving worker) runs its replay or
    /// diagnostic step.
    pub(super) staging: Option<Arc<PinnedReservation>>,
    /// Cached `GoldenRef` full-batch outputs on the active `CalibratedPlan`; `None` on ranks that
    /// compute no logits (non-final pipeline stages or dedicated expert ranks).
    pub(super) golden_outputs: Option<SuiteOutputs>,
    /// Bystander `PoisonPool` verification result from the winning `golden_full` pass, preserved
    /// so cross-epoch succession can reuse `golden_outputs` without dropping poison checks.
    pub(super) golden_poison: Option<PoisonTampering>,
}

/// Combines per-rank preparation results in rank order, escalating to `poisoned: true` if any rank
/// failed with a poisoned context even when an earlier rank failed cleanly.
pub(super) fn collect_rank_results<T>(
    results: Vec<std::result::Result<T, Failure>>,
) -> std::result::Result<Vec<T>, Failure> {
    let mut values = Vec::with_capacity(results.len());
    let mut first_failure: Option<Failure> = None;
    for outcome in results {
        match outcome {
            Ok(value) => values.push(value),
            Err(failure) => match &mut first_failure {
                None => first_failure = Some(failure),
                Some(existing) if !existing.poisoned && failure.poisoned => {
                    *existing = failure;
                }
                Some(_) => {}
            },
        }
    }
    match first_failure {
        Some(failure) => Err(failure),
        None => Ok(values),
    }
}

/// What a rank of the colocated sanitizer computes in beside its runner
/// ([`open_sanitizer_ranks`]): the activation memory its eager forwards allocate in, its arena
/// byte size, and the stream they run on.
///
/// Offline per-operator diagnostic regions are NOT pre-allocated here; they are allocated on
/// demand only after a `NumericGate` refusal (exact bytes, zero headroom or floor).
pub(super) struct SanitizerRankMemory {
    /// The device memory the runner's activation region lies in, kept for as long as the runner
    /// addresses it.
    pub(super) region: Arc<Storage>,
    /// Exact bytes of `region`.
    pub(super) region_bytes: usize,
    /// The stream the runner computes on.
    pub(super) stream: Stream,
    /// The page-locked staging one step of the runner carves ([`reserve_staging`]).
    pub(super) staging: Option<Arc<PinnedReservation>>,
}

/// Opens every rank loaded onto [`crate::process::topology::ranks::Backing::Sanitizer`], each on a
/// scoped thread inheriting the caller's [`ops::SourceScope`]: a `PoisonPool` arena of exact
/// `arena_placed_bytes` (active + bystander poison blocks, zero headroom), an activation region of
/// exact profiled peak for `selected_buckets` rounded only to hardware VMM granularity, and its
/// runner over that arena with its rank's communicators, expert union and content context.
pub(super) fn open_sanitizer_ranks(
    background: &Background,
    ranks: &mut [LoadedRank],
    (selected_slots, arena_placed_bytes): (u32, u64),
    selected_buckets: &[Bucket],
    baselines: &[u64],
    cancel: &CancelSignal,
) -> Result<Vec<SanitizerRankMemory>> {
    if cancel.is_cancelled() {
        anyhow::bail!("sanitizer cancelled before opening ranks");
    }
    if baselines.len() != ranks.len() {
        anyhow::bail!(
            "sanitizer baseline count ({}) does not match rank count ({})",
            baselines.len(),
            ranks.len()
        );
    }
    let outcomes: Vec<Result<SanitizerRankMemory>> = std::thread::scope(|scope| {
        let spawned: Vec<_> = ranks
            .iter_mut()
            .zip(baselines.iter().copied())
            .enumerate()
            .map(|(index, (rank, baseline))| {
                spawn_scoped_with_scope(
                    background,
                    scope,
                    format!("sanitizer-open-{index}"),
                    move |background| {
                        open_sanitizer_rank(
                            background,
                            rank,
                            (selected_slots, arena_placed_bytes),
                            selected_buckets,
                            baseline,
                            cancel,
                        )
                    },
                )
            })
            .collect();
        spawned
            .into_iter()
            .map(|spawn| {
                let handle = spawn.context("starting a sanitizer rank's opening")?;
                handle
                    .join()
                    .map_err(|_| anyhow!("a sanitizer rank's opening panicked"))?
            })
            .collect()
    });
    if outcomes.iter().any(Result::is_err) {
        let mut first_error = None;
        let items: Vec<_> = ranks
            .iter_mut()
            .zip(outcomes)
            .map(|(rank, outcome)| match outcome {
                Ok(memory) => (rank, Some(memory)),
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                    (rank, None)
                }
            })
            .collect();
        run_rank_tasks(
            background,
            items,
            "open-abort",
            |background, (rank, memory)| {
                if let Some(memory) = &memory {
                    let _ = memory.stream.synchronize();
                }
                let Loaded::Text(text) = &mut rank.loaded;
                if let Some(mut runner) = text.runner.take() {
                    let member = runner.leave_union();
                    drop(runner);
                    if let Some(member) = member {
                        let _ = member.release(background);
                    }
                }
                drop(memory);
            },
        );
        let _ = platform::reclaim::flush(background);
        return Err(first_error.unwrap_or_else(|| anyhow!("opening sanitizer ranks failed")));
    }
    outcomes.into_iter().collect()
}

/// One rank of [`open_sanitizer_ranks`].
fn open_sanitizer_rank(
    background: &Background,
    rank: &mut LoadedRank,
    (selected_slots, arena_placed_bytes): (u32, u64),
    selected_buckets: &[Bucket],
    baseline: u64,
    cancel: &CancelSignal,
) -> Result<SanitizerRankMemory> {
    if cancel.is_cancelled() {
        anyhow::bail!("sanitizer cancelled while opening rank");
    }
    let device = rank.device()?;
    rank.model_runner = rank.model_runner.with_slots(selected_slots);
    let LoadedRank {
        model_runner,
        client,
        kernels,
        loaded,
        ..
    } = rank;
    let client = client.as_deref();
    let Loaded::Text(text) = loaded;
    let layout = Arc::clone(service::lock(&text.cache).layout());
    let stream = Stream::with_sanitizer_priority(device).with_context(|| {
        format!(
            "creating the sanitizer rank's least-priority primary-context stream on device {}",
            device.0
        )
    })?;

    // Exact `PoisonPool` arena + fixed KV structures (`StepPages` + `TableRing` + `per_page`),
    // booked directly in Storage Server `DeviceStorage` (`Item::Sanitizer`, admitted against the
    // GPU's room, `DeviceBound`; zero headroom).
    let config = model_runner.step_config(text.model.as_ref())?;
    let units = u32::try_from(arena_placed_bytes.div_ceil(SANITIZER_UNIT))
        .context("a sanitizer rank's PoisonPool blocks exceed an arena's units")?
        .max(fewest_units(&layout, SANITIZER_UNIT));
    let arena_bytes = u64::from(units).saturating_mul(SANITIZER_UNIT);

    let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());
    let cache_config = sanitizer_cache_config(
        model_runner,
        Arc::clone(&layout),
        (units, SANITIZER_UNIT),
        step,
    );
    let kv_fixed_bytes = cache_config.fixed_bytes();
    let kv_total_bytes = arena_bytes.saturating_add(kv_fixed_bytes);
    tracing::info!(
        device = device.0,
        slots = selected_slots,
        units,
        arena_bytes,
        kv_fixed_bytes,
        step_pages = step.pages,
        queue_depth = cache_config.queue_depth,
        "booking sanitizer PoisonPool arena and exact KV structures"
    );
    let mut booked = baseline.saturating_add(kv_total_bytes);
    reserve_outside(client, device, booked)?;
    let local_storage = crate::storage::exclusive::LocalStorage::with_cancel(
        client.and_then(|c| c.cancel().cloned()),
    );
    let mut cache = KvStorage::open(
        background,
        cache_config,
        (device, &[], super::super::SANITIZER_ENGINE_ID),
        &local_storage,
        &stream,
    )
    .context("opening the sanitizer rank's PoisonPool arena")?;
    cache.set_regions(CacheRegions {
        arena: 0,
        arena_ro: None,
        host: vec![None; layout.classes.len()],
    })?;
    let cache = Arc::new(Mutex::new(cache));
    if let Some(measured) = measure_sanitizer_bytes(device) {
        booked = booked.max(measured);
        reserve_outside(client, device, booked)?;
    }
    text.units = units;
    text.unit = SANITIZER_UNIT;

    // Exact profiled activation peak for `selected_buckets` only, rounded to hardware VMM
    // granularity (zero headroom and no inflation from unselected ReplayBuffer batches).
    let inputs = step::ModelRunner::input_bytes(&config, text.model.as_ref())?;
    let graph_peak = text.profiles.region_bytes_for(inputs, selected_buckets);
    let granularity = vmm_granularity(background, device)?;
    let region_bytes = (graph_peak as usize).max(1).next_multiple_of(granularity);
    let slot_bytes = step::ModelRunner::slot_bytes(&config, text.model.as_ref())?;
    booked = booked.saturating_add((region_bytes as u64).saturating_add(slot_bytes));
    reserve_outside(client, device, booked)?;
    let region = Storage::linear(background, device, region_bytes)
        .context("allocating the sanitizer rank's activation region")?;
    let graphs = Graphs::new(
        background,
        stream.clone(),
        Arc::clone(kernels),
        region.lease(),
        (text.profiles.state(), inputs),
        text.profiles.input_peak_for(selected_buckets).max(1),
        2,
    )?;

    let member = match &text.union {
        Some((group, _, _, multiprocessors)) => model_runner.union_member(
            (device, *multiprocessors),
            text.model.as_ref(),
            Arc::clone(group),
            Arc::new(|_| Ok(())),
        )?,
        None => None,
    };
    let experts_group =
        crate::process::topology::ranks::ModelRunner::union_experts_group(&text.block_axes);
    let runner = model_runner.runner(
        background,
        Arc::clone(&text.model),
        config.clone(),
        graphs,
        Some(stream.clone()),
        &cache,
        (text.group.clone(), experts_group),
        member,
        kernels,
    )?;
    // Publish `runner` into `text` immediately so any later fallible call on this rank returns
    // without dropping a single rank's expert-exchange transport inline (which would block on the
    // collective release barrier before sibling ranks join in `open_sanitizer_ranks`).
    text.config = config;
    text.cache = cache;
    let runner = text.runner.insert(runner);
    if text.has_content {
        runner.set_content(background)?;
    }
    runner.set_partitionings(model_runner.partitionings(&text.block_axes));
    Forward::graphs(runner).adopt_profiles(&text.profiles);

    // Refresh exact measured sanitizer GPU memory after runner/stream/allocator setup.
    if let Some(measured) = measure_sanitizer_bytes(device) {
        booked = booked.max(measured);
        reserve_outside(client, device, booked)?;
    }
    tracing::info!(
        device = device.0,
        arena_bytes,
        region_bytes,
        accounted_bytes = booked,
        "sanitizer rank opened with exact PoisonPool arena and activation region"
    );

    let staging = reserve_staging(background, device, runner.host_staging())?;

    Ok(SanitizerRankMemory {
        region,
        region_bytes,
        stream,
        staging,
    })
}

/// Initializes each opened rank's `PoisonPool` page tables in parallel and wraps it into a
/// [`GoldenRank`].
pub(super) fn init_golden_ranks(
    background: &Background,
    loaded: &mut [LoadedRank],
    memories: Vec<SanitizerRankMemory>,
    watches: Vec<Arc<Watch>>,
    pages: &[u32],
) -> Result<Vec<GoldenRank>> {
    let outcomes: Vec<Result<GoldenRank>> = std::thread::scope(|scope| {
        let spawned: Vec<_> = loaded
            .iter_mut()
            .zip(memories)
            .zip(watches)
            .enumerate()
            .map(|(index, ((rank, memory), watch))| {
                spawn_rank(background, scope, index, move |_| -> Result<GoldenRank> {
                    let device = rank
                        .model_runner
                        .device()
                        .context("a sanitizer rank serves no device")?;
                    let store = rank
                        .store
                        .as_ref()
                        .map(Arc::clone)
                        .context("a sanitizer rank holds no weight store")?;
                    let Loaded::Text(text) = &mut rank.loaded;
                    if text.runner.is_none() {
                        anyhow::bail!("a sanitizer rank was not opened");
                    }
                    let rank_layout = Arc::clone(service::lock(&text.cache).layout());
                    let rank_poison = build_poison_layout(&rank_layout, pages);
                    let tables = poison_tables(&rank_layout, pages, &rank_poison)?;
                    service::lock(&text.cache).sync_tables(&tables, Some(&memory.stream))?;
                    memory.stream.synchronize()?;
                    // Take `text.runner` only after every fallible step completes so an early
                    // error leaves the runner in `text.runner` for collective parallel teardown.
                    let runner = text
                        .runner
                        .take()
                        .context("a sanitizer rank was not opened")?;

                    Ok(GoldenRank {
                        model_runner: rank.model_runner.clone(),
                        device,
                        stream: memory.stream,
                        client: rank.client.clone(),
                        store,
                        cache: Arc::clone(&text.cache),
                        tables,
                        poison_layout: rank_poison,
                        region: memory.region,
                        region_bytes: memory.region_bytes,
                        model: Arc::clone(&text.model),
                        runner: Arc::new(Mutex::new(runner)),
                        kernels: Arc::clone(&rank.kernels),
                        keys: rank.keys.clone(),
                        golden_weights: rank.weights.clone(),
                        private: rank.private.clone(),
                        differences: false,
                        watch,
                        readback: PinnedReadback::new(device),
                        staging: memory.staging,
                        golden_outputs: None,
                        golden_poison: None,
                    })
                })
            })
            .collect();
        spawned
            .into_iter()
            .enumerate()
            .map(|(index, spawn)| {
                let handle =
                    spawn.with_context(|| format!("starting sanitizer rank {index}'s thread"))?;
                handle.join().map_err(|_| {
                    anyhow!("initializing a sanitizer rank's PoisonPool tables panicked")
                })?
            })
            .collect()
    });
    if outcomes.iter().any(Result::is_err) {
        let mut first_error = None;
        let items: Vec<_> = loaded
            .iter_mut()
            .zip(outcomes)
            .map(|(loaded_rank, outcome)| match outcome {
                Ok(rank) => (loaded_rank, Some(rank)),
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                    (loaded_rank, None)
                }
            })
            .collect();
        run_rank_tasks(
            background,
            items,
            "init-abort",
            |background, (loaded_rank, rank)| match rank {
                Some(rank) => {
                    let _ = rank.stream.synchronize();
                    let member = service::lock(&rank.runner).leave_union();
                    drop(rank.runner);
                    drop(rank.model);
                    drop(rank.cache);
                    drop(rank.region);
                    drop(rank.readback);
                    drop(rank.store);
                    if let Some(member) = member {
                        let _ = member.release(background);
                    }
                    drop(rank.stream);
                }
                None => {
                    let Loaded::Text(text) = &mut loaded_rank.loaded;
                    if let Some(mut runner) = text.runner.take() {
                        let member = runner.leave_union();
                        drop(runner);
                        if let Some(member) = member {
                            let _ = member.release(background);
                        }
                    }
                }
            },
        );
        let _ = platform::reclaim::flush(background);
        return Err(first_error.unwrap_or_else(|| anyhow!("initializing sanitizer ranks failed")));
    }
    outcomes.into_iter().collect()
}

/// Teardown discipline for sanitizer ranks ([`teardown_ranks`] and [`super::session::Session::teardown`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TeardownMode {
    /// Every participating host agreed to orderly teardown on healthy GPUs: synchronizes
    /// sanitizer streams, runs collective `UnionMember::release` and `ops::Group::destroy`
    /// (`ncclCommDestroy`), quiesces scoped streams, flushes deferred VMM unmaps, and retires
    /// accounting guards.
    Orderly,
    /// Local GPUs are healthy, but teardown was triggered without a cluster-wide orderly shutdown
    /// agreement (for example cancellation, peer loss, broken channel, failed `Shutdown` relay,
    /// or early error unwind on a multi-host session): drops `UnionMember` and runs non-collective
    /// `ops::Group::abort` (`ncclCommAbort`) without blocking on a peer host or pre-abort stream
    /// sync, then still quiesces scoped streams, flushes deferred VMM unmaps, and retires
    /// accounting guards so zero GPU memory leaks in the resident engine process.
    AbortCollective,
    /// Sticky local GPU hardware fault: runs non-collective `ops::Group::abort`, skips stream
    /// synchronization, scoped quiesce, and VMM reclaim flush on the faulted context, and retires
    /// outside-quota accounting guards.
    Faulted,
}

impl TeardownMode {
    /// Whether this teardown must use non-collective `ncclCommAbort` instead of collective
    /// `ncclCommDestroy`.
    pub(super) const fn aborts_communicators(self) -> bool {
        !matches!(self, Self::Orderly)
    }

    /// Whether the local GPU context is still healthy enough for post-abort scoped stream quiesce
    /// and deferred VMM unmap flush.
    pub(super) const fn reclaims_local_gpu(self) -> bool {
        !matches!(self, Self::Faulted)
    }
}

/// Selects the exact [`TeardownMode`] for a sanitizer exit path:
/// - Any sticky GPU hardware fault (`gpu_faulted`) selects [`TeardownMode::Faulted`].
/// - Any multi-host exit (`spans_hosts`) that did NOT complete an agreed orderly shutdown
///   (`!orderly_agreed`) MUST select [`TeardownMode::AbortCollective`] so this host never hangs
///   permanently inside collective `ncclCommDestroy` waiting on a cancelled, stuck, or lost peer.
/// - Single-host exits on healthy GPUs and agreed multi-host `SanitizerRequest::Shutdown` exits
///   select [`TeardownMode::Orderly`].
pub(super) const fn teardown_mode_for_exit(
    spans_hosts: bool,
    orderly_agreed: bool,
    gpu_faulted: bool,
) -> TeardownMode {
    if gpu_faulted {
        TeardownMode::Faulted
    } else if spans_hosts && !orderly_agreed {
        TeardownMode::AbortCollective
    } else {
        TeardownMode::Orderly
    }
}

/// Tears down every rank's GPU resources in parallel because `UnionMember::release` and
/// `ops::Group::destroy` (`ncclCommDestroy`) are collective across ranks.
///
/// Returns each rank's isolated [`crate::storage::client::AccountingGuard`] so the caller retires
/// them LAST ([`crate::storage::client::AccountingGuard::retire`]), after image/module release,
/// scoped stream quiesce, and deferred VMM unmap flush.
pub(super) fn teardown_ranks(
    background: &Background,
    ranks: Vec<GoldenRank>,
    mode: TeardownMode,
) -> Vec<Arc<crate::storage::client::AccountingGuard>> {
    let abort_comm = mode.aborts_communicators();
    let guards = Mutex::new(Vec::with_capacity(ranks.len()));
    run_rank_tasks(background, ranks, "teardown", |background, mut rank| {
        let device = rank.device;
        if !abort_comm {
            let _ = rank.stream.synchronize();
        }
        let (member, groups) = {
            let mut runner = service::lock(&rank.runner);
            Forward::graphs(&*runner).clear_shadow_graphs();
            let member = runner.leave_union();
            let groups = runner.groups();
            (member, groups)
        };

        // Drop runner, model, cache, and activation region before destroying communicators so
        // every tensor/graph lease is gone first.
        drop(rank.runner);
        drop(rank.model);
        drop(rank.cache);
        drop(rank.region);
        drop(rank.readback);
        drop(rank.store);

        if !abort_comm {
            if let Some(member) = member
                && let Err(error) = member.release(background)
            {
                tracing::warn!(
                    device = device.0,
                    %error,
                    "sanitizer expert transport was not released cleanly"
                );
            }
            for group in groups {
                if let Some(group) = Arc::into_inner(group)
                    && let Err(error) = group.destroy(background)
                {
                    tracing::warn!(
                        device = device.0,
                        %error,
                        "sanitizer communicator destroy failed"
                    );
                }
            }
        } else {
            // Unagreed multi-host teardown and sticky-fault teardown cannot enter collective
            // `ncclCommDestroy` (a cancelled, stuck, or lost peer would hang this host forever):
            // abort every owned communicator locally (non-collective `ncclCommAbort`) so NCCL
            // buffers, proxy threads, and `/dev/shm/nccl-*` files never leak into the resident
            // engine process.
            drop(member);
            for group in groups {
                if let Some(group) = Arc::into_inner(group)
                    && let Err(error) = group.abort(background)
                {
                    tracing::warn!(
                        device = device.0,
                        ?mode,
                        %error,
                        "sanitizer communicator abort failed during non-collective teardown"
                    );
                }
            }
        }
        drop(rank.stream);
        if let Some(scope) = platform::private::current_scope() {
            scope.reset_driver_bytes(device);
        }
        let _ = reserve_outside(rank.client.as_deref(), device, 0);
        drop(rank.client);
        if let Some(private) = rank.private.take() {
            service::lock(&guards).push(private);
        }
    });
    guards.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// Executes `work` over every item in `items` on one scoped rank thread per item, always dropping
/// the queue mutex guard before invoking `work` so collective calls across ranks run concurrently
/// without serializing or deadlocking on the work queue mutex. Each rank thread runs its item with
/// a capability of its own admitted as `background` is; an item no thread could be started for
/// runs on the calling thread with `background`.
pub(super) fn run_rank_tasks<T: Send>(
    background: &Background,
    items: Vec<T>,
    verb: &str,
    work: impl Fn(&Background, T) + Sync,
) {
    let pending = Mutex::new(VecDeque::from(items));
    std::thread::scope(|scope| {
        let count = service::lock(&pending).len();
        let mut handles = Vec::with_capacity(count);
        for index in 0..count {
            let pending = &pending;
            let work = &work;
            match spawn_rank(background, scope, index, move |background| {
                // Bind outside `if let` so the temporary `MutexGuard` drops before `work` runs.
                let next = service::lock(pending).pop_front();
                if let Some(item) = next {
                    work(background, item);
                }
            }) {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    tracing::warn!(
                        rank = index,
                        %error,
                        "spawning sanitizer {verb} thread failed; running inline"
                    );
                }
            }
        }
        loop {
            let next = service::lock(&pending).pop_front();
            let Some(item) = next else {
                break;
            };
            work(background, item);
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
}

/// Reserves `bytes` of page-locked staging on `device`'s NUMA domain for what a sanitizer rank
/// carves from the process's reservation ([`platform::PinnedBuffer::carve`]): one step of a
/// runner ([`crate::runner::Runner::host_staging`]) or one comparison of a diagnostic step
/// ([`crate::runner::graphs::Graphs::comparison_staging`]). Whichever thread runs the step or
/// the comparison, a serving worker's included, carves within this room and allocates none.
/// `None` for nothing to carve.
///
/// # Errors
///
/// A staging past the address space, or the driver's refusal of page-locked storage.
pub(super) fn reserve_staging(
    background: &Background,
    device: DeviceId,
    bytes: u64,
) -> Result<Option<Arc<PinnedReservation>>> {
    if bytes == 0 {
        return Ok(None);
    }
    let bytes = usize::try_from(bytes).context("a sanitizer staging past the address space")?;
    let reserved = platform::reserve_pinned(background, device, bytes)
        .with_context(|| format!("reserving {bytes} bytes of page-locked staging on {device}"))?;
    Ok(Some(Arc::new(reserved)))
}

pub(super) fn reset_region(region: &Arc<Storage>, stream: &Stream) -> Result<()> {
    platform::fill_u8(&region.lease(), 0, stream)
        .context("clearing the sanitizer rank's activation region")?
        .wait()
        .context("waiting for the sanitizer rank's activation region clear")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::run_rank_tasks;

    #[test]
    fn run_rank_tasks_runs_all_ranks_in_parallel_without_holding_queue_mutex() {
        const RANKS: usize = 4;
        let barrier = Barrier::new(RANKS);
        let done = AtomicUsize::new(0);

        // If any worker held the `pending` mutex guard across `work`, the remaining ranks could
        // never pop their item and reach `barrier.wait()`, deadlocking immediately.
        platform::background::run(platform::Admission::Immediate, |background| {
            run_rank_tasks(background, (0..RANKS).collect(), "test", |_, _| {
                barrier.wait();
                done.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(done.load(Ordering::Relaxed), RANKS);
    }
}
